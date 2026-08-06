#include "routing_frontend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include "common/layout.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

using Clock = std::chrono::steady_clock;
using Ct = Ciphertext<RoutingWord>;
using utils::MatrixBuilder;
using utils::PreparedTransform;

StripedMatrix BuildGateMatrix(
    const RoutingFrontendConfig& config,
    const std::vector<std::vector<double>>& weights) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t stride = config.GateGroupStride();
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    if (weights.at(expert).size() != config.GateDimsPerCiphertext()) {
      throw std::invalid_argument("Gate weight block width mismatch");
    }
    for (std::size_t input = 0; input < config.GateDimsPerCiphertext();
         ++input) {
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        builder.Add(static_cast<int>(expert * stride + token),
                    static_cast<int>(input * stride + token),
                    weights[expert][input]);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildCubeMatrix(const RoutingFrontendConfig& config,
                              std::size_t destination) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t block_size = config.Stage1BlockSize();
  for (std::size_t local_block = 0;
       local_block < config.Stage1LogicalBlockCount(destination);
       ++local_block) {
    const std::size_t global_block =
        destination * config.Stage1BlocksPerCiphertext() + local_block;
    const std::size_t first_expert = global_block * block_size;
    const std::size_t final_expert =
        std::min(first_expert + block_size, config.num_experts);
    for (std::size_t expert = first_expert; expert < final_expert; ++expert) {
      const std::size_t local_expert = expert - first_expert;
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t source =
            expert * config.GateGroupStride() + token;
        const std::size_t target =
            local_block * config.Stage1BlockSlots() +
            local_expert * block_size * config.sequence_length + token;
        builder.Add(static_cast<int>(target), static_cast<int>(source), 1.0);
      }
    }
  }
  return builder.Finish();
}

double Milliseconds(Clock::time_point start) {
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void MergeRequest(EvkRequest& destination, const EvkRequest& source) {
  for (const auto& [rotation, level] : source) {
    destination.AddRequest(rotation, level);
  }
}

}  // namespace

std::size_t RoutingFrontendConfig::GateGroupStride() const {
  return num_slots / num_experts;
}

std::size_t RoutingFrontendConfig::GateDimsPerCiphertext() const {
  return num_experts;
}

std::size_t RoutingFrontendConfig::NumGateInputCiphertexts() const {
  return CeilDiv(input_dim, GateDimsPerCiphertext());
}

std::size_t RoutingFrontendConfig::SemanticExperts() const {
  return semantic_num_experts == 0 ? num_experts : semantic_num_experts;
}

std::size_t RoutingFrontendConfig::Stage1BlockSize() const {
  return stage1_rows == 0
             ? FloorPowerOfTwoSqrt(num_slots, sequence_length,
                                   "Routing frontend Stage-1 block")
             : stage1_rows;
}

std::size_t RoutingFrontendConfig::Stage1BlockSlots() const {
  return CheckedMultiply(
      CheckedMultiply(Stage1BlockSize(), Stage1BlockSize(),
                      "Routing frontend Stage-1 footprint"),
      sequence_length, "Routing frontend Stage-1 footprint");
}

std::size_t RoutingFrontendConfig::Stage1BlocksPerCiphertext() const {
  return num_slots / Stage1BlockSlots();
}

std::size_t RoutingFrontendConfig::NumStage1Blocks() const {
  return cheddar::moe::CeilDiv(num_experts, Stage1BlockSize());
}

std::size_t RoutingFrontendConfig::Stage1LogicalBlockCount(
    std::size_t ciphertext) const {
  const std::size_t first = ciphertext * Stage1BlocksPerCiphertext();
  return first >= NumStage1Blocks()
             ? 0
             : std::min(Stage1BlocksPerCiphertext(), NumStage1Blocks() - first);
}

std::size_t RoutingFrontendConfig::NumStage1Ciphertexts() const {
  return cheddar::moe::CeilDiv(NumStage1Blocks(),
                               Stage1BlocksPerCiphertext());
}

void RoutingFrontendConfig::Validate() const {
  if (input_dim == 0 || sequence_length == 0 || top_k == 0 ||
      capacity_factor_numerator == 0 || capacity_factor_denominator == 0) {
    throw std::invalid_argument("Routing frontend dimensions must be positive");
  }
  if (num_experts < 2 || (num_experts & (num_experts - 1)) != 0 ||
      num_slots % num_experts != 0) {
    throw std::invalid_argument(
        "Routing frontend requires power-of-two experts dividing slots");
  }
  if (SemanticExperts() == 0 || SemanticExperts() > num_experts) {
    throw std::invalid_argument(
        "Routing frontend semantic experts exceed the physical layout");
  }
  if (sequence_length > GateGroupStride()) {
    throw std::invalid_argument("Gate token lanes exceed the expert stride");
  }
  if (Stage1BlockSlots() > num_slots ||
      num_slots % Stage1BlockSlots() != 0) {
    throw std::invalid_argument(
        "Stage-1 cube footprint must fit and divide the slot count");
  }
  if (top_k > SemanticExperts() || gate_input_level < 1) {
    throw std::invalid_argument("Invalid routing selection or gate level");
  }
}

GateData GenerateGateData(const RoutingFrontendConfig& config,
                          std::uint32_t input_seed,
                          std::uint32_t weight_seed) {
  config.Validate();
  std::mt19937 input_generator(input_seed);
  std::normal_distribution<double> input_distribution(0.0, 1.0);
  std::mt19937 weight_generator(weight_seed);
  std::uniform_real_distribution<double> weight_distribution(-0.02, 0.02);

  GateData data;
  data.packed_inputs.resize(
      config.NumGateInputCiphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  data.weight_blocks.resize(config.NumGateInputCiphertexts());
  data.gate_reference.assign(config.num_slots, 0.0);

  for (std::size_t block = 0; block < config.NumGateInputCiphertexts();
       ++block) {
    const std::size_t dimension_start = block * config.GateDimsPerCiphertext();
    const std::size_t active_dimensions =
        std::min(config.GateDimsPerCiphertext(),
                 config.input_dim - dimension_start);
    std::vector<std::vector<double>> values(
        active_dimensions,
        std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t dimension = 0; dimension < active_dimensions;
         ++dimension) {
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const double value = input_distribution(input_generator);
        values[dimension][token] = value;
        data.packed_inputs[block]
                          [dimension * config.GateGroupStride() + token] =
            value;
      }
    }

    auto& weights = data.weight_blocks[block];
    weights.assign(config.num_experts,
                   std::vector<double>(config.GateDimsPerCiphertext(), 0.0));
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      for (std::size_t dimension = 0; dimension < active_dimensions;
           ++dimension) {
        const double weight = weight_distribution(weight_generator);
        weights[expert][dimension] = weight;
        for (std::size_t token = 0; token < config.sequence_length; ++token) {
          data.gate_reference[expert * config.GateGroupStride() + token] +=
              weight * values[dimension][token];
        }
      }
    }
  }
  return data;
}

class RoutingFrontend::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, RoutingFrontendConfig config)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        softmax(this->context, interface,
                SoftmaxConfig{.num_experts = this->config.num_experts,
                              .semantic_num_experts =
                                  this->config.SemanticExperts(),
                              .num_slots = this->config.num_slots}) {
    this->config.Validate();
  }

  void Prepare(const GateData& data) {
    if (prepared) return;
    if (data.weight_blocks.size() != config.NumGateInputCiphertexts()) {
      throw std::invalid_argument("Gate data block count mismatch");
    }
    context->PrepareEvalMod();
    context->PrepareEvalSpecialFFT(
        static_cast<int>(config.num_slots), BootVariant::kImaginaryRemoving);

    for (const auto& weights : data.weight_blocks) {
      gate_transforms.push_back(std::make_unique<PreparedTransform>(
          context, BuildGateMatrix(config, weights), config.gate_input_level));
    }

    const int fresh_level = context->boot_param_.GetEndLevel();
    const double fresh_scale = context->param_.GetScale(fresh_level);
    softmax.Prepare(fresh_level, fresh_scale);
    for (std::size_t destination = 0;
         destination < config.NumStage1Ciphertexts(); ++destination) {
      cube_transforms.push_back(std::make_unique<PreparedTransform>(
          context, BuildCubeMatrix(config, destination), softmax.OutputLevel()));
    }

    context->AddRequiredRotations(rotation_requests,
                                  static_cast<int>(config.num_slots));
    MergeRequest(rotation_requests, softmax.RotationRequests());
    for (const auto& transform : gate_transforms) {
      transform->AddRequiredRotations(rotation_requests);
    }
    for (const auto& transform : cube_transforms) {
      transform->AddRequiredRotations(rotation_requests);
    }
    interface.PrepareRotationKey(rotation_requests);
    prepared = true;
  }

  RoutingFrontendResult Evaluate(
      const std::vector<Ct>& encrypted_inputs) const {
    if (!prepared) {
      throw std::logic_error("RoutingFrontend::Prepare must be called first");
    }
    if (encrypted_inputs.size() != gate_transforms.size()) {
      throw std::invalid_argument("Gate ciphertext count mismatch");
    }
    for (const auto& input : encrypted_inputs) {
      if (utils::Level(*context, input) != config.gate_input_level) {
        throw std::invalid_argument("Gate ciphertext level mismatch");
      }
    }

    RoutingFrontendResult result;
    result.timing.gate_pcmms = gate_transforms.size();
    result.timing.cube_transforms = cube_transforms.size();
    cudaDeviceSynchronize();
    const auto total_start = Clock::now();

    auto start = Clock::now();
    std::uint8_t initialized = 0;
    utils::CkksOps ops(context, interface);
    for (std::size_t block = 0; block < gate_transforms.size(); ++block) {
      Ct contribution;
      gate_transforms[block]->Evaluate(context, contribution,
                                       encrypted_inputs[block],
                                       interface.GetEvkMap());
      ops.Accumulate(result.gate_output, initialized, std::move(contribution));
    }
    result.timing.gate_matmul_ms = Milliseconds(start);

    start = Clock::now();
    Ct refreshed_gate;
    context->Boot(refreshed_gate, result.gate_output, interface.GetEvkMap());
    result.gate_output = std::move(refreshed_gate);
    result.timing.gate_bootstrap_ms = Milliseconds(start);

    SoftmaxResult softmax_result = softmax.Evaluate(result.gate_output);
    result.softmax_output = std::move(softmax_result.output);
    result.timing.softmax = softmax_result.timing;
    result.c0 = softmax_result.c0;

    start = Clock::now();
    result.raw_stage1_scores.resize(cube_transforms.size());
    for (std::size_t index = 0; index < cube_transforms.size(); ++index) {
      cube_transforms[index]->Evaluate(
          context, result.raw_stage1_scores[index], result.softmax_output,
          interface.GetEvkMap());
    }
    result.timing.cube_transform_ms = Milliseconds(start);

    start = Clock::now();
    result.ready_stage1_scores.resize(result.raw_stage1_scores.size());
    for (std::size_t index = 0; index < result.raw_stage1_scores.size();
         ++index) {
      context->Boot(result.ready_stage1_scores[index],
                    result.raw_stage1_scores[index], interface.GetEvkMap());
    }
    result.timing.cube_bootstrap_ms = Milliseconds(start);
    result.timing.bootstraps =
        1 + result.timing.softmax.bootstraps +
        result.ready_stage1_scores.size();
    result.timing.total_ms = Milliseconds(total_start);
    return result;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  RoutingFrontendConfig config;
  GroupedSoftmax softmax;
  std::vector<std::unique_ptr<PreparedTransform>> gate_transforms;
  std::vector<std::unique_ptr<PreparedTransform>> cube_transforms;
  EvkRequest rotation_requests;
  bool prepared = false;
};

RoutingFrontend::RoutingFrontend(std::shared_ptr<BootContext<Word>> context,
                                 UserInterface<Word>& interface,
                                 RoutingFrontendConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config))) {}

RoutingFrontend::~RoutingFrontend() = default;

void RoutingFrontend::Prepare(const GateData& data) { impl_->Prepare(data); }

RoutingFrontendResult RoutingFrontend::Evaluate(
    const std::vector<Ct>& encrypted_inputs) const {
  return impl_->Evaluate(encrypted_inputs);
}

const EvkRequest& RoutingFrontend::RotationRequests() const {
  return impl_->rotation_requests;
}

int RoutingFrontend::GateInputLevel() const {
  return impl_->config.gate_input_level;
}

int RoutingFrontend::RoutingReadyLevel() const {
  return impl_->context->boot_param_.GetEndLevel();
}

void ValidateRoutingFrontendLayout(const RoutingFrontendConfig& config) {
  config.Validate();
  GateData data = GenerateGateData(config);
  for (std::size_t block = 0; block < data.weight_blocks.size(); ++block) {
    const auto output = utils::ApplyPlain(
        BuildGateMatrix(config, data.weight_blocks[block]),
        data.packed_inputs[block]);
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t index = expert * config.GateGroupStride() + token;
        if (!std::isfinite(output[index].real()) ||
            !std::isfinite(output[index].imag())) {
          throw std::runtime_error("Nonfinite gate layout result");
        }
      }
    }
  }

  std::vector<Complex> scores(config.num_slots, Complex{0.0, 0.0});
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      scores[expert * config.GateGroupStride() + token] =
          static_cast<double>(expert * config.sequence_length + token + 1);
    }
  }
  for (std::size_t destination = 0;
       destination < config.NumStage1Ciphertexts(); ++destination) {
    const auto cube =
        utils::ApplyPlain(BuildCubeMatrix(config, destination), scores);
    for (std::size_t local_block = 0;
         local_block < config.Stage1LogicalBlockCount(destination);
         ++local_block) {
      const std::size_t global_block =
          destination * config.Stage1BlocksPerCiphertext() + local_block;
      const std::size_t first_expert =
          global_block * config.Stage1BlockSize();
      const std::size_t last_expert = std::min(
          first_expert + config.Stage1BlockSize(), config.num_experts);
      for (std::size_t expert = first_expert; expert < last_expert; ++expert) {
        const std::size_t local_expert = expert - first_expert;
        for (std::size_t token = 0; token < config.sequence_length; ++token) {
          const std::size_t target =
              local_block * config.Stage1BlockSlots() +
              local_expert * config.Stage1BlockSize() *
                  config.sequence_length +
              token;
          const double expected =
              static_cast<double>(expert * config.sequence_length + token + 1);
          if (std::abs(cube[target].real() - expected) > 1e-12) {
            throw std::runtime_error("Softmax-to-cube layout mismatch");
          }
        }
      }
    }
  }
}

}  // namespace cheddar::moe
