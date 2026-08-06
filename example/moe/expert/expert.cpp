#include "expert.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include "common/utils.h"

namespace cheddar::moe {
namespace {

using Clock = std::chrono::steady_clock;
using Ct = Ciphertext<RoutingWord>;

std::size_t CeilDiv(std::size_t numerator, std::size_t denominator) {
  return (numerator + denominator - 1) / denominator;
}

StripedMatrix BuildBlockMatrix(const ExpertConfig& config,
                               const WeightBlock& weights) {
  const std::size_t dims = config.DimsPerCiphertext();
  if (weights.size() != dims) {
    throw std::invalid_argument("Expert weight block height mismatch");
  }
  StripedMatrix matrix(static_cast<int>(config.num_slots),
                       static_cast<int>(config.num_slots));
  for (std::size_t offset = 0; offset < dims; ++offset) {
    std::vector<Complex> diagonal(config.num_slots, Complex{0.0, 0.0});
    bool nonzero = false;
    for (std::size_t output = 0; output < dims; ++output) {
      if (weights[output].size() != dims) {
        throw std::invalid_argument("Expert weight block width mismatch");
      }
      const double coefficient = weights[output][(output + offset) % dims];
      nonzero |= coefficient != 0.0;
      for (std::size_t token = 0; token < config.batch_size; ++token) {
        diagonal[output * config.batch_size + token] = coefficient;
      }
    }
    if (nonzero) {
      matrix.emplace(static_cast<int>(offset * config.batch_size),
                     std::move(diagonal));
    }
  }
  // LinearTransform expects at least two diagonals. Preserve that contract for
  // sparse or intentionally zero blocks without materializing every zero lane.
  for (std::size_t offset = 0; matrix.size() < 2 && offset < dims; ++offset) {
    const int rotation = static_cast<int>(offset * config.batch_size);
    if (matrix.find(rotation) == matrix.end()) {
      matrix.emplace(rotation,
                     std::vector<Complex>(config.num_slots,
                                          Complex{0.0, 0.0}));
    }
  }
  return matrix;
}

double Milliseconds(Clock::time_point start) {
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

}  // namespace

std::size_t ExpertConfig::DimsPerCiphertext() const {
  return num_slots / batch_size;
}

std::size_t ExpertConfig::CiphertextsFor(std::size_t dimension) const {
  return CeilDiv(dimension, DimsPerCiphertext());
}

std::size_t ExpertConfig::InputCiphertexts() const {
  return CiphertextsFor(input_dim);
}

std::size_t ExpertConfig::HiddenCiphertexts() const {
  return CiphertextsFor(hidden_dim);
}

std::size_t ExpertConfig::OutputCiphertexts() const {
  return CiphertextsFor(output_dim);
}

void ExpertConfig::Validate() const {
  if (input_dim == 0 || hidden_dim == 0 || output_dim == 0 ||
      batch_size == 0 || num_slots == 0 || polynomial_degree <= 0 ||
      !std::isfinite(activation_range) || activation_range <= 1.0) {
    throw std::invalid_argument("Expert dimensions must be positive");
  }
  if ((num_slots & (num_slots - 1)) != 0 || num_slots % batch_size != 0 ||
      DimsPerCiphertext() == 0) {
    throw std::invalid_argument("Expert packing requires batch dividing slots");
  }
  if ((DimsPerCiphertext() & (DimsPerCiphertext() - 1)) != 0) {
    throw std::invalid_argument(
        "Cheddar streaming PCMM requires power-of-two dimensions per CT");
  }
}

LinearWeights GenerateLinearWeights(std::size_t output_dim,
                                    std::size_t input_dim,
                                    std::size_t dims_per_ciphertext,
                                    std::mt19937& generator) {
  if (output_dim == 0 || input_dim == 0 || dims_per_ciphertext == 0) {
    throw std::invalid_argument("Invalid linear weight dimensions");
  }
  std::uniform_real_distribution<double> distribution(-0.1, 0.1);
  const std::size_t output_blocks = CeilDiv(output_dim, dims_per_ciphertext);
  const std::size_t input_blocks = CeilDiv(input_dim, dims_per_ciphertext);
  LinearWeights weights(output_blocks,
                        std::vector<WeightBlock>(input_blocks));
  for (std::size_t output_block = 0; output_block < output_blocks;
       ++output_block) {
    const std::size_t valid_rows =
        std::min(dims_per_ciphertext,
                 output_dim - output_block * dims_per_ciphertext);
    for (std::size_t input_block = 0; input_block < input_blocks;
         ++input_block) {
      const std::size_t valid_columns =
          std::min(dims_per_ciphertext,
                   input_dim - input_block * dims_per_ciphertext);
      auto& block = weights[output_block][input_block];
      block.assign(dims_per_ciphertext,
                   std::vector<double>(dims_per_ciphertext, 0.0));
      for (std::size_t row = 0; row < valid_rows; ++row) {
        for (std::size_t column = 0; column < valid_columns; ++column) {
          block[row][column] = distribution(generator);
        }
      }
    }
  }
  return weights;
}

void ScaleLinearWeights(LinearWeights& weights, double factor) {
  if (!std::isfinite(factor)) {
    throw std::invalid_argument("Expert weight scale must be finite");
  }
  for (auto& output : weights) {
    for (auto& block : output) {
      for (auto& row : block) {
        for (double& value : row) value *= factor;
      }
    }
  }
}

std::vector<std::vector<Complex>> GenerateExpertInputs(
    const ExpertConfig& config, std::mt19937& generator) {
  config.Validate();
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<std::vector<Complex>> packed(
      config.InputCiphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t ciphertext = 0; ciphertext < packed.size(); ++ciphertext) {
    for (std::size_t local = 0; local < config.DimsPerCiphertext(); ++local) {
      const std::size_t dimension =
          ciphertext * config.DimsPerCiphertext() + local;
      if (dimension >= config.input_dim) break;
      for (std::size_t token = 0; token < config.batch_size; ++token) {
        packed[ciphertext][local * config.batch_size + token] =
            distribution(generator);
      }
    }
  }
  return packed;
}

std::vector<std::vector<double>> UnpackPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<Complex>>& packed,
    std::size_t dimension) {
  if (packed.size() != config.CiphertextsFor(dimension)) {
    throw std::invalid_argument("Expert plaintext ciphertext count mismatch");
  }
  std::vector<std::vector<double>> values(
      dimension, std::vector<double>(config.batch_size, 0.0));
  for (std::size_t global = 0; global < dimension; ++global) {
    const std::size_t ciphertext = global / config.DimsPerCiphertext();
    const std::size_t local = global % config.DimsPerCiphertext();
    for (std::size_t token = 0; token < config.batch_size; ++token) {
      values[global][token] =
          packed[ciphertext][local * config.batch_size + token].real();
    }
  }
  return values;
}

std::vector<std::vector<Complex>> PackPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<double>>& values,
    std::size_t dimension) {
  if (values.size() != dimension) {
    throw std::invalid_argument("Expert plaintext dimension mismatch");
  }
  std::vector<std::vector<Complex>> packed(
      config.CiphertextsFor(dimension),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t global = 0; global < dimension; ++global) {
    if (values[global].size() != config.batch_size) {
      throw std::invalid_argument("Expert plaintext batch mismatch");
    }
    const std::size_t ciphertext = global / config.DimsPerCiphertext();
    const std::size_t local = global % config.DimsPerCiphertext();
    for (std::size_t token = 0; token < config.batch_size; ++token) {
      packed[ciphertext][local * config.batch_size + token] =
          values[global][token];
    }
  }
  return packed;
}

std::vector<std::vector<double>> ApplyLinearPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<double>>& input,
    const LinearWeights& weights, std::size_t output_dim) {
  if (input.empty() || input.front().size() != config.batch_size ||
      weights.size() != config.CiphertextsFor(output_dim)) {
    throw std::invalid_argument("Invalid plaintext linear operands");
  }
  std::vector<std::vector<double>> output(
      output_dim, std::vector<double>(config.batch_size, 0.0));
  const std::size_t dims = config.DimsPerCiphertext();
  for (std::size_t output_block = 0; output_block < weights.size();
       ++output_block) {
    for (std::size_t input_block = 0;
         input_block < weights[output_block].size(); ++input_block) {
      const auto& block = weights[output_block][input_block];
      for (std::size_t row = 0; row < dims; ++row) {
        const std::size_t output_dimension = output_block * dims + row;
        if (output_dimension >= output_dim) break;
        for (std::size_t column = 0; column < dims; ++column) {
          const std::size_t input_dimension = input_block * dims + column;
          if (input_dimension >= input.size()) break;
          const double coefficient = block[row][column];
          for (std::size_t token = 0; token < config.batch_size; ++token) {
            output[output_dimension][token] +=
                coefficient * input[input_dimension][token];
          }
        }
      }
    }
  }
  return output;
}

class StreamingLinear::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, ExpertConfig config,
       std::size_t input_dim, std::size_t output_dim, LinearWeights weights,
       int input_level)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
       input_dim(input_dim),
       output_dim(output_dim),
        input_level(input_level) {
    this->config.Validate();
    if (input_level < 1 ||
        weights.size() != this->config.CiphertextsFor(output_dim)) {
      throw std::invalid_argument("Invalid streaming linear configuration");
    }
    for (const auto& output : weights) {
      if (output.size() != this->config.CiphertextsFor(input_dim)) {
        throw std::invalid_argument("Streaming linear block count mismatch");
      }
    }
    transforms.resize(weights.size());
    for (std::size_t output = 0; output < weights.size(); ++output) {
      transforms[output].reserve(weights[output].size());
      for (std::size_t input = 0; input < weights[output].size(); ++input) {
        transforms[output].push_back(
            std::make_unique<utils::PreparedTransform>(
                this->context,
                BuildBlockMatrix(config, weights[output][input]),
                input_level));
      }
    }
  }

  void AddRequiredRotations(EvkRequest& request) const {
    for (const auto& output : transforms) {
      for (const auto& transform : output) {
        transform->AddRequiredRotations(request);
      }
    }
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& inputs,
                           MatmulBreakdown& timing) const {
    if (inputs.size() != config.CiphertextsFor(input_dim)) {
      throw std::invalid_argument("Streaming linear input count mismatch");
    }
    for (const auto& input : inputs) {
      if (utils::Level(*context, input) != input_level) {
        throw std::invalid_argument(
            "Streaming linear input level mismatch: expected " +
            std::to_string(input_level) + ", got " +
            std::to_string(utils::Level(*context, input)));
      }
    }
    std::vector<Ct> outputs(config.CiphertextsFor(output_dim));
    for (std::size_t output = 0; output < outputs.size(); ++output) {
      cudaDeviceSynchronize();
      const auto start = Clock::now();
      std::uint8_t initialized = 0;
      utils::CkksOps ops(context, interface);
      for (std::size_t input = 0; input < inputs.size(); ++input) {
        Ct contribution;
        transforms[output][input]->Evaluate(
            context, contribution, inputs[input], interface.GetEvkMap());
        ops.Accumulate(outputs[output], initialized, std::move(contribution));
        ++timing.pcmms;
      }
      timing.evaluate_ms += Milliseconds(start);
    }
    return outputs;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  ExpertConfig config;
  std::size_t input_dim;
  std::size_t output_dim;
  int input_level;
  std::vector<std::vector<std::unique_ptr<utils::PreparedTransform>>>
      transforms;
};

StreamingLinear::StreamingLinear(std::shared_ptr<BootContext<Word>> context,
                                 UserInterface<Word>& interface,
                                 ExpertConfig config,
                                 std::size_t input_dim,
                                 std::size_t output_dim,
                                 LinearWeights weights, int input_level)
    : impl_(std::make_unique<Impl>(
          std::move(context), interface, std::move(config), input_dim,
          output_dim, std::move(weights), input_level)) {}

StreamingLinear::~StreamingLinear() = default;

void StreamingLinear::AddRequiredRotations(EvkRequest& request) const {
  impl_->AddRequiredRotations(request);
}

std::vector<StreamingLinear::Ct> StreamingLinear::Evaluate(
    const std::vector<Ct>& inputs, MatmulBreakdown& timing) const {
  return impl_->Evaluate(inputs, timing);
}

int StreamingLinear::InputLevel() const { return impl_->input_level; }
int StreamingLinear::OutputLevel() const { return impl_->input_level - 1; }
std::size_t StreamingLinear::InputCiphertexts() const {
  return impl_->config.CiphertextsFor(impl_->input_dim);
}
std::size_t StreamingLinear::OutputCiphertexts() const {
  return impl_->config.CiphertextsFor(impl_->output_dim);
}

void ValidateExpertLayout(const ExpertConfig& config) {
  config.Validate();
  std::mt19937 generator(42);
  const auto weights = GenerateLinearWeights(
      config.output_dim, config.input_dim, config.DimsPerCiphertext(),
      generator);
  const auto packed = GenerateExpertInputs(config, generator);
  const auto unpacked = UnpackPlain(config, packed, config.input_dim);
  const auto repacked = PackPlain(config, unpacked, config.input_dim);
  for (std::size_t ciphertext = 0; ciphertext < packed.size(); ++ciphertext) {
    for (std::size_t slot = 0; slot < config.num_slots; ++slot) {
      if (std::abs(packed[ciphertext][slot] - repacked[ciphertext][slot]) >
          1e-12) {
        throw std::runtime_error("Expert pack/unpack layout mismatch");
      }
    }
  }
  const auto output = ApplyLinearPlain(config, unpacked, weights,
                                       config.output_dim);
  if (output.size() != config.output_dim ||
      output.front().size() != config.batch_size) {
    throw std::runtime_error("Expert plaintext block matmul layout mismatch");
  }
}

}  // namespace cheddar::moe
