#include "swiglu.h"

#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

#include <cuda_runtime_api.h>

#include "extension/EvalPoly.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point start) {
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

int PolynomialDepth(int degree) {
  int depth = 0;
  for (unsigned value = static_cast<unsigned>(degree); value != 0;
       value >>= 1) {
    ++depth;
  }
  return depth;
}

int CommonMultiplicationLevel(const BootContext<RoutingWord>& context,
                              int left_level, int right_level) {
  int target_level = std::min(left_level, right_level);
  while (target_level >= 1 &&
         (!context.IsMultUnsafeCompatible(left_level, target_level) ||
          !context.IsMultUnsafeCompatible(right_level, target_level))) {
    --target_level;
  }
  if (target_level < 1) {
    throw std::invalid_argument(
        "SwiGLU operands have no rescalable common multiplication level");
  }
  return target_level;
}

void CopyCiphertexts(std::shared_ptr<BootContext<RoutingWord>> context,
                     std::vector<Ciphertext<RoutingWord>>& destination,
                     const std::vector<Ciphertext<RoutingWord>>& source) {
  destination.resize(source.size());
  for (std::size_t index = 0; index < source.size(); ++index) {
    context->Copy(destination[index], source[index]);
  }
}

}  // namespace

SwiGluData GenerateSwiGluData(const ExpertConfig& config,
                              std::uint32_t seed) {
  config.Validate();
  std::mt19937 generator(seed);
  SwiGluData data;
  data.up1 = GenerateLinearWeights(config.hidden_dim, config.input_dim,
                                   config.DimsPerCiphertext(), generator);
  data.up2 = GenerateLinearWeights(config.hidden_dim, config.input_dim,
                                   config.DimsPerCiphertext(), generator);
  data.down = GenerateLinearWeights(config.output_dim, config.hidden_dim,
                                    config.DimsPerCiphertext(), generator);
  data.packed_inputs = GenerateExpertInputs(config, generator);
  return data;
}

class SwiGluExpert::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, ExpertConfig config)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)) {
    this->config.Validate();
  }

  void Prepare(const SwiGluData& data, int level) {
    if (prepared) return;
    if (level < 1) throw std::invalid_argument("SwiGLU input level is invalid");
    input_level = level;
    context->PrepareEvalMod();
    context->PrepareEvalSpecialFFT(
        static_cast<int>(config.num_slots), BootVariant::kImaginaryRemoving);
    const int fresh_level = context->boot_param_.GetEndLevel();
    const double fresh_scale = context->param_.GetScale(fresh_level);
    const double activation_range = config.activation_range;
    const auto coefficients = utils::ChebyshevCoefficients(
        config.polynomial_degree, -1.0, 1.0,
        [activation_range](double value) {
          const double original = activation_range * value;
          return original / (1.0 + std::exp(-original));
        });
    activation = std::make_unique<EvalPoly<Word>>(
        coefficients, fresh_level, fresh_scale, fresh_scale, true,
        /*preserve_degree=*/true);
    activation->Compile(context);

    auto normalized_up1 = data.up1;
    ScaleLinearWeights(normalized_up1, 1.0 / activation_range);
    up1 = std::make_unique<StreamingLinear>(
        context, interface, config, config.input_dim, config.hidden_dim,
        std::move(normalized_up1), input_level);
    up2 = std::make_unique<StreamingLinear>(
        context, interface, config, config.input_dim, config.hidden_dim,
        data.up2, input_level);
    activation_output_level =
        fresh_level - PolynomialDepth(config.polynomial_degree);
    gate_multiplication_level = CommonMultiplicationLevel(
        *context, activation_output_level, fresh_level);
    const int gate_level = gate_multiplication_level - 1;
    down = std::make_unique<StreamingLinear>(
        context, interface, config, config.hidden_dim, config.output_dim,
        data.down, gate_level);

    context->AddRequiredRotations(rotation_requests,
                                  static_cast<int>(config.num_slots));
    up1->AddRequiredRotations(rotation_requests);
    up2->AddRequiredRotations(rotation_requests);
    down->AddRequiredRotations(rotation_requests);
    interface.PrepareRotationKey(rotation_requests);
    prepared = true;
  }

  SwiGluResult Evaluate(const std::vector<Ct>& inputs) const {
    if (!prepared) throw std::logic_error("SwiGluExpert is not prepared");
    SwiGluResult result;
    cudaDeviceSynchronize();
    const auto wall_start = Clock::now();

    auto first = up1->Evaluate(inputs, result.timing.up1);
    auto second = up2->Evaluate(inputs, result.timing.up2);
    CopyCiphertexts(context, result.up1_output, first);
    CopyCiphertexts(context, result.up2_output, second);

    auto start = Clock::now();
    for (auto& value : first) {
      Ct refreshed;
      context->Boot(refreshed, value, interface.GetEvkMap());
      value = std::move(refreshed);
      ++result.timing.bootstraps;
    }
    for (auto& value : second) {
      Ct refreshed;
      context->Boot(refreshed, value, interface.GetEvkMap());
      value = std::move(refreshed);
      ++result.timing.bootstraps;
    }
    result.timing.bootstrap_ms = Milliseconds(start);
    CopyCiphertexts(context, result.up1_boot_output, first);
    CopyCiphertexts(context, result.up2_boot_output, second);

    start = Clock::now();
    for (auto& value : first) {
      Ct evaluated;
      activation->Evaluate(context, evaluated, value,
                           interface.GetMultiplicationKey());
      value = std::move(evaluated);
    }
    result.timing.activation_ms = Milliseconds(start);
    CopyCiphertexts(context, result.activation_output, first);

    start = Clock::now();
    std::vector<Ct> gate(first.size());
    for (std::size_t index = 0; index < gate.size(); ++index) {
      const int first_level = utils::Level(*context, first[index]);
      const int second_level = utils::Level(*context, second[index]);
      const int level =
          CommonMultiplicationLevel(*context, first_level, second_level);
      if (first_level != activation_output_level ||
          level != gate_multiplication_level) {
        throw std::logic_error("SwiGLU runtime level plan changed after Prepare");
      }
      context->AssertSameScale(first[index], second[index]);
      Ct product;
      context->MultUnsafe(product, first[index], second[index], level);
      context->RelinearizeRescale(gate[index], product,
                                  interface.GetMultiplicationKey());
      ++result.timing.ct_ct_multiplies;
    }
    result.timing.multiply_ms = Milliseconds(start);
    CopyCiphertexts(context, result.gate_output, gate);

    result.output = down->Evaluate(gate, result.timing.down);
    result.timing.core_ms =
        result.timing.up1.evaluate_ms + result.timing.up2.evaluate_ms +
        result.timing.bootstrap_ms + result.timing.activation_ms +
        result.timing.multiply_ms + result.timing.down.evaluate_ms;
    result.timing.wall_ms = Milliseconds(wall_start);
    return result;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  ExpertConfig config;
  int input_level = -1;
  int activation_output_level = -1;
  int gate_multiplication_level = -1;
  std::unique_ptr<EvalPoly<Word>> activation;
  std::unique_ptr<StreamingLinear> up1;
  std::unique_ptr<StreamingLinear> up2;
  std::unique_ptr<StreamingLinear> down;
  EvkRequest rotation_requests;
  bool prepared = false;
};

SwiGluExpert::SwiGluExpert(std::shared_ptr<BootContext<Word>> context,
                           UserInterface<Word>& interface,
                           ExpertConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config))) {}

SwiGluExpert::~SwiGluExpert() = default;
void SwiGluExpert::Prepare(const SwiGluData& data, int input_level) {
  impl_->Prepare(data, input_level);
}
SwiGluResult SwiGluExpert::Evaluate(const std::vector<Ct>& inputs) const {
  return impl_->Evaluate(inputs);
}
const EvkRequest& SwiGluExpert::RotationRequests() const {
  return impl_->rotation_requests;
}
int SwiGluExpert::InputLevel() const { return impl_->input_level; }
int SwiGluExpert::OutputLevel() const {
  return impl_->down ? impl_->down->OutputLevel() : -1;
}

}  // namespace cheddar::moe
