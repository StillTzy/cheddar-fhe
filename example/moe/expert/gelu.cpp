#include "gelu.h"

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

void CopyCiphertexts(std::shared_ptr<BootContext<RoutingWord>> context,
                     std::vector<Ciphertext<RoutingWord>>& destination,
                     const std::vector<Ciphertext<RoutingWord>>& source) {
  destination.resize(source.size());
  for (std::size_t index = 0; index < source.size(); ++index) {
    context->Copy(destination[index], source[index]);
  }
}

}  // namespace

GeluData GenerateGeluData(const ExpertConfig& config, std::uint32_t seed) {
  config.Validate();
  std::mt19937 generator(seed);
  GeluData data;
  data.w1 = GenerateLinearWeights(config.hidden_dim, config.input_dim,
                                  config.DimsPerCiphertext(), generator);
  data.w2 = GenerateLinearWeights(config.output_dim, config.hidden_dim,
                                  config.DimsPerCiphertext(), generator);
  data.packed_inputs = GenerateExpertInputs(config, generator);
  return data;
}

class GeluExpert::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, ExpertConfig config)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)) {
    this->config.Validate();
  }

  void Prepare(const GeluData& data, int level) {
    if (prepared) return;
    if (level < 1) throw std::invalid_argument("GELU input level is invalid");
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
          return 0.5 * original *
                 (1.0 + std::erf(original / std::sqrt(2.0)));
        });
    activation = std::make_unique<EvalPoly<Word>>(
        coefficients, fresh_level, fresh_scale, fresh_scale, true,
        /*preserve_degree=*/true);
    activation->Compile(context);

    auto normalized_w1 = data.w1;
    ScaleLinearWeights(normalized_w1, 1.0 / activation_range);
    w1 = std::make_unique<StreamingLinear>(
        context, interface, config, config.input_dim, config.hidden_dim,
        std::move(normalized_w1), input_level);
    const int activation_level = fresh_level - 7;
    w2 = std::make_unique<StreamingLinear>(
        context, interface, config, config.hidden_dim, config.output_dim,
        data.w2, activation_level);

    context->AddRequiredRotations(rotation_requests,
                                  static_cast<int>(config.num_slots));
    w1->AddRequiredRotations(rotation_requests);
    w2->AddRequiredRotations(rotation_requests);
    interface.PrepareRotationKey(rotation_requests);
    prepared = true;
  }

  GeluResult Evaluate(const std::vector<Ct>& inputs) const {
    if (!prepared) throw std::logic_error("GeluExpert is not prepared");
    GeluResult result;
    cudaDeviceSynchronize();
    const auto wall_start = Clock::now();

    auto hidden = w1->Evaluate(inputs, result.timing.w1);
    CopyCiphertexts(context, result.w1_output, hidden);

    auto start = Clock::now();
    for (auto& value : hidden) {
      Ct refreshed;
      context->Boot(refreshed, value, interface.GetEvkMap());
      value = std::move(refreshed);
      ++result.timing.bootstraps;
    }
    result.timing.bootstrap_ms = Milliseconds(start);
    CopyCiphertexts(context, result.boot_output, hidden);

    start = Clock::now();
    for (auto& value : hidden) {
      Ct evaluated;
      activation->Evaluate(context, evaluated, value,
                           interface.GetMultiplicationKey());
      value = std::move(evaluated);
    }
    result.timing.activation_ms = Milliseconds(start);
    CopyCiphertexts(context, result.activation_output, hidden);

    result.output = w2->Evaluate(hidden, result.timing.w2);
    result.timing.core_ms =
        result.timing.w1.evaluate_ms + result.timing.bootstrap_ms +
        result.timing.activation_ms + result.timing.w2.evaluate_ms;
    result.timing.wall_ms = Milliseconds(wall_start);
    return result;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  ExpertConfig config;
  int input_level = -1;
  std::unique_ptr<EvalPoly<Word>> activation;
  std::unique_ptr<StreamingLinear> w1;
  std::unique_ptr<StreamingLinear> w2;
  EvkRequest rotation_requests;
  bool prepared = false;
};

GeluExpert::GeluExpert(std::shared_ptr<BootContext<Word>> context,
                       UserInterface<Word>& interface, ExpertConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config))) {}

GeluExpert::~GeluExpert() = default;
void GeluExpert::Prepare(const GeluData& data, int input_level) {
  impl_->Prepare(data, input_level);
}
GeluResult GeluExpert::Evaluate(const std::vector<Ct>& inputs) const {
  return impl_->Evaluate(inputs);
}
const EvkRequest& GeluExpert::RotationRequests() const {
  return impl_->rotation_requests;
}
int GeluExpert::InputLevel() const { return impl_->input_level; }
int GeluExpert::OutputLevel() const {
  return impl_->w2 ? impl_->w2->OutputLevel() : -1;
}

}  // namespace cheddar::moe
