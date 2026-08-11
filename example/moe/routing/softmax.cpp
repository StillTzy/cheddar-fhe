#include "softmax.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include "extension/EvalPoly.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

using Clock = std::chrono::steady_clock;
using Ct = Ciphertext<RoutingWord>;

double InverseNormalCdf(double probability) {
  const double p = std::clamp(probability, 1e-10, 1.0 - 1e-10);
  constexpr double a1 = -3.969683028665376e+01;
  constexpr double a2 = 2.209460984245205e+02;
  constexpr double a3 = -2.759285104469687e+02;
  constexpr double a4 = 1.383577518672690e+02;
  constexpr double a5 = -3.066479806614716e+01;
  constexpr double a6 = 2.506628277459239e+00;
  constexpr double b1 = -5.447609879822406e+01;
  constexpr double b2 = 1.615858368580409e+02;
  constexpr double b3 = -1.556989798598866e+02;
  constexpr double b4 = 6.680131188771972e+01;
  constexpr double b5 = -1.328068155288572e+01;
  constexpr double c1 = -7.784894002430293e-03;
  constexpr double c2 = -3.223964580411365e-01;
  constexpr double c3 = -2.400758277161838e+00;
  constexpr double c4 = -2.549732539343734e+00;
  constexpr double c5 = 4.374664141464968e+00;
  constexpr double c6 = 2.938163982698783e+00;
  constexpr double d1 = 7.784695709041462e-03;
  constexpr double d2 = 3.224671290700398e-01;
  constexpr double d3 = 2.445134137142996e+00;
  constexpr double d4 = 3.754408661907416e+00;
  constexpr double p_low = 0.02425;
  constexpr double p_high = 1.0 - p_low;

  if (p < p_low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (p <= p_high) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
         ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

struct SumRange {
  double lo;
  double hi;
};

SumRange EstimateRawPhase1Sum(const SoftmaxConfig& config) {
  const double lambda = 8.0 * 2.0;
  const double mean =
      (config.prior_mean - config.input_center) / config.input_scale_divisor;
  const double sigma =
      std::sqrt(config.prior_variance) / config.input_scale_divisor;
  const double sigma_ln = lambda * sigma;
  const double mean_ln = lambda * mean;
  const double exp_sigma_sq = std::exp(sigma_ln * sigma_ln);
  const double expected_y =
      std::exp(mean_ln + sigma_ln * sigma_ln / 2.0);
  const double variance_y =
      (exp_sigma_sq - 1.0) *
      std::exp(2.0 * mean_ln + sigma_ln * sigma_ln);
  const double expected_sum = config.SemanticExperts() * expected_y;
  const double variance_sum = config.SemanticExperts() * variance_y;
  const double sigma_sum_sq =
      std::log(variance_sum / (expected_sum * expected_sum) + 1.0);
  const double mean_sum = std::log(expected_sum) - sigma_sum_sq / 2.0;
  const double sigma_sum = std::sqrt(sigma_sum_sq);
  return {
      std::exp(mean_sum +
               sigma_sum * InverseNormalCdf(1.0 - config.probability)),
      std::exp(mean_sum + sigma_sum * InverseNormalCdf(config.probability)),
  };
}

double Milliseconds(Clock::time_point start) {
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

}  // namespace

std::size_t SoftmaxConfig::GroupStride() const {
  return num_slots / num_experts;
}

std::size_t SoftmaxConfig::SemanticExperts() const {
  return semantic_num_experts == 0 ? num_experts : semantic_num_experts;
}

void SoftmaxConfig::Validate() const {
  if (num_experts < 2 || (num_experts & (num_experts - 1)) != 0) {
    throw std::invalid_argument("Softmax num_experts must be a power of two");
  }
  if (num_slots == 0 || num_slots % num_experts != 0) {
    throw std::invalid_argument("Softmax slots must be divisible by experts");
  }
  if (SemanticExperts() == 0 || SemanticExperts() > num_experts) {
    throw std::invalid_argument(
        "Softmax semantic experts must fit the physical expert layout");
  }
  if (exp_degree != 15) {
    throw std::invalid_argument("The HE_EXP1 port requires degree 15");
  }
  if (goldschmidt_iterations <= 0 || inverse_level_threshold < 0) {
    throw std::invalid_argument("Invalid Goldschmidt configuration");
  }
  if (!(input_scale_divisor > 0.0) || !(target_bound > 0.0) ||
      !(probability > 0.0 && probability < 1.0) ||
      !(prior_variance > 0.0)) {
    throw std::invalid_argument("Invalid HE_EXP1 range configuration");
  }
}

std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function) {
  return utils::ChebyshevCoefficients(degree, range_min, range_max, function);
}

double SelectSoftmaxC0(const SoftmaxConfig& config) {
  config.Validate();
  const SumRange range = EstimateRawPhase1Sum(config);
  const double value =
      std::sqrt(config.target_bound / range.hi);
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::runtime_error("HE_EXP1 c0 selection produced a nonfinite value");
  }
  return value;
}

class GroupedSoftmax::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, SoftmaxConfig config)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        ops(this->context, interface),
        c0(SelectSoftmaxC0(this->config)) {
    this->config.Validate();
  }

  void Prepare(int level, double scale) {
    if (prepared) {
      if (level != input_level || scale != input_scale) {
        throw std::invalid_argument(
            "GroupedSoftmax cannot be prepared at two metadata shapes");
      }
      return;
    }
    if (level < 6 || !(scale > 0.0)) {
      throw std::invalid_argument("Insufficient HE_EXP1 input metadata");
    }
    input_level = level;
    input_scale = scale;
    ops.PrepareLevelDownConstants(input_level);
    context->PrepareEvalMod();
    context->PrepareEvalSpecialFFT(
        static_cast<int>(config.num_slots), BootVariant::kImaginaryRemoving);

    const int polynomial_level = input_level - 1;
    const auto coefficients = ChebyshevCoefficients(
        config.exp_degree, -1.0, 1.0,
        [this](double value) { return c0 * std::exp(8.0 * value); });
    exp = std::make_unique<EvalPoly<Word>>(coefficients, polynomial_level,
                                           input_scale, input_scale, true);
    exp->Compile(context);

    context->encoder_.EncodeConstant(
        preprocess_scale_, input_level,
        context->param_.GetRescalePrimeProd(input_level),
        1.0 / config.input_scale_divisor);

    const int active_mask_levels =
        config.SemanticExperts() == config.num_experts ? 0 : 1;
    const int phase1_unmasked_z_level = input_level - 1 - 4 - 1;
    if (active_mask_levels != 0) {
      std::vector<Complex> mask(config.num_slots, Complex{0.0, 0.0});
      for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
        const std::size_t first = expert * config.GroupStride();
        std::fill_n(mask.begin() + first, config.GroupStride(),
                    Complex{1.0, 0.0});
      }
      context->encoder_.Encode(
          active_expert_mask_, phase1_unmasked_z_level,
          context->param_.GetRescalePrimeProd(phase1_unmasked_z_level), mask);
    }
    const int phase1_z_level = phase1_unmasked_z_level - active_mask_levels;
    const SumRange raw = EstimateRawPhase1Sum(config);
    const double c0_squared = c0 * c0;
    const SumRange phase1_range{
        std::max(raw.lo * c0_squared * 0.5, 1e-4),
        raw.hi * c0_squared * 1.25,
    };
    const double phase1_z_scale =
        input_scale * input_scale /
        context->param_.GetRescalePrimeProd(phase1_unmasked_z_level + 1);
    phase1_inverse_ =
        PrepareInverse(phase1_z_level, phase1_z_scale, phase1_range);
    const int phase1_inverse_level = phase1_inverse_.output_level;
    const int phase1_output_level =
        std::min(phase1_z_level, phase1_inverse_level) - 1;
    const double phase1_output_scale =
        phase1_z_scale * phase1_inverse_.output_scale /
        context->param_.GetRescalePrimeProd(phase1_output_level + 1);
    const int phase2_z_level = phase1_output_level - 1;
    const double phase2_z_scale =
        phase1_output_scale * phase1_output_scale /
        context->param_.GetRescalePrimeProd(phase1_output_level);
    const SumRange phase2_range{
        0.8 / static_cast<double>(config.SemanticExperts()), 1.2};
    phase2_inverse_ =
        PrepareInverse(phase2_z_level, phase2_z_scale, phase2_range);
    const int phase2_inverse_level = phase2_inverse_.output_level;
    output_level = std::min(phase2_z_level, phase2_inverse_level) - 1;
    if (output_level < 1) {
      throw std::invalid_argument("HE_EXP1 schedule leaves no cube-transform level");
    }

    context->AddRequiredRotations(rotation_requests,
                                  static_cast<int>(config.num_slots));
    for (std::size_t step = config.GroupStride(); step < config.num_slots;
         step *= 2) {
      rotation_requests.AddRequest(static_cast<int>(step), input_level);
    }
    interface.PrepareRotationKey(rotation_requests);
    prepared = true;
  }

  SoftmaxResult Evaluate(const Ct& input) const {
    if (!prepared) {
      throw std::logic_error("GroupedSoftmax::Prepare must be called first");
    }
    if (utils::Level(*context, input) != input_level) {
      throw std::invalid_argument("GroupedSoftmax input level mismatch");
    }

    SoftmaxResult result;
    result.c0 = c0;
    cudaDeviceSynchronize();
    const auto total_start = Clock::now();

    auto start = Clock::now();
    Ct scaled;
    context->Copy(scaled, input);
    ops.MultiplyScalarAndRescale(scaled, preprocess_scale_);
    result.timing.preprocess_ms += Milliseconds(start);

    start = Clock::now();
    Ct z;
    exp->Evaluate(context, z, scaled, interface.GetMultiplicationKey());
    z = Multiply(z, z, result.timing);
    ApplyActiveExpertMask(z);
    result.timing.exp_ms += Milliseconds(start);

    start = Clock::now();
    Ct sum = Reduce(z, result.timing);
    result.timing.reduce_ms += Milliseconds(start);

    start = Clock::now();
    Ct inverse = Inverse(sum, phase1_inverse_, result.timing);
    result.timing.inverse_ms += Milliseconds(start);

    start = Clock::now();
    Ct normalized = Multiply(z, inverse, result.timing);
    result.timing.normalize_ms += Milliseconds(start);

    start = Clock::now();
    z = Multiply(normalized, normalized, result.timing);
    result.timing.exp_ms += Milliseconds(start);

    start = Clock::now();
    sum = Reduce(z, result.timing);
    result.timing.reduce_ms += Milliseconds(start);

    start = Clock::now();
    inverse = Inverse(sum, phase2_inverse_, result.timing);
    result.timing.inverse_ms += Milliseconds(start);

    start = Clock::now();
    result.output = Multiply(z, inverse, result.timing);
    result.timing.normalize_ms += Milliseconds(start);
    result.output_level = utils::Level(*context, result.output);
    result.timing.total_ms = Milliseconds(total_start);
    return result;
  }

  Ct Reduce(const Ct& input, SoftmaxBreakdown& timing) const {
    Ct sum;
    context->Copy(sum, input);
    for (std::size_t step = config.GroupStride(); step < config.num_slots;
         step *= 2) {
      Ct rotated;
      context->HRot(rotated, sum,
                    interface.GetRotationKey(static_cast<int>(step)),
                    static_cast<int>(step));
      Ct next;
      context->Add(next, sum, rotated);
      sum = std::move(next);
      ++timing.rotations;
    }
    return sum;
  }

  void ApplyActiveExpertMask(Ct& value) const {
    if (config.SemanticExperts() == config.num_experts) return;
    ops.MultiplyPlainAndRescale(value, active_expert_mask_);
  }

  Ct Multiply(const Ct& left, const Ct& right,
              SoftmaxBreakdown& timing) const {
    const int left_level = utils::Level(*context, left);
    const int right_level = utils::Level(*context, right);
    const int level = std::min(left_level, right_level);

    const Ct* aligned_left = &left;
    const Ct* aligned_right = &right;
    Ct lowered_left;
    Ct lowered_right;
    if (!context->IsMultUnsafeCompatible(left_level, level)) {
      context->Copy(lowered_left, left);
      ops.LevelDownInplace(lowered_left, level);
      aligned_left = &lowered_left;
    }
    if (!context->IsMultUnsafeCompatible(right_level, level)) {
      context->Copy(lowered_right, right);
      ops.LevelDownInplace(lowered_right, level);
      aligned_right = &lowered_right;
    }

    Ct product;
    context->MultUnsafe(product, *aligned_left, *aligned_right, level);
    Ct result;
    context->RelinearizeRescale(result, product,
                                interface.GetMultiplicationKey());
    ++timing.ct_ct_multiplies;
    return result;
  }

  void Bootstrap(Ct& value, SoftmaxBreakdown& timing) const {
    Ct refreshed;
    context->Boot(refreshed, value, interface.GetEvkMap());
    value = std::move(refreshed);
    ++timing.bootstraps;
  }

  struct PreparedRefresh {
    std::optional<Constant<Word>> before_boot;
    std::optional<Constant<Word>> after_boot;
  };

  struct PreparedInverseIteration {
    bool refresh = false;
    PreparedRefresh bn;
    PreparedRefresh an;
    Constant<Word> add_two;
  };

  struct PreparedInversePlan {
    Constant<Word> initial_scaling;
    std::vector<PreparedInverseIteration> iterations;
    Constant<Word> final_scaling;
    int input_level = -1;
    int output_level = -1;
    double input_scale = 0.0;
    double output_scale = 0.0;
  };

  Constant<Word> EncodeMultiplyScalar(int level, double scalar) const {
    if (level <= 0) {
      throw std::invalid_argument(
          "Softmax scalar multiplication has no rescale level");
    }
    Constant<Word> encoded;
    context->encoder_.EncodeConstant(
        encoded, level, context->param_.GetRescalePrimeProd(level), scalar);
    return encoded;
  }

  PreparedRefresh PrepareRefresh(int& level, double& scale,
                                 double factor) const {
    PreparedRefresh result;
    if (factor > 1.0) {
      result.before_boot = EncodeMultiplyScalar(level, 1.0 / factor);
      --level;
    }
    level = context->boot_param_.GetEndLevel();
    scale = context->param_.GetScale(level);
    if (factor > 1.0) {
      result.after_boot = EncodeMultiplyScalar(level, factor);
      --level;
    }
    return result;
  }

  void RefreshWithScaling(Ct& value, const PreparedRefresh& prepared,
                          SoftmaxBreakdown& timing) const {
    if (prepared.before_boot) {
      ops.MultiplyScalarAndRescale(value, *prepared.before_boot);
    }
    Bootstrap(value, timing);
    if (prepared.after_boot) {
      ops.MultiplyScalarAndRescale(value, *prepared.after_boot);
    }
  }

  PreparedInversePlan PrepareInverse(int input_level, double input_scale,
                                     SumRange range) const {
    PreparedInversePlan plan;
    plan.input_level = input_level;
    plan.input_scale = input_scale;
    const double initial_scaling = 2.0 / (range.lo + range.hi);
    plan.initial_scaling =
        EncodeMultiplyScalar(input_level, initial_scaling);
    int bn_level = input_level - 1;
    double bn_scale = input_scale;
    int an_level = -1;
    double an_scale = 0.0;
    double simulated_an = 1.0;
    double simulated_bn = range.lo * initial_scaling;
    plan.iterations.reserve(config.goldschmidt_iterations);
    for (int iteration = 0; iteration < config.goldschmidt_iterations;
         ++iteration) {
      const double factor = 2.0 - simulated_bn;
      const double predicted_bn = simulated_bn * factor;
      const double predicted_an =
          iteration == 0 ? factor : simulated_an * factor;
      const double bn_desired = std::abs(predicted_bn) * 16.0;
      const double bn_factor =
          bn_desired <= 1.0
              ? 1.0
              : std::exp2(std::ceil(std::log2(bn_desired)));
      const double an_factor =
          std::abs(predicted_an) <= 1.0
              ? 1.0
              : std::exp2(std::ceil(std::log2(std::abs(predicted_an))));
      int headroom = bn_factor > 1.0 ? 1 : 0;
      if (iteration > 0 && an_factor > 1.0) ++headroom;

      PreparedInverseIteration prepared;
      if (bn_level <= config.inverse_level_threshold + headroom) {
        prepared.refresh = true;
        prepared.bn = PrepareRefresh(bn_level, bn_scale, bn_factor);
        if (iteration > 0) {
          prepared.an = PrepareRefresh(an_level, an_scale, an_factor);
        }
      }
      context->encoder_.EncodeConstant(prepared.add_two, bn_level, bn_scale,
                                       2.0);
      const int correction_level = bn_level;
      const double correction_scale = bn_scale;
      --bn_level;
      bn_scale = correction_scale * correction_scale /
                 context->param_.GetRescalePrimeProd(correction_level);
      if (iteration == 0) {
        an_level = correction_level;
        an_scale = correction_scale;
      } else {
        const int product_level = std::min(an_level, correction_level);
        an_level = product_level - 1;
        an_scale = an_scale * correction_scale /
                   context->param_.GetRescalePrimeProd(product_level);
      }
      plan.iterations.push_back(std::move(prepared));
      simulated_an = predicted_an;
      simulated_bn = predicted_bn;
    }
    plan.final_scaling = EncodeMultiplyScalar(an_level, initial_scaling);
    plan.output_level = an_level - 1;
    plan.output_scale = an_scale;
    return plan;
  }

  Ct Inverse(const Ct& input, const PreparedInversePlan& plan,
             SoftmaxBreakdown& timing) const {
    if (utils::Level(*context, input) != plan.input_level) {
      throw std::invalid_argument("Softmax inverse input level mismatch");
    }
    context->AssertSameScale(input, plan.input_scale);
    Ct bn;
    context->Copy(bn, input);
    ops.MultiplyScalarAndRescale(bn, plan.initial_scaling);

    Ct an;
    bool has_an = false;
    for (int iteration = 0; iteration < config.goldschmidt_iterations;
         ++iteration) {
      const auto& prepared = plan.iterations.at(iteration);
      if (prepared.refresh) {
        RefreshWithScaling(bn, prepared.bn, timing);
        if (iteration > 0) RefreshWithScaling(an, prepared.an, timing);
      }

      Ct negated;
      context->Neg(negated, bn);
      Ct correction = std::move(negated);
      ops.AddScalar(correction, prepared.add_two);
      Ct next_bn = Multiply(bn, correction, timing);
      if (iteration == 0) {
        an = std::move(correction);
        has_an = true;
      } else {
        an = Multiply(an, correction, timing);
      }
      bn = std::move(next_bn);
    }
    if (!has_an) throw std::logic_error("Goldschmidt produced no numerator");
    ops.MultiplyScalarAndRescale(an, plan.final_scaling);
    return an;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  SoftmaxConfig config;
  utils::CkksOps ops;
  Constant<Word> preprocess_scale_;
  Plaintext<Word> active_expert_mask_;
  PreparedInversePlan phase1_inverse_;
  PreparedInversePlan phase2_inverse_;
  double c0;
  int input_level = -1;
  int output_level = -1;
  double input_scale = 0.0;
  std::unique_ptr<EvalPoly<Word>> exp;
  EvkRequest rotation_requests;
  bool prepared = false;
};

GroupedSoftmax::GroupedSoftmax(std::shared_ptr<BootContext<Word>> context,
                               UserInterface<Word>& interface,
                               SoftmaxConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config))) {}

GroupedSoftmax::~GroupedSoftmax() = default;

void GroupedSoftmax::Prepare(int input_level, double input_scale) {
  impl_->Prepare(input_level, input_scale);
}

SoftmaxResult GroupedSoftmax::Evaluate(const Ct& input) const {
  return impl_->Evaluate(input);
}

const EvkRequest& GroupedSoftmax::RotationRequests() const {
  return impl_->rotation_requests;
}

double GroupedSoftmax::C0() const { return impl_->c0; }
int GroupedSoftmax::InputLevel() const { return impl_->input_level; }
int GroupedSoftmax::OutputLevel() const { return impl_->output_level; }

}  // namespace cheddar::moe
