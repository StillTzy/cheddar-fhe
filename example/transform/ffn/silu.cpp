#include "ffn/silu.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "common/numerical.h"
#include "extension/EvalPoly.h"

namespace cheddar::transform {

class Silu::Impl {
 public:
  Impl(ConstContextPtr<Word> context, UserInterface<Word>& interface)
      : context(std::move(context)), interface(interface) {
    if (!this->context) throw std::invalid_argument("SiLU context is null");
  }

  void Prepare(double range, int degree, int level, double scale,
               double target_scale) {
    if (!(range > 0.0) || (degree != 15 && degree != 31) || level < 7 ||
        !(scale > 1.0)) {
      throw std::invalid_argument("invalid SiLU preparation contract");
    }
    const auto coefficients = ChebyshevCoefficients(
        degree, -1.0, 1.0, [range](double normalized) {
          const double value = range * normalized;
          return value / (1.0 + std::exp(-value));
        });
    if (target_scale == 0.0) target_scale = scale;
    if (!(target_scale > 1.0)) {
      throw std::invalid_argument("invalid SiLU output scale");
    }
    polynomial = std::make_unique<EvalPoly<Word>>(
        coefficients, level, scale, target_scale, true,
        /*preserve_degree=*/true);
    polynomial->Compile(context);
    activation_range = range;
    input_level = level;
    input_scale = scale;
    output_level = level - (degree == 15 ? 4 : 5);
    prepared = true;
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& values) const {
    if (!prepared) throw std::logic_error("SiLU is not prepared");
    std::vector<Ct> result(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
      if (Level(*context, values[index]) != input_level) {
        throw std::invalid_argument("SiLU input level mismatch");
      }
      polynomial->Evaluate(context, result[index], values[index],
                           interface.GetMultiplicationKey());
      if (index == 0) output_level = Level(*context, result[index]);
    }
    return result;
  }

  ConstContextPtr<Word> context;
  UserInterface<Word>& interface;
  std::unique_ptr<EvalPoly<Word>> polynomial;
  double activation_range = 0.0;
  double input_scale = 0.0;
  int input_level = -1;
  mutable int output_level = -1;
  bool prepared = false;
};

Silu::Silu(ConstContextPtr<Word> context, UserInterface<Word>& interface)
    : impl_(std::make_unique<Impl>(std::move(context), interface)) {}

Silu::~Silu() = default;

void Silu::Prepare(double activation_range, int degree, int input_level,
                   double input_scale, double output_scale) {
  impl_->Prepare(activation_range, degree, input_level, input_scale,
                 output_scale);
}

std::vector<Ct> Silu::EvaluateNormalized(
    const std::vector<Ct>& normalized) const {
  return impl_->Evaluate(normalized);
}

int Silu::InputLevel() const { return impl_->input_level; }

int Silu::OutputLevel() const { return impl_->output_level; }

double Silu::ActivationRange() const { return impl_->activation_range; }

GatedMultiply::GatedMultiply(ConstContextPtr<Word> context,
                             UserInterface<Word>& interface)
    : context_(std::move(context)), interface_(interface) {
  if (!context_) throw std::invalid_argument("gated multiply context is null");
}

void GatedMultiply::Prepare(int activation_level, int up_level) {
  if (activation_level < 1 || up_level < 1) {
    throw std::invalid_argument("gated multiply input level is too low");
  }
  activation_level_ = activation_level;
  up_level_ = up_level;
  prepared_ = true;
}

std::vector<Ct> GatedMultiply::Evaluate(
    const std::vector<Ct>& activation, const std::vector<Ct>& up) const {
  if (!prepared_) throw std::logic_error("gated multiply is not prepared");
  if (activation.size() != up.size()) {
    throw std::invalid_argument("gated multiply ciphertext count mismatch");
  }
  std::vector<Ct> result(activation.size());
  for (std::size_t index = 0; index < activation.size(); ++index) {
    if (Level(*context_, activation[index]) != activation_level_ ||
        Level(*context_, up[index]) != up_level_) {
      throw std::invalid_argument("gated multiply input level mismatch");
    }
    Ct product;
    context_->MultUnsafe(product, activation[index], up[index],
                         std::min(activation_level_, up_level_));
    context_->RelinearizeRescale(result[index], product,
                                 interface_.GetMultiplicationKey());
  }
  return result;
}

int GatedMultiply::OutputLevel() const {
  return std::min(activation_level_, up_level_) - 1;
}

}  // namespace cheddar::transform
