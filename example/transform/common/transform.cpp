#include "common/transform.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "extension/LinearTransform.h"

namespace cheddar::transform {
namespace {

std::pair<int, int> ChooseBsgs(const StripedMatrix& matrix) {
  int stride = 0;
  int max_rotation = 0;
  for (const auto& [rotation, unused] : matrix) {
    (void)unused;
    stride = std::gcd(stride, rotation);
    max_rotation = std::max(max_rotation, rotation);
  }
  if (stride == 0) {
    throw std::invalid_argument(
        "a prepared transform requires a non-zero rotation diagonal");
  }
  const int span = max_rotation / stride + 1;
  const int baby_steps =
      std::clamp(static_cast<int>(std::ceil(std::sqrt(span))), 1, 64);
  return {baby_steps, (span + baby_steps - 1) / baby_steps};
}

void CompleteMinKeySwitchingRotations(StripedMatrix& matrix) {
  int stride = 0;
  for (const auto& [rotation, unused] : matrix) {
    (void)unused;
    stride = std::gcd(stride, rotation);
  }
  const auto [baby_steps, giant_steps] = ChooseBsgs(matrix);
  const std::size_t slots = static_cast<std::size_t>(matrix.GetWidth());
  for (int baby = 0; baby < baby_steps; ++baby) {
    matrix.try_emplace(baby * stride, slots, Complex{0.0, 0.0});
  }
  const int giant_stride = baby_steps * stride;
  for (int giant = 0; giant < giant_steps; ++giant) {
    matrix.try_emplace(giant * giant_stride, slots, Complex{0.0, 0.0});
  }
}

}  // namespace

int Level(const Context<Word>& context, const Ct& value) {
  return context.param_.NPToLevel(value.GetNP());
}

MatrixBuilder::MatrixBuilder(std::size_t slots)
    : slots_(slots),
      matrix_(static_cast<int>(slots), static_cast<int>(slots)) {
  if (slots == 0) throw std::invalid_argument("matrix slots must be positive");
}

void MatrixBuilder::Add(std::size_t target, std::size_t source,
                        double coefficient) {
  if (target >= slots_ || source >= slots_) {
    throw std::out_of_range("prepared transform slot out of range");
  }
  if (coefficient == 0.0) return;
  const int diagonal =
      static_cast<int>((source + slots_ - target) % slots_);
  auto [entry, inserted] = matrix_.try_emplace(diagonal);
  if (inserted) entry->second.assign(slots_, Complex{0.0, 0.0});
  entry->second[target] += coefficient;
}

StripedMatrix MatrixBuilder::Finish() {
  if (matrix_.empty()) {
    matrix_[0].assign(slots_, Complex{0.0, 0.0});
  }
  return std::move(matrix_);
}

class PreparedTransform::Impl {
 public:
  Impl(ConstContextPtr<Word> context, StripedMatrix matrix, int input_level,
       bool rescale_output, double plaintext_scale, bool min_key_switching)
      : input_level(input_level),
        rescale_output(rescale_output),
        min_key_switching(min_key_switching) {
    if (!context || input_level < 0) {
      throw std::invalid_argument("invalid prepared transform context/level");
    }
    if (matrix.empty()) {
      throw std::invalid_argument("prepared transform cannot be empty");
    }
    if (plaintext_scale == 0.0) {
      plaintext_scale = context->param_.GetRescalePrimeProd(input_level);
    }
    if (!(plaintext_scale > 1.0)) {
      throw std::invalid_argument(
          "prepared transform plaintext scale must be a normal CKKS scale");
    }
    if (min_key_switching && matrix.size() > 1) {
      // MinKS composes rotations from one baby and one giant stride. Zero
      // diagonals complete those sequences without changing the transform.
      CompleteMinKeySwitchingRotations(matrix);
    }
    if (matrix.size() == 1 && matrix.begin()->first == 0) {
      diagonal = std::make_unique<Plaintext<Word>>();
      context->encoder_.Encode(*diagonal, input_level, plaintext_scale,
                               matrix.begin()->second);
    } else {
      const auto [baby_steps, giant_steps] = ChooseBsgs(matrix);
      transform = std::make_unique<LinearTransform<Word>>(
          context, matrix, input_level, plaintext_scale, baby_steps,
          giant_steps, 0, 0, rescale_output);
    }
  }

  int input_level;
  bool rescale_output;
  bool min_key_switching;
  std::unique_ptr<Plaintext<Word>> diagonal;
  std::unique_ptr<LinearTransform<Word>> transform;
};

PreparedTransform::PreparedTransform(ConstContextPtr<Word> context,
                                     StripedMatrix matrix, int input_level,
                                     bool rescale_output,
                                     double plaintext_scale,
                                     bool min_key_switching)
    : impl_(std::make_unique<Impl>(std::move(context), std::move(matrix),
                                   input_level, rescale_output,
                                   plaintext_scale, min_key_switching)) {}

PreparedTransform::~PreparedTransform() = default;

void PreparedTransform::AddRequiredRotations(EvkRequest& request) const {
  if (impl_->transform) {
    impl_->transform->AddRequiredRotations(request, impl_->min_key_switching);
  }
}

void PreparedTransform::Evaluate(ConstContextPtr<Word> context, Ct& result,
                                 const Ct& input,
                                 const EvkMap<Word>& keys) const {
  if (Level(*context, input) != impl_->input_level) {
    throw std::invalid_argument("prepared transform input level mismatch");
  }
  if (impl_->diagonal) {
    Ct product;
    context->Mult(product, input, *impl_->diagonal);
    if (impl_->rescale_output) {
      context->Rescale(result, product);
    } else {
      result = std::move(product);
    }
  } else {
    impl_->transform->Evaluate(context, result, input, keys,
                               impl_->min_key_switching);
  }
}

int PreparedTransform::InputLevel() const { return impl_->input_level; }

int PreparedTransform::OutputLevel() const {
  return impl_->input_level - (impl_->rescale_output ? 1 : 0);
}

}  // namespace cheddar::transform
