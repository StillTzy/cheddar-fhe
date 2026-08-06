#include "utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "extension/LinearTransform.h"
#include "extension/UnscaledLinearTransform.h"

namespace cheddar::moe::utils {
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
        "A Cheddar linear transform requires a non-zero rotation");
  }

  const int span = max_rotation / stride + 1;
  int baby_steps = static_cast<int>(std::ceil(std::sqrt(span)));
  baby_steps = std::clamp(baby_steps, 1, 64);
  const int giant_steps = (span + baby_steps - 1) / baby_steps;
  return {baby_steps, giant_steps};
}

}  // namespace

int Level(const Context<Word>& context, const Ct& value) {
  return context.param_.NPToLevel(value.GetNP());
}

MatrixBuilder::MatrixBuilder(int dimension) : matrix_(dimension, dimension) {}

void MatrixBuilder::Add(int target, int source, double coefficient) {
  if (coefficient == 0.0) return;
  const int dimension = matrix_.GetWidth();
  int diagonal = (source - target) % dimension;
  if (diagonal < 0) diagonal += dimension;
  auto [it, inserted] = matrix_.try_emplace(diagonal);
  if (inserted) it->second.assign(dimension, Complex{0.0, 0.0});
  it->second.at(target) += coefficient;
}

StripedMatrix MatrixBuilder::Finish() { return std::move(matrix_); }

class PreparedTransform::Impl {
 public:
  Impl(ConstContextPtr<Word> context, StripedMatrix matrix, int input_level,
       bool centered_min_key, bool rescale_output, double plaintext_scale)
      : input_level(input_level), rescale_output(rescale_output) {
    if (plaintext_scale == 0.0) {
      plaintext_scale = context->param_.GetRescalePrimeProd(input_level);
    }
    if (matrix.size() == 1 && matrix.begin()->first == 0) {
      diagonal_plaintext = std::make_unique<Plaintext<Word>>();
      context->encoder_.Encode(*diagonal_plaintext, input_level,
                               plaintext_scale, matrix.begin()->second);
      return;
    }
    if (centered_min_key) {
      centered_transform = std::make_unique<UnscaledLinearTransform<Word>>(
          context, std::move(matrix), input_level, plaintext_scale);
    } else {
      const auto [baby_steps, giant_steps] = ChooseBsgs(matrix);
      transform = std::make_unique<LinearTransform<Word>>(
          context, matrix, input_level, plaintext_scale, baby_steps,
          giant_steps, 0, 0, rescale_output);
    }
  }

  int input_level;
  bool rescale_output;
  std::unique_ptr<Plaintext<Word>> diagonal_plaintext;
  std::unique_ptr<LinearTransform<Word>> transform;
  std::unique_ptr<UnscaledLinearTransform<Word>> centered_transform;
};

PreparedTransform::PreparedTransform(ConstContextPtr<Word> context,
                                     StripedMatrix matrix, int input_level,
                                     bool centered_min_key,
                                     bool rescale_output,
                                     double plaintext_scale)
    : impl_(std::make_unique<Impl>(context, std::move(matrix), input_level,
                                   centered_min_key, rescale_output,
                                   plaintext_scale)) {}

PreparedTransform::~PreparedTransform() = default;

void PreparedTransform::AddRequiredRotations(EvkRequest& request) const {
  if (impl_->diagonal_plaintext) {
    return;
  } else if (impl_->centered_transform) {
    impl_->centered_transform->AddRequiredRotations(request);
  } else {
    impl_->transform->AddRequiredRotations(request);
  }
}

void PreparedTransform::Evaluate(ConstContextPtr<Word> context, Ct& result,
                                 const Ct& input,
                                 const EvkMap<Word>& keys) const {
  if (Level(*context, input) != impl_->input_level) {
    throw std::invalid_argument(
        "Linear transform input level mismatch: expected " +
        std::to_string(impl_->input_level) + ", got " +
        std::to_string(Level(*context, input)));
  }
  if (impl_->diagonal_plaintext) {
    Ct product;
    context->Mult(product, input, *impl_->diagonal_plaintext);
    if (impl_->rescale_output) {
      context->Rescale(result, product);
    } else {
      result = std::move(product);
    }
  } else if (impl_->centered_transform) {
    Ct unscaled;
    impl_->centered_transform->Evaluate(context, unscaled, input, keys);
    if (impl_->rescale_output) {
      context->Rescale(result, unscaled);
    } else {
      result = std::move(unscaled);
    }
  } else {
    impl_->transform->Evaluate(context, result, input, keys);
  }
}

CkksOps::CkksOps(ConstContextPtr<Word> context,
                 const UserInterface<Word>& interface)
    : context_(std::move(context)), interface_(interface) {}

void CkksOps::PrepareLevelDownConstants(int maximum_level) {
  if (maximum_level < 0 || maximum_level > context_->param_.max_level_) {
    throw std::invalid_argument("Invalid maximum level-down level");
  }
  for (int level = 1; level <= maximum_level; ++level) {
    if (level_down_constants_.count(level) != 0) continue;
    context_->encoder_.EncodeConstant(
        level_down_constants_[level], level,
        context_->param_.GetRescalePrimeProd(level), 1.0);
  }
}

void CkksOps::AddScalar(Ct& value, const Constant<Word>& encoded) const {
  Ct result;
  context_->Add(result, value, encoded);
  value = std::move(result);
}

void CkksOps::AddVector(Ct& value, const Plaintext<Word>& encoded) const {
  Ct result;
  context_->Add(result, value, encoded);
  value = std::move(result);
}

void CkksOps::Negate(Ct& value) const {
  Ct result;
  context_->Neg(result, value);
  value = std::move(result);
}

void CkksOps::MultiplyScalarAndRescale(
    Ct& value, const Constant<Word>& encoded) const {
  Ct product;
  context_->Mult(product, value, encoded);
  Ct result;
  context_->Rescale(result, product);
  value = std::move(result);
}

void CkksOps::MultiplyPlainAndRescale(
    Ct& value, const Plaintext<Word>& encoded) const {
  Ct product;
  context_->Mult(product, value, encoded);
  Ct result;
  context_->Rescale(result, product);
  value = std::move(result);
}

void CkksOps::LevelDownInplace(Ct& value, int target_level) const {
  const int current_level = Level(*context_, value);
  if (current_level < target_level) {
    throw std::invalid_argument("Cannot raise ciphertext level from " +
                                std::to_string(current_level) + " to " +
                                std::to_string(target_level));
  }
  while (Level(*context_, value) > target_level) {
    const int level = Level(*context_, value);
    const auto encoded = level_down_constants_.find(level);
    if (encoded == level_down_constants_.end()) {
      throw std::logic_error(
          "Level-down scalar was not prepared for input level " +
          std::to_string(level));
    }
    MultiplyScalarAndRescale(value, encoded->second);
  }
}

void CkksOps::Accumulate(Ct& accumulator, std::uint8_t& initialized,
                         Ct contribution) const {
  if (!initialized) {
    accumulator = std::move(contribution);
    initialized = 1;
    return;
  }
  Ct result;
  context_->Add(result, accumulator, contribution);
  accumulator = std::move(result);
}

void CkksOps::AddReplicationRotations(EvkRequest& request,
                                      std::size_t num_slots,
                                      std::size_t rows,
                                      std::size_t columns, int level) const {
  for (std::size_t step = columns; step < rows * columns; step *= 2) {
    request.AddRequest(static_cast<int>(num_slots - step), level);
  }
  for (std::size_t step = 1; step < columns; step *= 2) {
    request.AddRequest(static_cast<int>(num_slots - step), level);
  }
}

void CkksOps::Replicate(Ct& value, std::size_t num_slots,
                        std::size_t first_step, std::size_t limit) const {
  for (std::size_t step = first_step; step < limit; step *= 2) {
    const int rotation = static_cast<int>(num_slots - step);
    Ct rotated;
    context_->HRot(rotated, value, interface_.GetRotationKey(rotation),
                   rotation);
    Ct sum;
    context_->Add(sum, value, rotated);
    value = std::move(sum);
  }
}

std::vector<Complex> ApplyPlain(const StripedMatrix& matrix,
                                const std::vector<Complex>& input) {
  std::vector<Complex> output(input.size(), Complex{0.0, 0.0});
  const int dimension = matrix.GetWidth();
  for (const auto& [diagonal, values] : matrix) {
    for (int target = 0; target < dimension; ++target) {
      output[target] +=
          values[target] * input[(target + diagonal) % dimension];
    }
  }
  return output;
}

std::vector<Complex> ReplicatePlain(std::vector<Complex> value,
                                    std::size_t first_step,
                                    std::size_t limit) {
  const std::size_t dimension = value.size();
  for (std::size_t step = first_step; step < limit; step *= 2) {
    const std::size_t rotation = dimension - step;
    std::vector<Complex> next(dimension);
    for (std::size_t index = 0; index < dimension; ++index) {
      next[index] = value[index] + value[(index + rotation) % dimension];
    }
    value = std::move(next);
  }
  return value;
}

std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function) {
  if (degree < 0 || !(range_max > range_min)) {
    throw std::invalid_argument("Invalid Chebyshev approximation domain");
  }
  const int count = degree + 1;
  const double midpoint = 0.5 * (range_min + range_max);
  const double radius = 0.5 * (range_max - range_min);
  std::vector<double> samples(count);
  for (int node = 0; node < count; ++node) {
    const double angle =
        M_PI * (static_cast<double>(node) + 0.5) / count;
    samples[node] = function(midpoint + radius * std::cos(angle));
  }
  std::vector<double> coefficients(count, 0.0);
  for (int term = 0; term < count; ++term) {
    for (int node = 0; node < count; ++node) {
      coefficients[term] +=
          samples[node] *
          std::cos(M_PI * term * (static_cast<double>(node) + 0.5) /
                   count);
    }
    coefficients[term] *= 2.0 / count;
  }
  coefficients[0] *= 0.5;
  return coefficients;
}

}  // namespace cheddar::moe::utils
