#include "utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "extension/LinearTransform.h"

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
  Impl(ConstContextPtr<Word> context, const StripedMatrix& matrix,
       int input_level)
      : input_level(input_level) {
    const auto [baby_steps, giant_steps] = ChooseBsgs(matrix);
    const double plaintext_scale =
        context->param_.GetRescalePrimeProd(input_level);
    transform = std::make_unique<LinearTransform<Word>>(
        context, matrix, input_level, plaintext_scale, baby_steps,
        giant_steps);
  }

  int input_level;
  std::unique_ptr<LinearTransform<Word>> transform;
};

PreparedTransform::PreparedTransform(ConstContextPtr<Word> context,
                                     StripedMatrix matrix, int input_level)
    : impl_(std::make_unique<Impl>(context, matrix, input_level)) {}

PreparedTransform::~PreparedTransform() = default;

void PreparedTransform::AddRequiredRotations(EvkRequest& request) const {
  impl_->transform->AddRequiredRotations(request);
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
  impl_->transform->Evaluate(context, result, input, keys);
}

CkksOps::CkksOps(ConstContextPtr<Word> context,
                 const UserInterface<Word>& interface)
    : context_(std::move(context)), interface_(interface) {}

void CkksOps::AddScalar(Ct& value, double scalar) const {
  const int level = Level(*context_, value);
  Constant<Word> encoded;
  context_->encoder_.EncodeConstant(encoded, level, value.GetScale(), scalar);
  Ct result;
  context_->Add(result, value, encoded);
  value = std::move(result);
}

void CkksOps::AddVector(Ct& value,
                        const std::vector<Complex>& message) const {
  Plaintext<Word> encoded;
  context_->encoder_.Encode(encoded, Level(*context_, value), value.GetScale(),
                            message);
  Ct result;
  context_->Add(result, value, encoded);
  value = std::move(result);
}

void CkksOps::Negate(Ct& value) const {
  Ct result;
  context_->Neg(result, value);
  value = std::move(result);
}

void CkksOps::MultiplyScalarAndRescale(Ct& value, double scalar) const {
  const int level = Level(*context_, value);
  Constant<Word> encoded;
  context_->encoder_.EncodeConstant(
      encoded, level, context_->param_.GetRescalePrimeProd(level), scalar);
  Ct product;
  context_->Mult(product, value, encoded);
  Ct result;
  context_->Rescale(result, product);
  value = std::move(result);
}

void CkksOps::MultiplyPlainAndRescale(
    Ct& value, const std::vector<Complex>& message) const {
  const int level = Level(*context_, value);
  Plaintext<Word> encoded;
  context_->encoder_.Encode(
      encoded, level, context_->param_.GetRescalePrimeProd(level), message);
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
    MultiplyScalarAndRescale(value, 1.0);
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

}  // namespace cheddar::moe::utils
