#include "extension/jiang/JiangColumnPacking.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cheddar::jiang {

std::size_t ColumnPackedSlot(std::size_t row, std::size_t column,
                             std::size_t dimension) {
  if (row >= dimension || column >= dimension) {
    throw std::out_of_range("Jiang column-packed coordinate out of range");
  }
  return row + dimension * column;
}

template <typename word>
class JiangColumnPackingEngine<word>::Impl {
 public:
  using Pt = Plaintext<word>;

  Impl(ConstContextPtr<word> context, std::size_t dimension, std::size_t slots,
       int input_level)
      : dimension(dimension),
        slots(slots),
        period(dimension * dimension),
        lanes(period == 0 ? 0 : slots / period),
        input_level(input_level) {
    if (!context || dimension == 0 || slots == 0 || period > slots ||
        slots % period != 0 || input_level < 2) {
      throw std::invalid_argument(
          "JiangColumnPackingEngine has invalid dimensions or level");
    }
    powers.resize(dimension);
    // Match Context::LevelDown's encoded-one scale so power zero and the
    // masked/rotated powers naturally have identical scales after rescaling.
    const double mask_scale = context->param_.GetScale(input_level);
    for (std::size_t power = 1; power < dimension; ++power) {
      std::vector<Complex> left_nonwrap(slots, Complex{0.0, 0.0});
      std::vector<Complex> left_wrap(slots, Complex{0.0, 0.0});
      std::vector<Complex> right_nonwrap(slots, Complex{0.0, 0.0});
      std::vector<Complex> right_wrap(slots, Complex{0.0, 0.0});
      for (std::size_t base = 0; base < slots; base += period) {
        for (std::size_t row = 0; row < dimension; ++row) {
          for (std::size_t column = 0; column < dimension; ++column) {
            const std::size_t slot =
                base + ColumnPackedSlot(row, column, dimension);
            (column + power < dimension ? left_nonwrap : left_wrap)[slot] = 1.0;
            (row + power < dimension ? right_nonwrap : right_wrap)[slot] = 1.0;
          }
        }
      }
      auto& masks = powers[power];
      context->encoder_.Encode(masks.left_nonwrap, input_level, mask_scale,
                               left_nonwrap);
      context->encoder_.Encode(masks.left_wrap, input_level, mask_scale,
                               left_wrap);
      context->encoder_.Encode(masks.right_nonwrap, input_level, mask_scale,
                               right_nonwrap);
      context->encoder_.Encode(masks.right_wrap, input_level, mask_scale,
                               right_wrap);
    }
  }

  struct PowerMasks {
    Pt left_nonwrap;
    Pt left_wrap;
    Pt right_nonwrap;
    Pt right_wrap;
  };

  std::size_t dimension;
  std::size_t slots;
  std::size_t period;
  std::size_t lanes;
  int input_level;
  std::vector<PowerMasks> powers;
};

template <typename word>
JiangColumnPackingEngine<word>::JiangColumnPackingEngine(
    ConstContextPtr<word> context, std::size_t dimension, std::size_t num_slots,
    int prepared_input_level)
    : impl_(std::make_unique<Impl>(std::move(context), dimension, num_slots,
                                   prepared_input_level)) {}

template <typename word>
JiangColumnPackingEngine<word>::~JiangColumnPackingEngine() = default;

template <typename word>
void JiangColumnPackingEngine<word>::AddRequiredRotations(
    EvkRequest& request) const {
  request.AddRequest(static_cast<int>(impl_->dimension), impl_->input_level);
  request.AddRequest(static_cast<int>(impl_->slots - impl_->dimension),
                     impl_->input_level);
  request.AddRequest(1, impl_->input_level);
  request.AddRequest(static_cast<int>(impl_->slots - 1), impl_->input_level);
}

template <typename word>
void JiangColumnPackingEngine<word>::Evaluate(ConstContextPtr<word> context,
                                              Ct& result, const Ct& sigma_left,
                                              const Ct& tau_right,
                                              const EvkMap<word>& keys) const {
  const int left_level = context->param_.NPToLevel(sigma_left.GetNP());
  const int right_level = context->param_.NPToLevel(tau_right.GetNP());
  if (left_level != impl_->input_level || right_level != impl_->input_level) {
    throw std::invalid_argument(
        "JiangColumnPackingEngine prepared operand level mismatch");
  }
  context->AssertSameScale(sigma_left, tau_right);

  auto lhs = ComputeLhsOperands(context, sigma_left, keys);
  auto rhs = ComputeRhsOperands(context, tau_right, keys);
  EvaluatePrepared(context, result, lhs, rhs, keys);
}

template <typename word>
typename JiangColumnPackingEngine<word>::OperandSet
JiangColumnPackingEngine<word>::ComputeLhsOperands(
    ConstContextPtr<word> context, const Ct& sigma_left,
    const EvkMap<word>& keys) const {
  if (context->param_.NPToLevel(sigma_left.GetNP()) != impl_->input_level) {
    throw std::invalid_argument(
        "JiangColumnPackingEngine LHS operand level mismatch");
  }

  std::vector<Ct> left_negative(impl_->dimension);
  context->Copy(left_negative[0], sigma_left);
  const int left_negative_step =
      static_cast<int>(impl_->slots - impl_->dimension);
  for (std::size_t shift = 1; shift < impl_->dimension; ++shift) {
    context->HRot(left_negative[shift], left_negative[shift - 1],
                  keys.GetRotationKey(left_negative_step), left_negative_step);
  }

  OperandSet operands;
  operands.powers.resize(impl_->dimension);
  context->LevelDown(operands.powers[0], sigma_left, impl_->input_level - 1);
  Ct left_positive;
  context->Copy(left_positive, sigma_left);
  for (std::size_t power = 1; power < impl_->dimension; ++power) {
    Ct next;
    context->HRot(next, left_positive,
                  keys.GetRotationKey(static_cast<int>(impl_->dimension)),
                  static_cast<int>(impl_->dimension));
    left_positive = std::move(next);

    const auto& masks = impl_->powers[power];
    Ct nonwrap;
    Ct wrap;
    context->Mult(nonwrap, left_positive, masks.left_nonwrap);
    context->Mult(wrap, left_negative[impl_->dimension - power],
                  masks.left_wrap);
    wrap.SetScale(nonwrap.GetScale());
    Ct sum;
    context->Add(sum, nonwrap, wrap);
    context->Rescale(operands.powers[power], sum);
    context->AssertSameScale(operands.powers.front(),
                             operands.powers[power]);
  }
  return operands;
}

template <typename word>
typename JiangColumnPackingEngine<word>::OperandSet
JiangColumnPackingEngine<word>::ComputeRhsOperands(
    ConstContextPtr<word> context, const Ct& tau_right,
    const EvkMap<word>& keys) const {
  if (context->param_.NPToLevel(tau_right.GetNP()) != impl_->input_level) {
    throw std::invalid_argument(
        "JiangColumnPackingEngine RHS operand level mismatch");
  }

  std::vector<Ct> right_negative(impl_->dimension);
  context->Copy(right_negative[0], tau_right);
  const int right_negative_step = static_cast<int>(impl_->slots - 1);
  for (std::size_t shift = 1; shift < impl_->dimension; ++shift) {
    context->HRot(right_negative[shift], right_negative[shift - 1],
                  keys.GetRotationKey(right_negative_step),
                  right_negative_step);
  }

  OperandSet operands;
  operands.powers.resize(impl_->dimension);
  context->LevelDown(operands.powers[0], tau_right, impl_->input_level - 1);
  Ct right_positive;
  context->Copy(right_positive, tau_right);
  for (std::size_t power = 1; power < impl_->dimension; ++power) {
    Ct next;
    context->HRot(next, right_positive, keys.GetRotationKey(1), 1);
    right_positive = std::move(next);

    const auto& masks = impl_->powers[power];
    Ct nonwrap;
    Ct wrap;
    context->Mult(nonwrap, right_positive, masks.right_nonwrap);
    context->Mult(wrap, right_negative[impl_->dimension - power],
                  masks.right_wrap);
    wrap.SetScale(nonwrap.GetScale());
    Ct sum;
    context->Add(sum, nonwrap, wrap);
    context->Rescale(operands.powers[power], sum);
    context->AssertSameScale(operands.powers.front(),
                             operands.powers[power]);
  }
  return operands;
}

template <typename word>
void JiangColumnPackingEngine<word>::EvaluatePrepared(
    ConstContextPtr<word> context, Ct& result, const OperandSet& lhs,
    const OperandSet& rhs, const EvkMap<word>& keys) const {
  if (lhs.powers.size() != impl_->dimension ||
      rhs.powers.size() != impl_->dimension) {
    throw std::invalid_argument(
        "JiangColumnPackingEngine prepared operand count mismatch");
  }

  const int operand_level = impl_->input_level - 1;
  Ct accumulated;
  bool initialized = false;
  constexpr std::size_t kTensorAccumBatch = 8;
  for (std::size_t start = 0; start < impl_->dimension;
       start += kTensorAccumBatch) {
    const std::size_t end =
        std::min(start + kTensorAccumBatch, impl_->dimension);
    std::vector<const Ct*> lhs_batch;
    std::vector<const Ct*> rhs_batch;
    lhs_batch.reserve(end - start);
    rhs_batch.reserve(end - start);
    for (std::size_t power = start; power < end; ++power) {
      if (context->param_.NPToLevel(lhs.powers[power].GetNP()) !=
              operand_level ||
          context->param_.NPToLevel(rhs.powers[power].GetNP()) !=
              operand_level) {
        throw std::invalid_argument(
            "JiangColumnPackingEngine prepared operand level mismatch");
      }
      context->AssertSameScale(lhs.powers[power], rhs.powers[power]);
      context->AssertSameScale(lhs.powers.front(), lhs.powers[power]);
      context->AssertSameScale(rhs.powers.front(), rhs.powers[power]);
      lhs_batch.push_back(&lhs.powers[power]);
      rhs_batch.push_back(&rhs.powers[power]);
    }

    Ct partial;
    context->TensorAccum(partial, lhs_batch, rhs_batch);
    if (!initialized) {
      accumulated = std::move(partial);
      initialized = true;
    } else {
      partial.SetScale(accumulated.GetScale());
      Ct sum;
      context->Add(sum, accumulated, partial);
      accumulated = std::move(sum);
    }
  }
  context->RelinearizeRescale(result, accumulated, keys.GetMultiplicationKey());
}

template <typename word>
std::size_t JiangColumnPackingEngine<word>::Dimension() const {
  return impl_->dimension;
}
template <typename word>
std::size_t JiangColumnPackingEngine<word>::Period() const {
  return impl_->period;
}
template <typename word>
std::size_t JiangColumnPackingEngine<word>::Lanes() const {
  return impl_->lanes;
}
template <typename word>
int JiangColumnPackingEngine<word>::InputLevel() const {
  return impl_->input_level;
}
template <typename word>
int JiangColumnPackingEngine<word>::OutputLevel() const {
  return impl_->input_level - 2;
}

template class JiangColumnPackingEngine<std::uint32_t>;
template class JiangColumnPackingEngine<std::uint64_t>;

}  // namespace cheddar::jiang
