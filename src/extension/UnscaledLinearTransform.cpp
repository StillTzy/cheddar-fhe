#include "extension/UnscaledLinearTransform.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace cheddar {

template <typename word>
UnscaledLinearTransform<word>::UnscaledLinearTransform(
    ConstContextPtr<word> context, StripedMatrix matrix, int input_level,
    double plaintext_scale)
    : input_level_(input_level),
      num_slots_(matrix.GetWidth()),
      plaintext_scale_(plaintext_scale) {
  if (!context) {
    throw std::invalid_argument("UnscaledLinearTransform: null context");
  }
  if (matrix.GetHeight() != matrix.GetWidth() || matrix.GetWidth() <= 0) {
    throw std::invalid_argument(
        "UnscaledLinearTransform: matrix must be non-empty and square");
  }
  if (input_level <= 0 || plaintext_scale <= 0.0) {
    throw std::invalid_argument(
        "UnscaledLinearTransform: invalid level or plaintext scale");
  }
  if (matrix.empty()) {
    throw std::invalid_argument(
        "UnscaledLinearTransform: matrix has no diagonals");
  }

  constexpr std::size_t kHoistedDiagonalThreshold = 16;
  if (matrix.size() >= kHoistedDiagonalThreshold) {
    auto normalize = [&](int rotation) {
      rotation %= num_slots_;
      if (rotation < 0) rotation += num_slots_;
      return rotation;
    };
    int minimum_centered_rotation = num_slots_;
    for (const auto& [rotation, unused] : matrix) {
      (void)unused;
      int centered = normalize(rotation);
      if (centered > num_slots_ / 2) centered -= num_slots_;
      minimum_centered_rotation = std::min(minimum_centered_rotation, centered);
    }
    input_pre_rotation_ = normalize(minimum_centered_rotation);

    int stride = 0;
    int max_rotation = 0;
    for (const auto& [rotation, unused] : matrix) {
      (void)unused;
      const int adjusted = normalize(rotation - minimum_centered_rotation);
      stride = std::gcd(stride, adjusted);
      max_rotation = std::max(max_rotation, adjusted);
    }
    if (stride <= 0) {
      throw std::invalid_argument(
          "UnscaledLinearTransform: invalid hoisted stride");
    }
    const int span = max_rotation / stride + 1;
    int baby_steps = static_cast<int>(std::ceil(std::sqrt(span)));
    baby_steps = std::clamp(baby_steps, 1, 64);
    const int giant_steps = (span + baby_steps - 1) / baby_steps;

    std::map<int, bool> baby_indices;
    std::map<int, bool> giant_indices;
    const int giant_stride = stride * baby_steps;
    for (const auto& [rotation, unused] : matrix) {
      (void)unused;
      const int adjusted = normalize(rotation - minimum_centered_rotation);
      const int baby = adjusted % giant_stride;
      baby_indices[baby] = true;
      giant_indices[adjusted - baby] = true;
    }
    struct SequenceInfo {
      int gcd = 0;
      int maximum = 0;
      bool complete = true;
    };
    auto sequence_info = [](const std::map<int, bool>& indices) {
      int count = 0;
      SequenceInfo info;
      for (const auto& [index, unused] : indices) {
        (void)unused;
        if (index == 0) continue;
        ++count;
        info.gcd = std::gcd(info.gcd, index);
        info.maximum = std::max(info.maximum, index);
      }
      info.complete = count * info.gcd == info.maximum;
      return info;
    };
    const auto baby_info = sequence_info(baby_indices);
    const auto giant_info = sequence_info(giant_indices);
    const std::vector<Complex> zero_diagonal(
        static_cast<std::size_t>(num_slots_), Complex{0.0, 0.0});
    auto complete_sequence = [&](const SequenceInfo& info) {
      if (info.complete || info.gcd == 0) return;
      for (int index = info.gcd; index < info.maximum; index += info.gcd) {
        const int rotation = normalize(minimum_centered_rotation + index);
        if (matrix.find(rotation) == matrix.end()) {
          matrix.emplace(rotation, zero_diagonal);
        }
      }
    };
    complete_sequence(baby_info);
    complete_sequence(giant_info);
    use_min_key_ = true;
    hoisted_ = std::make_unique<LinearTransform<word>>(
        context, matrix, input_level, plaintext_scale, baby_steps, giant_steps,
        minimum_centered_rotation, 0, false);
    return;
  }

  for (const auto& [rotation, diagonal] : matrix) {
    if (diagonal.size() != static_cast<std::size_t>(matrix.GetWidth())) {
      throw std::invalid_argument(
          "UnscaledLinearTransform: diagonal dimension mismatch");
    }
    Pt encoded;
    context->encoder_.Encode(encoded, input_level, plaintext_scale, diagonal);
    diagonals_.emplace(rotation, std::move(encoded));
    for (int bit = 1; bit < num_slots_; bit *= 2) {
      if ((rotation & bit) != 0) rotations_.insert(bit);
    }
  }
}

template <typename word>
int UnscaledLinearTransform<word>::GetInputLevel() const {
  return input_level_;
}

template <typename word>
double UnscaledLinearTransform<word>::GetPlaintextScale() const {
  return plaintext_scale_;
}

template <typename word>
void UnscaledLinearTransform<word>::AddRequiredRotations(
    EvkRequest& request) const {
  if (hoisted_) {
    hoisted_->AddRequiredRotations(request, use_min_key_);
    if (input_pre_rotation_ != 0) {
      request.AddRequest(input_pre_rotation_, input_level_);
    }
    return;
  }
  for (int rotation : rotations_) request.AddRequest(rotation, input_level_);
}

template <typename word>
void UnscaledLinearTransform<word>::Evaluate(ConstContextPtr<word> context,
                                             Ct& result, const Ct& input,
                                             const EvkMap<word>& keys) const {
  if (context->param_.NPToLevel(input.GetNP()) != input_level_) {
    throw std::invalid_argument(
        "UnscaledLinearTransform input level mismatch: expected " +
        std::to_string(input_level_) + ", got " +
        std::to_string(context->param_.NPToLevel(input.GetNP())));
  }

  if (hoisted_) {
    if (input_pre_rotation_ == 0) {
      hoisted_->Evaluate(context, result, input, keys, use_min_key_);
    } else {
      Ct rotated;
      context->HRot(rotated, input, keys.GetRotationKey(input_pre_rotation_),
                    input_pre_rotation_);
      hoisted_->Evaluate(context, result, rotated, keys, use_min_key_);
    }
    return;
  }

  bool initialized = false;
  Ct rotated;
  Ct rotation_tmp;
  Ct product;
  Ct sum;
  for (const auto& [rotation, plaintext] : diagonals_) {
    const Ct* operand = &input;
    if (rotation != 0) {
      bool rotation_initialized = false;
      for (int bit = 1; bit < num_slots_; bit *= 2) {
        if ((rotation & bit) == 0) continue;
        if (!rotation_initialized) {
          context->HRot(rotated, input, keys.GetRotationKey(bit), bit);
          rotation_initialized = true;
        } else {
          context->HRot(rotation_tmp, rotated, keys.GetRotationKey(bit), bit);
          rotated = std::move(rotation_tmp);
        }
      }
      operand = &rotated;
    }
    context->Mult(product, *operand, plaintext);
    if (!initialized) {
      result = std::move(product);
      initialized = true;
    } else {
      context->Add(sum, result, product);
      result = std::move(sum);
    }
  }
  if (!initialized) {
    throw std::logic_error("UnscaledLinearTransform produced no terms");
  }
}

template class UnscaledLinearTransform<std::uint32_t>;
template class UnscaledLinearTransform<std::uint64_t>;

}  // namespace cheddar
