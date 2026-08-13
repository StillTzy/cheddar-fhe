#include "routing_bitonic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/utils.h"
#include "common/layout.h"
#include "composite_sign.h"

namespace cheddar::moe {
namespace {

using Word = RoutingWord;
using Ct = Ciphertext<Word>;
using Complex = cheddar::Complex;
using utils::CkksOps;
using utils::Level;

constexpr double kComparisonInputScale = 0.7;

int NormalizeRotation(std::size_t slots, long long rotation) {
  const long long modulus = static_cast<long long>(slots);
  rotation %= modulus;
  if (rotation < 0) rotation += modulus;
  return static_cast<int>(rotation);
}

std::vector<Complex> ZeroMessage(std::size_t slots) {
  return std::vector<Complex>(slots, Complex{0.0, 0.0});
}

std::vector<Complex> ConstantMessage(std::size_t slots, double value) {
  return std::vector<Complex>(slots, Complex{value, 0.0});
}

std::vector<Complex> ActiveMessage(const BitonicRoutingConfig& config) {
  auto message = ZeroMessage(config.num_slots);
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      message[expert * config.sequence_length + token] = 1.0;
    }
  }
  return message;
}

std::vector<Complex> Stage1RankMask(
    const BitonicRoutingConfig& config, std::size_t rank) {
  auto mask = ZeroMessage(config.num_slots);
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    mask[rank * config.sequence_length + token] = 1.0;
  }
  return mask;
}

std::vector<Complex> Stage2RankMask(
    const BitonicRoutingConfig& config, std::size_t rank) {
  auto mask = ZeroMessage(config.num_slots);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    mask[expert * config.sequence_length + rank] = 1.0;
  }
  return mask;
}

std::vector<Complex> PackedCubeMask(const BitonicRoutingConfig& config,
                                    std::size_t cube) {
  auto mask = ZeroMessage(config.num_slots);
  const std::size_t begin = cube * config.CubeSlots();
  const std::size_t end = std::min(begin + config.CubeSlots(), config.num_slots);
  for (std::size_t slot = begin; slot < end; ++slot) mask[slot] = 1.0;
  return mask;
}

std::vector<Complex> BitonicPartSignMask(const BitonicRoutingConfig& config,
                                         std::size_t logical_length,
                                         std::size_t logical_blocks,
                                         std::size_t block_stride,
                                         std::size_t element_stride,
                                         std::size_t stage,
                                         std::size_t part) {
  auto mask = ZeroMessage(config.num_slots);
  const std::size_t stage_span = std::size_t{1} << stage;
  const std::size_t gap = std::size_t{1} << (part - 1);
  const std::size_t cube_span = config.CubeSlots();
  for (std::size_t cube = 0; cube * cube_span < config.num_slots; ++cube) {
    const std::size_t cube_base = cube * cube_span;
    for (std::size_t block = 0; block < logical_blocks; ++block) {
      const std::size_t block_base = cube_base + block * block_stride;
      for (std::size_t offset = 0; offset < logical_length; ++offset) {
        if ((offset & gap) != 0 || offset + gap >= logical_length) continue;
        const std::size_t slot = block_base + offset * element_stride;
        if (slot >= config.num_slots) continue;
        mask[slot] = ((offset & stage_span) == 0) ? 1.0 : -1.0;
      }
    }
  }
  return mask;
}

std::vector<Complex> BitonicLeftMask(const BitonicRoutingConfig& config,
                                     std::size_t logical_length,
                                     std::size_t logical_blocks,
                                     std::size_t block_stride,
                                     std::size_t element_stride,
                                     std::size_t stage,
                                     std::size_t part) {
  auto mask = ZeroMessage(config.num_slots);
  const std::size_t gap = std::size_t{1} << (part - 1);
  const std::size_t cube_span = config.CubeSlots();
  for (std::size_t cube = 0; cube * cube_span < config.num_slots; ++cube) {
    const std::size_t cube_base = cube * cube_span;
    for (std::size_t block = 0; block < logical_blocks; ++block) {
      const std::size_t block_base = cube_base + block * block_stride;
      for (std::size_t offset = 0; offset < logical_length; ++offset) {
        if ((offset & gap) != 0 || offset + gap >= logical_length) continue;
        const std::size_t slot = block_base + offset * element_stride;
        if (slot < config.num_slots) mask[slot] = 1.0;
      }
    }
  }
  (void)stage;
  return mask;
}

}  // namespace

class BitonicRoutingEngine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context, UserInterface<Word>& interface,
       BitonicRoutingConfig config, BitonicRoutingDebugHandler debug_handler)
      : context_(std::move(context)),
        interface_(interface),
        config_(std::move(config)),
        debug_handler_(std::move(debug_handler)),
        sign_(context_, interface_, debug_handler_),
        ops_(context_, interface_) {
    config_.Validate();
  }

  void Prepare() {
    if (prepared_) return;
    context_->PrepareEvalMod();
    context_->PrepareEvalSpecialFFT(
        static_cast<int>(config_.num_slots),
        BootVariant::kImaginaryRemoving);
    fresh_level_ = context_->boot_param_.GetEndLevel();
    if (fresh_level_ < 2) {
      throw std::invalid_argument(
          "Bitonic routing requires at least two fresh levels");
    }
    // Network comparisons arrive one level below fresh after their direction
    // mask. Threshold comparisons arrive at fresh. The normalization
    // plaintext consumes one more level before the composite sign.
    for (const int comparison_level : {fresh_level_ - 1, fresh_level_}) {
      const int sign_input_level = comparison_level - 1;
      sign_.Prepare(sign_input_level,
                    context_->param_.GetScale(sign_input_level));
    }

    context_->AddRequiredRotations(rotation_requests_,
                                   static_cast<int>(config_.num_slots));
    ops_.AddReplicationRotations(rotation_requests_, config_.num_slots,
                                 config_.num_experts, config_.sequence_length,
                                 fresh_level_);
    ops_.AddReplicationRotations(rotation_requests_, config_.num_slots,
                                 config_.sequence_length, 1, fresh_level_);
    for (std::size_t gap = 1; gap < config_.num_experts; gap <<= 1U) {
      AddComposedRotation(static_cast<long long>(gap * config_.sequence_length),
                          fresh_level_);
      AddComposedRotation(-static_cast<long long>(gap * config_.sequence_length),
                          fresh_level_);
    }
    for (std::size_t gap = 1; gap < config_.sequence_length; gap <<= 1U) {
      AddComposedRotation(static_cast<long long>(gap), fresh_level_);
      AddComposedRotation(-static_cast<long long>(gap), fresh_level_);
    }
    AddComposedRotation(
        static_cast<long long>((config_.top_k - 1) * config_.sequence_length),
        fresh_level_);
    if (config_.top_k < config_.num_experts) {
      AddComposedRotation(
          static_cast<long long>(config_.top_k * config_.sequence_length),
          fresh_level_);
    }
    for (std::size_t rank = 1;
         rank <= std::min(config_.TopT(), config_.sequence_length - 1);
         ++rank) {
      AddComposedRotation(static_cast<long long>(rank), fresh_level_);
    }
    for (std::size_t local = 1;
         local < std::min(config_.RanksPerCiphertext(), config_.TopT());
         ++local) {
      AddComposedRotation(
          -static_cast<long long>(local * config_.CubeSlots()), fresh_level_);
    }
    PreparePlaintexts();
    interface_.PrepareRotationKey(rotation_requests_);
    prepared_ = true;
  }

  void Bootstrap(Ct& value) const {
    Ct level_zero;
    const int level = Level(*context_, value);
    if (level > 0) {
      context_->LevelDown(level_zero, value, 0);
    } else if (level == 0) {
      context_->Copy(level_zero, value);
    } else {
      throw std::invalid_argument(
          "Bitonic bootstrap requires a non-negative input level");
    }
    level_zero.SetScale(context_->param_.GetScale(0));
    Ct refreshed;
    context_->Boot(refreshed, level_zero, interface_.GetEvkMap());
    value = std::move(refreshed);
  }

  const EvkRequest& RotationRequests() const { return rotation_requests_; }

  void AddComposedRotation(long long rotation, int level) {
    const long long slots = static_cast<long long>(config_.num_slots);
    rotation %= slots;
    if (rotation > slots / 2) rotation -= slots;
    if (rotation < -slots / 2) rotation += slots;
    const int direction = rotation < 0 ? -1 : 1;
    std::size_t remaining = static_cast<std::size_t>(std::abs(rotation));
    while (remaining != 0) {
      const std::size_t lowbit = remaining & (~remaining + 1U);
      rotation_requests_.AddRequest(
          NormalizeRotation(config_.num_slots,
                            direction * static_cast<long long>(lowbit)),
          level);
      remaining -= lowbit;
    }
  }

  Ct Rotate(const Ct& input, long long rotation) const {
    const long long slots = static_cast<long long>(config_.num_slots);
    rotation %= slots;
    if (rotation == 0) {
      Ct result;
      context_->Copy(result, input);
      return result;
    }
    if (rotation > slots / 2) rotation -= slots;
    if (rotation < -slots / 2) rotation += slots;
    const int direction = rotation < 0 ? -1 : 1;
    std::size_t remaining = static_cast<std::size_t>(std::abs(rotation));
    Ct current;
    context_->Copy(current, input);
    while (remaining != 0) {
      const std::size_t lowbit = remaining & (~remaining + 1U);
      const int step = NormalizeRotation(
          config_.num_slots, direction * static_cast<long long>(lowbit));
      Ct rotated;
      context_->HRot(rotated, current, interface_.GetRotationKey(step), step);
      current = std::move(rotated);
      remaining -= lowbit;
    }
    return current;
  }

  Ct MultiplyPlainAndRescale(const Ct& input,
                             const Plaintext<Word>& plain) const {
    const int level = Level(*context_, input);
    if (level <= 0) {
      throw std::invalid_argument(
          "Bitonic plaintext multiplication requires a positive level");
    }
    Ct product;
    context_->Mult(product, input, plain);
    Ct result;
    context_->Rescale(result, product);
    return result;
  }

  Ct Compare(const Ct& difference, const std::string& label) const {
    const int level = Level(*context_, difference);
    const auto comparison_scale = comparison_scale_.find(level);
    if (comparison_scale == comparison_scale_.end()) {
      throw std::invalid_argument("Bitonic comparison input level " +
                                  std::to_string(level) + " is unsupported");
    }
    Ct normalized = MultiplyPlainAndRescale(
        difference, comparison_scale->second);
    Debug(label + ":normalized", normalized);
    Ct sign;
    sign_.Evaluate(sign, normalized, label);
    ops_.AddScalar(sign, half_constants_.at(Level(*context_, sign)));
    return sign;
  }

  Ct ApplyPermutation(const Ct& input, const Ct& diagonal,
                      const Ct& super_diagonal, const Ct& sub_diagonal,
                      long long rotation) const {
    Ct rotated_super = Rotate(input, rotation);
    Ct rotated_sub = Rotate(input, -rotation);
    Ct diagonal_term;
    Ct super_term;
    Ct sub_term;
    context_->HMult(diagonal_term, input, diagonal,
                    interface_.GetMultiplicationKey(), true);
    context_->HMult(super_term, rotated_super, super_diagonal,
                    interface_.GetMultiplicationKey(), true);
    context_->HMult(sub_term, rotated_sub, sub_diagonal,
                    interface_.GetMultiplicationKey(), true);
    context_->Add(diagonal_term, diagonal_term, super_term);
    context_->Add(diagonal_term, diagonal_term, sub_term);
    return diagonal_term;
  }

  struct NetworkPartPlain {
    Plaintext<Word> sign_mask;
    Plaintext<Word> left_mask;
  };

  void SortNetwork(Ct& values, std::size_t logical_length,
                   std::size_t logical_blocks, std::size_t block_stride,
                   std::size_t element_stride, const std::string& label,
                   const std::vector<NetworkPartPlain>& plains,
                   Ct* attached = nullptr) const {
    std::size_t log_length = 0;
    for (std::size_t length = logical_length; length > 1; length >>= 1U) {
      ++log_length;
    }
    std::size_t plain_index = 0;
    for (std::size_t stage = 1; stage <= log_length; ++stage) {
      for (std::size_t part = stage; part > 0; --part) {
        const std::size_t gap = std::size_t{1} << (part - 1);
        const int rotation = static_cast<int>(gap * element_stride);
        Ct partner = Rotate(values, rotation);
        Ct difference;
        context_->Sub(difference, values, partner);
        const auto& prepared = plains.at(plain_index++);
        Ct oriented = MultiplyPlainAndRescale(difference, prepared.sign_mask);
        Debug(label + ":oriented:s" + std::to_string(stage) + ":p" +
                  std::to_string(part),
              oriented);
        Ct keep_left = Compare(
            oriented, label + ":compare:s" + std::to_string(stage) +
                           ":p" + std::to_string(part));
        ops_.Negate(keep_left);
        ops_.AddScalar(keep_left, comparison_one_);
        keep_left = MultiplyPlainAndRescale(keep_left, prepared.left_mask);
        Bootstrap(keep_left);

        Ct sub_diagonal = Rotate(keep_left, -rotation);
        Ct diagonal;
        context_->Add(diagonal, keep_left, sub_diagonal);
        ops_.Negate(diagonal);
        ops_.AddScalar(diagonal, one_fresh_);

        Ct next_values = ApplyPermutation(values, diagonal, keep_left,
                                          sub_diagonal, rotation);
        Ct next_attached;
        if (attached != nullptr) {
          next_attached = ApplyPermutation(*attached, diagonal, keep_left,
                                           sub_diagonal, rotation);
        }
        values = std::move(next_values);
        Bootstrap(values);
        if (attached != nullptr) {
          *attached = std::move(next_attached);
          Bootstrap(*attached);
        }
        Debug(label + ":after:s" + std::to_string(stage) + ":p" +
                  std::to_string(part), values);
      }
    }
  }

  Ct ExtractStage1AndReplicate(const Ct& sorted, std::size_t rank,
                               const std::string& label) const {
    Ct extracted =
        MultiplyPlainAndRescale(sorted, stage1_rank_masks_.at(rank));
    // HRot's positive distance moves the selected expert row to row zero.
    extracted = Rotate(extracted,
                       static_cast<long long>(rank * config_.sequence_length));
    ops_.Replicate(extracted, config_.num_slots, config_.sequence_length,
                   config_.num_experts * config_.sequence_length);
    Bootstrap(extracted);
    Debug(label + ":threshold", extracted);
    return extracted;
  }

  Ct ExtractStage2AndReplicate(const Ct& sorted, std::size_t rank,
                               const std::string& label) const {
    Ct extracted =
        MultiplyPlainAndRescale(sorted, stage2_rank_masks_.at(rank));
    extracted = Rotate(extracted, static_cast<long long>(rank));
    ops_.Replicate(extracted, config_.num_slots, 1, config_.sequence_length);
    Bootstrap(extracted);
    Debug(label + ":threshold", extracted);
    return extracted;
  }

  Ct Midpoint(const Ct& left, const Ct& right) const {
    Ct lhs;
    Ct rhs;
    context_->Copy(lhs, left);
    context_->Copy(rhs, right);
    const int target = std::min(Level(*context_, lhs), Level(*context_, rhs));
    if (Level(*context_, lhs) != target) {
      Ct lowered;
      context_->LevelDown(lowered, lhs, target);
      lhs = std::move(lowered);
    }
    if (Level(*context_, rhs) != target) {
      Ct lowered;
      context_->LevelDown(lowered, rhs, target);
      rhs = std::move(lowered);
    }
    Ct result;
    context_->Add(result, lhs, rhs);
    ops_.MultiplyScalarAndRescale(result, midpoint_half_);
    Bootstrap(result);
    return result;
  }

  Ct BuildCumulativeMask(const Ct& selected, const Ct& threshold,
                         const std::string& label) const {
    Ct difference;
    context_->Sub(difference, selected, threshold);
    Ct cumulative = Compare(difference, label + ":cumulative");
    cumulative =
        MultiplyPlainAndRescale(cumulative, cumulative_active_mask_);
    Bootstrap(cumulative);
    return cumulative;
  }

  Ct PackToRankCiphertext(const Ct& source, std::size_t rank_ct,
                          std::size_t rank_local) const {
    const std::size_t rank = rank_ct * config_.RanksPerCiphertext() + rank_local;
    if (rank >= config_.TopT()) {
      Ct zero;
      context_->Sub(zero, source, source);
      return zero;
    }
    Ct rotated = Rotate(
        source, -static_cast<long long>(rank_local * config_.CubeSlots()));
    return MultiplyPlainAndRescale(
        rotated, packed_cube_masks_.at(Level(*context_, rotated)).at(rank_local));
  }

  Plaintext<Word> EncodeMultiplyPlain(
      int level, const std::vector<Complex>& message) const {
    if (level <= 0) {
      throw std::invalid_argument(
          "Bitonic multiply plaintext requires a positive level");
    }
    Plaintext<Word> encoded;
    const double plaintext_scale =
        context_->param_.GetRescalePrimeProd(level) *
        context_->param_.GetScale(level - 1) /
        context_->param_.GetScale(level);
    context_->encoder_.Encode(
        encoded, level, plaintext_scale, message);
    return encoded;
  }

  Plaintext<Word> EncodeMultiplyPlain(
      int level, double input_scale,
      const std::vector<Complex>& message) const {
    if (level <= 0 || !(input_scale > 0.0)) {
      throw std::invalid_argument(
          "Bitonic scaled plaintext multiplication parameters are invalid");
    }
    Plaintext<Word> encoded;
    const double plaintext_scale =
        context_->param_.GetRescalePrimeProd(level) *
        context_->param_.GetScale(level - 1) / input_scale;
    context_->encoder_.Encode(encoded, level, plaintext_scale, message);
    return encoded;
  }

  Constant<Word> EncodeAddScalar(int level, double scalar) const {
    Constant<Word> encoded;
    context_->encoder_.EncodeConstant(encoded, level,
                                      context_->param_.GetScale(fresh_level_),
                                      scalar);
    return encoded;
  }

  Constant<Word> EncodeMultiplyScalar(int level, double scalar) const {
    Constant<Word> encoded;
    context_->encoder_.EncodeConstant(
        encoded, level, context_->param_.GetRescalePrimeProd(level), scalar);
    return encoded;
  }

  std::vector<NetworkPartPlain> PrepareNetworkPlaintexts(
      std::size_t logical_length, std::size_t logical_blocks,
      std::size_t block_stride, std::size_t element_stride) const {
    std::vector<NetworkPartPlain> result;
    std::size_t log_length = 0;
    for (std::size_t length = logical_length; length > 1; length >>= 1U) {
      ++log_length;
    }
    result.reserve(log_length * (log_length + 1) / 2);
    for (std::size_t stage = 1; stage <= log_length; ++stage) {
      for (std::size_t part = stage; part > 0; --part) {
        result.push_back({
            EncodeMultiplyPlain(
                fresh_level_,
                BitonicPartSignMask(config_, logical_length, logical_blocks,
                                    block_stride, element_stride, stage, part)),
            EncodeMultiplyPlain(
                comparison_output_level_,
                context_->param_.GetScale(fresh_level_),
                BitonicLeftMask(config_, logical_length, logical_blocks,
                                block_stride, element_stride, stage, part)),
        });
      }
    }
    return result;
  }

  void PreparePlaintexts() {
    int sign_output_level = -1;
    for (const int level : {fresh_level_ - 1, fresh_level_}) {
      comparison_scale_[level] = EncodeMultiplyPlain(
          level, ConstantMessage(config_.num_slots, kComparisonInputScale));
      const int output_level = sign_.OutputLevel(level - 1);
      if (sign_output_level >= 0 && output_level != sign_output_level) {
        throw std::logic_error(
            "Bitonic comparisons must share one sign output level");
      }
      sign_output_level = output_level;
      if (half_constants_.count(output_level) == 0) {
        half_constants_[output_level] =
            EncodeAddScalar(output_level, 0.5);
      }
    }
    comparison_output_level_ = sign_output_level;
    comparison_one_ = EncodeAddScalar(comparison_output_level_, 1.0);

    stage1_network_ = PrepareNetworkPlaintexts(
        config_.num_experts, config_.sequence_length, 1,
        config_.sequence_length);
    stage2_network_ = PrepareNetworkPlaintexts(
        config_.sequence_length, config_.num_experts,
        config_.sequence_length, 1);
    one_fresh_ = EncodeAddScalar(fresh_level_, 1.0);
    midpoint_half_ = EncodeMultiplyScalar(fresh_level_, 0.5);
    active_mask_ = EncodeMultiplyPlain(fresh_level_, ActiveMessage(config_));
    cumulative_active_mask_ = EncodeMultiplyPlain(
        comparison_output_level_, context_->param_.GetScale(fresh_level_),
        ActiveMessage(config_));

    stage1_rank_masks_.reserve(config_.top_k + 1);
    for (std::size_t rank = 0;
         rank <= std::min(config_.top_k, config_.num_experts - 1); ++rank) {
      stage1_rank_masks_.push_back(EncodeMultiplyPlain(
          fresh_level_, Stage1RankMask(config_, rank)));
    }
    const std::size_t last_stage2_rank =
        std::min(config_.TopT(), config_.sequence_length - 1);
    stage2_rank_masks_.reserve(last_stage2_rank + 1);
    for (std::size_t rank = 0; rank <= last_stage2_rank; ++rank) {
      stage2_rank_masks_.push_back(EncodeMultiplyPlain(
          fresh_level_, Stage2RankMask(config_, rank)));
    }

    const std::size_t packed_count =
        std::min(config_.RanksPerCiphertext(), config_.TopT());
    for (const int level : {fresh_level_ - 1, fresh_level_ - 2}) {
      auto& masks = packed_cube_masks_[level];
      masks.reserve(packed_count);
      for (std::size_t local = 0; local < packed_count; ++local) {
        masks.push_back(EncodeMultiplyPlain(
            level, PackedCubeMask(config_, local)));
      }
    }
  }

  void Debug(const std::string& label, const Ct& value) const {
    if (debug_handler_) debug_handler_(label, value);
  }

  BitonicRoutingResult Evaluate(const Ct& input) {
    if (!prepared_) throw std::logic_error("BitonicRoutingEngine is not prepared");
    if (Level(*context_, input) != fresh_level_) {
      throw std::invalid_argument("Bitonic routing input must be at fresh level " +
                                  std::to_string(fresh_level_));
    }
    Debug("Bitonic:input", input);

    Ct stage1_sorted;
    context_->Copy(stage1_sorted, input);
    SortNetwork(stage1_sorted, config_.num_experts, config_.sequence_length, 1,
                config_.sequence_length, "Bitonic:stage1", stage1_network_);

    Ct topk_mask;
    if (config_.top_k == config_.num_experts) {
      topk_mask = MultiplyPlainAndRescale(input, active_mask_);
      Bootstrap(topk_mask);
    } else {
      Ct winner = ExtractStage1AndReplicate(
          stage1_sorted, config_.top_k - 1,
          "Bitonic:stage1:winner");
      Ct loser = ExtractStage1AndReplicate(
          stage1_sorted, config_.top_k,
          "Bitonic:stage1:loser");
      Ct threshold = Midpoint(winner, loser);
      topk_mask = BuildCumulativeMask(input, threshold,
                                      "Bitonic:stage1:topk");
    }

    Ct selected;
    context_->HMult(selected, input, topk_mask,
                    interface_.GetMultiplicationKey(), true);
    Bootstrap(selected);

    Ct stage2_sorted;
    context_->Copy(stage2_sorted, selected);
    Ct stage2_valid;
    context_->Copy(stage2_valid, topk_mask);
    SortNetwork(stage2_sorted, config_.sequence_length, config_.num_experts,
                config_.sequence_length, 1, "Bitonic:stage2", stage2_network_,
                &stage2_valid);

    std::vector<Ct> rank_masks(config_.NumRankCiphertexts());
    std::vector<Ct> scored_masks(config_.NumRankCiphertexts());
    Ct previous;
    bool have_previous = false;
    for (std::size_t rank = 0; rank < config_.TopT(); ++rank) {
      Ct current = ExtractStage2AndReplicate(
          stage2_sorted, rank,
          "Bitonic:stage2:rank" + std::to_string(rank));
      Ct next;
      if (rank + 1 < config_.sequence_length) {
        next = ExtractStage2AndReplicate(
            stage2_sorted, rank + 1,
            "Bitonic:stage2:next" + std::to_string(rank));
      } else {
        context_->Sub(next, current, current);
      }
      Ct threshold = Midpoint(current, next);
      Ct cumulative = BuildCumulativeMask(
          selected, threshold, "Bitonic:stage2:r" + std::to_string(rank));
      Ct exact;
      if (have_previous) {
        context_->Sub(exact, cumulative, previous);
      } else {
        context_->Copy(exact, cumulative);
      }
      Debug("Bitonic:stage2:exact:r" + std::to_string(rank), exact);
      previous = std::move(cumulative);
      have_previous = true;

      Ct rank_valid = ExtractStage2AndReplicate(
          stage2_valid, rank,
          "Bitonic:stage2:valid" + std::to_string(rank));
      Ct supported_exact;
      context_->HMult(supported_exact, exact, rank_valid,
                      interface_.GetMultiplicationKey(), true);

      const std::size_t rank_ct = rank / config_.RanksPerCiphertext();
      const std::size_t rank_local = rank % config_.RanksPerCiphertext();
      Ct packed =
          PackToRankCiphertext(supported_exact, rank_ct, rank_local);
      Ct selected_aligned;
      context_->LevelDown(selected_aligned, selected,
                          Level(*context_, supported_exact));
      Ct scored;
      context_->HMult(scored, selected_aligned, supported_exact,
                      interface_.GetMultiplicationKey(), true);
      scored = PackToRankCiphertext(scored, rank_ct, rank_local);

      if (rank_local == 0) {
        rank_masks[rank_ct] = std::move(packed);
        scored_masks[rank_ct] = std::move(scored);
      } else {
        context_->Add(rank_masks[rank_ct], rank_masks[rank_ct], packed);
        context_->Add(scored_masks[rank_ct], scored_masks[rank_ct], scored);
      }
    }

    return {std::move(topk_mask), std::move(rank_masks),
            std::move(scored_masks)};
  }

  std::shared_ptr<BootContext<Word>> context_;
  UserInterface<Word>& interface_;
  BitonicRoutingConfig config_;
  BitonicRoutingDebugHandler debug_handler_;
  CompositeSign sign_;
  CkksOps ops_;
  std::vector<NetworkPartPlain> stage1_network_;
  std::vector<NetworkPartPlain> stage2_network_;
  std::map<int, Plaintext<Word>> comparison_scale_;
  std::map<int, Constant<Word>> half_constants_;
  Constant<Word> comparison_one_;
  Constant<Word> one_fresh_;
  Constant<Word> midpoint_half_;
  Plaintext<Word> active_mask_;
  Plaintext<Word> cumulative_active_mask_;
  std::vector<Plaintext<Word>> stage1_rank_masks_;
  std::vector<Plaintext<Word>> stage2_rank_masks_;
  std::map<int, std::vector<Plaintext<Word>>> packed_cube_masks_;
  EvkRequest rotation_requests_;
  int comparison_output_level_ = -1;
  int fresh_level_ = -1;
  bool prepared_ = false;
};

std::size_t BitonicRoutingConfig::SemanticExperts() const {
  return semantic_num_experts == 0 ? num_experts : semantic_num_experts;
}

std::size_t BitonicRoutingConfig::TopT() const {
  return ComputeCapacity(top_k, sequence_length, num_experts,
                         {capacity_factor_numerator,
                          capacity_factor_denominator})
      .quotient;
}

std::size_t BitonicRoutingConfig::TopKNetworkWidth() const {
  return NextPowerOfTwo(top_k, "Bitonic top-k network");
}

std::size_t BitonicRoutingConfig::TopTNetworkWidth() const {
  return NextPowerOfTwo(TopT(), "Bitonic top-t network");
}

std::size_t BitonicRoutingConfig::CubeSlots() const {
  return CheckedMultiply(num_experts, sequence_length, "Bitonic cube slots");
}

std::size_t BitonicRoutingConfig::CubeCount() const {
  return CeilDiv(num_slots, CubeSlots());
}

std::size_t BitonicRoutingConfig::RanksPerCiphertext() const {
  return CubeCount();
}

std::size_t BitonicRoutingConfig::NumRankCiphertexts() const {
  return CeilDiv(TopT(), RanksPerCiphertext());
}

void BitonicRoutingConfig::Validate() const {
  if (sequence_length == 0 || num_experts == 0 || top_k == 0 ||
      capacity_factor_numerator == 0 || capacity_factor_denominator == 0 ||
      num_slots == 0 || SemanticExperts() == 0) {
    throw std::invalid_argument("Bitonic routing dimensions must be positive");
  }
  if (!IsPowerOfTwo(sequence_length) || !IsPowerOfTwo(num_experts)) {
    throw std::invalid_argument(
        "Bitonic routing requires power-of-two sequence and physical experts");
  }
  if (SemanticExperts() > num_experts || top_k > SemanticExperts() ||
      TopKNetworkWidth() > num_experts || TopT() == 0 ||
      TopT() > sequence_length || TopTNetworkWidth() > sequence_length ||
      CubeSlots() > num_slots || num_slots % CubeSlots() != 0) {
    throw std::invalid_argument("Bitonic routing slot/layout constraint failed");
  }
}

BitonicRoutingEngine::BitonicRoutingEngine(
    std::shared_ptr<BootContext<Word>> context, UserInterface<Word>& interface,
    BitonicRoutingConfig config, BitonicRoutingDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

BitonicRoutingEngine::~BitonicRoutingEngine() = default;

void BitonicRoutingEngine::Prepare() { impl_->Prepare(); }

void BitonicRoutingEngine::Bootstrap(Ct& value) const { impl_->Bootstrap(value); }

BitonicRoutingResult BitonicRoutingEngine::Evaluate(const Ct& scores) {
  return impl_->Evaluate(scores);
}

const EvkRequest& BitonicRoutingEngine::RotationRequests() const {
  return impl_->RotationRequests();
}

void ValidateBitonicRoutingLayout(const BitonicRoutingConfig& config) {
  config.Validate();
  const auto plan = PlanBitonicRoutingLayout(
      {.sequence_length = config.sequence_length,
       .num_experts = config.SemanticExperts(),
       .top_k = config.top_k,
       .capacity_factor = {config.capacity_factor_numerator,
                           config.capacity_factor_denominator}},
      config.num_slots);
  if (plan.moe.num_experts_layout != config.num_experts ||
      plan.moe.top_t_model != config.TopT() ||
      plan.top_k_network != config.TopKNetworkWidth() ||
      plan.top_t_network != config.TopTNetworkWidth() ||
      plan.cube_slots != config.CubeSlots() ||
      plan.ranks_per_ciphertext != config.RanksPerCiphertext() ||
      plan.num_rank_ciphertexts != config.NumRankCiphertexts()) {
    throw std::logic_error("Bitonic derived layout does not match its planner");
  }
  const std::size_t cube = config.CubeSlots();
  std::vector<std::size_t> occupied;
  occupied.reserve(config.CubeSlots());
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      occupied.push_back(expert * config.sequence_length + token);
    }
  }
  if (occupied.size() != cube ||
      *std::max_element(occupied.begin(), occupied.end()) >= config.num_slots) {
    throw std::logic_error("Bitonic input cube layout is not injective");
  }
  for (std::size_t rank_ct = 0; rank_ct < config.NumRankCiphertexts();
       ++rank_ct) {
    for (std::size_t local = 0; local < config.RanksPerCiphertext(); ++local) {
      const std::size_t rank = rank_ct * config.RanksPerCiphertext() + local;
      if (rank >= config.TopT()) break;
      const std::size_t base = local * cube;
      if (base + cube > config.num_slots) {
        throw std::logic_error("Bitonic rank packing exceeds ciphertext slots");
      }
    }
  }
}

}  // namespace cheddar::moe
