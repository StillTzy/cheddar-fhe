#include "routing_bitonic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/utils.h"
#include "composite_sign.h"

namespace cheddar::moe {
namespace {

using Word = RoutingWord;
using Ct = Ciphertext<Word>;
using Complex = cheddar::Complex;
using utils::CkksOps;
using utils::Level;

constexpr double kComparisonInputScale = 0.7;

bool IsPowerOfTwo(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

std::size_t CeilDiv(std::size_t numerator, std::size_t denominator) {
  return (numerator + denominator - 1) / denominator;
}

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
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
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
        sign_(context_, interface_),
        ops_(context_, interface_) {
    config_.Validate();
  }

  void Prepare() {
    if (prepared_) return;
    context_->PrepareEvalMod();
    context_->PrepareEvalSpecialFFT(static_cast<int>(config_.num_slots));
    fresh_level_ = context_->boot_param_.GetEndLevel();
    // Bitonic compare-exchange consumes a plaintext-mask level before the
    // composite sign. Threshold recovery also needs the fresh-level pipeline.
    for (int level : {8, 9}) {
      if (level <= fresh_level_ && level > 0) {
        sign_.Prepare(level, context_->param_.GetScale(level));
      }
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
    interface_.PrepareRotationKey(rotation_requests_);
    prepared_ = true;
  }

  void Bootstrap(Ct& value) const {
    Ct refreshed;
    context_->Boot(refreshed, value, interface_.GetEvkMap());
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
                             const std::vector<Complex>& message) const {
    const int level = Level(*context_, input);
    if (level <= 0) {
      throw std::invalid_argument(
          "Bitonic plaintext multiplication requires a positive level");
    }
    const double plaintext_scale =
        context_->param_.GetRescalePrimeProd(level) *
        context_->param_.GetScale(level - 1) / input.GetScale();
    Plaintext<Word> plain;
    context_->encoder_.Encode(plain, level, plaintext_scale, message);
    Ct product;
    context_->Mult(product, input, plain);
    Ct result;
    context_->Rescale(result, product);
    return result;
  }

  Ct CompareAndRefresh(const Ct& difference, const std::string& label) const {
    const int level = Level(*context_, difference);
    if (level != 9 && level != 10) {
      throw std::invalid_argument("Bitonic comparison input level " +
                                  std::to_string(level) + " is unsupported");
    }
    Ct normalized = MultiplyPlainAndRescale(
        difference,
        ConstantMessage(config_.num_slots, kComparisonInputScale));
    Ct sign;
    sign_.Evaluate(sign, normalized, label);
    ops_.AddScalar(sign, 0.5);
    Bootstrap(sign);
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

  void SortNetwork(Ct& values, std::size_t logical_length,
                   std::size_t logical_blocks, std::size_t block_stride,
                   std::size_t element_stride, const std::string& label,
                   Ct* attached = nullptr) const {
    std::size_t log_length = 0;
    for (std::size_t length = logical_length; length > 1; length >>= 1U) {
      ++log_length;
    }
    for (std::size_t stage = 1; stage <= log_length; ++stage) {
      for (std::size_t part = stage; part > 0; --part) {
        const std::size_t gap = std::size_t{1} << (part - 1);
        const int rotation = static_cast<int>(gap * element_stride);
        Ct partner = Rotate(values, rotation);
        Ct difference;
        context_->Sub(difference, values, partner);
        const auto sign_mask = BitonicPartSignMask(
            config_, logical_length, logical_blocks, block_stride,
            element_stride, stage, part);
        Ct oriented = MultiplyPlainAndRescale(difference, sign_mask);
        Ct keep_left = CompareAndRefresh(
            oriented, label + ":compare:s" + std::to_string(stage) +
                           ":p" + std::to_string(part));
        ops_.Negate(keep_left);
        ops_.AddScalar(keep_left, 1.0);
        keep_left = MultiplyPlainAndRescale(
            keep_left, BitonicLeftMask(config_, logical_length, logical_blocks,
                                       block_stride, element_stride, stage,
                                       part));
        Bootstrap(keep_left);

        Ct sub_diagonal = Rotate(keep_left, -rotation);
        Ct diagonal;
        context_->Add(diagonal, keep_left, sub_diagonal);
        ops_.Negate(diagonal);
        ops_.AddScalar(diagonal, 1.0);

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
    Ct extracted = MultiplyPlainAndRescale(sorted, Stage1RankMask(config_, rank));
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
    Ct extracted = MultiplyPlainAndRescale(sorted, Stage2RankMask(config_, rank));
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
    ops_.MultiplyScalarAndRescale(result, 0.5);
    Bootstrap(result);
    return result;
  }

  Ct BuildCumulativeMask(const Ct& selected, const Ct& threshold,
                         const std::string& label) const {
    Ct difference;
    context_->Sub(difference, selected, threshold);
    Ct cumulative = CompareAndRefresh(difference, label + ":cumulative");
    cumulative = MultiplyPlainAndRescale(cumulative,
                                          ActiveMessage(config_));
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
    return MultiplyPlainAndRescale(rotated,
                                   PackedCubeMask(config_, rank_local));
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

    Ct stage1_sorted;
    context_->Copy(stage1_sorted, input);
    SortNetwork(stage1_sorted, config_.num_experts, config_.sequence_length, 1,
                config_.sequence_length, "Bitonic:stage1");

    Ct topk_mask;
    if (config_.top_k == config_.num_experts) {
      topk_mask = MultiplyPlainAndRescale(input, ActiveMessage(config_));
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
                config_.sequence_length, 1, "Bitonic:stage2", &stage2_valid);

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
  EvkRequest rotation_requests_;
  int fresh_level_ = -1;
  bool prepared_ = false;
};

std::size_t BitonicRoutingConfig::TopT() const {
  return top_k * capacity_factor_numerator * sequence_length /
         (capacity_factor_denominator * num_experts);
}

std::size_t BitonicRoutingConfig::CubeSlots() const {
  return num_experts * sequence_length;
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
      num_slots == 0) {
    throw std::invalid_argument("Bitonic routing dimensions must be positive");
  }
  if (!IsPowerOfTwo(sequence_length) || !IsPowerOfTwo(num_experts) ||
      !IsPowerOfTwo(top_k) || !IsPowerOfTwo(TopT())) {
    throw std::invalid_argument(
        "Bitonic routing requires power-of-two sequence, experts, top-k and TopT");
  }
  if (top_k > num_experts || TopT() > sequence_length ||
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
  const std::size_t cube = config.CubeSlots();
  std::vector<std::size_t> occupied;
  occupied.reserve(config.num_experts * config.sequence_length);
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
