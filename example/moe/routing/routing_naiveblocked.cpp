#include "routing_naiveblocked.h"

#include <algorithm>
#include <cmath>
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
using utils::MatrixBuilder;
using utils::PreparedTransform;

constexpr double kPairwiseInputScale = 0.5;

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

StripedMatrix BuildStage1Diff(const NaiveBlockedRoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t experts = config.num_experts;
  const std::size_t tokens = config.stage1_tokens_per_ct;
  const std::size_t layer_stride = experts * tokens;
  for (std::size_t expert = 0; expert < experts; ++expert) {
    for (std::size_t competitor = 0; competitor < experts; ++competitor) {
      for (std::size_t token = 0; token < tokens; ++token) {
        const std::size_t target = expert * layer_stride +
                                   competitor * tokens + token;
        const std::size_t lhs = expert * layer_stride + token;
        const std::size_t rhs = competitor * layer_stride + token;
        builder.Add(static_cast<int>(target), static_cast<int>(rhs), 1.0);
        builder.Add(static_cast<int>(target), static_cast<int>(lhs), -1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildStage1Sum(const NaiveBlockedRoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t experts = config.num_experts;
  const std::size_t tokens = config.stage1_tokens_per_ct;
  const std::size_t layer_stride = experts * tokens;
  for (std::size_t expert = 0; expert < experts; ++expert) {
    for (std::size_t token = 0; token < tokens; ++token) {
      const std::size_t target = expert * layer_stride + token;
      for (std::size_t row = 0; row < experts; ++row) {
        builder.Add(static_cast<int>(target), static_cast<int>(
                                                 expert * layer_stride +
                                                 row * tokens + token),
                    1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildStage2Transpose(const NaiveBlockedRoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t experts = config.stage2_experts_per_ct;
  const std::size_t block = config.sequence_length;
  const std::size_t cube = block * block;
  for (std::size_t expert = 0; expert < experts; ++expert) {
    for (std::size_t token = 0; token < block; ++token) {
      builder.Add(static_cast<int>(expert * cube + token * block),
                  static_cast<int>(expert * cube + token), 1.0);
    }
  }
  return builder.Finish();
}

StripedMatrix BuildStage2SumRows(const NaiveBlockedRoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t experts = config.stage2_experts_per_ct;
  const std::size_t block = config.sequence_length;
  const std::size_t cube = block * block;
  for (std::size_t expert = 0; expert < experts; ++expert) {
    for (std::size_t column = 0; column < block; ++column) {
      const std::size_t target = expert * cube + column;
      for (std::size_t row = 0; row < block; ++row) {
        builder.Add(static_cast<int>(target), static_cast<int>(
                                                   expert * cube + row * block +
                                                   column),
                    1.0);
      }
    }
  }
  return builder.Finish();
}

}  // namespace

class NaiveBlockedRoutingEngine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context, UserInterface<Word>& interface,
       NaiveBlockedRoutingConfig config,
       NaiveBlockedRoutingDebugHandler debug_handler)
      : context_(std::move(context)),
        interface_(interface),
        config_(std::move(config)),
        debug_handler_(std::move(debug_handler)),
        stage1_sign_(context_, interface_),
        topk_sign_(context_, interface_),
        stage2_sign_(context_, interface_),
        indicator_sign_(context_, interface_),
        ops_(context_, interface_) {
    config_.Validate();
  }

  void Prepare() {
    if (prepared_) return;
    context_->PrepareEvalMod();
    context_->PrepareEvalSpecialFFT(static_cast<int>(config_.num_slots));
    fresh_level_ = context_->boot_param_.GetEndLevel();
    fresh_scale_ = context_->param_.GetScale(fresh_level_);

    const int pairwise_input_level = fresh_level_ - 2;
    const double pairwise_input_scale =
        context_->param_.GetScale(pairwise_input_level);
    stage1_sign_.Prepare(pairwise_input_level, pairwise_input_scale);
    stage2_sign_.Prepare(pairwise_input_level, pairwise_input_scale);
    indicator_sign_.Prepare(fresh_level_ - 1,
                            context_->param_.GetScale(fresh_level_ - 1));
    topk_sign_.Prepare(8, fresh_scale_);

    stage1_diff_ = std::make_unique<PreparedTransform>(
        context_, BuildStage1Diff(config_), fresh_level_);
    stage1_sum_ = std::make_unique<PreparedTransform>(
        context_, BuildStage1Sum(config_),
        stage1_sign_.OutputLevel(pairwise_input_level));
    stage2_transpose_ = std::make_unique<PreparedTransform>(
        context_, BuildStage2Transpose(config_), fresh_level_);
    stage2_sum_rows_ = std::make_unique<PreparedTransform>(
        context_, BuildStage2SumRows(config_),
        stage2_sign_.OutputLevel(pairwise_input_level));
    stage1_diff_->AddRequiredRotations(rotation_requests_);
    stage1_sum_->AddRequiredRotations(rotation_requests_);
    stage2_transpose_->AddRequiredRotations(rotation_requests_);
    stage2_sum_rows_->AddRequiredRotations(rotation_requests_);

    context_->AddRequiredRotations(rotation_requests_,
                                   static_cast<int>(config_.num_slots));
    ops_.AddReplicationRotations(rotation_requests_, config_.num_slots,
                                 config_.sequence_length,
                                 config_.sequence_length, fresh_level_);
    for (std::size_t step = 1; step < config_.num_slots; step <<= 1U) {
      rotation_requests_.AddRequest(
          NormalizeRotation(config_.num_slots, static_cast<long long>(step)),
          fresh_level_);
      rotation_requests_.AddRequest(
          NormalizeRotation(config_.num_slots, -static_cast<long long>(step)),
          fresh_level_);
    }
    interface_.PrepareRotationKey(rotation_requests_);
    prepared_ = true;
  }

  void Bootstrap(Ct& value) const {
    Ct refreshed;
    context_->Boot(refreshed, value, interface_.GetEvkMap());
    value = std::move(refreshed);
  }

  void Bootstrap(std::vector<Ct>& values) const {
    for (auto& value : values) Bootstrap(value);
  }

  const EvkRequest& RotationRequests() const { return rotation_requests_; }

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
          "Ranking-independent plaintext multiplication requires a positive level");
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

  Ct CompareAndAddHalf(const CompositeSign& sign, const Ct& difference,
                       const std::string& label) const {
    Ct result;
    sign.Evaluate(result, difference, label);
    ops_.AddScalar(result, 0.5);
    return result;
  }

  void AddRowZero(Ct& value, const std::vector<Complex>& message) const {
    ops_.AddVector(value, message);
  }

  std::vector<Ct> EvaluateStage1(const std::vector<Ct>& input,
                                 std::vector<Ct>& selected) const {
    std::vector<Ct> masks(input.size());
    selected.resize(input.size());
    const double norm_range = 0.9;
    const double padded = static_cast<double>(config_.num_experts);
    const double scale_factor = 2.0 * norm_range / (padded - 1.0);
    const double offset = -norm_range * (1.0 + 1.0 / (padded - 1.0));
    const double threshold =
        -norm_range + (static_cast<double>(config_.top_k) - 0.5) * scale_factor;
    // Keep the top-k comparator inside CompositeSign's validated domain.
    const double max_shift =
        std::max(std::abs(norm_range - threshold),
                 std::abs(-norm_range - threshold)) *
        2.0;

    for (std::size_t index = 0; index < input.size(); ++index) {
      Ct differences;
      stage1_diff_->Evaluate(context_, differences, input[index],
                             interface_.GetEvkMap());
      differences = MultiplyPlainAndRescale(
          differences,
          ConstantMessage(config_.num_slots, kPairwiseInputScale));
      Ct comparisons = CompareAndAddHalf(
          stage1_sign_, differences,
          "NaiveBlocked:stage1:sign[" + std::to_string(index) + "]");
      Ct loss;
      stage1_sum_->Evaluate(context_, loss, comparisons,
                            interface_.GetEvkMap());
      Bootstrap(loss);
      ops_.MultiplyScalarAndRescale(loss, scale_factor);
      ops_.AddScalar(loss, offset);
      ops_.AddScalar(loss, -threshold);
      ops_.Negate(loss);
      ops_.MultiplyScalarAndRescale(loss, 1.0 / max_shift);
      Debug("NaiveBlocked:stage1:topk_input[" + std::to_string(index) + "]",
            loss);
      Ct mask = CompareAndAddHalf(
          topk_sign_, loss,
          "NaiveBlocked:stage1:topk[" + std::to_string(index) + "]");
      mask = MultiplyPlainAndRescale(mask, Stage1RowZeroMask(index));
      Bootstrap(mask);
      Debug("NaiveBlocked:stage1:mask[" + std::to_string(index) + "]", mask);
      masks[index] = std::move(mask);
      context_->HMult(selected[index], input[index], masks[index],
                      interface_.GetMultiplicationKey(), true);
      Bootstrap(selected[index]);
      Debug("NaiveBlocked:stage1:selected[" + std::to_string(index) + "]",
            selected[index]);
    }
    return masks;
  }

  std::vector<Complex> Stage1RowZeroMask(std::size_t ct_index) const {
    auto mask = ZeroMessage(config_.num_slots);
    const std::size_t token_base = ct_index * config_.stage1_tokens_per_ct;
    for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
      for (std::size_t token = 0; token < config_.stage1_tokens_per_ct; ++token) {
        if (token_base + token < config_.sequence_length) {
          mask[expert * config_.num_experts * config_.stage1_tokens_per_ct +
               token] = 1.0;
        }
      }
    }
    return mask;
  }

  std::vector<Ct> Regroup(const std::vector<Ct>& selected) const {
    std::vector<Ct> result(config_.num_stage2_cts);
    std::vector<std::uint8_t> initialized(result.size(), 0);
    const std::size_t source_layer_stride =
        config_.num_experts * config_.stage1_tokens_per_ct;
    const std::size_t destination_layer_stride =
        config_.sequence_length * config_.sequence_length;
    for (std::size_t source_ct = 0; source_ct < selected.size(); ++source_ct) {
      const std::size_t token_base = source_ct * config_.stage1_tokens_per_ct;
      for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
        Ct isolated = MultiplyPlainAndRescale(
            selected[source_ct], Stage1SourceRowMask(expert));
        const std::size_t destination_ct =
            expert / config_.stage2_experts_per_ct;
        const std::size_t local_expert =
            expert % config_.stage2_experts_per_ct;
        const long long source_base =
            static_cast<long long>(expert * source_layer_stride);
        const long long destination_base = static_cast<long long>(
            local_expert * destination_layer_stride + token_base);
        Ct piece = Rotate(isolated, source_base - destination_base);
        if (!initialized[destination_ct]) {
          result[destination_ct] = std::move(piece);
          initialized[destination_ct] = 1;
        } else {
          context_->Add(result[destination_ct], result[destination_ct], piece);
        }
      }
    }
    for (std::size_t index = 0; index < result.size(); ++index) {
      if (!initialized[index]) throw std::logic_error("NaiveBlocked regroup failed");
      result[index] = MultiplyPlainAndRescale(result[index],
                                              Stage2ValidMask(index));
      Bootstrap(result[index]);
      Debug("NaiveBlocked:stage2:score[" + std::to_string(index) + "]",
            result[index]);
    }
    return result;
  }

  std::vector<Complex> Stage1SourceRowMask(std::size_t expert) const {
    auto mask = ZeroMessage(config_.num_slots);
    const std::size_t stride =
        config_.num_experts * config_.stage1_tokens_per_ct;
    for (std::size_t token = 0; token < config_.stage1_tokens_per_ct; ++token) {
      mask[expert * stride + token] = 1.0;
    }
    return mask;
  }

  std::vector<Complex> Stage2ValidMask(std::size_t ct_index) const {
    auto mask = ZeroMessage(config_.num_slots);
    const std::size_t cube = config_.sequence_length * config_.sequence_length;
    const std::size_t base = ct_index * config_.stage2_experts_per_ct;
    const std::size_t valid =
        std::min(config_.stage2_experts_per_ct,
                 config_.num_experts > base ? config_.num_experts - base
                                             : std::size_t{0});
    for (std::size_t expert = 0; expert < valid; ++expert) {
      for (std::size_t slot = 0; slot < cube; ++slot) {
        mask[expert * cube + slot] = 1.0;
      }
    }
    return mask;
  }

  NaiveBlockedRoutingResult Evaluate(const std::vector<Ct>& stage1_scores) {
    if (!prepared_) throw std::logic_error("NaiveBlockedRoutingEngine is not prepared");
    if (stage1_scores.size() != config_.num_stage1_cts) {
      throw std::invalid_argument("Unexpected NaiveBlocked Stage-1 ciphertext count");
    }
    for (const auto& score : stage1_scores) {
      if (Level(*context_, score) != fresh_level_) {
        throw std::invalid_argument("NaiveBlocked Stage-1 input level mismatch");
      }
    }

    std::vector<Ct> selected;
    std::vector<Ct> stage1_masks = EvaluateStage1(stage1_scores, selected);
    std::vector<Ct> stage2_scores = Regroup(selected);
    std::vector<Ct> stage2_support = Regroup(stage1_masks);

    std::vector<Ct> rank_masks(config_.num_stage2_cts);
    std::vector<Ct> scored_masks(config_.num_stage2_cts);
    const auto half = Stage2RowZeroHalf();
    const auto thresholds = Stage2RankThresholds();
    for (std::size_t block = 0; block < stage2_scores.size(); ++block) {
      Ct by_column;
      context_->Copy(by_column, stage2_scores[block]);
      ops_.Replicate(by_column, config_.num_slots, config_.sequence_length,
                     config_.sequence_length * config_.sequence_length);
      Ct by_row;
      stage2_transpose_->Evaluate(context_, by_row, stage2_scores[block],
                                  interface_.GetEvkMap());
      ops_.Replicate(by_row, config_.num_slots, 1, config_.sequence_length);
      ops_.LevelDownInplace(by_column, Level(*context_, by_row));
      Ct difference;
      context_->Sub(difference, by_column, by_row);
      difference = MultiplyPlainAndRescale(
          difference,
          ConstantMessage(config_.num_slots, kPairwiseInputScale));
      Ct comparisons = CompareAndAddHalf(
          stage2_sign_, difference,
          "NaiveBlocked:stage2:sign[" + std::to_string(block) + "]");
      Ct wins;
      stage2_sum_rows_->Evaluate(context_, wins, comparisons,
                                 interface_.GetEvkMap());
      AddRowZero(wins, half);
      wins = MultiplyPlainAndRescale(wins, Stage2RowZeroMask());
      Bootstrap(wins);
      Debug("NaiveBlocked:stage2:wins[" + std::to_string(block) + "]", wins);

      Ct normalized = MultiplyPlainAndRescale(
          wins, RowZeroScale());
      ops_.Replicate(normalized, config_.num_slots, config_.sequence_length,
                     config_.sequence_length * config_.sequence_length);
      AddRowZero(normalized, thresholds);
      Debug("NaiveBlocked:stage2:normalized[" + std::to_string(block) + "]",
            normalized);

      Ct lower_input;
      context_->Copy(lower_input, normalized);
      ops_.AddScalar(lower_input,
                     0.25 / static_cast<double>(config_.sequence_length));
      Ct lower = CompareAndAddHalf(
          indicator_sign_, lower_input,
          "NaiveBlocked:stage2:lower[" + std::to_string(block) + "]");
      Debug("NaiveBlocked:stage2:lower_mask[" + std::to_string(block) + "]",
            lower);

      Ct upper_input;
      context_->Copy(upper_input, normalized);
      ops_.AddScalar(upper_input,
                     -0.25 / static_cast<double>(config_.sequence_length));
      Ct upper = CompareAndAddHalf(
          indicator_sign_, upper_input,
          "NaiveBlocked:stage2:upper[" + std::to_string(block) + "]");
      ops_.Negate(upper);
      ops_.AddScalar(upper, 1.0);
      Debug("NaiveBlocked:stage2:upper_mask[" + std::to_string(block) + "]",
            upper);
      context_->HMult(rank_masks[block], lower, upper,
                      interface_.GetMultiplicationKey(), true);

      Ct expanded_support;
      context_->Copy(expanded_support, stage2_support[block]);
      ops_.Replicate(expanded_support, config_.num_slots,
                     config_.sequence_length,
                     config_.sequence_length * config_.sequence_length);
      Ct support_aligned;
      context_->LevelDown(support_aligned, expanded_support,
                          Level(*context_, rank_masks[block]));
      Ct supported_rank_mask;
      context_->HMult(supported_rank_mask, rank_masks[block], support_aligned,
                      interface_.GetMultiplicationKey(), true);
      rank_masks[block] = std::move(supported_rank_mask);

      Ct expanded;
      context_->Copy(expanded, stage2_scores[block]);
      ops_.Replicate(expanded, config_.num_slots, config_.sequence_length,
                     config_.sequence_length * config_.sequence_length);
      Ct score_aligned;
      context_->LevelDown(score_aligned, expanded,
                          Level(*context_, rank_masks[block]));
      context_->HMult(scored_masks[block], score_aligned, rank_masks[block],
                      interface_.GetMultiplicationKey(), true);
      Debug("NaiveBlocked:rank_mask[" + std::to_string(block) + "]",
            rank_masks[block]);
      Debug("NaiveBlocked:scored_mask[" + std::to_string(block) + "]",
            scored_masks[block]);
    }
    return {std::move(rank_masks), std::move(scored_masks),
            std::move(selected)};
  }

  std::vector<Complex> Stage2RowZeroMask() const {
    auto mask = ZeroMessage(config_.num_slots);
    const std::size_t cube = config_.sequence_length * config_.sequence_length;
    for (std::size_t expert = 0; expert < config_.stage2_experts_per_ct;
         ++expert) {
      for (std::size_t token = 0; token < config_.sequence_length; ++token) {
        mask[expert * cube + token] = 1.0;
      }
    }
    return mask;
  }

  std::vector<Complex> Stage2RowZeroHalf() const {
    auto message = ZeroMessage(config_.num_slots);
    const std::size_t cube = config_.sequence_length * config_.sequence_length;
    for (std::size_t expert = 0; expert < config_.stage2_experts_per_ct;
         ++expert) {
      for (std::size_t token = 0; token < config_.sequence_length; ++token) {
        message[expert * cube + token] = 0.5;
      }
    }
    return message;
  }

  std::vector<Complex> RowZeroScale() const {
    auto message = ZeroMessage(config_.num_slots);
    const std::size_t cube = config_.sequence_length * config_.sequence_length;
    // Scale the whole rank-indicator coordinate system, including thresholds
    // and band width, so its signs remain in the validated approximation domain.
    const double scale = 0.5 / static_cast<double>(config_.sequence_length);
    for (std::size_t expert = 0; expert < config_.stage2_experts_per_ct;
         ++expert) {
      for (std::size_t token = 0; token < config_.sequence_length; ++token) {
        message[expert * cube + token] = scale;
      }
    }
    return message;
  }

  std::vector<Complex> Stage2RankThresholds() const {
    auto message = ZeroMessage(config_.num_slots);
    const std::size_t cube = config_.sequence_length * config_.sequence_length;
    const double denominator = static_cast<double>(config_.sequence_length);
    for (std::size_t expert = 0; expert < config_.stage2_experts_per_ct;
         ++expert) {
      for (std::size_t rank = 0; rank < config_.TopT(); ++rank) {
        const double value =
            -0.5 * (denominator - static_cast<double>(rank)) / denominator;
        for (std::size_t token = 0; token < config_.sequence_length; ++token) {
          message[expert * cube + rank * config_.sequence_length + token] = value;
        }
      }
    }
    return message;
  }

  void Debug(const std::string& label, const Ct& value) const {
    if (debug_handler_) debug_handler_(label, value);
  }

  std::shared_ptr<BootContext<Word>> context_;
  UserInterface<Word>& interface_;
  NaiveBlockedRoutingConfig config_;
  NaiveBlockedRoutingDebugHandler debug_handler_;
  CompositeSign stage1_sign_;
  CompositeSign topk_sign_;
  CompositeSign stage2_sign_;
  CompositeSign indicator_sign_;
  CkksOps ops_;
  std::unique_ptr<PreparedTransform> stage1_diff_;
  std::unique_ptr<PreparedTransform> stage1_sum_;
  std::unique_ptr<PreparedTransform> stage2_transpose_;
  std::unique_ptr<PreparedTransform> stage2_sum_rows_;
  EvkRequest rotation_requests_;
  int fresh_level_ = -1;
  double fresh_scale_ = 0.0;
  bool prepared_ = false;
};

std::size_t NaiveBlockedRoutingConfig::TopT() const {
  return top_k * capacity_factor_numerator * sequence_length /
         (capacity_factor_denominator * num_experts);
}

void NaiveBlockedRoutingConfig::Init(std::size_t slots) {
  num_slots = slots;
  if (num_experts == 0 || sequence_length == 0) {
    throw std::invalid_argument("NaiveBlocked routing dimensions must be positive");
  }
  if (num_slots % (num_experts * num_experts) != 0 ||
      num_slots % (sequence_length * sequence_length) != 0) {
    throw std::invalid_argument("NaiveBlocked routing slot divisibility failed");
  }
  stage1_tokens_per_ct = num_slots / (num_experts * num_experts);
  stage2_experts_per_ct = num_slots / (sequence_length * sequence_length);
  num_stage1_cts = CeilDiv(sequence_length, stage1_tokens_per_ct);
  num_stage2_cts = CeilDiv(num_experts, stage2_experts_per_ct);
  Validate();
}

void NaiveBlockedRoutingConfig::Validate() const {
  if (sequence_length == 0 || num_experts == 0 || top_k == 0 ||
      capacity_factor_numerator == 0 || capacity_factor_denominator == 0 ||
      num_slots == 0 || stage1_tokens_per_ct == 0 ||
      stage2_experts_per_ct == 0) {
    throw std::invalid_argument("NaiveBlocked routing dimensions must be positive");
  }
  if (!IsPowerOfTwo(sequence_length) || !IsPowerOfTwo(num_experts) ||
      !IsPowerOfTwo(top_k) || !IsPowerOfTwo(TopT())) {
    throw std::invalid_argument(
        "NaiveBlocked routing requires power-of-two sequence, experts, top-k and TopT");
  }
  if (top_k > num_experts || TopT() > sequence_length ||
      num_slots % (num_experts * num_experts) != 0 ||
      num_slots % (sequence_length * sequence_length) != 0 ||
      !IsPowerOfTwo(stage1_tokens_per_ct) ||
      !IsPowerOfTwo(stage2_experts_per_ct)) {
    throw std::invalid_argument("NaiveBlocked routing layout constraint failed");
  }
}

NaiveBlockedRoutingEngine::NaiveBlockedRoutingEngine(
    std::shared_ptr<BootContext<Word>> context, UserInterface<Word>& interface,
    NaiveBlockedRoutingConfig config,
    NaiveBlockedRoutingDebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

NaiveBlockedRoutingEngine::~NaiveBlockedRoutingEngine() = default;

void NaiveBlockedRoutingEngine::Prepare() { impl_->Prepare(); }

void NaiveBlockedRoutingEngine::Bootstrap(Ct& value) const {
  impl_->Bootstrap(value);
}

void NaiveBlockedRoutingEngine::Bootstrap(std::vector<Ct>& values) const {
  impl_->Bootstrap(values);
}

NaiveBlockedRoutingResult NaiveBlockedRoutingEngine::Evaluate(
    const std::vector<Ct>& stage1_scores) {
  return impl_->Evaluate(stage1_scores);
}

const EvkRequest& NaiveBlockedRoutingEngine::RotationRequests() const {
  return impl_->RotationRequests();
}

void ValidateNaiveBlockedRoutingLayout(
    const NaiveBlockedRoutingConfig& config) {
  config.Validate();
  const std::size_t stage1_cube =
      config.num_experts * config.num_experts * config.stage1_tokens_per_ct;
  const std::size_t stage2_cube =
      config.stage2_experts_per_ct * config.sequence_length *
      config.sequence_length;
  if (stage1_cube != config.num_slots || stage2_cube > config.num_slots) {
    throw std::logic_error("NaiveBlocked cube footprint mismatch");
  }
  if (config.num_stage1_cts !=
      CeilDiv(config.sequence_length, config.stage1_tokens_per_ct) ||
      config.num_stage2_cts !=
      CeilDiv(config.num_experts, config.stage2_experts_per_ct)) {
    throw std::logic_error("NaiveBlocked ciphertext count mismatch");
  }
}

}  // namespace cheddar::moe
