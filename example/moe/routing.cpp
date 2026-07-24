#include "routing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "composite_sign.h"
#include "utils.h"

namespace cheddar::moe {
namespace {

using Word = std::uint32_t;
using Ct = Ciphertext<Word>;
using Clock = std::chrono::steady_clock;
using utils::ApplyPlain;
using utils::Level;
using utils::MatrixBuilder;
using utils::PreparedTransform;
using utils::ReplicatePlain;

StripedMatrix MakeStage1DiffMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int rows = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  for (int expert = 0; expert < experts; ++expert) {
    for (int competitor = 0; competitor < experts; ++competitor) {
      if (expert == competitor) continue;
      for (int token = 0; token < tokens; ++token) {
        const int target = expert * rows * tokens + competitor * tokens + token;
        const int competitor_score = competitor * rows * tokens + token;
        const int expert_score = expert * rows * tokens + token;
        builder.Add(target, competitor_score, 1.0);
        builder.Add(target, expert_score, -1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1SumMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int rows = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < tokens; ++token) {
      const int target = expert * rows * tokens + token;
      for (int row = 0; row < rows; ++row) {
        const int source = expert * rows * tokens + row * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1ToStage2Matrix(const RoutingConfig& config,
                                       std::size_t block) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int stage1_rows = static_cast<int>(config.stage1_rows);
  const int sequence = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.stage2_block_size);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < block_size; ++token) {
      const int global_token = static_cast<int>(block) * block_size + token;
      const int source = expert * stage1_rows * sequence + global_token;
      const int target = expert * block_size * block_size + token;
      builder.Add(target, source, 1.0);
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2InputTransposeMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.stage2_block_size);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < size; ++token) {
      const int target = expert * size * size + token * size;
      const int source = expert * size * size + token;
      builder.Add(target, source, 1.0);
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2PairTransposeMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.stage2_block_size);
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = 0; row < size; ++row) {
      for (int column = 0; column < size; ++column) {
        const int source = expert * size * size + row * size + column;
        const int target = expert * size * size + column * size + row;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2SumRowsMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.stage2_block_size);
  for (int expert = 0; expert < experts; ++expert) {
    for (int column = 0; column < size; ++column) {
      const int target = expert * size * size + column;
      for (int row = 0; row < size; ++row) {
        const int source = expert * size * size + row * size + column;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

void RequireClose(Complex actual, double expected, const char* operation) {
  if (std::abs(actual - expected) > 1e-10) {
    throw std::logic_error(std::string(operation) +
                           " plaintext layout validation failed");
  }
}

}  // namespace

std::size_t RoutingConfig::TopT() const {
  return top_k * capacity_factor_numerator * sequence_length /
         (capacity_factor_denominator * num_experts);
}

std::size_t RoutingConfig::NumStage2Blocks() const {
  return (sequence_length + stage2_block_size - 1) / stage2_block_size;
}

void RoutingConfig::Validate() const {
  if (sequence_length != 128 || num_experts != 8 || top_k != 2 ||
      capacity_factor_numerator != 2 || capacity_factor_denominator != 1 ||
      num_slots != (1U << 15) || stage1_rows != 8 ||
      stage2_block_size != 64) {
    throw std::invalid_argument(
        "The initial Cheddar routing_matrix port supports only "
        "sequence_length=128, num_experts=8, top_k=2, "
        "capacity_factor=2, and 32768 slots");
  }
  if (TopT() > stage2_block_size || NumStage2Blocks() != 2) {
    throw std::invalid_argument("Unsupported rank/block configuration");
  }
}

void ValidateRoutingLayout(const RoutingConfig& config) {
  config.Validate();
  const int experts = static_cast<int>(config.num_experts);
  const int stage1_rows = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.stage2_block_size);

  std::vector<Complex> stage1(config.num_slots, Complex{0.0, 0.0});
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < tokens; ++token) {
      stage1[expert * stage1_rows * tokens + token] =
          expert * 1000.0 + token;
    }
  }
  const auto stage1_diff = ApplyPlain(MakeStage1DiffMatrix(config), stage1);
  for (int expert = 0; expert < experts; ++expert) {
    for (int competitor = 0; competitor < experts; ++competitor) {
      for (int token = 0; token < tokens; ++token) {
        const int index =
            expert * stage1_rows * tokens + competitor * tokens + token;
        RequireClose(stage1_diff[index],
                     (competitor - expert) * 1000.0, "stage1_diff");
      }
    }
  }

  const auto stage1_sum =
      ApplyPlain(MakeStage1SumMatrix(config), stage1_diff);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < tokens; ++token) {
      double expected = 0.0;
      for (int competitor = 0; competitor < experts; ++competitor) {
        expected += (competitor - expert) * 1000.0;
      }
      RequireClose(stage1_sum[expert * stage1_rows * tokens + token],
                   expected, "stage1_sum");
    }
  }

  for (int block = 0; block < 2; ++block) {
    const auto packed = ApplyPlain(
        MakeStage1ToStage2Matrix(config, block), stage1);
    for (int expert = 0; expert < experts; ++expert) {
      for (int token = 0; token < block_size; ++token) {
        RequireClose(packed[expert * block_size * block_size + token],
                     expert * 1000.0 + block * block_size + token,
                     "stage1_to_stage2");
      }
    }
  }

  std::vector<Complex> left(config.num_slots, Complex{0.0, 0.0});
  std::vector<Complex> right(config.num_slots, Complex{0.0, 0.0});
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < block_size; ++token) {
      left[expert * block_size * block_size + token] =
          expert * 1000.0 + token;
      right[expert * block_size * block_size + token] =
          expert * 1000.0 + block_size + token;
    }
  }

  const auto left_transposed =
      ApplyPlain(MakeStage2InputTransposeMatrix(config), left);
  const auto right_transposed =
      ApplyPlain(MakeStage2InputTransposeMatrix(config), right);
  const auto left_by_column = ReplicatePlain(
      left, config.stage2_block_size,
      config.stage2_block_size * config.stage2_block_size);
  const auto left_by_row =
      ReplicatePlain(left_transposed, 1, config.stage2_block_size);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < block_size; ++token) {
      const int index = expert * block_size * block_size + token * block_size;
      RequireClose(left_transposed[index], expert * 1000.0 + token,
                   "stage2_input_transpose");
      RequireClose(right_transposed[index],
                   expert * 1000.0 + block_size + token,
                   "stage2_input_transpose");
    }
    for (int row = 0; row < block_size; ++row) {
      for (int column = 0; column < block_size; ++column) {
        const int index = expert * block_size * block_size +
                          row * block_size + column;
        RequireClose(left_by_column[index], expert * 1000.0 + column,
                     "stage2_replicate_rows");
        RequireClose(left_by_row[index], expert * 1000.0 + row,
                     "stage2_replicate_columns");
      }
    }
  }

  std::vector<Complex> pair_values(config.num_slots, Complex{0.0, 0.0});
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = 0; row < block_size; ++row) {
      for (int column = 0; column < block_size; ++column) {
        pair_values[expert * block_size * block_size + row * block_size +
                    column] = row * 100.0 + column;
      }
    }
  }
  const auto pair_transposed =
      ApplyPlain(MakeStage2PairTransposeMatrix(config), pair_values);
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = 0; row < block_size; ++row) {
      for (int column = 0; column < block_size; ++column) {
        const int index = expert * block_size * block_size +
                          row * block_size + column;
        RequireClose(pair_transposed[index], column * 100.0 + row,
                     "stage2_pair_transpose");
      }
    }
  }

  const auto sum_rows =
      ApplyPlain(MakeStage2SumRowsMatrix(config), pair_values);
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < block_size; ++token) {
      double expected = 0.0;
      for (int row = 0; row < block_size; ++row) {
        expected += row * 100.0 + token;
      }
      RequireClose(sum_rows[expert * block_size * block_size + token],
                   expected, "stage2_sum_rows");
    }
  }
}

class RoutingEngine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, RoutingConfig config)
      : context_(std::move(context)),
        interface_(interface),
        config_(std::move(config)),
        sign_(context_, interface_),
        ops_(context_, interface_) {
    config_.Validate();
  }

  void Prepare() {
    if (prepared_) return;
    std::cout << "[Prepare] Cheddar bootstrapping and routing transforms"
              << std::endl;
    context_->PrepareEvalMod();
    context_->PrepareEvalSpecialFFT(static_cast<int>(config_.num_slots));

    const int fresh_level = context_->boot_param_.GetEndLevel();
    const double fresh_scale = context_->param_.GetScale(fresh_level);
    const int sign_output_level = fresh_level - 5;

    stage1_diff_ = std::make_unique<PreparedTransform>(
        context_, MakeStage1DiffMatrix(config_), fresh_level);
    stage1_sum_ = std::make_unique<PreparedTransform>(
        context_, MakeStage1SumMatrix(config_), sign_output_level);

    for (std::size_t block = 0; block < config_.NumStage2Blocks(); ++block) {
      stage1_to_stage2_.push_back(std::make_unique<PreparedTransform>(
          context_, MakeStage1ToStage2Matrix(config_, block), fresh_level));
    }

    const int stage2_input_level = fresh_level - 1;
    stage2_input_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2InputTransposeMatrix(config_), stage2_input_level);
    stage2_sum_rows_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2SumRowsMatrix(config_), sign_output_level);
    stage2_pair_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2PairTransposeMatrix(config_), sign_output_level);
    stage2_sum_rows_after_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2SumRowsMatrix(config_), sign_output_level - 1);

    EvkRequest request;
    context_->AddRequiredRotations(request, static_cast<int>(config_.num_slots));
    AddTransformRotations(request);
    ops_.AddReplicationRotations(
        request, config_.num_slots, config_.stage2_block_size,
        config_.stage2_block_size, fresh_level);
    interface_.PrepareRotationKey(request);

    sign_.Prepare(fresh_level, fresh_scale);
    sign_.Prepare(fresh_level - 1, fresh_scale);
    sign_.Prepare(fresh_level - 2, fresh_scale);
    prepared_ = true;
    std::cout << "[Prepare] Routing transforms and keys are ready" << std::endl;
  }

  void Bootstrap(Ct& value) const {
    Ct refreshed;
    context_->Boot(refreshed, value, interface_.GetEvkMap());
    value = std::move(refreshed);
  }

  RoutingResult Evaluate(const Ct& stage1_scores) {
    if (!prepared_) {
      throw std::logic_error("RoutingEngine::Prepare must be called first");
    }
    const auto total_start = Clock::now();

    std::cout << "[Stage 1] Token-to-expert top-k" << std::endl;
    Ct stage1_diff;
    stage1_diff_->Evaluate(context_, stage1_diff, stage1_scores,
                           interface_.GetEvkMap());
    Ct comparisons;
    Compare(comparisons, stage1_diff);

    Ct losses;
    stage1_sum_->Evaluate(context_, losses, comparisons,
                          interface_.GetEvkMap());

    const double padded_experts = static_cast<double>(config_.num_experts);
    const double scale_factor =
        2.0 * config_.norm_range / (padded_experts - 1.0);
    const double offset =
        -config_.norm_range * (1.0 + 1.0 / (padded_experts - 1.0));
    const double topk_threshold =
        -config_.norm_range +
        (static_cast<double>(config_.top_k) - 0.5) * 2.0 *
            config_.norm_range / (padded_experts - 1.0);
    const double max_shift =
        std::max(std::abs(config_.norm_range - topk_threshold),
                 std::abs(-config_.norm_range - topk_threshold));

    ops_.MultiplyScalarAndRescale(losses, scale_factor);
    ops_.AddScalar(losses, offset);
    ops_.AddScalar(losses, -topk_threshold);
    ops_.Negate(losses);
    ops_.MultiplyScalarAndRescale(losses, 1.0 / max_shift);
    Bootstrap(losses);

    Ct topk_mask;
    Compare(topk_mask, losses);
    ApplyStage1RowZeroMask(topk_mask);

    Ct scores_at_mask_level;
    context_->LevelDown(scores_at_mask_level, stage1_scores,
                        Level(*context_, topk_mask));
    Ct selected_scores;
    context_->HMult(selected_scores, scores_at_mask_level, topk_mask,
                    interface_.GetMultiplicationKey(), true);
    Bootstrap(selected_scores);

    std::cout << "[Transform] Stage 1 layout to Stage 2 token blocks"
              << std::endl;
    std::vector<Ct> block_scores(config_.NumStage2Blocks());
    for (std::size_t block = 0; block < block_scores.size(); ++block) {
      stage1_to_stage2_[block]->Evaluate(
          context_, block_scores[block], selected_scores,
          interface_.GetEvkMap());
    }

    std::cout << "[Stage 2] Expert-to-token capacity ranking" << std::endl;
    std::vector<Ct> win_counts(config_.NumStage2Blocks());
    std::vector<std::uint8_t> initialized(config_.NumStage2Blocks(), 0);
    std::vector<Ct> values_by_column(config_.NumStage2Blocks());
    std::vector<Ct> values_by_row(config_.NumStage2Blocks());

    for (std::size_t block = 0; block < block_scores.size(); ++block) {
      context_->Copy(values_by_column[block], block_scores[block]);
      ReplicateRows(values_by_column[block]);

      stage2_input_transpose_->Evaluate(
          context_, values_by_row[block], block_scores[block],
          interface_.GetEvkMap());
      ReplicateColumns(values_by_row[block]);
      ops_.LevelDownInplace(values_by_column[block],
                            Level(*context_, values_by_row[block]));
    }

    for (std::size_t block = 0; block < block_scores.size(); ++block) {
      Ct diff;
      context_->Sub(diff, values_by_column[block], values_by_row[block]);
      Ct cmp;
      Compare(cmp, diff);
      Ct contribution;
      stage2_sum_rows_->Evaluate(context_, contribution, cmp,
                                 interface_.GetEvkMap());
      ops_.LevelDownInplace(contribution,
                            context_->boot_param_.GetEndLevel() - 7);
      ops_.Accumulate(win_counts[block], initialized[block],
                      std::move(contribution));
    }

    for (std::size_t left = 0; left < block_scores.size(); ++left) {
      for (std::size_t right = left + 1; right < block_scores.size(); ++right) {
        Ct diff;
        context_->Sub(diff, values_by_column[left], values_by_row[right]);
        Ct cmp;
        Compare(cmp, diff);

        Ct left_contribution;
        stage2_sum_rows_->Evaluate(context_, left_contribution, cmp,
                                   interface_.GetEvkMap());
        ops_.LevelDownInplace(left_contribution,
                              context_->boot_param_.GetEndLevel() - 7);
        ops_.Accumulate(win_counts[left], initialized[left],
                        std::move(left_contribution));

        ops_.Negate(cmp);
        ops_.AddScalar(cmp, 1.0);
        Ct transposed;
        stage2_pair_transpose_->Evaluate(
            context_, transposed, cmp, interface_.GetEvkMap());
        Ct right_contribution;
        stage2_sum_rows_after_transpose_->Evaluate(
            context_, right_contribution, transposed,
            interface_.GetEvkMap());
        ops_.Accumulate(win_counts[right], initialized[right],
                        std::move(right_contribution));
      }
    }

    for (std::size_t block = 0; block < win_counts.size(); ++block) {
      if (!initialized[block]) {
        throw std::logic_error("Missing Stage 2 win-count contribution");
      }
      AddStage2RowZero(win_counts[block], 0.5);
      Bootstrap(win_counts[block]);
    }

    RoutingResult result;
    result.rank_masks.resize(config_.NumStage2Blocks());
    result.scored_masks.resize(config_.NumStage2Blocks());
    for (std::size_t block = 0; block < win_counts.size(); ++block) {
      Ct shifted;
      context_->Copy(shifted, win_counts[block]);
      ReplicateRows(shifted);
      ops_.MultiplyScalarAndRescale(
          shifted, 1.0 / static_cast<double>(config_.sequence_length));
      AddRankThresholds(shifted);

      Ct lower_input;
      context_->Copy(lower_input, shifted);
      ops_.AddScalar(lower_input,
                     0.5 / static_cast<double>(config_.sequence_length));
      Ct lower;
      Compare(lower, lower_input);

      Ct upper_input;
      context_->Copy(upper_input, shifted);
      ops_.AddScalar(upper_input,
                     -0.5 / static_cast<double>(config_.sequence_length));
      Ct upper;
      Compare(upper, upper_input);
      ops_.Negate(upper);
      ops_.AddScalar(upper, 1.0);

      context_->HMult(result.rank_masks[block], lower, upper,
                      interface_.GetMultiplicationKey(), true);

      Ct expanded_scores;
      context_->Copy(expanded_scores, block_scores[block]);
      ReplicateRows(expanded_scores);
      Ct scores_aligned;
      context_->LevelDown(scores_aligned, expanded_scores,
                          Level(*context_, result.rank_masks[block]));
      context_->HMult(result.scored_masks[block], scores_aligned,
                      result.rank_masks[block],
                      interface_.GetMultiplicationKey(), true);
    }

    cudaDeviceSynchronize();
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - total_start).count();
    std::cout << "[Routing] Core evaluation completed in " << elapsed << " s"
              << std::endl;
    return result;
  }

 private:
  void AddTransformRotations(EvkRequest& request) const {
    stage1_diff_->AddRequiredRotations(request);
    stage1_sum_->AddRequiredRotations(request);
    for (const auto& transform : stage1_to_stage2_) {
      transform->AddRequiredRotations(request);
    }
    stage2_input_transpose_->AddRequiredRotations(request);
    stage2_sum_rows_->AddRequiredRotations(request);
    stage2_pair_transpose_->AddRequiredRotations(request);
    stage2_sum_rows_after_transpose_->AddRequiredRotations(request);
  }

  void ReplicateRows(Ct& value) const {
    ops_.Replicate(value, config_.num_slots, config_.stage2_block_size,
                   config_.stage2_block_size * config_.stage2_block_size);
  }

  void ReplicateColumns(Ct& value) const {
    ops_.Replicate(value, config_.num_slots, 1, config_.stage2_block_size);
  }

  void Compare(Ct& result, const Ct& input) const {
    sign_.Evaluate(result, input);
    ops_.AddScalar(result, 0.5);
  }

  void ApplyStage1RowZeroMask(Ct& value) const {
    std::vector<Complex> mask(config_.num_slots, Complex{0.0, 0.0});
    for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
      for (std::size_t token = 0; token < config_.sequence_length; ++token) {
        const std::size_t index =
            expert * config_.stage1_rows * config_.sequence_length + token;
        mask[index] = 1.0;
      }
    }
    ops_.MultiplyPlainAndRescale(value, mask);
  }

  void AddStage2RowZero(Ct& value, double scalar) const {
    std::vector<Complex> message(config_.num_slots, Complex{0.0, 0.0});
    const std::size_t size = config_.stage2_block_size;
    for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
      for (std::size_t token = 0; token < size; ++token) {
        message[expert * size * size + token] = scalar;
      }
    }
    ops_.AddVector(value, message);
  }

  void AddRankThresholds(Ct& value) const {
    std::vector<Complex> thresholds(config_.num_slots,
                                    Complex{0.0, 0.0});
    const std::size_t size = config_.stage2_block_size;
    const double comparison_base =
        static_cast<double>(config_.sequence_length);
    for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
      for (std::size_t rank = 0; rank < config_.TopT(); ++rank) {
        const double center = comparison_base - 0.5 - rank;
        for (std::size_t token = 0; token < size; ++token) {
          const std::size_t index =
              expert * size * size + rank * size + token;
          thresholds[index] = -center / comparison_base;
        }
      }
    }
    ops_.AddVector(value, thresholds);
  }

  std::shared_ptr<BootContext<Word>> context_;
  UserInterface<Word>& interface_;
  RoutingConfig config_;
  CompositeSign sign_;
  utils::CkksOps ops_;
  bool prepared_ = false;

  std::unique_ptr<PreparedTransform> stage1_diff_;
  std::unique_ptr<PreparedTransform> stage1_sum_;
  std::vector<std::unique_ptr<PreparedTransform>> stage1_to_stage2_;
  std::unique_ptr<PreparedTransform> stage2_input_transpose_;
  std::unique_ptr<PreparedTransform> stage2_sum_rows_;
  std::unique_ptr<PreparedTransform> stage2_pair_transpose_;
  std::unique_ptr<PreparedTransform> stage2_sum_rows_after_transpose_;
};

RoutingEngine::RoutingEngine(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             RoutingConfig config)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config))) {}

RoutingEngine::~RoutingEngine() = default;

void RoutingEngine::Prepare() { impl_->Prepare(); }

void RoutingEngine::Bootstrap(Ct& value) const { impl_->Bootstrap(value); }

RoutingResult RoutingEngine::Evaluate(const Ct& stage1_scores) {
  return impl_->Evaluate(stage1_scores);
}

}  // namespace cheddar::moe
