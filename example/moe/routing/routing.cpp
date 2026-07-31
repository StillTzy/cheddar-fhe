#include "routing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "composite_sign.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

using Word = RoutingWord;
using Ct = Ciphertext<Word>;
using Clock = std::chrono::steady_clock;
using utils::ApplyPlain;
using utils::Level;
using utils::MatrixBuilder;
using utils::PreparedTransform;
using utils::ReplicatePlain;

StripedMatrix MakeStage1DiffMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.stage1_rows);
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

StripedMatrix MakeStage1ValuesByExpertMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int size = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  for (int expert = 0; expert < size; ++expert) {
    for (int competitor = 0; competitor < size; ++competitor) {
      for (int token = 0; token < tokens; ++token) {
        const int target = expert * size * tokens + competitor * tokens + token;
        const int source = expert * size * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1ValuesByCompetitorMatrix(
    const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int size = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  for (int expert = 0; expert < size; ++expert) {
    for (int competitor = 0; competitor < size; ++competitor) {
      for (int token = 0; token < tokens; ++token) {
        const int target = expert * size * tokens + competitor * tokens + token;
        const int source = competitor * size * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1SumMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.stage1_rows);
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

StripedMatrix MakeStage1TransposeSumMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int size = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  for (int competitor = 0; competitor < size; ++competitor) {
    for (int token = 0; token < tokens; ++token) {
      const int target = competitor * size * tokens + token;
      for (int expert = 0; expert < size; ++expert) {
        const int source = expert * size * tokens + competitor * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1ToStage2Matrix(
    const RoutingConfig& config, std::size_t source_ciphertext,
    std::size_t destination_ciphertext) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int local_experts = static_cast<int>(config.stage1_rows);
  const int stage1_rows = static_cast<int>(config.stage1_rows);
  const int sequence = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.Stage2BlockSize());
  const int blocks_per_ciphertext =
      static_cast<int>(config.Stage2BlocksPerCiphertext());
  const int cube_size =
      static_cast<int>(config.num_experts) * block_size * block_size;
  for (int local_expert = 0; local_expert < local_experts; ++local_expert) {
    const int expert = static_cast<int>(source_ciphertext) * local_experts +
                       local_expert;
    if (expert >= static_cast<int>(config.num_experts)) continue;
    for (int local_block = 0; local_block < blocks_per_ciphertext;
         ++local_block) {
      const int global_block =
          static_cast<int>(destination_ciphertext) * blocks_per_ciphertext +
          local_block;
      if (global_block >= static_cast<int>(config.NumStage2Blocks())) continue;
      for (int token = 0; token < block_size; ++token) {
        const int global_token = global_block * block_size + token;
        const int source =
            local_expert * stage1_rows * sequence + global_token;
        const int target = local_block * cube_size +
                           expert * block_size * block_size + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2InputTransposeMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.Stage2BlockSize());
  const int cube_size = experts * size * size;
  for (int block = 0;
       block < static_cast<int>(config.Stage2BlocksPerCiphertext()); ++block) {
    for (int expert = 0; expert < experts; ++expert) {
      for (int token = 0; token < size; ++token) {
        const int target = block * cube_size + expert * size * size +
                           token * size;
        const int source = block * cube_size + expert * size * size + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2PairTransposeMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.Stage2BlockSize());
  const int cube_size = experts * size * size;
  for (int block = 0;
       block < static_cast<int>(config.Stage2BlocksPerCiphertext()); ++block) {
    for (int expert = 0; expert < experts; ++expert) {
      for (int row = 0; row < size; ++row) {
        for (int column = 0; column < size; ++column) {
          const int source = block * cube_size + expert * size * size +
                             row * size + column;
          const int target = block * cube_size + expert * size * size +
                             column * size + row;
          builder.Add(target, source, 1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2SumRowsMatrix(const RoutingConfig& config) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.Stage2BlockSize());
  const int cube_size = experts * size * size;
  for (int block = 0;
       block < static_cast<int>(config.Stage2BlocksPerCiphertext()); ++block) {
    for (int expert = 0; expert < experts; ++expert) {
      for (int column = 0; column < size; ++column) {
        const int target =
            block * cube_size + expert * size * size + column;
        for (int row = 0; row < size; ++row) {
          const int source = block * cube_size + expert * size * size +
                             row * size + column;
          builder.Add(target, source, 1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2PairTransposeSumMatrix(const RoutingConfig& config,
                                               std::size_t shift) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.num_experts);
  const int size = static_cast<int>(config.Stage2BlockSize());
  const int blocks = static_cast<int>(config.Stage2BlocksPerCiphertext());
  const int cube_size = experts * size * size;
  for (int left_block = 0; left_block < blocks; ++left_block) {
    const int right_block = (left_block + static_cast<int>(shift)) % blocks;
    for (int expert = 0; expert < experts; ++expert) {
      for (int right_token = 0; right_token < size; ++right_token) {
        const int target = right_block * cube_size + expert * size * size +
                           right_token;
        for (int left_token = 0; left_token < size; ++left_token) {
          const int source = left_block * cube_size + expert * size * size +
                             right_token * size + left_token;
          builder.Add(target, source, 1.0);
        }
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

std::size_t RoutingConfig::PaddedExperts() const {
  return NumStage1Blocks() * stage1_rows;
}

std::size_t RoutingConfig::NumStage1Blocks() const {
  return (num_experts + stage1_rows - 1) / stage1_rows;
}

std::size_t RoutingConfig::NumStage1Ciphertexts() const {
  return NumStage1Blocks();
}

std::size_t RoutingConfig::Stage2BlockSize() const {
  std::size_t size = 1;
  while (size * 2 <= num_slots / (size * 2 * num_experts)) size *= 2;
  return size;
}

std::size_t RoutingConfig::NumStage2Blocks() const {
  return (sequence_length + Stage2BlockSize() - 1) / Stage2BlockSize();
}

std::size_t RoutingConfig::Stage2BlocksPerCiphertext() const {
  return num_slots /
         (num_experts * Stage2BlockSize() * Stage2BlockSize());
}

std::size_t RoutingConfig::NumStage2Ciphertexts() const {
  return (NumStage2Blocks() + Stage2BlocksPerCiphertext() - 1) /
         Stage2BlocksPerCiphertext();
}

void RoutingConfig::Validate() const {
  if (sequence_length != 128 ||
      !((num_experts == 8 && top_k == 2) ||
        (num_experts == 64 && top_k == 4)) ||
      capacity_factor_numerator != 2 || capacity_factor_denominator != 1 ||
      num_slots != (1U << 15) || stage1_rows != 16) {
    throw std::invalid_argument(
        "Cheddar routing_matrix supports sequence_length=128, "
        "(num_experts, top_k) in {(8, 2), (64, 4)}, "
        "capacity_factor=2, and 32768 slots");
  }
  const std::size_t stage1_size = stage1_rows * stage1_rows * sequence_length;
  const std::size_t stage2_size =
      num_experts * Stage2BlockSize() * Stage2BlockSize();
  if (stage1_size != num_slots || stage2_size == 0 ||
      num_slots % stage2_size != 0 ||
      NumStage2Blocks() % Stage2BlocksPerCiphertext() != 0 ||
      TopT() > Stage2BlockSize()) {
    throw std::invalid_argument("Unsupported rank/block configuration");
  }
}

void ValidateRoutingLayout(const RoutingConfig& config) {
  config.Validate();
  const int experts = static_cast<int>(config.num_experts);
  const int local_experts = static_cast<int>(config.stage1_rows);
  const int tokens = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.Stage2BlockSize());
  const int blocks_per_ciphertext =
      static_cast<int>(config.Stage2BlocksPerCiphertext());
  const int stage2_cube_size = experts * block_size * block_size;

  std::vector<std::vector<Complex>> stage1(
      config.NumStage1Ciphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (int expert = 0; expert < experts; ++expert) {
    const int ciphertext = expert / local_experts;
    const int local_expert = expert % local_experts;
    for (int token = 0; token < tokens; ++token) {
      stage1[ciphertext][local_expert * local_experts * tokens + token] =
          expert * 1000.0 + token;
    }
  }

  const auto same_diff =
      ApplyPlain(MakeStage1DiffMatrix(config), stage1.front());
  for (int expert = 0; expert < local_experts; ++expert) {
    for (int competitor = 0; competitor < local_experts; ++competitor) {
      const int index = expert * local_experts * tokens + competitor * tokens;
      const double expert_score = expert < experts ? expert * 1000.0 : 0.0;
      const double competitor_score =
          competitor < experts ? competitor * 1000.0 : 0.0;
      RequireClose(same_diff[index], competitor_score - expert_score,
                   "stage1_diff");
    }
  }

  if (config.NumStage1Ciphertexts() > 1) {
    const auto left =
        ApplyPlain(MakeStage1ValuesByExpertMatrix(config), stage1[0]);
    const auto right =
        ApplyPlain(MakeStage1ValuesByCompetitorMatrix(config), stage1[1]);
    for (int expert = 0; expert < local_experts; ++expert) {
      for (int competitor = 0; competitor < local_experts; ++competitor) {
        const int index =
            expert * local_experts * tokens + competitor * tokens;
        RequireClose(right[index] - left[index],
                     (local_experts + competitor) * 1000.0 -
                         expert * 1000.0,
                     "stage1_cross_diff");
      }
    }
  }

  for (std::size_t destination = 0;
       destination < config.NumStage2Ciphertexts(); ++destination) {
    std::vector<Complex> packed(config.num_slots, Complex{0.0, 0.0});
    for (std::size_t source = 0; source < config.NumStage1Ciphertexts();
         ++source) {
      const auto contribution = ApplyPlain(
          MakeStage1ToStage2Matrix(config, source, destination),
          stage1[source]);
      for (std::size_t index = 0; index < packed.size(); ++index) {
        packed[index] += contribution[index];
      }
    }
    for (int local_block = 0; local_block < blocks_per_ciphertext;
         ++local_block) {
      const int global_block =
          static_cast<int>(destination) * blocks_per_ciphertext + local_block;
      for (int expert = 0; expert < experts; ++expert) {
        for (int token = 0; token < block_size; ++token) {
          const int index = local_block * stage2_cube_size +
                            expert * block_size * block_size + token;
          RequireClose(packed[index], expert * 1000.0 +
                                           global_block * block_size + token,
                       "stage1_to_stage2");
        }
      }
    }
  }

  std::vector<Complex> stage2(config.num_slots, Complex{0.0, 0.0});
  for (int block = 0; block < blocks_per_ciphertext; ++block) {
    for (int expert = 0; expert < experts; ++expert) {
      for (int token = 0; token < block_size; ++token) {
        stage2[block * stage2_cube_size + expert * block_size * block_size +
               token] = block * 10000.0 + expert * 100.0 + token;
      }
    }
  }
  const auto transposed =
      ApplyPlain(MakeStage2InputTransposeMatrix(config), stage2);
  const auto by_column = ReplicatePlain(
      stage2, config.Stage2BlockSize(),
      config.Stage2BlockSize() * config.Stage2BlockSize());
  const auto by_row =
      ReplicatePlain(transposed, 1, config.Stage2BlockSize());
  for (int block = 0; block < blocks_per_ciphertext; ++block) {
    for (int expert = 0; expert < experts; ++expert) {
      for (int row = 0; row < block_size; ++row) {
        for (int column = 0; column < block_size; ++column) {
          const int index = block * stage2_cube_size +
                            expert * block_size * block_size +
                            row * block_size + column;
          RequireClose(by_column[index],
                       block * 10000.0 + expert * 100.0 + column,
                       "stage2_replicate_rows");
          RequireClose(by_row[index],
                       block * 10000.0 + expert * 100.0 + row,
                       "stage2_replicate_columns");
        }
      }
    }
  }
}

class RoutingEngine::Impl {
 public:
  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, RoutingConfig config,
       DebugHandler debug_handler)
      : context_(std::move(context)),
        interface_(interface),
        config_(std::move(config)),
        debug_handler_(std::move(debug_handler)),
        et_pair_sign_(context_, interface_, config_.comparisons.et_pair,
                      debug_handler_),
        et_topk_sign_(context_, interface_, config_.comparisons.et_topk,
                      debug_handler_),
        gt_pair_sign_(context_, interface_, config_.comparisons.gt_pair,
                      debug_handler_),
        gt_indicator_sign_(context_, interface_,
                           config_.comparisons.gt_indicator, debug_handler_),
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
    const int et_pair_input_level = fresh_level - 1;
    const int et_pair_output_level =
        et_pair_sign_.OutputLevel(et_pair_input_level);
    const int gt_pair_input_level = fresh_level - 2;
    const int gt_pair_output_level =
        gt_pair_sign_.OutputLevel(gt_pair_input_level);
    gt_pair_accumulation_level_ = gt_pair_output_level - 2;
    // ET pair results still pass through a sum transform and two scalar
    // rescale operations. Top-K needs two levels for its mask product, GT pair
    // accumulation consumes two transform levels, and GT indicator must retain
    // rank-mask L4+/scored-mask L3+ compatibility with Dispatch and Combine.
    if (et_pair_output_level < 3 || gt_pair_accumulation_level_ < 0 ||
        et_topk_sign_.OutputLevel(fresh_level) < 2 ||
        gt_indicator_sign_.OutputLevel(fresh_level - 1) < 5) {
      throw std::invalid_argument(
          "Comparison configuration leaves insufficient downstream levels");
    }

    stage1_diff_ = std::make_unique<PreparedTransform>(
        context_, MakeStage1DiffMatrix(config_), fresh_level);
    stage1_sum_ = std::make_unique<PreparedTransform>(
        context_, MakeStage1SumMatrix(config_), et_pair_output_level);
    if (config_.NumStage1Ciphertexts() > 1) {
      stage1_values_by_expert_ = std::make_unique<PreparedTransform>(
          context_, MakeStage1ValuesByExpertMatrix(config_), fresh_level);
      stage1_values_by_competitor_ = std::make_unique<PreparedTransform>(
          context_, MakeStage1ValuesByCompetitorMatrix(config_), fresh_level);
      stage1_transpose_sum_ = std::make_unique<PreparedTransform>(
          context_, MakeStage1TransposeSumMatrix(config_),
          et_pair_output_level);
    }

    for (std::size_t source = 0; source < config_.NumStage1Ciphertexts();
         ++source) {
      for (std::size_t destination = 0;
           destination < config_.NumStage2Ciphertexts(); ++destination) {
        stage1_to_stage2_.push_back(std::make_unique<PreparedTransform>(
            context_,
            MakeStage1ToStage2Matrix(config_, source, destination),
            fresh_level));
      }
    }

    const int stage2_input_level = fresh_level - 1;
    stage2_input_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2InputTransposeMatrix(config_), stage2_input_level);
    stage2_sum_rows_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2SumRowsMatrix(config_), gt_pair_output_level);
    stage2_pair_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2PairTransposeMatrix(config_),
        gt_pair_output_level);
    stage2_sum_rows_after_transpose_ = std::make_unique<PreparedTransform>(
        context_, MakeStage2SumRowsMatrix(config_), gt_pair_output_level - 1);
    for (std::size_t shift = 0;
         shift < config_.Stage2BlocksPerCiphertext(); ++shift) {
      stage2_pair_transpose_sum_.push_back(
          std::make_unique<PreparedTransform>(
              context_, MakeStage2PairTransposeSumMatrix(config_, shift),
              gt_pair_output_level));
    }

    EvkRequest request;
    context_->AddRequiredRotations(request, static_cast<int>(config_.num_slots));
    AddTransformRotations(request);
    ops_.AddReplicationRotations(
        request, config_.num_slots, config_.Stage2BlockSize(),
        config_.Stage2BlockSize(), fresh_level);
    const std::size_t stage2_cube_size =
        config_.num_experts * config_.Stage2BlockSize() *
        config_.Stage2BlockSize();
    for (std::size_t shift = 1;
         shift < config_.Stage2BlocksPerCiphertext(); ++shift) {
      request.AddRequest(static_cast<int>(shift * stage2_cube_size),
                         fresh_level - 2);
    }
    interface_.PrepareRotationKey(request);

    et_pair_sign_.Prepare(et_pair_input_level, fresh_scale);
    et_topk_sign_.Prepare(fresh_level, fresh_scale);
    gt_pair_sign_.Prepare(gt_pair_input_level, fresh_scale);
    gt_indicator_sign_.Prepare(fresh_level - 1, fresh_scale);
    prepared_ = true;
    std::cout << "[Prepare] Routing transforms and keys are ready" << std::endl;
  }

  void Bootstrap(Ct& value) const {
    Ct refreshed;
    context_->Boot(refreshed, value, interface_.GetEvkMap());
    value = std::move(refreshed);
  }

  void Bootstrap(std::vector<Ct>& values) const {
    for (auto& value : values) Bootstrap(value);
  }

  RoutingResult Evaluate(const std::vector<Ct>& stage1_scores) {
    if (!prepared_) {
      throw std::logic_error("RoutingEngine::Prepare must be called first");
    }
    if (stage1_scores.size() != config_.NumStage1Ciphertexts()) {
      throw std::invalid_argument("Unexpected Stage 1 ciphertext count");
    }
    const auto total_start = Clock::now();

    std::cout << "[Stage 1] Token-to-expert top-k" << std::endl;
    for (std::size_t index = 0; index < stage1_scores.size(); ++index) {
      Debug("Stage1:score[" + std::to_string(index) + "]",
            stage1_scores[index]);
    }

    std::vector<Ct> losses(stage1_scores.size());
    std::vector<std::uint8_t> losses_initialized(stage1_scores.size(), 0);
    std::vector<Ct> values_by_expert(stage1_scores.size());
    std::vector<Ct> values_by_competitor(stage1_scores.size());
    if (stage1_scores.size() > 1) {
      for (std::size_t index = 0; index < stage1_scores.size(); ++index) {
        stage1_values_by_expert_->Evaluate(
            context_, values_by_expert[index], stage1_scores[index],
            interface_.GetEvkMap());
        stage1_values_by_competitor_->Evaluate(
            context_, values_by_competitor[index], stage1_scores[index],
            interface_.GetEvkMap());
      }
    }

    for (std::size_t left = 0; left < stage1_scores.size(); ++left) {
      Ct diff;
      stage1_diff_->Evaluate(context_, diff, stage1_scores[left],
                             interface_.GetEvkMap());
      Ct comparisons;
      const std::string same_label =
          "Stage1:comparison_sign[" + std::to_string(left) + "][" +
          std::to_string(left) + "]";
      Compare(et_pair_sign_, comparisons, diff, same_label);
      Ct contribution;
      stage1_sum_->Evaluate(context_, contribution, comparisons,
                            interface_.GetEvkMap());
      ops_.Accumulate(losses[left], losses_initialized[left],
                      std::move(contribution));

      for (std::size_t right = left + 1; right < stage1_scores.size();
           ++right) {
        context_->Sub(diff, values_by_competitor[right],
                      values_by_expert[left]);
        const std::string pair_label =
            "Stage1:comparison_sign[" + std::to_string(left) + "][" +
            std::to_string(right) + "]";
        Compare(et_pair_sign_, comparisons, diff, pair_label);

        stage1_sum_->Evaluate(context_, contribution, comparisons,
                              interface_.GetEvkMap());
        ops_.Accumulate(losses[left], losses_initialized[left],
                        std::move(contribution));

        ops_.Negate(comparisons);
        ops_.AddScalar(comparisons, 1.0);
        stage1_transpose_sum_->Evaluate(
            context_, contribution, comparisons, interface_.GetEvkMap());
        ops_.Accumulate(losses[right], losses_initialized[right],
                        std::move(contribution));
      }
    }

    const double padded_experts = static_cast<double>(config_.PaddedExperts());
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

    std::vector<Ct> topk_masks(stage1_scores.size());
    std::vector<Ct> selected_scores(stage1_scores.size());
    for (std::size_t index = 0; index < losses.size(); ++index) {
      ops_.MultiplyScalarAndRescale(losses[index], scale_factor);
      ops_.AddScalar(losses[index], offset);
      ops_.AddScalar(losses[index], -topk_threshold);
      ops_.Negate(losses[index]);
      ops_.MultiplyScalarAndRescale(losses[index], 1.0 / max_shift);
      Bootstrap(losses[index]);

      Compare(et_topk_sign_, topk_masks[index], losses[index],
              "Stage1:topk_sign[" + std::to_string(index) + "]");
      ApplyStage1RowZeroMask(topk_masks[index], index);

      Ct scores_at_mask_level;
      context_->LevelDown(scores_at_mask_level, stage1_scores[index],
                          Level(*context_, topk_masks[index]));
      context_->HMult(selected_scores[index], scores_at_mask_level,
                      topk_masks[index], interface_.GetMultiplicationKey(),
                      true);
      Bootstrap(selected_scores[index]);
      Debug("Stage1:selected_score[" + std::to_string(index) + "]",
            selected_scores[index]);
    }

    std::cout << "[Transform] Stage 1 layout to Stage 2 token blocks"
              << std::endl;
    std::vector<Ct> block_scores(config_.NumStage2Ciphertexts());
    std::vector<std::uint8_t> block_scores_initialized(block_scores.size(), 0);
    for (std::size_t source = 0; source < selected_scores.size(); ++source) {
      for (std::size_t destination = 0; destination < block_scores.size();
           ++destination) {
        Ct contribution;
        const std::size_t transform_index =
            source * block_scores.size() + destination;
        stage1_to_stage2_[transform_index]->Evaluate(
            context_, contribution, selected_scores[source],
            interface_.GetEvkMap());
        Debug("Transform:contribution[" + std::to_string(source) + "][" +
                  std::to_string(destination) + "]",
              contribution);
        ops_.Accumulate(block_scores[destination],
                        block_scores_initialized[destination],
                        std::move(contribution));
      }
    }
    for (std::size_t destination = 0; destination < block_scores.size();
         ++destination) {
      Debug("Transform:block_score[" + std::to_string(destination) + "]",
            block_scores[destination]);
    }

    std::cout << "[Stage 2] Expert-to-token capacity ranking" << std::endl;
    std::vector<Ct> win_counts(config_.NumStage2Ciphertexts());
    std::vector<std::uint8_t> initialized(config_.NumStage2Ciphertexts(), 0);
    std::vector<Ct> values_by_column(config_.NumStage2Ciphertexts());
    std::vector<Ct> values_by_row(config_.NumStage2Ciphertexts());

    for (std::size_t block = 0; block < block_scores.size(); ++block) {
      context_->Copy(values_by_column[block], block_scores[block]);
      ReplicateRows(values_by_column[block]);

      stage2_input_transpose_->Evaluate(
          context_, values_by_row[block], block_scores[block],
          interface_.GetEvkMap());
      ReplicateColumns(values_by_row[block]);
      ops_.LevelDownInplace(values_by_column[block],
                            Level(*context_, values_by_row[block]));
      Debug("Stage2:values_by_column[" + std::to_string(block) + "]",
            values_by_column[block]);
      Debug("Stage2:values_by_row[" + std::to_string(block) + "]",
            values_by_row[block]);
    }

    const std::size_t blocks_per_ciphertext =
        config_.Stage2BlocksPerCiphertext();
    const std::size_t cube_size = config_.num_experts *
                                  config_.Stage2BlockSize() *
                                  config_.Stage2BlockSize();
    for (std::size_t left = 0; left < block_scores.size(); ++left) {
      for (std::size_t right = left; right < block_scores.size(); ++right) {
        for (std::size_t shift = 0; shift < blocks_per_ciphertext; ++shift) {
          const Ct* right_rows = &values_by_row[right];
          Ct rotated_right_rows;
          if (shift != 0) {
            const int rotation = static_cast<int>(shift * cube_size);
            context_->HRot(rotated_right_rows, values_by_row[right],
                           interface_.GetRotationKey(rotation), rotation);
            right_rows = &rotated_right_rows;
          }

          Ct diff;
          context_->Sub(diff, values_by_column[left], *right_rows);
          const std::string pair_label =
              "Stage2:comparison_sign[" + std::to_string(left) + "][" +
              std::to_string(right) + "][" + std::to_string(shift) + "]";
          Ct cmp;
          Compare(gt_pair_sign_, cmp, diff, pair_label);

          Ct left_contribution;
          stage2_sum_rows_->Evaluate(context_, left_contribution, cmp,
                                     interface_.GetEvkMap());
          ops_.LevelDownInplace(left_contribution,
                                gt_pair_accumulation_level_);
          ops_.Accumulate(win_counts[left], initialized[left],
                          std::move(left_contribution));

          if (left != right) {
            ops_.Negate(cmp);
            ops_.AddScalar(cmp, 1.0);
            Ct right_contribution;
            if (blocks_per_ciphertext == 1) {
              Ct transposed;
              stage2_pair_transpose_->Evaluate(
                  context_, transposed, cmp, interface_.GetEvkMap());
              stage2_sum_rows_after_transpose_->Evaluate(
                  context_, right_contribution, transposed,
                  interface_.GetEvkMap());
            } else {
              stage2_pair_transpose_sum_[shift]->Evaluate(
                  context_, right_contribution, cmp, interface_.GetEvkMap());
              ops_.LevelDownInplace(right_contribution,
                                    gt_pair_accumulation_level_);
            }
            ops_.Accumulate(win_counts[right], initialized[right],
                            std::move(right_contribution));
          }
        }
      }
    }

    for (std::size_t block = 0; block < win_counts.size(); ++block) {
      if (!initialized[block]) {
        throw std::logic_error("Missing Stage 2 win-count contribution");
      }
      AddStage2RowZero(win_counts[block], 0.5);
      Debug("Stage2:win_count_pre_boot[" + std::to_string(block) + "]",
            win_counts[block]);
      Bootstrap(win_counts[block]);
      Debug("Stage2:win_count[" + std::to_string(block) + "]",
            win_counts[block]);
    }

    RoutingResult result;
    result.rank_masks.resize(config_.NumStage2Ciphertexts());
    result.scored_masks.resize(config_.NumStage2Ciphertexts());
    for (std::size_t block = 0; block < win_counts.size(); ++block) {
      Ct shifted;
      context_->Copy(shifted, win_counts[block]);
      NormalizeStage2RowZero(shifted);
      ReplicateRows(shifted);
      AddRankThresholds(shifted);
      Debug("RankIndicator:shifted[" + std::to_string(block) + "]", shifted);

      Ct lower_input;
      context_->Copy(lower_input, shifted);
      ops_.AddScalar(lower_input,
                     0.5 / static_cast<double>(config_.sequence_length));
      Ct lower;
      Compare(gt_indicator_sign_, lower, lower_input,
              "RankIndicator:lower_sign[" + std::to_string(block) + "]");
      Debug("RankIndicator:lower[" + std::to_string(block) + "]", lower);

      Ct upper_input;
      context_->Copy(upper_input, shifted);
      ops_.AddScalar(upper_input,
                     -0.5 / static_cast<double>(config_.sequence_length));
      Ct upper;
      Compare(gt_indicator_sign_, upper, upper_input,
              "RankIndicator:upper_sign[" + std::to_string(block) + "]");
      ops_.Negate(upper);
      ops_.AddScalar(upper, 1.0);
      Debug("RankIndicator:upper[" + std::to_string(block) + "]", upper);

      context_->HMult(result.rank_masks[block], lower, upper,
                      interface_.GetMultiplicationKey(), true);
      Debug("RankIndicator:rank_mask[" + std::to_string(block) + "]",
            result.rank_masks[block]);

      Ct expanded_scores;
      context_->Copy(expanded_scores, block_scores[block]);
      ReplicateRows(expanded_scores);
      Debug("Final:expanded_scores[" + std::to_string(block) + "]",
            expanded_scores);
      Ct scores_aligned;
      context_->LevelDown(scores_aligned, expanded_scores,
                          Level(*context_, result.rank_masks[block]));
      context_->HMult(result.scored_masks[block], scores_aligned,
                      result.rank_masks[block],
                      interface_.GetMultiplicationKey(), true);
      Debug("Final:scored_mask[" + std::to_string(block) + "]",
            result.scored_masks[block]);
    }
    result.stage1_selected_scores = std::move(selected_scores);

    cudaDeviceSynchronize();
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - total_start).count();
    std::cout << "[Routing] Core evaluation completed in " << elapsed << " s"
              << std::endl;
    return result;
  }

 private:
  void Debug(const std::string& label, const Ct& value) const {
    if (debug_handler_) debug_handler_(label, value);
  }

  void AddTransformRotations(EvkRequest& request) const {
    stage1_diff_->AddRequiredRotations(request);
    stage1_sum_->AddRequiredRotations(request);
    if (stage1_values_by_expert_) {
      stage1_values_by_expert_->AddRequiredRotations(request);
      stage1_values_by_competitor_->AddRequiredRotations(request);
      stage1_transpose_sum_->AddRequiredRotations(request);
    }
    for (const auto& transform : stage1_to_stage2_) {
      transform->AddRequiredRotations(request);
    }
    stage2_input_transpose_->AddRequiredRotations(request);
    stage2_sum_rows_->AddRequiredRotations(request);
    stage2_pair_transpose_->AddRequiredRotations(request);
    stage2_sum_rows_after_transpose_->AddRequiredRotations(request);
    for (const auto& transform : stage2_pair_transpose_sum_) {
      transform->AddRequiredRotations(request);
    }
  }

  void ReplicateRows(Ct& value) const {
    ops_.Replicate(value, config_.num_slots, config_.Stage2BlockSize(),
                   config_.Stage2BlockSize() * config_.Stage2BlockSize());
  }

  void ReplicateColumns(Ct& value) const {
    ops_.Replicate(value, config_.num_slots, 1, config_.Stage2BlockSize());
  }

  void Compare(const CompositeSign& sign, Ct& result, const Ct& input,
               const std::string& debug_prefix) const {
    sign.Evaluate(result, input, debug_prefix);
    ops_.AddScalar(result, 0.5);
  }

  void ApplyStage1RowZeroMask(Ct& value,
                              std::size_t ciphertext_index) const {
    std::vector<Complex> mask(config_.num_slots, Complex{0.0, 0.0});
    for (std::size_t local_expert = 0;
         local_expert < config_.stage1_rows; ++local_expert) {
      const std::size_t expert =
          ciphertext_index * config_.stage1_rows + local_expert;
      if (expert >= config_.num_experts) continue;
      for (std::size_t token = 0; token < config_.sequence_length; ++token) {
        const std::size_t index = local_expert * config_.stage1_rows *
                                      config_.sequence_length +
                                  token;
        mask[index] = 1.0;
      }
    }
    ops_.MultiplyPlainAndRescale(value, mask);
  }

  void AddStage2RowZero(Ct& value, double scalar) const {
    std::vector<Complex> message(config_.num_slots, Complex{0.0, 0.0});
    const std::size_t size = config_.Stage2BlockSize();
    const std::size_t cube_size = config_.num_experts * size * size;
    for (std::size_t block = 0;
         block < config_.Stage2BlocksPerCiphertext(); ++block) {
      for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
        for (std::size_t token = 0; token < size; ++token) {
          message[block * cube_size + expert * size * size + token] = scalar;
        }
      }
    }
    ops_.AddVector(value, message);
  }

  void NormalizeStage2RowZero(Ct& value) const {
    std::vector<Complex> mask(config_.num_slots, Complex{0.0, 0.0});
    const std::size_t size = config_.Stage2BlockSize();
    const std::size_t cube_size = config_.num_experts * size * size;
    const double scale = 1.0 / static_cast<double>(config_.sequence_length);
    for (std::size_t block = 0;
         block < config_.Stage2BlocksPerCiphertext(); ++block) {
      for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
        for (std::size_t token = 0; token < size; ++token) {
          mask[block * cube_size + expert * size * size + token] = scale;
        }
      }
    }
    ops_.MultiplyPlainAndRescale(value, mask);
  }

  void AddRankThresholds(Ct& value) const {
    std::vector<Complex> thresholds(config_.num_slots,
                                    Complex{0.0, 0.0});
    const std::size_t size = config_.Stage2BlockSize();
    const std::size_t cube_size = config_.num_experts * size * size;
    const double comparison_base =
        static_cast<double>(config_.sequence_length);
    for (std::size_t block = 0;
         block < config_.Stage2BlocksPerCiphertext(); ++block) {
      for (std::size_t expert = 0; expert < config_.num_experts; ++expert) {
        for (std::size_t rank = 0; rank < config_.TopT(); ++rank) {
          const double center = comparison_base - rank;
          for (std::size_t token = 0; token < size; ++token) {
            const std::size_t index = block * cube_size +
                                      expert * size * size + rank * size +
                                      token;
            thresholds[index] = -center / comparison_base;
          }
        }
      }
    }
    ops_.AddVector(value, thresholds);
  }

  std::shared_ptr<BootContext<Word>> context_;
  UserInterface<Word>& interface_;
  RoutingConfig config_;
  DebugHandler debug_handler_;
  CompositeSign et_pair_sign_;
  CompositeSign et_topk_sign_;
  CompositeSign gt_pair_sign_;
  CompositeSign gt_indicator_sign_;
  utils::CkksOps ops_;
  bool prepared_ = false;
  int gt_pair_accumulation_level_ = -1;

  std::unique_ptr<PreparedTransform> stage1_diff_;
  std::unique_ptr<PreparedTransform> stage1_sum_;
  std::unique_ptr<PreparedTransform> stage1_values_by_expert_;
  std::unique_ptr<PreparedTransform> stage1_values_by_competitor_;
  std::unique_ptr<PreparedTransform> stage1_transpose_sum_;
  std::vector<std::unique_ptr<PreparedTransform>> stage1_to_stage2_;
  std::unique_ptr<PreparedTransform> stage2_input_transpose_;
  std::unique_ptr<PreparedTransform> stage2_sum_rows_;
  std::unique_ptr<PreparedTransform> stage2_pair_transpose_;
  std::unique_ptr<PreparedTransform> stage2_sum_rows_after_transpose_;
  std::vector<std::unique_ptr<PreparedTransform>>
      stage2_pair_transpose_sum_;
};

RoutingEngine::RoutingEngine(std::shared_ptr<BootContext<Word>> context,
                             UserInterface<Word>& interface,
                             RoutingConfig config,
                             DebugHandler debug_handler)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler))) {}

RoutingEngine::~RoutingEngine() = default;

void RoutingEngine::Prepare() { impl_->Prepare(); }

void RoutingEngine::Bootstrap(Ct& value) const { impl_->Bootstrap(value); }

void RoutingEngine::Bootstrap(std::vector<Ct>& values) const {
  impl_->Bootstrap(values);
}

RoutingResult RoutingEngine::Evaluate(const std::vector<Ct>& stage1_scores) {
  return impl_->Evaluate(stage1_scores);
}

}  // namespace cheddar::moe
