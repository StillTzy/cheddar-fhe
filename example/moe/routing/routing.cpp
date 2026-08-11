#include "routing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "composite_sign.h"
#include "common/layout.h"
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

StripedMatrix MakeStage1ValuesMatrix(const RoutingConfig& config,
                                     std::size_t source_local_block,
                                     bool by_competitor) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int size = static_cast<int>(config.Stage1BlockSize());
  const int tokens = static_cast<int>(config.sequence_length);
  const int source_base =
      static_cast<int>(source_local_block * config.Stage1BlockSlots());
  for (int expert = 0; expert < size; ++expert) {
    for (int competitor = 0; competitor < size; ++competitor) {
      for (int token = 0; token < tokens; ++token) {
        const int target = expert * size * tokens + competitor * tokens + token;
        const int source_expert = by_competitor ? competitor : expert;
        const int source =
            source_base + source_expert * size * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1SumMatrix(const RoutingConfig& config,
                                  std::size_t destination_local_block) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int experts = static_cast<int>(config.Stage1BlockSize());
  const int rows = static_cast<int>(config.Stage1BlockSize());
  const int tokens = static_cast<int>(config.sequence_length);
  const int target_base =
      static_cast<int>(destination_local_block * config.Stage1BlockSlots());
  for (int expert = 0; expert < experts; ++expert) {
    for (int token = 0; token < tokens; ++token) {
      const int target = target_base + expert * rows * tokens + token;
      for (int row = 0; row < rows; ++row) {
        const int source = expert * rows * tokens + row * tokens + token;
        builder.Add(target, source, 1.0);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage1TransposeSumMatrix(
    const RoutingConfig& config, std::size_t destination_local_block) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const int size = static_cast<int>(config.Stage1BlockSize());
  const int tokens = static_cast<int>(config.sequence_length);
  const int target_base =
      static_cast<int>(destination_local_block * config.Stage1BlockSlots());
  for (int competitor = 0; competitor < size; ++competitor) {
    for (int token = 0; token < tokens; ++token) {
      const int target = target_base + competitor * size * tokens + token;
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
  const int local_experts = static_cast<int>(config.Stage1BlockSize());
  const int stage1_rows = static_cast<int>(config.Stage1BlockSize());
  const int sequence = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.Stage2BlockSize());
  const int blocks_per_ciphertext =
      static_cast<int>(config.Stage2BlocksPerCiphertext());
  const int cube_size =
      static_cast<int>(config.num_experts) * block_size * block_size;
  for (std::size_t source_local_block = 0;
       source_local_block <
       config.Stage1LogicalBlockCount(source_ciphertext);
       ++source_local_block) {
    const std::size_t global_expert_block =
        source_ciphertext * config.Stage1BlocksPerCiphertext() +
        source_local_block;
    const int source_base = static_cast<int>(
        source_local_block * config.Stage1BlockSlots());
    for (int local_expert = 0; local_expert < local_experts; ++local_expert) {
      const int expert = static_cast<int>(global_expert_block) * local_experts +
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
          if (global_token >= sequence) continue;
          const int source = source_base +
                             local_expert * stage1_rows * sequence +
                             global_token;
          const int target = local_block * cube_size +
                             expert * block_size * block_size + token;
          builder.Add(target, source, 1.0);
        }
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

struct Stage2ComparisonValidity {
  bool active = false;
  std::vector<Complex> slots;
};

std::size_t Stage2ValidTokens(const RoutingConfig& config,
                              std::size_t ciphertext,
                              std::size_t local_block) {
  if (local_block >= config.Stage2LogicalBlockCount(ciphertext)) return 0;
  const std::size_t global_block =
      ciphertext * config.Stage2BlocksPerCiphertext() + local_block;
  const std::size_t first_token = global_block * config.Stage2BlockSize();
  if (first_token >= config.sequence_length) return 0;
  return std::min(config.Stage2BlockSize(),
                  config.sequence_length - first_token);
}

double Stage2SupportGateStrength(const RoutingConfig& config) {
  const double tokens = static_cast<double>(config.sequence_length);
  const double top_t = static_cast<double>(config.TopT());
  const double highest_zero_rank_argument =
      std::max(0.0, (top_t - 0.5 * tokens) / (2.0 * tokens));
  const double rank_margin = 0.25 / tokens;
  return highest_zero_rank_argument + rank_margin;
}

Stage2ComparisonValidity BuildStage2ComparisonValidity(
    const RoutingConfig& config, std::size_t left_ciphertext,
    std::size_t right_ciphertext, std::size_t shift) {
  Stage2ComparisonValidity result;
  result.slots.assign(config.num_slots, Complex{0.0, 0.0});
  const std::size_t blocks_per_ciphertext =
      config.Stage2BlocksPerCiphertext();
  const std::size_t left_count =
      config.Stage2LogicalBlockCount(left_ciphertext);
  const std::size_t right_count =
      config.Stage2LogicalBlockCount(right_ciphertext);
  const std::size_t size = config.Stage2BlockSize();
  const std::size_t cube_size = config.Stage2BlockSlots();
  const bool same_ciphertext = left_ciphertext == right_ciphertext;
  std::size_t selected_slots = 0;

  for (std::size_t left_block = 0; left_block < left_count; ++left_block) {
    std::size_t right_block = 0;
    if (same_ciphertext) {
      if (shift >= left_count || left_block >= left_count - shift) continue;
      right_block = left_block + shift;
    } else {
      right_block = (left_block + shift) % blocks_per_ciphertext;
      if (right_block >= right_count) continue;
    }

    const std::size_t valid_left =
        Stage2ValidTokens(config, left_ciphertext, left_block);
    const std::size_t valid_right =
        Stage2ValidTokens(config, right_ciphertext, right_block);
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t base =
          left_block * cube_size + expert * size * size;
      for (std::size_t right_token = 0; right_token < valid_right;
           ++right_token) {
        for (std::size_t left_token = 0; left_token < valid_left;
             ++left_token) {
          result.slots[base + right_token * size + left_token] = 1.0;
          ++selected_slots;
        }
      }
    }
  }
  result.active = selected_slots != 0;
  return result;
}

StripedMatrix MakeStage2ValidLeftSumMatrix(
    const RoutingConfig& config, const Stage2ComparisonValidity& validity) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t size = config.Stage2BlockSize();
  const std::size_t cube_size = config.Stage2BlockSlots();
  for (std::size_t block = 0;
       block < config.Stage2BlocksPerCiphertext(); ++block) {
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t base = block * cube_size + expert * size * size;
      for (std::size_t right_token = 0; right_token < size; ++right_token) {
        for (std::size_t left_token = 0; left_token < size; ++left_token) {
          const std::size_t source =
              base + right_token * size + left_token;
          if (std::abs(validity.slots[source]) <= 1e-12) continue;
          builder.Add(static_cast<int>(base + left_token),
                      static_cast<int>(source), 1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2ValidRightSumMatrix(
    const RoutingConfig& config, std::size_t left_ciphertext,
    std::size_t right_ciphertext, std::size_t shift,
    const Stage2ComparisonValidity& validity) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t size = config.Stage2BlockSize();
  const std::size_t cube_size = config.Stage2BlockSlots();
  const std::size_t blocks_per_ciphertext =
      config.Stage2BlocksPerCiphertext();
  const bool same_ciphertext = left_ciphertext == right_ciphertext;
  for (std::size_t left_block = 0;
       left_block < config.Stage2LogicalBlockCount(left_ciphertext);
       ++left_block) {
    std::size_t right_block = 0;
    if (same_ciphertext) {
      if (shift >= config.Stage2LogicalBlockCount(left_ciphertext) ||
          left_block >=
              config.Stage2LogicalBlockCount(left_ciphertext) - shift) {
        continue;
      }
      right_block = left_block + shift;
    } else {
      right_block = (left_block + shift) % blocks_per_ciphertext;
      if (right_block >= config.Stage2LogicalBlockCount(right_ciphertext)) {
        continue;
      }
    }
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t source_base =
          left_block * cube_size + expert * size * size;
      const std::size_t target_base =
          right_block * cube_size + expert * size * size;
      for (std::size_t right_token = 0; right_token < size; ++right_token) {
        for (std::size_t left_token = 0; left_token < size; ++left_token) {
          const std::size_t source =
              source_base + right_token * size + left_token;
          if (std::abs(validity.slots[source]) <= 1e-12) continue;
          builder.Add(static_cast<int>(target_base + right_token),
                      static_cast<int>(source), 1.0);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix MakeStage2RankInputMatrix(const RoutingConfig& config,
                                        std::size_t ciphertext,
                                        std::size_t rank_block,
                                        double bootstrap_gain_correction) {
  MatrixBuilder builder(static_cast<int>(config.num_slots));
  const std::size_t size = config.Stage2BlockSize();
  const std::size_t cube_size = config.Stage2BlockSlots();
  const double scale = 0.5 * bootstrap_gain_correction /
                       static_cast<double>(config.sequence_length);
  for (std::size_t local_block = 0;
       local_block < config.Stage2LogicalBlockCount(ciphertext);
       ++local_block) {
    const std::size_t valid_tokens =
        Stage2ValidTokens(config, ciphertext, local_block);
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t base =
          local_block * cube_size + expert * size * size;
      for (std::size_t local_rank = 0; local_rank < size; ++local_rank) {
        if (rank_block * size + local_rank >= config.TopT()) break;
        for (std::size_t token = 0; token < valid_tokens; ++token) {
          builder.Add(static_cast<int>(base + local_rank * size + token),
                      static_cast<int>(base + token), scale);
        }
      }
    }
  }
  return builder.Finish();
}

void ValidateStage2ComparisonCoverage(const RoutingConfig& config) {
  std::vector<std::size_t> comparisons_per_token(config.sequence_length, 0);
  const std::size_t stage2_cts = config.NumStage2Ciphertexts();
  const std::size_t blocks_per_ciphertext =
      config.Stage2BlocksPerCiphertext();
  const std::size_t size = config.Stage2BlockSize();
  const std::size_t cube_size = config.Stage2BlockSlots();

  for (std::size_t left_ct = 0; left_ct < stage2_cts; ++left_ct) {
    for (std::size_t right_ct = left_ct; right_ct < stage2_cts; ++right_ct) {
      const bool same_ct = left_ct == right_ct;
      const std::size_t shift_count =
          same_ct ? config.Stage2LogicalBlockCount(left_ct)
                  : blocks_per_ciphertext;
      for (std::size_t shift = 0; shift < shift_count; ++shift) {
        const auto validity = BuildStage2ComparisonValidity(
            config, left_ct, right_ct, shift);
        if (!validity.active) continue;
        std::size_t observed_slots = 0;
        std::size_t expected_slots = 0;
        for (std::size_t left_block = 0;
             left_block < config.Stage2LogicalBlockCount(left_ct);
             ++left_block) {
          std::size_t right_block = 0;
          if (same_ct) {
            if (shift >= config.Stage2LogicalBlockCount(left_ct) ||
                left_block >=
                    config.Stage2LogicalBlockCount(left_ct) - shift) {
              continue;
            }
            right_block = left_block + shift;
          } else {
            right_block = (left_block + shift) % blocks_per_ciphertext;
            if (right_block >= config.Stage2LogicalBlockCount(right_ct)) {
              continue;
            }
          }
          const std::size_t valid_left =
              Stage2ValidTokens(config, left_ct, left_block);
          const std::size_t valid_right =
              Stage2ValidTokens(config, right_ct, right_block);
          expected_slots += config.SemanticExperts() * valid_left * valid_right;
          for (std::size_t right_token = 0; right_token < valid_right;
               ++right_token) {
            const std::size_t global_right =
                (right_ct * blocks_per_ciphertext + right_block) * size +
                right_token;
            for (std::size_t left_token = 0; left_token < valid_left;
                 ++left_token) {
              const std::size_t global_left =
                  (left_ct * blocks_per_ciphertext + left_block) * size +
                  left_token;
              const std::size_t slot = left_block * cube_size +
                                       right_token * size + left_token;
              if (std::abs(validity.slots[slot] - Complex{1.0, 0.0}) >
                  1e-12) {
                throw std::logic_error(
                    "Stage-2 comparison validity omitted an active lane");
              }
              ++comparisons_per_token[global_left];
              if (!same_ct || shift != 0) {
                ++comparisons_per_token[global_right];
              }
            }
          }
        }
        for (const Complex value : validity.slots) {
          observed_slots += std::abs(value) > 1e-12;
        }
        if (observed_slots != expected_slots) {
          throw std::logic_error(
              "Stage-2 comparison validity includes an inactive lane");
        }
      }
    }
  }
  for (const std::size_t count : comparisons_per_token) {
    if (count != config.sequence_length) {
      throw std::logic_error(
          "Stage-2 token comparison coverage does not equal semantic G");
    }
  }
}

void RequireClose(Complex actual, double expected, const char* operation) {
  if (std::abs(actual - expected) > 1e-10) {
    throw std::logic_error(std::string(operation) +
                           " plaintext layout validation failed");
  }
}

void ValidateStage2SupportGate(const RoutingConfig& config) {
  const double tokens = static_cast<double>(config.sequence_length);
  const double rank_margin = 0.25 / tokens;
  const double gate_strength = Stage2SupportGateStrength(config);

  // A selected token at every exact rank center must retain the full lower and
  // upper indicator margins after the support gate cancels itself.
  for (std::size_t rank = 0; rank < config.TopT(); ++rank) {
    const double center = tokens - static_cast<double>(rank);
    const double selected_win_count = center;
    const double selected_rank_delta =
        (selected_win_count - center) / (2.0 * tokens);
    const double selected_lower = selected_rank_delta + gate_strength -
                                  gate_strength + rank_margin;
    const double selected_upper = selected_rank_delta - rank_margin;
    RequireClose(selected_lower, rank_margin,
                 "stage2_selected_support_gate_lower");
    RequireClose(selected_upper, -rank_margin,
                 "stage2_selected_support_gate_upper");
  }

  // If an expert selects no tokens, all zero scores tie at N/2 + 0.5 after
  // the diagonal correction. Even the highest extracted rank must remain on
  // the negative side of the lower-bound sign by one full rank margin.
  const double zero_win_count = 0.5 * tokens + 0.5;
  const double highest_rank = static_cast<double>(config.TopT() - 1);
  const double zero_rank_delta =
      (zero_win_count - (tokens - highest_rank)) / (2.0 * tokens);
  const double unsupported_lower =
      zero_rank_delta - gate_strength + rank_margin;
  if (unsupported_lower > -rank_margin + 1e-12) {
    throw std::logic_error(
        "Stage-2 support gate does not reject zero-score rank ties");
  }

  // TopT <= N keeps the most negative lower-bound input at or above -0.75,
  // away from the composite-sign endpoint where CKKS error is amplified.
  const double minimum_lower = -0.5 - gate_strength + rank_margin;
  if (minimum_lower < -0.75 - 1e-12) {
    throw std::logic_error(
        "Stage-2 support gate exceeds the composite-sign stable interval");
  }
}

}  // namespace

std::size_t RoutingConfig::SemanticExperts() const {
  return semantic_num_experts == 0 ? num_experts : semantic_num_experts;
}

std::size_t RoutingConfig::TopT() const {
  if (top_t_override != 0) return top_t_override;
  return ComputeCapacity(top_k, sequence_length, num_experts,
                         {capacity_factor_numerator,
                          capacity_factor_denominator})
      .quotient;
}

std::size_t RoutingConfig::Stage1BlockSize() const {
  return stage1_rows == 0
             ? FloorPowerOfTwoSqrt(num_slots, sequence_length,
                                   "Routing Stage-1 block")
             : stage1_rows;
}

std::size_t RoutingConfig::Stage1BlockSlots() const {
  return CheckedMultiply(
      CheckedMultiply(Stage1BlockSize(), Stage1BlockSize(),
                      "Routing Stage-1 footprint"),
      sequence_length, "Routing Stage-1 footprint");
}

std::size_t RoutingConfig::Stage1BlocksPerCiphertext() const {
  return num_slots / Stage1BlockSlots();
}

std::size_t RoutingConfig::Stage1LogicalBlockCount(
    std::size_t ciphertext) const {
  const std::size_t first = ciphertext * Stage1BlocksPerCiphertext();
  return first >= NumStage1Blocks()
             ? 0
             : std::min(Stage1BlocksPerCiphertext(),
                        NumStage1Blocks() - first);
}

std::size_t RoutingConfig::PaddedExperts() const {
  return CheckedMultiply(NumStage1Blocks(), Stage1BlockSize(),
                         "Routing padded experts");
}

std::size_t RoutingConfig::NumStage1Blocks() const {
  return CeilDiv(num_experts, Stage1BlockSize());
}

std::size_t RoutingConfig::NumStage1Ciphertexts() const {
  return CeilDiv(NumStage1Blocks(), Stage1BlocksPerCiphertext());
}

std::size_t RoutingConfig::Stage2BlockSize() const {
  return FloorPowerOfTwoSqrt(num_slots, num_experts,
                             "Routing Stage-2 block");
}

std::size_t RoutingConfig::Stage2BlockSlots() const {
  return CheckedMultiply(
      num_experts,
      CheckedMultiply(Stage2BlockSize(), Stage2BlockSize(),
                      "Routing Stage-2 footprint"),
      "Routing Stage-2 footprint");
}

std::size_t RoutingConfig::NumStage2Blocks() const {
  return CeilDiv(sequence_length, Stage2BlockSize());
}

std::size_t RoutingConfig::Stage2BlocksPerCiphertext() const {
  return num_slots / Stage2BlockSlots();
}

std::size_t RoutingConfig::Stage2LogicalBlockCount(
    std::size_t ciphertext) const {
  const std::size_t first = ciphertext * Stage2BlocksPerCiphertext();
  return first >= NumStage2Blocks()
             ? 0
             : std::min(Stage2BlocksPerCiphertext(),
                        NumStage2Blocks() - first);
}

std::size_t RoutingConfig::NumStage2Ciphertexts() const {
  return CeilDiv(NumStage2Blocks(), Stage2BlocksPerCiphertext());
}

std::size_t RoutingConfig::NumRankBlocks() const {
  return CeilDiv(TopT(), Stage2BlockSize());
}

void RoutingConfig::Validate() const {
  if (sequence_length == 0 || num_experts == 0 || top_k == 0 ||
      capacity_factor_numerator == 0 || capacity_factor_denominator == 0 ||
      num_slots == 0 || SemanticExperts() == 0) {
    throw std::invalid_argument("RoutingConfig values must be positive");
  }
  if (!IsPowerOfTwo(num_experts)) {
    throw std::invalid_argument(
        "Routing physical num_experts must be a power of two; pad the semantic "
        "expert count with PlanMoeLayout");
  }
  if (SemanticExperts() > num_experts || top_k > SemanticExperts()) {
    throw std::invalid_argument(
        "Routing semantic parameters exceed the physical expert layout");
  }
  if (stage1_rows != 0 && !IsPowerOfTwo(stage1_rows)) {
    throw std::invalid_argument("Routing Stage-1 block must be a power of two");
  }
  const std::size_t stage1_size = Stage1BlockSlots();
  const std::size_t stage2_size = Stage2BlockSlots();
  if (stage1_size > num_slots || stage2_size > num_slots ||
      num_slots % stage1_size != 0 || num_slots % stage2_size != 0 ||
      Stage1BlocksPerCiphertext() == 0 ||
      Stage2BlocksPerCiphertext() == 0) {
    throw std::invalid_argument(
        "Routing block footprints must fit and divide the slot count");
  }
  if (TopT() == 0 || TopT() > sequence_length) {
    throw std::invalid_argument(
        "Routing TopT must be in the range [1, sequence_length]");
  }
}

void ValidateRoutingLayout(const RoutingConfig& config) {
  config.Validate();
  const int experts = static_cast<int>(config.num_experts);
  const int local_experts = static_cast<int>(config.Stage1BlockSize());
  const int tokens = static_cast<int>(config.sequence_length);
  const int block_size = static_cast<int>(config.Stage2BlockSize());
  const int blocks_per_ciphertext =
      static_cast<int>(config.Stage2BlocksPerCiphertext());
  const int stage2_cube_size = experts * block_size * block_size;

  std::vector<std::vector<Complex>> stage1(
      config.NumStage1Ciphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (int expert = 0; expert < experts; ++expert) {
    const int logical_block = expert / local_experts;
    const int ciphertext =
        logical_block / static_cast<int>(config.Stage1BlocksPerCiphertext());
    const int local_block =
        logical_block % static_cast<int>(config.Stage1BlocksPerCiphertext());
    const int local_expert = expert % local_experts;
    for (int token = 0; token < tokens; ++token) {
      stage1[ciphertext][local_block *
                             static_cast<int>(config.Stage1BlockSlots()) +
                         local_expert * local_experts * tokens + token] =
          expert * 1000.0 + token;
    }
  }

  for (std::size_t left_block = 0; left_block < config.NumStage1Blocks();
       ++left_block) {
    const std::size_t left_ct =
        left_block / config.Stage1BlocksPerCiphertext();
    const std::size_t left_local =
        left_block % config.Stage1BlocksPerCiphertext();
    const auto left = ApplyPlain(
        MakeStage1ValuesMatrix(config, left_local, false), stage1[left_ct]);
    for (std::size_t right_block = left_block;
         right_block < config.NumStage1Blocks(); ++right_block) {
      const std::size_t right_ct =
          right_block / config.Stage1BlocksPerCiphertext();
      const std::size_t right_local =
          right_block % config.Stage1BlocksPerCiphertext();
      const auto right = ApplyPlain(
          MakeStage1ValuesMatrix(config, right_local, true), stage1[right_ct]);
    for (int expert = 0; expert < local_experts; ++expert) {
      for (int competitor = 0; competitor < local_experts; ++competitor) {
        const int index =
            expert * local_experts * tokens + competitor * tokens;
          const std::size_t global_expert =
              left_block * static_cast<std::size_t>(local_experts) + expert;
          const std::size_t global_competitor =
              right_block * static_cast<std::size_t>(local_experts) +
              competitor;
          const double expert_score =
              global_expert < config.num_experts ? global_expert * 1000.0
                                                 : 0.0;
          const double competitor_score =
              global_competitor < config.num_experts
                  ? global_competitor * 1000.0
                  : 0.0;
        RequireClose(right[index] - left[index],
                       competitor_score - expert_score,
                     "stage1_cross_diff");
        }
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
          const int global_token = global_block * block_size + token;
          const double expected =
              global_block < static_cast<int>(config.NumStage2Blocks()) &&
                      global_token < tokens
                  ? expert * 1000.0 + global_token
                  : 0.0;
          RequireClose(packed[index], expected,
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
  ValidateStage2ComparisonCoverage(config);
  ValidateStage2SupportGate(config);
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
    context_->PrepareEvalSpecialFFT(
        static_cast<int>(config_.num_slots),
        BootVariant::kImaginaryRemoving);

    const int fresh_level = context_->boot_param_.GetEndLevel();
    const double fresh_scale = context_->param_.GetScale(fresh_level);
    ops_.PrepareLevelDownConstants(fresh_level);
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

    for (std::size_t local = 0;
         local < config_.Stage1BlocksPerCiphertext(); ++local) {
      stage1_values_by_expert_.push_back(
          std::make_unique<PreparedTransform>(
              context_, MakeStage1ValuesMatrix(config_, local, false),
              fresh_level));
      stage1_values_by_competitor_.push_back(
          std::make_unique<PreparedTransform>(
              context_, MakeStage1ValuesMatrix(config_, local, true),
              fresh_level));
      stage1_sum_.push_back(std::make_unique<PreparedTransform>(
          context_, MakeStage1SumMatrix(config_, local),
          et_pair_output_level));
      stage1_transpose_sum_.push_back(
          std::make_unique<PreparedTransform>(
              context_, MakeStage1TransposeSumMatrix(config_, local),
              et_pair_output_level));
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
    const std::size_t stage2_cts = config_.NumStage2Ciphertexts();
    const std::size_t shifts = config_.Stage2BlocksPerCiphertext();
    stage2_comparison_masks_.resize(stage2_cts * stage2_cts * shifts);
    for (std::size_t left = 0; left < stage2_cts; ++left) {
      for (std::size_t right = left; right < stage2_cts; ++right) {
        const std::size_t shift_count =
            left == right ? config_.Stage2LogicalBlockCount(left) : shifts;
        for (std::size_t shift = 0; shift < shift_count; ++shift) {
          auto validity =
              BuildStage2ComparisonValidity(config_, left, right, shift);
          auto& prepared = stage2_comparison_masks_[
              Stage2ComparisonMaskIndex(left, right, shift)];
          prepared.active = validity.active;
          if (prepared.active) {
            prepared.left_sum = std::make_unique<PreparedTransform>(
                context_, MakeStage2ValidLeftSumMatrix(config_, validity),
                gt_pair_output_level);
            if (left != right || shift != 0) {
              prepared.right_sum = std::make_unique<PreparedTransform>(
                  context_,
                  MakeStage2ValidRightSumMatrix(config_, left, right, shift,
                                                validity),
                  gt_pair_output_level);
            }
          }
        }
      }
    }
    rank_input_transforms_.reserve(stage2_cts * config_.NumRankBlocks());
    // Rational rescaling makes the 32-bit bootstrap gain track the ratio
    // GetScale(end) / base_scale. Correct it while normalizing win counts.
    const double bootstrap_gain_correction =
        context_->param_.base_scale_ / fresh_scale;
    for (std::size_t ciphertext = 0; ciphertext < stage2_cts; ++ciphertext) {
      for (std::size_t rank_block = 0;
           rank_block < config_.NumRankBlocks(); ++rank_block) {
        rank_input_transforms_.push_back(
            std::make_unique<PreparedTransform>(
                context_,
                MakeStage2RankInputMatrix(config_, ciphertext, rank_block,
                                          bootstrap_gain_correction),
                fresh_level));
      }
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
    gt_indicator_sign_.Prepare(fresh_level - 2, fresh_scale);
    PreparePlaintexts(fresh_level, et_pair_output_level,
                      gt_pair_output_level);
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
    for (std::size_t left_block = 0;
         left_block < config_.NumStage1Blocks(); ++left_block) {
      const std::size_t left_ct =
          left_block / config_.Stage1BlocksPerCiphertext();
      const std::size_t left_local =
          left_block % config_.Stage1BlocksPerCiphertext();
      Ct left_values;
      stage1_values_by_expert_[left_local]->Evaluate(
          context_, left_values, stage1_scores[left_ct],
          interface_.GetEvkMap());

      for (std::size_t right_block = left_block;
           right_block < config_.NumStage1Blocks(); ++right_block) {
        const std::size_t right_ct =
            right_block / config_.Stage1BlocksPerCiphertext();
        const std::size_t right_local =
            right_block % config_.Stage1BlocksPerCiphertext();
        Ct right_values;
        stage1_values_by_competitor_[right_local]->Evaluate(
            context_, right_values, stage1_scores[right_ct],
            interface_.GetEvkMap());
        Ct diff;
        context_->Sub(diff, right_values, left_values);
        Ct comparisons;
        const std::string pair_label =
            "Stage1:comparison_sign[" + std::to_string(left_block) + "][" +
            std::to_string(right_block) + "]";
        Compare(et_pair_sign_, comparisons, diff, pair_label);

        Ct contribution;
        stage1_sum_[left_local]->Evaluate(
            context_, contribution, comparisons, interface_.GetEvkMap());
        ops_.Accumulate(losses[left_ct], losses_initialized[left_ct],
                        std::move(contribution));

        if (left_block != right_block) {
          ops_.Negate(comparisons);
          ops_.AddScalar(comparisons,
                         one_constants_.at(Level(*context_, comparisons)));
          stage1_transpose_sum_[right_local]->Evaluate(
              context_, contribution, comparisons, interface_.GetEvkMap());
          ops_.Accumulate(losses[right_ct], losses_initialized[right_ct],
                          std::move(contribution));
        }
      }
    }

    std::vector<Ct> topk_masks(stage1_scores.size());
    std::vector<Ct> selected_scores(stage1_scores.size());
    for (std::size_t index = 0; index < losses.size(); ++index) {
      ops_.MultiplyScalarAndRescale(losses[index], stage1_loss_scale_);
      ops_.AddScalar(losses[index], stage1_loss_shift_);
      ops_.Negate(losses[index]);
      ops_.MultiplyScalarAndRescale(losses[index], stage1_loss_normalize_);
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
      Bootstrap(topk_masks[index]);
      Debug("Stage1:selected_score[" + std::to_string(index) + "]",
            selected_scores[index]);
      Debug("Stage1:support[" + std::to_string(index) + "]",
            topk_masks[index]);
    }

    std::cout << "[Transform] Stage 1 layout to Stage 2 token blocks"
              << std::endl;
    std::vector<Ct> block_scores(config_.NumStage2Ciphertexts());
    std::vector<Ct> block_supports(config_.NumStage2Ciphertexts());
    std::vector<std::uint8_t> block_scores_initialized(block_scores.size(), 0);
    std::vector<std::uint8_t> block_supports_initialized(
        block_supports.size(), 0);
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

        Ct support_contribution;
        stage1_to_stage2_[transform_index]->Evaluate(
            context_, support_contribution, topk_masks[source],
            interface_.GetEvkMap());
        ops_.Accumulate(block_supports[destination],
                        block_supports_initialized[destination],
                        std::move(support_contribution));
      }
    }
    for (std::size_t destination = 0; destination < block_scores.size();
         ++destination) {
      Debug("Transform:block_score[" + std::to_string(destination) + "]",
            block_scores[destination]);
      if (!block_supports_initialized[destination]) {
        throw std::logic_error("Missing Stage 2 support contribution");
      }
      Debug("Transform:block_support[" + std::to_string(destination) + "]",
            block_supports[destination]);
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
        const std::size_t shift_count =
            left == right ? config_.Stage2LogicalBlockCount(left)
                          : blocks_per_ciphertext;
        for (std::size_t shift = 0; shift < shift_count; ++shift) {
          const auto& validity = stage2_comparison_masks_[
              Stage2ComparisonMaskIndex(left, right, shift)];
          if (!validity.active) continue;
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
          validity.left_sum->Evaluate(context_, left_contribution, cmp,
                                      interface_.GetEvkMap());
          ops_.LevelDownInplace(left_contribution,
                                gt_pair_accumulation_level_);
          ops_.Accumulate(win_counts[left], initialized[left],
                          std::move(left_contribution));

          if (left != right || shift != 0) {
            ops_.Negate(cmp);
            ops_.AddScalar(cmp, one_constants_.at(Level(*context_, cmp)));
            Ct right_contribution;
            validity.right_sum->Evaluate(context_, right_contribution, cmp,
                                         interface_.GetEvkMap());
            ops_.LevelDownInplace(right_contribution,
                                  gt_pair_accumulation_level_);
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
      ops_.AddVector(win_counts[block], stage2_row_halves_.at(block));
      Debug("Stage2:win_count_pre_boot[" + std::to_string(block) + "]",
            win_counts[block]);
      Bootstrap(win_counts[block]);
      Debug("Stage2:win_count[" + std::to_string(block) + "]",
            win_counts[block]);
    }

    RoutingResult result;
    const std::size_t output_count =
        config_.NumStage2Ciphertexts() * config_.NumRankBlocks();
    result.rank_masks.resize(output_count);
    result.scored_masks.resize(output_count);
    for (std::size_t block = 0; block < win_counts.size(); ++block) {
      Ct support_gate;
      context_->Copy(support_gate, block_supports[block]);
      ReplicateRows(support_gate);
      ops_.MultiplyScalarAndRescale(support_gate, rank_support_scale_);
      for (std::size_t rank_block = 0;
           rank_block < config_.NumRankBlocks(); ++rank_block) {
        const std::size_t output =
            block * config_.NumRankBlocks() + rank_block;
        Ct shifted;
        rank_input_transforms_[output]->Evaluate(
            context_, shifted, win_counts[block], interface_.GetEvkMap());
        ops_.AddVector(shifted, rank_thresholds_.at(output));
        ops_.LevelDownInplace(shifted,
                              context_->boot_param_.GetEndLevel() - 2);
        Debug("RankIndicator:shifted[" + std::to_string(block) + "][" +
                  std::to_string(rank_block) + "]",
              shifted);

        Ct lower_input;
        context_->Copy(lower_input, shifted);
        Ct supported_lower_input;
        context_->Add(supported_lower_input, lower_input, support_gate);
        lower_input = std::move(supported_lower_input);
        ops_.AddScalar(lower_input, rank_support_shift_);
        ops_.AddScalar(lower_input, rank_lower_shift_);
        Ct lower;
        Compare(gt_indicator_sign_, lower, lower_input,
                "RankIndicator:lower_sign[" + std::to_string(block) + "][" +
                    std::to_string(rank_block) + "]");

        Ct upper_input;
        context_->Copy(upper_input, shifted);
        ops_.AddScalar(upper_input, rank_upper_shift_);
        Ct upper;
        Compare(gt_indicator_sign_, upper, upper_input,
                "RankIndicator:upper_sign[" + std::to_string(block) + "][" +
                    std::to_string(rank_block) + "]");
        ops_.Negate(upper);
        ops_.AddScalar(upper,
                       one_constants_.at(Level(*context_, upper)));

        context_->HMult(result.rank_masks[output], lower, upper,
                        interface_.GetMultiplicationKey(), true);
        Debug("RankIndicator:rank_mask[" + std::to_string(block) + "][" +
                  std::to_string(rank_block) + "]",
              result.rank_masks[output]);

        Ct expanded_scores;
        context_->Copy(expanded_scores, block_scores[block]);
        ReplicateRows(expanded_scores);
        Ct scores_aligned;
        context_->LevelDown(scores_aligned, expanded_scores,
                            Level(*context_, result.rank_masks[output]));
        context_->HMult(result.scored_masks[output], scores_aligned,
                        result.rank_masks[output],
                        interface_.GetMultiplicationKey(), true);
        Debug("Final:scored_mask[" + std::to_string(block) + "][" +
                  std::to_string(rank_block) + "]",
              result.scored_masks[output]);
      }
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
    for (const auto& transform : stage1_values_by_expert_) {
      transform->AddRequiredRotations(request);
    }
    for (const auto& transform : stage1_values_by_competitor_) {
      transform->AddRequiredRotations(request);
    }
    for (const auto& transform : stage1_sum_) {
      transform->AddRequiredRotations(request);
    }
    for (const auto& transform : stage1_transpose_sum_) {
      transform->AddRequiredRotations(request);
    }
    for (const auto& transform : stage1_to_stage2_) {
      transform->AddRequiredRotations(request);
    }
    stage2_input_transpose_->AddRequiredRotations(request);
    for (const auto& comparison : stage2_comparison_masks_) {
      if (comparison.left_sum) {
        comparison.left_sum->AddRequiredRotations(request);
      }
      if (comparison.right_sum) {
        comparison.right_sum->AddRequiredRotations(request);
      }
    }
    for (const auto& transform : rank_input_transforms_) {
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
    ops_.AddScalar(result, half_constants_.at(Level(*context_, result)));
  }

  struct PreparedStage2ComparisonMask {
    bool active = false;
    std::unique_ptr<PreparedTransform> left_sum;
    std::unique_ptr<PreparedTransform> right_sum;
  };

  std::size_t Stage2ComparisonMaskIndex(std::size_t left,
                                        std::size_t right,
                                        std::size_t shift) const {
    return (left * config_.NumStage2Ciphertexts() + right) *
               config_.Stage2BlocksPerCiphertext() +
           shift;
  }

  void ApplyStage1RowZeroMask(Ct& value,
                              std::size_t ciphertext_index) const {
    ops_.MultiplyPlainAndRescale(
        value, stage1_row_zero_masks_.at(ciphertext_index));
  }

  std::vector<Complex> BuildStage1RowZeroMask(
      std::size_t ciphertext_index) const {
    std::vector<Complex> mask(config_.num_slots, Complex{0.0, 0.0});
    const std::size_t block_size = config_.Stage1BlockSize();
    for (std::size_t local_block = 0;
         local_block < config_.Stage1LogicalBlockCount(ciphertext_index);
         ++local_block) {
      const std::size_t global_block =
          ciphertext_index * config_.Stage1BlocksPerCiphertext() +
          local_block;
      for (std::size_t local_expert = 0; local_expert < block_size;
           ++local_expert) {
        const std::size_t expert = global_block * block_size + local_expert;
        if (expert >= config_.SemanticExperts()) continue;
        for (std::size_t token = 0; token < config_.sequence_length; ++token) {
          const std::size_t index = local_block * config_.Stage1BlockSlots() +
                                    local_expert * block_size *
                                        config_.sequence_length +
                                    token;
          mask[index] = 1.0;
        }
      }
    }
    return mask;
  }

  std::vector<Complex> BuildStage2RowZero(std::size_t ciphertext,
                                          double scalar) const {
    std::vector<Complex> message(config_.num_slots, Complex{0.0, 0.0});
    const std::size_t size = config_.Stage2BlockSize();
    const std::size_t cube_size = config_.num_experts * size * size;
    for (std::size_t block = 0;
         block < config_.Stage2LogicalBlockCount(ciphertext); ++block) {
      const std::size_t valid_tokens =
          Stage2ValidTokens(config_, ciphertext, block);
      for (std::size_t expert = 0; expert < config_.SemanticExperts();
           ++expert) {
        for (std::size_t token = 0; token < valid_tokens; ++token) {
          message[block * cube_size + expert * size * size + token] = scalar;
        }
      }
    }
    return message;
  }

  std::vector<Complex> BuildRankThresholds(std::size_t ciphertext,
                                           std::size_t rank_block) const {
    std::vector<Complex> thresholds(config_.num_slots,
                                    Complex{0.75, 0.0});
    const std::size_t size = config_.Stage2BlockSize();
    const std::size_t cube_size = config_.num_experts * size * size;
    const double comparison_base =
        static_cast<double>(config_.sequence_length);
    const double normalization_base = 2.0 * comparison_base;
    for (std::size_t block = 0;
         block < config_.Stage2LogicalBlockCount(ciphertext); ++block) {
      const std::size_t valid_tokens =
          Stage2ValidTokens(config_, ciphertext, block);
      for (std::size_t expert = 0; expert < config_.SemanticExperts();
           ++expert) {
        for (std::size_t local_rank = 0; local_rank < size; ++local_rank) {
          const std::size_t rank = rank_block * size + local_rank;
          if (rank >= config_.TopT()) continue;
          const double center = comparison_base - rank;
          for (std::size_t token = 0; token < valid_tokens; ++token) {
            const std::size_t index = block * cube_size +
                                      expert * size * size +
                                      local_rank * size + token;
            thresholds[index] = -center / normalization_base;
          }
        }
      }
    }
    return thresholds;
  }

  void EncodeAddScalar(Constant<Word>& encoded, int level,
                       double scalar) const {
    context_->encoder_.EncodeConstant(encoded, level,
                                      context_->param_.GetScale(
                                          context_->boot_param_.GetEndLevel()),
                                      scalar);
  }

  void EncodeMultiplyScalar(Constant<Word>& encoded, int level,
                            double scalar) const {
    context_->encoder_.EncodeConstant(
        encoded, level, context_->param_.GetRescalePrimeProd(level), scalar);
  }

  void EncodeAddVector(Plaintext<Word>& encoded, int level,
                       const std::vector<Complex>& message) const {
    context_->encoder_.Encode(
        encoded, level,
        context_->param_.GetScale(context_->boot_param_.GetEndLevel()),
        message);
  }

  void EncodeMultiplyVector(Plaintext<Word>& encoded, int level,
                            const std::vector<Complex>& message) const {
    context_->encoder_.Encode(encoded, level,
                              context_->param_.GetRescalePrimeProd(level),
                              message);
  }

  void PreparePlaintexts(int fresh_level, int et_pair_output_level,
                         int gt_pair_output_level) {
    const int et_topk_output_level =
        et_topk_sign_.OutputLevel(fresh_level);
    const int gt_indicator_output_level =
        gt_indicator_sign_.OutputLevel(fresh_level - 1);
    for (const int level : {et_pair_output_level, et_topk_output_level,
                            gt_pair_output_level,
                            gt_indicator_output_level}) {
      if (half_constants_.count(level) == 0) {
        EncodeAddScalar(half_constants_[level], level, 0.5);
      }
      if (one_constants_.count(level) == 0) {
        EncodeAddScalar(one_constants_[level], level, 1.0);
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
    const int stage1_loss_level = et_pair_output_level - 1;
    EncodeMultiplyScalar(stage1_loss_scale_, stage1_loss_level, scale_factor);
    EncodeAddScalar(stage1_loss_shift_, stage1_loss_level - 1,
                    offset - topk_threshold);
    EncodeMultiplyScalar(stage1_loss_normalize_, stage1_loss_level - 1,
                         1.0 / max_shift);

    stage1_row_zero_masks_.resize(config_.NumStage1Ciphertexts());
    for (std::size_t index = 0; index < stage1_row_zero_masks_.size(); ++index) {
      EncodeMultiplyVector(stage1_row_zero_masks_[index],
                           et_topk_output_level,
                           BuildStage1RowZeroMask(index));
    }

    stage2_row_halves_.resize(config_.NumStage2Ciphertexts());
    for (std::size_t index = 0; index < stage2_row_halves_.size(); ++index) {
      EncodeAddVector(stage2_row_halves_[index],
                      gt_pair_accumulation_level_,
                      BuildStage2RowZero(index, 0.5));
    }

    const int rank_transform_level = fresh_level - 1;
    const int rank_input_level = fresh_level - 2;
    rank_thresholds_.resize(config_.NumStage2Ciphertexts() *
                            config_.NumRankBlocks());
    for (std::size_t ciphertext = 0;
         ciphertext < config_.NumStage2Ciphertexts(); ++ciphertext) {
      for (std::size_t rank_block = 0;
           rank_block < config_.NumRankBlocks(); ++rank_block) {
        const std::size_t index =
            ciphertext * config_.NumRankBlocks() + rank_block;
        EncodeAddVector(rank_thresholds_[index], rank_transform_level,
                        BuildRankThresholds(ciphertext, rank_block));
      }
    }
    const double rank_half =
        0.25 / static_cast<double>(config_.sequence_length);
    EncodeAddScalar(rank_lower_shift_, rank_input_level, rank_half);
    EncodeAddScalar(rank_upper_shift_, rank_input_level, -rank_half);
    const double support_gate_strength =
        Stage2SupportGateStrength(config_);
    EncodeMultiplyScalar(rank_support_scale_, rank_transform_level,
                         support_gate_strength);
    EncodeAddScalar(rank_support_shift_, rank_input_level,
                    -support_gate_strength);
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
  std::map<int, Constant<Word>> half_constants_;
  std::map<int, Constant<Word>> one_constants_;
  Constant<Word> stage1_loss_scale_;
  Constant<Word> stage1_loss_shift_;
  Constant<Word> stage1_loss_normalize_;
  std::vector<Plaintext<Word>> stage1_row_zero_masks_;
  std::vector<Plaintext<Word>> stage2_row_halves_;
  std::vector<Plaintext<Word>> rank_thresholds_;
  Constant<Word> rank_lower_shift_;
  Constant<Word> rank_upper_shift_;
  Constant<Word> rank_support_scale_;
  Constant<Word> rank_support_shift_;
  bool prepared_ = false;
  int gt_pair_accumulation_level_ = -1;

  std::vector<std::unique_ptr<PreparedTransform>> stage1_sum_;
  std::vector<std::unique_ptr<PreparedTransform>> stage1_values_by_expert_;
  std::vector<std::unique_ptr<PreparedTransform>>
      stage1_values_by_competitor_;
  std::vector<std::unique_ptr<PreparedTransform>> stage1_transpose_sum_;
  std::vector<std::unique_ptr<PreparedTransform>> stage1_to_stage2_;
  std::unique_ptr<PreparedTransform> stage2_input_transpose_;
  std::vector<PreparedStage2ComparisonMask> stage2_comparison_masks_;
  std::vector<std::unique_ptr<PreparedTransform>> rank_input_transforms_;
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
