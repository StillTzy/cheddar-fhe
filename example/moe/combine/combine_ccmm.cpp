#include "combine_ccmm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "extension/UnscaledLinearTransform.h"
#include "extension/jiang/JiangColumnPacking.h"
#include "common/layout.h"
#include "common/utils.h"

namespace cheddar::moe {
namespace {

int NormalizeRotation(std::size_t slots, long long rotation) {
  const long long modulus = static_cast<long long>(slots);
  rotation %= modulus;
  if (rotation < 0) rotation += modulus;
  return static_cast<int>(rotation);
}

class MatrixMapBuilder {
 public:
  explicit MatrixMapBuilder(std::size_t slots)
      : slots_(slots), matrix_(static_cast<int>(slots), static_cast<int>(slots)) {}

  void Add(std::size_t target, std::size_t source) {
    if (target >= slots_ || source >= slots_) {
      throw std::out_of_range("CCMM Combine adapter slot map out of range");
    }
    const int diagonal = static_cast<int>((source + slots_ - target) % slots_);
    auto [it, inserted] = matrix_.try_emplace(diagonal);
    if (inserted) it->second.assign(slots_, Complex{0.0, 0.0});
    it->second[target] += 1.0;
  }

  StripedMatrix Finish() { return std::move(matrix_); }

 private:
  std::size_t slots_;
  StripedMatrix matrix_;
};

StripedMatrix BuildPackedScoresToSigma(const CombineConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t periods = config.num_slots / period;
  for (std::size_t lane = 0; lane < periods; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t row = 0; row < n; ++row) {
      for (std::size_t column = 0; column < n; ++column) {
        const std::size_t rank = (row + column) % n;
        builder.Add(base + jiang::ColumnPackedSlot(row, column, n),
                    base + rank * n + row);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildExpertToTau(const CombineConfig& config,
                               std::size_t rank_block,
                               std::size_t dimension_group) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t rank_base = rank_block * n;
  const bool rank_blocked =
      config.expert_layout.policy == SparseExpertLayoutPolicy::kRankBlocked;
  const auto packing = PlanGroupedLanes(
      config.expert_layout.dims_per_ciphertext / n, config.num_slots / period,
      "CCMM combine expert input");
  for (std::size_t lane_in_group = 0;
       lane_in_group < packing.GroupLaneCount(dimension_group);
       ++lane_in_group) {
    const std::size_t dimension_block =
        packing.LogicalLane(dimension_group, lane_in_group);
    const std::size_t target_base = lane_in_group * period;
    for (std::size_t row = 0; row < n; ++row) {
      for (std::size_t column = 0; column < n; ++column) {
        const std::size_t rank = (row + column) % n;
        if (rank_base + rank >= config.top_t) continue;
        const std::size_t source_dim = dimension_block * n + column;
        const std::size_t source_rank =
            rank_blocked ? rank : rank_base + rank;
        builder.Add(target_base + jiang::ColumnPackedSlot(row, column, n),
                    source_dim * config.expert_layout.rank_stride +
                        source_rank);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildLaneRowToInterleaved(const CombineConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t output_dim_blocks = config.output_dims_per_ct / n;
  for (std::size_t lane = 0; lane < output_dim_blocks; ++lane) {
    const std::size_t source_base = lane * period;
    for (std::size_t dim = 0; dim < n; ++dim) {
      const std::size_t output_dim = lane * n + dim;
      for (std::size_t token = 0; token < n; ++token) {
        builder.Add(output_dim * config.sequence_length + token,
                    source_base + dim * n + token);
      }
    }
  }
  return builder.Finish();
}

void ValidateScores(const BootContext<RoutingWord>& context,
                    const CombineConfig& config,
                    const std::vector<Ciphertext<RoutingWord>>& scores,
                    int expected_level = -1) {
  if (scores.empty() ||
      scores.size() != config.num_mask_cts * config.num_r_blocks) {
    throw std::invalid_argument(
        "CCMMCombine expects packed RoutingResult::scored_masks");
  }
  const int level = utils::Level(context, scores.front());
  if (level < 3 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument("CCMMCombine scored-mask level mismatch");
  }
  const auto np = scores.front().GetNP();
  const double scale = scores.front().GetScale();
  for (const auto& score : scores) {
    const auto current = score.GetNP();
    if (utils::Level(context, score) != level ||
        current.num_main_ != np.num_main_ ||
        current.num_ter_ != np.num_ter_ ||
        current.num_aux_ != np.num_aux_) {
      throw std::invalid_argument(
          "CCMMCombine scored masks must have identical level and NP");
    }
    const double relative =
        std::abs(score.GetScale() - scale) / std::max(1.0, std::abs(scale));
    if (relative > 1e-6) {
      throw std::invalid_argument(
          "CCMMCombine scored masks must have identical scale");
    }
  }
}

// The static layout maps are composed before construction, so each adapter
// executes one transform and consumes the same single rescale as before.
template <typename Word>
class RescaledAdapter {
 public:
  using Ct = Ciphertext<Word>;

  RescaledAdapter(ConstContextPtr<Word> context, StripedMatrix matrix,
                  int input_level) {
    transform_ = std::make_unique<UnscaledLinearTransform<Word>>(
        context, std::move(matrix), input_level,
        context->param_.GetRescalePrimeProd(input_level));
  }

  void AddRequiredRotations(EvkRequest& request) const {
    transform_->AddRequiredRotations(request);
  }

  void Evaluate(ConstContextPtr<Word> context, Ct& result, const Ct& input,
                const EvkMap<Word>& keys) const {
    Ct unscaled;
    transform_->Evaluate(context, unscaled, input, keys);
    context->Rescale(result, unscaled);
    result.SetScale(input.GetScale());
  }

 private:
  std::unique_ptr<UnscaledLinearTransform<Word>> transform_;
};

}  // namespace

std::size_t CCMMCombineExpertAdapterDiagonalCount(
    const CombineConfig& config, std::size_t rank_block,
    std::size_t dimension_group) {
  config.Validate();
  if (rank_block >= config.num_r_blocks) {
    throw std::out_of_range("CCMM Combine adapter rank block out of range");
  }
  return BuildExpertToTau(config, rank_block, dimension_group).size();
}

class CCMMCombine::Impl {
 public:
  using Adapter = RescaledAdapter<Word>;
  using OperandSet = jiang::JiangColumnPackingEngine<Word>::OperandSet;

  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, CombineConfig config,
       CombineDebugHandler debug_handler, bool profile_stages,
       bool independent_jkls)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)),
        profile_stages(profile_stages),
        independent_jkls(independent_jkls) {
    this->config.Validate();
  }

  void Prepare(const std::vector<Ct>& scored_masks) {
    ValidateScores(*context, config, scored_masks);
    score_level = utils::Level(*context, scored_masks.front());
    const double score_stage_scale =
        std::sqrt(context->param_.GetRescalePrimeProd(score_level));
    score_sigma_transform = std::make_unique<UnscaledLinearTransform<Word>>(
        context, BuildPackedScoresToSigma(config), score_level,
        score_stage_scale);
    std::vector<Complex> score_mask(config.num_slots, Complex{0.0, 0.0});
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t slot = 0; slot < period; ++slot) {
      score_mask[slot] = 1.0;
    }
    context->encoder_.Encode(score_period_mask, score_level, score_stage_scale,
                             score_mask);
    dimension_packing = PlanGroupedLanes(
        config.expert_layout.dims_per_ciphertext / config.block_size,
        config.num_slots / period, "CCMM combine expert input");
    active_dimension_groups = ActiveDimensionGroups(0);
    expert_adapters.clear();
    adapter_rank_variants =
        config.expert_layout.policy == SparseExpertLayoutPolicy::kRankBlocked
            ? 1
            : config.num_r_blocks;
    for (std::size_t rank_variant = 0;
         rank_variant < adapter_rank_variants; ++rank_variant) {
      for (std::size_t dimension_group = 0;
           dimension_group < active_dimension_groups;
           ++dimension_group) {
        StripedMatrix matrix =
            BuildExpertToTau(config, rank_variant, dimension_group);
        std::cout << "[CCMM ExpertAdapter] policy="
                  << FormatSparseExpertLayoutPolicy(config.expert_layout.policy)
                  << " rank_variant=" << rank_variant
                  << " dimension_group=" << dimension_group
                  << " diagonals=" << matrix.size() << std::endl;
        expert_adapters.push_back(std::make_unique<Adapter>(
            context, std::move(matrix), score_level));
      }
    }
    core = std::make_unique<jiang::JiangColumnPackingEngine<Word>>(
        context, config.block_size, config.num_slots, score_level - 1);
    if (core->Lanes() != dimension_packing.physical_lanes) {
      throw std::logic_error("CCMM combine Jiang lane count mismatch");
    }
    if (core->OutputLevel() > 0) {
      output_adapter = std::make_unique<Adapter>(
          context, BuildLaneRowToInterleaved(config), core->OutputLevel());
      output_level = core->OutputLevel() - 1;
    } else {
      // At L0 the output cannot be rescaled again. A 2^11 adapter scale keeps
      // a +/-0.25 centered dynamic range under the remaining main modulus,
      // avoiding the 2^15 path's modular wrap while retaining enough precision
      // for E64's accumulated binary slot-selection diagonals.
      low_level_output_adapter =
          std::make_unique<UnscaledLinearTransform<Word>>(
              context, BuildLaneRowToInterleaved(config),
              core->OutputLevel(), std::ldexp(1.0, 11));
      output_level = core->OutputLevel();
    }

    EvkRequest request;
    score_sigma_transform->AddRequiredRotations(request);
    for (const auto& adapter : expert_adapters) {
      adapter->AddRequiredRotations(request);
    }
    core->AddRequiredRotations(request);
    if (output_adapter) {
      output_adapter->AddRequiredRotations(request);
    } else {
      low_level_output_adapter->AddRequiredRotations(request);
    }
    if (config.num_experts > 1) {
      request.AddRequest(static_cast<int>(period), score_level);
    }
    for (std::size_t local = 1; local < config.mask_blocks_per_ct; ++local) {
      request.AddRequest(static_cast<int>(local * config.CubeSlots()),
                         score_level);
    }
    for (std::size_t lanes = 1; lanes < dimension_packing.lanes_per_group;
         lanes *= 2) {
      request.AddRequest(
          NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(lanes * period)),
          score_level - 1);
    }
    const std::size_t output_dim_blocks = config.output_dims_per_ct /
                                          config.block_size;
    for (std::size_t group = 0; group < dimension_packing.num_groups;
         ++group) {
      if (dimension_packing.GroupLaneCount(group) % output_dim_blocks != 0 ||
          (group * dimension_packing.lanes_per_group) % output_dim_blocks !=
              0) {
        throw std::invalid_argument(
            "CCMM combine dimension group must contain whole output chunks");
      }
    }
    const std::size_t output_cts_per_group =
        dimension_packing.lanes_per_group / output_dim_blocks;
    for (std::size_t local = 1; local < output_cts_per_group; ++local) {
      request.AddRequest(
          static_cast<int>(local * output_dim_blocks * period),
          core->OutputLevel());
    }
    for (std::size_t c_block = 1; c_block < config.num_c_blocks; ++c_block) {
      request.AddRequest(
          NormalizeRotation(
              config.num_slots,
              -static_cast<long long>(c_block * config.block_size)),
          output_level);
    }
    std::cout << "[CCMM DimensionPacking] logical_lanes="
              << dimension_packing.logical_lanes
              << " physical_lanes=" << dimension_packing.physical_lanes
              << " lanes_per_group=" << dimension_packing.lanes_per_group
              << " layout_groups=" << dimension_packing.num_groups
              << " active_groups=" << active_dimension_groups << std::endl;
    interface.PrepareRotationKey(request);
    rotation_requests = request;
    prepared = true;
  }

  Ct RotateOrCopy(const Ct& input, int rotation) const {
    Ct result;
    if (rotation == 0) {
      context->Copy(result, input);
    } else {
      context->HRot(result, input, interface.GetRotationKey(rotation), rotation);
    }
    return result;
  }

  std::size_t ActiveDimensionGroups(std::size_t dimension_shard) const {
    const std::size_t dimension_base =
        dimension_shard * config.expert_layout.dims_per_ciphertext;
    if (dimension_base >= config.hidden_size) return 0;
    const std::size_t active_dimensions =
        std::min(config.expert_layout.dims_per_ciphertext,
                 config.hidden_size - dimension_base);
    const std::size_t active_blocks =
        CeilDiv(active_dimensions, config.block_size);
    return CeilDiv(active_blocks, dimension_packing.lanes_per_group);
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& scored_masks,
                           const std::vector<Ct>& expert_output_cts) const {
    if (!prepared) throw std::logic_error("CCMMCombine is not prepared");
    ValidateScores(*context, config, scored_masks, score_level);
    if (expert_output_cts.size() !=
        config.num_experts * config.expert_layout.ciphertexts_per_expert) {
      throw std::invalid_argument("CCMMCombine expert ciphertext count mismatch");
    }
    const double score_scale = scored_masks.front().GetScale();
    for (const auto& expert : expert_output_cts) {
      if (utils::Level(*context, expert) != score_level) {
        throw std::invalid_argument(
            "CCMMCombine expert outputs must match scored-mask level");
      }
      const double relative_scale_error =
          std::abs(expert.GetScale() - score_scale) /
          std::max(1.0, std::abs(score_scale));
      if (relative_scale_error > 1e-3) {
        throw std::invalid_argument(
            "CCMMCombine expert-output scale is incompatible with scores");
      }
    }

    const std::size_t partial_count =
        config.expert_layout.num_dimension_shards * config.num_c_blocks *
        active_dimension_groups;
    std::vector<Ct> partials(partial_count);
    std::vector<std::uint8_t> partial_initialized(partial_count, 0);
    std::vector<Ct> rolling_scores;
    utils::CkksOps ops(context, interface);
    const int expert_rotation =
        static_cast<int>(config.block_size * config.block_size);
    double rolling_seconds = 0.0;
    double score_seconds = 0.0;
    double expert_seconds = 0.0;
    double jiang_seconds = 0.0;
    double output_seconds = 0.0;
    std::size_t score_sigma_calls = 0;
    std::size_t score_lhs_calls = 0;
    std::size_t expert_adapter_calls = 0;
    std::size_t expert_rhs_calls = 0;
    std::size_t jiang_evaluate_calls = 0;
    std::size_t output_adapter_calls = 0;
    auto measure = [&](double& seconds, auto&& operation) {
      if (!profile_stages) {
        operation();
        return;
      }
      cudaDeviceSynchronize();
      const auto start = std::chrono::steady_clock::now();
      operation();
      cudaDeviceSynchronize();
      seconds += std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count();
    };

    std::vector<Ct> output(config.num_output_cts);
    std::vector<std::uint8_t> output_initialized(config.num_output_cts, 0);
    const std::size_t period = config.block_size * config.block_size;
    const std::size_t output_dim_blocks =
        config.output_dims_per_ct / config.block_size;
    const std::size_t output_cts_per_dimension_shard =
        config.expert_layout.dims_per_ciphertext / config.output_dims_per_ct;
    auto accumulate_output = [&](const Ct& partial, std::size_t dimension_shard,
                                 std::size_t dimension_group, std::size_t c_block) {
      const std::size_t group_lane_count =
          dimension_packing.GroupLaneCount(dimension_group);
      const std::size_t output_cts_in_group = group_lane_count / output_dim_blocks;
      const std::size_t group_output_base =
          dimension_group * dimension_packing.lanes_per_group / output_dim_blocks;
      for (std::size_t local = 0; local < output_cts_in_group; ++local) {
        const std::size_t output_index =
            dimension_shard * output_cts_per_dimension_shard +
            group_output_base + local;
        if (output_index >= config.num_output_cts) continue;
        Ct canonical = RotateOrCopy(
            partial,
            static_cast<int>(local * output_dim_blocks * period));
        Ct output_part;
        if (output_adapter) {
          output_adapter->Evaluate(context, output_part, canonical,
                                   interface.GetEvkMap());
        } else {
          low_level_output_adapter->Evaluate(
              context, output_part, canonical, interface.GetEvkMap());
        }
        ++output_adapter_calls;
        if (c_block != 0) {
          output_part = RotateOrCopy(
              output_part,
              NormalizeRotation(
                  config.num_slots,
                  -static_cast<long long>(c_block *
                                          config.block_size)));
        }
        ops.Accumulate(output[output_index],
                       output_initialized[output_index],
                       std::move(output_part));
      }
    };

    // Sigma commutes with expert alignment. The shared implementation
    // applies it before extracting individual operands.
    std::vector<Ct> sigma_scores;
    if (!independent_jkls) {
      measure(score_seconds, [&] {
        sigma_scores.resize(scored_masks.size());
        for (std::size_t index = 0; index < scored_masks.size(); ++index) {
          score_sigma_transform->Evaluate(context, sigma_scores[index],
                                          scored_masks[index],
                                          interface.GetEvkMap());
          ++score_sigma_calls;
        }
      });
    }
    const auto& scores_to_align = independent_jkls ? scored_masks : sigma_scores;

    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      measure(rolling_seconds, [&] {
        if (expert == 1) {
          rolling_scores.resize(scored_masks.size());
          for (std::size_t index = 0; index < scored_masks.size(); ++index) {
            rolling_scores[index] =
                RotateOrCopy(scores_to_align[index], expert_rotation);
          }
        } else if (expert > 1) {
          for (auto& score : rolling_scores) {
            score = RotateOrCopy(score, expert_rotation);
          }
        }
      });
      const auto& current_scores = expert == 0 ? scores_to_align : rolling_scores;

      for (std::size_t rank_block = 0; rank_block < config.num_r_blocks;
           ++rank_block) {
        auto prepare_score = [&](std::size_t c_block) {
          OperandSet operands;
          measure(score_seconds, [&] {
            const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
            const std::size_t mask_local = c_block % config.mask_blocks_per_ct;
            // Align one cube, isolate its first expert period, then duplicate
            // it across the physical lanes used by one dimension group.
            Ct aligned = RotateOrCopy(
                current_scores[mask_ct * config.num_r_blocks + rank_block],
                static_cast<int>(mask_local * config.CubeSlots()));
            if (independent_jkls) {
              Ct aligned_sigma;
              score_sigma_transform->Evaluate(
                  context, aligned_sigma, aligned, interface.GetEvkMap());
              aligned = std::move(aligned_sigma);
              ++score_sigma_calls;
            }
            Ct masked;
            context->Mult(masked, aligned, score_period_mask);
            Ct packed_score;
            context->Rescale(packed_score, masked);
            packed_score.SetScale(score_scale);
            for (std::size_t lanes = 1;
                 lanes < dimension_packing.lanes_per_group;
                 lanes *= 2) {
              Ct replicated = RotateOrCopy(
                  packed_score,
                  NormalizeRotation(
                      config.num_slots,
                      -static_cast<long long>(
                          lanes * config.block_size * config.block_size)));
              Ct expanded;
              context->Add(expanded, packed_score, replicated);
              packed_score = std::move(expanded);
            }
            if (debug_handler && expert == 0 && rank_block == 0 &&
                c_block == 0) {
              debug_handler("CombineCCMM:score_sigma_e0_r0_c0", packed_score);
            }
            operands = core->ComputeLhsOperands(
                context, packed_score, interface.GetEvkMap());
            ++score_lhs_calls;
          });
          return operands;
        };
        std::vector<OperandSet> score_operands;
        if (!independent_jkls) {
          score_operands.reserve(config.num_c_blocks);
          for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
            score_operands.push_back(prepare_score(c_block));
          }
        }

        for (std::size_t dimension_shard = 0;
             dimension_shard < config.expert_layout.num_dimension_shards;
             ++dimension_shard) {
          for (std::size_t dimension_group = 0;
               dimension_group < ActiveDimensionGroups(dimension_shard);
               ++dimension_group) {
            auto prepare_expert = [&] {
              OperandSet operands;
              measure(expert_seconds, [&] {
                Ct packed_expert;
                const std::size_t adapter_index =
                    (config.expert_layout.policy ==
                             SparseExpertLayoutPolicy::kRankBlocked
                         ? 0
                         : rank_block) *
                        active_dimension_groups +
                    dimension_group;
                const std::size_t layout_rank_block =
                    config.expert_layout.policy ==
                            SparseExpertLayoutPolicy::kRankBlocked
                        ? rank_block
                        : 0;
                const std::size_t expert_ct =
                    config.expert_layout.CiphertextIndex(layout_rank_block,
                                                         dimension_shard);
                expert_adapters[adapter_index]->Evaluate(
                    context, packed_expert,
                    expert_output_cts
                        [expert * config.expert_layout.ciphertexts_per_expert +
                         expert_ct],
                    interface.GetEvkMap());
                ++expert_adapter_calls;
                // Routing and fresh expert encryption can differ by CKKS
                // scale-rounding noise. Jiang products require identical
                // metadata.
                packed_expert.SetScale(score_scale);
                if (debug_handler && expert == 0 && rank_block == 0 &&
                    expert_ct == 0 && dimension_group == 0) {
                  debug_handler("CombineCCMM:expert_tau_e0_r0_ct0",
                                packed_expert);
                }
                operands = core->ComputeRhsOperands(
                    context, packed_expert, interface.GetEvkMap());
                ++expert_rhs_calls;
              });
              return operands;
            };
            OperandSet expert_operands;
            if (!independent_jkls) expert_operands = prepare_expert();
            for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
              OperandSet score;
              if (independent_jkls) {
                score = prepare_score(c_block);
                expert_operands = prepare_expert();
              }
              Ct partial;
              measure(jiang_seconds, [&] {
                core->EvaluatePrepared(
                    context, partial,
                    independent_jkls ? score : score_operands[c_block],
                    expert_operands, interface.GetEvkMap());
                ++jiang_evaluate_calls;
              });
              if (independent_jkls) {
                measure(output_seconds, [&] {
                  accumulate_output(partial, dimension_shard, dimension_group,
                                    c_block);
                });
              } else {
                const std::size_t index =
                    (dimension_shard * active_dimension_groups +
                     dimension_group) * config.num_c_blocks + c_block;
                ops.Accumulate(partials[index], partial_initialized[index],
                               std::move(partial));
              }
            }
          }
        }
      }
    }

    if (!independent_jkls) {
      measure(output_seconds, [&] {
        for (std::size_t dimension_shard = 0;
             dimension_shard < config.expert_layout.num_dimension_shards;
             ++dimension_shard) {
          for (std::size_t dimension_group = 0;
               dimension_group < ActiveDimensionGroups(dimension_shard);
               ++dimension_group) {
            for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
              const std::size_t index =
                  (dimension_shard * active_dimension_groups + dimension_group) *
                      config.num_c_blocks +
                  c_block;
              if (!partial_initialized[index]) {
                throw std::logic_error(
                    "CCMM combine dimension group was not initialized");
              }
              accumulate_output(partials[index], dimension_shard,
                                dimension_group, c_block);
            }
          }
        }
      });
    }
    if (profile_stages) {
      std::cout << std::fixed << std::setprecision(6)
                << "[Profile] combine_ccmm synchronized_diagnostic=true"
                << " rolling_score_s=" << rolling_seconds
                << " score_prepare_lhs_s=" << score_seconds
                << " score_sigma_calls=" << score_sigma_calls
                << " lhs_operand_calls=" << score_lhs_calls
                << " expert_adapter_rhs_s=" << expert_seconds
                << " expert_adapter_calls=" << expert_adapter_calls
                << " rhs_operand_calls=" << expert_rhs_calls
                << " jiang_evaluate_accum_s=" << jiang_seconds
                << " jiang_evaluate_calls=" << jiang_evaluate_calls
                << " output_adapter_s=" << output_seconds
                << " output_adapter_calls=" << output_adapter_calls
                << std::endl;
    }
    if (debug_handler && !output.empty()) {
      debug_handler("CombineCCMM:output_ct0", output.front());
    }
    return output;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  CombineConfig config;
  CombineDebugHandler debug_handler;
  bool profile_stages = false;
  bool independent_jkls = false;
  std::unique_ptr<UnscaledLinearTransform<Word>> score_sigma_transform;
  Plaintext<Word> score_period_mask;
  std::vector<std::unique_ptr<Adapter>> expert_adapters;
  std::unique_ptr<jiang::JiangColumnPackingEngine<Word>> core;
  GroupedLanePlan dimension_packing;
  std::size_t active_dimension_groups = 0;
  std::size_t adapter_rank_variants = 0;
  std::unique_ptr<Adapter> output_adapter;
  std::unique_ptr<UnscaledLinearTransform<Word>> low_level_output_adapter;
  int score_level = -1;
  int output_level = -1;
  EvkRequest rotation_requests;
  bool prepared = false;
};

CCMMCombine::CCMMCombine(std::shared_ptr<BootContext<Word>> context,
                         UserInterface<Word>& interface, CombineConfig config,
                         CombineDebugHandler debug_handler,
                         bool profile_stages, bool independent_jkls)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler), profile_stages,
                                   independent_jkls)) {}

CCMMCombine::~CCMMCombine() = default;

void CCMMCombine::Prepare(const std::vector<Ct>& scored_masks) {
  impl_->Prepare(scored_masks);
}

std::vector<CCMMCombine::Ct> CCMMCombine::Evaluate(
    const std::vector<Ct>& scored_masks,
    const std::vector<Ct>& expert_output_cts) const {
  return impl_->Evaluate(scored_masks, expert_output_cts);
}

int CCMMCombine::InputScoreLevel() const { return impl_->score_level; }
int CCMMCombine::ExpertInputLevel() const { return impl_->score_level; }
int CCMMCombine::PreparedOperandLevel() const {
  return impl_->score_level - 2;
}
int CCMMCombine::CoreOutputLevel() const { return impl_->score_level - 3; }
int CCMMCombine::OutputLevel() const { return impl_->output_level; }
const EvkRequest& CCMMCombine::RotationRequests() const {
  return impl_->rotation_requests;
}

}  // namespace cheddar::moe
