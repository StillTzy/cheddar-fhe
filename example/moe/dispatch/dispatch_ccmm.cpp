#include "dispatch_ccmm.h"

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
      : slots_(slots),
        matrix_(static_cast<int>(slots), static_cast<int>(slots)) {}

  void Add(std::size_t target, std::size_t source) {
    if (target >= slots_ || source >= slots_) {
      throw std::out_of_range("CCMM adapter slot map out of range");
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

std::size_t Lane(const DispatchConfig& config, std::size_t dim_block,
                 std::size_t c_block) {
  return dim_block * config.num_c_blocks + c_block;
}

StripedMatrix BuildTokenToLaneRow(const DispatchConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t dim_blocks = config.dims_per_ct / n;
  for (std::size_t dim_block = 0; dim_block < dim_blocks; ++dim_block) {
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      const std::size_t base = Lane(config, dim_block, c_block) * period;
      for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
          const std::size_t source =
              (dim_block * n + row) * config.sequence_length + c_block * n +
              column;
          const std::size_t target = base + row * n + column;
          builder.Add(target, source);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildLaneRowToSigma(const DispatchConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t lanes = config.num_slots / period;
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t row = 0; row < n; ++row) {
      for (std::size_t column = 0; column < n; ++column) {
        builder.Add(base + jiang::ColumnPackedSlot(row, column, n),
                    base + row * n + (row + column) % n);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildMaskToLaneRow(const DispatchConfig& config,
                                 std::size_t mask_ct) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  for (std::size_t local = 0; local < config.MaskLogicalBlockCount(mask_ct);
       ++local) {
    const std::size_t c_block = mask_ct * config.mask_blocks_per_ct + local;
    const std::size_t source_base = local * config.CubeSlots();
    for (std::size_t dim_block = 0; dim_block < config.dims_per_ct / n;
         ++dim_block) {
      const std::size_t target_base = Lane(config, dim_block, c_block) * period;
      for (std::size_t rank = 0; rank < n; ++rank) {
        for (std::size_t token = 0; token < n; ++token) {
          builder.Add(target_base + rank * n + token,
                      source_base + rank * n + token);
        }
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildLaneRowToTau(const DispatchConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t lanes = config.num_slots / period;
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t row = 0; row < n; ++row) {
      for (std::size_t column = 0; column < n; ++column) {
        const std::size_t token = (row + column) % n;
        builder.Add(base + jiang::ColumnPackedSlot(row, column, n),
                    base + column * n + token);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildColpackToLaneRow(const DispatchConfig& config) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t lanes = config.num_slots / period;
  for (std::size_t lane = 0; lane < lanes; ++lane) {
    const std::size_t base = lane * period;
    for (std::size_t dim = 0; dim < n; ++dim) {
      for (std::size_t rank = 0; rank < n; ++rank) {
        builder.Add(base + dim * n + rank,
                    base + jiang::ColumnPackedSlot(dim, rank, n));
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildLaneRowToDense(const DispatchConfig& config,
                                  std::size_t rank_block) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t rank_base = rank_block * n;
  const bool rank_blocked =
      config.expert_layout.policy == SparseExpertLayoutPolicy::kRankBlocked;
  for (std::size_t dim_block = 0; dim_block < config.dims_per_ct / n;
       ++dim_block) {
    const std::size_t source_base = Lane(config, dim_block, 0) * period;
    for (std::size_t dim = 0; dim < n; ++dim) {
      for (std::size_t rank = 0;
           rank < n && rank_base + rank < config.top_t; ++rank) {
        const std::size_t target_rank = rank_blocked ? rank : rank_base + rank;
        const std::size_t target =
            (dim_block * n + dim) * config.expert_layout.rank_stride +
            target_rank;
        builder.Add(target, source_base + dim * n + rank);
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildColpackToPackedLaneRow(const DispatchConfig& config,
                                          std::size_t lane_in_group) {
  const auto packing = PlanGroupedLanes(
      config.TokenCiphertextsPerDimensionShard(), config.num_c_blocks,
      "CCMM dispatch output");
  if (lane_in_group >= packing.lanes_per_group) {
    throw std::out_of_range("CCMM output pack lane out of range");
  }
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t dim_blocks = config.dims_per_ct / n;
  for (std::size_t dim_block = 0; dim_block < dim_blocks; ++dim_block) {
    const std::size_t source_base = Lane(config, dim_block, 0) * period;
    const std::size_t target_base =
        Lane(config, dim_block, lane_in_group) * period;
    for (std::size_t dim = 0; dim < n; ++dim) {
      for (std::size_t rank = 0; rank < n; ++rank) {
        builder.Add(target_base + dim * n + rank,
                    source_base + jiang::ColumnPackedSlot(dim, rank, n));
      }
    }
  }
  return builder.Finish();
}

StripedMatrix BuildPackedLaneRowToDense(const DispatchConfig& config,
                                        std::size_t rank_block,
                                        std::size_t pack_group) {
  MatrixMapBuilder builder(config.num_slots);
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t dim_blocks = config.dims_per_ct / n;
  const std::size_t rank_base = rank_block * n;
  const bool rank_blocked =
      config.expert_layout.policy == SparseExpertLayoutPolicy::kRankBlocked;
  const auto packing = PlanGroupedLanes(
      config.TokenCiphertextsPerDimensionShard(), config.num_c_blocks,
      "CCMM dispatch output");
  for (std::size_t lane_in_group = 0;
       lane_in_group < packing.GroupLaneCount(pack_group);
       ++lane_in_group) {
    const std::size_t pack_lane =
        packing.LogicalLane(pack_group, lane_in_group);
    for (std::size_t dim_block = 0; dim_block < dim_blocks; ++dim_block) {
      const std::size_t source_base =
          Lane(config, dim_block, lane_in_group) * period;
      for (std::size_t dim = 0; dim < n; ++dim) {
        for (std::size_t rank = 0;
             rank < n && rank_base + rank < config.top_t; ++rank) {
          const std::size_t output_dim =
              pack_lane * config.dims_per_ct + dim_block * n + dim;
          const std::size_t target_rank =
              rank_blocked ? rank : rank_base + rank;
          builder.Add(output_dim * config.expert_layout.rank_stride +
                          target_rank,
                      source_base + dim * n + rank);
        }
      }
    }
  }
  return builder.Finish();
}

void ValidateMasks(const BootContext<RoutingWord>& context,
                   const DispatchConfig& config,
                   const std::vector<Ciphertext<RoutingWord>>& masks,
                   int expected_level = -1) {
  if (masks.size() != config.num_mask_cts * config.num_r_blocks ||
      masks.empty()) {
    throw std::invalid_argument(
        "CCMMDispatch requires packed RoutingResult::rank_masks");
  }
  const int level = context.param_.NPToLevel(masks.front().GetNP());
  if (level != 4 || (expected_level >= 0 && level != expected_level)) {
    throw std::invalid_argument(
        "CCMMDispatch requires the real routing boundary at level 4, got " +
        std::to_string(level));
  }
  for (const auto& mask : masks) {
    if (context.param_.NPToLevel(mask.GetNP()) != level) {
      throw std::invalid_argument(
          "CCMMDispatch rank masks have inconsistent levels");
    }
    context.AssertSameScale(mask, masks.front());
  }
}

}  // namespace

void ValidateCCMMDispatchOutputLayout(const DispatchConfig& config) {
  config.Validate();
  const std::size_t n = config.block_size;
  const std::size_t period = n * n;
  const std::size_t dim_blocks = config.dims_per_ct / n;
  const auto packing = PlanGroupedLanes(
      config.TokenCiphertextsPerDimensionShard(), config.num_c_blocks,
      "CCMM dispatch output validation");
  const bool grouped = config.TokenCiphertextsPerDimensionShard() >= 4 &&
                       packing.lanes_per_group > 1;
  for (std::size_t rank_block = 0; rank_block < config.num_r_blocks;
       ++rank_block) {
    const std::size_t rank_base = rank_block * n;
    const bool rank_blocked =
        config.expert_layout.policy == SparseExpertLayoutPolicy::kRankBlocked;
    const std::size_t groups = grouped ? packing.num_groups : 1;
    for (std::size_t group = 0; group < groups; ++group) {
      StripedMatrix matrix =
          grouped ? BuildPackedLaneRowToDense(config, rank_block, group)
                  : BuildLaneRowToDense(config, rank_block);
      std::size_t expected_nonzero = 0;
      const std::size_t group_lanes =
          grouped ? packing.GroupLaneCount(group) : 1;
      for (std::size_t lane_in_group = 0; lane_in_group < group_lanes;
           ++lane_in_group) {
        const std::size_t pack_lane =
            grouped ? packing.LogicalLane(group, lane_in_group) : 0;
        for (std::size_t dim_block = 0; dim_block < dim_blocks; ++dim_block) {
          const std::size_t source_base =
              Lane(config, dim_block, grouped ? lane_in_group : 0) * period;
          for (std::size_t dim = 0; dim < n; ++dim) {
            for (std::size_t rank = 0;
                 rank < n && rank_base + rank < config.top_t; ++rank) {
              const std::size_t output_dim =
                  pack_lane * config.dims_per_ct + dim_block * n + dim;
              const std::size_t target_rank =
                  rank_blocked ? rank : rank_base + rank;
              const std::size_t target =
                  output_dim * config.expert_layout.rank_stride + target_rank;
              const std::size_t source = source_base + dim * n + rank;
              const int diagonal = static_cast<int>(
                  (source + config.num_slots - target) % config.num_slots);
              const auto found = matrix.find(diagonal);
              if (found == matrix.end() || found->second[target].real() != 1.0) {
                throw std::logic_error(
                    "CCMM Dispatch output adapter contract mismatch");
              }
              ++expected_nonzero;
            }
          }
        }
      }
      std::size_t actual_nonzero = 0;
      for (const auto& [diagonal, values] : matrix) {
        (void)diagonal;
        actual_nonzero += static_cast<std::size_t>(std::count_if(
            values.begin(), values.end(),
            [](const Complex& value) { return value.real() != 0.0; }));
      }
      if (actual_nonzero != expected_nonzero) {
        throw std::logic_error(
            "CCMM Dispatch output adapter has unexpected mappings");
      }
    }
  }
}

class CCMMDispatch::Impl {
 public:
  using Transform = UnscaledLinearTransform<Word>;
  using JiangOperands = jiang::JiangColumnPackingEngine<Word>::OperandSet;

  Impl(std::shared_ptr<BootContext<Word>> context,
       UserInterface<Word>& interface, DispatchConfig config,
       DispatchDebugHandler debug_handler, bool profile_stages,
       bool independent_jkls)
      : context(std::move(context)),
        interface(interface),
        config(std::move(config)),
        debug_handler(std::move(debug_handler)),
        profile_stages(profile_stages),
        independent_jkls(independent_jkls) {
    this->config.Validate();
  }

  void Prepare(const std::vector<Ct>& rank_masks) {
    ValidateMasks(*context, config, rank_masks);
    mask_level = utils::Level(*context, rank_masks.front());
    const double input_rescale_prime =
        context->param_.GetRescalePrimeProd(mask_level);
    const double token_stage_scale = std::sqrt(input_rescale_prime);
    token_stage0 = std::make_unique<Transform>(
        context, BuildTokenToLaneRow(config), mask_level, token_stage_scale);
    token_stage1 = std::make_unique<Transform>(
        context, BuildLaneRowToSigma(config), mask_level, token_stage_scale);
    const double mask_stage_scale = std::sqrt(input_rescale_prime);
    mask_spread_transforms.clear();
    for (std::size_t mask_ct = 0; mask_ct < config.num_mask_cts; ++mask_ct) {
      mask_spread_transforms.push_back(std::make_unique<Transform>(
          context, BuildMaskToLaneRow(config, mask_ct), mask_level,
          mask_stage_scale));
    }
    mask_tau_transform = std::make_unique<Transform>(
        context, BuildLaneRowToTau(config), mask_level, mask_stage_scale);

    core = std::make_unique<jiang::JiangColumnPackingEngine<Word>>(
        context, config.block_size, config.num_slots, mask_level - 1);

    const int core_output_level = mask_level - 3;
    const double output_stage_scale =
        std::sqrt(context->param_.GetRescalePrimeProd(core_output_level));
    output_stage0.clear();
    output_stage1.clear();
    output_packing = PlanGroupedLanes(
        config.TokenCiphertextsPerDimensionShard(), config.num_c_blocks,
        "CCMM dispatch output");
    grouped_output = !independent_jkls &&
                     config.TokenCiphertextsPerDimensionShard() >= 4 &&
                     output_packing.lanes_per_group > 1;
    if (grouped_output) {
      for (std::size_t lane_in_group = 0;
           lane_in_group < output_packing.lanes_per_group;
           ++lane_in_group) {
        output_stage0.push_back(std::make_unique<Transform>(
            context, BuildColpackToPackedLaneRow(config, lane_in_group),
            core_output_level, output_stage_scale));
      }
      for (std::size_t rank_block = 0;
           rank_block < config.num_r_blocks; ++rank_block) {
        for (std::size_t pack_group = 0;
             pack_group < output_packing.num_groups; ++pack_group) {
          output_stage1.push_back(std::make_unique<Transform>(
              context,
              BuildPackedLaneRowToDense(config, rank_block, pack_group),
              core_output_level, output_stage_scale));
        }
      }
    } else {
      output_stage0.push_back(
          std::make_unique<Transform>(context, BuildColpackToLaneRow(config),
                                      core_output_level, output_stage_scale));
      for (std::size_t rank_block = 0;
           rank_block < config.num_r_blocks; ++rank_block) {
        output_stage1.push_back(std::make_unique<Transform>(
            context, BuildLaneRowToDense(config, rank_block),
            core_output_level, output_stage_scale));
      }
    }
    std::cout << "[CCMM OutputPacking] token_lanes="
              << output_packing.logical_lanes
              << " cblock_lanes=" << output_packing.physical_lanes
              << " lanes_per_group=" << output_packing.lanes_per_group
              << " groups=" << output_packing.num_groups
              << " grouped=" << (grouped_output ? "true" : "false")
              << std::endl;

    EvkRequest request;
    token_stage0->AddRequiredRotations(request);
    token_stage1->AddRequiredRotations(request);
    for (const auto& transform : mask_spread_transforms) {
      transform->AddRequiredRotations(request);
    }
    mask_tau_transform->AddRequiredRotations(request);
    core->AddRequiredRotations(request);
    for (const auto& transform : output_stage0) {
      transform->AddRequiredRotations(request);
    }
    for (const auto& transform : output_stage1) {
      transform->AddRequiredRotations(request);
    }
    const std::size_t period = config.block_size * config.block_size;
    if (config.num_experts > 1) {
      request.AddRequest(static_cast<int>(period), mask_level);
    }
    for (std::size_t c_block = 1; c_block < config.num_c_blocks; ++c_block) {
      request.AddRequest(static_cast<int>(c_block * period), core_output_level);
    }
    if (!grouped_output) {
      for (std::size_t lane = 1;
           lane < config.TokenCiphertextsPerDimensionShard();
           ++lane) {
        request.AddRequest(
            NormalizeRotation(config.num_slots,
                              -static_cast<long long>(
                                  lane * config.dims_per_ct *
                                  config.expert_layout.rank_stride)),
            core_output_level - 1);
      }
    }
    std::vector<std::size_t> level_counts(
        static_cast<std::size_t>(mask_level + 1), 0);
    for (const auto& [rotation, level] : request) {
      (void)rotation;
      ++level_counts.at(static_cast<std::size_t>(level));
    }
    std::cout << "[CCMM KeyRequest] unique_rotations=" << request.size();
    for (int level = mask_level; level >= 0; --level) {
      const std::size_t count =
          level_counts.at(static_cast<std::size_t>(level));
      if (count != 0) std::cout << " L" << level << '=' << count;
    }
    std::cout << std::endl;
    interface.PrepareRotationKey(request);
    prepared = true;
  }

  Ct RotateOrCopy(const Ct& input, int rotation) const {
    Ct result;
    if (rotation == 0) {
      context->Copy(result, input);
    } else {
      context->HRot(result, input, interface.GetRotationKey(rotation),
                    rotation);
    }
    return result;
  }

  Ct FusedAdapter(const Transform& stage0, const Transform& stage1,
                  const Ct& input) const {
    Ct intermediate;
    stage0.Evaluate(context, intermediate, input, interface.GetEvkMap());
    return FinishSharedAdapter(stage1, intermediate, input.GetScale());
  }

  Ct FinishSharedAdapter(const Transform& transform, const Ct& input,
                         double output_scale) const {
    Ct unscaled;
    transform.Evaluate(context, unscaled, input, interface.GetEvkMap());
    Ct result;
    context->Rescale(result, unscaled);
    result.SetScale(output_scale);
    return result;
  }

  std::vector<Ct> Evaluate(const std::vector<Ct>& rank_masks,
                           const std::vector<Ct>& token_cts) const {
    if (!prepared) throw std::logic_error("CCMMDispatch is not prepared");
    ValidateMasks(*context, config, rank_masks, mask_level);
    if (token_cts.size() != config.num_token_cts) {
      throw std::invalid_argument(
          "CCMMDispatch token ciphertext count mismatch");
    }
    for (const auto& token : token_cts) {
      if (utils::Level(*context, token) != mask_level) {
        throw std::invalid_argument(
            "CCMMDispatch token inputs must be LevelDown to rank-mask level");
      }
    }

    std::vector<JiangOperands> token_lhs_operands;
    token_lhs_operands.reserve(token_cts.size());
    double token_seconds = 0.0;
    double shared_tau_seconds = 0.0;
    double rolling_seconds = 0.0;
    double mask_adapter_seconds = 0.0;
    double mask_rhs_seconds = 0.0;
    double jiang_seconds = 0.0;
    double reduction_seconds = 0.0;
    double output_stage0_seconds = 0.0;
    double output_stage1_seconds = 0.0;
    std::size_t jiang_evaluate_calls = 0;
    std::size_t output_stage0_calls = 0;
    std::size_t output_stage1_calls = 0;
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
    auto prepare_token = [&](std::size_t token_ct) {
      try {
        Ct prepared =
            FusedAdapter(*token_stage0, *token_stage1, token_cts[token_ct]);
        if (debug_handler && token_ct == 0) {
          debug_handler("DispatchCCMM:prepared_sigma_token_ct0", prepared);
        }
        return core->ComputeLhsOperands(context, prepared, interface.GetEvkMap());
      } catch (const std::exception& error) {
        throw std::runtime_error("CCMM token adapter failed for ciphertext " +
                                 std::to_string(token_ct) + ": " +
                                 error.what());
      }
    };
    // Tau acts independently inside every Jiang period, so it commutes with
    // expert alignment and the later copy from packed mask cubes to lanes.
    std::vector<Ct> tau_masks;
    if (!independent_jkls) {
      measure(token_seconds, [&] {
        for (std::size_t token_ct = 0; token_ct < token_cts.size(); ++token_ct) {
          token_lhs_operands.push_back(prepare_token(token_ct));
        }
      });
      measure(shared_tau_seconds, [&] {
        tau_masks.resize(rank_masks.size());
        for (std::size_t index = 0; index < rank_masks.size(); ++index) {
          mask_tau_transform->Evaluate(context, tau_masks[index],
                                       rank_masks[index], interface.GetEvkMap());
        }
      });
    }
    const auto& masks_to_align = independent_jkls ? rank_masks : tau_masks;
    std::vector<Ct> outputs(config.num_experts *
                            config.expert_layout.ciphertexts_per_expert);
    std::vector<std::uint8_t> output_initialized(outputs.size(), 0);
    const std::size_t period = config.block_size * config.block_size;
    std::vector<Ct> rolling_tau_masks;
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      // Keep the original library's rolling expert alignment: one reusable
      // period rotation instead of a distinct expert*period key and rotation.
      measure(rolling_seconds, [&] {
        if (expert == 1) {
          rolling_tau_masks.resize(masks_to_align.size());
          for (std::size_t index = 0; index < masks_to_align.size(); ++index) {
            rolling_tau_masks[index] =
                RotateOrCopy(masks_to_align[index], static_cast<int>(period));
          }
        } else if (expert > 1) {
          for (auto& mask : rolling_tau_masks) {
            mask = RotateOrCopy(mask, static_cast<int>(period));
          }
        }
      });
      const auto& current_masks =
          expert == 0 ? masks_to_align : rolling_tau_masks;
      for (std::size_t rank_block = 0;
           rank_block < config.num_r_blocks; ++rank_block) {
        auto prepare_mask = [&] {
          Ct prepared_mask;
          std::uint8_t mask_initialized = 0;
          measure(mask_adapter_seconds, [&] {
            for (std::size_t mask_ct = 0; mask_ct < config.num_mask_cts;
                 ++mask_ct) {
              const auto& input =
                  current_masks[mask_ct * config.num_r_blocks + rank_block];
              Ct part;
              try {
                if (independent_jkls) {
                  part = FusedAdapter(*mask_spread_transforms[mask_ct],
                                      *mask_tau_transform, input);
                } else {
                  part = FinishSharedAdapter(*mask_spread_transforms[mask_ct],
                                             input,
                                             rank_masks.front().GetScale());
                }
              } catch (const std::exception& error) {
                throw std::runtime_error(
                    "CCMM mask adapter failed for expert " +
                    std::to_string(expert) + ", rank block " +
                    std::to_string(rank_block) + ", mask ciphertext " +
                    std::to_string(mask_ct) + ": " + error.what());
              }
              utils::CkksOps(context, interface)
                  .Accumulate(prepared_mask, mask_initialized, std::move(part));
            }
          });
          if (debug_handler && expert == 0 && rank_block == 0) {
            debug_handler("DispatchCCMM:prepared_tau_mask_e0_r0", prepared_mask);
          }
          JiangOperands operands;
          measure(mask_rhs_seconds, [&] {
            operands = core->ComputeRhsOperands(
                context, prepared_mask, interface.GetEvkMap());
          });
          return operands;
        };
        JiangOperands mask_rhs_operands;
        if (!independent_jkls) {
          mask_rhs_operands = prepare_mask();
        }

        std::vector<Ct> packed_intermediates(
            config.expert_layout.num_dimension_shards *
            output_packing.num_groups);
        std::vector<std::uint8_t> packed_initialized(
            packed_intermediates.size(), 0);
        for (std::size_t token_ct = 0; token_ct < config.num_token_cts;
             ++token_ct) {
          Ct product;
          JiangOperands token_operands;
          if (independent_jkls) {
            measure(token_seconds, [&] {
              token_operands = prepare_token(token_ct);
            });
            mask_rhs_operands = prepare_mask();
          }
          measure(jiang_seconds, [&] {
            core->EvaluatePrepared(context, product,
                                   independent_jkls ? token_operands
                                                    : token_lhs_operands[token_ct],
                                   mask_rhs_operands,
                                   interface.GetEvkMap());
            ++jiang_evaluate_calls;
          });

          Ct reduced;
          measure(reduction_seconds, [&] {
            context->Copy(reduced, product);
            for (std::size_t c_block = 1; c_block < config.num_c_blocks;
                 ++c_block) {
              Ct rotated =
                  RotateOrCopy(product, static_cast<int>(c_block * period));
              Ct sum;
              context->Add(sum, reduced, rotated);
              reduced = std::move(sum);
            }
          });
          const std::size_t pack_lane =
              token_ct % config.TokenCiphertextsPerDimensionShard();
          const std::size_t dimension_shard =
              token_ct / config.TokenCiphertextsPerDimensionShard();
          const std::size_t layout_rank_block =
              config.expert_layout.policy ==
                      SparseExpertLayoutPolicy::kRankBlocked
                  ? rank_block
                  : 0;
          const std::size_t expert_ct = config.expert_layout.CiphertextIndex(
              layout_rank_block, dimension_shard);
          const std::size_t output =
              expert * config.expert_layout.ciphertexts_per_expert + expert_ct;
          if (!grouped_output) {
            Ct lane_row;
            measure(output_stage0_seconds, [&] {
              output_stage0.front()->Evaluate(context, lane_row, reduced,
                                              interface.GetEvkMap());
              ++output_stage0_calls;
            });
            measure(output_stage1_seconds, [&] {
              Ct dense = FinishSharedAdapter(*output_stage1[rank_block],
                                             lane_row, reduced.GetScale());
              ++output_stage1_calls;
              if (pack_lane != 0) {
                dense = RotateOrCopy(
                    dense, NormalizeRotation(
                               config.num_slots,
                               -static_cast<long long>(pack_lane *
                                                       config.dims_per_ct *
                                                       config.expert_layout
                                                           .rank_stride)));
              }
              utils::CkksOps(context, interface)
                  .Accumulate(outputs[output], output_initialized[output],
                              std::move(dense));
            });
            continue;
          }

          const auto [pack_group, lane_in_group] =
              output_packing.Locate(pack_lane);
          const std::size_t intermediate =
              dimension_shard * output_packing.num_groups + pack_group;
          measure(output_stage0_seconds, [&] {
            Ct output_part;
            output_stage0[lane_in_group]->Evaluate(
                context, output_part, reduced, interface.GetEvkMap());
            ++output_stage0_calls;
            utils::CkksOps(context, interface)
                .Accumulate(packed_intermediates[intermediate],
                            packed_initialized[intermediate],
                            std::move(output_part));
          });
        }

        if (!grouped_output) continue;
        for (std::size_t dimension_shard = 0;
             dimension_shard < config.expert_layout.num_dimension_shards;
             ++dimension_shard) {
          bool dimension_shard_initialized = false;
          for (std::size_t pack_group = 0;
               pack_group < output_packing.num_groups; ++pack_group) {
            const std::size_t intermediate =
                dimension_shard * output_packing.num_groups + pack_group;
            if (!packed_initialized[intermediate]) continue;
            dimension_shard_initialized = true;
            const std::size_t transform_index =
                rank_block * output_packing.num_groups + pack_group;
            measure(output_stage1_seconds, [&] {
              Ct unscaled;
              output_stage1[transform_index]->Evaluate(
                  context, unscaled, packed_intermediates[intermediate],
                  interface.GetEvkMap());
              ++output_stage1_calls;
              Ct dense;
              context->Rescale(dense, unscaled);
              dense.SetScale(
                  packed_intermediates[intermediate].GetScale() /
                  output_stage0.front()->GetPlaintextScale());
              const std::size_t layout_rank_block =
                  config.expert_layout.policy ==
                          SparseExpertLayoutPolicy::kRankBlocked
                      ? rank_block
                      : 0;
              const std::size_t expert_ct =
                  config.expert_layout.CiphertextIndex(layout_rank_block,
                                                       dimension_shard);
              const std::size_t output =
                  expert * config.expert_layout.ciphertexts_per_expert +
                  expert_ct;
              utils::CkksOps(context, interface)
                  .Accumulate(outputs[output], output_initialized[output],
                              std::move(dense));
            });
          }
          if (!dimension_shard_initialized) {
            throw std::logic_error("CCMM output group was not initialized");
          }
        }
      }
    }
    if (profile_stages) {
      std::cout << std::fixed << std::setprecision(6)
                << "[Profile] dispatch_ccmm synchronized_diagnostic=true"
                << " token_adapter_lhs_s=" << token_seconds
                << " shared_mask_tau_s=" << shared_tau_seconds
                << " rolling_mask_s=" << rolling_seconds
                << " mask_adapter_s=" << mask_adapter_seconds
                << " mask_rhs_s=" << mask_rhs_seconds
                << " jiang_evaluate_s=" << jiang_seconds
                << " jiang_evaluate_calls=" << jiang_evaluate_calls
                << " cblock_reduction_s=" << reduction_seconds
                << " output_stage0_s=" << output_stage0_seconds
                << " output_stage0_calls=" << output_stage0_calls
                << " output_stage1_s=" << output_stage1_seconds
                << " output_stage1_calls=" << output_stage1_calls
                << std::endl;
    }
    if (debug_handler && !outputs.empty()) {
      debug_handler("DispatchCCMM:dense_output_e0_ct0", outputs.front());
    }
    return outputs;
  }

  std::shared_ptr<BootContext<Word>> context;
  UserInterface<Word>& interface;
  DispatchConfig config;
  DispatchDebugHandler debug_handler;
  bool profile_stages = false;
  bool independent_jkls = false;
  std::unique_ptr<Transform> token_stage0;
  std::unique_ptr<Transform> token_stage1;
  std::vector<std::unique_ptr<Transform>> mask_spread_transforms;
  std::unique_ptr<Transform> mask_tau_transform;
  std::unique_ptr<jiang::JiangColumnPackingEngine<Word>> core;
  std::vector<std::unique_ptr<Transform>> output_stage0;
  std::vector<std::unique_ptr<Transform>> output_stage1;
  GroupedLanePlan output_packing;
  int mask_level = -1;
  bool grouped_output = false;
  bool prepared = false;
};

CCMMDispatch::CCMMDispatch(std::shared_ptr<BootContext<Word>> context,
                           UserInterface<Word>& interface,
                           DispatchConfig config,
                           DispatchDebugHandler debug_handler,
                           bool profile_stages, bool independent_jkls)
    : impl_(std::make_unique<Impl>(std::move(context), interface,
                                   std::move(config),
                                   std::move(debug_handler), profile_stages,
                                   independent_jkls)) {}

CCMMDispatch::~CCMMDispatch() = default;

void CCMMDispatch::Prepare(const std::vector<Ct>& rank_masks) {
  impl_->Prepare(rank_masks);
}

std::vector<CCMMDispatch::Ct> CCMMDispatch::Evaluate(
    const std::vector<Ct>& rank_masks,
    const std::vector<Ct>& interleaved_token_cts) const {
  return impl_->Evaluate(rank_masks, interleaved_token_cts);
}

int CCMMDispatch::InputMaskLevel() const { return impl_->mask_level; }
int CCMMDispatch::PreparedOperandLevel() const { return impl_->mask_level - 1; }
int CCMMDispatch::CoreOutputLevel() const { return impl_->mask_level - 3; }
int CCMMDispatch::OutputLevel() const { return impl_->mask_level - 4; }

}  // namespace cheddar::moe
