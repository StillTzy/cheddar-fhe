#pragma once

#include <cstddef>
#include <string>
#include <utility>

namespace cheddar::moe {

struct Rational {
  std::size_t numerator = 1;
  std::size_t denominator = 1;
};

struct CapacityResult {
  std::size_t quotient = 0;
  std::size_t remainder = 0;
  std::size_t divisor = 1;
};

Rational ParseCapacityFactor(const std::string& value);
std::string FormatRational(const Rational& value);

CapacityResult ComputeCapacity(std::size_t top_k,
                               std::size_t sequence_length,
                               std::size_t num_experts,
                               const Rational& capacity_factor);

std::size_t CeilDiv(std::size_t value, std::size_t divisor);
std::size_t CheckedMultiply(std::size_t left, std::size_t right,
                            const char* context);
bool IsPowerOfTwo(std::size_t value);
std::size_t NextPowerOfTwo(std::size_t value, const char* context);
std::size_t FloorPowerOfTwoSqrt(std::size_t numerator,
                                std::size_t denominator,
                                const char* context);

struct GroupedLanePlan {
  std::size_t logical_lanes = 0;
  std::size_t physical_lanes = 0;
  std::size_t lanes_per_group = 0;
  std::size_t num_groups = 0;

  std::pair<std::size_t, std::size_t> Locate(
      std::size_t logical_lane) const;
  std::size_t LogicalLane(std::size_t group,
                          std::size_t lane_in_group) const;
  std::size_t GroupLaneCount(std::size_t group) const;
};

GroupedLanePlan PlanGroupedLanes(std::size_t logical_lanes,
                                 std::size_t physical_lanes,
                                 const char* context);

enum class SparseExpertLayoutPolicy {
  kLegacyDimensionMajor,
  kRankBlocked,
  kAuto,
};

SparseExpertLayoutPolicy ParseSparseExpertLayoutPolicy(
    const std::string& value);
std::string FormatSparseExpertLayoutPolicy(
    SparseExpertLayoutPolicy policy);

struct SparseExpertLayoutPlan {
  SparseExpertLayoutPolicy requested_policy =
      SparseExpertLayoutPolicy::kAuto;
  SparseExpertLayoutPolicy policy =
      SparseExpertLayoutPolicy::kLegacyDimensionMajor;
  std::size_t num_slots = 0;
  std::size_t hidden_size = 0;
  std::size_t top_t = 0;
  std::size_t block_size = 0;
  std::size_t rank_stride = 0;
  std::size_t num_rank_blocks = 0;
  std::size_t dims_per_ciphertext = 0;
  std::size_t num_dimension_shards = 0;
  std::size_t ciphertexts_per_expert = 0;

  std::size_t CiphertextIndex(std::size_t rank_block,
                              std::size_t dimension_shard) const;
  std::size_t Slot(std::size_t local_dimension,
                   std::size_t local_rank) const;
  std::size_t ActiveRanks(std::size_t rank_block,
                          std::size_t semantic_top_t) const;
  std::pair<std::size_t, std::size_t> Locate(
      std::size_t dimension, std::size_t rank) const;
};

SparseExpertLayoutPlan PlanSparseExpertLayout(
    std::size_t num_slots, std::size_t hidden_size, std::size_t top_t,
    std::size_t block_size, SparseExpertLayoutPolicy policy);
bool SameSparseExpertLayout(const SparseExpertLayoutPlan& left,
                            const SparseExpertLayoutPlan& right);

enum class MoePaddingPolicy {
  kRouting,
  kDispatchCombine,
};

struct SemanticMoeShape {
  std::size_t sequence_length = 0;
  std::size_t num_experts = 0;
  std::size_t top_k = 0;
  std::size_t hidden_size = 0;
  Rational capacity_factor;
};

struct MoeLayoutPlan {
  std::size_t sequence_length_model = 0;
  std::size_t num_experts_model = 0;
  std::size_t top_k_model = 0;
  std::size_t top_t_model = 0;
  std::size_t hidden_size_model = 0;

  std::size_t sequence_length_layout = 0;
  std::size_t num_experts_layout = 0;
  std::size_t top_k_layout = 0;
  std::size_t top_t_layout = 0;
  std::size_t hidden_size_layout = 0;

  std::size_t capacity_remainder = 0;
  std::size_t capacity_divisor = 1;
  bool padded_experts = false;
  bool padded_ranks = false;
};

MoeLayoutPlan PlanMoeLayout(const SemanticMoeShape& shape,
                            MoePaddingPolicy policy);

struct BitonicRoutingLayoutPlan {
  MoeLayoutPlan moe;
  std::size_t top_k_network = 0;
  std::size_t top_t_network = 0;
  std::size_t cube_slots = 0;
  std::size_t cubes_per_ciphertext = 0;
  std::size_t ranks_per_ciphertext = 0;
  std::size_t num_rank_ciphertexts = 0;
};

BitonicRoutingLayoutPlan PlanBitonicRoutingLayout(
    const SemanticMoeShape& shape, std::size_t num_slots);

struct RankingIndependentRoutingLayoutPlan {
  MoeLayoutPlan moe;
  std::size_t stage1_tokens_per_ciphertext = 0;
  std::size_t stage2_experts_per_ciphertext = 0;
  std::size_t num_stage1_ciphertexts = 0;
  std::size_t num_stage2_ciphertexts = 0;
};

RankingIndependentRoutingLayoutPlan PlanRankingIndependentRoutingLayout(
    const SemanticMoeShape& shape, std::size_t num_slots);

}  // namespace cheddar::moe
