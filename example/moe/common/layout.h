#pragma once

#include <cstddef>
#include <string>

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
