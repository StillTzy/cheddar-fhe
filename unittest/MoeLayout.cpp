#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "common/layout.h"

namespace {

using cheddar::moe::ComputeCapacity;
using cheddar::moe::MoePaddingPolicy;
using cheddar::moe::ParseCapacityFactor;
using cheddar::moe::PlanBitonicRoutingLayout;
using cheddar::moe::PlanMoeLayout;
using cheddar::moe::PlanRankingIndependentRoutingLayout;

TEST(MoeCapacity, ParsesEquivalentIntegerDecimalAndRationalFactors) {
  const auto integer = ParseCapacityFactor("2");
  EXPECT_EQ(integer.numerator, 2U);
  EXPECT_EQ(integer.denominator, 1U);

  const auto decimal = ParseCapacityFactor("1.5");
  const auto rational = ParseCapacityFactor("3/2");
  EXPECT_EQ(decimal.numerator, 3U);
  EXPECT_EQ(decimal.denominator, 2U);
  EXPECT_EQ(decimal.numerator, rational.numerator);
  EXPECT_EQ(decimal.denominator, rational.denominator);

  const auto trailing_zeroes = ParseCapacityFactor("2.500");
  EXPECT_EQ(trailing_zeroes.numerator, 5U);
  EXPECT_EQ(trailing_zeroes.denominator, 2U);
}

TEST(MoeCapacity, ReportsExactFloorRemainderAndDivisor) {
  const auto raw_e60 = ComputeCapacity(4, 128, 60, {2, 1});
  EXPECT_EQ(raw_e60.quotient, 17U);
  EXPECT_EQ(raw_e60.remainder, 4U);
  EXPECT_EQ(raw_e60.divisor, 60U);

  const auto fractional = ComputeCapacity(6, 64, 64, {3, 2});
  EXPECT_EQ(fractional.quotient, 9U);
  EXPECT_EQ(fractional.remainder, 0U);
  EXPECT_EQ(fractional.divisor, 128U);
}

TEST(MoeCapacity, RejectsInvalidSyntaxAndOverflow) {
  EXPECT_THROW(ParseCapacityFactor("0"), std::invalid_argument);
  EXPECT_THROW(ParseCapacityFactor("1/0"), std::invalid_argument);
  EXPECT_THROW(ParseCapacityFactor("1."), std::invalid_argument);
  EXPECT_THROW(ParseCapacityFactor(".5"), std::invalid_argument);
  EXPECT_THROW(ParseCapacityFactor("1.0/2"), std::invalid_argument);
  EXPECT_THROW(
      ComputeCapacity(std::numeric_limits<std::size_t>::max(), 2, 1, {1, 1}),
      std::overflow_error);
}

TEST(MoeLayout, QwenPadsExpertsBeforeDerivingCapacity) {
  const auto routing = PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = 60,
       .top_k = 4,
       .hidden_size = 2048,
       .capacity_factor = {2, 1}},
      MoePaddingPolicy::kRouting);
  EXPECT_EQ(routing.num_experts_model, 60U);
  EXPECT_EQ(routing.num_experts_layout, 64U);
  EXPECT_EQ(routing.top_k_model, 4U);
  EXPECT_EQ(routing.top_k_layout, 4U);
  EXPECT_EQ(routing.top_t_model, 16U);
  EXPECT_EQ(routing.top_t_layout, 16U);
  EXPECT_EQ(routing.capacity_remainder, 0U);
  EXPECT_EQ(routing.capacity_divisor, 64U);

  const auto downstream = PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = 60,
       .top_k = 4,
       .hidden_size = 2048,
       .capacity_factor = {2, 1}},
      MoePaddingPolicy::kDispatchCombine);
  EXPECT_EQ(downstream.num_experts_layout, 64U);
  EXPECT_EQ(downstream.top_t_model, 16U);
  EXPECT_EQ(downstream.top_t_layout, 16U);
  EXPECT_TRUE(downstream.padded_experts);
  EXPECT_FALSE(downstream.padded_ranks);
}

TEST(MoeLayout, MainModelGoldenShapes) {
  const auto deepseek = PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = 64,
       .top_k = 6,
       .hidden_size = 2048,
       .capacity_factor = {2, 1}},
      MoePaddingPolicy::kDispatchCombine);
  EXPECT_EQ(deepseek.top_k_model, 6U);
  EXPECT_EQ(deepseek.top_k_layout, 8U);
  EXPECT_EQ(deepseek.top_t_model, 24U);
  EXPECT_EQ(deepseek.top_t_layout, 32U);

  const auto granite = PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = 32,
       .top_k = 8,
       .hidden_size = 1024,
       .capacity_factor = {2, 1}},
      MoePaddingPolicy::kDispatchCombine);
  EXPECT_EQ(granite.num_experts_layout, 32U);
  EXPECT_EQ(granite.top_t_model, 64U);
  EXPECT_EQ(granite.top_t_layout, 64U);

  const auto gpt = PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = 8,
       .top_k = 1,
       .hidden_size = 768,
       .capacity_factor = {2, 1}},
      MoePaddingPolicy::kDispatchCombine);
  EXPECT_EQ(gpt.top_t_model, 32U);
  EXPECT_EQ(gpt.hidden_size_model, 768U);
  EXPECT_EQ(gpt.hidden_size_layout, 768U);
}

TEST(MoeRoutingBaselineLayout,
     BitonicPreservesSemanticWidthsAndRoundsOnlyItsNetworks) {
  const auto qwen = PlanBitonicRoutingLayout(
      {.sequence_length = 128,
       .num_experts = 60,
       .top_k = 4,
       .capacity_factor = {2, 1}},
      32768);
  EXPECT_EQ(qwen.moe.num_experts_model, 60U);
  EXPECT_EQ(qwen.moe.num_experts_layout, 64U);
  EXPECT_EQ(qwen.moe.top_t_model, 16U);
  EXPECT_EQ(qwen.top_k_network, 4U);
  EXPECT_EQ(qwen.top_t_network, 16U);
  EXPECT_EQ(qwen.cube_slots, 8192U);
  EXPECT_EQ(qwen.ranks_per_ciphertext, 4U);
  EXPECT_EQ(qwen.num_rank_ciphertexts, 4U);

  const auto non_power_of_two_k = PlanBitonicRoutingLayout(
      {.sequence_length = 128,
       .num_experts = 64,
       .top_k = 6,
       .capacity_factor = {2, 1}},
      32768);
  EXPECT_EQ(non_power_of_two_k.moe.top_k_model, 6U);
  EXPECT_EQ(non_power_of_two_k.top_k_network, 8U);
  EXPECT_EQ(non_power_of_two_k.moe.top_t_model, 24U);
  EXPECT_EQ(non_power_of_two_k.top_t_network, 32U);
}

TEST(MoeRoutingBaselineLayout,
     RankingIndependentMatchesSquareFootprintsAndRealRejections) {
  const auto qwen = PlanRankingIndependentRoutingLayout(
      {.sequence_length = 128,
       .num_experts = 60,
       .top_k = 4,
       .capacity_factor = {2, 1}},
      32768);
  EXPECT_EQ(qwen.moe.num_experts_model, 60U);
  EXPECT_EQ(qwen.moe.num_experts_layout, 64U);
  EXPECT_EQ(qwen.moe.top_t_model, 16U);
  EXPECT_EQ(qwen.stage1_tokens_per_ciphertext, 8U);
  EXPECT_EQ(qwen.num_stage1_ciphertexts, 16U);
  EXPECT_EQ(qwen.stage2_experts_per_ciphertext, 2U);
  EXPECT_EQ(qwen.num_stage2_ciphertexts, 32U);

  const auto non_power_of_two_k = PlanRankingIndependentRoutingLayout(
      {.sequence_length = 64,
       .num_experts = 64,
       .top_k = 6,
       .capacity_factor = {3, 2}},
      32768);
  EXPECT_EQ(non_power_of_two_k.moe.top_t_model, 9U);

  EXPECT_THROW(
      PlanRankingIndependentRoutingLayout(
          {.sequence_length = 256,
           .num_experts = 64,
           .top_k = 4,
           .capacity_factor = {2, 1}},
          32768),
      std::invalid_argument);
}

}  // namespace
