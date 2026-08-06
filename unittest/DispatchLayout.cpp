#include <gtest/gtest.h>

#include "common/layout.h"
#include "dispatch/dispatch.h"
#include "extension/jiang/JiangColumnPacking.h"

namespace {

using cheddar::moe::DispatchConfig;

DispatchConfig MakeConfig(std::size_t experts, std::size_t top_k = 0,
                          std::size_t hidden_size = 2048) {
  if (top_k == 0) top_k = experts == 64 ? 4 : 2;
  const auto plan = cheddar::moe::PlanMoeLayout(
      {.sequence_length = 128,
       .num_experts = experts,
       .top_k = top_k,
       .hidden_size = hidden_size,
       .capacity_factor = {2, 1}},
      cheddar::moe::MoePaddingPolicy::kDispatchCombine);
  DispatchConfig config;
  config.num_experts_model = plan.num_experts_model;
  config.top_k_model = plan.top_k_model;
  config.top_t_model = plan.top_t_model;
  config.hidden_size_model = plan.hidden_size_model;
  config.num_experts = plan.num_experts_layout;
  config.top_k = plan.top_k_layout;
  config.top_t_override = plan.top_t_layout;
  config.hidden_size = plan.hidden_size_layout;
  config.Init();
  return config;
}

TEST(DispatchLayout, PackedRankMasksE8) {
  const auto config = MakeConfig(8);
  const auto assignment = cheddar::moe::MakeSyntheticAssignment(config);
  const auto masks = cheddar::moe::PackRankMasks(config, assignment);
  EXPECT_EQ(masks.size(), 2U);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      if (token < 0) continue;
      const std::size_t block =
          static_cast<std::size_t>(token) / config.block_size;
      const std::size_t rank_block = rank / config.block_size;
      const std::size_t slot =
          (block % config.mask_blocks_per_ct) * config.CubeSlots() +
          expert * config.block_size * config.block_size +
          (rank % config.block_size) * config.block_size +
          static_cast<std::size_t>(token) % config.block_size;
      const std::size_t mask =
          (block / config.mask_blocks_per_ct) * config.num_r_blocks +
          rank_block;
      EXPECT_DOUBLE_EQ(masks[mask][slot].real(), 1.0);
    }
  }
}

TEST(DispatchLayout, PackedRankMasksE64ShareCiphertextBlocks) {
  const auto config = MakeConfig(64);
  const auto assignment = cheddar::moe::MakeSyntheticAssignment(config);
  const auto masks = cheddar::moe::PackRankMasks(config, assignment);
  EXPECT_EQ(masks.size(), 4U);
  EXPECT_EQ(config.mask_blocks_per_ct, 2U);
  for (std::size_t block = 0; block < config.num_c_blocks; ++block) {
    const std::size_t ct = block / config.mask_blocks_per_ct;
    const std::size_t local = block % config.mask_blocks_per_ct;
    EXPECT_EQ(masks[ct].size(), config.num_slots);
    EXPECT_LT(local * config.CubeSlots(), config.num_slots);
  }
}

TEST(DispatchLayout, GraniteUsesTwoRankBlocksInCanonicalOrder) {
  const auto config = MakeConfig(32, 8, 1024);
  ASSERT_EQ(config.top_t_model, 64U);
  ASSERT_EQ(config.top_t, 64U);
  ASSERT_EQ(config.block_size, 32U);
  ASSERT_EQ(config.num_r_blocks, 2U);
  const auto assignment = cheddar::moe::MakeSyntheticAssignment(config);
  const auto masks = cheddar::moe::PackRankMasks(config, assignment);
  ASSERT_EQ(masks.size(), config.num_mask_cts * config.num_r_blocks);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token_value = assignment[expert][rank];
      if (token_value < 0) continue;
      const std::size_t token = static_cast<std::size_t>(token_value);
      const std::size_t token_block = token / config.block_size;
      const std::size_t mask_ct =
          token_block / config.mask_blocks_per_ct;
      const std::size_t rank_block = rank / config.block_size;
      const std::size_t slot =
          (token_block % config.mask_blocks_per_ct) * config.CubeSlots() +
          expert * config.block_size * config.block_size +
          (rank % config.block_size) * config.block_size +
          token % config.block_size;
      EXPECT_DOUBLE_EQ(
          masks[mask_ct * config.num_r_blocks + rank_block][slot].real(),
          1.0);
    }
  }
}

TEST(DispatchLayout, QwenPadsExpertsBeforeDerivingCapacity) {
  const auto config = MakeConfig(60, 4);
  ASSERT_EQ(config.num_experts_model, 60U);
  ASSERT_EQ(config.num_experts, 64U);
  ASSERT_EQ(config.top_t_model, 16U);
  ASSERT_EQ(config.top_t, 16U);
  ASSERT_EQ(config.num_r_blocks, 1U);
  const auto assignment = cheddar::moe::MakeSyntheticAssignment(config);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      if (expert >= config.num_experts_model || rank >= config.top_t_model) {
        EXPECT_EQ(assignment[expert][rank], -1);
      }
    }
  }
  const auto masks = cheddar::moe::PackRankMasks(config, assignment);
  std::size_t nonzero = 0;
  for (const auto& mask : masks) {
    for (const auto value : mask) nonzero += std::abs(value) > 1e-12;
  }
  std::size_t assigned = 0;
  for (const auto& expert : assignment) {
    for (const int token : expert) assigned += token >= 0;
  }
  EXPECT_EQ(nonzero, assigned);
}

TEST(DispatchLayout, SequentialD768UsesZeroPaddedHiddenStride) {
  const auto config = MakeConfig(8, 1, 768);
  ASSERT_EQ(config.hidden_size, 768U);
  ASSERT_EQ(config.SequentialHiddenStride(), 1024U);
  ASSERT_EQ(config.SequentialTokensPerCiphertext(), 32U);
  ASSERT_EQ(config.NumSequentialTokenCiphertexts(), 4U);

  cheddar::moe::Embeddings embeddings(
      config.sequence_length, std::vector<double>(config.hidden_size, 0.0));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
      embeddings[token][dim] =
          static_cast<double>(token * config.hidden_size + dim + 1);
    }
  }
  const auto packed = cheddar::moe::PackSequentialTokens(config, embeddings);
  ASSERT_EQ(packed.size(), config.NumSequentialTokenCiphertexts());
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    const std::size_t ct = token / config.SequentialTokensPerCiphertext();
    const std::size_t base =
        (token % config.SequentialTokensPerCiphertext()) *
        config.SequentialHiddenStride();
    EXPECT_DOUBLE_EQ(packed[ct][base].real(), embeddings[token].front());
    EXPECT_DOUBLE_EQ(packed[ct][base + config.hidden_size - 1].real(),
                     embeddings[token].back());
    for (std::size_t dim = config.hidden_size;
         dim < config.SequentialHiddenStride(); ++dim) {
      EXPECT_EQ(packed[ct][base + dim], cheddar::Complex(0.0, 0.0));
    }
  }
}

TEST(DispatchLayout, StructuredRotAccOffsetsPreservePackedCubeIsolation) {
  for (const auto [experts, top_k] :
       {std::pair{8U, 2U}, std::pair{32U, 8U}, std::pair{64U, 4U}}) {
    const auto config = MakeConfig(experts, top_k);
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t local = 0; local < config.mask_blocks_per_ct; ++local) {
      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        for (std::size_t rank = 0; rank < config.top_t; ++rank) {
          const std::size_t rank_block = rank / config.block_size;
          const std::size_t local_rank = rank % config.block_size;
          const std::size_t baby = local_rank * config.block_size;
          const std::size_t giant = expert * period;
          const std::size_t combined =
              local * config.CubeSlots() + expert * period + baby;
          EXPECT_EQ(
              (local * config.CubeSlots() + baby + giant) % config.num_slots,
              combined % config.num_slots);
          EXPECT_GE(config.CubeSlots() - baby - giant, config.block_size);
          EXPECT_LT(rank_block, config.num_r_blocks);
        }
      }
    }
  }
}

TEST(DispatchLayout, StructuredNaiveOffsetsPreserveExtractWindow) {
  for (const auto [experts, top_k] :
       {std::pair{8U, 2U}, std::pair{32U, 8U}, std::pair{64U, 4U}}) {
    const auto config = MakeConfig(experts, top_k);
    const std::size_t period = config.block_size * config.block_size;
    const std::size_t tokens_per_ct =
        config.SequentialTokensPerCiphertext();
    const std::size_t token_cts_per_block = config.block_size / tokens_per_ct;
    const std::size_t extract_max_source =
        (tokens_per_ct - 1) * config.block_size;
    for (std::size_t local = 0; local < config.mask_blocks_per_ct; ++local) {
      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        for (std::size_t sub = 0; sub < token_cts_per_block; ++sub) {
          const std::size_t giant =
              expert * period + sub * tokens_per_ct * config.block_size;
          for (std::size_t rank = 0; rank < config.top_t; ++rank) {
            const std::size_t rank_block = rank / config.block_size;
            const std::size_t local_rank = rank % config.block_size;
            const std::size_t combined =
                local * config.CubeSlots() + giant + local_rank;
            EXPECT_EQ(
                (local * config.CubeSlots() + local_rank + giant) %
                    config.num_slots,
                combined % config.num_slots);
            EXPECT_GT(config.CubeSlots() - giant - local_rank,
                      extract_max_source);
            EXPECT_LT(rank_block, config.num_r_blocks);
          }
        }
      }
    }
  }
}

TEST(JiangColumnPacking, SquareSlotMapAndPeriodLanes) {
  EXPECT_EQ(cheddar::jiang::ColumnPackedSlot(0, 0, 16), 0U);
  EXPECT_EQ(cheddar::jiang::ColumnPackedSlot(3, 5, 16), 83U);
  EXPECT_EQ(cheddar::jiang::ColumnPackedSlot(15, 15, 16), 255U);
  EXPECT_THROW(cheddar::jiang::ColumnPackedSlot(16, 0, 16), std::out_of_range);
}

}  // namespace
