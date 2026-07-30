#include <gtest/gtest.h>

#include "dispatch/dispatch.h"
#include "extension/jiang/JiangColumnPacking.h"

namespace {

using cheddar::moe::DispatchConfig;

DispatchConfig MakeConfig(std::size_t experts) {
  DispatchConfig config;
  config.num_experts = experts;
  config.top_k = experts == 64 ? 4 : 2;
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
      const std::size_t slot =
          (block % config.mask_blocks_per_ct) * config.CubeSlots() +
          expert * config.block_size * config.block_size +
          rank * config.block_size +
          static_cast<std::size_t>(token) % config.block_size;
      EXPECT_DOUBLE_EQ(masks[block / config.mask_blocks_per_ct][slot].real(),
                       1.0);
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

TEST(DispatchLayout, StructuredRotAccOffsetsPreservePackedCubeIsolation) {
  for (const std::size_t experts : {8U, 64U}) {
    const auto config = MakeConfig(experts);
    const std::size_t period = config.block_size * config.block_size;
    for (std::size_t local = 0; local < config.mask_blocks_per_ct; ++local) {
      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        for (std::size_t rank = 0; rank < config.top_t; ++rank) {
          const std::size_t baby = rank * config.block_size;
          const std::size_t giant = expert * period;
          const std::size_t combined =
              local * config.CubeSlots() + expert * period + baby;
          EXPECT_EQ(
              (local * config.CubeSlots() + baby + giant) % config.num_slots,
              combined % config.num_slots);
          EXPECT_GE(config.CubeSlots() - baby - giant, config.block_size);
        }
      }
    }
  }
}

TEST(DispatchLayout, StructuredNaiveOffsetsPreserveExtractWindow) {
  for (const std::size_t experts : {8U, 64U}) {
    const auto config = MakeConfig(experts);
    const std::size_t period = config.block_size * config.block_size;
    const std::size_t tokens_per_ct = config.num_slots / config.hidden_size;
    const std::size_t token_cts_per_block = config.block_size / tokens_per_ct;
    const std::size_t extract_max_source =
        (tokens_per_ct - 1) * config.block_size;
    for (std::size_t local = 0; local < config.mask_blocks_per_ct; ++local) {
      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        for (std::size_t sub = 0; sub < token_cts_per_block; ++sub) {
          const std::size_t giant =
              expert * period + sub * tokens_per_ct * config.block_size;
          for (std::size_t rank = 0; rank < config.top_t; ++rank) {
            const std::size_t combined =
                local * config.CubeSlots() + giant + rank;
            EXPECT_EQ(
                (local * config.CubeSlots() + rank + giant) % config.num_slots,
                combined % config.num_slots);
            EXPECT_GT(config.CubeSlots() - giant - rank, extract_max_source);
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
