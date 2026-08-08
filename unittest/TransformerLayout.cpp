#include <gtest/gtest.h>

#include "common/config.h"

namespace {
using cheddar::transform::PlanTransformerLayout;
using cheddar::transform::TransformerShape;

TEST(TransformerLayout, CanonicalProfiles) {
  const auto small = PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("small"));
  EXPECT_EQ(small.d_head, 8);
  EXPECT_EQ(small.slots, 4096);
  EXPECT_EQ(small.cols_per_ct, 512);
  EXPECT_EQ(small.hidden_cts, 1);
  EXPECT_EQ(small.score_cts, 1);
  EXPECT_EQ(small.ffn_cts, 1);

  const auto moe = PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("moe2048"));
  EXPECT_EQ(moe.d_head, 128);
  EXPECT_EQ(moe.cols_per_ct, 256);
  EXPECT_EQ(moe.hidden_cts, 8);
  EXPECT_EQ(moe.heads_per_hidden_ct, 2);
  EXPECT_EQ(moe.heads_per_score_ct, 2);
  EXPECT_EQ(moe.score_cts, 8);

  const auto llama = PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("llama3"));
  EXPECT_EQ(llama.hidden_cts, 16);
  EXPECT_EQ(llama.score_cts, 16);
  EXPECT_EQ(llama.ffn_cts, 56);
}

TEST(TransformerLayout, PcmmTail) {
  const auto layout = PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("moe2048"));
  EXPECT_EQ(layout.HiddenCiphertextsFor(513), 3);
  EXPECT_EQ(layout.ActiveHiddenColumns(0, 513), 256);
  EXPECT_EQ(layout.ActiveHiddenColumns(1, 513), 256);
  EXPECT_EQ(layout.ActiveHiddenColumns(2, 513), 1);
}

TEST(TransformerLayout, RejectsInvalidContracts) {
  EXPECT_THROW(PlanTransformerLayout({"bad", 8, 30, 4, 12, 0, 2}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 8, 20, 4, 12, 0, 1}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 7, 32, 4, 12, 0, 1}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 128, 256, 2, 13, 0, 128}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 64, 576, 6, 14, 0, 32}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 128, 2048, 16, 15, 0, 0}),
               std::invalid_argument);
  EXPECT_THROW(PlanTransformerLayout({"bad", 128, 2048, 16, 15, 0, 48}),
               std::invalid_argument);
}

TEST(TransformerLayout, AcceptsLegalCcmmDivisors) {
  for (const std::size_t block_k : {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U}) {
    TransformerShape shape =
        cheddar::transform::CanonicalProfile("moe2048");
    shape.block_k = block_k;
    EXPECT_NO_THROW(PlanTransformerLayout(shape));
  }
}
}  // namespace
