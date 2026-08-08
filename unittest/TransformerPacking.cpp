#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "common/packing.h"

namespace {

TEST(TransformerPacking, HiddenRoundTripAndTail) {
  const auto layout = cheddar::transform::PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("moe2048"));
  constexpr std::size_t columns = 513;
  std::vector<double> input(layout.shape.sequence_length * columns);
  std::iota(input.begin(), input.end(), 1.0);
  const auto packed = cheddar::transform::PackHidden(layout, input, columns);
  EXPECT_EQ(packed.size(), 3);
  EXPECT_EQ(cheddar::transform::UnpackHidden(layout, packed, columns), input);
  for (std::size_t slot = layout.shape.sequence_length;
       slot < layout.slots; ++slot) {
    EXPECT_EQ(packed.back()[slot], 0.0);
  }
}

TEST(TransformerPacking, ScoreOrderAndInactivePeriods) {
  const auto layout = cheddar::transform::PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("small"));
  const std::size_t count = layout.shape.num_heads *
                            layout.shape.sequence_length *
                            layout.shape.sequence_length;
  std::vector<double> scores(count);
  std::iota(scores.begin(), scores.end(), 0.0);
  const auto packed = cheddar::transform::PackScores(layout, scores);
  EXPECT_EQ(cheddar::transform::UnpackScores(layout, packed), scores);
  const std::size_t active = layout.shape.num_heads *
                             layout.shape.sequence_length *
                             layout.shape.sequence_length;
  EXPECT_TRUE(std::all_of(packed[0].begin() + active, packed[0].end(),
                          [](double value) { return value == 0.0; }));
}

TEST(TransformerPacking, PcmmNonDivisibleOutput) {
  const std::size_t rows = 3;
  const std::size_t input_dim = 5;
  const std::size_t output_dim = 7;
  std::vector<double> input(rows * input_dim);
  std::vector<double> weights(input_dim * output_dim);
  std::iota(input.begin(), input.end(), -2.0);
  std::fill(weights.begin(), weights.end(), 1.0);
  const auto output = cheddar::transform::ApplyPcmmPlain(
      input, rows, input_dim, weights, output_dim);
  for (std::size_t row = 0; row < rows; ++row) {
    const double expected = std::accumulate(
        input.begin() + row * input_dim,
        input.begin() + (row + 1) * input_dim, 0.0);
    for (std::size_t column = 0; column < output_dim; ++column) {
      EXPECT_DOUBLE_EQ(output[row * output_dim + column], expected);
    }
  }
}

TEST(TransformerPacking, RopeAndCompleteCcmmSmall) {
  const auto layout = cheddar::transform::PlanTransformerLayout(
      cheddar::transform::CanonicalProfile("small"));
  std::vector<double> hidden(layout.shape.sequence_length *
                             layout.shape.hidden_size);
  for (std::size_t index = 0; index < hidden.size(); ++index) {
    hidden[index] = std::sin(static_cast<double>(index) / 13.0);
  }
  const auto rope = cheddar::transform::ApplyRopePlain(hidden, layout, 10000.0);
  const auto scores =
      cheddar::transform::ApplyQkTransposePlain(rope, rope, layout);
  ASSERT_EQ(scores.size(), layout.shape.num_heads *
                               layout.shape.sequence_length *
                               layout.shape.sequence_length);
  const auto packed_scores = cheddar::transform::PackScores(layout, scores);
  EXPECT_EQ(cheddar::transform::UnpackScores(layout, packed_scores), scores);

  std::vector<double> probabilities(scores.size(),
                                    1.0 / layout.shape.sequence_length);
  const auto soft_v = cheddar::transform::ApplySoftVPlain(
      probabilities, hidden, layout);
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t dimension = 0; dimension < layout.d_head; ++dimension) {
      double expected = 0.0;
      for (std::size_t token = 0; token < layout.shape.sequence_length;
           ++token) {
        expected += hidden[token * layout.shape.hidden_size +
                           head * layout.d_head + dimension] /
                    layout.shape.sequence_length;
      }
      for (std::size_t token = 0; token < layout.shape.sequence_length;
           ++token) {
        EXPECT_NEAR(soft_v[token * layout.shape.hidden_size +
                           head * layout.d_head + dimension],
                    expected, 1e-12);
      }
    }
  }
}
}  // namespace
