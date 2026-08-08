#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "common/config.h"

namespace cheddar::transform {

using PackedReal = std::vector<std::vector<double>>;

std::pair<std::size_t, std::size_t> HiddenSlot(
    const TransformerLayout& layout, std::size_t token,
    std::size_t column);
std::pair<std::size_t, std::size_t> ScoreSlot(
    const TransformerLayout& layout, std::size_t head,
    std::size_t query, std::size_t key);

PackedReal PackHidden(const TransformerLayout& layout,
                      const std::vector<double>& row_major,
                      std::size_t columns);
std::vector<double> UnpackHidden(const TransformerLayout& layout,
                                 const PackedReal& packed,
                                 std::size_t columns);

PackedReal PackScores(const TransformerLayout& layout,
                      const std::vector<double>& head_query_key);
std::vector<double> UnpackScores(const TransformerLayout& layout,
                                 const PackedReal& packed);

// Packs K^T as an ordinary rectangular Jiang RHS: each head period stores
// slot[token*d_head + dimension] = K[token, dimension].
PackedReal PackKeyTranspose(const TransformerLayout& layout,
                            const std::vector<double>& key_row_major);

std::vector<std::vector<unsigned char>> HiddenActiveMask(
    const TransformerLayout& layout, std::size_t columns);
std::vector<std::vector<unsigned char>> ScoreActiveMask(
    const TransformerLayout& layout);

std::vector<double> ApplyPcmmPlain(const std::vector<double>& input,
                                   std::size_t rows, std::size_t input_dim,
                                   const std::vector<double>& weights,
                                   std::size_t output_dim);
std::vector<double> ApplyRopePlain(const std::vector<double>& input,
                                  const TransformerLayout& layout,
                                  double theta);
std::vector<double> ApplyQkTransposePlain(
    const std::vector<double>& query, const std::vector<double>& key,
    const TransformerLayout& layout);
std::vector<double> ApplySoftVPlain(const std::vector<double>& probabilities,
                                    const std::vector<double>& value,
                                    const TransformerLayout& layout);

}  // namespace cheddar::transform
