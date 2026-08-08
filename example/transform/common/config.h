#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace cheddar::transform {

std::size_t CeilDiv(std::size_t value, std::size_t divisor);
std::size_t CheckedMultiply(std::size_t left, std::size_t right,
                            const char* context);

struct TransformerShape {
  std::string name;
  std::size_t sequence_length = 0;
  std::size_t hidden_size = 0;
  std::size_t num_heads = 0;
  std::size_t log_slots = 0;
  std::size_t ffn_size = 0;
  std::size_t block_k = 0;
};

struct TransformerLayout {
  TransformerShape shape;
  std::size_t d_head = 0;
  std::size_t slots = 0;
  std::size_t cols_per_ct = 0;
  std::size_t hidden_cts = 0;
  std::size_t heads_per_hidden_ct = 0;
  std::size_t heads_per_score_ct = 0;
  std::size_t score_cts = 0;
  std::size_t ffn_cts = 0;
  std::size_t head_period_slots = 0;

  std::size_t HiddenCiphertextsFor(std::size_t columns) const;
  std::size_t ActiveHiddenColumns(std::size_t ciphertext,
                                  std::size_t columns) const;
  std::size_t ActiveScoreHeads(std::size_t ciphertext) const;
};

TransformerLayout PlanTransformerLayout(const TransformerShape& shape);
std::vector<TransformerShape> CanonicalProfiles();
TransformerShape CanonicalProfile(const std::string& name);

}  // namespace cheddar::transform
