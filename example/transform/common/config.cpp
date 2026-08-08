#include "common/config.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cheddar::transform {

std::size_t CeilDiv(std::size_t value, std::size_t divisor) {
  if (divisor == 0) throw std::invalid_argument("ceil division by zero");
  return value / divisor + (value % divisor != 0 ? 1 : 0);
}

std::size_t CheckedMultiply(std::size_t left, std::size_t right,
                            const char* context) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error(std::string(context) +
                              " multiplication overflow");
  }
  return left * right;
}

std::size_t TransformerLayout::HiddenCiphertextsFor(
    std::size_t columns) const {
  return CeilDiv(columns, cols_per_ct);
}

std::size_t TransformerLayout::ActiveHiddenColumns(
    std::size_t ciphertext, std::size_t columns) const {
  const std::size_t first = CheckedMultiply(
      ciphertext, cols_per_ct, "hidden ciphertext column offset");
  if (first >= columns) return 0;
  return std::min(cols_per_ct, columns - first);
}

std::size_t TransformerLayout::ActiveScoreHeads(
    std::size_t ciphertext) const {
  const std::size_t first = CheckedMultiply(
      ciphertext, heads_per_score_ct, "score ciphertext head offset");
  if (first >= shape.num_heads) return 0;
  return std::min(heads_per_score_ct, shape.num_heads - first);
}

TransformerLayout PlanTransformerLayout(const TransformerShape& shape) {
  if (shape.sequence_length == 0 || shape.hidden_size == 0 ||
      shape.num_heads == 0) {
    throw std::invalid_argument(
        "sequence length, hidden size, and head count must be positive");
  }
  if (shape.log_slots >= std::numeric_limits<std::size_t>::digits) {
    throw std::invalid_argument("log_slots does not fit size_t");
  }
  if (shape.hidden_size % shape.num_heads != 0) {
    throw std::invalid_argument("hidden size must be divisible by head count");
  }

  TransformerLayout result;
  result.shape = shape;
  result.d_head = shape.hidden_size / shape.num_heads;
  if (result.d_head % 2 != 0) {
    throw std::invalid_argument("RoPE requires an even head dimension");
  }
  result.slots = std::size_t{1} << shape.log_slots;
  if (result.slots % shape.sequence_length != 0) {
    throw std::invalid_argument(
        "slot count must be divisible by sequence length");
  }
  result.cols_per_ct = result.slots / shape.sequence_length;
  if (result.cols_per_ct < result.d_head) {
    throw std::invalid_argument(
        "single-ciphertext head path requires cols_per_ct >= d_head");
  }
  if (result.cols_per_ct % result.d_head != 0) {
    throw std::invalid_argument(
        "split hidden heads are unsupported: cols_per_ct must divide into "
        "whole d_head periods");
  }
  if (result.cols_per_ct % shape.sequence_length != 0) {
    throw std::invalid_argument(
        "split score groups are unsupported: cols_per_ct must divide into "
        "whole sequence-length periods");
  }
  result.head_period_slots = CheckedMultiply(
      shape.sequence_length, result.d_head, "hidden head period");
  if (result.slots % result.head_period_slots != 0) {
    throw std::invalid_argument(
        "batch CCMM requires slots divisible by S*d_head");
  }
  if (shape.block_k == 0) {
    throw std::invalid_argument("CCMM block_k must be positive");
  }
  if (shape.sequence_length % shape.block_k != 0 ||
      result.d_head % shape.block_k != 0) {
    throw std::invalid_argument(
        "CCMM block_k must divide both sequence length and d_head");
  }

  result.hidden_cts = CeilDiv(shape.hidden_size, result.cols_per_ct);
  result.heads_per_hidden_ct = result.cols_per_ct / result.d_head;
  result.heads_per_score_ct =
      result.cols_per_ct / shape.sequence_length;
  result.score_cts =
      CeilDiv(shape.num_heads, result.heads_per_score_ct);
  result.ffn_cts = shape.ffn_size == 0
                       ? 0
                       : CeilDiv(shape.ffn_size, result.cols_per_ct);
  return result;
}

std::vector<TransformerShape> CanonicalProfiles() {
  return {
      {"small", 8, 32, 4, 12, 128, 8},
      {"moe2048", 128, 2048, 16, 15, 0, 128},
      {"llama3", 128, 4096, 32, 15, 14336, 128},
      {"gpt_style", 128, 768, 12, 15, 3072, 64},
      {"granite", 128, 1024, 16, 15, 512, 64},
      {"rect64", 128, 128, 2, 15, 0, 64},
      {"square128", 128, 256, 2, 15, 0, 128},
  };
}

TransformerShape CanonicalProfile(const std::string& name) {
  for (const auto& profile : CanonicalProfiles()) {
    if (profile.name == name) return profile;
  }
  throw std::invalid_argument("unknown Transformer profile: " + name);
}

}  // namespace cheddar::transform
