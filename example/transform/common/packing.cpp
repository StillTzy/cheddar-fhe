#include "common/packing.h"

#include <cmath>
#include <stdexcept>

namespace cheddar::transform {
namespace {

void RequireSize(std::size_t actual, std::size_t expected,
                 const char* context) {
  if (actual != expected) {
    throw std::invalid_argument(std::string(context) + " size mismatch");
  }
}

}  // namespace

std::pair<std::size_t, std::size_t> HiddenSlot(
    const TransformerLayout& layout, std::size_t token,
    std::size_t column) {
  if (token >= layout.shape.sequence_length) {
    throw std::out_of_range("hidden token out of range");
  }
  const std::size_t ciphertext = column / layout.cols_per_ct;
  const std::size_t local_column = column % layout.cols_per_ct;
  return {ciphertext,
          local_column * layout.shape.sequence_length + token};
}

std::pair<std::size_t, std::size_t> ScoreSlot(
    const TransformerLayout& layout, std::size_t head,
    std::size_t query, std::size_t key) {
  if (head >= layout.shape.num_heads ||
      query >= layout.shape.sequence_length ||
      key >= layout.shape.sequence_length) {
    throw std::out_of_range("score coordinate out of range");
  }
  const std::size_t ciphertext = head / layout.heads_per_score_ct;
  const std::size_t local_head = head % layout.heads_per_score_ct;
  const std::size_t slot =
      local_head * layout.shape.sequence_length * layout.shape.sequence_length +
      key * layout.shape.sequence_length + query;
  return {ciphertext, slot};
}

PackedReal PackHidden(const TransformerLayout& layout,
                      const std::vector<double>& row_major,
                      std::size_t columns) {
  RequireSize(row_major.size(),
              CheckedMultiply(layout.shape.sequence_length, columns,
                              "hidden logical elements"),
              "hidden input");
  PackedReal result(layout.HiddenCiphertextsFor(columns),
                    std::vector<double>(layout.slots, 0.0));
  for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
    for (std::size_t column = 0; column < columns; ++column) {
      const auto [ciphertext, slot] = HiddenSlot(layout, token, column);
      result[ciphertext][slot] = row_major[token * columns + column];
    }
  }
  return result;
}

std::vector<double> UnpackHidden(const TransformerLayout& layout,
                                 const PackedReal& packed,
                                 std::size_t columns) {
  RequireSize(packed.size(), layout.HiddenCiphertextsFor(columns),
              "hidden ciphertext count");
  std::vector<double> result(
      CheckedMultiply(layout.shape.sequence_length, columns,
                      "hidden logical elements"));
  for (const auto& ciphertext : packed) {
    RequireSize(ciphertext.size(), layout.slots, "hidden slot vector");
  }
  for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
    for (std::size_t column = 0; column < columns; ++column) {
      const auto [ciphertext, slot] = HiddenSlot(layout, token, column);
      result[token * columns + column] = packed[ciphertext][slot];
    }
  }
  return result;
}

PackedReal PackScores(const TransformerLayout& layout,
                      const std::vector<double>& head_query_key) {
  const std::size_t matrix = CheckedMultiply(
      layout.shape.sequence_length, layout.shape.sequence_length,
      "score matrix");
  RequireSize(head_query_key.size(),
              CheckedMultiply(layout.shape.num_heads, matrix, "scores"),
              "score input");
  PackedReal result(layout.score_cts,
                    std::vector<double>(layout.slots, 0.0));
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
      for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
        const auto [ciphertext, slot] = ScoreSlot(layout, head, query, key);
        result[ciphertext][slot] =
            head_query_key[(head * layout.shape.sequence_length + query) *
                               layout.shape.sequence_length +
                           key];
      }
    }
  }
  return result;
}

std::vector<double> UnpackScores(const TransformerLayout& layout,
                                 const PackedReal& packed) {
  RequireSize(packed.size(), layout.score_cts, "score ciphertext count");
  const std::size_t matrix = CheckedMultiply(
      layout.shape.sequence_length, layout.shape.sequence_length,
      "score matrix");
  std::vector<double> result(
      CheckedMultiply(layout.shape.num_heads, matrix, "scores"));
  for (const auto& ciphertext : packed) {
    RequireSize(ciphertext.size(), layout.slots, "score slot vector");
  }
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
      for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
        const auto [ciphertext, slot] = ScoreSlot(layout, head, query, key);
        result[(head * layout.shape.sequence_length + query) *
                   layout.shape.sequence_length +
               key] = packed[ciphertext][slot];
      }
    }
  }
  return result;
}

PackedReal PackKeyTranspose(const TransformerLayout& layout,
                            const std::vector<double>& key_row_major) {
  if (layout.shape.sequence_length != layout.d_head) {
    throw std::invalid_argument("K transpose packing requires S == d_head");
  }
  RequireSize(key_row_major.size(),
              CheckedMultiply(layout.shape.sequence_length,
                              layout.shape.hidden_size, "key transpose"),
              "key transpose input");
  PackedReal result(layout.score_cts,
                    std::vector<double>(layout.slots, 0.0));
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    const std::size_t ciphertext = head / layout.heads_per_score_ct;
    const std::size_t local_head = head % layout.heads_per_score_ct;
    const std::size_t base = local_head * layout.shape.sequence_length *
                             layout.shape.sequence_length;
    for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
      for (std::size_t dimension = 0; dimension < layout.d_head; ++dimension) {
        result[ciphertext][base + token * layout.d_head + dimension] =
            key_row_major[token * layout.shape.hidden_size +
                          head * layout.d_head + dimension];
      }
    }
  }
  return result;
}

std::vector<std::vector<unsigned char>> HiddenActiveMask(
    const TransformerLayout& layout, std::size_t columns) {
  std::vector<std::vector<unsigned char>> result(
      layout.HiddenCiphertextsFor(columns),
      std::vector<unsigned char>(layout.slots, 0));
  for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
    for (std::size_t column = 0; column < columns; ++column) {
      const auto [ciphertext, slot] = HiddenSlot(layout, token, column);
      result[ciphertext][slot] = 1;
    }
  }
  return result;
}

std::vector<std::vector<unsigned char>> ScoreActiveMask(
    const TransformerLayout& layout) {
  std::vector<std::vector<unsigned char>> result(
      layout.score_cts, std::vector<unsigned char>(layout.slots, 0));
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
      for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
        const auto [ciphertext, slot] = ScoreSlot(layout, head, query, key);
        result[ciphertext][slot] = 1;
      }
    }
  }
  return result;
}

std::vector<double> ApplyPcmmPlain(const std::vector<double>& input,
                                   std::size_t rows, std::size_t input_dim,
                                   const std::vector<double>& weights,
                                   std::size_t output_dim) {
  RequireSize(input.size(), CheckedMultiply(rows, input_dim, "PCMM input"),
              "PCMM input");
  RequireSize(weights.size(),
              CheckedMultiply(input_dim, output_dim, "PCMM weights"),
              "PCMM weights");
  std::vector<double> result(CheckedMultiply(rows, output_dim, "PCMM output"),
                             0.0);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t output = 0; output < output_dim; ++output) {
      for (std::size_t input_column = 0; input_column < input_dim;
           ++input_column) {
        result[row * output_dim + output] +=
            input[row * input_dim + input_column] *
            weights[input_column * output_dim + output];
      }
    }
  }
  return result;
}

std::vector<double> ApplyRopePlain(const std::vector<double>& input,
                                  const TransformerLayout& layout,
                                  double theta) {
  RequireSize(input.size(),
              CheckedMultiply(layout.shape.sequence_length,
                              layout.shape.hidden_size, "RoPE input"),
              "RoPE input");
  if (!(theta > 0.0)) throw std::invalid_argument("RoPE theta must be positive");
  std::vector<double> result(input.size(), 0.0);
  for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
    for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
      const std::size_t base = head * layout.d_head;
      for (std::size_t pair = 0; pair < layout.d_head / 2; ++pair) {
        const double frequency =
            std::pow(theta, -2.0 * static_cast<double>(pair) /
                                static_cast<double>(layout.d_head));
        const double angle = static_cast<double>(token) * frequency;
        const double cosine = std::cos(angle);
        const double sine = std::sin(angle);
        const std::size_t even = base + 2 * pair;
        const std::size_t odd = even + 1;
        const double first =
            input[token * layout.shape.hidden_size + even];
        const double second =
            input[token * layout.shape.hidden_size + odd];
        result[token * layout.shape.hidden_size + even] =
            first * cosine - second * sine;
        result[token * layout.shape.hidden_size + odd] =
            second * cosine + first * sine;
      }
    }
  }
  return result;
}

std::vector<double> ApplyQkTransposePlain(
    const std::vector<double>& query, const std::vector<double>& key,
    const TransformerLayout& layout) {
  const std::size_t hidden_elements = CheckedMultiply(
      layout.shape.sequence_length, layout.shape.hidden_size, "QK hidden");
  RequireSize(query.size(), hidden_elements, "query");
  RequireSize(key.size(), hidden_elements, "key");
  const std::size_t matrix = CheckedMultiply(
      layout.shape.sequence_length, layout.shape.sequence_length,
      "score matrix");
  std::vector<double> result(
      CheckedMultiply(layout.shape.num_heads, matrix, "QK scores"), 0.0);
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query_token = 0;
         query_token < layout.shape.sequence_length; ++query_token) {
      for (std::size_t key_token = 0;
           key_token < layout.shape.sequence_length; ++key_token) {
        double sum = 0.0;
        for (std::size_t dimension = 0; dimension < layout.d_head;
             ++dimension) {
          const std::size_t column = head * layout.d_head + dimension;
          sum += query[query_token * layout.shape.hidden_size + column] *
                 key[key_token * layout.shape.hidden_size + column];
        }
        result[(head * layout.shape.sequence_length + query_token) *
                   layout.shape.sequence_length +
               key_token] = sum;
      }
    }
  }
  return result;
}

std::vector<double> ApplySoftVPlain(const std::vector<double>& probabilities,
                                    const std::vector<double>& value,
                                    const TransformerLayout& layout) {
  const std::size_t matrix = CheckedMultiply(
      layout.shape.sequence_length, layout.shape.sequence_length,
      "probability matrix");
  RequireSize(probabilities.size(),
              CheckedMultiply(layout.shape.num_heads, matrix,
                              "probabilities"),
              "probabilities");
  RequireSize(value.size(),
              CheckedMultiply(layout.shape.sequence_length,
                              layout.shape.hidden_size, "value hidden"),
              "value");
  std::vector<double> result(value.size(), 0.0);
  for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
    for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
      for (std::size_t dimension = 0; dimension < layout.d_head;
           ++dimension) {
        double sum = 0.0;
        for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
          sum += probabilities[(head * layout.shape.sequence_length + query) *
                                   layout.shape.sequence_length +
                               key] *
                 value[key * layout.shape.hidden_size +
                       head * layout.d_head + dimension];
        }
        result[query * layout.shape.hidden_size + head * layout.d_head +
               dimension] = sum;
      }
    }
  }
  return result;
}

}  // namespace cheddar::transform
