#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "common/config.h"
#include "common/packing.h"

int main(int argc, char** argv) {
  try {
    std::string requested = "all";
    if (argc == 3 && std::string(argv[1]) == "--profile") {
      requested = argv[2];
    } else if (argc != 1) {
      std::cerr << "Usage: " << argv[0] << " [--profile NAME]" << std::endl;
      return 2;
    }
    bool ran = false;
    for (const auto& shape : cheddar::transform::CanonicalProfiles()) {
      if (requested != "all" && requested != shape.name) continue;
      ran = true;
      const auto layout = cheddar::transform::PlanTransformerLayout(shape);
      std::vector<double> hidden(shape.sequence_length * shape.hidden_size);
      std::iota(hidden.begin(), hidden.end(), 1.0);
      const auto packed =
          cheddar::transform::PackHidden(layout, hidden, shape.hidden_size);
      if (cheddar::transform::UnpackHidden(layout, packed,
                                           shape.hidden_size) != hidden) {
        throw std::runtime_error("hidden round trip failed for " + shape.name);
      }
      const std::size_t score_values =
          shape.num_heads * shape.sequence_length * shape.sequence_length;
      std::vector<double> scores(score_values);
      std::iota(scores.begin(), scores.end(), 1.0);
      const auto packed_scores = cheddar::transform::PackScores(layout, scores);
      if (cheddar::transform::UnpackScores(layout, packed_scores) != scores) {
        throw std::runtime_error("score round trip failed for " + shape.name);
      }
      std::cout << "[Layout] profile=" << shape.name
                << " hidden_cts=" << layout.hidden_cts
                << " score_cts=" << layout.score_cts
                << " ffn_cts=" << layout.ffn_cts
                << " heads_per_hidden_ct=" << layout.heads_per_hidden_ct
                << " heads_per_score_ct=" << layout.heads_per_score_ct
                << " status=PASS" << std::endl;
    }
    if (!ran) throw std::invalid_argument("unknown requested profile");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Transformer layout failure: " << error.what() << std::endl;
    return 1;
  }
}
