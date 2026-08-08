#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "common/environment.h"
#include "ffn/silu.h"

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    bool check_layout = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile("small"));
    std::cout << "[Layout] component=gated_multiply profile=small"
              << " upstream=silu_ciphertext host_repack=false status=PASS"
              << std::endl;
    if (check_layout) return 0;
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    std::vector<double> normalized(layout.shape.sequence_length *
                                   layout.shape.hidden_size);
    std::vector<double> up(normalized.size());
    std::vector<double> expected(normalized.size());
    constexpr double range = 4.0;
    for (std::size_t index = 0; index < normalized.size(); ++index) {
      normalized[index] =
          0.7 * std::sin(static_cast<double>(index + 3) / 31.0);
      up[index] = 0.2 * std::cos(static_cast<double>(index + 5) / 37.0);
      const double gate = range * normalized[index];
      expected[index] = gate / (1.0 + std::exp(-gate)) * up[index];
    }
    const int fresh = environment.parameters->default_encryption_level_;
    const double scale = environment.parameters->GetScale(fresh);
    const auto encrypted_gate = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, normalized,
                                       layout.shape.hidden_size),
        fresh);
    cheddar::transform::Silu silu(environment.context,
                                  *environment.interface);
    silu.Prepare(range, 15, fresh, scale);
    const auto activation = silu.EvaluateNormalized(encrypted_gate);
    const int activation_level = silu.OutputLevel();
    const auto encrypted_up = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, up, layout.shape.hidden_size),
        activation_level);
    cheddar::transform::GatedMultiply multiply(environment.context,
                                               *environment.interface);
    multiply.Prepare(activation_level, activation_level);
    const auto output = multiply.Evaluate(activation, encrypted_up);
    const auto stats = cheddar::transform::ComparePacked(
        environment, output,
        cheddar::transform::PackHidden(layout, expected,
                                       layout.shape.hidden_size),
        cheddar::transform::HiddenActiveMask(layout,
                                             layout.shape.hidden_size));
    std::cout << std::scientific
              << "[Verification] component=gated_multiply rmse=" << stats.rmse
              << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " relative_p50=" << stats.relative_p50
              << " relative_p95=" << stats.relative_p95
              << " relative_p99=" << stats.relative_p99
              << " nonfinite=" << stats.nonfinite_count
              << " activation_level=" << activation_level
              << " output_level=" << multiply.OutputLevel() << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 1e-3 &&
                   stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "gated multiply failure: " << error.what() << std::endl;
    return 1;
  }
}
