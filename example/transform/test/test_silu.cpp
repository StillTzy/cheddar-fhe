#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "common/environment.h"
#include "ffn/silu.h"

int main(int argc, char** argv) {
  try {
    std::string profile_name = "small";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    double range = 4.0;
    int degree = 15;
    bool check_layout = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--profile" && index + 1 < argc) {
        profile_name = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--range" && index + 1 < argc) {
        range = std::stod(argv[++index]);
      } else if (argument == "--degree" && index + 1 < argc) {
        degree = std::stoi(argv[++index]);
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--profile NAME] [--range R] [--degree N]"
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    std::cout << "[Layout] component=silu profile=" << profile_name
              << " activation_range=" << range << " degree=" << degree
              << " normalized_input=true cts=" << logical.hidden_cts
              << " status=PASS" << std::endl;
    if (check_layout) return 0;

    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    std::vector<double> normalized(layout.shape.sequence_length *
                                   layout.shape.hidden_size);
    std::vector<double> expected(normalized.size());
    for (std::size_t index = 0; index < normalized.size(); ++index) {
      normalized[index] =
          0.8 * std::sin(static_cast<double>(index + 1) / 41.0);
      const double original = range * normalized[index];
      expected[index] = original / (1.0 + std::exp(-original));
    }
    const int input_level = environment.parameters->default_encryption_level_;
    const double input_scale = environment.parameters->GetScale(input_level);
    const auto encrypted = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, normalized,
                                       layout.shape.hidden_size),
        input_level);
    cheddar::transform::Silu silu(environment.context,
                                  *environment.interface);
    silu.Prepare(range, degree, input_level, input_scale);
    const auto output = silu.EvaluateNormalized(encrypted);
    const auto stats = cheddar::transform::ComparePacked(
        environment, output,
        cheddar::transform::PackHidden(layout, expected,
                                       layout.shape.hidden_size),
        cheddar::transform::HiddenActiveMask(layout,
                                             layout.shape.hidden_size));
    std::cout << std::scientific
              << "[Verification] component=silu profile=" << profile_name
              << " rmse=" << stats.rmse << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " relative_p50=" << stats.relative_p50
              << " relative_p95=" << stats.relative_p95
              << " relative_p99=" << stats.relative_p99
              << " nonfinite=" << stats.nonfinite_count
              << " input_level=" << input_level
              << " output_level=" << silu.OutputLevel() << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 1e-3 &&
                   stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "SiLU failure: " << error.what() << std::endl;
    return 1;
  }
}
