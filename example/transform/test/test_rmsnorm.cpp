#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "common/environment.h"
#include "common/timing.h"
#include "norm/rmsnorm.h"

int main(int argc, char** argv) {
  try {
    std::string profile_name = "small";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    bool standalone_gamma = false;
    int requested_input_level = -1;
    std::size_t warmup_runs = 1;
    std::size_t measured_runs = 1;
    bool benchmark_online = false;
    bool check_layout = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--profile" && index + 1 < argc) {
        profile_name = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--standalone-gamma") {
        standalone_gamma = true;
      } else if (argument == "--input-level" && index + 1 < argc) {
        requested_input_level = std::stoi(argv[++index]);
      } else if (argument == "--benchmark-online") {
        benchmark_online = true;
      } else if (argument == "--warmup" && index + 1 < argc) {
        warmup_runs = std::stoull(argv[++index]);
      } else if (argument == "--runs" && index + 1 < argc) {
        measured_runs = std::stoull(argv[++index]);
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--profile NAME] [--standalone-gamma]"
                  << " [--input-level L] [--benchmark-online]"
                  << " [--warmup N] [--runs N]"
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    std::cout << "[Layout] component=rmsnorm profile=" << profile_name
              << " hidden_cts=" << logical.hidden_cts
              << " reduction=global gamma="
              << (standalone_gamma ? "standalone" : "fused-downstream")
              << " status=PASS" << std::endl;
    if (check_layout) return 0;
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    std::vector<double> input(layout.shape.sequence_length *
                              layout.shape.hidden_size);
    std::vector<double> gamma;
    if (standalone_gamma) {
      gamma.resize(layout.shape.hidden_size);
      for (std::size_t column = 0; column < gamma.size(); ++column) {
        gamma[column] =
            0.9 + 0.1 * std::cos(static_cast<double>(column + 1) / 43.0);
      }
    }
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] =
          0.11 + 0.025 * std::sin(static_cast<double>(index + 1) / 47.0);
    }
    constexpr double epsilon = 1e-6;
    std::vector<double> expected(input.size());
    for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
      double mean_square = 0.0;
      for (std::size_t column = 0; column < layout.shape.hidden_size; ++column) {
        const double value =
            input[token * layout.shape.hidden_size + column];
        mean_square += value * value / layout.shape.hidden_size;
      }
      const double inverse = 1.0 / std::sqrt(mean_square + epsilon);
      for (std::size_t column = 0; column < layout.shape.hidden_size; ++column) {
        expected[token * layout.shape.hidden_size + column] =
            input[token * layout.shape.hidden_size + column] * inverse *
            (standalone_gamma ? gamma[column] : 1.0);
      }
    }
    const int input_level = requested_input_level < 0
                                ? environment.parameters->default_encryption_level_
                                : requested_input_level;
    const double input_scale = environment.parameters->GetScale(input_level);
    const auto encrypted = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, input, layout.shape.hidden_size),
        input_level);
    cheddar::transform::RmsNormConfig config;
    config.epsilon = epsilon;
    config.squared_mean_min = 0.005;
    config.squared_mean_max = 0.025;
    cheddar::transform::RmsNorm norm(environment.context,
                                     *environment.interface, layout, config);
    norm.Prepare(input_level, input_scale, gamma);
    environment.interface->PrepareRotationKey(norm.RotationRequests());
    cheddar::transform::RmsNormTrace trace;
    if (benchmark_online) {
      const auto samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs,
          [&] { trace = norm.EvaluateWithTrace(encrypted); });
      cheddar::transform::PrintOnlineTiming("rmsnorm", profile_name,
                                             layout.hidden_cts, samples);
    } else {
      trace = norm.EvaluateWithTrace(encrypted);
    }
    const auto stats = cheddar::transform::ComparePacked(
        environment, trace.output,
        cheddar::transform::PackHidden(layout, expected,
                                       layout.shape.hidden_size),
        cheddar::transform::HiddenActiveMask(layout,
                                             layout.shape.hidden_size));
    const auto normalized_mean =
        cheddar::transform::DecryptReal(environment,
                                        trace.normalized_squared_mean);
    const auto inverse =
        cheddar::transform::DecryptReal(environment, trace.inverse_sqrt);
    double token0_mean_square = 0.0;
    for (std::size_t column = 0; column < layout.shape.hidden_size; ++column) {
      const double value = input[column];
      token0_mean_square += value * value / layout.shape.hidden_size;
    }
    const double expected_normalized =
        2.0 * (token0_mean_square + epsilon) / (0.025 - 0.005) -
        (0.025 + 0.005) / (0.025 - 0.005);
    const double expected_inverse =
        1.0 / std::sqrt(token0_mean_square + epsilon);
    std::cout << std::scientific
              << "[Verification] component=rmsnorm profile=" << profile_name
              << " rmse=" << stats.rmse << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " relative_p50=" << stats.relative_p50
              << " relative_p95=" << stats.relative_p95
              << " relative_p99=" << stats.relative_p99
              << " nonfinite=" << stats.nonfinite_count
              << " input_level=" << input_level
              << " output_level=" << norm.OutputLevel()
              << " trace_normalized_mean_token0=" << normalized_mean[0]
              << " expected_normalized_mean_token0=" << expected_normalized
              << " trace_inverse_token0=" << inverse[0]
              << " expected_inverse_token0=" << expected_inverse
              << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 1e-3 &&
                   stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "RMSNorm failure: " << error.what() << std::endl;
    return 1;
  }
}
