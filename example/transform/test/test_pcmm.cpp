#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "common/environment.h"
#include "common/timing.h"
#include "pcmm/pcmm.h"

namespace {

void PrintStats(const cheddar::transform::ErrorStats& stats) {
  std::cout << std::scientific << " rmse=" << stats.rmse
            << " mean_abs=" << stats.mean_abs
            << " max_abs=" << stats.max_abs
            << " inactive_max_abs=" << stats.inactive_max_abs
            << " relative_p50=" << stats.relative_p50
            << " relative_p95=" << stats.relative_p95
            << " relative_p99=" << stats.relative_p99
            << " nonfinite=" << stats.nonfinite_count;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string profile_name = "small";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    std::size_t output_dimension = 0;
    std::size_t output_ciphertext = 0;
    int input_level = 5;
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
      } else if (argument == "--output-dim" && index + 1 < argc) {
        output_dimension = std::stoull(argv[++index]);
      } else if (argument == "--output-ct" && index + 1 < argc) {
        output_ciphertext = std::stoull(argv[++index]);
      } else if (argument == "--input-level" && index + 1 < argc) {
        input_level = std::stoi(argv[++index]);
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
                  << " [--profile NAME] [--output-dim D] [--output-ct I]"
                  << " [--input-level L] [--parameters FILE]"
                  << " [--benchmark-online] [--warmup N] [--runs N]"
                  << " [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    if (output_dimension == 0) {
      output_dimension = logical.shape.ffn_size == 0
                             ? logical.shape.hidden_size
                             : logical.shape.ffn_size;
    }
    const std::size_t output_cts =
        logical.HiddenCiphertextsFor(output_dimension);
    if (output_ciphertext >= output_cts) {
      throw std::out_of_range("requested output ciphertext is out of range");
    }
    const std::size_t logical_active =
        logical.ActiveHiddenColumns(output_ciphertext, output_dimension);
    std::cout << "[Layout] component=pcmm profile=" << profile_name
              << " input_dim=" << logical.shape.hidden_size
              << " output_dim=" << output_dimension
              << " input_cts=" << logical.hidden_cts
              << " output_cts=" << output_cts
              << " materialized_cts=1 output_ct=" << output_ciphertext
              << " active_output_columns=" << logical_active
              << " status=PASS" << std::endl;
    if (check_layout) return 0;

    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    const std::size_t active_outputs =
        layout.ActiveHiddenColumns(output_ciphertext, output_dimension);
    std::vector<double> input(layout.shape.sequence_length *
                              layout.shape.hidden_size);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = 0.05 * std::sin(static_cast<double>(index + 1) / 17.0);
    }
    std::vector<double> weights(layout.shape.hidden_size * active_outputs);
    for (std::size_t input_column = 0;
         input_column < layout.shape.hidden_size; ++input_column) {
      for (std::size_t local_output = 0; local_output < active_outputs;
           ++local_output) {
        const std::size_t global_output =
            output_ciphertext * layout.cols_per_ct + local_output;
        weights[input_column * active_outputs + local_output] =
            0.02 * std::cos(static_cast<double>(input_column * 7 +
                                                global_output * 3 + 1) /
                            29.0);
      }
    }
    const auto packed_input = cheddar::transform::PackHidden(
        layout, input, layout.shape.hidden_size);
    auto encrypted_input = cheddar::transform::EncryptPacked(
        environment, packed_input, input_level);

    cheddar::transform::Pcmm pcmm(environment.context, layout,
                                  layout.shape.hidden_size,
                                  output_dimension);
    pcmm.PrepareBlock(output_ciphertext, weights, input_level);
    environment.interface->PrepareRotationKey(pcmm.RotationRequests());
    cheddar::transform::Ct output;
    if (benchmark_online) {
      const auto samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs, [&] {
            output = pcmm.EvaluatePreparedBlock(
                encrypted_input, environment.interface->GetEvkMap());
          });
      cheddar::transform::PrintOnlineTiming("pcmm_block", profile_name, 1,
                                             samples);
    } else {
      output = pcmm.EvaluatePreparedBlock(
          encrypted_input, environment.interface->GetEvkMap());
    }

    std::vector<double> expected(layout.shape.sequence_length * active_outputs,
                                 0.0);
    for (std::size_t token = 0; token < layout.shape.sequence_length; ++token) {
      for (std::size_t local_output = 0; local_output < active_outputs;
           ++local_output) {
        for (std::size_t input_column = 0;
             input_column < layout.shape.hidden_size; ++input_column) {
          expected[token * active_outputs + local_output] +=
              input[token * layout.shape.hidden_size + input_column] *
              weights[input_column * active_outputs + local_output];
        }
      }
    }
    const auto expected_packed =
        cheddar::transform::PackHidden(layout, expected, active_outputs);
    const auto active_mask =
        cheddar::transform::HiddenActiveMask(layout, active_outputs);
    std::vector<cheddar::transform::Ct> actual;
    actual.push_back(std::move(output));
    const auto stats = cheddar::transform::ComparePacked(
        environment, actual, expected_packed, active_mask);
    std::cout << "[Verification] component=pcmm profile=" << profile_name;
    PrintStats(stats);
    std::cout << " input_level=" << input_level
              << " output_level=" << pcmm.OutputLevel()
              << " crypto_slots=" << layout.slots
              << " packing="
              << (layout.slots == logical.slots ? "native" : "padded")
              << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 1e-3 &&
                   stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "PCMM failure: " << error.what() << std::endl;
    return 1;
  }
}
