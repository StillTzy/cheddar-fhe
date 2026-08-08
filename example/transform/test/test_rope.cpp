#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/environment.h"
#include "common/timing.h"
#include "rope/rope.h"

namespace {
class StatsAccumulator {
 public:
  void Add(const std::vector<double>& actual, const std::vector<double>& expected,
           const std::vector<unsigned char>& active_mask) {
    if (actual.size() != expected.size() || actual.size() != active_mask.size()) {
      throw std::invalid_argument("RoPE verification slot count mismatch");
    }
    for (std::size_t slot = 0; slot < actual.size(); ++slot) {
      if (!std::isfinite(actual[slot])) {
        ++nonfinite_count_;
        continue;
      }
      if (!active_mask[slot]) {
        inactive_max_abs_ =
            std::max(inactive_max_abs_, std::abs(actual[slot]));
        continue;
      }
      const double error = std::abs(actual[slot] - expected[slot]);
      absolute_sum_ += error;
      squared_sum_ += error * error;
      max_abs_ = std::max(max_abs_, error);
      relative_.push_back(error / std::max(std::abs(expected[slot]), 1e-8));
      ++active_count_;
    }
  }

  cheddar::transform::ErrorStats Finish() {
    cheddar::transform::ErrorStats result;
    result.max_abs = max_abs_;
    result.inactive_max_abs = inactive_max_abs_;
    result.nonfinite_count = nonfinite_count_;
    if (active_count_ != 0) {
      result.mean_abs = absolute_sum_ / active_count_;
      result.rmse = std::sqrt(squared_sum_ / active_count_);
    }
    std::sort(relative_.begin(), relative_.end());
    result.relative_p50 = Quantile(0.50);
    result.relative_p95 = Quantile(0.95);
    result.relative_p99 = Quantile(0.99);
    return result;
  }

 private:
  double Quantile(double probability) const {
    if (relative_.empty()) return 0.0;
    const auto index = static_cast<std::size_t>(
        std::floor(probability * static_cast<double>(relative_.size() - 1)));
    return relative_[index];
  }

  double absolute_sum_ = 0.0;
  double squared_sum_ = 0.0;
  double max_abs_ = 0.0;
  double inactive_max_abs_ = 0.0;
  std::size_t active_count_ = 0;
  std::size_t nonfinite_count_ = 0;
  std::vector<double> relative_;
};

void PrintStats(const char* label, const cheddar::transform::ErrorStats& stats) {
  std::cout << std::scientific << "[Verification] component=" << label
            << " rmse=" << stats.rmse << " mean_abs=" << stats.mean_abs
            << " max_abs=" << stats.max_abs
            << " inactive_max_abs=" << stats.inactive_max_abs
            << " relative_p50=" << stats.relative_p50
            << " relative_p95=" << stats.relative_p95
            << " relative_p99=" << stats.relative_p99
            << " nonfinite=" << stats.nonfinite_count << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string profile_name = "small";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    double theta = 10000.0;
    std::string operation = "both";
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
      } else if (argument == "--theta" && index + 1 < argc) {
        theta = std::stod(argv[++index]);
      } else if (argument == "--operation" && index + 1 < argc) {
        operation = argv[++index];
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
                  << " [--profile NAME] [--theta X]"
                  << " [--operation normal|fused|both] [--input-level L]"
                  << " [--benchmark-online] [--warmup N] [--runs N]"
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const bool run_normal = operation == "normal" || operation == "both";
    const bool run_fused = operation == "fused" || operation == "both";
    if (!run_normal && !run_fused) {
      throw std::invalid_argument(
          "RoPE operation must be normal, fused, or both");
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    std::cout << "[Layout] component=rope profile=" << profile_name
              << " hidden_cts=" << logical.hidden_cts
              << " heads=" << logical.shape.num_heads
              << " heads_per_ct=" << logical.heads_per_hidden_ct
              << " fused_k_transpose=true status=PASS" << std::endl;
    if (check_layout) return 0;

    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    std::vector<double> input(layout.shape.sequence_length *
                              layout.shape.hidden_size);
    for (std::size_t index = 0; index < input.size(); ++index) {
      input[index] = 0.1 * std::sin(static_cast<double>(index + 3) / 19.0);
    }
    const auto packed = cheddar::transform::PackHidden(
        layout, input, layout.shape.hidden_size);
    cheddar::transform::Rope rope(environment.context, layout);
    if (run_normal && run_fused) {
      rope.Prepare(theta, input_level);
    } else if (run_normal) {
      rope.PrepareNormal(theta, input_level);
    } else {
      rope.PrepareFusedKeyTranspose(theta, input_level);
    }
    environment.interface->PrepareRotationKey(rope.RotationRequests());
    const auto expected_logical =
        cheddar::transform::ApplyRopePlain(input, layout, theta);
    const auto expected_normal = cheddar::transform::PackHidden(
        layout, expected_logical, layout.shape.hidden_size);
    const auto expected_fused =
        cheddar::transform::PackKeyTranspose(layout, expected_logical);
    const auto hidden_mask = cheddar::transform::HiddenActiveMask(
        layout, layout.shape.hidden_size);
    const auto fused_mask = cheddar::transform::HiddenActiveMask(
        layout, layout.shape.hidden_size);
    StatsAccumulator normal_accumulator;
    StatsAccumulator fused_accumulator;
    std::vector<double> normal_samples(measured_runs, 0.0);
    std::vector<double> fused_samples(measured_runs, 0.0);
    for (std::size_t ciphertext = 0; ciphertext < packed.size(); ++ciphertext) {
      auto encrypted = cheddar::transform::EncryptAtLevel(
          environment, packed[ciphertext], input_level);
      if (run_normal) {
        cheddar::transform::Ct normal;
        if (benchmark_online) {
          const auto samples = cheddar::transform::MeasureOnlineMilliseconds(
              warmup_runs, measured_runs, [&] {
                normal = rope.EvaluateCiphertext(
                    ciphertext, encrypted, environment.interface->GetEvkMap());
              });
          for (std::size_t run = 0; run < samples.size(); ++run) {
            normal_samples[run] += samples[run];
          }
        } else {
          normal = rope.EvaluateCiphertext(
              ciphertext, encrypted, environment.interface->GetEvkMap());
        }
        normal_accumulator.Add(
            cheddar::transform::DecryptReal(environment, normal),
            expected_normal[ciphertext], hidden_mask[ciphertext]);
      }
      if (run_fused) {
        cheddar::transform::Ct fused;
        if (benchmark_online) {
          const auto samples = cheddar::transform::MeasureOnlineMilliseconds(
              warmup_runs, measured_runs, [&] {
                fused = rope.EvaluateFusedKeyTransposeCiphertext(
                    ciphertext, encrypted, environment.interface->GetEvkMap());
              });
          for (std::size_t run = 0; run < samples.size(); ++run) {
            fused_samples[run] += samples[run];
          }
        } else {
          fused = rope.EvaluateFusedKeyTransposeCiphertext(
              ciphertext, encrypted, environment.interface->GetEvkMap());
        }
        fused_accumulator.Add(
            cheddar::transform::DecryptReal(environment, fused),
            expected_fused[ciphertext], fused_mask[ciphertext]);
      }
    }
    const auto normal_stats = normal_accumulator.Finish();
    const auto fused_stats = fused_accumulator.Finish();
    if (benchmark_online) {
      if (run_normal) {
        cheddar::transform::PrintOnlineTiming("rope", profile_name,
                                               layout.hidden_cts,
                                               normal_samples);
      }
      if (run_fused) {
        cheddar::transform::PrintOnlineTiming("rope_fused_k_transpose",
                                               profile_name, layout.hidden_cts,
                                               fused_samples);
      }
    }
    if (run_normal) PrintStats("rope", normal_stats);
    if (run_fused) PrintStats("rope_fused_k_transpose", fused_stats);
    std::cout << "[Metadata] input_level=" << input_level
              << " output_level=" << rope.OutputLevel()
              << " theta=" << theta << " crypto_slots=" << layout.slots
              << " operation=" << operation
              << " fused_min_key_switching="
              << (run_fused ? "true" : "not_applicable")
              << " packing="
              << (layout.slots == logical.slots ? "native" : "padded")
              << std::endl;
    return (!run_normal || (normal_stats.nonfinite_count == 0 &&
                            normal_stats.max_abs <= 1e-3 &&
                            normal_stats.inactive_max_abs <= 1e-3)) &&
                   (!run_fused || (fused_stats.nonfinite_count == 0 &&
                                   fused_stats.max_abs <= 1e-3 &&
                                   fused_stats.inactive_max_abs <= 1e-3))
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "RoPE failure: " << error.what() << std::endl;
    return 1;
  }
}
