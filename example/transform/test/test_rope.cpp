#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/environment.h"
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
    int input_level = 5;
    bool check_layout = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--profile" && index + 1 < argc) {
        profile_name = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--theta" && index + 1 < argc) {
        theta = std::stod(argv[++index]);
      } else if (argument == "--input-level" && index + 1 < argc) {
        input_level = std::stoi(argv[++index]);
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--profile NAME] [--theta X] [--input-level L]"
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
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
    rope.Prepare(theta, input_level);
    environment.interface->PrepareRotationKey(rope.RotationRequests());
    const auto expected_logical =
        cheddar::transform::ApplyRopePlain(input, layout, theta);
    const auto expected_normal = cheddar::transform::PackHidden(
        layout, expected_logical, layout.shape.hidden_size);
    const auto expected_fused =
        cheddar::transform::PackKeyTranspose(layout, expected_logical);
    const auto hidden_mask = cheddar::transform::HiddenActiveMask(
        layout, layout.shape.hidden_size);
    const auto score_mask = cheddar::transform::ScoreActiveMask(layout);
    StatsAccumulator normal_accumulator;
    StatsAccumulator fused_accumulator;
    for (std::size_t ciphertext = 0; ciphertext < packed.size(); ++ciphertext) {
      auto encrypted = cheddar::transform::EncryptAtLevel(
          environment, packed[ciphertext], input_level);
      {
        const auto normal = rope.EvaluateCiphertext(
            ciphertext, encrypted, environment.interface->GetEvkMap());
        normal_accumulator.Add(
            cheddar::transform::DecryptReal(environment, normal),
            expected_normal[ciphertext], hidden_mask[ciphertext]);
      }
      auto fused = rope.EvaluateFusedKeyTransposeCiphertext(
          ciphertext, encrypted, environment.interface->GetEvkMap());
      fused_accumulator.Add(
          cheddar::transform::DecryptReal(environment, fused),
          expected_fused[ciphertext], score_mask[ciphertext]);
    }
    const auto normal_stats = normal_accumulator.Finish();
    const auto fused_stats = fused_accumulator.Finish();
    PrintStats("rope", normal_stats);
    PrintStats("rope_fused_k_transpose", fused_stats);
    std::cout << "[Metadata] input_level=" << input_level
              << " output_level=" << rope.OutputLevel()
              << " theta=" << theta << " crypto_slots=" << layout.slots
              << " packing="
              << (layout.slots == logical.slots ? "native" : "padded")
              << std::endl;
    return normal_stats.nonfinite_count == 0 &&
                   fused_stats.nonfinite_count == 0 &&
                   normal_stats.max_abs <= 1e-3 &&
                   fused_stats.max_abs <= 1e-3 &&
                   normal_stats.inactive_max_abs <= 1e-3 &&
                   fused_stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "RoPE failure: " << error.what() << std::endl;
    return 1;
  }
}
