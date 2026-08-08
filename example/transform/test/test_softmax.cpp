#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "common/environment.h"
#include "common/timing.h"
#include "softmax/softmax.h"

int main(int argc, char** argv) {
  try {
    std::string profile_name = "small";
    std::string parameter_path =
        std::string(TRANSFORMER_PARAMETER_DIR) +
        "/bootparam_40_64bit.json";
    bool check_layout = false;
    int requested_input_level = -1;
    std::size_t warmup_runs = 1;
    std::size_t measured_runs = 1;
    bool benchmark_online = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--profile" && index + 1 < argc) {
        profile_name = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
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
                  << " [--profile NAME] [--parameters FILE]"
                  << " [--input-level L] [--benchmark-online]"
                  << " [--warmup N] [--runs N]"
                  << " [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    std::cout << "[Layout] component=attention_softmax profile="
              << profile_name << " score_cts=" << logical.score_cts
              << " row_length=" << logical.shape.sequence_length
              << " reduce=head-query-row causal_mask=profile-unsupported"
              << " status=PASS" << std::endl;
    if (check_layout) return 0;
    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    const std::size_t score_count = layout.shape.num_heads *
                                    layout.shape.sequence_length *
                                    layout.shape.sequence_length;
    std::vector<double> normalized(score_count);
    std::vector<double> expected(score_count);
    for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
      for (std::size_t query = 0; query < layout.shape.sequence_length; ++query) {
        double sum = 0.0;
        for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
          const std::size_t index =
              (head * layout.shape.sequence_length + query) *
                  layout.shape.sequence_length +
              key;
          normalized[index] =
              0.6 * std::sin(static_cast<double>(head * 13 + query * 7 +
                                                  key * 3 + 1) /
                             29.0);
          expected[index] = std::exp(normalized[index]);
          sum += expected[index];
        }
        for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
          expected[(head * layout.shape.sequence_length + query) *
                       layout.shape.sequence_length +
                   key] /= sum;
        }
      }
    }
    const int input_level = requested_input_level < 0
                                ? environment.parameters->default_encryption_level_
                                : requested_input_level;
    const double input_scale = environment.parameters->GetScale(input_level);
    const auto encrypted = cheddar::transform::EncryptPacked(
        environment, cheddar::transform::PackScores(layout, normalized),
        input_level);
    cheddar::transform::AttentionSoftmax softmax(
        environment.context, *environment.interface, layout);
    softmax.Prepare(input_level, input_scale);
    environment.interface->PrepareRotationKey(softmax.RotationRequests());
    cheddar::transform::AttentionSoftmaxResult result;
    if (benchmark_online) {
      const auto samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs,
          [&] { result = softmax.EvaluateNormalized(encrypted); });
      cheddar::transform::PrintOnlineTiming("attention_softmax", profile_name,
                                             layout.score_cts, samples);
    } else {
      result = softmax.EvaluateNormalized(encrypted);
    }
    const auto expected_packed =
        cheddar::transform::PackScores(layout, expected);
    const auto stats = cheddar::transform::ComparePacked(
        environment, result.output, expected_packed,
        cheddar::transform::ScoreActiveMask(layout));
    const auto trace_exp = cheddar::transform::DecryptReal(
        environment, result.masked_exp.front());
    const auto trace_sum = cheddar::transform::DecryptReal(
        environment, result.normalized_row_sum.front());
    const auto trace_boot = cheddar::transform::DecryptReal(
        environment, result.refreshed_row_sum.front());
    const auto trace_inverse = cheddar::transform::DecryptReal(
        environment, result.reciprocal.front());
    double expected_sum_token0 = 0.0;
    for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
      expected_sum_token0 += std::exp(normalized[key]);
    }
    const double sum_min =
        layout.shape.sequence_length * std::exp(-1.0);
    const double sum_max =
        layout.shape.sequence_length * std::exp(1.0);
    const double expected_normalized_sum =
        2.0 * expected_sum_token0 / (sum_max - sum_min) -
        (sum_max + sum_min) / (sum_max - sum_min);
    double worst_row_sum_error = 0.0;
    for (std::size_t ciphertext = 0; ciphertext < result.output.size();
         ++ciphertext) {
      const auto decoded =
          cheddar::transform::DecryptReal(environment, result.output[ciphertext]);
      const std::size_t active_heads = layout.ActiveScoreHeads(ciphertext);
      for (std::size_t local_head = 0; local_head < active_heads; ++local_head) {
        const std::size_t base = local_head * layout.shape.sequence_length *
                                 layout.shape.sequence_length;
        for (std::size_t query = 0; query < layout.shape.sequence_length;
             ++query) {
          double sum = 0.0;
          for (std::size_t key = 0; key < layout.shape.sequence_length; ++key) {
            sum += decoded[base + key * layout.shape.sequence_length + query];
          }
          worst_row_sum_error =
              std::max(worst_row_sum_error, std::abs(sum - 1.0));
        }
      }
    }
    std::cout << std::scientific
              << "[Verification] component=attention_softmax profile="
              << profile_name << " rmse=" << stats.rmse
              << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " relative_p50=" << stats.relative_p50
              << " relative_p95=" << stats.relative_p95
              << " relative_p99=" << stats.relative_p99
              << " nonfinite=" << stats.nonfinite_count
              << " worst_row_sum_error=" << worst_row_sum_error
              << " input_level=" << result.input_level
              << " output_level=" << result.output_level
              << " internal_bootstraps=" << result.internal_bootstraps
              << " trace_exp_slot0=" << trace_exp[0]
              << " expected_exp_slot0=" << std::exp(normalized[0])
              << " trace_normalized_sum_slot0=" << trace_sum[0]
              << " expected_normalized_sum_slot0="
              << expected_normalized_sum
              << " trace_boot_slot0=" << trace_boot[0]
              << " trace_inverse_slot0=" << trace_inverse[0]
              << " expected_inverse_slot0="
              << 1.0 / expected_sum_token0
              << " masked_level="
              << cheddar::transform::Level(*environment.context,
                                            result.masked_exp.front())
              << " masked_scale=" << result.masked_exp.front().GetScale()
              << " sum_level="
              << cheddar::transform::Level(
                     *environment.context, result.normalized_row_sum.front())
              << " sum_scale="
              << result.normalized_row_sum.front().GetScale()
              << " boot_scale=" << result.refreshed_row_sum.front().GetScale()
              << " parameter_scale_l0="
              << environment.parameters->GetScale(0)
              << " parameter_scale_l13="
              << environment.parameters->GetScale(13)
              << std::endl;
    return stats.nonfinite_count == 0 && stats.max_abs <= 0.01 &&
                   stats.inactive_max_abs <= 0.01 &&
                   worst_row_sum_error <= 0.01
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "attention Softmax failure: " << error.what() << std::endl;
    return 1;
  }
}
