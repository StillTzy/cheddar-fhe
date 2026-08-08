#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "ccmm/ccmm.h"
#include "common/environment.h"
#include "common/timing.h"

namespace {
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
    int input_level = 6;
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
                  << " [--profile NAME] [--input-level L]"
                  << " [--benchmark-online] [--warmup N] [--runs N]"
                  << " [--parameters FILE] [--check-layout]" << std::endl;
        return 2;
      }
    }
    const auto logical = cheddar::transform::PlanTransformerLayout(
        cheddar::transform::CanonicalProfile(profile_name));
    std::cout << "[Layout] component=ccmm profile=" << profile_name
              << " dimension=" << logical.shape.sequence_length
              << " block_k_contract=" << logical.shape.block_k
              << " head_periods=" << logical.shape.num_heads
              << " score_cts=" << logical.score_cts
              << " semantics=full status=PASS" << std::endl;
    if (check_layout) return 0;

    auto environment =
        cheddar::transform::LoadMoeEnvironment(parameter_path);
    const auto layout =
        cheddar::transform::PadLayoutToCryptoSlots(logical, environment);
    const std::size_t hidden_count =
        layout.shape.sequence_length * layout.shape.hidden_size;
    std::vector<double> query(hidden_count);
    std::vector<double> key(hidden_count);
    std::vector<double> value(hidden_count);
    for (std::size_t index = 0; index < hidden_count; ++index) {
      query[index] = 0.04 * std::sin(static_cast<double>(index + 1) / 23.0);
      key[index] = 0.04 * std::cos(static_cast<double>(index + 2) / 31.0);
      value[index] = 0.08 * std::sin(static_cast<double>(index + 5) / 37.0);
    }
    const std::size_t score_count = layout.shape.num_heads *
                                    layout.shape.sequence_length *
                                    layout.shape.sequence_length;
    std::vector<double> probabilities(score_count);
    for (std::size_t head = 0; head < layout.shape.num_heads; ++head) {
      for (std::size_t query_token = 0;
           query_token < layout.shape.sequence_length; ++query_token) {
        double denominator = 0.0;
        for (std::size_t key_token = 0;
             key_token < layout.shape.sequence_length; ++key_token) {
          const double item =
              1.0 + static_cast<double>((head + query_token + key_token) % 7);
          probabilities[(head * layout.shape.sequence_length + query_token) *
                            layout.shape.sequence_length +
                        key_token] = item;
          denominator += item;
        }
        for (std::size_t key_token = 0;
             key_token < layout.shape.sequence_length; ++key_token) {
          probabilities[(head * layout.shape.sequence_length + query_token) *
                            layout.shape.sequence_length +
                        key_token] /= denominator;
        }
      }
    }

    const auto query_ct = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, query,
                                       layout.shape.hidden_size),
        input_level);
    const auto key_ct = cheddar::transform::EncryptPacked(
        environment, cheddar::transform::PackKeyTranspose(layout, key),
        input_level);
    const auto probability_ct = cheddar::transform::EncryptPacked(
        environment, cheddar::transform::PackScores(layout, probabilities),
        input_level);
    const auto value_ct = cheddar::transform::EncryptPacked(
        environment,
        cheddar::transform::PackHidden(layout, value,
                                       layout.shape.hidden_size),
        input_level);

    cheddar::transform::BatchCcmm ccmm(environment.context, layout);
    ccmm.Prepare(input_level);
    environment.interface->PrepareRotationKey(ccmm.RotationRequests());
    std::vector<cheddar::transform::Ct> qk;
    std::vector<cheddar::transform::Ct> soft_v;
    if (benchmark_online) {
      const auto qk_samples = cheddar::transform::MeasureOnlineMilliseconds(
          warmup_runs, measured_runs, [&] {
            qk = ccmm.EvaluateQkTranspose(
                query_ct, key_ct, environment.interface->GetEvkMap());
          });
      cheddar::transform::PrintOnlineTiming("qk_transpose_ccmm", profile_name,
                                             layout.score_cts, qk_samples);
      const auto soft_v_samples =
          cheddar::transform::MeasureOnlineMilliseconds(
              warmup_runs, measured_runs, [&] {
                soft_v = ccmm.EvaluateSoftV(
                    probability_ct, value_ct,
                    environment.interface->GetEvkMap());
              });
      cheddar::transform::PrintOnlineTiming("softmax_v_ccmm", profile_name,
                                             layout.score_cts, soft_v_samples);
    } else {
      qk = ccmm.EvaluateQkTranspose(
          query_ct, key_ct, environment.interface->GetEvkMap());
      soft_v = ccmm.EvaluateSoftV(
          probability_ct, value_ct, environment.interface->GetEvkMap());
    }
    const auto expected_qk = cheddar::transform::PackScores(
        layout,
        cheddar::transform::ApplyQkTransposePlain(query, key, layout));
    const auto expected_soft_v = cheddar::transform::PackHidden(
        layout,
        cheddar::transform::ApplySoftVPlain(probabilities, value, layout),
        layout.shape.hidden_size);
    const auto qk_stats = cheddar::transform::ComparePacked(
        environment, qk, expected_qk,
        cheddar::transform::ScoreActiveMask(layout));
    const auto soft_v_stats = cheddar::transform::ComparePacked(
        environment, soft_v, expected_soft_v,
        cheddar::transform::HiddenActiveMask(layout,
                                             layout.shape.hidden_size));
    PrintStats("qk_transpose_ccmm", qk_stats);
    PrintStats("softmax_v_ccmm", soft_v_stats);
    std::cout << "[Metadata] input_level=" << input_level
              << " output_level=" << ccmm.OutputLevel()
              << " crypto_slots=" << layout.slots
              << " packing="
              << (layout.slots == logical.slots ? "native" : "padded")
              << " full_dimension=true" << std::endl;
    return qk_stats.nonfinite_count == 0 &&
                   soft_v_stats.nonfinite_count == 0 &&
                   qk_stats.max_abs <= 1e-3 &&
                   soft_v_stats.max_abs <= 1e-3 &&
                   qk_stats.inactive_max_abs <= 1e-3 &&
                   soft_v_stats.inactive_max_abs <= 1e-3
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "CCMM failure: " << error.what() << std::endl;
    return 1;
  }
}
