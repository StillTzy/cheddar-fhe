#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "extension/BootParameter.h"
#include "common/layout.h"
#include "routing/routing.h"
#include "routing/routing_frontend.h"

namespace {

using Word = cheddar::moe::RoutingWord;
using Ct = cheddar::Ciphertext<Word>;
using cheddar::BootContext;
using cheddar::BootParameter;
using cheddar::Complex;
using cheddar::Parameter;
using cheddar::Plaintext;
using cheddar::UserInterface;
using cheddar::moe::GateData;
using cheddar::moe::RoutingConfig;
using cheddar::moe::RoutingEngine;
using cheddar::moe::RoutingFrontend;
using cheddar::moe::RoutingFrontendConfig;
using cheddar::moe::RoutingFrontendResult;
using cheddar::moe::RoutingResult;

struct Environment {
  std::unique_ptr<Parameter<Word>> parameters;
  std::shared_ptr<BootContext<Word>> context;
  std::unique_ptr<UserInterface<Word>> interface;
};

Environment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open parameters: " + path);
  const nlohmann::json config = nlohmann::json::parse(stream);
  const double scale =
      std::ldexp(1.0, config.at("log_default_scale").get<int>());
  auto parameters = std::make_unique<Parameter<Word>>(
      config.at("log_degree"), scale, config.at("default_encryption_level"),
      config.at("level_config").get<std::vector<std::pair<int, int>>>(),
      config.at("main_primes").get<std::vector<Word>>(),
      config.at("auxiliary_primes").get<std::vector<Word>>(),
      config.value("terminal_primes", std::vector<Word>{}),
      config.value("additional_base", std::pair<int, int>{0, 0}));
  if (config.contains("dense_hamming_weight")) {
    parameters->SetDenseHammingWeight(config.at("dense_hamming_weight"));
  }
  if (config.contains("sparse_hamming_weight")) {
    parameters->SetSparseHammingWeight(config.at("sparse_hamming_weight"));
  }
  auto context = BootContext<Word>::Create(
      *parameters,
      BootParameter(parameters->max_level_, config.at("num_cts_levels"),
                    config.at("num_stc_levels")));
  auto interface = std::make_unique<UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

Ct EncryptAtLevel(const Environment& environment,
                  const std::vector<Complex>& values, int level) {
  const int fresh_level = environment.parameters->default_encryption_level_;
  Plaintext<Word> plaintext;
  environment.context->encoder_.Encode(
      plaintext, fresh_level, environment.parameters->GetScale(fresh_level),
      values);
  Ct fresh;
  environment.interface->Encrypt(fresh, plaintext);
  if (level == fresh_level) return fresh;
  Ct result;
  environment.context->LevelDown(result, fresh, level);
  return result;
}

std::vector<Complex> Decrypt(const Environment& environment,
                             const Ct& ciphertext) {
  Plaintext<Word> plaintext;
  environment.interface->Decrypt(plaintext, ciphertext);
  std::vector<Complex> values;
  environment.context->encoder_.Decode(values, plaintext);
  return values;
}

struct ErrorStats {
  double rmse = 0.0;
  double mean = 0.0;
  double maximum = 0.0;
  double inactive_maximum = 0.0;
  std::size_t active = 0;
  std::size_t inactive = 0;
  std::size_t nonfinite = 0;
};

ErrorStats CompareLayout(const std::vector<Complex>& actual,
                         const std::vector<double>& expected,
                         const std::vector<std::uint8_t>& active) {
  if (actual.size() != expected.size() || actual.size() != active.size()) {
    throw std::invalid_argument("Verification vector size mismatch");
  }
  ErrorStats result;
  double squared = 0.0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double value = actual[index].real();
    if (!std::isfinite(value)) {
      ++result.nonfinite;
      continue;
    }
    if (active[index]) {
      const double error = std::abs(value - expected[index]);
      result.mean += error;
      squared += error * error;
      result.maximum = std::max(result.maximum, error);
      ++result.active;
    } else {
      result.inactive_maximum =
          std::max(result.inactive_maximum, std::abs(value));
      ++result.inactive;
    }
  }
  if (result.active != 0) {
    result.mean /= result.active;
    result.rmse = std::sqrt(squared / result.active);
  }
  return result;
}

std::vector<double> StableSoftmax(const RoutingFrontendConfig& config,
                                  const std::vector<double>& logits) {
  std::vector<double> result(config.num_slots, 0.0);
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      maximum = std::max(
          maximum, logits[expert * config.GateGroupStride() + token]);
    }
    double sum = 0.0;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t index =
          expert * config.GateGroupStride() + token;
      result[index] = std::exp(logits[index] - maximum);
      sum += result[index];
    }
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      result[expert * config.GateGroupStride() + token] /= sum;
    }
  }
  return result;
}

void PrintStats(const std::string& label, const ErrorStats& stats) {
  std::cout << "[Verification] " << label << " active=" << stats.active
            << " inactive=" << stats.inactive << " rmse=" << std::scientific
            << stats.rmse << " mean_abs=" << stats.mean
            << " max_abs=" << stats.maximum
            << " inactive_max_abs=" << stats.inactive_maximum
            << " nonfinite=" << stats.nonfinite << std::endl;
}

bool VerifyGate(const Environment& environment,
                const RoutingFrontendConfig& config, const GateData& data,
                const RoutingFrontendResult& result) {
  std::vector<std::uint8_t> active(config.num_slots, 0);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      active[expert * config.GateGroupStride() + token] = 1;
    }
  }
  const auto stats = CompareLayout(Decrypt(environment, result.gate_output),
                                   data.gate_reference, active);
  PrintStats("gate", stats);
  const bool pass = stats.nonfinite == 0 && stats.maximum <= 0.2 &&
                    stats.inactive_maximum <= 0.2;
  std::cout << "[Verification] gate_result=" << (pass ? "PASS" : "FAIL")
            << std::endl;
  return pass;
}

bool VerifySoftmax(const Environment& environment,
                   const RoutingFrontendConfig& config,
                   const std::vector<double>& reference,
                   const RoutingFrontendResult& result) {
  const auto actual = Decrypt(environment, result.softmax_output);
  std::vector<std::uint8_t> active(config.num_slots, 0);
  double maximum_sum_error = 0.0;
  double mean_sum_error = 0.0;
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    double sum = 0.0;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      const std::size_t index =
          expert * config.GateGroupStride() + token;
      active[index] = 1;
      sum += actual[index].real();
      minimum = std::min(minimum, actual[index].real());
      maximum = std::max(maximum, actual[index].real());
    }
    const double error = std::abs(sum - 1.0);
    maximum_sum_error = std::max(maximum_sum_error, error);
    mean_sum_error += error;
  }
  mean_sum_error /= config.sequence_length;
  const auto stats = CompareLayout(actual, reference, active);
  PrintStats("softmax_values", stats);
  std::cout << "[Verification] softmax_sum_max_abs=" << maximum_sum_error
            << " softmax_sum_mean_abs=" << mean_sum_error
            << " min=" << minimum << " max=" << maximum << std::endl;
  const bool pass = stats.nonfinite == 0 && maximum_sum_error <= 0.2 &&
                    stats.maximum <= 0.2;
  std::cout << "[Verification] softmax_result="
            << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

bool VerifyCubes(const Environment& environment,
                 const RoutingFrontendConfig& config,
                 const RoutingFrontendResult& result) {
  const auto scores = Decrypt(environment, result.softmax_output);
  bool pass = true;
  for (int ready = 0; ready < 2; ++ready) {
    const auto& ciphertexts = ready ? result.ready_stage1_scores
                                    : result.raw_stage1_scores;
    double maximum_error = 0.0;
    double maximum_inactive = 0.0;
    std::size_t nonfinite = 0;
    for (std::size_t destination = 0; destination < ciphertexts.size();
         ++destination) {
      const auto cube = Decrypt(environment, ciphertexts[destination]);
      std::vector<std::uint8_t> active(config.num_slots, 0);
      std::vector<double> expected(config.num_slots, 0.0);
      for (std::size_t local_block = 0;
           local_block < config.Stage1LogicalBlockCount(destination);
           ++local_block) {
        const std::size_t global_block =
            destination * config.Stage1BlocksPerCiphertext() + local_block;
        const std::size_t first = global_block * config.Stage1BlockSize();
        const std::size_t last =
            std::min(first + config.Stage1BlockSize(), config.num_experts);
        for (std::size_t expert = first; expert < last; ++expert) {
          const std::size_t local_expert = expert - first;
          for (std::size_t token = 0; token < config.sequence_length; ++token) {
            const std::size_t target =
                local_block * config.Stage1BlockSlots() +
                local_expert * config.Stage1BlockSize() *
                    config.sequence_length +
                token;
            active[target] = 1;
            expected[target] =
                scores[expert * config.GateGroupStride() + token].real();
          }
        }
      }
      const auto stats = CompareLayout(cube, expected, active);
      maximum_error = std::max(maximum_error, stats.maximum);
      maximum_inactive =
          std::max(maximum_inactive, stats.inactive_maximum);
      nonfinite += stats.nonfinite;
    }
    const double tolerance = ready ? 0.15 : 0.05;
    const bool stage_pass = nonfinite == 0 && maximum_error <= tolerance &&
                            maximum_inactive <= tolerance;
    std::cout << "[Verification] " << (ready ? "ready_cube" : "raw_cube")
              << " max_abs=" << maximum_error
              << " inactive_max_abs=" << maximum_inactive
              << " nonfinite=" << nonfinite << " result="
              << (stage_pass ? "PASS" : "FAIL") << std::endl;
    pass = pass && stage_pass;
  }
  return pass;
}

std::vector<std::vector<bool>> PlainRouting(
    const RoutingFrontendConfig& config,
    const std::vector<double>& probabilities) {
  std::vector<std::vector<bool>> topk(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      candidates.emplace_back(
          probabilities[expert * config.GateGroupStride() + token], expert);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < config.top_k; ++rank) {
      topk[candidates[rank].second][token] = true;
    }
  }
  const std::size_t top_t =
      cheddar::moe::ComputeCapacity(
          config.top_k, config.sequence_length, config.num_experts,
          {config.capacity_factor_numerator,
           config.capacity_factor_denominator})
          .quotient;
  std::vector<std::vector<bool>> result(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      if (topk[expert][token]) {
        candidates.emplace_back(
            probabilities[expert * config.GateGroupStride() + token], token);
      }
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < std::min(top_t, candidates.size());
         ++rank) {
      result[expert][candidates[rank].second] = true;
    }
  }
  return result;
}

bool VerifyRouting(const Environment& environment,
                   const RoutingFrontendConfig& frontend_config,
                   const RoutingConfig& routing_config,
                   const std::vector<double>& probabilities,
                   const RoutingResult& result) {
  const auto expected = PlainRouting(frontend_config, probabilities);
  std::vector<std::vector<Complex>> masks;
  for (const auto& value : result.rank_masks) {
    masks.push_back(Decrypt(environment, value));
  }
  const std::size_t block_size = routing_config.Stage2BlockSize();
  const std::size_t blocks_per_ct = routing_config.Stage2BlocksPerCiphertext();
  const std::size_t cube_size =
      routing_config.num_experts * block_size * block_size;
  std::size_t false_positive = 0;
  std::size_t false_negative = 0;
  std::size_t nonfinite = 0;
  double maximum_error = 0.0;
  for (std::size_t expert = 0; expert < routing_config.num_experts; ++expert) {
    for (std::size_t token = 0; token < routing_config.sequence_length;
         ++token) {
      const std::size_t block = token / block_size;
      const std::size_t ciphertext = block / blocks_per_ct;
      const std::size_t local_block = block % blocks_per_ct;
      const std::size_t local_token = token % block_size;
      double combined = 0.0;
      for (std::size_t rank = 0; rank < routing_config.TopT(); ++rank) {
        const std::size_t rank_block = rank / block_size;
        const std::size_t local_rank = rank % block_size;
        const std::size_t slot =
            local_block * cube_size + expert * block_size * block_size +
            local_rank * block_size + local_token;
        combined +=
            masks[ciphertext * routing_config.NumRankBlocks() + rank_block]
                 [slot]
                     .real();
      }
      if (!std::isfinite(combined)) {
        ++nonfinite;
        continue;
      }
      const bool actual = combined > 0.3;
      const bool reference = expected[expert][token];
      if (actual && !reference) ++false_positive;
      if (!actual && reference) ++false_negative;
      maximum_error = std::max(
          maximum_error, std::abs(combined - (reference ? 1.0 : 0.0)));
    }
  }
  const bool pass = false_positive == 0 && false_negative == 0 &&
                    nonfinite == 0;
  std::cout << "[Verification] routing false_positive=" << false_positive
            << " false_negative=" << false_negative
            << " nonfinite=" << nonfinite
            << " max_abs=" << maximum_error << " result="
            << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

void PrintMetadata(const Environment& environment, const std::string& label,
                   const Ct& value) {
  const auto np = value.GetNP();
  std::cout << "[Metadata] " << label
            << " level=" << environment.parameters->NPToLevel(np)
            << " scale=" << std::scientific << value.GetScale()
            << " NP(main=" << np.num_main_ << ",ter=" << np.num_ter_
            << ",aux=" << np.num_aux_ << ")" << std::endl;
}

void PrintKeys(const cheddar::EvkRequest& request) {
  std::cout << "[Keys] frontend_unique_rotations=" << request.size()
            << std::endl;
  std::vector<std::pair<int, std::size_t>> histogram;
  for (const auto& [rotation, level] : request) {
    (void)rotation;
    const auto found = std::find_if(
        histogram.begin(), histogram.end(),
        [level](const auto& entry) { return entry.first == level; });
    if (found == histogram.end()) {
      histogram.emplace_back(level, 1);
    } else {
      ++found->second;
    }
  }
  std::sort(histogram.begin(), histogram.end());
  for (const auto& [level, count] : histogram) {
    std::cout << "[Keys] level=" << level << " rotations=" << count
              << std::endl;
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(MOE_PARAMETER_DIR) + "/" +
        cheddar::moe::kDefaultParameterFilename;
    RoutingFrontendConfig config;
    bool check_layout = false;
    bool run_routing = true;
    auto positive = [](const std::string& flag, const char* value) {
      const std::size_t parsed = std::stoull(value);
      if (parsed == 0) throw std::invalid_argument(flag + " must be positive");
      return parsed;
    };
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--input-dim" && index + 1 < argc) {
        config.input_dim = positive(argument, argv[++index]);
      } else if (argument == "--num-experts" && index + 1 < argc) {
        config.num_experts = positive(argument, argv[++index]);
      } else if (argument == "--sequence-length" && index + 1 < argc) {
        config.sequence_length = positive(argument, argv[++index]);
      } else if (argument == "--top-k" && index + 1 < argc) {
        config.top_k = positive(argument, argv[++index]);
      } else if (argument == "--capacity-factor" && index + 1 < argc) {
        const auto factor =
            cheddar::moe::ParseCapacityFactor(argv[++index]);
        config.capacity_factor_numerator = factor.numerator;
        config.capacity_factor_denominator = factor.denominator;
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else if (argument == "--skip-routing") {
        run_routing = false;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--input-dim D]"
                  << " [--num-experts E] [--sequence-length G]"
                  << " [--top-k K] [--capacity-factor CF]"
                  << " [--check-layout] [--skip-routing]" << std::endl;
        return 2;
      }
    }
    const std::size_t model_experts = config.num_experts;
    const auto layout = cheddar::moe::PlanMoeLayout(
        {.sequence_length = config.sequence_length,
         .num_experts = model_experts,
         .top_k = config.top_k,
         .hidden_size = config.input_dim,
         .capacity_factor = {config.capacity_factor_numerator,
                             config.capacity_factor_denominator}},
        cheddar::moe::MoePaddingPolicy::kRouting);
    config.semantic_num_experts = model_experts;
    config.num_experts = layout.num_experts_layout;
    config.Validate();
    std::cout << "Cheddar routing frontend: D=" << config.input_dim
              << " E_model=" << config.SemanticExperts()
              << " E_layout=" << config.num_experts
              << " G=" << config.sequence_length << " K=" << config.top_k
              << " CF=" << config.capacity_factor_numerator << "/"
              << config.capacity_factor_denominator
              << " gate_input_cts=" << config.NumGateInputCiphertexts()
              << " stage1_cts=" << config.NumStage1Ciphertexts()
              << std::endl;
    cheddar::moe::ValidateRoutingFrontendLayout(config);
    std::cout << "[Layout] routing_frontend=PASS" << std::endl;
    if (check_layout) return 0;

    Environment environment = LoadEnvironment(parameter_path);
    GateData data = cheddar::moe::GenerateGateData(config);
    std::vector<Ct> inputs;
    inputs.reserve(data.packed_inputs.size());
    for (const auto& packed : data.packed_inputs) {
      inputs.push_back(
          EncryptAtLevel(environment, packed, config.gate_input_level));
    }

    RoutingFrontend frontend(environment.context, *environment.interface,
                             config);
    frontend.Prepare(data);
    PrintKeys(frontend.RotationRequests());

    std::unique_ptr<RoutingEngine> routing;
    RoutingConfig routing_config;
    if (run_routing) {
      routing_config.sequence_length = config.sequence_length;
      routing_config.num_experts = config.num_experts;
      routing_config.semantic_num_experts = config.SemanticExperts();
      routing_config.top_k = config.top_k;
      routing_config.capacity_factor_numerator =
          config.capacity_factor_numerator;
      routing_config.capacity_factor_denominator =
          config.capacity_factor_denominator;
      routing_config.num_slots = config.num_slots;
      routing_config.stage1_rows = config.stage1_rows;
      routing_config.top_t_override = layout.top_t_model;
      routing_config.Validate();
      routing = std::make_unique<RoutingEngine>(
          environment.context, *environment.interface, routing_config);
      routing->Prepare();
    }

    std::cout << "[Run] warmup_and_state_check=1" << std::endl;
    RoutingFrontendResult first = frontend.Evaluate(inputs);
    std::cout << "[Run] measured_and_state_check=2" << std::endl;
    RoutingFrontendResult second = frontend.Evaluate(inputs);
    const auto first_softmax = Decrypt(environment, first.softmax_output);
    const auto second_softmax = Decrypt(environment, second.softmax_output);
    double repeat_maximum = 0.0;
    for (std::size_t index = 0; index < first_softmax.size(); ++index) {
      repeat_maximum = std::max(
          repeat_maximum,
          std::abs(first_softmax[index].real() - second_softmax[index].real()));
    }
    std::cout << "[Verification] repeated_evaluate_max_abs="
              << repeat_maximum << " result="
              << (repeat_maximum <= 0.15 ? "PASS" : "FAIL") << std::endl;

    const auto reference = StableSoftmax(config, data.gate_reference);
    bool pass = repeat_maximum <= 0.15;
    pass = VerifyGate(environment, config, data, second) && pass;
    pass = VerifySoftmax(environment, config, reference, second) && pass;
    pass = VerifyCubes(environment, config, second) && pass;

    PrintMetadata(environment, "gate_output", second.gate_output);
    PrintMetadata(environment, "softmax_output", second.softmax_output);
    PrintMetadata(environment, "raw_stage1", second.raw_stage1_scores.front());
    PrintMetadata(environment, "ready_stage1",
                  second.ready_stage1_scores.front());
    const auto& timing = second.timing;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "[Timing] gate_matmul_ms=" << timing.gate_matmul_ms
              << " gate_bootstrap_ms=" << timing.gate_bootstrap_ms
              << " softmax_preprocess_ms=" << timing.softmax.preprocess_ms
              << " softmax_exp_ms=" << timing.softmax.exp_ms
              << " softmax_reduce_ms=" << timing.softmax.reduce_ms
              << " softmax_inverse_ms=" << timing.softmax.inverse_ms
              << " softmax_normalize_ms=" << timing.softmax.normalize_ms
              << " softmax_total_ms=" << timing.softmax.total_ms
              << " cube_transform_ms=" << timing.cube_transform_ms
              << " cube_bootstrap_ms=" << timing.cube_bootstrap_ms
              << " frontend_total_ms=" << timing.total_ms << std::endl;
    std::cout << "[Operations] gate_pcmms=" << timing.gate_pcmms
              << " softmax_rotations=" << timing.softmax.rotations
              << " explicit_ct_ct_multiplies="
              << timing.softmax.ct_ct_multiplies
              << " goldschmidt_iterations_per_phase=10"
              << " cube_transforms=" << timing.cube_transforms
              << " total_bootstraps=" << timing.bootstraps
              << " c0=" << second.c0 << std::endl;

    if (routing) {
      std::cout << "[Integration] RoutingEngine Evaluate 1/2" << std::endl;
      (void)routing->Evaluate(first.ready_stage1_scores);
      std::cout << "[Integration] RoutingEngine Evaluate 2/2" << std::endl;
      const RoutingResult routing_result =
          routing->Evaluate(second.ready_stage1_scores);
      PrintMetadata(environment, "rank_masks", routing_result.rank_masks.front());
      PrintMetadata(environment, "scored_masks",
                    routing_result.scored_masks.front());
      pass = VerifyRouting(environment, config, routing_config, reference,
                           routing_result) &&
             pass;
    }
    std::cout << "[Result] " << (pass ? "PASS" : "FAIL") << std::endl;
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_softmax failed: " << error.what() << std::endl;
    return 1;
  }
}
