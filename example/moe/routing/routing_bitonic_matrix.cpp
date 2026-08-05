#include "routing_bitonic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "extension/BootParameter.h"

namespace {

using Word = cheddar::moe::RoutingWord;
using Ct = cheddar::Ciphertext<Word>;
using Complex = cheddar::Complex;
using Environment = std::tuple<
    std::unique_ptr<cheddar::Parameter<Word>>,
    std::shared_ptr<cheddar::BootContext<Word>>,
    std::unique_ptr<cheddar::UserInterface<Word>>>;

Environment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open parameter file: " + path);
  const auto config = nlohmann::json::parse(stream);
  const int log_degree = config.at("log_degree");
  const double scale = std::ldexp(1.0, config.at("log_default_scale"));
  const int default_level = config.at("default_encryption_level");
  const int cts_levels = config.at("num_cts_levels");
  const int stc_levels = config.at("num_stc_levels");
  const auto main_primes = config.at("main_primes").get<std::vector<Word>>();
  const auto terminal_primes = config.value("terminal_primes", std::vector<Word>{});
  const auto auxiliary_primes = config.at("auxiliary_primes").get<std::vector<Word>>();
  const auto level_config =
      config.at("level_config").get<std::vector<std::pair<int, int>>>();
  const auto additional_base =
      config.value("additional_base", std::pair<int, int>{0, 0});
  auto parameters = std::make_unique<cheddar::Parameter<Word>>(
      log_degree, scale, default_level, level_config, main_primes,
      auxiliary_primes, terminal_primes, additional_base);
  if (config.contains("dense_hamming_weight")) {
    parameters->SetDenseHammingWeight(config.at("dense_hamming_weight"));
  }
  if (config.contains("sparse_hamming_weight")) {
    parameters->SetSparseHammingWeight(config.at("sparse_hamming_weight"));
  }
  auto context = cheddar::BootContext<Word>::Create(
      *parameters,
      cheddar::BootParameter(parameters->max_level_, cts_levels, stc_levels));
  auto interface = std::make_unique<cheddar::UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

std::vector<std::vector<double>> GenerateScores(
    const cheddar::moe::BitonicRoutingConfig& config, bool random_scores) {
  if (random_scores) {
    std::mt19937 generator(42);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    std::vector<std::vector<double>> scores(
        config.num_experts,
        std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        scores[expert][token] =
            distribution(generator) +
            static_cast<double>(expert * config.sequence_length + token) *
                1e-9;
      }
    }
    return scores;
  }

  auto is_prime = [](std::size_t value) {
    if (value < 2) return false;
    for (std::size_t divisor = 2; divisor * divisor <= value; ++divisor) {
      if (value % divisor == 0) return false;
    }
    return true;
  };
  const std::size_t expert_groups = config.num_experts / config.top_k;
  const std::size_t occurrences =
      (config.sequence_length + expert_groups - 1) / expert_groups;
  std::size_t selected_modulus = config.top_k * occurrences + 1;
  while (!is_prime(selected_modulus)) ++selected_modulus;
  std::size_t unselected_modulus =
      std::max(config.num_experts, config.sequence_length) + 1;
  while (!is_prime(unselected_modulus)) ++unselected_modulus;
  std::vector<std::vector<double>> scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t selected_group = token % expert_groups;
      const std::size_t expert_group = expert / config.top_k;
      if (expert_group == selected_group) {
        const std::size_t occurrence = token / expert_groups;
        const std::size_t local_expert = expert % config.top_k;
        const std::size_t residue =
            (config.top_k * occurrence + occurrences * local_expert) %
            selected_modulus;
        scores[expert][token] =
            0.55 + 0.4 * (static_cast<double>(residue) + 0.5) /
                       static_cast<double>(selected_modulus);
      } else {
        const std::size_t residue =
            (expert + token) % unselected_modulus;
        scores[expert][token] =
            0.05 + 0.2 * (static_cast<double>(residue) + 0.5) /
                       static_cast<double>(unselected_modulus);
      }
    }
  }
  return scores;
}

std::vector<Complex> PackScores(
    const cheddar::moe::BitonicRoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<Complex> message(config.num_slots, Complex{0.0, 0.0});
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      message[expert * config.sequence_length + token] = scores[expert][token];
    }
  }
  return message;
}

Ct Encrypt(const Environment& environment, const std::vector<Complex>& message) {
  auto& parameters = *std::get<0>(environment);
  auto& context = *std::get<1>(environment);
  auto& interface = *std::get<2>(environment);
  cheddar::Plaintext<Word> plaintext;
  context.encoder_.Encode(plaintext, parameters.default_encryption_level_,
                          parameters.GetScale(parameters.default_encryption_level_),
                          message);
  Ct ciphertext;
  interface.Encrypt(ciphertext, plaintext);
  return ciphertext;
}

std::vector<Complex> Decrypt(const Environment& environment, const Ct& ciphertext) {
  cheddar::Plaintext<Word> plaintext;
  std::get<2>(environment)->Decrypt(plaintext, ciphertext);
  std::vector<Complex> message;
  std::get<1>(environment)->encoder_.Decode(message, plaintext);
  return message;
}

bool ParsePositive(const std::string& value, std::size_t& output) {
  try {
    std::size_t consumed = 0;
    const auto parsed = std::stoull(value, &consumed);
    if (parsed == 0 || consumed != value.size()) return false;
    output = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseCapacity(const std::string& value, std::size_t& numerator,
                   std::size_t& denominator) {
  const auto slash = value.find('/');
  if (slash == std::string::npos) return ParsePositive(value, numerator) && (denominator = 1);
  return ParsePositive(value.substr(0, slash), numerator) &&
         ParsePositive(value.substr(slash + 1), denominator);
}

std::vector<std::vector<bool>> Expected(
    const cheddar::moe::BitonicRoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<std::vector<bool>> topk(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      candidates.emplace_back(scores[expert][token], expert);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < config.top_k; ++rank) {
      topk[candidates[rank].second][token] = true;
    }
  }
  std::vector<std::vector<bool>> result(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      if (topk[expert][token]) candidates.emplace_back(scores[expert][token], token);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0;
         rank < std::min(config.TopT(), candidates.size()); ++rank) {
      result[expert][candidates[rank].second] = true;
    }
  }
  return result;
}

bool Verify(const Environment& environment,
            const cheddar::moe::BitonicRoutingConfig& config,
            const std::vector<std::vector<double>>& scores,
            const cheddar::moe::BitonicRoutingResult& result) {
  const auto expected = Expected(config, scores);
  const auto topk = Decrypt(environment, result.topk_mask);
  std::vector<std::vector<Complex>> rank_values;
  for (const auto& mask : result.rank_masks) rank_values.push_back(Decrypt(environment, mask));
  std::size_t topk_errors = 0;
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const bool actual = topk[expert * config.sequence_length + token].real() > 0.3;
      bool expected_topk = false;
      std::vector<std::pair<double, std::size_t>> candidates;
      for (std::size_t e = 0; e < config.num_experts; ++e) candidates.emplace_back(scores[e][token], e);
      std::sort(candidates.begin(), candidates.end(), std::greater<>());
      for (std::size_t rank = 0; rank < config.top_k; ++rank) expected_topk |= candidates[rank].second == expert;
      if (actual != expected_topk) ++topk_errors;
    }
  }
  std::size_t errors = topk_errors;
  const std::size_t cube = config.CubeSlots();
  for (std::size_t rank_ct = 0; rank_ct < rank_values.size(); ++rank_ct) {
    for (std::size_t local = 0; local < config.RanksPerCiphertext(); ++local) {
      const std::size_t rank = rank_ct * config.RanksPerCiphertext() + local;
      if (rank >= config.TopT()) break;
      const auto& values = rank_values[rank_ct];
      for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
        for (std::size_t token = 0; token < config.sequence_length; ++token) {
          const bool actual = values[local * cube + expert * config.sequence_length + token].real() > 0.3;
          bool selected = expected[expert][token];
          std::vector<std::pair<double, std::size_t>> candidates;
          for (std::size_t t = 0; t < config.sequence_length; ++t) {
            if (topk[expert * config.sequence_length + t].real() > 0.3) candidates.emplace_back(scores[expert][t], t);
          }
          std::sort(candidates.begin(), candidates.end(), std::greater<>());
          const bool expected_rank = selected && rank < candidates.size() && candidates[rank].second == token;
          if (actual != expected_rank) ++errors;
        }
      }
    }
  }
  std::cout << "[Verification] bitonic topk_errors=" << topk_errors
            << ", total_errors=" << errors << std::endl;
  return errors == 0;
}

}  // namespace

int main(int argc, char** argv) {
  cheddar::moe::BitonicRoutingConfig config;
  std::string parameter_path =
      std::string(MOE_PARAMETER_DIR) + "/bootparam_40_64bit.json";
  bool check_layout = false;
  bool random_scores = false;
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    auto need = [&](const char* name) -> std::string {
      if (index + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + name);
      return argv[++index];
    };
    if (arg == "--check-layout") check_layout = true;
    else if (arg == "--random-scores") random_scores = true;
    else if (arg == "--separated-scores") random_scores = false;
    else if (arg == "--sequence-length") config.sequence_length = std::stoull(need("--sequence-length"));
    else if (arg == "--num-experts") config.num_experts = std::stoull(need("--num-experts"));
    else if (arg == "--top-k") config.top_k = std::stoull(need("--top-k"));
    else if (arg == "--capacity-factor") {
      if (!ParseCapacity(need("--capacity-factor"), config.capacity_factor_numerator,
                         config.capacity_factor_denominator)) throw std::invalid_argument("Invalid capacity factor");
    } else if (arg == "--parameter") parameter_path = need("--parameter");
    else throw std::invalid_argument("Unknown argument: " + arg);
  }
  try {
    config.Validate();
    std::cout << "Cheddar Bitonic routing baseline: sequence_length="
              << config.sequence_length << ", experts=" << config.num_experts
              << ", top_k=" << config.top_k << ", top_t=" << config.TopT()
              << ", rank_cts=" << config.NumRankCiphertexts()
              << ", scores=" << (random_scores ? "random" : "separated")
              << std::endl;
    if (check_layout) {
      cheddar::moe::ValidateBitonicRoutingLayout(config);
      std::cout << "bitonic routing plaintext layout check: PASS" << std::endl;
      return 0;
    }
    auto environment = LoadEnvironment(parameter_path);
    const auto scores = GenerateScores(config, random_scores);
    const auto message = PackScores(config, scores);
    Ct ciphertext = Encrypt(environment, message);
    auto& context = *std::get<1>(environment);
    cheddar::moe::BitonicRoutingEngine engine(
        std::get<1>(environment), *std::get<2>(environment), config);
    engine.Prepare();
    engine.Bootstrap(ciphertext);
    const auto start = std::chrono::steady_clock::now();
    auto result = engine.Evaluate(ciphertext);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "[Benchmark] bitonic routing seconds=" << std::fixed
              << std::setprecision(6) << elapsed << std::endl;
    std::cout << "[Metadata] rank_masks=" << result.rank_masks.size()
              << ", level=" << context.param_.NPToLevel(result.rank_masks.front().GetNP())
              << ", scored_level=" << context.param_.NPToLevel(result.scored_masks.front().GetNP()) << std::endl;
    return Verify(environment, config, scores, result) ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "routing_bitonic failed: " << error.what() << std::endl;
    return 1;
  }
}
