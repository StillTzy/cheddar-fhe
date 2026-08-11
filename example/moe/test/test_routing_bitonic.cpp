#include "routing/routing_bitonic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/layout.h"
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
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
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
  const std::size_t expert_groups = config.SemanticExperts() / config.top_k;
  const std::size_t occurrences =
      (config.sequence_length + expert_groups - 1) / expert_groups;
  std::size_t selected_modulus = config.top_k * occurrences + 1;
  while (!is_prime(selected_modulus)) ++selected_modulus;
  std::size_t unselected_modulus =
      std::max(config.SemanticExperts(), config.sequence_length) + 1;
  while (!is_prime(unselected_modulus)) ++unselected_modulus;
  std::vector<std::vector<double>> scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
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
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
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

bool Verify(const Environment& environment,
            const cheddar::moe::BitonicRoutingConfig& config,
            const std::vector<std::vector<double>>& scores,
            const cheddar::moe::BitonicRoutingResult& result) {
  const std::size_t no_rank = config.sequence_length;
  std::vector<std::vector<bool>> expected_topk(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  std::vector<std::vector<std::size_t>> expected_rank(
      config.num_experts,
      std::vector<std::size_t>(config.sequence_length, no_rank));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      candidates.emplace_back(scores[expert][token], expert);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < config.top_k; ++rank) {
      expected_topk[candidates[rank].second][token] = true;
    }
  }
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      if (expected_topk[expert][token]) {
        candidates.emplace_back(scores[expert][token], token);
      }
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0;
         rank < std::min(config.TopT(), candidates.size()); ++rank) {
      expected_rank[expert][candidates[rank].second] = rank;
    }
  }

  if (result.rank_masks.size() != config.NumRankCiphertexts() ||
      result.scored_masks.size() != config.NumRankCiphertexts()) {
    std::cerr << "Unexpected Bitonic output ciphertext count" << std::endl;
    return false;
  }
  const auto topk = Decrypt(environment, result.topk_mask);
  std::vector<std::vector<Complex>> rank_values;
  std::vector<std::vector<Complex>> scored_values;
  for (const auto& mask : result.rank_masks) {
    rank_values.push_back(Decrypt(environment, mask));
  }
  for (const auto& mask : result.scored_masks) {
    scored_values.push_back(Decrypt(environment, mask));
  }

  std::size_t topk_errors = 0;
  double topk_max_error = 0.0;
  double topk_padding_max_abs = 0.0;
  const std::size_t cube = config.CubeSlots();
  for (std::size_t slot = 0; slot < config.num_slots; ++slot) {
    bool expected = false;
    if (slot < cube) {
      const std::size_t expert = slot / config.sequence_length;
      const std::size_t token = slot % config.sequence_length;
      expected = expert < config.SemanticExperts() &&
                 expected_topk[expert][token];
    }
    const double actual = topk[slot].real();
    if ((actual > 0.3) != expected) ++topk_errors;
    topk_max_error =
        std::max(topk_max_error, std::abs(actual - (expected ? 1.0 : 0.0)));
    if (slot >= cube || slot / config.sequence_length >=
                            config.SemanticExperts()) {
      topk_padding_max_abs =
          std::max(topk_padding_max_abs, std::abs(actual));
    }
  }

  std::size_t rank_errors = 0;
  std::size_t scored_support_errors = 0;
  double rank_max_error = 0.0;
  double scored_max_error = 0.0;
  double rank_padding_max_abs = 0.0;
  double scored_padding_max_abs = 0.0;
  for (std::size_t rank_ct = 0; rank_ct < rank_values.size(); ++rank_ct) {
    for (std::size_t slot = 0; slot < config.num_slots; ++slot) {
      const std::size_t local_rank = slot / cube;
      const std::size_t within_cube = slot % cube;
      const std::size_t expert = within_cube / config.sequence_length;
      const std::size_t token = within_cube % config.sequence_length;
      const std::size_t rank =
          rank_ct * config.RanksPerCiphertext() + local_rank;
      const bool active_layout =
          local_rank < config.RanksPerCiphertext() && rank < config.TopT() &&
          expert < config.SemanticExperts();
      const bool expected =
          active_layout && expected_rank[expert][token] == rank;
      const double actual_rank = rank_values[rank_ct][slot].real();
      const double actual_score = scored_values[rank_ct][slot].real();
      const double expected_score = expected ? scores[expert][token] : 0.0;
      if ((actual_rank > 0.3) != expected) ++rank_errors;
      if ((actual_score > 0.3) != expected) ++scored_support_errors;
      rank_max_error = std::max(
          rank_max_error,
          std::abs(actual_rank - (expected ? 1.0 : 0.0)));
      scored_max_error = std::max(
          scored_max_error, std::abs(actual_score - expected_score));
      if (!active_layout) {
        rank_padding_max_abs =
            std::max(rank_padding_max_abs, std::abs(actual_rank));
        scored_padding_max_abs =
            std::max(scored_padding_max_abs, std::abs(actual_score));
      }
    }
  }

  std::cout << "[Verification] bitonic topk_errors=" << topk_errors
            << ", rank_errors=" << rank_errors
            << ", scored_support_errors=" << scored_support_errors
            << std::endl;
  std::cout << "[Verification] bitonic topk_max_error=" << topk_max_error
            << ", rank_max_error=" << rank_max_error
            << ", scored_max_error=" << scored_max_error << std::endl;
  std::cout << "[Verification] bitonic topk_padding_max_abs="
            << topk_padding_max_abs
            << ", rank_padding_max_abs=" << rank_padding_max_abs
            << ", scored_padding_max_abs=" << scored_padding_max_abs
            << std::endl;
  return topk_errors == 0 && rank_errors == 0 &&
         scored_support_errors == 0 && topk_max_error < 8e-2 &&
         rank_max_error < 8e-2 && scored_max_error < 8e-2 &&
         topk_padding_max_abs < 8e-2 && rank_padding_max_abs < 8e-2 &&
         scored_padding_max_abs < 8e-2;
}

}  // namespace

int main(int argc, char** argv) {
  cheddar::moe::BitonicRoutingConfig config;
  std::size_t model_experts = config.num_experts;
  std::string capacity_factor = "2";
  std::string parameter_path =
      std::string(MOE_PARAMETER_DIR) + "/" +
      cheddar::moe::kDefaultParameterFilename;
  bool check_layout = false;
  bool random_scores = false;
  bool debug_values = false;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string arg = argv[index];
      auto need = [&](const char* name) -> std::string {
        if (index + 1 >= argc)
          throw std::invalid_argument(std::string("Missing value for ") + name);
        return argv[++index];
      };
      if (arg == "--check-layout") check_layout = true;
      else if (arg == "--debug-values") debug_values = true;
      else if (arg == "--random-scores") random_scores = true;
      else if (arg == "--separated-scores") random_scores = false;
      else if (arg == "--sequence-length")
        config.sequence_length = std::stoull(need("--sequence-length"));
      else if (arg == "--num-experts")
        model_experts = std::stoull(need("--num-experts"));
      else if (arg == "--top-k")
        config.top_k = std::stoull(need("--top-k"));
      else if (arg == "--capacity-factor")
        capacity_factor = need("--capacity-factor");
      else if (arg == "--parameter")
        parameter_path = need("--parameter");
      else
        throw std::invalid_argument("Unknown argument: " + arg);
    }
    const auto factor = cheddar::moe::ParseCapacityFactor(capacity_factor);
    const auto layout = cheddar::moe::PlanBitonicRoutingLayout(
        {.sequence_length = config.sequence_length,
         .num_experts = model_experts,
         .top_k = config.top_k,
         .capacity_factor = factor},
        config.num_slots);
    config.semantic_num_experts = model_experts;
    config.num_experts = layout.moe.num_experts_layout;
    config.capacity_factor_numerator = factor.numerator;
    config.capacity_factor_denominator = factor.denominator;
    config.Validate();
    std::cout << "Cheddar Bitonic routing baseline: sequence_length="
              << config.sequence_length
              << ", E_model=" << config.SemanticExperts()
              << ", E_layout=" << config.num_experts
              << ", K_model=" << config.top_k
              << ", K_network=" << config.TopKNetworkWidth()
              << ", U_model=" << config.TopT()
              << ", U_network=" << config.TopTNetworkWidth()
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
    cheddar::moe::BitonicRoutingDebugHandler debug_handler;
    if (debug_values) {
      debug_handler = [&](const std::string& label, const Ct& value) {
        const auto decoded = Decrypt(environment, value);
        double real_min = std::numeric_limits<double>::infinity();
        double real_max = -std::numeric_limits<double>::infinity();
        double imag_max = 0.0;
        for (const auto& slot : decoded) {
          real_min = std::min(real_min, slot.real());
          real_max = std::max(real_max, slot.real());
          imag_max = std::max(imag_max, std::abs(slot.imag()));
        }
        std::cout << "[Debug] " << label
                  << ", level=" << context.param_.NPToLevel(value.GetNP())
                  << ", scale=" << std::setprecision(17) << value.GetScale()
                  << ", real_min=" << real_min
                  << ", real_max=" << real_max
                  << ", imag_max=" << imag_max << std::endl;
      };
    }
    cheddar::moe::BitonicRoutingEngine engine(
        std::get<1>(environment), *std::get<2>(environment), config,
        std::move(debug_handler));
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
    std::cerr << "test_routing_bitonic failed: " << error.what() << std::endl;
    return 1;
  }
}
