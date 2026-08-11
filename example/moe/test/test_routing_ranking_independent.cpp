#include "routing/routing_naiveblocked.h"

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
#include <tuple>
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
  const double scale = std::ldexp(1.0, config.at("log_default_scale"));
  const int default_level = config.at("default_encryption_level");
  const int cts_levels = config.at("num_cts_levels");
  const int stc_levels = config.at("num_stc_levels");
  const auto main_primes = config.at("main_primes").get<std::vector<Word>>();
  const auto terminal_primes = config.value("terminal_primes", std::vector<Word>{});
  const auto auxiliary_primes = config.at("auxiliary_primes").get<std::vector<Word>>();
  const auto levels =
      config.at("level_config").get<std::vector<std::pair<int, int>>>();
  const auto additional =
      config.value("additional_base", std::pair<int, int>{0, 0});
  auto parameters = std::make_unique<cheddar::Parameter<Word>>(
      config.at("log_degree"), scale, default_level, levels, main_primes,
      auxiliary_primes, terminal_primes, additional);
  if (config.contains("dense_hamming_weight"))
    parameters->SetDenseHammingWeight(config.at("dense_hamming_weight"));
  if (config.contains("sparse_hamming_weight"))
    parameters->SetSparseHammingWeight(config.at("sparse_hamming_weight"));
  auto context = cheddar::BootContext<Word>::Create(
      *parameters,
      cheddar::BootParameter(parameters->max_level_, cts_levels, stc_levels));
  auto interface = std::make_unique<cheddar::UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

std::vector<std::vector<double>> GenerateScores(
    const cheddar::moe::RankingIndependentRoutingConfig& config,
    bool random_scores) {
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

std::vector<std::vector<Complex>> PackScores(
    const cheddar::moe::RankingIndependentRoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<std::vector<Complex>> messages(
      config.num_stage1_cts,
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  const std::size_t layer_stride =
      config.num_experts * config.stage1_tokens_per_ct;
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    const std::size_t ciphertext = token / config.stage1_tokens_per_ct;
    const std::size_t local_token = token % config.stage1_tokens_per_ct;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      messages[ciphertext][expert * layer_stride + local_token] =
          scores[expert][token];
    }
  }
  return messages;
}

Ct Encrypt(const Environment& environment, const std::vector<Complex>& message) {
  auto& parameters = *std::get<0>(environment);
  auto& context = *std::get<1>(environment);
  cheddar::Plaintext<Word> plaintext;
  context.encoder_.Encode(plaintext, parameters.default_encryption_level_,
                          parameters.GetScale(parameters.default_encryption_level_),
                          message);
  Ct ciphertext;
  std::get<2>(environment)->Encrypt(ciphertext, plaintext);
  return ciphertext;
}

std::vector<Complex> Decrypt(const Environment& environment, const Ct& ciphertext) {
  cheddar::Plaintext<Word> plaintext;
  std::get<2>(environment)->Decrypt(plaintext, ciphertext);
  std::vector<Complex> message;
  std::get<1>(environment)->encoder_.Decode(message, plaintext);
  return message;
}

std::vector<std::vector<int>> ExpectedRanks(
    const cheddar::moe::RankingIndependentRoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<std::vector<bool>> topk(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert)
      candidates.emplace_back(scores[expert][token], expert);
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < config.top_k; ++rank)
      topk[candidates[rank].second][token] = true;
  }
  std::vector<std::vector<int>> ranks(
      config.num_experts, std::vector<int>(config.TopT(), -1));
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token)
      if (topk[expert][token]) candidates.emplace_back(scores[expert][token], token);
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0;
         rank < std::min(config.TopT(), candidates.size()); ++rank)
      ranks[expert][rank] = static_cast<int>(candidates[rank].second);
  }
  return ranks;
}

bool Verify(const Environment& environment,
            const cheddar::moe::RankingIndependentRoutingConfig& config,
            const std::vector<std::vector<double>>& scores,
            const cheddar::moe::RankingIndependentRoutingResult& result) {
  if (result.rank_masks.size() != config.num_stage2_cts ||
      result.scored_masks.size() != config.num_stage2_cts) return false;
  const auto expected = ExpectedRanks(config, scores);
  std::vector<std::vector<Complex>> masks;
  std::vector<std::vector<Complex>> scored;
  for (const auto& value : result.rank_masks) masks.push_back(Decrypt(environment, value));
  for (const auto& value : result.scored_masks) scored.push_back(Decrypt(environment, value));
  const std::size_t layer_stride = config.sequence_length * config.sequence_length;
  std::size_t support_errors = 0;
  double max_rank_error = 0.0;
  double max_scored_error = 0.0;
  double padding_max_abs = 0.0;
  for (std::size_t ciphertext = 0; ciphertext < masks.size(); ++ciphertext) {
    for (std::size_t slot = 0; slot < config.num_slots; ++slot) {
      const std::size_t local_expert = slot / layer_stride;
      const std::size_t within_expert = slot % layer_stride;
      const std::size_t rank = within_expert / config.sequence_length;
      const std::size_t token = within_expert % config.sequence_length;
      const std::size_t expert =
          ciphertext * config.stage2_experts_per_ct + local_expert;
      const bool expected_mask =
          expert < config.num_experts && rank < config.TopT() &&
          expected[expert][rank] == static_cast<int>(token);
      const double actual_rank = masks[ciphertext][slot].real();
      const double actual_scored = scored[ciphertext][slot].real();
      const bool actual_mask = actual_rank > 0.3;
        if (actual_mask != expected_mask) ++support_errors;
      const double rank_reference = expected_mask ? 1.0 : 0.0;
      const double scored_reference =
          expected_mask && expert < config.SemanticExperts()
              ? scores[expert][token]
              : 0.0;
      max_rank_error =
          std::max(max_rank_error, std::abs(actual_rank - rank_reference));
      max_scored_error = std::max(
          max_scored_error, std::abs(actual_scored - scored_reference));
      if (expert >= config.SemanticExperts() || rank >= config.TopT()) {
        padding_max_abs = std::max(
            padding_max_abs,
            std::max(std::abs(actual_rank), std::abs(actual_scored)));
      }
    }
  }
  std::cout << "[Verification] ranking-independent support_errors="
            << support_errors << ", max_rank_error=" << std::scientific
            << max_rank_error << ", max_scored_error=" << max_scored_error
            << ", padding_max_abs=" << padding_max_abs << std::endl;
  return support_errors == 0 && max_rank_error < 0.3 &&
         max_scored_error < 0.3 && padding_max_abs < 0.3;
}

}  // namespace

int main(int argc, char** argv) {
  cheddar::moe::RankingIndependentRoutingConfig config;
  std::size_t model_experts = config.num_experts;
  std::string capacity_factor = "2";
  std::string parameter_path =
      std::string(MOE_PARAMETER_DIR) + "/" +
      cheddar::moe::kDefaultParameterFilename;
  bool check_layout = false;
  bool random_scores = false;
  try {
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
      else if (arg == "--num-experts") model_experts = std::stoull(need("--num-experts"));
      else if (arg == "--top-k") config.top_k = std::stoull(need("--top-k"));
      else if (arg == "--capacity-factor")
        capacity_factor = need("--capacity-factor");
      else if (arg == "--parameter") parameter_path = need("--parameter");
      else throw std::invalid_argument("Unknown argument: " + arg);
    }
    const auto factor = cheddar::moe::ParseCapacityFactor(capacity_factor);
    const auto layout = cheddar::moe::PlanRankingIndependentRoutingLayout(
        {.sequence_length = config.sequence_length,
         .num_experts = model_experts,
         .top_k = config.top_k,
         .capacity_factor = factor},
        1U << 15);
    config.semantic_num_experts = model_experts;
    config.num_experts = layout.moe.num_experts_layout;
    config.capacity_factor_numerator = factor.numerator;
    config.capacity_factor_denominator = factor.denominator;
    config.Init(1U << 15);
    std::cout << "Cheddar ranking-independent routing baseline (naiveblocked): sequence_length="
              << config.sequence_length
              << ", E_model=" << config.SemanticExperts()
              << ", E_layout=" << config.num_experts
              << ", K_model=" << config.top_k
              << ", U_model=" << config.TopT()
              << ", stage1_cts=" << config.num_stage1_cts
              << ", stage2_cts=" << config.num_stage2_cts
              << ", scores=" << (random_scores ? "random" : "separated")
              << std::endl;
    if (check_layout) {
      cheddar::moe::ValidateRankingIndependentRoutingLayout(config);
      std::cout << "ranking-independent routing plaintext layout check: PASS" << std::endl;
      return 0;
    }
    auto environment = LoadEnvironment(parameter_path);
    const auto scores = GenerateScores(config, random_scores);
    const auto packed = PackScores(config, scores);
    std::vector<Ct> encrypted;
    for (const auto& message : packed) encrypted.push_back(Encrypt(environment, message));
    auto& context = *std::get<1>(environment);
    cheddar::moe::RankingIndependentRoutingEngine engine(
        std::get<1>(environment), *std::get<2>(environment), config);
    engine.Prepare();
    engine.Bootstrap(encrypted);
    const auto start = std::chrono::steady_clock::now();
    auto result = engine.Evaluate(encrypted);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "[Benchmark] ranking-independent routing seconds="
              << std::fixed << std::setprecision(6) << elapsed << std::endl;
    std::cout << "[Metadata] rank_masks=" << result.rank_masks.size()
              << ", level=" << context.param_.NPToLevel(result.rank_masks.front().GetNP())
              << ", scored_level=" << context.param_.NPToLevel(result.scored_masks.front().GetNP())
              << std::endl;
    return Verify(environment, config, scores, result) ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_routing_ranking_independent failed: " << error.what()
              << std::endl;
    return 1;
  }
}
