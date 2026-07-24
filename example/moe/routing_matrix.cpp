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

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "extension/BootParameter.h"
#include "routing.h"

namespace {

using Word = std::uint32_t;
using cheddar::BootContext;
using cheddar::BootParameter;
using cheddar::Ciphertext;
using cheddar::Complex;
using cheddar::ContextPtr;
using cheddar::Parameter;
using cheddar::Plaintext;
using cheddar::UserInterface;
using cheddar::moe::RoutingConfig;
using cheddar::moe::RoutingEngine;

struct CryptoEnvironment {
  std::unique_ptr<Parameter<Word>> parameters;
  std::shared_ptr<BootContext<Word>> context;
  std::unique_ptr<UserInterface<Word>> interface;
};

CryptoEnvironment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("Cannot open parameter file: " + path);
  }
  const nlohmann::json config = nlohmann::json::parse(stream);

  const int log_degree = config.at("log_degree");
  const int log_default_scale = config.at("log_default_scale");
  const double default_scale = std::ldexp(1.0, log_default_scale);
  const int default_encryption_level = config.at("default_encryption_level");
  const int num_cts_levels = config.at("num_cts_levels");
  const int num_stc_levels = config.at("num_stc_levels");

  const std::vector<Word> main_primes =
      config.at("main_primes").get<std::vector<Word>>();
  const std::vector<Word> terminal_primes =
      config.value("terminal_primes", std::vector<Word>{});
  const std::vector<Word> auxiliary_primes =
      config.at("auxiliary_primes").get<std::vector<Word>>();
  const std::vector<std::pair<int, int>> level_config =
      config.at("level_config").get<std::vector<std::pair<int, int>>>();
  const std::pair<int, int> additional_base =
      config.value("additional_base", std::pair<int, int>{0, 0});

  auto parameters = std::make_unique<Parameter<Word>>(
      log_degree, default_scale, default_encryption_level, level_config,
      main_primes, auxiliary_primes, terminal_primes, additional_base);
  if (config.contains("dense_hamming_weight")) {
    parameters->SetDenseHammingWeight(config.at("dense_hamming_weight"));
  }
  if (config.contains("sparse_hamming_weight")) {
    parameters->SetSparseHammingWeight(config.at("sparse_hamming_weight"));
  }

  auto context = BootContext<Word>::Create(
      *parameters,
      BootParameter(parameters->max_level_, num_cts_levels, num_stc_levels));
  auto interface = std::make_unique<UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

std::vector<std::vector<double>> GenerateGateScores(
    const RoutingConfig& config) {
  std::mt19937 generator(42);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);
  std::vector<std::vector<double>> scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const double unique_offset =
          static_cast<double>(expert * config.sequence_length + token) * 1e-9;
      scores[expert][token] = distribution(generator) + unique_offset;
    }
  }
  return scores;
}

std::vector<Complex> PackStage1(
    const RoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<Complex> packed(config.num_slots, Complex{0.0, 0.0});
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t index =
          expert * config.stage1_rows * config.sequence_length + token;
      packed[index] = scores[expert][token];
    }
  }
  return packed;
}

std::vector<std::vector<bool>> PlainRoutingReference(
    const RoutingConfig& config,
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
      if (topk[expert][token]) {
        candidates.emplace_back(scores[expert][token], token);
      }
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    const std::size_t selected = std::min(config.TopT(), candidates.size());
    for (std::size_t rank = 0; rank < selected; ++rank) {
      result[expert][candidates[rank].second] = true;
    }
  }
  return result;
}

Ciphertext<Word> Encrypt(const CryptoEnvironment& environment,
                         const std::vector<Complex>& message) {
  Plaintext<Word> plaintext;
  const int level = environment.parameters->default_encryption_level_;
  const double scale = environment.parameters->GetScale(level);
  environment.context->encoder_.Encode(plaintext, level, scale, message);
  Ciphertext<Word> ciphertext;
  environment.interface->Encrypt(ciphertext, plaintext);
  return ciphertext;
}

std::vector<Complex> Decrypt(const CryptoEnvironment& environment,
                             const Ciphertext<Word>& ciphertext) {
  Plaintext<Word> plaintext;
  environment.interface->Decrypt(plaintext, ciphertext);
  std::vector<Complex> message;
  environment.context->encoder_.Decode(message, plaintext);
  return message;
}

bool Verify(const CryptoEnvironment& environment, const RoutingConfig& config,
            const std::vector<std::vector<bool>>& expected,
            const std::vector<Ciphertext<Word>>& rank_masks) {
  if (rank_masks.size() != config.NumStage2Blocks()) {
    std::cerr << "Unexpected rank-mask count: " << rank_masks.size()
              << std::endl;
    return false;
  }

  std::vector<std::vector<Complex>> decoded;
  decoded.reserve(rank_masks.size());
  for (const auto& mask : rank_masks) decoded.push_back(Decrypt(environment, mask));

  std::size_t correct = 0;
  std::size_t false_positive = 0;
  std::size_t false_negative = 0;
  double squared_error = 0.0;
  double max_error = 0.0;
  const std::size_t block_size = config.stage2_block_size;

  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t block = token / block_size;
      const std::size_t local_token = token % block_size;
      double combined = 0.0;
      for (std::size_t rank = 0; rank < config.TopT(); ++rank) {
        const std::size_t index =
            expert * block_size * block_size + rank * block_size + local_token;
        combined += decoded[block][index].real();
      }
      const bool actual = combined > 0.3;
      const bool reference = expected[expert][token];
      const double error = std::abs(combined - (reference ? 1.0 : 0.0));
      squared_error += error * error;
      max_error = std::max(max_error, error);
      if (actual == reference) {
        ++correct;
      } else if (actual) {
        ++false_positive;
      } else {
        ++false_negative;
      }
    }
  }

  const std::size_t total = config.num_experts * config.sequence_length;
  const double rmse = std::sqrt(squared_error / static_cast<double>(total));
  std::cout << "[Verification] accuracy=" << correct << "/" << total
            << " (" << std::fixed << std::setprecision(2)
            << 100.0 * static_cast<double>(correct) / static_cast<double>(total)
            << "%), false_positive=" << false_positive
            << ", false_negative=" << false_negative << std::endl;
  std::cout << "[Verification] RMSE=" << std::scientific << rmse
            << ", max_abs_error=" << max_error << std::endl;
  return false_positive == 0 && false_negative == 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(MOE_PARAMETER_DIR) + "/bootparam_30.json";
    bool check_layout_only = false;
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--check-layout") {
        check_layout_only = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--check-layout]"
                  << std::endl;
        return 2;
      }
    }

    RoutingConfig config;
    config.Validate();
    std::cout << "Cheddar MoE routing_matrix: sequence_length="
              << config.sequence_length << ", experts=" << config.num_experts
              << ", top_k=" << config.top_k << ", top_t=" << config.TopT()
              << std::endl;

    if (check_layout_only) {
      cheddar::moe::ValidateRoutingLayout(config);
      std::cout << "routing_matrix plaintext layout check: PASS" << std::endl;
      return 0;
    }

    CryptoEnvironment environment = LoadEnvironment(parameter_path);
    const auto gate_scores = GenerateGateScores(config);
    const auto expected = PlainRoutingReference(config, gate_scores);
    Ciphertext<Word> encrypted_scores =
        Encrypt(environment, PackStage1(config, gate_scores));

    RoutingEngine engine(environment.context, *environment.interface, config);
    engine.Prepare();
    engine.Bootstrap(encrypted_scores);

    const auto start = std::chrono::steady_clock::now();
    const auto result = engine.Evaluate(encrypted_scores);
    const double elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
    std::cout << "routing_matrix wall_time=" << std::fixed
              << std::setprecision(3) << elapsed << " s" << std::endl;

    return Verify(environment, config, expected, result.rank_masks) ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "routing_matrix failed: " << error.what() << std::endl;
    return 1;
  }
}
