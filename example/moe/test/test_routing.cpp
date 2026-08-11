#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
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

namespace {

using Word = cheddar::moe::RoutingWord;
using cheddar::BootContext;
using cheddar::BootParameter;
using cheddar::Ciphertext;
using cheddar::Complex;
using cheddar::ContextPtr;
using cheddar::Parameter;
using cheddar::Plaintext;
using cheddar::UserInterface;
using cheddar::moe::RoutingConfig;
using cheddar::moe::RoutingComparisonConfig;
using cheddar::moe::RoutingEngine;
using cheddar::moe::RoutingResult;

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

cheddar::moe::CompositeSignConfig ParseCompositeSignConfig(
    const nlohmann::json& config) {
  cheddar::moe::CompositeSignConfig result;
  result.plain_validation_tolerance =
      config.value("plain_validation_tolerance", 5e-3);
  result.bootstrap_after_stages =
      config.at("bootstrap_after_stages").get<std::vector<std::size_t>>();
  for (const auto& stage : config.at("stages")) {
    result.stages.push_back(
        {stage.at("coefficients").get<std::vector<double>>(),
         stage.at("depth").get<int>()});
  }
  result.Validate();
  return result;
}

RoutingComparisonConfig LoadComparisonConfig(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("Cannot open CMP configuration: " + path);
  }
  const nlohmann::json config = nlohmann::json::parse(stream);
  if (config.at("schema_version").get<int>() != 1) {
    throw std::invalid_argument("Unsupported CMP configuration schema");
  }
  const auto& sites = config.at("sites");
  RoutingComparisonConfig result;
  result.et_pair = ParseCompositeSignConfig(sites.at("et_pair"));
  result.et_topk = ParseCompositeSignConfig(sites.at("et_topk"));
  result.gt_pair = ParseCompositeSignConfig(sites.at("gt_pair"));
  result.gt_indicator = ParseCompositeSignConfig(sites.at("gt_indicator"));
  return result;
}

std::vector<std::vector<double>> GenerateGateScores(
    const RoutingConfig& config, bool separated_scores) {
  std::vector<std::vector<double>> scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  if (separated_scores) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
        scores[expert][token] = 0.05;
      }
      const std::size_t first =
          (token * config.top_k) % config.SemanticExperts();
      const std::size_t token_denominator =
          std::max<std::size_t>(1, config.sequence_length - 1);
      const double selected_score =
          0.70 + 0.25 * static_cast<double>(token) /
                     static_cast<double>(token_denominator);
      for (std::size_t offset = 0; offset < config.top_k; ++offset) {
        scores[(first + offset) % config.SemanticExperts()][token] =
            selected_score;
      }
    }
    return scores;
  }

  std::mt19937 generator(42);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const double unique_offset =
          static_cast<double>(expert * config.sequence_length + token) * 1e-9;
      scores[expert][token] = distribution(generator) + unique_offset;
    }
  }
  return scores;
}

std::vector<std::vector<Complex>> PackStage1(
    const RoutingConfig& config,
    const std::vector<std::vector<double>>& scores) {
  std::vector<std::vector<Complex>> packed(
      config.NumStage1Ciphertexts(),
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    const std::size_t logical_block = expert / config.Stage1BlockSize();
    const std::size_t ciphertext =
        logical_block / config.Stage1BlocksPerCiphertext();
    const std::size_t local_block =
        logical_block % config.Stage1BlocksPerCiphertext();
    const std::size_t local_expert = expert % config.Stage1BlockSize();
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t index =
          local_block * config.Stage1BlockSlots() +
          local_expert * config.Stage1BlockSize() * config.sequence_length +
          token;
      packed[ciphertext][index] = scores[expert][token];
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
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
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
  for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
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

std::string SanitizeLabel(const std::string& label) {
  std::string result;
  bool last_was_separator = false;
  for (const unsigned char character : label) {
    if (std::isalnum(character)) {
      result.push_back(static_cast<char>(character));
      last_was_separator = false;
    } else if (!last_was_separator) {
      result.push_back('_');
      last_was_separator = true;
    }
  }
  while (!result.empty() && result.back() == '_') result.pop_back();
  return result.empty() ? "debug" : result;
}

void PrepareDebugDirectory(const std::string& directory) {
  namespace fs = std::filesystem;
  fs::create_directories(directory);
  for (const auto& entry : fs::directory_iterator(directory)) {
    if (entry.is_regular_file() && entry.path().extension() == ".csv") {
      throw std::runtime_error(
          "Debug result directory already contains CSV files: " + directory);
    }
  }
}

void ExportGateScores(const std::string& directory,
                      const RoutingConfig& config,
                      const std::vector<std::vector<double>>& scores,
                      const std::vector<std::vector<bool>>& expected) {
  const std::filesystem::path path =
      std::filesystem::path(directory) / "gate_scores.csv";
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error("Cannot create debug CSV: " + path.string());
  csv << std::setprecision(17);
  csv << "expert,token,score,final_selected\n";
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      csv << expert << ',' << token << ',' << scores[expert][token] << ','
          << (expected[expert][token] ? 1 : 0) << '\n';
    }
  }
}

void ExportCiphertext(const CryptoEnvironment& environment,
                      const RoutingConfig& config,
                      const std::string& directory, std::size_t& counter,
                      const std::string& label,
                      const Ciphertext<Word>& ciphertext) {
  const auto values = Decrypt(environment, ciphertext);
  std::ostringstream filename;
  filename << std::setw(4) << std::setfill('0') << counter++ << '_'
           << SanitizeLabel(label) << ".csv";
  const std::filesystem::path path =
      std::filesystem::path(directory) / filename.str();
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error("Cannot create debug CSV: " + path.string());

  const bool stage1 = label.rfind("Stage1:", 0) == 0;
  const std::size_t layers =
      stage1 ? config.Stage1BlockSize() : config.num_experts;
  const std::size_t rows =
      stage1 ? config.Stage1BlockSize() : config.Stage2BlockSize();
  const std::size_t columns =
      stage1 ? config.sequence_length : config.Stage2BlockSize();
  const std::size_t cube_size = layers * rows * columns;

  csv << std::setprecision(17);
  csv << "# label," << label << '\n';
  csv << "# level,"
      << environment.parameters->NPToLevel(ciphertext.GetNP()) << '\n';
  csv << "# scale," << ciphertext.GetScale() << '\n';
  csv << "# cube_dims," << layers << ',' << rows << ',' << columns << '\n';
  csv << "slot,cube,layer,row,col,value,imaginary\n";
  for (std::size_t slot = 0; slot < values.size(); ++slot) {
    const std::size_t local = slot % cube_size;
    csv << slot << ',' << slot / cube_size << ','
        << local / (rows * columns) << ',' << (local / columns) % rows
        << ',' << local % columns << ',' << values[slot].real() << ','
        << values[slot].imag() << '\n';
  }
  std::cout << "[Debug] " << label << " -> " << path.string() << std::endl;
}

bool Verify(const CryptoEnvironment& environment, const RoutingConfig& config,
            const std::vector<std::vector<double>>& scores,
            const std::vector<std::vector<bool>>& expected,
            const std::vector<Ciphertext<Word>>& rank_masks,
            const std::vector<Ciphertext<Word>>& scored_masks,
            const std::vector<Ciphertext<Word>>& stage1_selected_scores,
            const std::string& debug_directory) {
  const std::size_t expected_mask_count =
      config.NumStage2Ciphertexts() * config.NumRankBlocks();
  if (rank_masks.size() != expected_mask_count ||
      scored_masks.size() != expected_mask_count ||
      stage1_selected_scores.size() != config.NumStage1Ciphertexts()) {
    std::cerr << "Unexpected mask counts: rank=" << rank_masks.size()
              << ", scored=" << scored_masks.size()
              << ", stage1_selected=" << stage1_selected_scores.size()
              << std::endl;
    return false;
  }

  std::vector<std::vector<Complex>> decoded_rank;
  std::vector<std::vector<Complex>> decoded_scored;
  decoded_rank.reserve(rank_masks.size());
  decoded_scored.reserve(scored_masks.size());
  for (const auto& mask : rank_masks) {
    decoded_rank.push_back(Decrypt(environment, mask));
  }
  for (const auto& mask : scored_masks) {
    decoded_scored.push_back(Decrypt(environment, mask));
  }
  std::vector<std::vector<Complex>> decoded_selected;
  decoded_selected.reserve(stage1_selected_scores.size());
  for (const auto& selected : stage1_selected_scores) {
    decoded_selected.push_back(Decrypt(environment, selected));
  }

  std::vector<std::vector<bool>> stage1_expected(
      config.num_experts,
      std::vector<bool>(config.sequence_length, false));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < config.SemanticExperts(); ++expert) {
      candidates.emplace_back(scores[expert][token], expert);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < config.top_k; ++rank) {
      stage1_expected[candidates[rank].second][token] = true;
    }
  }
  std::size_t selected_support_mismatch = 0;
  double selected_squared_error = 0.0;
  double selected_max_error = 0.0;
  double selected_padding_max_abs = 0.0;
  for (std::size_t expert = 0; expert < config.PaddedExperts(); ++expert) {
    const std::size_t logical_block = expert / config.Stage1BlockSize();
    const std::size_t ciphertext =
        logical_block / config.Stage1BlocksPerCiphertext();
    const std::size_t local_block =
        logical_block % config.Stage1BlocksPerCiphertext();
    const std::size_t local_expert = expert % config.Stage1BlockSize();
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t slot =
          local_block * config.Stage1BlockSlots() +
          local_expert * config.Stage1BlockSize() * config.sequence_length +
          token;
      const double actual = decoded_selected[ciphertext][slot].real();
      if (expert >= config.SemanticExperts()) {
        selected_padding_max_abs =
            std::max(selected_padding_max_abs, std::abs(actual));
        continue;
      }
      const bool selected = stage1_expected[expert][token];
      const double reference = selected ? scores[expert][token] : 0.0;
      if ((actual > 0.3) != selected) ++selected_support_mismatch;
      const double error = std::abs(actual - reference);
      selected_squared_error += error * error;
      selected_max_error = std::max(selected_max_error, error);
    }
  }

  std::size_t correct = 0;
  std::size_t false_positive = 0;
  std::size_t false_negative = 0;
  std::size_t dominant_row_violations = 0;
  std::size_t secondary_rows_above_threshold = 0;
  double max_secondary_row = 0.0;
  std::size_t scored_support_mismatch = 0;
  double squared_error = 0.0;
  double max_error = 0.0;
  double scored_squared_error = 0.0;
  double scored_max_error = 0.0;
  double rank_padding_max_abs = 0.0;
  double scored_padding_max_abs = 0.0;
  const std::size_t block_size = config.Stage2BlockSize();
  const std::size_t blocks_per_ciphertext =
      config.Stage2BlocksPerCiphertext();
  const std::size_t cube_size =
      config.num_experts * block_size * block_size;

  for (std::size_t ciphertext = 0;
       ciphertext < config.NumStage2Ciphertexts(); ++ciphertext) {
    for (std::size_t rank_block = 0;
         rank_block < config.NumRankBlocks(); ++rank_block) {
      const std::size_t output =
          ciphertext * config.NumRankBlocks() + rank_block;
      for (std::size_t slot = 0; slot < config.num_slots; ++slot) {
        const std::size_t local_block = slot / cube_size;
        const std::size_t within_cube = slot % cube_size;
        const std::size_t expert =
            within_cube / (block_size * block_size);
        const std::size_t within_expert =
            within_cube % (block_size * block_size);
        const std::size_t local_rank = within_expert / block_size;
        const std::size_t local_token = within_expert % block_size;
        const std::size_t global_block =
            ciphertext * blocks_per_ciphertext + local_block;
        const std::size_t global_token =
            global_block * block_size + local_token;
        const std::size_t global_rank =
            rank_block * block_size + local_rank;
        const bool active =
            local_block < config.Stage2LogicalBlockCount(ciphertext) &&
            expert < config.SemanticExperts() &&
            global_token < config.sequence_length &&
            global_rank < config.TopT();
        if (active) continue;
        rank_padding_max_abs =
            std::max(rank_padding_max_abs,
                     std::abs(decoded_rank[output][slot].real()));
        scored_padding_max_abs =
            std::max(scored_padding_max_abs,
                     std::abs(decoded_scored[output][slot].real()));
      }
    }
  }
  std::ofstream combined_csv;
  if (!debug_directory.empty()) {
    const auto path = std::filesystem::path(debug_directory) /
                      "routing_mask_combined.csv";
    combined_csv.open(path);
    if (!combined_csv) {
      throw std::runtime_error("Cannot create debug CSV: " + path.string());
    }
    combined_csv << std::setprecision(17);
    combined_csv << "expert,token,block,local_token,combined_value,expected,match\n";
  }

  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t block = token / block_size;
      const std::size_t ciphertext = block / blocks_per_ciphertext;
      const std::size_t local_block = block % blocks_per_ciphertext;
      const std::size_t local_token = token % block_size;
      double combined = 0.0;
      double combined_score = 0.0;
      std::size_t dominant_rows = 0;
      double largest_row = -std::numeric_limits<double>::infinity();
      double second_largest_row = -std::numeric_limits<double>::infinity();
      for (std::size_t rank = 0; rank < config.TopT(); ++rank) {
        const std::size_t rank_block = rank / block_size;
        const std::size_t local_rank = rank % block_size;
        const std::size_t output =
            ciphertext * config.NumRankBlocks() + rank_block;
        const std::size_t index =
            local_block * cube_size + expert * block_size * block_size +
            local_rank * block_size + local_token;
        const double value = decoded_rank[output][index].real();
        combined += value;
        combined_score += decoded_scored[output][index].real();
        if (value > 0.5) ++dominant_rows;
        if (value > largest_row) {
          second_largest_row = largest_row;
          largest_row = value;
        } else if (value > second_largest_row) {
          second_largest_row = value;
        }
      }
      const bool actual = combined > 0.3;
      const bool reference = expected[expert][token];
      const double expected_score = reference ? scores[expert][token] : 0.0;
      if ((combined_score > 0.3) != reference) ++scored_support_mismatch;
      const double scored_error = std::abs(combined_score - expected_score);
      scored_squared_error += scored_error * scored_error;
      scored_max_error = std::max(scored_max_error, scored_error);
      if (dominant_rows != (reference ? 1U : 0U)) {
        ++dominant_row_violations;
      }
      if (second_largest_row > 0.3) ++secondary_rows_above_threshold;
      max_secondary_row = std::max(max_secondary_row, second_largest_row);
      if (combined_csv) {
        combined_csv << expert << ',' << token << ',' << block << ','
                     << local_token << ',' << combined << ','
                     << (reference ? 1 : 0) << ','
                     << (actual == reference ? 1 : 0) << '\n';
      }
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
  const double scored_rmse =
      std::sqrt(scored_squared_error / static_cast<double>(total));
  const double selected_rmse =
      std::sqrt(selected_squared_error / static_cast<double>(total));
  std::cout << "[Verification] accuracy=" << correct << "/" << total
            << " (" << std::fixed << std::setprecision(2)
            << 100.0 * static_cast<double>(correct) / static_cast<double>(total)
            << "%), false_positive=" << false_positive
            << ", false_negative=" << false_negative << std::endl;
  std::cout << "[Verification] dominant_row_violations="
            << dominant_row_violations
            << ", secondary_row_gt_0.3=" << secondary_rows_above_threshold
            << ", max_secondary_row=" << std::scientific
            << max_secondary_row << std::endl;
  std::cout << "[Verification] RMSE=" << std::scientific << rmse
            << ", max_abs_error=" << max_error << std::endl;
  std::cout << "[Verification] scored_support_mismatch="
            << scored_support_mismatch << ", scored_RMSE=" << scored_rmse
            << ", scored_max_abs_error=" << scored_max_error
            << ", rank_padding_max_abs=" << rank_padding_max_abs
            << ", scored_padding_max_abs=" << scored_padding_max_abs
            << std::endl;
  std::cout << "[Verification] selected_support_mismatch="
            << selected_support_mismatch
            << ", selected_weighted_RMSE=" << selected_rmse
            << ", selected_weighted_max_abs_error=" << selected_max_error
            << ", selected_padding_max_abs=" << selected_padding_max_abs
            << std::endl;
  return false_positive == 0 && false_negative == 0 &&
         dominant_row_violations == 0 && scored_support_mismatch == 0 &&
         selected_support_mismatch == 0 && selected_max_error < 8e-2 &&
         selected_padding_max_abs < 8e-2 && rank_padding_max_abs < 8e-2 &&
         scored_padding_max_abs < 8e-2;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(MOE_PARAMETER_DIR) + "/" +
        cheddar::moe::kDefaultParameterFilename;
    std::string comparison_config_path;
    std::string debug_directory;
    std::string debug_filter;
    bool check_layout_only = false;
    bool separated_scores = false;
    std::size_t warmup_runs = 0;
    std::size_t benchmark_runs = 1;
    RoutingConfig config;
    auto parse_positive = [](const std::string& flag,
                             const std::string& value) {
      const std::size_t parsed = std::stoull(value);
      if (parsed == 0) {
        throw std::invalid_argument(flag + " must be positive");
      }
      return parsed;
    };
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--cmp-config" && index + 1 < argc) {
        comparison_config_path = argv[++index];
      } else if (argument == "--sequence-length" && index + 1 < argc) {
        config.sequence_length =
            parse_positive(argument, argv[++index]);
      } else if (argument == "--num-experts" && index + 1 < argc) {
        config.num_experts = parse_positive(argument, argv[++index]);
      } else if (argument == "--top-k" && index + 1 < argc) {
        config.top_k = parse_positive(argument, argv[++index]);
      } else if (argument == "--capacity-factor" && index + 1 < argc) {
        const auto factor =
            cheddar::moe::ParseCapacityFactor(argv[++index]);
        config.capacity_factor_numerator = factor.numerator;
        config.capacity_factor_denominator = factor.denominator;
      } else if (argument == "--warmup-runs" && index + 1 < argc) {
        warmup_runs = parse_positive(argument, argv[++index]);
      } else if (argument == "--runs" && index + 1 < argc) {
        benchmark_runs = parse_positive(argument, argv[++index]);
      } else if (argument == "--debug-dir" && index + 1 < argc) {
        debug_directory = argv[++index];
      } else if (argument == "--debug-filter" && index + 1 < argc) {
        debug_filter = argv[++index];
      } else if (argument == "--check-layout") {
        check_layout_only = true;
      } else if (argument == "--separated-scores") {
        separated_scores = true;
      } else if (argument == "--random-scores") {
        separated_scores = false;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--sequence-length N]"
                  << " [--cmp-config FILE]"
                  << " [--num-experts N] [--top-k N] [--capacity-factor N]"
                  << " [--warmup-runs N] [--runs N] [--debug-dir DIR]"
                  << " [--debug-filter SUBSTRING]"
                  << " [--separated-scores|--random-scores]"
                  << " [--check-layout]"
                  << std::endl;
        return 2;
      }
    }

    if (!comparison_config_path.empty()) {
      config.comparisons = LoadComparisonConfig(comparison_config_path);
    }

    const std::size_t model_experts = config.num_experts;
    const auto layout = cheddar::moe::PlanMoeLayout(
        {.sequence_length = config.sequence_length,
         .num_experts = model_experts,
         .top_k = config.top_k,
         .capacity_factor = {config.capacity_factor_numerator,
                             config.capacity_factor_denominator}},
        cheddar::moe::MoePaddingPolicy::kRouting);
    config.semantic_num_experts = model_experts;
    config.num_experts = layout.num_experts_layout;
    config.top_t_override = layout.top_t_model;
    config.Validate();
    std::cout << "Cheddar MoE comparison-reuse routing: sequence_length="
              << config.sequence_length
              << ", experts_model=" << config.SemanticExperts()
              << ", experts_layout=" << config.num_experts
              << ", top_k_model=" << config.top_k
              << ", top_t_model=" << config.TopT()
              << ", scores="
              << (separated_scores ? "separated" : "random_mt19937_42")
              << std::endl;
    std::cout << "Routing layout: stage1_block=" << config.Stage1BlockSize()
              << ", stage1_blocks_per_ct="
              << config.Stage1BlocksPerCiphertext()
              << ", stage1_cts=" << config.NumStage1Ciphertexts()
              << ", stage2_block=" << config.Stage2BlockSize()
              << ", stage2_blocks_per_ct="
              << config.Stage2BlocksPerCiphertext()
              << ", stage2_cts=" << config.NumStage2Ciphertexts()
              << ", rank_blocks=" << config.NumRankBlocks()
              << std::endl;

    if (check_layout_only) {
      cheddar::moe::ValidateRoutingLayout(config);
      std::cout << "comparison-reuse routing plaintext layout check: PASS"
                << std::endl;
      return 0;
    }

    CryptoEnvironment environment = LoadEnvironment(parameter_path);
    const auto gate_scores = GenerateGateScores(config, separated_scores);
    const auto expected = PlainRoutingReference(config, gate_scores);
    if (!debug_directory.empty()) {
      PrepareDebugDirectory(debug_directory);
      ExportGateScores(debug_directory, config, gate_scores, expected);
      std::cout << "Debug CSV export dir: " << debug_directory << std::endl;
    }
    const auto packed_scores = PackStage1(config, gate_scores);
    std::vector<Ciphertext<Word>> encrypted_scores;
    encrypted_scores.reserve(packed_scores.size());
    for (const auto& packed : packed_scores) {
      encrypted_scores.push_back(Encrypt(environment, packed));
    }

    std::size_t debug_counter = 0;
    auto debug_handler = [&](const std::string& label,
                             const Ciphertext<Word>& ciphertext) {
      if (!debug_directory.empty() &&
          (debug_filter.empty() ||
           label.find(debug_filter) != std::string::npos)) {
        ExportCiphertext(environment, config, debug_directory, debug_counter,
                         label, ciphertext);
      }
    };
    RoutingEngine engine(environment.context, *environment.interface, config,
                         debug_handler);
    engine.Prepare();
    engine.Bootstrap(encrypted_scores);

    for (std::size_t run = 0; run < warmup_runs; ++run) {
      std::cout << "[Benchmark] warmup " << (run + 1) << "/" << warmup_runs
                << std::endl;
      (void)engine.Evaluate(encrypted_scores);
    }

    std::vector<double> samples;
    samples.reserve(benchmark_runs);
    RoutingResult result;
    for (std::size_t run = 0; run < benchmark_runs; ++run) {
      const auto start = std::chrono::steady_clock::now();
      result = engine.Evaluate(encrypted_scores);
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
              .count();
      samples.push_back(elapsed);
      std::cout << "[Benchmark] measured " << (run + 1) << "/"
                << benchmark_runs << " = " << std::fixed
                << std::setprecision(6) << elapsed << " s" << std::endl;
    }
    auto sorted_samples = samples;
    std::sort(sorted_samples.begin(), sorted_samples.end());
    const double median =
        sorted_samples.size() % 2 == 0
            ? 0.5 * (sorted_samples[sorted_samples.size() / 2 - 1] +
                     sorted_samples[sorted_samples.size() / 2])
            : sorted_samples[sorted_samples.size() / 2];
    std::cout << "[Benchmark] routing_only warmup_runs=" << warmup_runs
              << ", measured_runs=" << benchmark_runs
              << ", median_s=" << std::fixed << std::setprecision(6)
              << median << ", min_s=" << sorted_samples.front()
              << ", max_s=" << sorted_samples.back() << std::endl;

    auto print_metadata = [&](const std::string& label,
                              const std::vector<Ciphertext<Word>>& values) {
      const auto np = values.front().GetNP();
      std::cout << "[Metadata] " << label << " count=" << values.size()
                << " level=" << environment.parameters->NPToLevel(np)
                << " scale=" << std::scientific << std::setprecision(12)
                << values.front().GetScale() << " NP(main=" << np.num_main_
                << ",ter=" << np.num_ter_ << ",aux=" << np.num_aux_ << ")"
                << std::endl;
    };
    print_metadata("rank_masks", result.rank_masks);
    print_metadata("scored_masks", result.scored_masks);
    print_metadata("stage1_selected_scores", result.stage1_selected_scores);
    return Verify(environment, config, gate_scores, expected,
                  result.rank_masks, result.scored_masks,
                  result.stage1_selected_scores, debug_directory)
               ? 0
               : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_routing failed: " << error.what()
              << std::endl;
    return 1;
  }
}
