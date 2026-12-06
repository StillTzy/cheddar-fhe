#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "combine/combine.h"
#include "combine/combine_ccmm.h"
#include "combine/combine_dense.h"
#include "combine/combine_naive.h"
#include "common/layout.h"
#include "extension/BootParameter.h"
#include "routing/routing.h"

namespace {

using Word = cheddar::moe::RoutingWord;
using Complex = cheddar::Complex;
using Ct = cheddar::Ciphertext<Word>;
using Config = cheddar::moe::CombineConfig;
using Assignment = std::vector<std::vector<int>>;

std::size_t ActiveExperts(const Config& config) {
  return config.num_experts_model == 0 ? config.num_experts
                                       : config.num_experts_model;
}

std::size_t ActiveTopK(const Config& config) {
  return config.top_k_model == 0 ? config.top_k : config.top_k_model;
}

std::size_t ActiveTopT(const Config& config) {
  return config.top_t_model == 0 ? config.top_t : config.top_t_model;
}

struct Environment {
  std::unique_ptr<cheddar::Parameter<Word>> parameter;
  std::shared_ptr<cheddar::BootContext<Word>> context;
  std::unique_ptr<cheddar::UserInterface<Word>> interface;
};

Environment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open parameter file: " + path);
  const auto json = nlohmann::json::parse(stream);
  const int log_degree = json.at("log_degree");
  const double scale = std::ldexp(1.0, json.at("log_default_scale").get<int>());
  const int default_level = json.at("default_encryption_level");
  auto parameter = std::make_unique<cheddar::Parameter<Word>>(
      log_degree, scale, default_level,
      json.at("level_config").get<std::vector<std::pair<int, int>>>(),
      json.at("main_primes").get<std::vector<Word>>(),
      json.at("auxiliary_primes").get<std::vector<Word>>(),
      json.value("terminal_primes", std::vector<Word>{}),
      json.value("additional_base", std::pair<int, int>{0, 0}));
  if (json.contains("dense_hamming_weight")) {
    parameter->SetDenseHammingWeight(json.at("dense_hamming_weight"));
  }
  if (json.contains("sparse_hamming_weight")) {
    parameter->SetSparseHammingWeight(json.at("sparse_hamming_weight"));
  }
  auto context = cheddar::BootContext<Word>::Create(
      *parameter,
      cheddar::BootParameter(parameter->max_level_,
                             json.at("num_cts_levels"),
                             json.at("num_stc_levels")));
  auto interface = std::make_unique<cheddar::UserInterface<Word>>(context);
  return {std::move(parameter), std::move(context), std::move(interface)};
}

Ct EncryptAt(const Environment& env, const std::vector<Complex>& message,
             int level, double scale) {
  cheddar::Plaintext<Word> plaintext;
  env.context->encoder_.Encode(plaintext, level, scale, message);
  Ct ciphertext;
  env.interface->Encrypt(ciphertext, plaintext);
  return ciphertext;
}

Ct EncryptDefault(const Environment& env,
                  const std::vector<Complex>& message) {
  const int level = env.parameter->default_encryption_level_;
  return EncryptAt(env, message, level, env.parameter->GetScale(level));
}

void LevelDown(const Environment& env, std::vector<Ct>& values, int level) {
  for (auto& value : values) {
    if (env.parameter->NPToLevel(value.GetNP()) < level) {
      throw std::invalid_argument("Cannot raise expert-output ciphertext level");
    }
    if (env.parameter->NPToLevel(value.GetNP()) != level) {
      Ct lowered;
      env.context->LevelDown(lowered, value, level);
      value = std::move(lowered);
    }
  }
}

std::vector<Complex> Decrypt(const Environment& env, const Ct& ciphertext) {
  cheddar::Plaintext<Word> plaintext;
  env.interface->Decrypt(plaintext, ciphertext);
  std::vector<Complex> result;
  env.context->encoder_.Decode(result, plaintext);
  return result;
}

void PrintMetadata(const std::string& label, const Environment& env,
                   const std::vector<Ct>& values) {
  if (values.empty()) {
    std::cout << "[Metadata] " << label << " count=0" << std::endl;
    return;
  }
  const auto np = values.front().GetNP();
  std::cout << "[Metadata] " << label << " count=" << values.size()
            << " level=" << env.parameter->NPToLevel(np)
            << " scale=" << std::scientific << std::setprecision(12)
            << values.front().GetScale() << " NP(main=" << np.num_main_
            << ",ter=" << np.num_ter_ << ",aux=" << np.num_aux_ << ")"
            << std::endl;
}

std::string Sanitize(std::string label) {
  for (char& character : label) {
    if (!std::isalnum(static_cast<unsigned char>(character))) character = '_';
  }
  return label;
}

class DebugRecorder {
 public:
  DebugRecorder(std::filesystem::path root, const Environment& env)
      : root_(std::move(root)), env_(env) {
    if (std::filesystem::exists(root_)) {
      for (const auto& entry :
           std::filesystem::recursive_directory_iterator(root_)) {
        if (entry.is_regular_file() && entry.path().extension() == ".csv") {
          throw std::runtime_error("Refusing to overwrite debug CSV in " +
                                   root_.string());
        }
      }
    } else {
      std::filesystem::create_directories(root_);
    }
    manifest_.open(root_ / "manifest.csv");
    if (!manifest_) throw std::runtime_error("Cannot create debug manifest");
    manifest_ << "label,file,kind,level,scale,np_main,np_ter,np_aux,min,max,"
                 "nonzero_count,value_count\n";
  }

  cheddar::moe::CombineDebugHandler Handler() {
    return [this](const std::string& label, const Ct& value) {
      RecordCiphertext(label, value);
    };
  }

  void RecordCiphertext(const std::string& label, const Ct& value) {
    if (!seen_.insert(label).second) return;
    const auto decoded = Decrypt(env_, value);
    const std::string filename = Sanitize(label) + ".csv";
    std::ofstream csv(root_ / filename);
    if (!csv) throw std::runtime_error("Cannot create debug ciphertext CSV");
    csv << std::setprecision(17) << "slot,value\n";
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    std::size_t nonzero = 0;
    for (std::size_t slot = 0; slot < decoded.size(); ++slot) {
      const double real = decoded[slot].real();
      csv << slot << ',' << real << '\n';
      minimum = std::min(minimum, real);
      maximum = std::max(maximum, real);
      nonzero += std::abs(real) > 1e-6;
    }
    const auto np = value.GetNP();
    manifest_ << label << ',' << filename << ",ciphertext,"
              << env_.parameter->NPToLevel(np) << ',' << value.GetScale() << ','
              << np.num_main_ << ',' << np.num_ter_ << ',' << np.num_aux_ << ','
              << minimum << ',' << maximum << ',' << nonzero << ','
              << decoded.size() << '\n';
    manifest_.flush();
  }

  void RecordCiphertexts(const std::string& label,
                         const std::vector<Ct>& values) {
    for (std::size_t index = 0; index < values.size(); ++index) {
      RecordCiphertext(label + "_ct" + std::to_string(index), values[index]);
    }
  }

  void RecordLogical(const std::string& label, const Config& config,
                     const std::vector<double>& values) {
    if (!seen_.insert(label).second) return;
    const std::string filename = Sanitize(label) + ".csv";
    std::ofstream csv(root_ / filename);
    if (!csv) throw std::runtime_error("Cannot create debug logical CSV");
    csv << std::setprecision(17) << "token,dim,value\n";
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    std::size_t nonzero = 0;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const double value = values[token * config.hidden_size + dim];
        csv << token << ',' << dim << ',' << value << '\n';
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        nonzero += std::abs(value) > 1e-6;
      }
    }
    manifest_ << label << ',' << filename << ",logical,-1,0,0,0,0,"
              << minimum << ',' << maximum << ',' << nonzero << ','
              << values.size() << '\n';
    manifest_.flush();
  }

  void RecordRoutingPlain(
      const Config& config, const Assignment& assignment,
      const std::vector<std::vector<double>>& weights,
      const std::vector<std::vector<double>>& selected,
      const std::vector<std::vector<double>>& gate_scores) {
    std::ofstream csv(root_ / "plaintext_routing.csv");
    if (!csv) throw std::runtime_error("Cannot create routing debug CSV");
    csv << std::setprecision(17)
        << "expert,rank,token,stage2_weight,stage1_selected,gate_score\n";
    for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
      for (std::size_t rank = 0; rank < config.top_t; ++rank) {
        const int token = assignment[expert][rank];
        const double selected_value =
            token >= 0 ? selected[expert][static_cast<std::size_t>(token)] : 0.0;
        const double gate = gate_scores.empty() || token < 0
                                ? 0.0
                                : gate_scores[expert][token];
        csv << expert << ',' << rank << ',' << token << ','
            << weights[expert][rank] << ',' << selected_value << ',' << gate
            << '\n';
      }
    }
    manifest_ << "plaintext_routing,plaintext_routing.csv,plaintext,-1,0,0,0,0,"
                 "0,0,0,"
              << config.num_experts * config.top_t << '\n';
    manifest_.flush();
  }

 private:
  std::filesystem::path root_;
  const Environment& env_;
  std::ofstream manifest_;
  std::set<std::string> seen_;
};

void PrintRequests(const std::string& label,
                   const cheddar::EvkRequest& requests) {
  std::map<int, std::size_t> histogram;
  for (const auto& [rotation, level] : requests) {
    if (rotation != 0) ++histogram[level];
  }
  std::cout << "[Keys] " << label << " unique_rotation_steps="
            << requests.size() << " requests_by_level=";
  for (const auto& [level, count] : histogram) {
    std::cout << "L" << level << ':' << count << ' ';
  }
  std::cout << std::endl;
}

void MergeRequests(cheddar::EvkRequest& destination,
                   const cheddar::EvkRequest& source) {
  for (const auto& [rotation, level] : source) {
    destination.AddRequest(rotation, level);
  }
}

void PrintFlow(const std::string& method, const Config& config,
               int input_level, int output_level, bool independent_jkls = false) {
  if (method == "rotacc") {
    const std::size_t rows = config.num_c_blocks * config.block_size *
                             config.num_experts * config.num_r_blocks;
    std::cout << "[Flow] rotacc transpose_apply="
              << config.num_mask_cts * config.num_r_blocks
              << " row_extract=" << rows
              << " score_tile=" << rows
              << " cipher_mul="
              << rows * config.expert_layout.num_dimension_shards
              << " rank_reduce="
              << rows * config.expert_layout.num_dimension_shards
              << std::endl;
    std::cout << "[LevelPlan] rotacc scored=L" << input_level;
    if (input_level == 3) {
      std::cout << " fused_transpose_extract=L" << input_level - 1;
    } else {
      std::cout << " transpose=L" << input_level - 1
                << " row_extract=L" << input_level - 2;
    }
    std::cout << " cipher_mul=L" << output_level + 1
              << " output=L" << output_level << std::endl;
  } else if (method == "naive") {
    const std::size_t operations = config.NumNaiveOutputCiphertexts() *
                                   config.top_t * config.num_experts;
    std::cout << "[Flow] naive transpose_apply="
              << config.num_mask_cts * config.num_r_blocks
              << " extract_apply=" << operations
              << " broadcast=" << operations
              << " cipher_mul=" << operations << std::endl;
    std::cout << "[LevelPlan] naive scored=L" << input_level;
    if (input_level == 3) {
      std::cout << " fused_transpose_extract=L" << input_level - 1;
    } else {
      std::cout << " transpose=L" << input_level - 1
                << " extract=L" << input_level - 2;
    }
    std::cout << " output=L" << output_level << std::endl;
  } else if (method == "ccmm") {
    const std::size_t score_preparations =
        config.num_experts * config.num_r_blocks * config.num_c_blocks;
    const std::size_t period = config.block_size * config.block_size;
    const auto packing = cheddar::moe::PlanGroupedLanes(
        config.expert_layout.dims_per_ciphertext / config.block_size,
        config.num_slots / period, "CCMM flow count");
    std::size_t dimension_group_units = 0;
    for (std::size_t shard = 0;
         shard < config.expert_layout.num_dimension_shards; ++shard) {
      const std::size_t base =
          shard * config.expert_layout.dims_per_ciphertext;
      const std::size_t active_dimensions =
          base >= config.hidden_size
              ? 0
              : std::min(config.expert_layout.dims_per_ciphertext,
                         config.hidden_size - base);
      dimension_group_units += cheddar::moe::CeilDiv(
          cheddar::moe::CeilDiv(active_dimensions, config.block_size),
          packing.lanes_per_group);
    }
    const std::size_t expert_adapters = config.num_experts *
                                        config.num_r_blocks *
                                        dimension_group_units;
    const std::size_t products = score_preparations * dimension_group_units;
    const std::size_t output_adapters =
        config.num_c_blocks * config.num_output_cts;
    const std::size_t sigma_calls =
        independent_jkls ? products : config.num_mask_cts * config.num_r_blocks;
    const std::size_t lhs_calls = independent_jkls ? products : score_preparations;
    const std::size_t rhs_calls = independent_jkls ? products : expert_adapters;
    const std::size_t output_calls = independent_jkls
        ? output_adapters * config.num_experts * config.num_r_blocks
        : output_adapters;
    std::cout << (independent_jkls ? "[Flow] ccmm score_sigma_calls="
                                   : "[Flow] ccmm score_sigma_shared=")
              << sigma_calls
              << " score_extract_broadcast=" << lhs_calls
              << " lhs_operands=" << lhs_calls
              << " expert_fused_adapter=" << rhs_calls
              << " rhs_operands=" << rhs_calls
              << " jiang_evaluate=" << products
              << " output_adapter=" << output_calls << std::endl;
    std::cout << "[LevelPlan] ccmm scored=L" << input_level
              << " score_sigma_unscaled=L" << input_level
              << " score_extract_rescale=L" << input_level - 1
              << " expert_adapter=L" << input_level - 1
              << " prepared_operands=L" << input_level - 2
              << " jiang_output=L" << input_level - 3
              << " output=L" << output_level << std::endl;
  } else if (method == "dense") {
    std::cout << "[Flow] dense row_extract=" << config.num_experts
              << " score_tile=" << config.num_experts
              << " cipher_mul=" << config.num_experts * config.num_output_cts
              << std::endl;
    std::cout << "[LevelPlan] dense selected=L" << input_level
              << " row_extract=L" << input_level - 1
              << " output=L" << output_level << std::endl;
  }
}

Assignment MakeStressAssignment(const Config& config) {
  std::mt19937 generator(42);
  Assignment assignment(config.num_experts,
                        std::vector<int>(config.top_t, -1));
  const std::size_t active_top_t = ActiveTopT(config);
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    std::vector<int> tokens(config.sequence_length);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::shuffle(tokens.begin(), tokens.end(), generator);
    const std::size_t used =
        active_top_t > expert % 3 ? active_top_t - (expert % 3) : 0;
    for (std::size_t rank = 0; rank < used; ++rank) {
      assignment[expert][rank] = tokens[rank];
    }
  }
  return assignment;
}

std::vector<std::vector<double>> MakeStressWeights(
    const Config& config, const Assignment& assignment) {
  std::vector<std::vector<double>> weights(
      config.num_experts, std::vector<double>(config.top_t, 0.0));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      if (assignment[expert][rank] >= 0) {
        weights[expert][rank] =
            0.15 + 0.7 * static_cast<double>(
                             1 + ((expert * 37 + rank * 19) % 97)) /
                       98.0;
      }
    }
  }
  return weights;
}

std::vector<std::vector<Complex>> PackScoredMasks(
    const Config& config, const Assignment& assignment,
    const std::vector<std::vector<double>>& weights) {
  std::vector<std::vector<Complex>> packed(
      config.num_mask_cts * config.num_r_blocks,
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  const std::size_t period = config.block_size * config.block_size;
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token_value = assignment[expert][rank];
      if (token_value < 0) continue;
      const std::size_t token = static_cast<std::size_t>(token_value);
      const std::size_t c_block = token / config.block_size;
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local = c_block % config.mask_blocks_per_ct;
      const std::size_t r_block = rank / config.block_size;
      const std::size_t slot =
          local * config.CubeSlots() + expert * period +
          (rank % config.block_size) * config.block_size +
          (token % config.block_size);
      packed[mask_ct * config.num_r_blocks + r_block][slot] =
          weights[expert][rank];
    }
  }
  return packed;
}

double StressSparseExpertValue(std::size_t expert, std::size_t rank,
                               std::size_t dim) {
  return 0.006 * std::sin(0.013 * static_cast<double>(dim + 1) +
                          0.17 * static_cast<double>(expert + 1) +
                          0.031 * static_cast<double>(rank + 1)) +
         0.0004 * static_cast<double>(expert + 1);
}

double StressDenseExpertValue(std::size_t expert, std::size_t token,
                              std::size_t dim) {
  return 0.004 * std::cos(0.009 * static_cast<double>(dim + 1) +
                          0.021 * static_cast<double>(token + 1) +
                          0.11 * static_cast<double>(expert + 1));
}

double OriginalDenseExpertValue(std::size_t expert, std::size_t token,
                                std::size_t dim) {
  std::uint64_t value = 0x9e3779b97f4a7c15ULL;
  value ^= static_cast<std::uint64_t>(expert + 1) * 0xbf58476d1ce4e5b9ULL;
  value ^= static_cast<std::uint64_t>(token + 1) * 0x94d049bb133111ebULL;
  value ^= static_cast<std::uint64_t>(dim + 1) * 0xda942042e4dd58b5ULL;
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebULL;
  value ^= value >> 31;
  const double normalized =
      static_cast<double>(value & ((1ULL << 20) - 1)) /
      static_cast<double>((1ULL << 20) - 1);
  return 2.0 * normalized - 1.0;
}

std::size_t SparseValueIndex(const Config& config, std::size_t expert,
                             std::size_t rank, std::size_t dim) {
  return (expert * config.top_t + rank) * config.hidden_size + dim;
}

std::vector<double> MakeStressSparseValues(const Config& config) {
  std::vector<double> values(config.num_experts * config.top_t *
                                 config.hidden_size,
                             0.0);
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    for (std::size_t rank = 0; rank < ActiveTopT(config); ++rank) {
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        values[SparseValueIndex(config, expert, rank, dim)] =
            StressSparseExpertValue(expert, rank, dim);
      }
    }
  }
  return values;
}

std::vector<std::vector<double>> MakeOriginalSelectedScores(
    const Config& config) {
  std::mt19937 generator(42);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);
  std::vector<std::vector<double>> gate_scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  std::vector<std::vector<double>> selected(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      gate_scores[expert][token] = distribution(generator);
    }
  }
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> ranked(ActiveExperts(config));
    for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
      ranked[expert] = {gate_scores[expert][token], expert};
    }
    std::partial_sort(ranked.begin(), ranked.begin() + ActiveTopK(config),
                      ranked.end(), [](const auto& left, const auto& right) {
                        return left.first > right.first;
                      });
    for (std::size_t rank = 0; rank < ActiveTopK(config); ++rank) {
      selected[ranked[rank].second][token] = ranked[rank].first;
    }
  }
  return selected;
}

struct StandaloneInput {
  Assignment assignment;
  std::vector<std::vector<double>> weights;
  std::vector<double> sparse_values;
  std::vector<std::vector<double>> selected_scores;
  bool original_dense_values = false;
};

std::vector<std::vector<double>> MakeExactSelectedScores(
    const Config& config);

StandaloneInput MakeStandaloneInput(const Config& config,
                                    bool stress_input) {
  StandaloneInput input;
  if (stress_input) {
    input.assignment = MakeStressAssignment(config);
    input.weights = MakeStressWeights(config, input.assignment);
    input.sparse_values = MakeStressSparseValues(config);
    input.selected_scores = MakeExactSelectedScores(config);
    return input;
  }

  std::mt19937 generator(42);
  input.assignment.assign(config.num_experts,
                          std::vector<int>(config.top_t, -1));
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    std::vector<int> tokens(config.sequence_length);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::shuffle(tokens.begin(), tokens.end(), generator);
    const std::size_t assignable =
        std::min(ActiveTopT(config), config.sequence_length);
    for (std::size_t rank = 0; rank < assignable; ++rank) {
      input.assignment[expert][rank] = tokens[rank];
    }
  }

  std::uniform_real_distribution<double> score_distribution(0.0, 1.0);
  std::vector<std::vector<double>> routing_scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      routing_scores[expert][token] = score_distribution(generator);
    }
  }
  input.weights.assign(config.num_experts,
                       std::vector<double>(config.top_t, 0.0));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = input.assignment[expert][rank];
      if (token >= 0) {
        input.weights[expert][rank] =
            routing_scores[expert][static_cast<std::size_t>(token)];
      }
    }
  }

  std::uniform_real_distribution<double> value_distribution(-1.0, 1.0);
  input.sparse_values.assign(config.num_experts * config.top_t *
                                 config.hidden_size,
                             0.0);
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    for (std::size_t rank = 0; rank < ActiveTopT(config); ++rank) {
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        input.sparse_values[SparseValueIndex(config, expert, rank, dim)] =
            value_distribution(generator);
      }
    }
  }
  input.selected_scores = MakeOriginalSelectedScores(config);
  input.original_dense_values = true;
  return input;
}

std::vector<double> SparseReference(
    const Config& config, const Assignment& assignment,
    const std::vector<std::vector<double>>& weights,
    const std::vector<double>& sparse_values) {
  std::vector<double> expected(config.sequence_length * config.hidden_size,
                               0.0);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      if (assignment[expert][rank] < 0) continue;
      const std::size_t token = assignment[expert][rank];
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        expected[token * config.hidden_size + dim] +=
            weights[expert][rank] *
            sparse_values[SparseValueIndex(config, expert, rank, dim)];
      }
    }
  }
  return expected;
}

std::vector<std::vector<double>> MakeExactSelectedScores(
    const Config& config) {
  std::vector<std::vector<double>> selected(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    for (std::size_t rank = 0; rank < ActiveTopK(config); ++rank) {
      const std::size_t expert =
          (token * 5 + rank * 7) % ActiveExperts(config);
      selected[expert][token] =
          0.2 + 0.6 * static_cast<double>(1 + ((expert + token) % 31)) / 32.0;
    }
  }
  return selected;
}

std::vector<std::vector<Complex>> PackStage1(
    const Config& config,
    const std::vector<std::vector<double>>& selected) {
  std::vector<std::vector<Complex>> packed(
      config.num_stage1_cts,
      std::vector<Complex>(config.num_slots, Complex{0.0, 0.0}));
  const std::size_t stage1_block_size = config.Stage1BlockSize();
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    const std::size_t logical_block = expert / stage1_block_size;
    const std::size_t ct = logical_block / config.stage1_blocks_per_ct;
    const std::size_t local_block =
        logical_block % config.stage1_blocks_per_ct;
    const std::size_t local_expert = expert % stage1_block_size;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t slot = local_block * config.Stage1BlockSlots() +
                               local_expert * stage1_block_size *
                                   config.sequence_length +
                               token;
      packed[ct][slot] = selected[expert][token];
    }
  }
  return packed;
}

std::vector<double> DenseReference(
    const Config& config,
    const std::vector<std::vector<double>>& selected,
    bool original_dense_values) {
  std::vector<double> expected(config.sequence_length * config.hidden_size,
                               0.0);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        expected[token * config.hidden_size + dim] +=
            selected[expert][token] *
            (original_dense_values
                 ? OriginalDenseExpertValue(expert, token, dim)
                 : StressDenseExpertValue(expert, token, dim));
      }
    }
  }
  return expected;
}

std::vector<Ct> EncryptPacked(const Environment& env,
                              const std::vector<std::vector<Complex>>& values,
                              int level, double scale) {
  std::vector<Ct> result;
  result.reserve(values.size());
  for (const auto& value : values) {
    result.push_back(EncryptAt(env, value, level, scale));
  }
  return result;
}

std::vector<Ct> EncryptSparseExperts(
    const Environment& env, const Config& config,
    const std::vector<double>& sparse_values, int target_level) {
  std::vector<Ct> result;
  result.reserve(config.num_experts *
                 config.expert_layout.ciphertexts_per_expert);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank_block = 0;
         rank_block < config.expert_layout.num_rank_blocks; ++rank_block) {
      for (std::size_t dimension_shard = 0;
           dimension_shard < config.expert_layout.num_dimension_shards;
           ++dimension_shard) {
        std::vector<Complex> message(config.num_slots, Complex{0.0, 0.0});
        for (std::size_t local_dim = 0;
             local_dim < config.expert_layout.dims_per_ciphertext;
             ++local_dim) {
          const std::size_t dim =
              dimension_shard * config.expert_layout.dims_per_ciphertext +
              local_dim;
          if (dim >= config.hidden_size) break;
          const std::size_t active_ranks =
              config.expert_layout.ActiveRanks(rank_block, config.top_t);
          for (std::size_t local_rank = 0; local_rank < active_ranks;
               ++local_rank) {
            const std::size_t rank =
                rank_block * config.expert_layout.rank_stride + local_rank;
            message[config.expert_layout.Slot(local_dim, local_rank)] =
                sparse_values[SparseValueIndex(config, expert, rank, dim)];
          }
        }
        result.push_back(EncryptDefault(env, message));
      }
    }
  }
  LevelDown(env, result, target_level);
  return result;
}

std::vector<Ct> EncryptNaiveExperts(
    const Environment& env, const Config& config,
    const std::vector<double>& sparse_values, int target_level) {
  std::vector<Ct> result;
  result.reserve(config.num_experts * config.top_t);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      std::vector<Complex> message(config.num_slots, Complex{0.0, 0.0});
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        message[dim] =
            sparse_values[SparseValueIndex(config, expert, rank, dim)];
      }
      result.push_back(EncryptDefault(env, message));
    }
  }
  LevelDown(env, result, target_level);
  return result;
}

std::vector<Ct> EncryptDenseExperts(const Environment& env,
                                    const Config& config,
                                    bool original_dense_values,
                                    int target_level) {
  std::vector<Ct> result;
  result.reserve(config.num_experts * config.num_output_cts);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t output_ct = 0; output_ct < config.num_output_cts;
         ++output_ct) {
      std::vector<Complex> message(config.num_slots, Complex{0.0, 0.0});
      for (std::size_t local_dim = 0;
           local_dim < config.output_dims_per_ct; ++local_dim) {
        const std::size_t dim =
            output_ct * config.output_dims_per_ct + local_dim;
        if (dim >= config.hidden_size) break;
        for (std::size_t token = 0; token < config.sequence_length; ++token) {
          message[local_dim * config.sequence_length + token] =
              original_dense_values
                  ? OriginalDenseExpertValue(expert, token, dim)
                  : StressDenseExpertValue(expert, token, dim);
        }
      }
      result.push_back(EncryptDefault(env, message));
    }
  }
  LevelDown(env, result, target_level);
  return result;
}

enum class OutputLayout { kRotAcc, kNaive, kInterleaved };

struct LogicalOutput {
  std::vector<double> values;
  double unused_max_abs = 0.0;
};

LogicalOutput DecodeOutput(const Environment& env, const Config& config,
                           const std::vector<Ct>& output,
                           OutputLayout layout) {
  std::vector<std::vector<Complex>> decoded;
  decoded.reserve(output.size());
  for (const auto& value : output) decoded.push_back(Decrypt(env, value));
  LogicalOutput result;
  result.values.assign(config.sequence_length * config.hidden_size, 0.0);
  std::vector<std::vector<std::uint8_t>> used(
      output.size(), std::vector<std::uint8_t>(config.num_slots, 0));
  if (layout == OutputLayout::kRotAcc) {
    if (output.size() !=
        config.num_c_blocks * config.expert_layout.num_dimension_shards) {
      throw std::runtime_error("RotAcc output ciphertext count mismatch");
    }
    for (std::size_t c_block = 0; c_block < config.num_c_blocks; ++c_block) {
      for (std::size_t dimension_shard = 0;
           dimension_shard < config.expert_layout.num_dimension_shards;
           ++dimension_shard) {
        const std::size_t ct =
            c_block * config.expert_layout.num_dimension_shards +
            dimension_shard;
        for (std::size_t local_dim = 0;
             local_dim < config.expert_layout.dims_per_ciphertext;
             ++local_dim) {
          const std::size_t dim =
              dimension_shard * config.expert_layout.dims_per_ciphertext +
              local_dim;
          if (dim >= config.hidden_size) break;
          for (std::size_t local_token = 0;
               local_token < config.block_size; ++local_token) {
            const std::size_t token =
                c_block * config.block_size + local_token;
            if (token >= config.sequence_length) break;
            const std::size_t slot =
                config.expert_layout.Slot(local_dim, local_token);
            result.values[token * config.hidden_size + dim] =
                decoded[ct][slot].real();
            used[ct][slot] = 1;
          }
        }
      }
    }
  } else if (layout == OutputLayout::kNaive) {
    if (output.size() != config.NumNaiveOutputCiphertexts()) {
      throw std::runtime_error("Naive output ciphertext count mismatch");
    }
    const std::size_t tokens_per_ct = config.NaiveTokensPerCiphertext();
    const std::size_t hidden_stride = config.SequentialHiddenStride();
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t ct = token / tokens_per_ct;
      const std::size_t local_token = token % tokens_per_ct;
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const std::size_t slot = local_token * hidden_stride + dim;
        result.values[token * config.hidden_size + dim] =
            decoded[ct][slot].real();
        used[ct][slot] = 1;
      }
    }
  } else {
    if (output.size() != config.num_output_cts) {
      throw std::runtime_error("Interleaved output ciphertext count mismatch");
    }
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const std::size_t ct = dim / config.output_dims_per_ct;
        const std::size_t local_dim = dim % config.output_dims_per_ct;
        const std::size_t slot = local_dim * config.sequence_length + token;
        result.values[token * config.hidden_size + dim] =
            decoded[ct][slot].real();
        used[ct][slot] = 1;
      }
    }
  }
  for (std::size_t ct = 0; ct < decoded.size(); ++ct) {
    for (std::size_t slot = 0; slot < decoded[ct].size(); ++slot) {
      if (!used[ct][slot]) {
        result.unused_max_abs =
            std::max(result.unused_max_abs, std::abs(decoded[ct][slot]));
      }
    }
  }
  return result;
}

struct ErrorStats {
  std::size_t checked = 0;
  std::size_t nonfinite = 0;
  double rmse = 0.0;
  double mean_abs = 0.0;
  double max_abs = 0.0;
  std::size_t max_index = 0;
};

ErrorStats Compare(const std::vector<double>& actual,
                   const std::vector<double>& expected) {
  if (actual.size() != expected.size()) {
    throw std::invalid_argument("Logical tensor size mismatch");
  }
  ErrorStats stats;
  stats.checked = actual.size();
  double squared = 0.0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    if (!std::isfinite(actual[index])) {
      ++stats.nonfinite;
      continue;
    }
    const double error = std::abs(actual[index] - expected[index]);
    squared += error * error;
    stats.mean_abs += error;
    if (error > stats.max_abs) {
      stats.max_abs = error;
      stats.max_index = index;
    }
  }
  stats.rmse = std::sqrt(squared / static_cast<double>(stats.checked));
  stats.mean_abs /= static_cast<double>(stats.checked);
  return stats;
}

std::vector<double> DecodeScoredBoundary(
    const Environment& env, const Config& config,
    const std::vector<Ct>& scored_masks) {
  std::vector<std::vector<Complex>> decoded;
  for (const auto& score : scored_masks) decoded.push_back(Decrypt(env, score));
  std::vector<double> result(config.num_experts * config.sequence_length, 0.0);
  const std::size_t period = config.block_size * config.block_size;
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t c_block = token / config.block_size;
      const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
      const std::size_t local = c_block % config.mask_blocks_per_ct;
      for (std::size_t rank = 0; rank < config.top_t; ++rank) {
        const std::size_t r_block = rank / config.block_size;
        const std::size_t slot =
            local * config.CubeSlots() + expert * period +
            (rank % config.block_size) * config.block_size +
            (token % config.block_size);
        result[expert * config.sequence_length + token] +=
            decoded[mask_ct * config.num_r_blocks + r_block][slot].real();
      }
    }
  }
  return result;
}

std::vector<double> SparseBoundaryReference(
    const Config& config, const Assignment& assignment,
    const std::vector<std::vector<double>>& weights) {
  std::vector<double> result(config.num_experts * config.sequence_length, 0.0);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      if (assignment[expert][rank] >= 0) {
        result[expert * config.sequence_length + assignment[expert][rank]] =
            weights[expert][rank];
      }
    }
  }
  return result;
}

std::pair<std::vector<double>, double> DecodeSelectedBoundary(
    const Environment& env, const Config& config,
    const std::vector<Ct>& selected_scores) {
  std::vector<std::vector<Complex>> decoded;
  for (const auto& score : selected_scores) decoded.push_back(Decrypt(env, score));
  std::vector<double> result(config.num_experts * config.sequence_length, 0.0);
  double padding_max = 0.0;
  const std::size_t stage1_block_size = config.Stage1BlockSize();
  const std::size_t padded_experts =
      config.num_stage1_blocks * stage1_block_size;
  for (std::size_t expert = 0; expert < padded_experts; ++expert) {
    const std::size_t logical_block = expert / stage1_block_size;
    const std::size_t ct = logical_block / config.stage1_blocks_per_ct;
    const std::size_t local_block =
        logical_block % config.stage1_blocks_per_ct;
    const std::size_t local_expert = expert % stage1_block_size;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      const std::size_t slot = local_block * config.Stage1BlockSlots() +
                               local_expert * stage1_block_size *
                                   config.sequence_length +
                               token;
      const double value = decoded[ct][slot].real();
      if (expert < ActiveExperts(config)) {
        result[expert * config.sequence_length + token] = value;
      } else {
        padding_max = std::max(padding_max, std::abs(value));
      }
    }
  }
  return {std::move(result), padding_max};
}

std::vector<double> SelectedBoundaryReference(
    const Config& config,
    const std::vector<std::vector<double>>& selected_scores) {
  std::vector<double> result(config.num_experts * config.sequence_length, 0.0);
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      result[expert * config.sequence_length + token] =
          selected_scores[expert][token];
    }
  }
  return result;
}

bool PrintBoundaryStats(const std::string& label, const ErrorStats& stats,
                        double padding_max, double threshold) {
  const bool pass = stats.nonfinite == 0 && stats.max_abs < threshold &&
                    padding_max < threshold;
  std::cout << "[Boundary] " << label << " checked_values=" << stats.checked
            << " RMSE=" << std::scientific << stats.rmse
            << " mean_abs_error=" << stats.mean_abs
            << " max_abs_error=" << stats.max_abs
            << " padding_max_abs=" << padding_max
            << " nonfinite=" << stats.nonfinite
            << " result=" << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

bool PrintStats(const std::string& label, const ErrorStats& stats,
                const Config& config, std::size_t output_count,
                double unused_max_abs, double threshold) {
  const std::size_t token = stats.max_index / config.hidden_size;
  const std::size_t dim = stats.max_index % config.hidden_size;
  const bool pass = stats.nonfinite == 0 && stats.max_abs < threshold &&
                    unused_max_abs < threshold;
  std::cout << "[Correctness] " << label << " checked_values=" << stats.checked
            << " RMSE=" << std::scientific << stats.rmse
            << " mean_abs_error=" << stats.mean_abs
            << " max_abs_error=" << stats.max_abs
            << " max_error_at=token" << token << ",dim" << dim
            << " padding_unused_slot_max_abs=" << unused_max_abs
            << " nonfinite=" << stats.nonfinite
            << " output_ct_count=" << output_count
            << " result=" << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

template <typename Runner>
std::vector<Ct> Benchmark(const std::string& label, Runner&& runner,
                          std::size_t warmup, std::size_t runs) {
  std::vector<Ct> output;
  for (std::size_t run = 0; run < warmup; ++run) {
    output = runner();
    cudaDeviceSynchronize();
  }
  std::vector<double> samples;
  samples.reserve(runs);
  for (std::size_t run = 0; run < runs; ++run) {
    cudaDeviceSynchronize();
    const auto start = std::chrono::steady_clock::now();
    output = runner();
    cudaDeviceSynchronize();
    samples.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());
  }
  auto sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  const double median =
      sorted.size() % 2
          ? sorted[sorted.size() / 2]
          : 0.5 * (sorted[sorted.size() / 2 - 1] +
                   sorted[sorted.size() / 2]);
  std::cout << "[Benchmark] " << label << " samples=";
  for (double sample : samples) {
    std::cout << std::fixed << std::setprecision(6) << sample << ' ';
  }
  std::cout << "median_s=" << median << " min_s=" << sorted.front()
            << " max_s=" << sorted.back() << std::endl;
  return output;
}

std::vector<std::vector<double>> GenerateGateScores(const Config& config) {
  std::mt19937 generator(42);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);
  std::vector<std::vector<double>> scores(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      scores[expert][token] =
          distribution(generator) +
          static_cast<double>(expert * config.sequence_length + token) * 1e-9;
    }
  }
  return scores;
}

struct RoutingPlainResult {
  Assignment assignment;
  std::vector<std::vector<double>> sparse_weights;
  std::vector<std::vector<double>> selected_scores;
};

RoutingPlainResult PlainRouting(const Config& config,
                                const std::vector<std::vector<double>>& scores) {
  RoutingPlainResult result;
  result.assignment.assign(config.num_experts,
                           std::vector<int>(config.top_t, -1));
  result.sparse_weights.assign(config.num_experts,
                               std::vector<double>(config.top_t, 0.0));
  result.selected_scores.assign(
      config.num_experts,
      std::vector<double>(config.sequence_length, 0.0));
  std::vector<std::vector<std::uint8_t>> topk(
      config.num_experts,
      std::vector<std::uint8_t>(config.sequence_length, 0));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
      candidates.emplace_back(scores[expert][token], expert);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0; rank < ActiveTopK(config); ++rank) {
      const std::size_t expert = candidates[rank].second;
      topk[expert][token] = 1;
      result.selected_scores[expert][token] = scores[expert][token];
    }
  }
  for (std::size_t expert = 0; expert < ActiveExperts(config); ++expert) {
    std::vector<std::pair<double, std::size_t>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      if (topk[expert][token]) {
        candidates.emplace_back(scores[expert][token], token);
      }
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    const std::size_t selected =
        std::min(ActiveTopT(config), candidates.size());
    for (std::size_t rank = 0; rank < selected; ++rank) {
      result.assignment[expert][rank] = candidates[rank].second;
      result.sparse_weights[expert][rank] = candidates[rank].first;
    }
  }
  return result;
}

cheddar::moe::RoutingConfig RoutingConfigFrom(const Config& config) {
  cheddar::moe::RoutingConfig routing;
  routing.sequence_length = config.sequence_length;
  routing.num_experts = config.num_experts;
  routing.semantic_num_experts = ActiveExperts(config);
  routing.top_k = ActiveTopK(config);
  routing.top_t_override = ActiveTopT(config);
  routing.capacity_factor_numerator = config.capacity_factor_numerator;
  routing.capacity_factor_denominator = config.capacity_factor_denominator;
  routing.num_slots = config.num_slots;
  routing.stage1_rows = 0;
  routing.Validate();
  return routing;
}

struct Options {
  Config config;
  std::string parameters =
      std::string(MOE_PARAMETER_DIR) + "/" +
      cheddar::moe::kDefaultParameterFilename;
  std::string method = "all";
  std::string debug_dir;
  bool integrated = false;
  bool check_layout = false;
  bool stress_input = false;
  bool retain_routing_key_residency = false;
  bool profile_ccmm = false;
  bool independent_jkls = false;
  bool expert_layout_explicit = false;
  int exact_score_level = 4;
  std::size_t warmup = 1;
  std::size_t runs = 1;
  std::size_t routing_runs = 3;
};

Options Parse(int argc, char** argv) {
  Options options;
  auto next = [&](int& index) -> std::string {
    if (++index >= argc) throw std::invalid_argument("Missing option value");
    return argv[index];
  };
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--parameters") options.parameters = next(index);
    else if (argument == "--method") options.method = next(index);
    else if (argument == "--debug-dir") options.debug_dir = next(index);
    else if (argument == "--integrated") options.integrated = true;
    else if (argument == "--check-layout") options.check_layout = true;
    else if (argument == "--stress-input") options.stress_input = true;
    else if (argument == "--original-input") options.stress_input = false;
    else if (argument == "--retain-routing-key-residency")
      options.retain_routing_key_residency = true;
    else if (argument == "--profile-ccmm") options.profile_ccmm = true;
    else if (argument == "--independent-jkls") options.independent_jkls = true;
    else if (argument == "--expert-layout") {
      options.config.expert_layout_policy =
          cheddar::moe::ParseSparseExpertLayoutPolicy(next(index));
      options.expert_layout_explicit = true;
    } else if (argument == "--exact-score-level")
      options.exact_score_level = std::stoi(next(index));
    else if (argument == "--warmup") options.warmup = std::stoull(next(index));
    else if (argument == "--runs") options.runs = std::stoull(next(index));
    else if (argument == "--routing-runs")
      options.routing_runs = std::stoull(next(index));
    else if (argument == "--num-experts")
      options.config.num_experts = std::stoull(next(index));
    else if (argument == "--hidden-size")
      options.config.hidden_size = std::stoull(next(index));
    else if (argument == "--sequence-length")
      options.config.sequence_length = std::stoull(next(index));
    else if (argument == "--top-k")
      options.config.top_k = std::stoull(next(index));
    else if (argument == "--capacity-factor") {
      const auto factor = cheddar::moe::ParseCapacityFactor(next(index));
      options.config.capacity_factor_numerator = factor.numerator;
      options.config.capacity_factor_denominator = factor.denominator;
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }
  if (options.method != "all" && options.method != "rotacc" &&
      options.method != "naive" && options.method != "ccmm" &&
      options.method != "dense") {
    throw std::invalid_argument("Unknown Combine method: " + options.method);
  }
  if (options.runs == 0 || options.routing_runs == 0) {
    throw std::invalid_argument("--runs and --routing-runs must be positive");
  }
  if (options.independent_jkls && options.method != "ccmm") {
    throw std::invalid_argument("--independent-jkls requires --method ccmm");
  }
  if (options.exact_score_level < 3) {
    throw std::invalid_argument("--exact-score-level must be at least 3");
  }
  if (!options.expert_layout_explicit) {
    options.config.expert_layout_policy =
        options.method == "ccmm"
            ? cheddar::moe::SparseExpertLayoutPolicy::kRankBlocked
            : cheddar::moe::SparseExpertLayoutPolicy::kLegacyDimensionMajor;
  }
  const auto plan = cheddar::moe::PlanMoeLayout(
      {.sequence_length = options.config.sequence_length,
       .num_experts = options.config.num_experts,
       .top_k = options.config.top_k,
       .hidden_size = options.config.hidden_size,
       .capacity_factor = {options.config.capacity_factor_numerator,
                           options.config.capacity_factor_denominator}},
      cheddar::moe::MoePaddingPolicy::kDispatchCombine);
  options.config.num_experts_model = plan.num_experts_model;
  options.config.top_k_model = plan.top_k_model;
  options.config.top_t_model = plan.top_t_model;
  options.config.hidden_size_model = plan.hidden_size_model;
  options.config.num_experts = plan.num_experts_layout;
  options.config.top_k = plan.top_k_layout;
  options.config.top_t_override = plan.top_t_layout;
  options.config.Init();
  return options;
}

void ValidateLayouts(const Config& config) {
  const auto assignment = MakeStressAssignment(config);
  const auto weights = MakeStressWeights(config, assignment);
  const auto masks = PackScoredMasks(config, assignment, weights);
  if (masks.size() != config.num_mask_cts * config.num_r_blocks) {
    throw std::logic_error("Scored-mask layout count mismatch");
  }
  const auto selected = MakeExactSelectedScores(config);
  const auto stage1 = PackStage1(config, selected);
  if (stage1.size() != config.num_stage1_cts) {
    throw std::logic_error("Stage-1 layout count mismatch");
  }
  std::size_t mask_nonzero = 0;
  for (const auto& ct : masks) {
    for (const auto& value : ct) mask_nonzero += value.real() != 0.0;
  }
  std::size_t assignment_nonempty = 0;
  for (const auto& expert : assignment) {
    for (int token : expert) assignment_nonempty += token >= 0;
  }
  if (mask_nonzero != assignment_nonempty) {
    throw std::logic_error("Scored-mask packed support mismatch");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = Parse(argc, argv);
    const Config& config = options.config;
    ValidateLayouts(config);
    std::cout << "Cheddar Combine: G_model=" << config.sequence_length
              << " E_model=" << config.num_experts_model
              << " E_layout=" << config.num_experts
              << " K_model=" << config.top_k_model
              << " K_layout=" << config.top_k
              << " U_model=" << config.top_t_model
              << " U_layout=" << config.top_t
              << " D_model=" << config.hidden_size_model
              << " D_layout=" << config.hidden_size
              << " D_naive_stride=" << config.SequentialHiddenStride()
              << " block=" << config.block_size
              << " rank_blocks=" << config.num_r_blocks
              << " scored_mask_cts=" << config.num_mask_cts
              << " stage1_cts=" << config.num_stage1_cts
              << " expert_layout_requested="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     config.expert_layout.requested_policy)
              << " expert_layout="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     config.expert_layout.policy)
              << " expert_rank_stride=" << config.expert_layout.rank_stride
              << " expert_rank_blocks="
              << config.expert_layout.num_rank_blocks
              << " expert_dims_per_ct="
              << config.expert_layout.dims_per_ciphertext
              << " expert_dimension_shards="
              << config.expert_layout.num_dimension_shards
              << " expert_cts_per_expert="
              << config.expert_layout.ciphertexts_per_expert << std::endl;
    if (options.check_layout) {
      if (options.method == "all" || options.method == "ccmm") {
        const std::size_t diagonals =
            cheddar::moe::CCMMCombineExpertAdapterDiagonalCount(config, 0, 0);
        std::cout << "[CCMM ExpertAdapterLayout] policy="
                  << cheddar::moe::FormatSparseExpertLayoutPolicy(
                         config.expert_layout.policy)
                  << " rank_block=0 dimension_group=0 diagonals="
                  << diagonals << std::endl;
        PrintFlow("ccmm", config, 4, 0, options.independent_jkls);
      }
      std::cout << "combine plaintext layout check: PASS" << std::endl;
      return 0;
    }

    Environment env = LoadEnvironment(options.parameters);
    std::unique_ptr<DebugRecorder> debug;
    if (!options.debug_dir.empty()) {
      debug = std::make_unique<DebugRecorder>(options.debug_dir, env);
      std::cout << "[Debug] directory=" << options.debug_dir << std::endl;
    }
    Assignment assignment;
    std::vector<std::vector<double>> weights;
    std::vector<std::vector<double>> selected_scores;
    std::vector<double> sparse_values;
    bool original_dense_values = false;
    std::vector<Ct> scored_masks;
    std::vector<Ct> stage1_selected_scores;
    std::vector<std::vector<double>> gate_scores;
    cheddar::EvkRequest routing_requests;

    if (options.integrated) {
      std::cout << "[Input] source=encrypted_routing stress_expert_values"
                << std::endl;
      gate_scores = GenerateGateScores(config);
      const auto reference = PlainRouting(config, gate_scores);
      assignment = reference.assignment;
      weights = reference.sparse_weights;
      selected_scores = reference.selected_scores;
      sparse_values = MakeStressSparseValues(config);
      const auto routing_config = RoutingConfigFrom(config);
      auto packed_gate = PackStage1(config, gate_scores);
      std::vector<Ct> encrypted_gate;
      for (const auto& message : packed_gate) {
        encrypted_gate.push_back(EncryptDefault(env, message));
      }
      cheddar::moe::RoutingEngine routing(
          env.context, *env.interface, routing_config,
          debug ? debug->Handler() : cheddar::moe::DebugHandler{});
      routing.Prepare();
      routing.Bootstrap(encrypted_gate);
      cheddar::moe::RoutingResult result;
      for (std::size_t run = 0; run < options.routing_runs; ++run) {
        result = routing.Evaluate(encrypted_gate);
        std::cout << "[Integration] routing Evaluate " << (run + 1) << '/'
                  << options.routing_runs << " complete" << std::endl;
      }
      scored_masks = std::move(result.scored_masks);
      stage1_selected_scores = std::move(result.stage1_selected_scores);
      for (const auto& [rotation, key] : env.interface->GetEvkMap()) {
        if (rotation > 0 &&
            rotation != cheddar::EvkMap<Word>::kConjugationKeyIndex) {
          routing_requests.AddRequest(rotation,
                                      env.parameter->NPToLevel(key.GetNP()));
        }
      }
      PrintMetadata("routing_scored_masks", env, scored_masks);
      PrintMetadata("routing_stage1_selected_scores", env,
                    stage1_selected_scores);
      PrintRequests("routing_union_before_combine", routing_requests);
    } else {
      auto input = MakeStandaloneInput(config, options.stress_input);
      assignment = std::move(input.assignment);
      weights = std::move(input.weights);
      sparse_values = std::move(input.sparse_values);
      selected_scores = std::move(input.selected_scores);
      original_dense_values = input.original_dense_values;
      std::cout << "[Input] source="
                << (options.stress_input ? "stress_weighted_empty_rank"
                                         : "ckks_framework_mt19937_42")
                << std::endl;
      const int score_level = options.exact_score_level;
      const double score_scale = env.parameter->GetScale(score_level);
      scored_masks = EncryptPacked(
          env, PackScoredMasks(config, assignment, weights), score_level,
          score_scale);
      const int selected_level = std::min(10, env.parameter->max_level_);
      stage1_selected_scores = EncryptPacked(
          env, PackStage1(config, selected_scores), selected_level,
          env.parameter->GetScale(selected_level));
      PrintMetadata("exact_scored_masks", env, scored_masks);
      PrintMetadata("exact_stage1_selected_scores", env,
                    stage1_selected_scores);
    }

    if (options.integrated && !options.retain_routing_key_residency) {
      cudaDeviceSynchronize();
      const std::size_t released = env.interface->ReleaseRotationKeys();
      env.context->ReleaseBootstrappingPrecomputation();
      cudaDeviceSynchronize();
      std::cout << "[Keys] released_routing_rotation_residency=" << released
                << " preserved_special_keys=true"
                << " released_bootstrap_precomputation=true"
                << " next_stage=combine" << std::endl;
    } else if (options.integrated) {
      env.context->ReleaseBootstrappingPrecomputation();
      std::cout << "[Keys] retained_routing_rotation_residency=true"
                << " released_bootstrap_precomputation=true"
                << " next_stage=combine" << std::endl;
    }

    if (debug) {
      debug->RecordRoutingPlain(config, assignment, weights, selected_scores,
                                gate_scores);
      debug->RecordCiphertexts("input_scored_mask", scored_masks);
      debug->RecordCiphertexts("input_stage1_selected",
                               stage1_selected_scores);
    }

    const auto sparse_expected =
        SparseReference(config, assignment, weights, sparse_values);
    const auto dense_expected =
        DenseReference(config, selected_scores, original_dense_values);
    if (debug) {
      debug->RecordLogical("sparse_expected", config, sparse_expected);
      debug->RecordLogical("dense_expected", config, dense_expected);
    }
    auto enabled = [&](const std::string& method) {
      return options.method == "all" || options.method == method;
    };
    bool all_passed = true;
    all_passed &= PrintBoundaryStats(
        options.integrated ? "routing_scored_masks_weighted"
                           : "exact_scored_masks_weighted",
        Compare(DecodeScoredBoundary(env, config, scored_masks),
                SparseBoundaryReference(config, assignment, weights)),
        0.0, 8e-2);
    const auto decoded_selected =
        DecodeSelectedBoundary(env, config, stage1_selected_scores);
    all_passed &= PrintBoundaryStats(
        options.integrated ? "routing_stage1_selected_weighted"
                           : "exact_stage1_selected_weighted",
        Compare(decoded_selected.first,
                SelectedBoundaryReference(config, selected_scores)),
        decoded_selected.second, 8e-2);
    cheddar::EvkRequest combine_union;
    std::map<std::string, std::vector<double>> sparse_results;

    if (enabled("rotacc")) {
      cheddar::moe::RotAccCombine combine(
          env.context, *env.interface, config,
          debug ? debug->Handler() : cheddar::moe::CombineDebugHandler{});
      combine.Prepare(scored_masks);
      PrintRequests("combine_rotacc", combine.RotationRequests());
      PrintFlow("rotacc", config, combine.InputScoreLevel(),
                combine.OutputLevel());
      MergeRequests(combine_union, combine.RotationRequests());
      auto experts = EncryptSparseExperts(
          env, config, sparse_values, combine.ExpertInputLevel());
      PrintMetadata("rotacc_expert_outputs", env, experts);
      if (debug) debug->RecordCiphertexts("rotacc_expert_output", experts);
      auto output = Benchmark(
          "combine_rotacc",
          [&] { return combine.Evaluate(scored_masks, experts); },
          options.warmup, options.runs);
      PrintMetadata("rotacc_output", env, output);
      auto logical = DecodeOutput(env, config, output, OutputLayout::kRotAcc);
      if (debug) {
        debug->RecordCiphertexts("rotacc_physical_output", output);
        debug->RecordLogical("rotacc_logical_output", config, logical.values);
      }
      all_passed &= PrintStats(
          options.integrated ? "rotacc_integrated" : "rotacc_exact",
          Compare(logical.values, sparse_expected), config, output.size(),
          logical.unused_max_abs, 8e-2);
      sparse_results["rotacc"] = std::move(logical.values);
    }

    if (enabled("naive")) {
      cheddar::moe::NaiveCombine combine(
          env.context, *env.interface, config,
          debug ? debug->Handler() : cheddar::moe::CombineDebugHandler{});
      combine.Prepare(scored_masks);
      PrintRequests("combine_naive", combine.RotationRequests());
      PrintFlow("naive", config, combine.InputScoreLevel(),
                combine.OutputLevel());
      MergeRequests(combine_union, combine.RotationRequests());
      auto experts = EncryptNaiveExperts(
          env, config, sparse_values, combine.ExpertInputLevel());
      PrintMetadata("naive_expert_outputs", env, experts);
      if (debug) debug->RecordCiphertexts("naive_expert_output", experts);
      auto output = Benchmark(
          "combine_naive",
          [&] { return combine.Evaluate(scored_masks, experts); },
          options.warmup, options.runs);
      PrintMetadata("naive_output", env, output);
      auto logical = DecodeOutput(env, config, output, OutputLayout::kNaive);
      if (debug) {
        debug->RecordCiphertexts("naive_physical_output", output);
        debug->RecordLogical("naive_logical_output", config, logical.values);
      }
      all_passed &= PrintStats(
          options.integrated ? "naive_integrated" : "naive_exact",
          Compare(logical.values, sparse_expected), config, output.size(),
          logical.unused_max_abs, 8e-2);
      sparse_results["naive"] = std::move(logical.values);
    }

    if (enabled("ccmm")) {
      if (options.independent_jkls) {
        std::cout << "[Baseline] independent interleaved JKLS" << std::endl;
      }
      cheddar::moe::CCMMCombine combine(
          env.context, *env.interface, config,
          debug ? debug->Handler() : cheddar::moe::CombineDebugHandler{},
          options.profile_ccmm, options.independent_jkls);
      combine.Prepare(scored_masks);
      PrintRequests("combine_ccmm", combine.RotationRequests());
      PrintFlow("ccmm", config, combine.InputScoreLevel(),
                combine.OutputLevel(), options.independent_jkls);
      MergeRequests(combine_union, combine.RotationRequests());
      auto experts = EncryptSparseExperts(
          env, config, sparse_values, combine.ExpertInputLevel());
      PrintMetadata("ccmm_expert_outputs", env, experts);
      if (debug) debug->RecordCiphertexts("ccmm_expert_output", experts);
      auto output = Benchmark(
          "combine_ccmm",
          [&] { return combine.Evaluate(scored_masks, experts); },
          options.warmup, options.runs);
      PrintMetadata("ccmm_output", env, output);
      auto logical =
          DecodeOutput(env, config, output, OutputLayout::kInterleaved);
      if (debug) {
        debug->RecordCiphertexts("ccmm_physical_output", output);
        debug->RecordLogical("ccmm_logical_output", config, logical.values);
      }
      all_passed &= PrintStats(
          options.integrated ? "ccmm_integrated" : "ccmm_exact",
          Compare(logical.values, sparse_expected), config, output.size(),
          logical.unused_max_abs, 8e-2);
      sparse_results["ccmm"] = std::move(logical.values);
    }

    if (enabled("dense")) {
      cheddar::moe::DenseCombine combine(
          env.context, *env.interface, config,
          debug ? debug->Handler() : cheddar::moe::CombineDebugHandler{});
      combine.Prepare(stage1_selected_scores);
      PrintRequests("combine_dense", combine.RotationRequests());
      PrintFlow("dense", config, combine.InputScoreLevel(),
                combine.OutputLevel());
      MergeRequests(combine_union, combine.RotationRequests());
      auto experts = EncryptDenseExperts(
          env, config, original_dense_values, combine.ExpertInputLevel());
      PrintMetadata("dense_expert_outputs", env, experts);
      if (debug) debug->RecordCiphertexts("dense_expert_output", experts);
      auto output = Benchmark(
          "combine_dense",
          [&] { return combine.Evaluate(stage1_selected_scores, experts); },
          options.warmup, options.runs);
      PrintMetadata("dense_output", env, output);
      auto logical =
          DecodeOutput(env, config, output, OutputLayout::kInterleaved);
      if (debug) {
        debug->RecordCiphertexts("dense_physical_output", output);
        debug->RecordLogical("dense_logical_output", config, logical.values);
      }
      all_passed &= PrintStats(
          options.integrated ? "dense_integrated" : "dense_exact",
          Compare(logical.values, dense_expected), config, output.size(),
          logical.unused_max_abs, 1e-1);
    }

    if (sparse_results.size() > 1) {
      for (auto left = sparse_results.begin(); left != sparse_results.end();
           ++left) {
        for (auto right = std::next(left); right != sparse_results.end();
             ++right) {
          const auto stats = Compare(left->second, right->second);
          std::cout << "[CrossMethod] " << left->first << "_vs_"
                    << right->first << " RMSE=" << std::scientific
                    << stats.rmse << " max_abs_error=" << stats.max_abs
                    << " result=" << (stats.max_abs < 8e-2 ? "PASS" : "FAIL")
                    << std::endl;
          all_passed &= stats.nonfinite == 0 && stats.max_abs < 8e-2;
        }
      }
    }

    PrintRequests("four_method_union", combine_union);
    cheddar::EvkRequest total_union = routing_requests;
    MergeRequests(total_union, combine_union);
    PrintRequests("routing_plus_combine_union", total_union);
    return all_passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_combine failed: " << error.what() << std::endl;
    return 1;
  }
}
