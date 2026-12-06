#include <cuda_runtime.h>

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
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "dispatch/dispatch.h"
#include "dispatch/dispatch_ccmm.h"
#include "dispatch/dispatch_naive.h"
#include "common/layout.h"
#include "extension/BootParameter.h"
#include "routing/routing.h"

namespace {

using Word = cheddar::moe::RoutingWord;
using Complex = cheddar::Complex;
using Config = cheddar::moe::DispatchConfig;
using Assignment = cheddar::moe::RankAssignment;
using Embeddings = cheddar::moe::Embeddings;
using Ct = cheddar::Ciphertext<Word>;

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
  const int cts = json.at("num_cts_levels");
  const int stc = json.at("num_stc_levels");
  auto parameter = std::make_unique<cheddar::Parameter<Word>>(
      log_degree, scale, default_level,
      json.at("level_config").get<std::vector<std::pair<int, int>>>(),
      json.at("main_primes").get<std::vector<Word>>(),
      json.at("auxiliary_primes").get<std::vector<Word>>(),
      json.value("terminal_primes", std::vector<Word>{}),
      json.value("additional_base", std::pair<int, int>{0, 0}));
  if (json.contains("dense_hamming_weight"))
    parameter->SetDenseHammingWeight(json.at("dense_hamming_weight"));
  if (json.contains("sparse_hamming_weight"))
    parameter->SetSparseHammingWeight(json.at("sparse_hamming_weight"));
  auto context = cheddar::BootContext<Word>::Create(
      *parameter, cheddar::BootParameter(parameter->max_level_, cts, stc));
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

std::vector<Complex> Decrypt(const Environment& env, const Ct& ciphertext) {
  cheddar::Plaintext<Word> plaintext;
  env.interface->Decrypt(plaintext, ciphertext);
  std::vector<Complex> result;
  env.context->encoder_.Decode(result, plaintext);
  return result;
}

std::string CsvQuote(const std::string& value) {
  std::string escaped;
  escaped.reserve(value.size() + 2);
  escaped.push_back('"');
  for (char character : value) {
    if (character == '"') escaped.push_back('"');
    escaped.push_back(character);
  }
  escaped.push_back('"');
  return escaped;
}

class DebugRecorder {
 public:
  static constexpr double kNonzeroThreshold = 1e-6;

  DebugRecorder(std::filesystem::path root, const Environment& env)
      : root_(std::move(root)), env_(env) {
    if (root_.empty()) {
      throw std::invalid_argument("Debug directory must not be empty");
    }
    if (std::filesystem::exists(root_)) {
      if (!std::filesystem::is_directory(root_)) {
        throw std::runtime_error("Debug path is not a directory: " +
                                 root_.string());
      }
      for (const auto& entry :
           std::filesystem::recursive_directory_iterator(root_)) {
        if (entry.is_regular_file() && entry.path().extension() == ".csv") {
          throw std::runtime_error("Refusing to overwrite debug CSV in: " +
                                   root_.string());
        }
      }
    } else {
      std::filesystem::create_directories(root_);
    }
    manifest_.open(root_ / "manifest.csv", std::ios::out | std::ios::trunc);
    if (!manifest_) {
      throw std::runtime_error("Cannot create debug manifest in: " +
                               root_.string());
    }
    manifest_ << "label,file,kind,level,scale,np_main,np_ter,np_aux,"
                 "min,max,nonzero_threshold,nonzero_count,value_count\n";
    manifest_.flush();
  }

  cheddar::moe::DispatchDebugHandler Handler() {
    return [this](const std::string& label, const Ct& ciphertext) {
      RecordCiphertext(label, ciphertext);
    };
  }

  void RecordEmbeddings(const std::string& label,
                        const Embeddings& embeddings) {
    if (!ReserveLabel(label)) return;
    const auto path = root_ / (Filename(label) + ".csv");
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot create " + path.string());
    output << "token,dimension,value\n";
    Stats stats;
    output << std::setprecision(17);
    for (std::size_t token = 0; token < embeddings.size(); ++token) {
      for (std::size_t dim = 0; dim < embeddings[token].size(); ++dim) {
        const double value = embeddings[token][dim];
        output << token << ',' << dim << ',' << value << '\n';
        stats.Observe(value);
      }
    }
    AppendManifest(label, path, "plaintext_embeddings", -1, 1.0, 0, 0, 0,
                   stats);
  }

  void RecordAssignment(const std::string& label,
                        const Assignment& assignment) {
    if (!ReserveLabel(label)) return;
    const auto path = root_ / (Filename(label) + ".csv");
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot create " + path.string());
    output << "expert,rank,token\n";
    Stats stats;
    for (std::size_t expert = 0; expert < assignment.size(); ++expert) {
      for (std::size_t rank = 0; rank < assignment[expert].size(); ++rank) {
        const int token = assignment[expert][rank];
        output << expert << ',' << rank << ',' << token << '\n';
        stats.Observe(static_cast<double>(token));
      }
    }
    AppendManifest(label, path, "plaintext_assignment", -1, 1.0, 0, 0, 0,
                   stats);
  }

  void RecordCiphertexts(const std::string& label_prefix,
                         const std::vector<Ct>& ciphertexts) {
    for (std::size_t index = 0; index < ciphertexts.size(); ++index) {
      RecordCiphertext(label_prefix + "_ct" + std::to_string(index),
                       ciphertexts[index]);
    }
  }

  const std::filesystem::path& Root() const { return root_; }

 private:
  struct Stats {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    std::size_t nonzero = 0;
    std::size_t count = 0;

    void Observe(double value, double magnitude = -1.0) {
      minimum = std::min(minimum, value);
      maximum = std::max(maximum, value);
      if ((magnitude < 0.0 ? std::abs(value) : magnitude) > kNonzeroThreshold) {
        ++nonzero;
      }
      ++count;
    }
  };

  bool ReserveLabel(const std::string& label) {
    return recorded_labels_.insert(label).second;
  }

  static std::string Filename(const std::string& label) {
    std::string filename;
    filename.reserve(label.size());
    for (unsigned char character : label) {
      filename.push_back(std::isalnum(character) ? static_cast<char>(character)
                                                 : '_');
    }
    if (filename.empty()) filename = "debug";
    return filename;
  }

  void RecordCiphertext(const std::string& label, const Ct& ciphertext) {
    if (!ReserveLabel(label)) return;
    const auto values = Decrypt(env_, ciphertext);
    const auto path = root_ / (Filename(label) + ".csv");
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot create " + path.string());
    output << "slot,real,imag\n" << std::setprecision(17);
    Stats stats;
    for (std::size_t slot = 0; slot < values.size(); ++slot) {
      output << slot << ',' << values[slot].real() << ',' << values[slot].imag()
             << '\n';
      stats.Observe(values[slot].real(), std::abs(values[slot]));
    }
    const auto np = ciphertext.GetNP();
    AppendManifest(label, path, "ciphertext",
                   env_.context->param_.NPToLevel(np), ciphertext.GetScale(),
                   np.num_main_, np.num_ter_, np.num_aux_, stats);
  }

  void AppendManifest(const std::string& label,
                      const std::filesystem::path& path,
                      const std::string& kind, int level, double scale,
                      int np_main, int np_ter, int np_aux, const Stats& stats) {
    const double minimum = stats.count == 0 ? 0.0 : stats.minimum;
    const double maximum = stats.count == 0 ? 0.0 : stats.maximum;
    manifest_ << CsvQuote(label) << ','
              << CsvQuote(std::filesystem::relative(path, root_).string())
              << ',' << CsvQuote(kind) << ',' << level << ','
              << std::setprecision(17) << scale << ',' << np_main << ','
              << np_ter << ',' << np_aux << ',' << minimum << ',' << maximum
              << ',' << kNonzeroThreshold << ',' << stats.nonzero << ','
              << stats.count << '\n';
    manifest_.flush();
  }

  std::filesystem::path root_;
  const Environment& env_;
  std::ofstream manifest_;
  std::set<std::string> recorded_labels_;
};

struct SyntheticInputs {
  Assignment assignment;
  Embeddings embeddings;
};

SyntheticInputs MakeReferenceSyntheticInputs(const Config& config) {
  std::mt19937 generator(42);
  SyntheticInputs inputs{
      Assignment(config.num_experts, std::vector<int>(config.top_t, -1)),
      Embeddings(config.sequence_length,
                 std::vector<double>(config.hidden_size))};
  const std::size_t active_experts =
      config.num_experts_model == 0 ? config.num_experts
                                    : config.num_experts_model;
  const std::size_t active_top_t =
      config.top_t_model == 0 ? config.top_t : config.top_t_model;
  for (std::size_t expert = 0; expert < active_experts; ++expert) {
    std::vector<int> tokens(config.sequence_length);
    std::iota(tokens.begin(), tokens.end(), 0);
    std::shuffle(tokens.begin(), tokens.end(), generator);
    for (std::size_t rank = 0; rank < active_top_t; ++rank) {
      inputs.assignment[expert][rank] = tokens[rank];
    }
  }
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for (auto& token : inputs.embeddings)
    for (double& value : token) value = distribution(generator);
  return inputs;
}

std::vector<std::vector<double>> MakeScores(const Config& config) {
  std::mt19937 generator(42);
  std::uniform_real_distribution<double> distribution(0.0, 1.0);
  std::vector<std::vector<double>> scores(
      config.num_experts, std::vector<double>(config.sequence_length));
  const std::size_t active_experts =
      config.num_experts_model == 0 ? config.num_experts
                                    : config.num_experts_model;
  for (std::size_t expert = 0; expert < active_experts; ++expert) {
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      scores[expert][token] =
          distribution(generator) +
          static_cast<double>(expert * config.sequence_length + token) * 1e-9;
    }
  }
  return scores;
}

Assignment AssignmentFromScores(
    const Config& config, const std::vector<std::vector<double>>& scores) {
  Assignment result(config.num_experts, std::vector<int>(config.top_t, -1));
  std::vector<std::vector<bool>> topk(
      config.num_experts, std::vector<bool>(config.sequence_length, false));
  for (std::size_t token = 0; token < config.sequence_length; ++token) {
    std::vector<std::pair<double, std::size_t>> candidates;
    const std::size_t active_experts =
        config.num_experts_model == 0 ? config.num_experts
                                      : config.num_experts_model;
    for (std::size_t expert = 0; expert < active_experts; ++expert)
      candidates.emplace_back(scores[expert][token], expert);
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    const std::size_t active_top_k =
        config.top_k_model == 0 ? config.top_k : config.top_k_model;
    for (std::size_t k = 0; k < active_top_k; ++k)
      topk[candidates[k].second][token] = true;
  }
  const std::size_t active_experts =
      config.num_experts_model == 0 ? config.num_experts
                                    : config.num_experts_model;
  const std::size_t active_top_t =
      config.top_t_model == 0 ? config.top_t : config.top_t_model;
  for (std::size_t expert = 0; expert < active_experts; ++expert) {
    std::vector<std::pair<double, int>> candidates;
    for (std::size_t token = 0; token < config.sequence_length; ++token)
      if (topk[expert][token])
        candidates.emplace_back(scores[expert][token], static_cast<int>(token));
    std::sort(candidates.begin(), candidates.end(), std::greater<>());
    for (std::size_t rank = 0;
         rank < std::min(active_top_t, candidates.size());
         ++rank)
      result[expert][rank] = candidates[rank].second;
  }
  return result;
}

void LevelDown(const Environment& env, std::vector<Ct>& values, int level) {
  for (auto& value : values) {
    const int current = env.context->param_.NPToLevel(value.GetNP());
    if (current < level) throw std::runtime_error("Cannot raise input level");
    if (current > level) {
      Ct lowered;
      env.context->LevelDown(lowered, value, level);
      value = std::move(lowered);
    }
  }
}

std::vector<Ct> EncryptMessages(
    const Environment& env, const std::vector<std::vector<Complex>>& messages,
    int level, double scale = 0.0) {
  std::vector<Ct> result;
  result.reserve(messages.size());
  if (scale == 0.0) scale = env.parameter->GetScale(level);
  for (const auto& message : messages) {
    result.push_back(EncryptAt(env, message, level, scale));
  }
  return result;
}

Assignment DecodeRoutingAssignmentForVerification(
    const Environment& env, const Config& config,
    const std::vector<Ct>& rank_masks) {
  std::vector<std::vector<Complex>> decoded(rank_masks.size());
  for (std::size_t index = 0; index < rank_masks.size(); ++index) {
    decoded[index] = Decrypt(env, rank_masks[index]);
  }
  Assignment assignment(config.num_experts, std::vector<int>(config.top_t, -1));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const std::size_t r_block = rank / config.block_size;
      const std::size_t local_rank = rank % config.block_size;
      double best_value = 0.3;
      int best_token = -1;
      for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t c_block = token / config.block_size;
        const std::size_t mask_ct = c_block / config.mask_blocks_per_ct;
        const std::size_t local_block = c_block % config.mask_blocks_per_ct;
        const std::size_t slot =
            local_block * config.CubeSlots() +
            expert * config.block_size * config.block_size +
            local_rank * config.block_size + token % config.block_size;
        const double value =
            decoded[mask_ct * config.num_r_blocks + r_block][slot].real();
        if (value > best_value) {
          best_value = value;
          best_token = static_cast<int>(token);
        }
      }
      assignment[expert][rank] = best_token;
    }
  }
  return assignment;
}

void PrintAssignmentDifference(const Assignment& exact,
                               const Assignment& boundary) {
  std::size_t mismatches = 0;
  for (std::size_t expert = 0; expert < exact.size(); ++expert) {
    for (std::size_t rank = 0; rank < exact[expert].size(); ++rank) {
      if (exact[expert][rank] == boundary[expert][rank]) continue;
      ++mismatches;
      if (mismatches <= 8) {
        std::cout << "[Routing->Dispatch] rank_assignment_difference expert="
                  << expert << " rank=" << rank
                  << " exact_token=" << exact[expert][rank]
                  << " boundary_token=" << boundary[expert][rank] << std::endl;
      }
    }
  }
  std::cout << "[Routing->Dispatch] rank_assignment_mismatch=" << mismatches
            << std::endl;
}

struct ErrorStats {
  std::size_t checked = 0;
  double rmse = 0.0;
  double max_abs = 0.0;
  double empty_max = 0.0;
  double padding_max = 0.0;
  std::size_t support_mismatch = 0;
  bool finite = true;
};

constexpr double kErrorLimit = 5e-2;

void ObserveActual(ErrorStats& stats, double actual) {
  if (!std::isfinite(actual)) stats.finite = false;
}

void FinishRankSupport(ErrorStats& stats, bool expected_nonzero,
                       double rank_max_abs) {
  const bool actual_nonzero = rank_max_abs >= kErrorLimit;
  if (actual_nonzero != expected_nonzero) ++stats.support_mismatch;
}

ErrorStats VerifyRaw(const Environment& env, const Config& config,
                     const Assignment& assignment, const Embeddings& embeddings,
                     const std::vector<Ct>& output) {
  ErrorStats stats;
  double squared = 0.0;
  const std::size_t expected_count = config.num_experts * config.num_token_cts;
  if (output.size() != expected_count) {
    throw std::runtime_error("RotAcc raw output count mismatch: expected " +
                             std::to_string(expected_count) + ", got " +
                             std::to_string(output.size()));
  }
  std::vector<std::vector<Complex>> decoded(output.size());
  for (std::size_t i = 0; i < output.size(); ++i) {
    decoded[i] = Decrypt(env, output[i]);
  }
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      double rank_max_abs = 0.0;
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const std::size_t ct = dim / config.dims_per_ct;
        const std::size_t local = dim % config.dims_per_ct;
        const double actual = decoded[expert * config.num_token_cts + ct]
                                     [local * config.sequence_length + rank]
                                         .real();
        ObserveActual(stats, actual);
        rank_max_abs = std::max(rank_max_abs, std::abs(actual));
        if (token < 0) {
          stats.empty_max = std::max(stats.empty_max, std::abs(actual));
          continue;
        }
        const double error = actual - embeddings[token][dim];
        if (!std::isfinite(error)) stats.finite = false;
        squared += error * error;
        stats.max_abs = std::max(stats.max_abs, std::abs(error));
        ++stats.checked;
      }
      FinishRankSupport(stats, token >= 0, rank_max_abs);
    }
  }
  stats.rmse = std::sqrt(squared / std::max<std::size_t>(1, stats.checked));
  return stats;
}

ErrorStats VerifyNaive(const Environment& env, const Config& config,
                       const Assignment& assignment,
                       const Embeddings& embeddings,
                       const std::vector<Ct>& output) {
  ErrorStats stats;
  double squared = 0.0;
  const std::size_t expected_count = config.num_experts * config.top_t;
  if (output.size() != expected_count) {
    throw std::runtime_error("Naive output count mismatch: expected " +
                             std::to_string(expected_count) + ", got " +
                             std::to_string(output.size()));
  }
  std::vector<std::vector<Complex>> decoded(output.size());
  for (std::size_t i = 0; i < output.size(); ++i)
    decoded[i] = Decrypt(env, output[i]);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      const auto& values = decoded[expert * config.top_t + rank];
      double rank_max_abs = 0.0;
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const double actual = values[dim].real();
        ObserveActual(stats, actual);
        rank_max_abs = std::max(rank_max_abs, std::abs(actual));
        if (token < 0)
          stats.empty_max = std::max(stats.empty_max, std::abs(actual));
        else {
          const double error = actual - embeddings[token][dim];
          if (!std::isfinite(error)) stats.finite = false;
          squared += error * error;
          stats.max_abs = std::max(stats.max_abs, std::abs(error));
          ++stats.checked;
        }
      }
      for (std::size_t dim = config.hidden_size;
           dim < config.SequentialHiddenStride(); ++dim) {
        ObserveActual(stats, values[dim].real());
        stats.padding_max =
            std::max(stats.padding_max, std::abs(values[dim].real()));
      }
      FinishRankSupport(stats, token >= 0, rank_max_abs);
    }
  }
  stats.rmse = std::sqrt(squared / std::max<std::size_t>(1, stats.checked));
  return stats;
}

ErrorStats VerifyDense(const Environment& env, const Config& config,
                       const Assignment& assignment,
                       const Embeddings& embeddings,
                       const std::vector<Ct>& output) {
  ErrorStats stats;
  double squared = 0.0;
  const std::size_t expected_count =
      config.num_experts * config.expert_layout.ciphertexts_per_expert;
  if (output.size() != expected_count) {
    throw std::runtime_error("Dense output count mismatch: expected " +
                             std::to_string(expected_count) + ", got " +
                             std::to_string(output.size()));
  }
  std::vector<std::vector<Complex>> decoded(output.size());
  for (std::size_t i = 0; i < output.size(); ++i)
    decoded[i] = Decrypt(env, output[i]);
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      double rank_max_abs = 0.0;
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const auto [ct, slot] = config.expert_layout.Locate(dim, rank);
        const double actual =
            decoded[expert * config.expert_layout.ciphertexts_per_expert + ct]
                   [slot]
                       .real();
        ObserveActual(stats, actual);
        rank_max_abs = std::max(rank_max_abs, std::abs(actual));
        if (token < 0)
          stats.empty_max = std::max(stats.empty_max, std::abs(actual));
        else {
          const double error = actual - embeddings[token][dim];
          if (!std::isfinite(error)) stats.finite = false;
          squared += error * error;
          stats.max_abs = std::max(stats.max_abs, std::abs(error));
          ++stats.checked;
        }
        const std::size_t active_top_t =
            config.top_t_model == 0 ? config.top_t : config.top_t_model;
        const std::size_t active_experts = config.num_experts_model == 0
                                               ? config.num_experts
                                               : config.num_experts_model;
        if (rank >= active_top_t || expert >= active_experts) {
          stats.padding_max =
              std::max(stats.padding_max, std::abs(actual));
        }
      }
      FinishRankSupport(stats, token >= 0, rank_max_abs);
    }
  }
  stats.rmse = std::sqrt(squared / std::max<std::size_t>(1, stats.checked));
  return stats;
}

ErrorStats VerifyRotAccCompact(const Environment& env, const Config& config,
                               const Assignment& assignment,
                               const Embeddings& embeddings,
                               const std::vector<Ct>& output) {
  ErrorStats stats;
  double squared = 0.0;
  const std::size_t expected_count =
      config.num_experts * config.expert_layout.ciphertexts_per_expert;
  if (output.size() != expected_count) {
    throw std::runtime_error("RotAcc compact output count mismatch: expected " +
                             std::to_string(expected_count) + ", got " +
                             std::to_string(output.size()));
  }
  std::vector<std::vector<Complex>> decoded(output.size());
  for (std::size_t i = 0; i < output.size(); ++i) {
    decoded[i] = Decrypt(env, output[i]);
  }
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    for (std::size_t rank = 0; rank < config.top_t; ++rank) {
      const int token = assignment[expert][rank];
      double rank_max_abs = 0.0;
      for (std::size_t dim = 0; dim < config.hidden_size; ++dim) {
        const std::size_t token_ct = dim / config.dims_per_ct;
        const std::size_t local_dim = dim % config.dims_per_ct;
        const std::size_t expert_ct =
            token_ct / config.TokenCiphertextsPerDimensionShard();
        const std::size_t lane =
            token_ct % config.TokenCiphertextsPerDimensionShard();
        const std::size_t compact_dim =
            local_dim * config.TokenCiphertextsPerDimensionShard() + lane;
        const double actual =
            decoded[expert * config.expert_layout.ciphertexts_per_expert +
                    expert_ct]
                   [config.expert_layout.Slot(compact_dim, rank)]
                       .real();
        ObserveActual(stats, actual);
        rank_max_abs = std::max(rank_max_abs, std::abs(actual));
        if (token < 0) {
          stats.empty_max = std::max(stats.empty_max, std::abs(actual));
          continue;
        }
        const double error = actual - embeddings[token][dim];
        if (!std::isfinite(error)) stats.finite = false;
        squared += error * error;
        stats.max_abs = std::max(stats.max_abs, std::abs(error));
        ++stats.checked;
      }
      FinishRankSupport(stats, token >= 0, rank_max_abs);
    }
  }
  stats.rmse = std::sqrt(squared / std::max<std::size_t>(1, stats.checked));
  return stats;
}

bool PrintStats(const std::string& name, const ErrorStats& stats,
                std::size_t output_count) {
  const bool pass = stats.finite && stats.max_abs < kErrorLimit &&
                    stats.empty_max < kErrorLimit &&
                    stats.padding_max < kErrorLimit &&
                    stats.support_mismatch == 0;
  std::cout << "[" << name << "] checked_values=" << stats.checked
            << " RMSE=" << std::scientific << stats.rmse
            << " max_abs_error=" << stats.max_abs
            << " empty_rank_max_abs=" << stats.empty_max
            << " padding_max_abs=" << stats.padding_max
            << " nonzero_support_mismatch=" << stats.support_mismatch
            << " output_cts=" << output_count
            << " result=" << (pass ? "PASS" : "FAIL") << std::endl;
  return pass;
}

void PrintMetadata(const std::string& label, const Environment& env,
                   const std::vector<Ct>& values) {
  if (values.empty()) {
    std::cout << "[Metadata] " << label << " count=0" << std::endl;
    return;
  }
  const auto& first = values.front();
  const auto np = first.GetNP();
  std::cout << "[Metadata] " << label << " count=" << values.size()
            << " level=" << env.context->param_.NPToLevel(np)
            << " scale=" << std::scientific << std::setprecision(12)
            << first.GetScale() << " NP(main=" << np.num_main_
            << ",ter=" << np.num_ter_ << ",aux=" << np.num_aux_ << ")"
            << std::endl;
}

std::vector<Ct> MakeRoutingMasks(Environment& env, const Config& config,
                                 bool integrated, Assignment& assignment,
                                 Assignment* score_assignment) {
  if (!integrated) {
    if (score_assignment) *score_assignment = assignment;
    const auto messages = cheddar::moe::PackRankMasks(config, assignment);
    return EncryptMessages(env, messages, 4);
  }
  const auto scores = MakeScores(config);
  assignment = AssignmentFromScores(config, scores);
  if (score_assignment) *score_assignment = assignment;
  cheddar::moe::RoutingConfig routing_config;
  routing_config.sequence_length = config.sequence_length;
  routing_config.num_experts = config.num_experts;
  routing_config.semantic_num_experts = config.num_experts_model;
  routing_config.top_k =
      config.top_k_model == 0 ? config.top_k : config.top_k_model;
  routing_config.top_t_override =
      config.top_t_model == 0 ? config.top_t : config.top_t_model;
  routing_config.capacity_factor_numerator = config.capacity_factor_numerator;
  routing_config.capacity_factor_denominator =
      config.capacity_factor_denominator;
  std::vector<std::vector<Complex>> packed(
      routing_config.NumStage1Ciphertexts(),
      std::vector<Complex>(routing_config.num_slots, Complex{0.0, 0.0}));
  for (std::size_t expert = 0; expert < config.num_experts; ++expert) {
    const std::size_t logical_block =
        expert / routing_config.Stage1BlockSize();
    const std::size_t score_ct =
        logical_block / routing_config.Stage1BlocksPerCiphertext();
    const std::size_t local_block =
        logical_block % routing_config.Stage1BlocksPerCiphertext();
    const std::size_t local_expert =
        expert % routing_config.Stage1BlockSize();
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
      packed[score_ct]
            [local_block * routing_config.Stage1BlockSlots() +
             local_expert * routing_config.Stage1BlockSize() *
                 config.sequence_length +
             token] = scores[expert][token];
    }
  }
  std::vector<Ct> encrypted =
      EncryptMessages(env, packed, env.parameter->default_encryption_level_);
  cheddar::moe::RoutingEngine routing(env.context, *env.interface,
                                      routing_config);
  routing.Prepare();
  routing.Bootstrap(encrypted);
  auto result = routing.Evaluate(encrypted);
  const int level =
      env.context->param_.NPToLevel(result.rank_masks.front().GetNP());
  std::cout << "[Routing->Dispatch] rank_masks=" << result.rank_masks.size()
            << " level=" << level << " scale=" << std::setprecision(12)
            << result.rank_masks.front().GetScale()
            << " NP(main=" << result.rank_masks.front().GetNP().num_main_
            << ",ter=" << result.rank_masks.front().GetNP().num_ter_
            << ",aux=" << result.rank_masks.front().GetNP().num_aux_ << ")"
            << std::endl;
  if (level != 4) throw std::runtime_error("Routing rank mask level is not 4");
  const Assignment boundary_assignment =
      DecodeRoutingAssignmentForVerification(env, config, result.rank_masks);
  PrintAssignmentDifference(assignment, boundary_assignment);
  assignment = boundary_assignment;
  return std::move(result.rank_masks);
}

void ValidateSparseExpertLayoutCases() {
  struct Case {
    const char* name;
    std::size_t block_size;
    std::size_t top_t;
    std::size_t semantic_top_t;
    std::size_t hidden_size;
    std::size_t expected_rank_stride;
    std::size_t expected_rank_blocks;
    std::size_t expected_dimension_shards;
    std::size_t expected_ciphertexts;
  };
  const std::vector<Case> cases = {
      {"qwen", 16, 16, 16, 2048, 16, 1, 1, 1},
      {"deepseek", 16, 32, 24, 2048, 16, 2, 1, 2},
      {"granite", 32, 64, 64, 1024, 32, 2, 1, 2},
      {"gpt-style", 64, 32, 32, 768, 32, 1, 1, 1},
  };

  for (const auto& test_case : cases) {
    const auto plan = cheddar::moe::PlanSparseExpertLayout(
        1U << 15, test_case.hidden_size, test_case.top_t,
        test_case.block_size,
        cheddar::moe::SparseExpertLayoutPolicy::kRankBlocked);
    const auto legacy = cheddar::moe::PlanSparseExpertLayout(
        1U << 15, test_case.hidden_size, test_case.top_t,
        test_case.block_size,
        cheddar::moe::SparseExpertLayoutPolicy::kLegacyDimensionMajor);
    if (plan.rank_stride != test_case.expected_rank_stride ||
        plan.num_rank_blocks != test_case.expected_rank_blocks ||
        plan.num_dimension_shards != test_case.expected_dimension_shards ||
        plan.ciphertexts_per_expert != test_case.expected_ciphertexts ||
        plan.ciphertexts_per_expert > legacy.ciphertexts_per_expert) {
      throw std::logic_error(std::string(test_case.name) +
                             " sparse Expert layout derivation mismatch");
    }

    std::vector<std::vector<std::uint8_t>> used(
        plan.ciphertexts_per_expert,
        std::vector<std::uint8_t>(plan.num_slots, 0));
    std::vector<std::vector<double>> packed(
        plan.ciphertexts_per_expert,
        std::vector<double>(plan.num_slots, 0.0));
    for (std::size_t dimension = 0; dimension < plan.hidden_size;
         ++dimension) {
      for (std::size_t rank = 0; rank < plan.top_t; ++rank) {
        const auto [ciphertext, slot] = plan.Locate(dimension, rank);
        if (used[ciphertext][slot] != 0) {
          throw std::logic_error(std::string(test_case.name) +
                                 " sparse Expert slot collision");
        }
        used[ciphertext][slot] = 1;
        packed[ciphertext][slot] =
            static_cast<double>((dimension + 1) * 1000 + rank + 1);
      }
    }
    for (std::size_t dimension = 0; dimension < plan.hidden_size;
         ++dimension) {
      for (std::size_t rank = 0; rank < plan.top_t; ++rank) {
        const auto [ciphertext, slot] = plan.Locate(dimension, rank);
        const double expected =
            static_cast<double>((dimension + 1) * 1000 + rank + 1);
        if (packed[ciphertext][slot] != expected) {
          throw std::logic_error(std::string(test_case.name) +
                                 " sparse Expert pack/unpack mismatch");
        }
      }
    }

    std::vector<std::vector<std::vector<double>>> semantic(
        2, std::vector<std::vector<double>>(
               plan.ciphertexts_per_expert,
               std::vector<double>(plan.num_slots, 0.0)));
    for (std::size_t dimension = 0; dimension < plan.hidden_size;
         ++dimension) {
      for (std::size_t rank = 0; rank < test_case.semantic_top_t; ++rank) {
        const auto [ciphertext, slot] = plan.Locate(dimension, rank);
        semantic[0][ciphertext][slot] = 1.0;
      }
    }
    for (std::size_t rank = test_case.semantic_top_t; rank < plan.top_t;
         ++rank) {
      for (std::size_t dimension = 0; dimension < plan.hidden_size;
           ++dimension) {
        const auto [ciphertext, slot] = plan.Locate(dimension, rank);
        if (semantic[0][ciphertext][slot] != 0.0) {
          throw std::logic_error(std::string(test_case.name) +
                                 " semantic padding rank is nonzero");
        }
      }
    }
    for (const auto& ciphertext : semantic[1]) {
      if (std::any_of(ciphertext.begin(), ciphertext.end(),
                      [](double value) { return value != 0.0; })) {
        throw std::logic_error(std::string(test_case.name) +
                               " padded expert is nonzero");
      }
    }
    std::cout << "[SparseExpertLayoutCase] name=" << test_case.name
              << " policy=rank-blocked rank_stride=" << plan.rank_stride
              << " rank_blocks=" << plan.num_rank_blocks
              << " dims_per_ct=" << plan.dims_per_ciphertext
              << " dimension_shards=" << plan.num_dimension_shards
              << " cts_per_expert=" << plan.ciphertexts_per_expert
              << " result=PASS" << std::endl;
  }

  const auto synthetic = cheddar::moe::PlanSparseExpertLayout(
      1024, 300, 24, 8,
      cheddar::moe::SparseExpertLayoutPolicy::kRankBlocked);
  if (synthetic.rank_stride != 8 || synthetic.num_rank_blocks != 3 ||
      synthetic.dims_per_ciphertext != 128 ||
      synthetic.num_dimension_shards != 3 ||
      synthetic.ciphertexts_per_expert != 9 ||
      synthetic.CiphertextIndex(2, 2) != 8) {
    throw std::logic_error("synthetic multi-shard layout mismatch");
  }

  auto expect_throw = [](auto&& operation, const char* context) {
    try {
      operation();
    } catch (const std::exception&) {
      return;
    }
    throw std::logic_error(std::string(context) + " did not reject input");
  };
  expect_throw(
      [] {
        (void)cheddar::moe::PlanSparseExpertLayout(
            1000, 128, 32, 16,
            cheddar::moe::SparseExpertLayoutPolicy::kRankBlocked);
      },
      "invalid sparse Expert divisibility");
  expect_throw([&] { (void)synthetic.CiphertextIndex(3, 0); },
               "out-of-range rank block");
  expect_throw([&] { (void)synthetic.CiphertextIndex(0, 3); },
               "out-of-range dimension shard");
  expect_throw([&] { (void)synthetic.Slot(128, 0); },
               "out-of-range local dimension");
  expect_throw([&] { (void)synthetic.Slot(0, 8); },
               "out-of-range local rank");

  const auto automatic = cheddar::moe::PlanSparseExpertLayout(
      1U << 15, 2048, 32, 16,
      cheddar::moe::SparseExpertLayoutPolicy::kAuto);
  if (automatic.policy !=
      cheddar::moe::SparseExpertLayoutPolicy::kLegacyDimensionMajor) {
    throw std::logic_error("auto sparse Expert policy enabled before gate");
  }
  std::cout << "[SparseExpertLayoutCase] name=synthetic-multi-shard"
            << " policy=rank-blocked rank_stride=" << synthetic.rank_stride
            << " rank_blocks=" << synthetic.num_rank_blocks
            << " dims_per_ct=" << synthetic.dims_per_ciphertext
            << " dimension_shards=" << synthetic.num_dimension_shards
            << " cts_per_expert=" << synthetic.ciphertexts_per_expert
            << " result=PASS" << std::endl;
}

struct Options {
  std::string method = "all";
  bool integrated = false;
  bool check_layout = false;
  bool profile_stages = false;
  bool independent_jkls = false;
  bool expert_layout_explicit = false;
  std::string parameters =
      std::string(MOE_PARAMETER_DIR) + "/" +
      cheddar::moe::kDefaultParameterFilename;
  std::string debug_dir;
  std::size_t warmup = 1;
  std::size_t runs = 5;
  Config config;
};

Options Parse(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
      return argv[i];
    };
    if (arg == "--method")
      options.method = next();
    else if (arg == "--integrated")
      options.integrated = true;
    else if (arg == "--check-layout")
      options.check_layout = true;
    else if (arg == "--profile-stages")
      options.profile_stages = true;
    else if (arg == "--independent-jkls")
      options.independent_jkls = true;
    else if (arg == "--expert-layout") {
      options.config.expert_layout_policy =
          cheddar::moe::ParseSparseExpertLayoutPolicy(next());
      options.expert_layout_explicit = true;
    } else if (arg == "--parameters")
      options.parameters = next();
    else if (arg == "--debug-dir")
      options.debug_dir = next();
    else if (arg == "--warmup")
      options.warmup = std::stoull(next());
    else if (arg == "--runs")
      options.runs = std::stoull(next());
    else if (arg == "--num-experts")
      options.config.num_experts = std::stoull(next());
    else if (arg == "--hidden-size")
      options.config.hidden_size = std::stoull(next());
    else if (arg == "--sequence-length")
      options.config.sequence_length = std::stoull(next());
    else if (arg == "--top-k")
      options.config.top_k = std::stoull(next());
    else if (arg == "--capacity-factor") {
      const auto factor = cheddar::moe::ParseCapacityFactor(next());
      options.config.capacity_factor_numerator = factor.numerator;
      options.config.capacity_factor_denominator = factor.denominator;
    } else
      throw std::invalid_argument("Unknown argument: " + arg);
  }
  if (options.method != "all" && options.method != "rotacc" &&
      options.method != "naive" && options.method != "ccmm") {
    throw std::invalid_argument("Unknown dispatch method: " + options.method);
  }
  if (options.runs == 0) {
    throw std::invalid_argument("--runs must be positive");
  }
  if (options.independent_jkls && options.method != "ccmm") {
    throw std::invalid_argument("--independent-jkls requires --method ccmm");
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

template <typename Runner>
void Benchmark(const std::string& name, Runner&& runner, std::size_t warmup,
               std::size_t runs) {
  for (std::size_t i = 0; i < warmup; ++i) {
    (void)runner();
    cudaDeviceSynchronize();
  }
  std::vector<double> samples;
  for (std::size_t i = 0; i < runs; ++i) {
    cudaDeviceSynchronize();
    const auto start = std::chrono::steady_clock::now();
    (void)runner();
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
          : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
  std::cout << "[Benchmark] " << name << " samples=";
  for (double value : samples)
    std::cout << std::fixed << std::setprecision(6) << value << ' ';
  std::cout << "median_s=" << median << " min_s=" << sorted.front()
            << " max_s=" << sorted.back() << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = Parse(argc, argv);
    cheddar::moe::ValidateDispatchLayouts(options.config);
    cheddar::moe::ValidateCCMMDispatchOutputLayout(options.config);
    ValidateSparseExpertLayoutCases();
    std::cout << "Cheddar dispatch: G_model="
              << options.config.sequence_length
              << " E_model=" << options.config.num_experts_model
              << " E_layout=" << options.config.num_experts
              << " K_model=" << options.config.top_k_model
              << " K_layout=" << options.config.top_k
              << " U_model=" << options.config.top_t_model
              << " U_layout=" << options.config.top_t
              << " D_model=" << options.config.hidden_size_model
              << " D_layout=" << options.config.hidden_size
              << " D_naive_stride="
              << options.config.SequentialHiddenStride()
              << " block=" << options.config.block_size
              << " rank_blocks=" << options.config.num_r_blocks
              << " mask_cts=" << options.config.num_mask_cts
              << " expert_layout_requested="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     options.config.expert_layout.requested_policy)
              << " expert_layout="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     options.config.expert_layout.policy)
              << " expert_rank_stride="
              << options.config.expert_layout.rank_stride
              << " expert_rank_blocks="
              << options.config.expert_layout.num_rank_blocks
              << " expert_dims_per_ct="
              << options.config.expert_layout.dims_per_ciphertext
              << " expert_dimension_shards="
              << options.config.expert_layout.num_dimension_shards
              << " expert_cts_per_expert="
              << options.config.expert_layout.ciphertexts_per_expert
              << std::endl;
    if (options.check_layout) {
      std::cout << "dispatch plaintext layout check: PASS" << std::endl;
      return 0;
    }
    Environment env = LoadEnvironment(options.parameters);
    auto synthetic_inputs = MakeReferenceSyntheticInputs(options.config);
    Assignment assignment = std::move(synthetic_inputs.assignment);
    const Embeddings embeddings = std::move(synthetic_inputs.embeddings);
    std::unique_ptr<DebugRecorder> debug;
    if (!options.debug_dir.empty()) {
      debug = std::make_unique<DebugRecorder>(options.debug_dir, env);
      debug->RecordEmbeddings("input_embeddings", embeddings);
      std::cout << "[Debug] directory=" << debug->Root() << std::endl;
    }
    Assignment score_assignment;
    auto rank_masks = MakeRoutingMasks(env, options.config, options.integrated,
                                       assignment, &score_assignment);
    PrintMetadata("rank_masks", env, rank_masks);
    if (debug) {
      debug->RecordAssignment("plaintext_score_assignment", score_assignment);
      debug->RecordAssignment("verification_boundary_assignment", assignment);
      debug->RecordCiphertexts("routing_rank_mask", rank_masks);
    }
    cheddar::moe::DispatchDebugHandler debug_handler;
    if (debug) debug_handler = debug->Handler();
    bool all_passed = true;

    auto method_enabled = [&](const std::string& name) {
      return options.method == "all" || options.method == name;
    };
    if (method_enabled("rotacc")) {
      cheddar::moe::RotAccDispatch dispatch(env.context, *env.interface,
                                            options.config, debug_handler);
      dispatch.Prepare(rank_masks);
      auto token = EncryptMessages(
          env, cheddar::moe::PackInterleavedTokens(options.config, embeddings),
          env.parameter->default_encryption_level_);
      LevelDown(env, token, dispatch.InputMaskLevel() - 1);
      PrintMetadata("rotacc_token_input", env, token);
      std::vector<Ct> output;
      Benchmark(
          "rotacc_core",
          [&] {
            output = dispatch.Evaluate(rank_masks, token);
            return output.size();
          },
          options.warmup, options.runs);
      PrintMetadata("rotacc_raw_output", env, output);
      std::vector<Ct> compact;
      Benchmark(
          "rotacc_compact",
          [&] {
            compact = dispatch.CompactToExpertInput(output);
            return compact.size();
          },
          options.warmup, options.runs);
      Benchmark(
          "rotacc_core_compact",
          [&] {
            output = dispatch.Evaluate(rank_masks, token);
            compact = dispatch.CompactToExpertInput(output);
            return compact.size();
          },
          options.warmup, options.runs);
      PrintMetadata("rotacc_compact_output", env, compact);
      const auto stats =
          VerifyRaw(env, options.config, assignment, embeddings, output);
      all_passed &= PrintStats("rotacc_raw", stats, output.size());
      const auto dense_stats = VerifyRotAccCompact(
          env, options.config, assignment, embeddings, compact);
      all_passed &= PrintStats("rotacc_compact", dense_stats, compact.size());
    }
    if (method_enabled("naive")) {
      cheddar::moe::NaiveDispatch dispatch(env.context, *env.interface,
                                           options.config, debug_handler);
      dispatch.Prepare(rank_masks);
      auto token = EncryptMessages(
          env, cheddar::moe::PackSequentialTokens(options.config, embeddings),
          env.parameter->default_encryption_level_);
      LevelDown(env, token, dispatch.InputMaskLevel() - 2);
      PrintMetadata("naive_token_input", env, token);
      std::vector<Ct> output;
      Benchmark(
          "naive",
          [&] {
            output = dispatch.Evaluate(rank_masks, token);
            return output.size();
          },
          options.warmup, options.runs);
      PrintMetadata("naive_output", env, output);
      const auto stats =
          VerifyNaive(env, options.config, assignment, embeddings, output);
      all_passed &= PrintStats("naive", stats, output.size());
    }
    if (method_enabled("ccmm")) {
      if (options.independent_jkls) {
        std::cout << "[Baseline] independent interleaved JKLS" << std::endl;
      }
      cheddar::moe::CCMMDispatch dispatch(env.context, *env.interface,
                                          options.config, debug_handler,
                                          options.profile_stages,
                                          options.independent_jkls);
      dispatch.Prepare(rank_masks);
      auto token = EncryptMessages(
          env, cheddar::moe::PackInterleavedTokens(options.config, embeddings),
          dispatch.InputMaskLevel(), rank_masks.front().GetScale());
      PrintMetadata("ccmm_token_input", env, token);
      std::vector<Ct> output;
      Benchmark(
          "ccmm",
          [&] {
            output = dispatch.Evaluate(rank_masks, token);
            return output.size();
          },
          options.warmup, options.runs);
      PrintMetadata("ccmm_output", env, output);
      const auto stats =
          VerifyDense(env, options.config, assignment, embeddings, output);
      all_passed &= PrintStats("ccmm", stats, output.size());
    }
    return all_passed ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_dispatch failed: " << error.what() << std::endl;
    return 1;
  }
}
