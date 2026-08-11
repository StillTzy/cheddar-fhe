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
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include "UserInterface.h"
#include "combine/combine.h"
#include "common/layout.h"
#include "common/utils.h"
#include "dispatch/dispatch.h"
#include "expert/expert.h"
#include "extension/BootContext.h"
#include "extension/BootParameter.h"
#include "expert/gelu.h"

namespace {

using Clock = std::chrono::steady_clock;
using Word = cheddar::moe::RoutingWord;
using Ct = cheddar::Ciphertext<Word>;
using cheddar::Complex;
using cheddar::EvkRequest;
using cheddar::Plaintext;
using cheddar::moe::CombineConfig;
using cheddar::moe::DispatchConfig;
using cheddar::moe::Embeddings;
using cheddar::moe::ExpertConfig;
using cheddar::moe::GeluData;
using cheddar::moe::GeluExpert;
using cheddar::moe::RankAssignment;

struct Environment {
  std::unique_ptr<cheddar::Parameter<Word>> parameters;
  std::shared_ptr<cheddar::BootContext<Word>> context;
  std::unique_ptr<cheddar::UserInterface<Word>> interface;
};

Environment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open parameters: " + path);
  const nlohmann::json config = nlohmann::json::parse(stream);
  auto parameters = std::make_unique<cheddar::Parameter<Word>>(
      config.at("log_degree"),
      std::ldexp(1.0, config.at("log_default_scale").get<int>()),
      config.at("default_encryption_level"),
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
  auto context = cheddar::BootContext<Word>::Create(
      *parameters,
      cheddar::BootParameter(parameters->max_level_,
                             config.at("num_cts_levels"),
                             config.at("num_stc_levels")));
  auto interface =
      std::make_unique<cheddar::UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

Ct EncryptAt(const Environment& environment,
             const std::vector<Complex>& message, int level) {
  Plaintext<Word> plaintext;
  environment.context->encoder_.Encode(
      plaintext, level, environment.parameters->GetScale(level), message);
  Ct ciphertext;
  environment.interface->Encrypt(ciphertext, plaintext);
  return ciphertext;
}

std::vector<Ct> EncryptMessages(
    const Environment& environment,
    const std::vector<std::vector<Complex>>& messages, int level) {
  std::vector<Ct> result;
  result.reserve(messages.size());
  for (const auto& message : messages) {
    result.push_back(EncryptAt(environment, message, level));
  }
  return result;
}

void LevelDown(const Environment& environment, std::vector<Ct>& values,
               int target_level) {
  for (auto& value : values) {
    const int current = cheddar::moe::utils::Level(*environment.context, value);
    if (current < target_level) {
      throw std::invalid_argument("Pipeline input cannot be levelled up");
    }
    if (current > target_level) {
      Ct lowered;
      environment.context->LevelDown(lowered, value, target_level);
      value = std::move(lowered);
    }
  }
}

std::vector<Complex> Decrypt(const Environment& environment,
                             const Ct& ciphertext) {
  Plaintext<Word> plaintext;
  environment.interface->Decrypt(plaintext, ciphertext);
  std::vector<Complex> decoded;
  environment.context->encoder_.Decode(decoded, plaintext);
  return decoded;
}

void PrintMetadata(const Environment& environment, const std::string& label,
                   const std::vector<Ct>& values) {
  if (values.empty()) {
    std::cout << "[Metadata] " << label << " count=0" << std::endl;
    return;
  }
  const auto np = values.front().GetNP();
  std::cout << "[Metadata] " << label << " count=" << values.size()
            << " level=" << environment.parameters->NPToLevel(np)
            << " scale=" << std::scientific << values.front().GetScale()
            << " NP(main=" << np.num_main_ << ",ter=" << np.num_ter_
            << ",aux=" << np.num_aux_ << ")" << std::endl;
}

double Milliseconds(Clock::time_point start) {
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

struct GpuMemoryTracker {
  std::size_t maximum_used = 0;

  void Observe(const std::string& label) {
    cudaDeviceSynchronize();
    std::size_t free = 0;
    std::size_t total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
      throw std::runtime_error("cudaMemGetInfo failed");
    }
    const std::size_t used = total - free;
    maximum_used = std::max(maximum_used, used);
    constexpr double kMiB = 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(3)
              << "[Memory] " << label << " gpu_used_snapshot_mib="
              << static_cast<double>(used) / kMiB
              << " gpu_total_mib=" << static_cast<double>(total) / kMiB
              << std::endl;
  }
};

Embeddings GenerateEmbeddings(const DispatchConfig& config) {
  std::mt19937 generator(777);
  std::uniform_real_distribution<double> distribution(-0.01, 0.01);
  Embeddings embeddings(config.sequence_length,
                        std::vector<double>(config.hidden_size));
  for (auto& token : embeddings) {
    for (double& value : token) value = distribution(generator);
  }
  return embeddings;
}

std::vector<std::vector<double>> ApplyGelu(
    std::vector<std::vector<double>> values) {
  for (auto& dimension : values) {
    for (double& value : dimension) {
      value = 0.5 * value *
              (1.0 + std::erf(value / std::sqrt(2.0)));
    }
  }
  return values;
}

std::vector<double> PlainReference(const DispatchConfig& dispatch,
                                   const ExpertConfig& expert,
                                   const RankAssignment& assignment,
                                   const Embeddings& embeddings,
                                   const GeluData& data) {
  std::vector<double> expected(dispatch.sequence_length * dispatch.hidden_size,
                               0.0);
  for (std::size_t expert_index = 0;
       expert_index < dispatch.num_experts; ++expert_index) {
    for (std::size_t rank_block = 0;
         rank_block < dispatch.expert_layout.num_rank_blocks; ++rank_block) {
      std::vector<std::vector<double>> local(
          expert.input_dim, std::vector<double>(expert.batch_size, 0.0));
      const std::size_t active_ranks =
          dispatch.expert_layout.ActiveRanks(rank_block, dispatch.top_t);
      for (std::size_t local_rank = 0; local_rank < active_ranks;
           ++local_rank) {
        const std::size_t rank =
            rank_block * dispatch.expert_layout.rank_stride + local_rank;
        const int token = assignment[expert_index][rank];
        if (token < 0) continue;
        for (std::size_t dimension = 0; dimension < expert.input_dim;
             ++dimension) {
          local[dimension][local_rank] =
              embeddings[static_cast<std::size_t>(token)][dimension];
        }
      }
      auto hidden = cheddar::moe::ApplyLinearPlain(
          expert, local, data.w1, expert.hidden_dim);
      hidden = ApplyGelu(std::move(hidden));
      const auto output = cheddar::moe::ApplyLinearPlain(
          expert, hidden, data.w2, expert.output_dim);
      for (std::size_t local_rank = 0; local_rank < active_ranks;
           ++local_rank) {
        const std::size_t rank =
            rank_block * dispatch.expert_layout.rank_stride + local_rank;
        const int token = assignment[expert_index][rank];
        if (token < 0) continue;
        for (std::size_t dimension = 0; dimension < expert.output_dim;
             ++dimension) {
          expected[static_cast<std::size_t>(token) * expert.output_dim +
                   dimension] += output[dimension][local_rank];
        }
      }
    }
  }
  return expected;
}

struct ErrorStats {
  double rmse = 0.0;
  double mean_abs = 0.0;
  double max_abs = 0.0;
  double inactive_max_abs = 0.0;
  double relative_p50 = 0.0;
  double relative_p95 = 0.0;
  double relative_p99 = 0.0;
  std::size_t nonfinite = 0;
};

double Quantile(std::vector<double>& values, double probability) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(
      std::floor(probability * static_cast<double>(values.size() - 1)));
  return values[index];
}

ErrorStats VerifyFinal(const Environment& environment,
                       const CombineConfig& combine,
                       const std::vector<Ct>& output,
                       const std::vector<double>& expected) {
  if (output.size() !=
      combine.num_c_blocks * combine.expert_layout.num_dimension_shards) {
    throw std::invalid_argument("Pipeline final ciphertext count mismatch");
  }
  ErrorStats stats;
  double squared = 0.0;
  std::size_t checked = 0;
  std::vector<double> relative;
  for (std::size_t c_block = 0; c_block < combine.num_c_blocks; ++c_block) {
    for (std::size_t dimension_shard = 0;
         dimension_shard < combine.expert_layout.num_dimension_shards;
         ++dimension_shard) {
      const std::size_t ct_index =
          c_block * combine.expert_layout.num_dimension_shards +
          dimension_shard;
      const auto decoded = Decrypt(environment, output[ct_index]);
      for (std::size_t local_dimension = 0;
           local_dimension < combine.expert_layout.dims_per_ciphertext;
           ++local_dimension) {
        const std::size_t dimension =
            dimension_shard * combine.expert_layout.dims_per_ciphertext +
            local_dimension;
        for (std::size_t local_token = 0;
             local_token < combine.block_size; ++local_token) {
          const std::size_t token =
              c_block * combine.block_size + local_token;
          const double actual =
              decoded[combine.expert_layout.Slot(local_dimension, local_token)]
                  .real();
          if (!std::isfinite(actual)) {
            ++stats.nonfinite;
            continue;
          }
          if (token >= combine.sequence_length ||
              dimension >= combine.hidden_size) {
            stats.inactive_max_abs =
                std::max(stats.inactive_max_abs, std::abs(actual));
            continue;
          }
          const double reference =
              expected[token * combine.hidden_size + dimension];
          const double error = std::abs(actual - reference);
          stats.mean_abs += error;
          squared += error * error;
          stats.max_abs = std::max(stats.max_abs, error);
          relative.push_back(error / std::max(std::abs(reference), 1e-8));
          ++checked;
        }
      }
    }
  }
  if (checked != 0) {
    stats.mean_abs /= static_cast<double>(checked);
    stats.rmse = std::sqrt(squared / static_cast<double>(checked));
  }
  stats.relative_p50 = Quantile(relative, 0.50);
  stats.relative_p95 = Quantile(relative, 0.95);
  stats.relative_p99 = Quantile(relative, 0.99);
  return stats;
}

void MergeRequests(EvkRequest& destination, const EvkRequest& source) {
  for (const auto& [rotation, level] : source) {
    destination.AddRequest(rotation, level);
  }
}

void PrintRequest(const std::string& label, const EvkRequest& request) {
  std::cout << "[Keys] " << label
            << " logical_rotation_requests=" << request.size() << std::endl;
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
    std::cout << "[Keys] " << label << " level=" << level
              << " rotations=" << count << std::endl;
  }
}

struct Sample {
  double dispatch_ms = 0.0;
  double compact_ms = 0.0;
  double expert_core_ms = 0.0;
  double expert_prepare_ms = 0.0;
  double expert_observed_ms = 0.0;
  double combine_ms = 0.0;
  double compute_ms = 0.0;
  double observed_ms = 0.0;
};

struct Evaluation {
  std::vector<Ct> output;
  Sample sample;
};

Evaluation EvaluatePipeline(const Environment& environment,
                            const DispatchConfig& dispatch_config,
                            const ExpertConfig& expert_config,
                            cheddar::moe::RotAccDispatch& dispatch,
                            GeluExpert& expert,
                            cheddar::moe::RotAccCombine& combine,
                            const std::vector<Ct>& rank_masks,
                            const std::vector<Ct>& token_inputs) {
  Evaluation evaluation;
  cudaDeviceSynchronize();
  const auto observed_start = Clock::now();

  auto start = Clock::now();
  auto dispatched = dispatch.Evaluate(rank_masks, token_inputs);
  evaluation.sample.dispatch_ms = Milliseconds(start);

  start = Clock::now();
  auto compact = dispatch.CompactToExpertInput(dispatched);
  evaluation.sample.compact_ms = Milliseconds(start);

  std::vector<Ct> expert_outputs;
  expert_outputs.reserve(dispatch_config.num_experts *
                         dispatch_config.expert_layout.ciphertexts_per_expert);
  start = Clock::now();
  for (std::size_t expert_index = 0;
       expert_index < dispatch_config.num_experts; ++expert_index) {
    for (std::size_t rank_block = 0;
         rank_block < dispatch_config.expert_layout.num_rank_blocks;
         ++rank_block) {
      std::vector<Ct> expert_inputs;
      expert_inputs.reserve(expert_config.InputCiphertexts());
      for (std::size_t dimension_shard = 0;
           dimension_shard < expert_config.InputCiphertexts();
           ++dimension_shard) {
        const std::size_t expert_ct =
            dispatch_config.expert_layout.CiphertextIndex(rank_block,
                                                          dimension_shard);
        expert_inputs.push_back(std::move(
            compact[expert_index *
                        dispatch_config.expert_layout.ciphertexts_per_expert +
                    expert_ct]));
      }
      auto result = expert.Evaluate(expert_inputs);
      evaluation.sample.expert_core_ms += result.timing.core_ms;
      evaluation.sample.expert_prepare_ms += result.timing.w1.prepare_ms +
                                             result.timing.w2.prepare_ms;
      for (auto& output : result.output) {
        expert_outputs.push_back(std::move(output));
      }
    }
  }
  evaluation.sample.expert_observed_ms = Milliseconds(start);

  start = Clock::now();
  evaluation.output = combine.Evaluate(rank_masks, expert_outputs);
  evaluation.sample.combine_ms = Milliseconds(start);
  evaluation.sample.compute_ms = evaluation.sample.dispatch_ms +
                                 evaluation.sample.compact_ms +
                                 evaluation.sample.expert_core_ms +
                                 evaluation.sample.combine_ms;
  evaluation.sample.observed_ms = Milliseconds(observed_start);
  return evaluation;
}

double Median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if ((values.size() & 1U) != 0) return values[middle];
  return 0.5 * (values[middle - 1] + values[middle]);
}

void PrintSummary(const std::vector<Sample>& samples) {
  auto summarize = [&](const std::string& label, auto member) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*member);
    const double median = Median(values);
    std::vector<double> deviations;
    deviations.reserve(values.size());
    for (double value : values) deviations.push_back(std::abs(value - median));
    const auto [minimum, maximum] =
        std::minmax_element(values.begin(), values.end());
    std::cout << std::fixed << std::setprecision(6)
              << "[Summary] " << label << " samples=" << values.size()
              << " median_ms=" << median << " min_ms=" << *minimum
              << " max_ms=" << *maximum
              << " mad_ms=" << Median(std::move(deviations)) << std::endl;
  };
  summarize("compute_excluding_prepare", &Sample::compute_ms);
  summarize("dispatch", &Sample::dispatch_ms);
  summarize("compact", &Sample::compact_ms);
  summarize("expert_core_excluding_prepare", &Sample::expert_core_ms);
  summarize("combine", &Sample::combine_ms);
  summarize("expert_prepare_only", &Sample::expert_prepare_ms);
  summarize("observed_including_expert_prepare", &Sample::observed_ms);
}

void ValidateCompatibleLayouts(const DispatchConfig& dispatch,
                               const CombineConfig& combine,
                               const ExpertConfig& expert) {
  cheddar::moe::ValidateDispatchLayouts(dispatch);
  combine.Validate();
  cheddar::moe::ValidateExpertLayout(expert);
  if (dispatch.sequence_length != combine.sequence_length ||
      dispatch.num_experts != combine.num_experts ||
      dispatch.hidden_size != combine.hidden_size ||
      dispatch.top_t != combine.top_t ||
      !cheddar::moe::SameSparseExpertLayout(dispatch.expert_layout,
                                            combine.expert_layout) ||
      expert.input_dim != dispatch.hidden_size ||
      expert.output_dim != combine.hidden_size ||
      expert.batch_size != dispatch.expert_layout.rank_stride ||
      expert.InputCiphertexts() !=
          dispatch.expert_layout.num_dimension_shards ||
      expert.OutputCiphertexts() !=
          combine.expert_layout.num_dimension_shards ||
      dispatch.expert_layout.num_rank_blocks *
              dispatch.expert_layout.rank_stride <
          dispatch.top_t) {
    throw std::invalid_argument("Dispatch/Expert/Combine layouts do not match");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string parameter_path =
        std::string(MOE_PARAMETER_DIR) + "/" +
        cheddar::moe::kDefaultParameterFilename;
    bool check_layout = false;
    std::size_t warmup = 0;
    std::size_t runs = 2;
    std::size_t sequence_length = 128;
    std::size_t model_experts = 8;
    std::size_t model_top_k = 2;
    std::size_t hidden_size = 64;
    std::size_t expert_hidden_size = 64;
    std::size_t polynomial_degree = 127;
    cheddar::moe::Rational capacity_factor{2, 1};
    auto expert_layout_policy =
        cheddar::moe::SparseExpertLayoutPolicy::kAuto;
    auto parse_count = [](const std::string& flag, const char* value) {
      try {
        return static_cast<std::size_t>(std::stoull(value));
      } catch (const std::exception&) {
        throw std::invalid_argument(flag + " expects a non-negative integer");
      }
    };
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--warmup" && index + 1 < argc) {
        warmup = parse_count(argument, argv[++index]);
      } else if (argument == "--runs" && index + 1 < argc) {
        runs = parse_count(argument, argv[++index]);
      } else if (argument == "--sequence-length" && index + 1 < argc) {
        sequence_length = parse_count(argument, argv[++index]);
      } else if (argument == "--num-experts" && index + 1 < argc) {
        model_experts = parse_count(argument, argv[++index]);
      } else if (argument == "--top-k" && index + 1 < argc) {
        model_top_k = parse_count(argument, argv[++index]);
      } else if (argument == "--capacity-factor" && index + 1 < argc) {
        capacity_factor = cheddar::moe::ParseCapacityFactor(argv[++index]);
      } else if (argument == "--hidden-size" && index + 1 < argc) {
        hidden_size = parse_count(argument, argv[++index]);
      } else if (argument == "--expert-hidden-size" &&
                 index + 1 < argc) {
        expert_hidden_size = parse_count(argument, argv[++index]);
      } else if (argument == "--degree" && index + 1 < argc) {
        polynomial_degree = parse_count(argument, argv[++index]);
      } else if (argument == "--expert-layout" && index + 1 < argc) {
        expert_layout_policy =
            cheddar::moe::ParseSparseExpertLayoutPolicy(argv[++index]);
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " [--parameters FILE] [--sequence-length G]"
                  << " [--num-experts E] [--top-k K]"
                  << " [--capacity-factor CF] [--hidden-size D]"
                  << " [--expert-hidden-size H] [--degree N]"
                  << " [--expert-layout legacy|rank-blocked|auto]"
                  << " [--warmup N] [--runs N]"
                  << " [--check-layout]" << std::endl;
        return 2;
      }
    }
    if (runs == 0 || sequence_length == 0 || model_experts == 0 ||
        model_top_k == 0 || hidden_size == 0 || expert_hidden_size == 0 ||
        polynomial_degree == 0) {
      throw std::invalid_argument("pipeline dimensions and runs must be positive");
    }

    const auto layout = cheddar::moe::PlanMoeLayout(
        {.sequence_length = sequence_length,
         .num_experts = model_experts,
         .top_k = model_top_k,
         .hidden_size = hidden_size,
         .capacity_factor = capacity_factor},
        cheddar::moe::MoePaddingPolicy::kDispatchCombine);

    DispatchConfig dispatch_config;
    dispatch_config.sequence_length = layout.sequence_length_layout;
    dispatch_config.num_experts_model = layout.num_experts_model;
    dispatch_config.top_k_model = layout.top_k_model;
    dispatch_config.top_t_model = layout.top_t_model;
    dispatch_config.hidden_size_model = layout.hidden_size_model;
    dispatch_config.num_experts = layout.num_experts_layout;
    dispatch_config.hidden_size = layout.hidden_size_layout;
    dispatch_config.top_k = layout.top_k_layout;
    dispatch_config.top_t_override = layout.top_t_layout;
    dispatch_config.capacity_factor_numerator = capacity_factor.numerator;
    dispatch_config.capacity_factor_denominator = capacity_factor.denominator;
    dispatch_config.expert_layout_policy = expert_layout_policy;
    dispatch_config.Init();

    CombineConfig combine_config;
    combine_config.sequence_length = dispatch_config.sequence_length;
    combine_config.num_experts = dispatch_config.num_experts;
    combine_config.hidden_size = dispatch_config.hidden_size;
    combine_config.top_k = dispatch_config.top_k;
    combine_config.num_experts_model = layout.num_experts_model;
    combine_config.top_k_model = layout.top_k_model;
    combine_config.top_t_model = layout.top_t_model;
    combine_config.hidden_size_model = layout.hidden_size_model;
    combine_config.top_t_override = layout.top_t_layout;
    combine_config.capacity_factor_numerator =
        dispatch_config.capacity_factor_numerator;
    combine_config.capacity_factor_denominator =
        dispatch_config.capacity_factor_denominator;
    combine_config.expert_layout_policy = expert_layout_policy;
    combine_config.Init();

    ExpertConfig expert_config;
    expert_config.input_dim = dispatch_config.hidden_size;
    expert_config.hidden_dim = 64;
    expert_config.output_dim = combine_config.hidden_size;
    expert_config.batch_size = dispatch_config.expert_layout.rank_stride;
    expert_config.hidden_dim = expert_hidden_size;
    expert_config.polynomial_degree = static_cast<int>(polynomial_degree);
    ValidateCompatibleLayouts(dispatch_config, combine_config, expert_config);

    std::cout << "Cheddar Dispatch->GELU Expert->Combine: G_model="
              << layout.sequence_length_model
              << " E_model=" << layout.num_experts_model
              << " E_layout=" << layout.num_experts_layout
              << " K_model=" << layout.top_k_model
              << " K_layout=" << layout.top_k_layout
              << " U_model=" << layout.top_t_model
              << " U_layout=" << layout.top_t_layout
              << " D_model=" << layout.hidden_size_model
              << " D_layout=" << layout.hidden_size_layout
              << " H=" << expert_config.hidden_dim
              << " B=" << expert_config.batch_size
              << " expert_layout_requested="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     dispatch_config.expert_layout.requested_policy)
              << " expert_layout="
              << cheddar::moe::FormatSparseExpertLayoutPolicy(
                     dispatch_config.expert_layout.policy)
              << " expert_rank_stride="
              << dispatch_config.expert_layout.rank_stride
              << " expert_rank_blocks="
              << dispatch_config.expert_layout.num_rank_blocks
              << " expert_dims_per_ct="
              << dispatch_config.expert_layout.dims_per_ciphertext
              << " expert_dimension_shards="
              << dispatch_config.expert_layout.num_dimension_shards
              << " expert_cts_per_expert="
              << dispatch_config.expert_layout.ciphertexts_per_expert
              << " degree=" << expert_config.polynomial_degree
              << " warmup=" << warmup << " runs=" << runs << std::endl;
    std::cout << "[Layout] dispatch_expert_combine=PASS" << std::endl;
    std::cout << "[Boundary] expected levels rank_mask=4 token=3"
              << " dispatch_compact=1 gelu_output=2 combine_output=0"
              << std::endl;
    if (check_layout) return 0;
    if (dispatch_config.expert_layout.policy !=
        cheddar::moe::SparseExpertLayoutPolicy::kLegacyDimensionMajor) {
      throw std::invalid_argument(
          "encrypted RotAcc pipeline currently supports only --expert-layout "
          "legacy");
    }

    GpuMemoryTracker memory;
    memory.Observe("before_environment");
    Environment environment = LoadEnvironment(parameter_path);
    memory.Observe("after_environment");

    const RankAssignment assignment =
        cheddar::moe::MakeSyntheticAssignment(dispatch_config, 42);
    const Embeddings embeddings = GenerateEmbeddings(dispatch_config);
    const GeluData data = cheddar::moe::GenerateGeluData(expert_config, 42);
    const auto expected = PlainReference(dispatch_config, expert_config,
                                         assignment, embeddings, data);

    auto rank_masks = EncryptMessages(
        environment,
        cheddar::moe::PackRankMasks(dispatch_config, assignment), 4);
    auto token_inputs = EncryptMessages(
        environment,
        cheddar::moe::PackInterleavedTokens(dispatch_config, embeddings),
        environment.parameters->default_encryption_level_);
    LevelDown(environment, token_inputs, 3);
    PrintMetadata(environment, "rank_masks_and_combine_scores", rank_masks);
    PrintMetadata(environment, "dispatch_token_inputs", token_inputs);

    cudaDeviceSynchronize();
    const auto prepare_start = Clock::now();
    cheddar::moe::RotAccDispatch dispatch(
        environment.context, *environment.interface, dispatch_config);
    dispatch.Prepare(rank_masks);
    GeluExpert expert(environment.context, *environment.interface,
                      expert_config);
    expert.Prepare(data, dispatch.OutputLevel());
    cheddar::moe::RotAccCombine combine(
        environment.context, *environment.interface, combine_config);
    combine.Prepare(rank_masks);
    const double stage_prepare_ms = Milliseconds(prepare_start);
    if (dispatch.OutputLevel() != expert.InputLevel() ||
        expert.OutputLevel() != combine.ExpertInputLevel()) {
      throw std::runtime_error("Ciphertext level handoff mismatch");
    }
    memory.Observe("after_stage_prepare");

    EvkRequest pipeline_union;
    MergeRequests(pipeline_union, dispatch.RotationRequests());
    MergeRequests(pipeline_union, expert.RotationRequests());
    MergeRequests(pipeline_union, combine.RotationRequests());
    PrintRequest("dispatch", dispatch.RotationRequests());
    PrintRequest("gelu_expert", expert.RotationRequests());
    PrintRequest("combine", combine.RotationRequests());
    PrintRequest("pipeline_union", pipeline_union);
    std::size_t resident_rotations = 0;
    for (const auto& [index, key] : environment.interface->GetEvkMap()) {
      (void)key;
      if (index > 0 &&
          index != cheddar::EvkMap<Word>::kConjugationKeyIndex) {
        ++resident_rotations;
      }
    }
    std::cout << "[Keys] resident_map_entries="
              << environment.interface->GetEvkMap().size()
              << " resident_rotation_keys=" << resident_rotations << std::endl;
    std::cout << std::fixed << std::setprecision(6)
              << "[Preparation] stage_prepare_ms=" << stage_prepare_ms
              << " excluded_from_compute=YES" << std::endl;

    for (std::size_t index = 0; index < warmup; ++index) {
      (void)EvaluatePipeline(environment, dispatch_config, expert_config,
                             dispatch, expert, combine, rank_masks,
                             token_inputs);
      std::cout << "[Warmup] run=" << index + 1 << " complete" << std::endl;
    }

    std::vector<Sample> samples;
    samples.reserve(runs);
    std::vector<Ct> final_output;
    for (std::size_t index = 0; index < runs; ++index) {
      auto evaluation = EvaluatePipeline(
          environment, dispatch_config, expert_config, dispatch, expert,
          combine, rank_masks, token_inputs);
      const auto& sample = evaluation.sample;
      std::cout << std::fixed << std::setprecision(6)
                << "[Timing] run=" << index + 1
                << " dispatch_ms=" << sample.dispatch_ms
                << " compact_ms=" << sample.compact_ms
                << " expert_core_ms=" << sample.expert_core_ms
                << " combine_ms=" << sample.combine_ms
                << " compute_excluding_prepare_ms=" << sample.compute_ms
                << " expert_prepare_only_ms=" << sample.expert_prepare_ms
                << " observed_including_expert_prepare_ms="
                << sample.observed_ms << std::endl;
      samples.push_back(sample);
      final_output = std::move(evaluation.output);
    }
    memory.Observe("after_evaluate");
    PrintSummary(samples);
    PrintMetadata(environment, "final_combine_output", final_output);

    const ErrorStats stats =
        VerifyFinal(environment, combine_config, final_output, expected);
    const bool pass = stats.nonfinite == 0 && stats.max_abs <= 0.2 &&
                      stats.inactive_max_abs <= 0.2;
    std::cout << std::scientific
              << "[Verification] final rmse=" << stats.rmse
              << " mean_abs=" << stats.mean_abs
              << " max_abs=" << stats.max_abs
              << " inactive_max_abs=" << stats.inactive_max_abs
              << " relative_p50=" << stats.relative_p50
              << " relative_p95=" << stats.relative_p95
              << " relative_p99=" << stats.relative_p99
              << " nonfinite=" << stats.nonfinite << std::endl;
    constexpr double kMiB = 1024.0 * 1024.0;
    std::cout << std::fixed << std::setprecision(3)
              << "[Memory] maximum_gpu_used_snapshot_mib="
              << static_cast<double>(memory.maximum_used) / kMiB << std::endl;
    std::cout << "[Operations] dispatch_to_expert_cts="
              << dispatch_config.num_experts *
                     dispatch_config.expert_layout.ciphertexts_per_expert
              << " expert_w1_pcmms_per_run="
              << dispatch_config.num_experts *
                     dispatch_config.expert_layout.num_rank_blocks *
                     expert_config.HiddenCiphertexts() *
                     expert_config.InputCiphertexts()
              << " expert_w2_pcmms_per_run="
              << dispatch_config.num_experts *
                     dispatch_config.expert_layout.num_rank_blocks *
                     expert_config.OutputCiphertexts() *
                     expert_config.HiddenCiphertexts()
              << " expert_bootstraps_per_run="
              << dispatch_config.num_experts *
                     dispatch_config.expert_layout.num_rank_blocks *
                     expert_config.HiddenCiphertexts()
              << std::endl;
    std::cout << "[Result] encrypted_dispatch_gelu_combine="
              << (pass ? "PASS" : "FAIL")
              << " tolerance=0.2 decrypt_boundary=final_only"
              << " host_repair=NO boundary_bootstrap=NO" << std::endl;
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_expert_pipeline failed: " << error.what()
              << std::endl;
    return 1;
  }
}
