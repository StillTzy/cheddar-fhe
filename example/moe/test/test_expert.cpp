#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "extension/BootParameter.h"
#include "expert/expert.h"
#include "expert/gelu.h"
#include "expert/swiglu.h"

namespace {

using Word = cheddar::moe::RoutingWord;
using Ct = cheddar::Ciphertext<Word>;
using cheddar::BootContext;
using cheddar::BootParameter;
using cheddar::Complex;
using cheddar::Parameter;
using cheddar::Plaintext;
using cheddar::UserInterface;
using cheddar::moe::ExpertConfig;
using cheddar::moe::GeluData;
using cheddar::moe::GeluExpert;
using cheddar::moe::GeluResult;
using cheddar::moe::SwiGluData;
using cheddar::moe::SwiGluExpert;
using cheddar::moe::SwiGluResult;

struct Environment {
  std::unique_ptr<Parameter<Word>> parameters;
  std::shared_ptr<BootContext<Word>> context;
  std::unique_ptr<UserInterface<Word>> interface;
};

Environment LoadEnvironment(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open parameters: " + path);
  const nlohmann::json config = nlohmann::json::parse(stream);
  auto parameters = std::make_unique<Parameter<Word>>(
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
  auto context = BootContext<Word>::Create(
      *parameters,
      BootParameter(parameters->max_level_, config.at("num_cts_levels"),
                    config.at("num_stc_levels")));
  auto interface = std::make_unique<UserInterface<Word>>(context);
  return {std::move(parameters), std::move(context), std::move(interface)};
}

Ct EncryptAtLevel(const Environment& environment,
                  const std::vector<Complex>& values, int level) {
  const int fresh = environment.parameters->default_encryption_level_;
  Plaintext<Word> plaintext;
  environment.context->encoder_.Encode(
      plaintext, fresh, environment.parameters->GetScale(fresh), values);
  Ct ciphertext;
  environment.interface->Encrypt(ciphertext, plaintext);
  if (fresh == level) return ciphertext;
  Ct result;
  environment.context->LevelDown(result, ciphertext, level);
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
  double relative_p50 = 0.0;
  double relative_p95 = 0.0;
  double relative_p99 = 0.0;
  std::size_t nonfinite = 0;
};

double Quantile(std::vector<double>& values, double probability) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t index = static_cast<std::size_t>(
      std::floor(probability * static_cast<double>(values.size() - 1)));
  return values[index];
}

ErrorStats Compare(const Environment& environment, const ExpertConfig& config,
                   const std::vector<Ct>& ciphertexts,
                   const std::vector<std::vector<double>>& expected,
                   std::size_t dimension) {
  if (ciphertexts.size() != config.CiphertextsFor(dimension) ||
      expected.size() != dimension) {
    throw std::invalid_argument("Expert verification shape mismatch");
  }
  std::vector<std::vector<Complex>> decoded;
  decoded.reserve(ciphertexts.size());
  for (const auto& ciphertext : ciphertexts) {
    decoded.push_back(Decrypt(environment, ciphertext));
  }
  ErrorStats result;
  double squared = 0.0;
  std::size_t count = 0;
  std::vector<double> relative;
  for (std::size_t ciphertext = 0; ciphertext < decoded.size(); ++ciphertext) {
    for (std::size_t local = 0; local < config.DimsPerCiphertext(); ++local) {
      const std::size_t global =
          ciphertext * config.DimsPerCiphertext() + local;
      for (std::size_t token = 0; token < config.batch_size; ++token) {
        const double actual =
            decoded[ciphertext][local * config.batch_size + token].real();
        if (!std::isfinite(actual)) {
          ++result.nonfinite;
          continue;
        }
        if (global >= dimension) {
          result.inactive_maximum =
              std::max(result.inactive_maximum, std::abs(actual));
          continue;
        }
        const double error = std::abs(actual - expected[global][token]);
        result.mean += error;
        squared += error * error;
        result.maximum = std::max(result.maximum, error);
        relative.push_back(error /
                           std::max(std::abs(expected[global][token]), 1e-8));
        ++count;
      }
    }
    const std::size_t active_slots =
        std::min(config.DimsPerCiphertext(),
                 dimension -
                     std::min(dimension,
                              ciphertext * config.DimsPerCiphertext())) *
        config.batch_size;
    for (std::size_t slot = config.DimsPerCiphertext() * config.batch_size;
         slot < config.num_slots; ++slot) {
      (void)active_slots;
      result.inactive_maximum = std::max(
          result.inactive_maximum, std::abs(decoded[ciphertext][slot].real()));
    }
  }
  if (count != 0) {
    result.mean /= count;
    result.rmse = std::sqrt(squared / count);
  }
  result.relative_p50 = Quantile(relative, 0.50);
  result.relative_p95 = Quantile(relative, 0.95);
  result.relative_p99 = Quantile(relative, 0.99);
  return result;
}

void PrintStats(const std::string& label, const ErrorStats& stats) {
  std::cout << "[Verification] " << label << " rmse=" << std::scientific
            << stats.rmse << " mean_abs=" << stats.mean
            << " max_abs=" << stats.maximum
            << " inactive_max_abs=" << stats.inactive_maximum
            << " relative_p50=" << stats.relative_p50
            << " relative_p95=" << stats.relative_p95
            << " relative_p99=" << stats.relative_p99
            << " nonfinite=" << stats.nonfinite << std::endl;
}

void PrintMetadata(const Environment& environment, const std::string& label,
                   const std::vector<Ct>& values) {
  const auto np = values.front().GetNP();
  std::cout << "[Metadata] " << label << " count=" << values.size()
            << " level=" << environment.parameters->NPToLevel(np)
            << " scale=" << std::scientific << values.front().GetScale()
            << " NP(main=" << np.num_main_ << ",ter=" << np.num_ter_
            << ",aux=" << np.num_aux_ << ")" << std::endl;
}

void PrintKeys(const cheddar::EvkRequest& request) {
  std::cout << "[Keys] unique_rotations=" << request.size() << std::endl;
  std::vector<std::pair<int, std::size_t>> histogram;
  for (const auto& [rotation, level] : request) {
    (void)rotation;
    auto found = std::find_if(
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

std::vector<std::vector<double>> ApplyActivation(
    std::vector<std::vector<double>> values, bool gelu) {
  for (auto& dimension : values) {
    for (double& value : dimension) {
      value = gelu
                  ? 0.5 * value *
                        (1.0 + std::erf(value / std::sqrt(2.0)))
                  : value / (1.0 + std::exp(-value));
    }
  }
  return values;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string activation = "gelu";
    std::string parameter_path =
        std::string(MOE_PARAMETER_DIR) + "/" +
        cheddar::moe::kDefaultParameterFilename;
    ExpertConfig config;
    int input_level = 4;
    bool check_layout = false;
    bool input_dim_set = false;
    bool hidden_dim_set = false;
    bool output_dim_set = false;
    auto positive = [](const std::string& flag, const char* value) {
      const std::size_t parsed = std::stoull(value);
      if (parsed == 0) throw std::invalid_argument(flag + " must be positive");
      return parsed;
    };
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--activation" && index + 1 < argc) {
        activation = argv[++index];
      } else if (argument == "--parameters" && index + 1 < argc) {
        parameter_path = argv[++index];
      } else if (argument == "--input-dim" && index + 1 < argc) {
        config.input_dim = positive(argument, argv[++index]);
        input_dim_set = true;
      } else if ((argument == "--hidden-dim" ||
                  argument == "--intermediate-dim") &&
                 index + 1 < argc) {
        config.hidden_dim = positive(argument, argv[++index]);
        hidden_dim_set = true;
      } else if (argument == "--output-dim" && index + 1 < argc) {
        config.output_dim = positive(argument, argv[++index]);
        output_dim_set = true;
      } else if (argument == "--batch-size" && index + 1 < argc) {
        config.batch_size = positive(argument, argv[++index]);
      } else if (argument == "--degree" && index + 1 < argc) {
        config.polynomial_degree =
            static_cast<int>(positive(argument, argv[++index]));
      } else if (argument == "--input-level" && index + 1 < argc) {
        input_level = static_cast<int>(positive(argument, argv[++index]));
      } else if (argument == "--check-layout") {
        check_layout = true;
      } else {
        std::cerr << "Usage: " << argv[0]
                  << " --activation gelu|swiglu [--input-dim D]"
                  << " [--hidden-dim H] [--output-dim O] [--batch-size B]"
                  << " [--degree N] [--input-level L] [--parameters FILE]"
                  << " [--check-layout]" << std::endl;
        return 2;
      }
    }
    if (activation != "gelu" && activation != "swiglu") {
      throw std::invalid_argument("Activation must be gelu or swiglu");
    }
    if (activation == "swiglu") {
      if (!input_dim_set) config.input_dim = 2048;
      if (!hidden_dim_set) config.hidden_dim = 1408;
      if (!output_dim_set) config.output_dim = config.input_dim;
    } else if (!output_dim_set) {
      config.output_dim = config.input_dim;
    }
    config.Validate();
    std::cout << "Cheddar Expert " << activation << ": D=" << config.input_dim
              << " H=" << config.hidden_dim << " O=" << config.output_dim
              << " B=" << config.batch_size
              << " dims_per_ct=" << config.DimsPerCiphertext()
              << " input_cts=" << config.InputCiphertexts()
              << " hidden_cts=" << config.HiddenCiphertexts()
              << " output_cts=" << config.OutputCiphertexts()
              << " degree=" << config.polynomial_degree
              << " activation_range=" << config.activation_range
              << " input_level=" << input_level << std::endl;
    cheddar::moe::ValidateExpertLayout(config);
    std::cout << "[Layout] expert=PASS" << std::endl;
    if (check_layout) return 0;

    Environment environment = LoadEnvironment(parameter_path);
    bool pass = true;
    if (activation == "gelu") {
      GeluData data = cheddar::moe::GenerateGeluData(config);
      std::vector<Ct> inputs;
      for (const auto& packed : data.packed_inputs) {
        inputs.push_back(EncryptAtLevel(environment, packed, input_level));
      }
      const auto plain_input =
          cheddar::moe::UnpackPlain(config, data.packed_inputs, config.input_dim);
      const auto plain_w1 = cheddar::moe::ApplyLinearPlain(
          config, plain_input, data.w1, config.hidden_dim);
      auto plain_boot = plain_w1;
      for (auto& dimension : plain_boot) {
        for (double& value : dimension) value /= config.activation_range;
      }
      const auto plain_activation = ApplyActivation(plain_w1, true);
      const auto plain_output = cheddar::moe::ApplyLinearPlain(
          config, plain_activation, data.w2, config.output_dim);

      GeluExpert expert(environment.context, *environment.interface, config);
      expert.Prepare(data, input_level);
      PrintKeys(expert.RotationRequests());
      GeluResult result = expert.Evaluate(inputs);
      const auto w1 = Compare(environment, config, result.w1_output, plain_boot,
                              config.hidden_dim);
      const auto boot = Compare(environment, config, result.boot_output,
                                plain_boot, config.hidden_dim);
      const auto activated = Compare(environment, config,
                                     result.activation_output,
                                     plain_activation, config.hidden_dim);
      const auto output = Compare(environment, config, result.output,
                                  plain_output, config.output_dim);
      PrintStats("w1", w1);
      PrintStats("w1_boot", boot);
      PrintStats("gelu", activated);
      PrintStats("w2_final", output);
      PrintMetadata(environment, "w1", result.w1_output);
      PrintMetadata(environment, "w1_boot", result.boot_output);
      PrintMetadata(environment, "gelu", result.activation_output);
      PrintMetadata(environment, "output", result.output);
      const auto& timing = result.timing;
      std::cout << std::fixed << std::setprecision(6)
                << "[Timing] w1_prepare_ms=" << timing.w1.prepare_ms
                << " w1_evaluate_ms=" << timing.w1.evaluate_ms
                << " bootstrap_ms=" << timing.bootstrap_ms
                << " activation_ms=" << timing.activation_ms
                << " w2_prepare_ms=" << timing.w2.prepare_ms
                << " w2_evaluate_ms=" << timing.w2.evaluate_ms
                << " core_ms=" << timing.core_ms
                << " wall_ms=" << timing.wall_ms << std::endl;
      std::cout << "[Operations] w1_pcmms=" << timing.w1.pcmms
                << " w2_pcmms=" << timing.w2.pcmms
                << " bootstraps=" << timing.bootstraps
                << " polynomial_degree=" << config.polynomial_degree
                << std::endl;
      pass = w1.nonfinite == 0 && boot.nonfinite == 0 &&
             activated.nonfinite == 0 && output.nonfinite == 0 &&
             w1.maximum <= 0.2 && boot.maximum <= 0.2 &&
             activated.maximum <= 0.2 && output.maximum <= 0.2;
    } else {
      SwiGluData data = cheddar::moe::GenerateSwiGluData(config);
      std::vector<Ct> inputs;
      for (const auto& packed : data.packed_inputs) {
        inputs.push_back(EncryptAtLevel(environment, packed, input_level));
      }
      const auto plain_input =
          cheddar::moe::UnpackPlain(config, data.packed_inputs, config.input_dim);
      const auto plain_up1 = cheddar::moe::ApplyLinearPlain(
          config, plain_input, data.up1, config.hidden_dim);
      const auto plain_up2 = cheddar::moe::ApplyLinearPlain(
          config, plain_input, data.up2, config.hidden_dim);
      auto plain_up1_boot = plain_up1;
      for (auto& dimension : plain_up1_boot) {
        for (double& value : dimension) value /= config.activation_range;
      }
      const auto plain_activation = ApplyActivation(plain_up1, false);
      auto plain_gate = plain_activation;
      for (std::size_t dimension = 0; dimension < config.hidden_dim;
           ++dimension) {
        for (std::size_t token = 0; token < config.batch_size; ++token) {
          plain_gate[dimension][token] *= plain_up2[dimension][token];
        }
      }
      const auto plain_output = cheddar::moe::ApplyLinearPlain(
          config, plain_gate, data.down, config.output_dim);

      SwiGluExpert expert(environment.context, *environment.interface, config);
      expert.Prepare(data, input_level);
      PrintKeys(expert.RotationRequests());
      SwiGluResult result = expert.Evaluate(inputs);
      const auto up1 = Compare(environment, config, result.up1_output,
                               plain_up1_boot, config.hidden_dim);
      const auto up2 = Compare(environment, config, result.up2_output,
                               plain_up2, config.hidden_dim);
      const auto up1_boot = Compare(environment, config,
                                    result.up1_boot_output, plain_up1_boot,
                                    config.hidden_dim);
      const auto up2_boot = Compare(environment, config,
                                    result.up2_boot_output, plain_up2,
                                    config.hidden_dim);
      const auto activated = Compare(environment, config,
                                     result.activation_output,
                                     plain_activation, config.hidden_dim);
      const auto gate = Compare(environment, config, result.gate_output,
                                plain_gate, config.hidden_dim);
      const auto output = Compare(environment, config, result.output,
                                  plain_output, config.output_dim);
      PrintStats("up1", up1);
      PrintStats("up2", up2);
      PrintStats("up1_boot", up1_boot);
      PrintStats("up2_boot", up2_boot);
      PrintStats("silu", activated);
      PrintStats("gate", gate);
      PrintStats("down_final", output);
      PrintMetadata(environment, "up1", result.up1_output);
      PrintMetadata(environment, "up1_boot", result.up1_boot_output);
      PrintMetadata(environment, "silu", result.activation_output);
      PrintMetadata(environment, "gate", result.gate_output);
      PrintMetadata(environment, "output", result.output);
      const auto& timing = result.timing;
      std::cout << std::fixed << std::setprecision(6)
                << "[Timing] up1_prepare_ms=" << timing.up1.prepare_ms
                << " up1_evaluate_ms=" << timing.up1.evaluate_ms
                << " up2_prepare_ms=" << timing.up2.prepare_ms
                << " up2_evaluate_ms=" << timing.up2.evaluate_ms
                << " bootstrap_ms=" << timing.bootstrap_ms
                << " activation_ms=" << timing.activation_ms
                << " multiply_ms=" << timing.multiply_ms
                << " down_prepare_ms=" << timing.down.prepare_ms
                << " down_evaluate_ms=" << timing.down.evaluate_ms
                << " core_ms=" << timing.core_ms
                << " wall_ms=" << timing.wall_ms << std::endl;
      std::cout << "[Operations] up1_pcmms=" << timing.up1.pcmms
                << " up2_pcmms=" << timing.up2.pcmms
                << " down_pcmms=" << timing.down.pcmms
                << " bootstraps=" << timing.bootstraps
                << " ct_ct_multiplies=" << timing.ct_ct_multiplies
                << " polynomial_degree=" << config.polynomial_degree
                << std::endl;
      pass = up1.nonfinite == 0 && up2.nonfinite == 0 &&
             up1_boot.nonfinite == 0 && up2_boot.nonfinite == 0 &&
             activated.nonfinite == 0 && gate.nonfinite == 0 &&
             output.nonfinite == 0 && up1.maximum <= 0.2 &&
             up2.maximum <= 0.2 && up1_boot.maximum <= 0.2 &&
             up2_boot.maximum <= 0.2 && activated.maximum <= 0.2 &&
             gate.maximum <= 0.2 && output.maximum <= 0.2;
    }
    std::cout << "[Result] numerical_correctness="
              << (pass ? "PASS" : "FAIL")
              << " tolerance=0.2"
              << " (source harness has no numerical threshold)" << std::endl;
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "test_expert failed: " << error.what() << std::endl;
    return 1;
  }
}
