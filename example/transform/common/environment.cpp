#include "common/environment.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <nlohmann/json.hpp>

#include "extension/BootParameter.h"

namespace cheddar::transform {
namespace {

std::size_t PqModulusBits(const nlohmann::json& config) {
  long double bits = 0.0L;
  for (const char* name : {"main_primes", "terminal_primes",
                           "auxiliary_primes"}) {
    for (const Word prime : config.value(name, std::vector<Word>{})) {
      bits += std::log2(static_cast<long double>(prime));
    }
  }
  return static_cast<std::size_t>(std::ceil(bits));
}

void ValidateTransformerCryptoConfig(const nlohmann::json& config) {
  const bool common =
      config.at("log_degree").get<int>() == 16 &&
      config.at("log_default_scale").get<int>() == 40 &&
      config.at("num_cts_levels").get<int>() == 4 &&
      config.at("num_stc_levels").get<int>() == 3 &&
      config.at("dense_hamming_weight").get<int>() == 32768 &&
      config.at("sparse_hamming_weight").get<int>() == 32 &&
      config.value("additional_base", std::pair<int, int>{0, 0}) ==
          std::pair<int, int>{0, 0};
  bool word_specific = false;
  if constexpr (std::is_same_v<Word, std::uint32_t>) {
    const std::vector<std::pair<int, int>> expected_levels = {
        {0, 2},  {3, 0},  {1, 4},  {4, 2},  {7, 0},  {5, 4},  {8, 2},
        {11, 0}, {9, 4},  {12, 2}, {15, 0}, {13, 4}, {16, 2}, {19, 0},
        {17, 4}, {20, 2}, {23, 0}, {25, 0}, {27, 0}, {29, 0}, {31, 0},
        {33, 0}, {35, 0}, {37, 0}, {39, 0}, {41, 0}, {43, 0}, {43, 2},
        {43, 4}};
    const std::vector<Word> expected_terminal = {
        30539777u, 37224449u, 33292289u, 32899073u};
    word_specific =
        config.at("default_encryption_level").get<int>() == 16 &&
        config.at("level_config")
                .get<std::vector<std::pair<int, int>>>() == expected_levels &&
        config.at("main_primes").size() == 43 &&
        config.at("auxiliary_primes").size() == 12 &&
        config.value("terminal_primes", std::vector<Word>{}) ==
            expected_terminal;
  } else {
    std::vector<std::pair<int, int>> expected_levels;
    for (int level = 1; level <= 26; ++level) {
      expected_levels.emplace_back(level, 0);
    }
    word_specific =
        config.at("default_encryption_level").get<int>() == 13 &&
        config.at("level_config")
                .get<std::vector<std::pair<int, int>>>() == expected_levels &&
        config.at("main_primes").size() == 26 &&
        config.at("auxiliary_primes").size() == 7 &&
        config.value("terminal_primes", std::vector<Word>{}).empty();
  }
  const std::size_t pq_bits = PqModulusBits(config);
  if (!common || !word_specific || pq_bits >= 1749) {
    throw std::invalid_argument(
        "Transformer parameters do not match the exact safe " +
        std::to_string(kTransformerWordBits) + "-bit 40-scale profile");
  }
}

double Quantile(std::vector<double> values, double probability) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t index = static_cast<std::size_t>(
      std::floor(probability * static_cast<double>(values.size() - 1)));
  return values[index];
}

}  // namespace

Environment LoadMoeEnvironment(const std::string& parameter_path) {
  std::ifstream stream(parameter_path);
  if (!stream) {
    throw std::runtime_error("cannot open MoE parameters: " + parameter_path);
  }
  const nlohmann::json config = nlohmann::json::parse(stream);
  ValidateTransformerCryptoConfig(config);
  const std::size_t pq_bits = PqModulusBits(config);
  auto parameters = std::make_unique<Parameter<Word>>(
      config.at("log_degree"),
      std::ldexp(1.0, config.at("log_default_scale").get<int>()),
      config.at("default_encryption_level"),
      config.at("level_config").get<std::vector<std::pair<int, int>>>(),
      config.at("main_primes").get<std::vector<Word>>(),
      config.at("auxiliary_primes").get<std::vector<Word>>(),
      config.value("terminal_primes", std::vector<Word>{}),
      config.value("additional_base", std::pair<int, int>{0, 0}));
  parameters->SetDenseHammingWeight(config.at("dense_hamming_weight"));
  parameters->SetSparseHammingWeight(config.at("sparse_hamming_weight"));
  auto context = BootContext<Word>::Create(
      *parameters,
      BootParameter(parameters->max_level_, config.at("num_cts_levels"),
                    config.at("num_stc_levels")));
  auto interface = std::make_unique<UserInterface<Word>>(context);
  const std::size_t slots =
      std::size_t{1} << (config.at("log_degree").get<int>() - 1);
  return {std::move(parameters), std::move(context), std::move(interface),
          slots, pq_bits};
}

TransformerLayout PadLayoutToCryptoSlots(const TransformerLayout& logical,
                                         const Environment& environment) {
  if (logical.slots == environment.slots) return logical;
  TransformerShape padded = logical.shape;
  std::size_t slots = 1;
  padded.log_slots = 0;
  while (slots < environment.slots) {
    slots *= 2;
    ++padded.log_slots;
  }
  if (slots != environment.slots) {
    throw std::invalid_argument("crypto slot count is not a power of two");
  }
  return PlanTransformerLayout(padded);
}

Ct EncryptAtLevel(const Environment& environment,
                  const std::vector<double>& values, int level) {
  if (values.size() != environment.slots) {
    throw std::invalid_argument("encrypted input must fill crypto slot vector");
  }
  const int fresh = environment.parameters->default_encryption_level_;
  if (level < 0 || level > fresh) {
    throw std::invalid_argument("requested encryption level is invalid");
  }
  std::vector<Complex> complex(values.begin(), values.end());
  Plaintext<Word> plaintext;
  environment.context->encoder_.Encode(
      plaintext, fresh, environment.parameters->GetScale(fresh), complex);
  Ct ciphertext;
  environment.interface->Encrypt(ciphertext, plaintext);
  if (level == fresh) return ciphertext;
  Ct lowered;
  environment.context->LevelDown(lowered, ciphertext, level);
  return lowered;
}

std::vector<Ct> EncryptPacked(const Environment& environment,
                              const PackedReal& values, int level) {
  std::vector<Ct> result;
  result.reserve(values.size());
  for (const auto& ciphertext : values) {
    result.push_back(EncryptAtLevel(environment, ciphertext, level));
  }
  return result;
}

std::vector<double> DecryptReal(const Environment& environment,
                                const Ct& value) {
  Plaintext<Word> plaintext;
  environment.interface->Decrypt(plaintext, value);
  std::vector<Complex> decoded;
  environment.context->encoder_.Decode(decoded, plaintext);
  std::vector<double> result(decoded.size());
  std::transform(decoded.begin(), decoded.end(), result.begin(),
                 [](const Complex& item) { return item.real(); });
  return result;
}

ErrorStats ComparePacked(
    const Environment& environment, const std::vector<Ct>& actual,
    const PackedReal& expected,
    const std::vector<std::vector<unsigned char>>& active_mask) {
  if (actual.size() != expected.size() || actual.size() != active_mask.size()) {
    throw std::invalid_argument("packed verification ciphertext count mismatch");
  }
  ErrorStats result;
  double squared = 0.0;
  std::size_t active_count = 0;
  std::vector<double> relative;
  for (std::size_t ciphertext = 0; ciphertext < actual.size(); ++ciphertext) {
    const auto decoded = DecryptReal(environment, actual[ciphertext]);
    if (decoded.size() != expected[ciphertext].size() ||
        decoded.size() != active_mask[ciphertext].size()) {
      throw std::invalid_argument("packed verification slot count mismatch");
    }
    for (std::size_t slot = 0; slot < decoded.size(); ++slot) {
      if (!std::isfinite(decoded[slot])) {
        ++result.nonfinite_count;
        continue;
      }
      const double error = std::abs(decoded[slot] - expected[ciphertext][slot]);
      if (!active_mask[ciphertext][slot]) {
        result.inactive_max_abs =
            std::max(result.inactive_max_abs, std::abs(decoded[slot]));
        continue;
      }
      result.mean_abs += error;
      squared += error * error;
      result.max_abs = std::max(result.max_abs, error);
      relative.push_back(error /
                         std::max(std::abs(expected[ciphertext][slot]), 1e-8));
      ++active_count;
    }
  }
  if (active_count != 0) {
    result.mean_abs /= active_count;
    result.rmse = std::sqrt(squared / active_count);
  }
  result.relative_p50 = Quantile(relative, 0.50);
  result.relative_p95 = Quantile(relative, 0.95);
  result.relative_p99 = Quantile(relative, 0.99);
  return result;
}

}  // namespace cheddar::transform
