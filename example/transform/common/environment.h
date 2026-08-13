#pragma once

#include <memory>
#include <string>
#include <vector>

#include "UserInterface.h"
#include "common/packing.h"
#include "common/transform.h"
#include "extension/BootContext.h"

namespace cheddar::transform {

struct Environment {
  std::unique_ptr<Parameter<Word>> parameters;
  std::shared_ptr<BootContext<Word>> context;
  std::unique_ptr<UserInterface<Word>> interface;
  std::size_t slots = 0;
  std::size_t pq_modulus_bits = 0;
};

Environment LoadMoeEnvironment(const std::string& parameter_path);
TransformerLayout PadLayoutToCryptoSlots(const TransformerLayout& logical,
                                         const Environment& environment);

Ct EncryptAtLevel(const Environment& environment,
                  const std::vector<double>& values, int level);
std::vector<Ct> EncryptPacked(const Environment& environment,
                              const PackedReal& values, int level);
std::vector<double> DecryptReal(const Environment& environment,
                                const Ct& value);

struct ErrorStats {
  double rmse = 0.0;
  double mean_abs = 0.0;
  double max_abs = 0.0;
  double inactive_max_abs = 0.0;
  double relative_p50 = 0.0;
  double relative_p95 = 0.0;
  double relative_p99 = 0.0;
  std::size_t nonfinite_count = 0;
};

ErrorStats ComparePacked(
    const Environment& environment, const std::vector<Ct>& actual,
    const PackedReal& expected,
    const std::vector<std::vector<unsigned char>>& active_mask);

}  // namespace cheddar::transform
