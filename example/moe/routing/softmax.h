#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/word.h"

namespace cheddar::moe {

struct SoftmaxConfig {
  std::size_t num_experts = 8;
  std::size_t semantic_num_experts = 0;
  std::size_t num_slots = 1U << 15;
  int exp_degree = 15;
  int goldschmidt_iterations = 10;
  int inverse_level_threshold = 4;
  double input_range_min = -21.0;
  double input_range_max = 21.0;
  double input_center = 0.0;
  double input_scale_divisor = 32.0;
  double target_bound = 0.9;
  double probability = 0.95;
  double prior_mean = 0.0;
  double prior_variance = 1.0;

  std::size_t GroupStride() const;
  std::size_t SemanticExperts() const;
  void Validate() const;
};

struct SoftmaxBreakdown {
  double preprocess_ms = 0.0;
  double exp_ms = 0.0;
  double reduce_ms = 0.0;
  double inverse_ms = 0.0;
  double normalize_ms = 0.0;
  double total_ms = 0.0;
  std::size_t rotations = 0;
  std::size_t ct_ct_multiplies = 0;
  std::size_t bootstraps = 0;
};

struct SoftmaxResult {
  Ciphertext<RoutingWord> output;
  SoftmaxBreakdown timing;
  double c0 = 0.0;
  int output_level = -1;
};

std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function);
double SelectSoftmaxC0(const SoftmaxConfig& config);

class GroupedSoftmax {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  GroupedSoftmax(std::shared_ptr<BootContext<Word>> context,
                 UserInterface<Word>& interface, SoftmaxConfig config);
  ~GroupedSoftmax();

  GroupedSoftmax(const GroupedSoftmax&) = delete;
  GroupedSoftmax& operator=(const GroupedSoftmax&) = delete;

  void Prepare(int input_level, double input_scale);
  SoftmaxResult Evaluate(const Ct& input) const;

  const EvkRequest& RotationRequests() const;
  double C0() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
