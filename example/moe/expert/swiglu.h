#pragma once

#include <memory>
#include <vector>

#include "expert.h"

namespace cheddar::moe {

struct SwiGluData {
  LinearWeights up1;
  LinearWeights up2;
  LinearWeights down;
  std::vector<std::vector<Complex>> packed_inputs;
};

SwiGluData GenerateSwiGluData(const ExpertConfig& config,
                              std::uint32_t seed = 42);

struct SwiGluBreakdown {
  MatmulBreakdown up1;
  MatmulBreakdown up2;
  double bootstrap_ms = 0.0;
  double activation_ms = 0.0;
  double multiply_ms = 0.0;
  MatmulBreakdown down;
  double core_ms = 0.0;
  double wall_ms = 0.0;
  std::size_t bootstraps = 0;
  std::size_t ct_ct_multiplies = 0;
};

struct SwiGluResult {
  std::vector<Ciphertext<RoutingWord>> up1_output;
  std::vector<Ciphertext<RoutingWord>> up2_output;
  std::vector<Ciphertext<RoutingWord>> up1_boot_output;
  std::vector<Ciphertext<RoutingWord>> up2_boot_output;
  std::vector<Ciphertext<RoutingWord>> activation_output;
  std::vector<Ciphertext<RoutingWord>> gate_output;
  std::vector<Ciphertext<RoutingWord>> output;
  SwiGluBreakdown timing;
};

class SwiGluExpert {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  SwiGluExpert(std::shared_ptr<BootContext<Word>> context,
               UserInterface<Word>& interface, ExpertConfig config);
  ~SwiGluExpert();

  SwiGluExpert(const SwiGluExpert&) = delete;
  SwiGluExpert& operator=(const SwiGluExpert&) = delete;

  void Prepare(const SwiGluData& data, int input_level);
  SwiGluResult Evaluate(const std::vector<Ct>& inputs) const;
  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
