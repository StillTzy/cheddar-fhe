#pragma once

#include <memory>
#include <vector>

#include "expert.h"

namespace cheddar::moe {

struct GeluData {
  LinearWeights w1;
  LinearWeights w2;
  std::vector<std::vector<Complex>> packed_inputs;
};

GeluData GenerateGeluData(const ExpertConfig& config,
                          std::uint32_t seed = 42);

struct GeluBreakdown {
  MatmulBreakdown w1;
  double bootstrap_ms = 0.0;
  double activation_ms = 0.0;
  MatmulBreakdown w2;
  double core_ms = 0.0;
  double wall_ms = 0.0;
  std::size_t bootstraps = 0;
};

struct GeluResult {
  std::vector<Ciphertext<RoutingWord>> w1_output;
  std::vector<Ciphertext<RoutingWord>> boot_output;
  std::vector<Ciphertext<RoutingWord>> activation_output;
  std::vector<Ciphertext<RoutingWord>> output;
  GeluBreakdown timing;
};

class GeluExpert {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  GeluExpert(std::shared_ptr<BootContext<Word>> context,
             UserInterface<Word>& interface, ExpertConfig config);
  ~GeluExpert();

  GeluExpert(const GeluExpert&) = delete;
  GeluExpert& operator=(const GeluExpert&) = delete;

  void Prepare(const GeluData& data, int input_level);
  GeluResult Evaluate(const std::vector<Ct>& inputs) const;
  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
