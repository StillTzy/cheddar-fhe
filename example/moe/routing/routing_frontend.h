#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/word.h"
#include "softmax.h"

namespace cheddar::moe {

struct RoutingFrontendConfig {
  std::size_t input_dim = 768;
  std::size_t num_experts = 8;
  std::size_t semantic_num_experts = 0;
  std::size_t sequence_length = 128;
  std::size_t top_k = 1;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;
  std::size_t stage1_rows = 0;
  int gate_input_level = 5;

  std::size_t GateGroupStride() const;
  std::size_t GateDimsPerCiphertext() const;
  std::size_t NumGateInputCiphertexts() const;
  std::size_t SemanticExperts() const;
  std::size_t Stage1BlockSize() const;
  std::size_t Stage1BlockSlots() const;
  std::size_t Stage1BlocksPerCiphertext() const;
  std::size_t NumStage1Blocks() const;
  std::size_t Stage1LogicalBlockCount(std::size_t ciphertext) const;
  std::size_t NumStage1Ciphertexts() const;
  void Validate() const;
};

struct GateData {
  std::vector<std::vector<Complex>> packed_inputs;
  std::vector<std::vector<std::vector<double>>> weight_blocks;
  std::vector<double> gate_reference;
};

GateData GenerateGateData(const RoutingFrontendConfig& config,
                          std::uint32_t input_seed = 123,
                          std::uint32_t weight_seed = 456);

struct RoutingFrontendBreakdown {
  double gate_matmul_ms = 0.0;
  double gate_bootstrap_ms = 0.0;
  SoftmaxBreakdown softmax;
  double cube_transform_ms = 0.0;
  double cube_bootstrap_ms = 0.0;
  double total_ms = 0.0;
  std::size_t gate_pcmms = 0;
  std::size_t cube_transforms = 0;
  std::size_t bootstraps = 0;
};

struct RoutingFrontendResult {
  Ciphertext<RoutingWord> gate_output;
  Ciphertext<RoutingWord> softmax_output;
  std::vector<Ciphertext<RoutingWord>> raw_stage1_scores;
  std::vector<Ciphertext<RoutingWord>> ready_stage1_scores;
  RoutingFrontendBreakdown timing;
  double c0 = 0.0;
};

class RoutingFrontend {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  RoutingFrontend(std::shared_ptr<BootContext<Word>> context,
                  UserInterface<Word>& interface,
                  RoutingFrontendConfig config);
  ~RoutingFrontend();

  RoutingFrontend(const RoutingFrontend&) = delete;
  RoutingFrontend& operator=(const RoutingFrontend&) = delete;

  void Prepare(const GateData& data);
  RoutingFrontendResult Evaluate(const std::vector<Ct>& encrypted_inputs) const;

  const EvkRequest& RotationRequests() const;
  int GateInputLevel() const;
  int RoutingReadyLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void ValidateRoutingFrontendLayout(const RoutingFrontendConfig& config);

}  // namespace cheddar::moe
