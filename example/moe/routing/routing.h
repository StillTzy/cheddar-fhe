#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "UserInterface.h"
#include "composite_sign.h"
#include "extension/BootContext.h"
#include "common/word.h"

namespace cheddar::moe {

struct RoutingComparisonConfig {
  CompositeSignConfig et_pair = CompositeSignConfig::Baseline();
  CompositeSignConfig et_topk = CompositeSignConfig::Baseline();
  CompositeSignConfig gt_pair = CompositeSignConfig::Baseline();
  CompositeSignConfig gt_indicator = CompositeSignConfig::Baseline();
};

struct RoutingConfig {
  std::size_t sequence_length = 128;
  // num_experts is the power-of-two physical layout width. Set
  // semantic_num_experts when a model width such as E=60 is padded to E=64.
  std::size_t num_experts = 8;
  std::size_t semantic_num_experts = 0;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;
  // Zero selects the reference implementation's dynamic block size.
  std::size_t stage1_rows = 0;
  // Zero computes TopT from the physical expert width. A non-zero override is
  // used only by an explicit layout adapter.
  std::size_t top_t_override = 0;
  double norm_range = 0.9;
  RoutingComparisonConfig comparisons;

  std::size_t SemanticExperts() const;
  std::size_t TopT() const;
  std::size_t Stage1BlockSize() const;
  std::size_t Stage1BlockSlots() const;
  std::size_t Stage1BlocksPerCiphertext() const;
  std::size_t Stage1LogicalBlockCount(std::size_t ciphertext) const;
  std::size_t PaddedExperts() const;
  std::size_t NumStage1Blocks() const;
  std::size_t NumStage1Ciphertexts() const;
  std::size_t Stage2BlockSize() const;
  std::size_t Stage2BlockSlots() const;
  std::size_t NumStage2Blocks() const;
  std::size_t Stage2BlocksPerCiphertext() const;
  std::size_t Stage2LogicalBlockCount(std::size_t ciphertext) const;
  std::size_t NumStage2Ciphertexts() const;
  std::size_t NumRankBlocks() const;
  void Validate() const;
};

struct RoutingResult {
  std::vector<Ciphertext<RoutingWord>> rank_masks;
  std::vector<Ciphertext<RoutingWord>> scored_masks;
  // Stage-1 masked selected scores. Dense Combine consumes these ciphertexts
  // directly; sparse Combine continues to consume scored_masks.
  std::vector<Ciphertext<RoutingWord>> stage1_selected_scores;
};

using DebugHandler = std::function<void(
    const std::string&, const Ciphertext<RoutingWord>&)>;

void ValidateRoutingLayout(const RoutingConfig& config);

class RoutingEngine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  RoutingEngine(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface, RoutingConfig config,
                DebugHandler debug_handler = {});
  ~RoutingEngine();

  RoutingEngine(const RoutingEngine&) = delete;
  RoutingEngine& operator=(const RoutingEngine&) = delete;

  void Prepare();
  void Bootstrap(Ct& value) const;
  void Bootstrap(std::vector<Ct>& values) const;
  RoutingResult Evaluate(const std::vector<Ct>& stage1_scores);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Canonical method name. The original Routing* names remain compatibility
// aliases for existing dispatch, combine, softmax, and artifact drivers.
using ComparisonReuseRoutingComparisonConfig = RoutingComparisonConfig;
using ComparisonReuseRoutingConfig = RoutingConfig;
using ComparisonReuseRoutingResult = RoutingResult;
using ComparisonReuseRoutingDebugHandler = DebugHandler;
using ComparisonReuseRoutingEngine = RoutingEngine;

inline void ValidateComparisonReuseRoutingLayout(
    const ComparisonReuseRoutingConfig& config) {
  ValidateRoutingLayout(config);
}

}  // namespace cheddar::moe
