#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "UserInterface.h"
#include "common/word.h"
#include "core/EvkRequest.h"
#include "extension/BootContext.h"

namespace cheddar::moe {

/**
 * Configuration for the ranking-independent (naive blocked) baseline.
 *
 * Stage 1 is token-blocked and expert-major:
 *   [expert][row=0][token_local]
 * Stage 2 is expert-blocked and token-major:
 *   [expert_local][row=token][column=0]
 *
 * The explicit row-isolate/rotate regrouping is part of this baseline's
 * algorithm and is intentionally not replaced by comparison reuse.
 */
struct NaiveBlockedRoutingConfig {
  std::size_t sequence_length = 128;
  // num_experts is the physical power-of-two width. semantic_num_experts
  // preserves model metadata; capacity is derived after expert padding.
  std::size_t num_experts = 8;
  std::size_t semantic_num_experts = 0;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;

  std::size_t stage1_tokens_per_ct = 0;
  std::size_t stage2_experts_per_ct = 0;
  std::size_t num_stage1_cts = 0;
  std::size_t num_stage2_cts = 0;

  std::size_t SemanticExperts() const;
  std::size_t TopT() const;
  void Init(std::size_t slots);
  void Validate() const;
};

struct NaiveBlockedRoutingResult {
  std::vector<Ciphertext<RoutingWord>> rank_masks;
  std::vector<Ciphertext<RoutingWord>> scored_masks;
  std::vector<Ciphertext<RoutingWord>> stage1_selected_scores;
};

using NaiveBlockedRoutingDebugHandler = std::function<void(
    const std::string&, const Ciphertext<RoutingWord>&)>;

class NaiveBlockedRoutingEngine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  NaiveBlockedRoutingEngine(std::shared_ptr<BootContext<Word>> context,
                            UserInterface<Word>& interface,
                            NaiveBlockedRoutingConfig config,
                            NaiveBlockedRoutingDebugHandler debug_handler = {});
  ~NaiveBlockedRoutingEngine();

  NaiveBlockedRoutingEngine(const NaiveBlockedRoutingEngine&) = delete;
  NaiveBlockedRoutingEngine& operator=(const NaiveBlockedRoutingEngine&) = delete;

  void Prepare();
  void Bootstrap(Ct& value) const;
  void Bootstrap(std::vector<Ct>& values) const;
  NaiveBlockedRoutingResult Evaluate(const std::vector<Ct>& stage1_scores);
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void ValidateNaiveBlockedRoutingLayout(const NaiveBlockedRoutingConfig& config);

// Canonical method name. The NaiveBlocked* names remain source-compatible
// with the ckks-framework baseline and existing artifact drivers.
using RankingIndependentRoutingConfig = NaiveBlockedRoutingConfig;
using RankingIndependentRoutingResult = NaiveBlockedRoutingResult;
using RankingIndependentRoutingDebugHandler =
    NaiveBlockedRoutingDebugHandler;
using RankingIndependentRoutingEngine = NaiveBlockedRoutingEngine;

inline void ValidateRankingIndependentRoutingLayout(
    const RankingIndependentRoutingConfig& config) {
  ValidateNaiveBlockedRoutingLayout(config);
}

}  // namespace cheddar::moe
