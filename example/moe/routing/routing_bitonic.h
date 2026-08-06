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
 * Configuration for the single-ciphertext Bitonic routing baseline.
 *
 * The source implementation keeps one routing problem in an expert-major
 * cube, [expert][row=0][token].  This baseline deliberately keeps that layout
 * and uses a fixed compare-exchange network; it does not share pairwise
 * comparisons with the comparison-reuse implementation.
 */
struct BitonicRoutingConfig {
  std::size_t sequence_length = 128;
  // num_experts is the power-of-two physical network width. A semantic
  // expert count such as E=60 is represented as semantic_num_experts=60 and
  // num_experts=64.
  std::size_t num_experts = 8;
  std::size_t semantic_num_experts = 0;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;

  std::size_t SemanticExperts() const;
  std::size_t TopT() const;
  std::size_t TopKNetworkWidth() const;
  std::size_t TopTNetworkWidth() const;
  std::size_t CubeSlots() const;
  std::size_t CubeCount() const;
  std::size_t RanksPerCiphertext() const;
  std::size_t NumRankCiphertexts() const;
  void Validate() const;
};

struct BitonicRoutingResult {
  Ciphertext<RoutingWord> topk_mask;
  std::vector<Ciphertext<RoutingWord>> rank_masks;
  std::vector<Ciphertext<RoutingWord>> scored_masks;
};

using BitonicRoutingDebugHandler = std::function<void(
    const std::string&, const Ciphertext<RoutingWord>&)>;

class BitonicRoutingEngine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  BitonicRoutingEngine(std::shared_ptr<BootContext<Word>> context,
                       UserInterface<Word>& interface,
                       BitonicRoutingConfig config,
                       BitonicRoutingDebugHandler debug_handler = {});
  ~BitonicRoutingEngine();

  BitonicRoutingEngine(const BitonicRoutingEngine&) = delete;
  BitonicRoutingEngine& operator=(const BitonicRoutingEngine&) = delete;

  void Prepare();
  void Bootstrap(Ct& value) const;
  BitonicRoutingResult Evaluate(const Ct& scores);
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void ValidateBitonicRoutingLayout(const BitonicRoutingConfig& config);

}  // namespace cheddar::moe
