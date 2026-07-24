#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"

namespace cheddar::moe {

struct RoutingConfig {
  std::size_t sequence_length = 128;
  std::size_t num_experts = 8;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;
  std::size_t stage1_rows = 8;
  std::size_t stage2_block_size = 64;
  double norm_range = 0.9;

  std::size_t TopT() const;
  std::size_t NumStage2Blocks() const;
  void Validate() const;
};

struct RoutingResult {
  std::vector<Ciphertext<std::uint32_t>> rank_masks;
  std::vector<Ciphertext<std::uint32_t>> scored_masks;
};

void ValidateRoutingLayout(const RoutingConfig& config);

class RoutingEngine {
 public:
  using Word = std::uint32_t;
  using Ct = Ciphertext<Word>;

  RoutingEngine(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface, RoutingConfig config);
  ~RoutingEngine();

  RoutingEngine(const RoutingEngine&) = delete;
  RoutingEngine& operator=(const RoutingEngine&) = delete;

  void Prepare();
  void Bootstrap(Ct& value) const;
  RoutingResult Evaluate(const Ct& stage1_scores);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
