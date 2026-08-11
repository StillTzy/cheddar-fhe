#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/layout.h"
#include "common/word.h"

namespace cheddar::moe {

struct DispatchConfig {
  std::size_t sequence_length = 128;
  std::size_t num_experts = 8;
  std::size_t hidden_size = 2048;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;
  SparseExpertLayoutPolicy expert_layout_policy =
      SparseExpertLayoutPolicy::kAuto;
  // Optional physical rank capacity supplied by the semantic/layout planner.
  std::size_t top_t_override = 0;

  std::size_t num_experts_model = 0;
  std::size_t top_k_model = 0;
  std::size_t top_t_model = 0;
  std::size_t hidden_size_model = 0;

  std::size_t top_t = 0;
  std::size_t block_size = 0;
  std::size_t dims_per_ct = 0;
  std::size_t num_token_cts = 0;
  std::size_t num_c_blocks = 0;
  std::size_t num_r_blocks = 0;
  std::size_t mask_blocks_per_ct = 0;
  std::size_t num_mask_cts = 0;
  SparseExpertLayoutPlan expert_layout;

  void Init();
  void Validate() const;
  std::size_t CubeSlots() const;
  std::size_t MaskLogicalBlockCount(std::size_t mask_ct) const;
  std::size_t SequentialHiddenStride() const;
  std::size_t SequentialTokensPerCiphertext() const;
  std::size_t NumSequentialTokenCiphertexts() const;
  std::size_t TokenCiphertextsPerDimensionShard() const;
};

using RankAssignment = std::vector<std::vector<int>>;
using Embeddings = std::vector<std::vector<double>>;
using DispatchDebugHandler =
    std::function<void(const std::string&, const Ciphertext<RoutingWord>&)>;

RankAssignment MakeSyntheticAssignment(const DispatchConfig& config,
                                       std::uint32_t seed = 42);
std::vector<std::vector<Complex>> PackRankMasks(
    const DispatchConfig& config, const RankAssignment& assignment);
std::vector<std::vector<Complex>> PackInterleavedTokens(
    const DispatchConfig& config, const Embeddings& embeddings);
std::vector<std::vector<Complex>> PackSequentialTokens(
    const DispatchConfig& config, const Embeddings& embeddings);
void ValidateDispatchLayouts(const DispatchConfig& config);

class RotAccDispatch {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  RotAccDispatch(std::shared_ptr<BootContext<Word>> context,
                 UserInterface<Word>& interface, DispatchConfig config,
                 DispatchDebugHandler debug_handler = {});
  ~RotAccDispatch();

  RotAccDispatch(const RotAccDispatch&) = delete;
  RotAccDispatch& operator=(const RotAccDispatch&) = delete;

  void Prepare(const std::vector<Ct>& rank_masks);
  std::vector<Ct> Evaluate(const std::vector<Ct>& rank_masks,
                           const std::vector<Ct>& token_cts) const;
  std::vector<Ct> CompactToExpertInput(
      const std::vector<Ct>& dispatch_cts) const;

  int InputMaskLevel() const;
  int OutputLevel() const;
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
