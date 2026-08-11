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

struct CombineConfig {
  std::size_t sequence_length = 128;
  std::size_t num_experts = 8;
  std::size_t hidden_size = 2048;
  std::size_t top_k = 2;
  std::size_t capacity_factor_numerator = 2;
  std::size_t capacity_factor_denominator = 1;
  std::size_t num_slots = 1U << 15;
  SparseExpertLayoutPolicy expert_layout_policy =
      SparseExpertLayoutPolicy::kAuto;
  std::size_t stage1_rows = 0;
  std::size_t top_t_override = 0;

  std::size_t num_experts_model = 0;
  std::size_t top_k_model = 0;
  std::size_t top_t_model = 0;
  std::size_t hidden_size_model = 0;

  std::size_t top_t = 0;
  std::size_t block_size = 0;
  std::size_t num_c_blocks = 0;
  std::size_t num_r_blocks = 0;
  std::size_t mask_blocks_per_ct = 0;
  std::size_t num_mask_cts = 0;
  SparseExpertLayoutPlan expert_layout;
  std::size_t output_dims_per_ct = 0;
  std::size_t num_output_cts = 0;
  std::size_t stage1_blocks_per_ct = 0;
  std::size_t num_stage1_blocks = 0;
  std::size_t num_stage1_cts = 0;

  void Init();
  void Validate() const;
  std::size_t Stage1BlockSize() const;
  std::size_t CubeSlots() const;
  std::size_t MaskLogicalBlockCount(std::size_t mask_ct) const;
  std::size_t Stage1BlockSlots() const;
  std::size_t Stage1LogicalBlockCount(std::size_t stage1_ct) const;
  std::size_t SequentialHiddenStride() const;
  std::size_t NaiveTokensPerCiphertext() const;
  std::size_t NumNaiveOutputCiphertexts() const;
};

using CombineDebugHandler =
    std::function<void(const std::string&, const Ciphertext<RoutingWord>&)>;

class RotAccCombine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  RotAccCombine(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface, CombineConfig config,
                CombineDebugHandler debug_handler = {});
  ~RotAccCombine();

  RotAccCombine(const RotAccCombine&) = delete;
  RotAccCombine& operator=(const RotAccCombine&) = delete;

  void Prepare(const std::vector<Ct>& scored_masks);
  std::vector<Ct> Evaluate(const std::vector<Ct>& scored_masks,
                           const std::vector<Ct>& expert_output_cts) const;

  int InputScoreLevel() const;
  int ExpertInputLevel() const;
  int OutputLevel() const;
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
