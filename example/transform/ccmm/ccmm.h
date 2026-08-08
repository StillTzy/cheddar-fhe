#pragma once

#include <memory>
#include <vector>

#include "common/config.h"
#include "common/transform.h"

namespace cheddar::transform {

class BatchCcmm {
 public:
  BatchCcmm(ConstContextPtr<Word> context, TransformerLayout layout);
  ~BatchCcmm();

  BatchCcmm(const BatchCcmm&) = delete;
  BatchCcmm& operator=(const BatchCcmm&) = delete;

  void Prepare(int input_level);

  // query is ordinary [S,d_head] column packing; key_transpose is the fused
  // RoPE output containing [d_head,S] column packing in the same head periods.
  // When S is a multiple of d_head, the implementation composes complete
  // d_head-square Jiang blocks and returns canonical [S,S] score packing.
  std::vector<Ct> EvaluateQkTranspose(
      const std::vector<Ct>& query,
      const std::vector<Ct>& key_transpose,
      const EvkMap<Word>& keys) const;

  // probabilities is score packing [S,S], while value is ordinary hidden
  // [S,d_head] packing. Output is canonical hidden packing.
  std::vector<Ct> EvaluateSoftV(const std::vector<Ct>& probabilities,
                                const std::vector<Ct>& value,
                                const EvkMap<Word>& keys) const;

  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
