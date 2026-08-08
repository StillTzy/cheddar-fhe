#pragma once

#include <memory>
#include <vector>

#include "common/config.h"
#include "common/transform.h"
#include "extension/BootContext.h"

namespace cheddar::transform {

struct AttentionSoftmaxConfig {
  double logit_range = 1.0;
  int exp_degree = 15;
  int inverse_degree = 15;

  void Validate() const;
};

struct AttentionSoftmaxResult {
  std::vector<Ct> output;
  std::vector<Ct> masked_exp;
  std::vector<Ct> normalized_row_sum;
  std::vector<Ct> refreshed_row_sum;
  std::vector<Ct> reciprocal;
  int input_level = -1;
  int output_level = -1;
  std::size_t internal_bootstraps = 0;
};

class AttentionSoftmax {
 public:
  AttentionSoftmax(std::shared_ptr<BootContext<Word>> context,
                   UserInterface<Word>& interface, TransformerLayout layout,
                   AttentionSoftmaxConfig config = {});
  ~AttentionSoftmax();

  AttentionSoftmax(const AttentionSoftmax&) = delete;
  AttentionSoftmax& operator=(const AttentionSoftmax&) = delete;

  // Inputs are normalized logits in [-1,1]. The caller folds
  // 1/logit_range into Q/K or the score boundary during Prepare.
  void Prepare(int input_level, double input_scale);
  AttentionSoftmaxResult EvaluateNormalized(
      const std::vector<Ct>& normalized_scores) const;

  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
