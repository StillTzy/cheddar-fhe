#pragma once

#include <memory>
#include <vector>

#include "combine.h"

namespace cheddar::moe {

class DenseCombine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  DenseCombine(std::shared_ptr<BootContext<Word>> context,
               UserInterface<Word>& interface, CombineConfig config,
               CombineDebugHandler debug_handler = {});
  ~DenseCombine();

  DenseCombine(const DenseCombine&) = delete;
  DenseCombine& operator=(const DenseCombine&) = delete;

  void Prepare(const std::vector<Ct>& stage1_selected_scores);
  std::vector<Ct> Evaluate(
      const std::vector<Ct>& stage1_selected_scores,
      const std::vector<Ct>& dense_expert_output_cts) const;

  int InputScoreLevel() const;
  int ExpertInputLevel() const;
  int OutputLevel() const;
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
