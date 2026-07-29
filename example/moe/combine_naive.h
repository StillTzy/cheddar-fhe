#pragma once

#include <memory>
#include <vector>

#include "combine.h"

namespace cheddar::moe {

class NaiveCombine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  NaiveCombine(std::shared_ptr<BootContext<Word>> context,
               UserInterface<Word>& interface, CombineConfig config,
               CombineDebugHandler debug_handler = {});
  ~NaiveCombine();

  NaiveCombine(const NaiveCombine&) = delete;
  NaiveCombine& operator=(const NaiveCombine&) = delete;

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
