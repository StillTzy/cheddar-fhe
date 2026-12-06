#pragma once

#include <memory>
#include <vector>

#include "combine.h"

namespace cheddar::moe {

std::size_t CCMMCombineExpertAdapterDiagonalCount(
    const CombineConfig& config, std::size_t rank_block,
    std::size_t dimension_group);

class CCMMCombine {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  CCMMCombine(std::shared_ptr<BootContext<Word>> context,
              UserInterface<Word>& interface, CombineConfig config,
              CombineDebugHandler debug_handler = {},
              bool profile_stages = false, bool independent_jkls = false);
  ~CCMMCombine();

  CCMMCombine(const CCMMCombine&) = delete;
  CCMMCombine& operator=(const CCMMCombine&) = delete;

  void Prepare(const std::vector<Ct>& scored_masks);
  std::vector<Ct> Evaluate(const std::vector<Ct>& scored_masks,
                           const std::vector<Ct>& expert_output_cts) const;

  int InputScoreLevel() const;
  int ExpertInputLevel() const;
  int PreparedOperandLevel() const;
  int CoreOutputLevel() const;
  int OutputLevel() const;
  const EvkRequest& RotationRequests() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
