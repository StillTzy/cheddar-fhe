#pragma once

#include <memory>
#include <vector>

#include "dispatch.h"

namespace cheddar::moe {

void ValidateCCMMDispatchOutputLayout(const DispatchConfig& config);

class CCMMDispatch {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  CCMMDispatch(std::shared_ptr<BootContext<Word>> context,
               UserInterface<Word>& interface, DispatchConfig config,
               DispatchDebugHandler debug_handler = {},
               bool profile_stages = false, bool independent_jkls = false);
  ~CCMMDispatch();

  CCMMDispatch(const CCMMDispatch&) = delete;
  CCMMDispatch& operator=(const CCMMDispatch&) = delete;

  void Prepare(const std::vector<Ct>& rank_masks);
  std::vector<Ct> Evaluate(const std::vector<Ct>& rank_masks,
                           const std::vector<Ct>& interleaved_token_cts) const;

  int InputMaskLevel() const;
  int PreparedOperandLevel() const;
  int CoreOutputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
