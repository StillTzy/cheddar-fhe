#pragma once

#include <memory>
#include <vector>

#include "dispatch.h"

namespace cheddar::moe {

class NaiveDispatch {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  NaiveDispatch(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface, DispatchConfig config,
                DispatchDebugHandler debug_handler = {});
  ~NaiveDispatch();

  NaiveDispatch(const NaiveDispatch&) = delete;
  NaiveDispatch& operator=(const NaiveDispatch&) = delete;

  void Prepare(const std::vector<Ct>& rank_masks);
  std::vector<Ct> Evaluate(const std::vector<Ct>& rank_masks,
                           const std::vector<Ct>& sequential_token_cts) const;

  std::size_t TokensPerCiphertext() const;
  std::size_t NumTokenCiphertexts() const;
  int InputMaskLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
