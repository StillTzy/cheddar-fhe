#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/word.h"

namespace cheddar::moe {

class CompositeSign {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;
  using DebugHandler = std::function<void(const std::string&, const Ct&)>;

  CompositeSign(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface,
                DebugHandler debug_handler = {});
  ~CompositeSign();

  CompositeSign(const CompositeSign&) = delete;
  CompositeSign& operator=(const CompositeSign&) = delete;

  void Prepare(int input_level, double input_scale);
  void Evaluate(Ct& result, const Ct& input,
                const std::string& debug_prefix) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
