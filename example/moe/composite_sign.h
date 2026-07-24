#pragma once

#include <cstdint>
#include <memory>

#include "UserInterface.h"
#include "extension/BootContext.h"

namespace cheddar::moe {

class CompositeSign {
 public:
  using Word = std::uint32_t;
  using Ct = Ciphertext<Word>;

  CompositeSign(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface);
  ~CompositeSign();

  CompositeSign(const CompositeSign&) = delete;
  CompositeSign& operator=(const CompositeSign&) = delete;

  void Prepare(int input_level, double input_scale);
  void Evaluate(Ct& result, const Ct& input) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
