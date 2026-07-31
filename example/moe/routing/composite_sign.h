#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/word.h"

namespace cheddar::moe {

struct CompositeSignStage {
  std::vector<double> coefficients;
  int depth = 0;
};

struct CompositeSignConfig {
  std::vector<CompositeSignStage> stages;
  std::vector<std::size_t> bootstrap_after_stages;
  double plain_validation_tolerance = 5e-3;

  static CompositeSignConfig Baseline();
  void Validate() const;
};

class CompositeSign {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;
  using DebugHandler = std::function<void(const std::string&, const Ct&)>;

  CompositeSign(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface,
                DebugHandler debug_handler = {});
  CompositeSign(std::shared_ptr<BootContext<Word>> context,
                UserInterface<Word>& interface, CompositeSignConfig config,
                DebugHandler debug_handler = {});
  ~CompositeSign();

  CompositeSign(const CompositeSign&) = delete;
  CompositeSign& operator=(const CompositeSign&) = delete;

  void Prepare(int input_level, double input_scale);
  int OutputLevel(int input_level) const;
  void Evaluate(Ct& result, const Ct& input,
                const std::string& debug_prefix) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::moe
