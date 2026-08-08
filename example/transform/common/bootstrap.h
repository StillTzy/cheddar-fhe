#pragma once

#include <memory>

#include "common/transform.h"
#include "extension/BootContext.h"

namespace cheddar::transform {

class PreparedBootstrap {
 public:
  PreparedBootstrap(std::shared_ptr<BootContext<Word>> context,
                    UserInterface<Word>& interface, std::size_t slots);
  ~PreparedBootstrap();

  PreparedBootstrap(const PreparedBootstrap&) = delete;
  PreparedBootstrap& operator=(const PreparedBootstrap&) = delete;

  void Prepare(int input_level, double input_scale,
               double range_scale_factor = 1.0);
  Ct Evaluate(const Ct& input) const;

  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
