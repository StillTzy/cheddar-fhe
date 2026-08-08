#pragma once

#include <memory>
#include <vector>

#include "common/config.h"
#include "common/transform.h"

namespace cheddar::transform {

struct RmsNormConfig {
  double epsilon = 1e-6;
  double squared_mean_min = 0.005;
  double squared_mean_max = 0.05;
  int inverse_sqrt_degree = 15;

  void Validate() const;
};

struct RmsNormTrace {
  std::vector<Ct> output;
  Ct normalized_squared_mean;
  Ct inverse_sqrt;
};

class RmsNorm {
 public:
  RmsNorm(ConstContextPtr<Word> context, UserInterface<Word>& interface,
          TransformerLayout layout, RmsNormConfig config = {});
  ~RmsNorm();

  RmsNorm(const RmsNorm&) = delete;
  RmsNorm& operator=(const RmsNorm&) = delete;

  // Empty gamma prepares the no-gamma block path. A non-empty vector prepares
  // standalone per-channel gamma; callers must not also fuse that gamma into
  // downstream PCMM weights.
  void Prepare(int input_level, double input_scale,
               const std::vector<double>& gamma = {});
  std::vector<Ct> Evaluate(const std::vector<Ct>& hidden) const;
  RmsNormTrace EvaluateWithTrace(const std::vector<Ct>& hidden) const;

  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;
  bool AppliesGamma() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
