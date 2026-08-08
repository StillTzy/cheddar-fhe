#pragma once

#include <memory>
#include <vector>

#include "common/config.h"
#include "common/transform.h"

namespace cheddar::transform {

class Pcmm {
 public:
  Pcmm(ConstContextPtr<Word> context, TransformerLayout layout,
       std::size_t input_dimension, std::size_t output_dimension);
  ~Pcmm();

  Pcmm(const Pcmm&) = delete;
  Pcmm& operator=(const Pcmm&) = delete;

  // Weights are input-major and contain input_dimension times the active
  // columns of this output ciphertext. This bounds prepared GPU residency.
  void PrepareBlock(std::size_t output_ciphertext,
                    const std::vector<double>& weights, int input_level,
                    double input_scale = 0.0,
                    double target_output_scale = 0.0);
  Ct EvaluatePreparedBlock(const std::vector<Ct>& inputs,
                           const EvkMap<Word>& keys) const;

  const EvkRequest& RotationRequests() const;
  std::size_t PreparedOutputCiphertext() const;
  std::size_t PreparedOutputColumns() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
