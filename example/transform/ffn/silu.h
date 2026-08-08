#pragma once

#include <memory>
#include <vector>

#include "common/transform.h"

namespace cheddar::transform {

class Silu {
 public:
  Silu(ConstContextPtr<Word> context, UserInterface<Word>& interface);
  ~Silu();

  Silu(const Silu&) = delete;
  Silu& operator=(const Silu&) = delete;

  // The input is gate/range in [-1,1]. The caller fuses 1/range into the gate
  // PCMM weights during Prepare; the polynomial returns SiLU(gate).
  void Prepare(double activation_range, int degree, int input_level,
               double input_scale, double output_scale = 0.0);
  std::vector<Ct> EvaluateNormalized(const std::vector<Ct>& normalized) const;

  int InputLevel() const;
  int OutputLevel() const;
  double ActivationRange() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

class GatedMultiply {
 public:
  GatedMultiply(ConstContextPtr<Word> context,
                UserInterface<Word>& interface);

  void Prepare(int activation_level, int up_level);
  std::vector<Ct> Evaluate(const std::vector<Ct>& activation,
                           const std::vector<Ct>& up) const;
  int OutputLevel() const;

 private:
  ConstContextPtr<Word> context_;
  UserInterface<Word>& interface_;
  int activation_level_ = -1;
  int up_level_ = -1;
  bool prepared_ = false;
};

}  // namespace cheddar::transform
