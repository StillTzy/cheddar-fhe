#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <set>

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"
#include "extension/LinearTransform.h"
#include "extension/StripedMatrix.h"

namespace cheddar {

// A linear transform that deliberately leaves the plaintext scale in the
// ciphertext. Several instances can therefore be composed and rescaled once.
// This is useful for fused layout adapters whose individual permutations do
// not warrant one CKKS level each.
template <typename word>
class UnscaledLinearTransform {
 public:
  using Ct = Ciphertext<word>;

  UnscaledLinearTransform(ConstContextPtr<word> context, StripedMatrix matrix,
                          int input_level, double plaintext_scale);

  int GetInputLevel() const;
  double GetPlaintextScale() const;
  void AddRequiredRotations(EvkRequest& request) const;
  void Evaluate(ConstContextPtr<word> context, Ct& result, const Ct& input,
                const EvkMap<word>& keys) const;

 private:
  using Pt = Plaintext<word>;

  int input_level_;
  int num_slots_;
  double plaintext_scale_;
  int input_pre_rotation_ = 0;
  bool use_min_key_ = false;
  std::unique_ptr<LinearTransform<word>> hoisted_;
  std::map<int, Pt> diagonals_;
  std::set<int> rotations_;
};

}  // namespace cheddar
