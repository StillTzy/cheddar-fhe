#pragma once

#include <memory>
#include <vector>

#include "common/config.h"
#include "common/transform.h"

namespace cheddar::transform {

class Rope {
 public:
  Rope(ConstContextPtr<Word> context, TransformerLayout layout);
  ~Rope();

  Rope(const Rope&) = delete;
  Rope& operator=(const Rope&) = delete;

  void Prepare(double theta, int input_level);
  void PrepareNormal(double theta, int input_level);
  void PrepareFusedKeyTranspose(double theta, int input_level);
  Ct EvaluateCiphertext(std::size_t ciphertext, const Ct& hidden,
                        const EvkMap<Word>& keys) const;
  Ct EvaluateFusedKeyTransposeCiphertext(
      std::size_t ciphertext, const Ct& hidden,
      const EvkMap<Word>& keys) const;
  std::vector<Ct> Evaluate(const std::vector<Ct>& hidden,
                           const EvkMap<Word>& keys) const;
  std::vector<Ct> EvaluateFusedKeyTranspose(
      const std::vector<Ct>& hidden, const EvkMap<Word>& keys) const;

  const EvkRequest& RotationRequests() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
