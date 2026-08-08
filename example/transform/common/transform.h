#pragma once

#include <memory>

#include "UserInterface.h"
#include "common/word.h"
#include "extension/StripedMatrix.h"

namespace cheddar::transform {

using Word = TransformerWord;
using Ct = Ciphertext<Word>;

int Level(const Context<Word>& context, const Ct& value);

class MatrixBuilder {
 public:
  explicit MatrixBuilder(std::size_t slots);

  void Add(std::size_t target, std::size_t source,
           double coefficient = 1.0);
  StripedMatrix Finish();

 private:
  std::size_t slots_;
  StripedMatrix matrix_;
};

class PreparedTransform {
 public:
  PreparedTransform(ConstContextPtr<Word> context, StripedMatrix matrix,
                    int input_level, bool rescale_output = true,
                    double plaintext_scale = 0.0,
                    bool min_key_switching = false);
  ~PreparedTransform();

  PreparedTransform(const PreparedTransform&) = delete;
  PreparedTransform& operator=(const PreparedTransform&) = delete;

  void AddRequiredRotations(EvkRequest& request) const;
  void Evaluate(ConstContextPtr<Word> context, Ct& result, const Ct& input,
                const EvkMap<Word>& keys) const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::transform
