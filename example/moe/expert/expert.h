#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "UserInterface.h"
#include "extension/BootContext.h"
#include "common/word.h"

namespace cheddar::moe {

struct ExpertConfig {
  std::size_t input_dim = 768;
  std::size_t hidden_dim = 3072;
  std::size_t output_dim = 768;
  std::size_t batch_size = 64;
  std::size_t num_slots = 1U << 15;
  int polynomial_degree = 127;
  // Activation polynomials are evaluated on a normalized ciphertext in
  // [-1, 1] and approximate f(activation_range * x).
  double activation_range = 8.0;

  std::size_t DimsPerCiphertext() const;
  std::size_t InputCiphertexts() const;
  std::size_t HiddenCiphertexts() const;
  std::size_t OutputCiphertexts() const;
  std::size_t CiphertextsFor(std::size_t dimension) const;
  void Validate() const;
};

using WeightBlock = std::vector<std::vector<double>>;
using LinearWeights = std::vector<std::vector<WeightBlock>>;

LinearWeights GenerateLinearWeights(std::size_t output_dim,
                                    std::size_t input_dim,
                                    std::size_t dims_per_ciphertext,
                                    std::mt19937& generator);
void ScaleLinearWeights(LinearWeights& weights, double factor);
std::vector<std::vector<Complex>> GenerateExpertInputs(
    const ExpertConfig& config, std::mt19937& generator);

std::vector<std::vector<double>> ApplyLinearPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<double>>& input,
    const LinearWeights& weights, std::size_t output_dim);
std::vector<std::vector<double>> UnpackPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<Complex>>& packed,
    std::size_t dimension);
std::vector<std::vector<Complex>> PackPlain(
    const ExpertConfig& config,
    const std::vector<std::vector<double>>& values,
    std::size_t dimension);

struct MatmulBreakdown {
  double prepare_ms = 0.0;
  double evaluate_ms = 0.0;
  std::size_t pcmms = 0;
};

class StreamingLinear {
 public:
  using Word = RoutingWord;
  using Ct = Ciphertext<Word>;

  StreamingLinear(std::shared_ptr<BootContext<Word>> context,
                  UserInterface<Word>& interface, ExpertConfig config,
                  std::size_t input_dim, std::size_t output_dim,
                  LinearWeights weights, int input_level);
  ~StreamingLinear();

  StreamingLinear(const StreamingLinear&) = delete;
  StreamingLinear& operator=(const StreamingLinear&) = delete;

  void AddRequiredRotations(EvkRequest& request) const;
  std::vector<Ct> Evaluate(const std::vector<Ct>& inputs,
                           MatmulBreakdown& timing) const;
  int InputLevel() const;
  int OutputLevel() const;
  std::size_t InputCiphertexts() const;
  std::size_t OutputCiphertexts() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

void ValidateExpertLayout(const ExpertConfig& config);

}  // namespace cheddar::moe
