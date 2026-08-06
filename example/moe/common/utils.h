#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "UserInterface.h"
#include "extension/StripedMatrix.h"
#include "word.h"

namespace cheddar::moe::utils {

using Word = RoutingWord;
using Ct = Ciphertext<Word>;

int Level(const Context<Word>& context, const Ct& value);

class MatrixBuilder {
 public:
  explicit MatrixBuilder(int dimension);

  void Add(int target, int source, double coefficient);
  StripedMatrix Finish();

 private:
  StripedMatrix matrix_;
};

class PreparedTransform {
 public:
  PreparedTransform(ConstContextPtr<Word> context, StripedMatrix matrix,
                    int input_level, bool centered_min_key = false,
                    bool rescale_output = true,
                    double plaintext_scale = 0.0);
  ~PreparedTransform();

  PreparedTransform(const PreparedTransform&) = delete;
  PreparedTransform& operator=(const PreparedTransform&) = delete;

  void AddRequiredRotations(EvkRequest& request) const;
  void Evaluate(ConstContextPtr<Word> context, Ct& result, const Ct& input,
                const EvkMap<Word>& keys) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

class CkksOps {
 public:
  CkksOps(ConstContextPtr<Word> context,
          const UserInterface<Word>& interface);

  void PrepareLevelDownConstants(int maximum_level);
  void AddScalar(Ct& value, const Constant<Word>& encoded) const;
  void AddVector(Ct& value, const Plaintext<Word>& encoded) const;
  void Negate(Ct& value) const;
  void MultiplyScalarAndRescale(Ct& value,
                                const Constant<Word>& encoded) const;
  void MultiplyPlainAndRescale(Ct& value,
                               const Plaintext<Word>& encoded) const;
  void LevelDownInplace(Ct& value, int target_level) const;
  void Accumulate(Ct& accumulator, std::uint8_t& initialized,
                  Ct contribution) const;

  void AddReplicationRotations(EvkRequest& request, std::size_t num_slots,
                               std::size_t rows, std::size_t columns,
                               int level) const;
  void Replicate(Ct& value, std::size_t num_slots, std::size_t first_step,
                 std::size_t limit) const;

 private:
  ConstContextPtr<Word> context_;
  const UserInterface<Word>& interface_;
  std::map<int, Constant<Word>> level_down_constants_;
};

std::vector<Complex> ApplyPlain(const StripedMatrix& matrix,
                                const std::vector<Complex>& input);
std::vector<Complex> ReplicatePlain(std::vector<Complex> value,
                                    std::size_t first_step,
                                    std::size_t limit);
std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function);

}  // namespace cheddar::moe::utils
