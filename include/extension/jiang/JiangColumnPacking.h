#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/Context.h"
#include "core/EvkMap.h"
#include "core/EvkRequest.h"

namespace cheddar::jiang {

std::size_t ColumnPackedSlot(std::size_t row, std::size_t column,
                             std::size_t dimension);

template <typename word>
class JiangColumnPackingEngine {
 public:
  using Ct = Ciphertext<word>;

  struct OperandSet {
    std::vector<Ct> powers;
  };

  JiangColumnPackingEngine(ConstContextPtr<word> context, std::size_t dimension,
                           std::size_t num_slots, int prepared_input_level);
  ~JiangColumnPackingEngine();

  JiangColumnPackingEngine(const JiangColumnPackingEngine&) = delete;
  JiangColumnPackingEngine& operator=(const JiangColumnPackingEngine&) = delete;

  void AddRequiredRotations(EvkRequest& request) const;

  // Inputs are sigma(A) and tau(B), tiled in independent dimension^2 periods.
  // The result contains A*B in the same Jiang column-packed periods.
  void Evaluate(ConstContextPtr<word> context, Ct& result, const Ct& sigma_left,
                const Ct& tau_right, const EvkMap<word>& keys) const;

  OperandSet ComputeLhsOperands(ConstContextPtr<word> context,
                                const Ct& sigma_left,
                                const EvkMap<word>& keys) const;
  OperandSet ComputeRhsOperands(ConstContextPtr<word> context,
                                const Ct& tau_right,
                                const EvkMap<word>& keys) const;
  void EvaluatePrepared(ConstContextPtr<word> context, Ct& result,
                        const OperandSet& lhs, const OperandSet& rhs,
                        const EvkMap<word>& keys) const;

  std::size_t Dimension() const;
  std::size_t Period() const;
  std::size_t Lanes() const;
  int InputLevel() const;
  int OutputLevel() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cheddar::jiang
