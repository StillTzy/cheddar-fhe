#include "residual/residual.h"

#include <cmath>
#include <stdexcept>

namespace cheddar::transform {

std::vector<Ct> AddResidual(ConstContextPtr<Word> context,
                            const std::vector<Ct>& residual,
                            const std::vector<Ct>& update) {
  if (!context || residual.size() != update.size()) {
    throw std::invalid_argument("residual ciphertext count mismatch");
  }
  std::vector<Ct> result(residual.size());
  for (std::size_t index = 0; index < residual.size(); ++index) {
    if (Level(*context, residual[index]) != Level(*context, update[index])) {
      throw std::invalid_argument("residual level mismatch");
    }
    const double relative =
        std::abs(residual[index].GetScale() - update[index].GetScale()) /
        std::max(1.0, std::abs(residual[index].GetScale()));
    if (relative > 1e-6) {
      throw std::invalid_argument("residual scale mismatch");
    }
    context->Add(result[index], residual[index], update[index]);
  }
  return result;
}

}  // namespace cheddar::transform
