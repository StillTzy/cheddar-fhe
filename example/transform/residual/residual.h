#pragma once

#include <vector>

#include "common/transform.h"

namespace cheddar::transform {

std::vector<Ct> AddResidual(ConstContextPtr<Word> context,
                            const std::vector<Ct>& residual,
                            const std::vector<Ct>& update);

}  // namespace cheddar::transform
