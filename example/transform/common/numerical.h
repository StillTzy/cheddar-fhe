#pragma once

#include <functional>
#include <vector>

namespace cheddar::transform {

std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function);

}  // namespace cheddar::transform
