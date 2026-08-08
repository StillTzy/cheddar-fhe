#include "common/numerical.h"

#include <cmath>
#include <stdexcept>

namespace cheddar::transform {

std::vector<double> ChebyshevCoefficients(
    int degree, double range_min, double range_max,
    const std::function<double(double)>& function) {
  if (degree < 0 || !(range_max > range_min)) {
    throw std::invalid_argument("invalid Chebyshev approximation domain");
  }
  const int count = degree + 1;
  const double midpoint = 0.5 * (range_min + range_max);
  const double radius = 0.5 * (range_max - range_min);
  std::vector<double> samples(count);
  for (int node = 0; node < count; ++node) {
    const double angle =
        M_PI * (static_cast<double>(node) + 0.5) / count;
    samples[node] = function(midpoint + radius * std::cos(angle));
  }
  std::vector<double> coefficients(count, 0.0);
  for (int term = 0; term < count; ++term) {
    for (int node = 0; node < count; ++node) {
      coefficients[term] +=
          samples[node] *
          std::cos(M_PI * term * (static_cast<double>(node) + 0.5) /
                   count);
    }
    coefficients[term] *= 2.0 / count;
  }
  coefficients[0] *= 0.5;
  return coefficients;
}

}  // namespace cheddar::transform
