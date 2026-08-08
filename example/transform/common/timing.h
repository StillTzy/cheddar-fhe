#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

namespace cheddar::transform {

inline void SynchronizeForTiming() {
  const cudaError_t status = cudaDeviceSynchronize();
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA timing synchronization failed: ") +
                             cudaGetErrorString(status));
  }
}

inline std::vector<double> MeasureOnlineMilliseconds(
    std::size_t warmup_runs, std::size_t measured_runs,
    const std::function<void()>& evaluate) {
  if (measured_runs == 0) {
    throw std::invalid_argument("online timing requires at least one run");
  }
  for (std::size_t run = 0; run < warmup_runs; ++run) {
    evaluate();
    SynchronizeForTiming();
  }
  std::vector<double> samples;
  samples.reserve(measured_runs);
  for (std::size_t run = 0; run < measured_runs; ++run) {
    SynchronizeForTiming();
    const auto begin = std::chrono::steady_clock::now();
    evaluate();
    SynchronizeForTiming();
    const auto end = std::chrono::steady_clock::now();
    samples.push_back(
        std::chrono::duration<double, std::milli>(end - begin).count());
  }
  return samples;
}

inline double MeanMilliseconds(const std::vector<double>& samples) {
  if (samples.empty()) return 0.0;
  return std::accumulate(samples.begin(), samples.end(), 0.0) /
         static_cast<double>(samples.size());
}

inline void PrintOnlineTiming(const std::string& component,
                              const std::string& profile,
                              std::size_t logical_calls,
                              const std::vector<double>& samples) {
  std::cout << "[OnlineTiming] component=" << component
            << " profile=" << profile << " scope=pure_evaluate"
            << " warmup_excluded=true prepare_excluded=true"
            << " keygen_excluded=true encode_excluded=true"
            << " logical_calls=" << logical_calls
            << " runs=" << samples.size()
            << " mean_ms=" << MeanMilliseconds(samples)
            << " min_ms=" << *std::min_element(samples.begin(), samples.end())
            << " max_ms=" << *std::max_element(samples.begin(), samples.end())
            << std::endl;
}

}  // namespace cheddar::transform
