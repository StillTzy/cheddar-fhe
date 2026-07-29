#pragma once

#include <rmm/mr/device/cuda_async_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>

#include "core/Parameter.h"

namespace cheddar {
// Owns the stream-ordered CUDA pool used by all allocations on this device.
// A single size-agnostic pool lets sequential FHE stages reuse released blocks.

class MemoryPool {
  using DefaultUpstream = rmm::mr::cuda_async_memory_resource;

 public:
  template <typename word>
  explicit MemoryPool(const Parameter<word> &param);
  ~MemoryPool();

 private:
  DefaultUpstream base_;
};

}  // namespace cheddar
