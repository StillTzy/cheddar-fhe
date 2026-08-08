#include "core/MemoryPool.h"

#include <cuda_runtime_api.h>

#include <stdexcept>

namespace {

std::size_t InitialPoolSize() {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (status != cudaSuccess) {
    throw std::runtime_error("cudaMemGetInfo failed while sizing RMM pool");
  }
  // RMM defaults to free/2; leave a small headroom for CUDA runtime state.
  return free_bytes - free_bytes / 10;
}

}  // namespace

namespace cheddar {

template <typename word>
MemoryPool::MemoryPool(const Parameter<word> & /*param*/)
    : base_(InitialPoolSize()) {
  rmm::mr::set_current_device_resource(&base_);
}

MemoryPool::~MemoryPool() {
  // reset to cuda_device_resource
  rmm::mr::set_current_device_resource(nullptr);
}

template MemoryPool::MemoryPool(const Parameter<uint32_t> &param);
template MemoryPool::MemoryPool(const Parameter<uint64_t> &param);

}  // namespace cheddar
