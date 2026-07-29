#include "core/MemoryPool.h"

namespace cheddar {

template <typename word>
MemoryPool::MemoryPool(const Parameter<word> & /*param*/) : base_() {
  rmm::mr::set_current_device_resource(&base_);
}

MemoryPool::~MemoryPool() {
  // reset to cuda_device_resource
  rmm::mr::set_current_device_resource(nullptr);
}

template MemoryPool::MemoryPool(const Parameter<uint32_t> &param);
template MemoryPool::MemoryPool(const Parameter<uint64_t> &param);

}  // namespace cheddar
