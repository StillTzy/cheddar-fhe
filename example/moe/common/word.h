#pragma once

#include <cstdint>

namespace cheddar::moe {

#ifndef CHEDDAR_MOE_WORD_BITS
#define CHEDDAR_MOE_WORD_BITS 64
#endif

#if CHEDDAR_MOE_WORD_BITS == 32
using RoutingWord = std::uint32_t;
inline constexpr const char* kDefaultParameterFilename = "bootparam_40.json";
#elif CHEDDAR_MOE_WORD_BITS == 64
using RoutingWord = std::uint64_t;
inline constexpr const char* kDefaultParameterFilename =
    "bootparam_40_64bit.json";
#else
#error "CHEDDAR_MOE_WORD_BITS must be 32 or 64"
#endif

}  // namespace cheddar::moe
