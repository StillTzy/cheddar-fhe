#pragma once

#include <cstdint>
#include <type_traits>

namespace cheddar::transform {

#ifndef CHEDDAR_TRANSFORM_WORD_BITS
#define CHEDDAR_TRANSFORM_WORD_BITS 64
#endif

#if CHEDDAR_TRANSFORM_WORD_BITS == 32
using TransformerWord = std::uint32_t;
inline constexpr const char* kDefaultTransformerParameterFilename =
    "bootparam_40.json";
#elif CHEDDAR_TRANSFORM_WORD_BITS == 64
using TransformerWord = std::uint64_t;
inline constexpr const char* kDefaultTransformerParameterFilename =
    "bootparam_40_64bit.json";
#else
#error "CHEDDAR_TRANSFORM_WORD_BITS must be 32 or 64"
#endif

inline constexpr int kTransformerWordBits =
    static_cast<int>(sizeof(TransformerWord) * 8);
static_assert(kTransformerWordBits == 32 || kTransformerWordBits == 64,
              "TransformerWord must be a 32-bit or 64-bit RNS word");
#if CHEDDAR_TRANSFORM_WORD_BITS == 32
static_assert(std::is_same_v<TransformerWord, std::uint32_t>,
              "32-bit Transformer build must use uint32_t");
#else
static_assert(std::is_same_v<TransformerWord, std::uint64_t>,
              "64-bit Transformer build must use uint64_t");
#endif

}  // namespace cheddar::transform
