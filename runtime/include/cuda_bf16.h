/**
 * @file cuda_bf16.h
 * @brief Clean-room CUDA BF16 (__nv_bfloat16, __nv_bfloat162) compatibility header.
 */

#pragma once

#include <cstdint>
#include <cstring>

struct __nv_bfloat16 {
  std::uint16_t x;
};

struct __nv_bfloat162 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
};

#ifdef __cplusplus
using nv_bfloat16 = __nv_bfloat16;
using nv_bfloat162 = __nv_bfloat162;
#endif

#if defined(__CUDACC__) || defined(__CUDA__)
#define MUDA_BF16_HD __host__ __device__
#else
#define MUDA_BF16_HD
#endif

MUDA_BF16_HD static inline __nv_bfloat16 __float2bfloat16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  // Round-to-nearest-even from IEEE 754 FP32 to BF16
  const std::uint32_t rounding_bias = 0x7FFFu + ((bits >> 16u) & 1u);
  bits += rounding_bias;
  __nv_bfloat16 out;
  out.x = static_cast<std::uint16_t>(bits >> 16u);
  return out;
}

MUDA_BF16_HD static inline float __bfloat162float(__nv_bfloat16 value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value.x) << 16u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

MUDA_BF16_HD static inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  __nv_bfloat162 out;
  out.x = __float2bfloat16(a);
  out.y = __float2bfloat16(b);
  return out;
}

MUDA_BF16_HD static inline __nv_bfloat162 __float2bfloat162_rn(float a) {
  return __floats2bfloat162_rn(a, a);
}

#undef MUDA_BF16_HD

