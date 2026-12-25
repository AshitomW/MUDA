/**
 * @file vector_types.h
 * @brief Clean-room CUDA vector types and constructors header (CUDA 13.1 compatible).
 */

#pragma once

#include <cstdint>

#ifndef MUDA_VECTOR_TYPES_DEFINED
#define MUDA_VECTOR_TYPES_DEFINED

#if defined(__CUDACC__) || defined(__CUDA__)
#define MUDA_VEC_HD __host__ __device__
#else
#define MUDA_VEC_HD
#endif

struct dim3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;
#ifdef __cplusplus
  MUDA_VEC_HD constexpr dim3(unsigned int vx = 1, unsigned int vy = 1,
                             unsigned int vz = 1) noexcept
      : x(vx), y(vy), z(vz) {}
#endif
};

struct char2 {
  signed char x, y;
};
struct char3 {
  signed char x, y, z;
};
struct char4 {
  signed char x, y, z, w;
};
struct uchar2 {
  unsigned char x, y;
};
struct uchar3 {
  unsigned char x, y, z;
};
struct uchar4 {
  unsigned char x, y, z, w;
};
struct short2 {
  short x, y;
};
struct short3 {
  short x, y, z;
};
struct short4 {
  short x, y, z, w;
};
struct ushort2 {
  unsigned short x, y;
};
struct ushort3 {
  unsigned short x, y, z;
};
struct ushort4 {
  unsigned short x, y, z, w;
};

struct float2 {
  float x, y;
};
struct float3 {
  float x, y, z;
};
struct float4 {
  float x, y, z, w;
};
struct int2 {
  int x, y;
};
struct int3 {
  int x, y, z;
};
struct int4 {
  int x, y, z, w;
};
struct uint2 {
  unsigned int x, y;
};
struct uint3 {
  unsigned int x, y, z;
};
struct uint4 {
  unsigned int x, y, z, w;
};
struct long2 {
  long long x, y;
};
struct long3 {
  long long x, y, z;
};
struct long4 {
  long long x, y, z, w;
};
struct ulong2 {
  unsigned long long x, y;
};
struct ulong3 {
  unsigned long long x, y, z;
};
struct ulong4 {
  unsigned long long x, y, z, w;
};
struct double2 {
  double x, y;
};
struct double3 {
  double x, y, z;
};
struct double4 {
  double x, y, z, w;
};

MUDA_VEC_HD static inline char2 make_char2(signed char x, signed char y) {
  char2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline char3 make_char3(signed char x, signed char y, signed char z) {
  char3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline char4 make_char4(signed char x, signed char y, signed char z,
                                           signed char w) {
  char4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline uchar2 make_uchar2(unsigned char x, unsigned char y) {
  uchar2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z) {
  uchar3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z,
                                             unsigned char w) {
  uchar4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline short2 make_short2(short x, short y) {
  short2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline short3 make_short3(short x, short y, short z) {
  short3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline short4 make_short4(short x, short y, short z, short w) {
  short4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline ushort2 make_ushort2(unsigned short x, unsigned short y) {
  ushort2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline ushort3 make_ushort3(unsigned short x, unsigned short y,
                                               unsigned short z) {
  ushort3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline ushort4 make_ushort4(unsigned short x, unsigned short y,
                                               unsigned short z, unsigned short w) {
  ushort4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline float2 make_float2(float x, float y) {
  float2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline float3 make_float3(float x, float y, float z) {
  float3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline float4 make_float4(float x, float y, float z, float w) {
  float4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline int2 make_int2(int x, int y) {
  int2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline int3 make_int3(int x, int y, int z) {
  int3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline int4 make_int4(int x, int y, int z, int w) {
  int4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline uint2 make_uint2(unsigned int x, unsigned int y) {
  uint2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) {
  uint3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z,
                                           unsigned int w) {
  uint4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline long2 make_long2(long long x, long long y) {
  long2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline long3 make_long3(long long x, long long y, long long z) {
  long3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline long4 make_long4(long long x, long long y, long long z, long long w) {
  long4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline ulong2 make_ulong2(unsigned long long x, unsigned long long y) {
  ulong2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline ulong3 make_ulong3(unsigned long long x, unsigned long long y,
                                             unsigned long long z) {
  ulong3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline ulong4 make_ulong4(unsigned long long x, unsigned long long y,
                                             unsigned long long z, unsigned long long w) {
  ulong4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}
MUDA_VEC_HD static inline double2 make_double2(double x, double y) {
  double2 v;
  v.x = x;
  v.y = y;
  return v;
}
MUDA_VEC_HD static inline double3 make_double3(double x, double y, double z) {
  double3 v;
  v.x = x;
  v.y = y;
  v.z = z;
  return v;
}
MUDA_VEC_HD static inline double4 make_double4(double x, double y, double z, double w) {
  double4 v;
  v.x = x;
  v.y = y;
  v.z = z;
  v.w = w;
  return v;
}

#undef MUDA_VEC_HD

#endif  // MUDA_VECTOR_TYPES_DEFINED

