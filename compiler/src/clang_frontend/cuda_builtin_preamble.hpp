/**
 * @file cuda_builtin_preamble.hpp
 * @brief Clean-room virtual CUDA preamble for Clang LibTooling parsing with zero NVIDIA SDK.
 */

#pragma once

#include <string_view>

namespace muda::compiler::clang_frontend {

inline constexpr std::string_view kVirtualPreamblePath = "/__muda_virtual__/muda_cuda_preamble.cuh";
inline constexpr std::string_view kVirtualInputPath = "/__muda_virtual__/muda_input.cu";

// Clean-room CUDA language preamble injected before user source so Clang parses
// __global__, __device__, __shared__, <<<...>>>, warp intrinsics, atomics, half,
// and vector types without any NVIDIA toolkit headers or libdevice.
inline constexpr std::string_view kCudaBuiltinPreamble = R"CUDA(
#ifndef MUDA_CLANG_CUDA_PREAMBLE_CUH
#define MUDA_CLANG_CUDA_PREAMBLE_CUH

#define __constant__ __attribute__((constant))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __managed__ __attribute__((managed))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __restrict__ __restrict

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

struct half3 { __half x, y, z; };
struct half4 { __half x, y, z, w; };

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long long;

__device__ static inline __half2 make_half2(__half x, __half y) { return {x, y}; }

#ifdef __CUDA_ARCH__
extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const dim3 blockDim;
extern __device__ const dim3 gridDim;
static constexpr int warpSize = 32;

__device__ void __syncthreads();
__device__ void __syncwarp(unsigned int mask = 0xFFFFFFFFu);
__device__ void __threadfence();
__device__ void __threadfence_block();
__device__ void __threadfence_system();

// Warp primitives
template <typename T>
__device__ T __shfl_sync(unsigned int mask, T var, int srcLane, int width = 32);
template <typename T>
__device__ T __shfl_down_sync(unsigned int mask, T var, unsigned int delta, int width = 32);
template <typename T>
__device__ T __shfl_up_sync(unsigned int mask, T var, unsigned int delta, int width = 32);
template <typename T>
__device__ T __shfl_xor_sync(unsigned int mask, T var, int laneMask, int width = 32);
__device__ unsigned int __ballot_sync(unsigned int mask, int predicate);
__device__ int __any_sync(unsigned int mask, int predicate);
__device__ int __all_sync(unsigned int mask, int predicate);
__device__ unsigned int __activemask();

// Bit intrinsics
__device__ int __popc(unsigned int x);
__device__ int __popcll(unsigned long long x);
__device__ int __clz(int x);
__device__ int __clz(unsigned int x);
__device__ int __clzll(long long x);
__device__ int __clzll(unsigned long long x);
__device__ int __ffs(int x);
__device__ int __ffsll(long long x);
__device__ unsigned int __brev(unsigned int x);
__device__ unsigned long long __brevll(unsigned long long x);

// Half intrinsics
__device__ __half __float2half(float a);
__device__ float __half2float(__half a);
__device__ __half2 __floats2half2_rn(float a, float b);
__device__ __half2 __float2half2_rn(float a);
__device__ __half __hadd(__half a, __half b);
__device__ __half __hsub(__half a, __half b);
__device__ __half __hmul(__half a, __half b);
__device__ __half __hfma(__half a, __half b, __half c);
__device__ __half2 __hadd2(__half2 a, __half2 b);
__device__ __half2 __hsub2(__half2 a, __half2 b);
__device__ __half2 __hmul2(__half2 a, __half2 b);
__device__ __half2 __hfma2(__half2 a, __half2 b, __half2 c);

// Atomics
__device__ int atomicAdd(int* address, int val);
__device__ unsigned int atomicAdd(unsigned int* address, unsigned int val);
__device__ unsigned long long atomicAdd(unsigned long long* address, unsigned long long val);
__device__ float atomicAdd(float* address, float val);
__device__ double atomicAdd(double* address, double val);
__device__ int atomicSub(int* address, int val);
__device__ unsigned int atomicSub(unsigned int* address, unsigned int val);
__device__ int atomicExch(int* address, int val);
__device__ unsigned int atomicExch(unsigned int* address, unsigned int val);
__device__ unsigned long long atomicExch(unsigned long long* address, unsigned long long val);
__device__ float atomicExch(float* address, float val);
__device__ int atomicMin(int* address, int val);
__device__ unsigned int atomicMin(unsigned int* address, unsigned int val);
__device__ int atomicMax(int* address, int val);
__device__ unsigned int atomicMax(unsigned int* address, unsigned int val);
__device__ unsigned int atomicInc(unsigned int* address, unsigned int val);
__device__ unsigned int atomicDec(unsigned int* address, unsigned int val);
__device__ int atomicCAS(int* address, int compare, int val);
__device__ unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int val);
__device__ unsigned long long atomicCAS(unsigned long long* address, unsigned long long compare, unsigned long long val);
__device__ float atomicCAS(float* address, float compare, float val);
__device__ int atomicAnd(int* address, int val);
__device__ unsigned int atomicAnd(unsigned int* address, unsigned int val);
__device__ int atomicOr(int* address, int val);
__device__ unsigned int atomicOr(unsigned int* address, unsigned int val);
__device__ int atomicXor(int* address, int val);
__device__ unsigned int atomicXor(unsigned int* address, unsigned int val);

// Math intrinsics
__device__ float fmaf(float x, float y, float z);
__device__ float __fmaf_rn(float x, float y, float z);
__device__ double fma(double x, double y, double z);
__device__ double __fma_rn(double x, double y, double z);
__device__ float sqrtf(float x);
__device__ float __fsqrt_rn(float x);
__device__ double sqrt(double x);
__device__ float rsqrtf(float x);
__device__ float __frsqrt_rn(float x);
__device__ double rsqrt(double x);
__device__ float __frcp_rn(float x);
__device__ float __fdividef(float a, float b);
__device__ float fabsf(float x);
__device__ double fabs(double x);
__device__ float fminf(float a, float b);
__device__ double fmin(double a, double b);
__device__ float fmaxf(float a, float b);
__device__ double fmax(double a, double b);
__device__ int min(int a, int b);
__device__ unsigned int min(unsigned int a, unsigned int b);
__device__ float min(float a, float b);
__device__ int max(int a, int b);
__device__ unsigned int max(unsigned int a, unsigned int b);
__device__ float max(float a, float b);
__device__ float expf(float x);
__device__ float __expf(float x);
__device__ float exp2f(float x);
__device__ float expm1f(float x);
__device__ float logf(float x);
__device__ float __logf(float x);
__device__ float log2f(float x);
__device__ float log10f(float x);
__device__ float log1pf(float x);
__device__ float sinf(float x);
__device__ float __sinf(float x);
__device__ float cosf(float x);
__device__ float __cosf(float x);
__device__ void sincosf(float x, float* sptr, float* cptr);
__device__ float tanf(float x);
__device__ float tanhf(float x);
__device__ float atanf(float x);
__device__ float atan2f(float y, float x);
__device__ float asinf(float x);
__device__ float acosf(float x);
__device__ float sinhf(float x);
__device__ float coshf(float x);
__device__ float ldexpf(float x, int exp);
__device__ float hypotf(float x, float y);
__device__ float powf(float x, float y);
__device__ float floorf(float x);
__device__ float ceilf(float x);
__device__ float roundf(float x);
__device__ float rintf(float x);
__device__ float nearbyintf(float x);
__device__ float truncf(float x);
__device__ float fmodf(float x, float y);
__device__ float copysignf(float x, float y);
__device__ float __saturatef(float x);

// Bit-cast, integer math, and read-only cache intrinsics
__device__ int __float_as_int(float x);
__device__ float __int_as_float(int x);
__device__ unsigned int __float_as_uint(float x);
__device__ float __uint_as_float(unsigned int x);
__device__ int __mul24(int a, int b);
__device__ unsigned int __umul24(unsigned int a, unsigned int b);
__device__ int __mulhi(int a, int b);
__device__ unsigned int __umulhi(unsigned int a, unsigned int b);
template <typename T>
__device__ T __ldg(const T* ptr);

// Minimal printf declaration so AST parses and diagnoses ALY-C009 cleanly
__device__ int printf(const char* format, ...);
#endif

// CUDA kernel launch configuration hooks required by Clang Sema to parse <<<...>>>
// (including templated kernel instantiations inside host functions under --cuda-device-only).
extern "C" int cudaConfigureCall(dim3 gridDim, dim3 blockDim,
                                 size_t sharedMem = 0,
                                 cudaStream_t stream = nullptr);
extern "C" int __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                           size_t sharedMem = 0,
                                           cudaStream_t stream = nullptr);
extern "C" int __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim,
                                          size_t* sharedMem,
                                          cudaStream_t* stream);

#endif // MUDA_CLANG_CUDA_PREAMBLE_CUH
)CUDA";

}  // namespace muda::compiler::clang_frontend

