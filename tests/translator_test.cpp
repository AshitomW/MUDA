/**
 * @file translator_test.cpp
 * @brief Tests CUDA-to-MSL translation and diagnostic codes.
 */

#include "muda/compiler/translator.hpp"
#include "muda/compiler/host_rewriter.hpp"
#include "test_utils.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main() {
  const std::filesystem::path source_path =
      std::filesystem::path(MUDA_SOURCE_DIR) / "samples/vector_add.cu";
  std::ifstream source_file(source_path, std::ios::binary);
  if (!source_file) {
    std::cerr << "cannot open " << source_path << "\n";
    return 1;
  }

  std::ostringstream source_buffer;
  source_buffer << source_file.rdbuf();
  const std::string source = source_buffer.str();

  const muda::compiler::TranslationResult result = muda::compiler::TranslateCudaToMsl(source);
  if (!result.ok()) {
    std::cerr << "translation failed [" << result.diagnostic_id() << "]: " << result.error()
              << "\n";
    return 1;
  }
  if (result.kernel.name != "vector_add") {
    std::cerr << "unexpected kernel name: " << result.kernel.name << "\n";
    return 1;
  }
  if (result.kernel.parameters.size() != 4) {
    std::cerr << "unexpected parameter count\n";
    return 1;
  }
  const auto& param0 = result.kernel.parameters[0];
  const auto& param2 = result.kernel.parameters[2];
  const auto& param3 = result.kernel.parameters[3];
  if (param0.name != "a" ||
      param0.type != muda::compiler::DataType{muda::compiler::ScalarType::kFloat32,
                                              muda::compiler::VectorWidth::k1} ||
      param0.address_space != muda::compiler::AddressSpace::kDevice ||
      param0.access != muda::compiler::AccessQualifier::kReadOnly) {
    std::cerr << "unexpected parameter[0] metadata\n";
    return 1;
  }
  if (param2.access != muda::compiler::AccessQualifier::kReadWrite) {
    std::cerr << "unexpected parameter[2] mutability\n";
    return 1;
  }
  if (param3.name != "n" ||
      param3.type != muda::compiler::DataType{muda::compiler::ScalarType::kInt32,
                                              muda::compiler::VectorWidth::k1} ||
      param3.address_space != muda::compiler::AddressSpace::kConstant || param3.byte_size() != 4) {
    std::cerr << "unexpected parameter[3] metadata\n";
    return 1;
  }

  const std::string& msl = result.kernel.msl;
  const char* required[] = {
      "kernel void vector_add(",
      "device const float* a [[buffer(0)]]",
      "device const float* b [[buffer(1)]]",
      "device float* out [[buffer(2)]]",
      "constant int& n [[buffer(3)]]",
      "threadgroup_position_in_grid.x",
      "threads_per_threadgroup.x",
      "thread_position_in_threadgroup.x",
  };
  for (const char* text : required) {
    if (msl.find(text) == std::string::npos) {
      std::cerr << "missing MSL fragment: " << text << "\n";
      return 1;
    }
  }

  const muda::compiler::TranslationResult invalid =
      muda::compiler::TranslateCudaToMsl("int main() { return 0; }");
  if (invalid.ok() || invalid.code != muda::compiler::DiagnosticCode::kMissingGlobalKernel) {
    std::cerr << "invalid input should fail with kMissingGlobalKernel\n";
    return 1;
  }

  const muda::compiler::TranslationResult unsupported =
      muda::compiler::TranslateCudaToMsl("__global__ void k(double* x) {}");
  if (unsupported.ok() ||
      unsupported.code != muda::compiler::DiagnosticCode::kNativeFp64Unsupported) {
    std::cerr << "double parameter under default policy should fail with kNativeFp64Unsupported\n";
    return 1;
  }

  const muda::compiler::TranslationOptions fast48_opts{.fp64_policy =
                                                           muda::compiler::Fp64Policy::kFast48};
  const muda::compiler::TranslationResult supported_fp64 = muda::compiler::TranslateCudaToMsl(
      "__global__ void k(double* x, const double* y) { *x += *y; }", fast48_opts);
  if (!supported_fp64.ok() || supported_fp64.kernel.parameters.size() != 2 ||
      supported_fp64.kernel.parameters[0].metal_type() != "muda_fp64" ||
      supported_fp64.msl.find("muda_fp64") == std::string::npos) {
    std::cerr << "double parameters under fast48 policy should translate cleanly to muda_fp64\n";
    return 1;
  }

  const muda::compiler::TranslationResult vector_types =
      muda::compiler::TranslateCudaToMsl("__global__ void k(const float4* a, ulong4* b) {}");
  if (!vector_types.ok() || vector_types.kernel.parameters.size() != 2 ||
      vector_types.kernel.parameters[0].metal_type() != "float4" ||
      vector_types.kernel.parameters[1].metal_type() != "ulong4") {
    std::cerr << "float4 and ulong4 vector parameters should translate cleanly\n";
    return 1;
  }

  // Test __device__ helper function + static __shared__ + math intrinsics + multiple kernels
  const char* complex_source = R"CUDA(
__device__ float clamp_val(float x, float lo, float hi) {
  return fminf(fmaxf(fmaf(x, 1.0f, 0.0f), lo), hi);
}

__global__ void reduce_block(const float* in, float* out, int n) {
  __shared__ float tile[256];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  tile[tid] = (idx < n) ? clamp_val(in[idx], -10.0f, 10.0f) : 0.0f;
  __syncthreads();
  if (tid == 0) {
    out[blockIdx.x] = tile[0];
  }
}

__global__ void dyn_shared_kernel(const float* in, float* out, int n) {
  extern __shared__ float dyn_buf[];
  const int tid = threadIdx.x;
  dyn_buf[tid] = in[tid];
  __syncthreads();
  out[tid] = dyn_buf[tid];
}
)CUDA";

  const muda::compiler::TranslationResult complex_res =
      muda::compiler::TranslateCudaToMsl(complex_source);
  if (!complex_res.ok() || complex_res.kernels.size() != 2) {
    std::cerr << "complex multi-kernel translation failed [" << complex_res.diagnostic_id()
              << "]: " << complex_res.error() << "\n";
    return 1;
  }
  if (complex_res.msl.find("inline float clamp_val(") == std::string::npos ||
      complex_res.msl.find("threadgroup float tile[256];") == std::string::npos ||
      complex_res.msl.find("threadgroup float* dyn_buf [[threadgroup(0)]]") == std::string::npos ||
      complex_res.msl.find("min(max(fma(") == std::string::npos) {
    std::cerr << "complex MSL missing expected lowered constructs:\n" << complex_res.msl << "\n";
    return 1;
  }

  // Rejection tests for recursion, function pointers, and dynamic parallelism
  const muda::compiler::TranslationResult recursive_fn = muda::compiler::TranslateCudaToMsl(
      "__device__ int fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }\n"
      "__global__ void k(int* out) { out[0] = fact(5); }");
  if (recursive_fn.ok() ||
      recursive_fn.code != muda::compiler::DiagnosticCode::kRecursionUnsupported) {
    std::cerr << "recursive device function should fail with ALY-C-101\n";
    return 1;
  }

  // Translation test for warp intrinsics
  const char* warp_source = R"CUDA(
__global__ void warp_kernel(const float* in, float* out) {
  float v = in[threadIdx.x];
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  v += __shfl_up_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_sync(0xFFFFFFFFu, v, 0);
  unsigned int b = __ballot_sync(0xFFFFFFFFu, v > 0.0f);
  int any_p = __any_sync(0xFFFFFFFFu, v > 0.0f);
  int all_p = __all_sync(0xFFFFFFFFu, v > 0.0f);
  unsigned int mask = __activemask();
  int pop = __popc(b) + __popcll(static_cast<unsigned long long>(b));
  int lz = __clz(b) + __clzll(static_cast<unsigned long long>(b));
  int fs = __ffs(static_cast<int>(b)) + __ffsll(static_cast<long long>(b));
  unsigned int rv = __brev(b) + static_cast<unsigned int>(__brevll(static_cast<unsigned long long>(b)));
  out[threadIdx.x] = v + static_cast<float>(b + any_p + all_p + mask + pop + lz + fs + rv);
}
)CUDA";
  const muda::compiler::TranslationResult warp_tr = muda::compiler::TranslateCudaToMsl(warp_source);
  if (!warp_tr.ok()) {
    std::cerr << "warp intrinsic translation failed: " << warp_tr.error() << "\n";
    return 1;
  }
  if (warp_tr.msl.find("simd_shuffle_down(v, static_cast<ushort>(1))") == std::string::npos ||
      warp_tr.msl.find("simd_shuffle_up(v, static_cast<ushort>(2))") == std::string::npos ||
      warp_tr.msl.find("simd_shuffle_xor(v, static_cast<ushort>(4))") == std::string::npos ||
      warp_tr.msl.find("simd_shuffle(v, static_cast<ushort>(0))") == std::string::npos ||
      warp_tr.msl.find("simd_ballot(") == std::string::npos ||
      warp_tr.msl.find("simd_any(") == std::string::npos ||
      warp_tr.msl.find("simd_all(") == std::string::npos ||
      warp_tr.msl.find("popcount(b)") == std::string::npos ||
      warp_tr.msl.find("clz(b)") == std::string::npos ||
      warp_tr.msl.find("reverse_bits(b)") == std::string::npos) {
    std::cerr << "warp MSL missing expected lowered constructs:\n" << warp_tr.msl << "\n";
    return 1;
  }

  // Translation test for atomics
  const char* atomic_source = R"CUDA(
__global__ void atomic_kernel(int* d_int, float* d_float) {
  atomicAdd(d_int, 1);
  atomicSub(d_int, 2);
  atomicMin(d_int, 0);
  atomicMax(d_int, 100);
  atomicAdd(d_float, 2.5f);
  atomicCAS(d_int, 0, 42);
}
)CUDA";
  const muda::compiler::TranslationResult atomic_tr =
      muda::compiler::TranslateCudaToMsl(atomic_source);
  if (!atomic_tr.ok()) {
    std::cerr << "atomic translation failed: " << atomic_tr.error() << "\n";
    return 1;
  }
  if (atomic_tr.msl.find("atomic_fetch_add_explicit(") == std::string::npos ||
      atomic_tr.msl.find("atomic_fetch_sub_explicit(") == std::string::npos ||
      atomic_tr.msl.find("atomic_fetch_min_explicit(") == std::string::npos ||
      atomic_tr.msl.find("atomic_fetch_max_explicit(") == std::string::npos ||
      atomic_tr.msl.find("atomic_compare_exchange_weak_explicit(") == std::string::npos) {
    std::cerr << "atomic MSL missing expected lowered constructs:\n" << atomic_tr.msl << "\n";
    return 1;
  }

  const muda::compiler::TranslationResult fn_ptr =
      muda::compiler::TranslateCudaToMsl("__global__ void k(void (*fn)(int), int* out) {}");
  if (fn_ptr.ok() || fn_ptr.code != muda::compiler::DiagnosticCode::kFunctionPointerUnsupported) {
    std::cerr << "function pointer parameter should fail with ALY-C-102\n";
    return 1;
  }

  const muda::compiler::TranslationResult dyn_par = muda::compiler::TranslateCudaToMsl(
      "__global__ void child() {}\n"
      "__global__ void parent() { child<<<1, 1>>>(); }");
  if (dyn_par.ok() ||
      dyn_par.code != muda::compiler::DiagnosticCode::kDynamicParallelismUnsupported) {
    std::cerr << "dynamic parallelism should fail with ALY-C-106\n";
    return 1;
  }

  // Test Clang frontend capabilities: using aliases & macros in kernel signatures
  const char* clang_modern_source = R"CUDA(
using Scalar = float;
#define KERNEL_SCALE 2.0f
__global__ void alias_macro_kernel(const Scalar* in, Scalar* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = in[i] * KERNEL_SCALE;
  }
}
)CUDA";
  const muda::compiler::TranslationResult modern_tr =
      muda::compiler::TranslateCudaToMsl(clang_modern_source);
  if (!modern_tr.ok() || modern_tr.kernel.parameters.size() != 3 ||
      modern_tr.kernel.parameters[0].metal_type() != "float") {
    std::cerr << "Clang frontend alias/macro kernel translation failed ["
              << modern_tr.diagnostic_id() << "]: " << modern_tr.error() << "\n";
    return 1;
  }

  // Test deprecated legacy compiler frontend is disabled by default
  const muda::compiler::TranslationOptions legacy_opts{
      .frontend = muda::compiler::CompilerFrontend::kLegacy};
  const muda::compiler::TranslationResult legacy_tr =
      muda::compiler::TranslateCudaToMsl(source, legacy_opts);
  if (legacy_tr.ok() ||
      legacy_tr.code != muda::compiler::DiagnosticCode::kLegacyCompilerDisabled) {
    std::cerr << "legacy frontend should be disabled by default (ALY-C019)\n";
    return 1;
  }

  // Test Clang -I and -D flag forwarding
  {
    muda::testing::ScopedTempDir inc_dir("muda_clang_inc_test");
    if (!inc_dir.valid()) {
      std::cerr << "failed to create temp include dir\n";
      return 1;
    }
    {
      std::ofstream hdr(inc_dir.path() / "custom_factor.h");
      hdr << "#define CUSTOM_HDR_FACTOR 7.0f\n";
    }
    const char* flag_src = R"CUDA(
#include "custom_factor.h"
__global__ void flagged_kernel(float* out) {
  out[threadIdx.x] = CUSTOM_HDR_FACTOR + static_cast<float>(EXTRA_ADD);
}
)CUDA";
    muda::compiler::TranslationOptions flag_opts;
    flag_opts.include_dirs.push_back(inc_dir.path().string());
    flag_opts.defines.push_back("-DEXTRA_ADD=42");
    const auto flag_tr = muda::compiler::TranslateCudaToMsl(flag_src, flag_opts);
    if (!flag_tr.ok()) {
      std::cerr << "Clang -I/-D forwarding failed [" << flag_tr.diagnostic_id()
                << "]: " << flag_tr.error() << "\n";
      return 1;
    }
  }

  // Test multi-var __shared__ declaration extracts all variables
  {
    const char* multi_shared_src = R"CUDA(
__global__ void multi_shared_k(float* out) {
  __shared__ float a[32], b[32];
  a[threadIdx.x] = 1.0f;
  b[threadIdx.x] = 2.0f;
  __syncthreads();
  out[threadIdx.x] = a[threadIdx.x] + b[threadIdx.x];
}
)CUDA";
    const auto ms_tr = muda::compiler::TranslateCudaToMsl(multi_shared_src);
    if (!ms_tr.ok() || ms_tr.msl.find("threadgroup float a[32];") == std::string::npos ||
        ms_tr.msl.find("threadgroup float b[32];") == std::string::npos) {
      std::cerr << "multi-var __shared__ failed:\n" << ms_tr.msl << "\n";
      return 1;
    }
  }

  // Test macro-arg threadIdx.x rewrites cleanly; macro-body threadIdx.x is rejected safely
  {
    const char* macro_arg_src = R"CUDA(
#define ADD_ONE(x) ((x) + 1)
__global__ void macro_arg_k(int* out) {
  out[threadIdx.x] = ADD_ONE(threadIdx.x);
}
)CUDA";
    const auto ma_tr = muda::compiler::TranslateCudaToMsl(macro_arg_src);
    if (!ma_tr.ok() ||
        ma_tr.msl.find("ADD_ONE(thread_position_in_threadgroup.x)") == std::string::npos) {
      std::cerr << "macro-arg threadIdx.x rewrite failed:\n" << ma_tr.msl << "\n";
      return 1;
    }

    const char* macro_body_src = R"CUDA(
#define MY_TID (threadIdx.x + 1)
__global__ void macro_body_k(int* out) {
  out[0] = MY_TID;
}
)CUDA";
    const auto mb_tr = muda::compiler::TranslateCudaToMsl(macro_body_src);
    if (mb_tr.ok() || mb_tr.code != muda::compiler::DiagnosticCode::kUnsupportedConstruct) {
      std::cerr << "macro-body threadIdx.x should fail safely with kUnsupportedConstruct\n";
      return 1;
    }
  }

  // Test forward-declared __global__ removed and standalone __host__ stripped
  {
    const char* host_src = R"CUDA(
__global__ void fwd_kernel(float* x);
__host__ void host_helper(float* p) { (void)p; }
__global__ void fwd_kernel(float* x) {
  x[threadIdx.x] = 1.0f;
}
int main() {
  float* d = nullptr;
  fwd_kernel<<<1, 32>>>(d);
  host_helper(d);
  return 0;
}
)CUDA";
    const auto fwd_tr = muda::compiler::TranslateCudaToMsl(host_src);
    if (!fwd_tr.ok()) {
      std::cerr << "forward-declared kernel translation failed\n";
      return 1;
    }
    const auto host_rw =
        muda::compiler::RewriteHostCudaToCpp(host_src, fwd_tr.kernels, {}, fwd_tr.msl);
    if (!host_rw.ok() || host_rw.host_cpp.find("__global__") != std::string::npos ||
        host_rw.host_cpp.find("__host__") != std::string::npos ||
        host_rw.host_cpp.find("<<<") != std::string::npos ||
        host_rw.host_cpp.find("__muda_launch_fwd_kernel(") == std::string::npos) {
      std::cerr << "host rewrite failed or retained __global__/__host__:\n"
                << host_rw.host_cpp << "\n";
      return 1;
    }
  }

  // Test templated __global__ kernel monomorphization (type and non-type template args)
  {
    const char* tmpl_src = R"CUDA(
template <typename T, int TILE>
__global__ void tmpl_k(T* out) {
  __shared__ T smem[TILE];
  smem[threadIdx.x] = static_cast<T>(TILE);
  __syncthreads();
  out[threadIdx.x] = smem[threadIdx.x];
}
int main() {
  float* pf = nullptr;
  int* pi = nullptr;
  tmpl_k<float, 32><<<1, 32>>>(pf);
  tmpl_k<int, 16><<<1, 16>>>(pi);
  return 0;
}
)CUDA";
    const auto tmpl_tr = muda::compiler::TranslateCudaToMsl(tmpl_src);
    if (!tmpl_tr.ok() || tmpl_tr.kernels.size() != 2 ||
        tmpl_tr.msl.find("kernel void tmpl_k__float__32(") == std::string::npos ||
        tmpl_tr.msl.find("kernel void tmpl_k__int__16(") == std::string::npos ||
        tmpl_tr.msl.find("using T = float;") == std::string::npos ||
        tmpl_tr.msl.find("constexpr int TILE = 32;") == std::string::npos ||
        tmpl_tr.msl.find("constexpr int TILE = 16;") == std::string::npos) {
      std::cerr << "templated __global__ monomorphization failed [" << tmpl_tr.diagnostic_id()
                << "]: " << tmpl_tr.error() << " | " << tmpl_tr.detail << "\n"
                << tmpl_tr.msl << "\n";
      return 1;
    }
    const auto tmpl_host =
        muda::compiler::RewriteHostCudaToCpp(tmpl_src, tmpl_tr.kernels, {}, tmpl_tr.msl);
    if (!tmpl_host.ok() ||
        tmpl_host.host_cpp.find("__muda_launch_tmpl_k__float__32(") == std::string::npos ||
        tmpl_host.host_cpp.find("__muda_launch_tmpl_k__int__16(") == std::string::npos) {
      std::cerr << "templated __global__ host rewrite failed:\n" << tmpl_host.host_cpp << "\n";
      return 1;
    }
  }

  // Test __constant__ globals, uninitialized __constant__ rejection detail, __device__ __shared__
  // hoisting, threadIdx/blockIdx propagation (2-level), T& refs, multi-type swap<T>, CG, macros,
  // and __saturatef/rintf/floorf.
  {
    const char* uninit_const =
        "__constant__ float g_uninit[4]; __global__ void k(float* o) { o[0] = g_uninit[0]; }";
    const auto uc_tr = muda::compiler::TranslateCudaToMsl(uninit_const);
    if (!uc_tr.ok() || uc_tr.msl.find("constant float* g_uninit [[buffer(") == std::string::npos) {
      std::cerr << "uninitialized __constant__ should succeed via buffer binding; got: "
                << uc_tr.diagnostic_id() << " " << uc_tr.detail << "\n"
                << uc_tr.msl << "\n";
      return 1;
    }
    const auto uc_host =
        muda::compiler::RewriteHostCudaToCpp(uninit_const, uc_tr.kernels, {}, uc_tr.msl);
    if (!uc_host.ok() ||
        uc_host.host_cpp.find("mudaRegisterConstantSymbol(&g_uninit") == std::string::npos ||
        uc_host.host_cpp.find("mudaGetConstantSymbolAddress(&g_uninit)") == std::string::npos) {
      std::cerr << "uninitialized __constant__ host rewrite missing symbol hooks:\n"
                << uc_host.host_cpp << "\n";
      return 1;
    }

    // Verify new intrinsics, vector types, warpSize, using aliases, POD struct stripping,
    // and multi-address-space reference overloads.
    {
      const char* ext_src = R"CUDA(
using Scalar = float;
struct MyPair {
  float a;
  float b;
  __host__ __device__ float sum() const { return a + b; }
};
template <typename T>
__device__ inline void ref_swap(T& x, T& y) {
  T t = x; x = y; y = t;
}
__global__ void ext_kernel(const float* in, float* out, uchar4* packed) {
  __shared__ float s[4];
  int tid = threadIdx.x;
  Scalar v = __ldg(&in[tid]);
  float3 p = make_float3(v, 1.0f, 2.0f);
  float sn = 0.0f, cs = 0.0f;
  sincosf(p.x, &sn, &cs);
  int bits = __float_as_int(sn);
  float back = __int_as_float(bits);
  float angle = atan2f(sn, cs);
  MyPair mp{back, angle};
  s[tid & 3] = mp.sum();
  __syncthreads();
  ref_swap(s[0], s[1]);
  out[tid] = s[tid & 3] + static_cast<float>(warpSize);
  packed[tid] = make_uchar4(1, 2, 3, 4);
}
)CUDA";
      const auto ext_tr = muda::compiler::TranslateCudaToMsl(ext_src);
      if (!ext_tr.ok()) {
        std::cerr << "extended intrinsics translation failed [" << ext_tr.diagnostic_id()
                  << "]: " << ext_tr.detail << "\n";
        return 1;
      }
      const char* ext_needles[] = {
          "constant uint warpSize = 32u;",
          "using Scalar = float;",
          "threadgroup float& x",
          "device float& x",
          "float3(",
          "uchar4(",
          "as_type<int>(",
          "as_type<float>(",
          "atan2(",
          "sin(__x)",
          "cos(__x)",
      };
      for (const char* n : ext_needles) {
        if (ext_tr.msl.find(n) == std::string::npos) {
          std::cerr << "extended MSL missing '" << n << "':\n" << ext_tr.msl << "\n";
          return 1;
        }
      }
    }

    muda::testing::ScopedTempDir hdr_dir("muda_hdr_extract_test");
    if (!hdr_dir.valid()) {
      std::cerr << "failed to create temp header dir\n";
      return 1;
    }
    {
      std::ofstream dev_hdr(hdr_dir.path() / "dev_math_helper.h");
      dev_hdr << "__device__ inline float helper_double_it(float x) { return x * 2.0f; }\n";
      std::ofstream host_hdr(hdr_dir.path() / "host_only_stub.h");
      host_hdr << "inline int host_only_val() { return 7; }\n";
    }

    const char* adv_src = R"CUDA(
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "dev_math_helper.h"
#include "host_only_stub.h"

#define NUM_THREADS 64
#define USE_TABLES 1

__constant__ const int kTable[4] = {1, 2, 3, 4};

template <class T>
__device__ inline void swap_vals(T& a, T& b) {
  T tmp = a;
  a = b;
  b = tmp;
}

__device__ void inner_shared(float* dst, cg::thread_group tile) {
  __shared__ float s_inner[16];
  const int tid = threadIdx.x;
  if (tid < 16) {
    s_inner[tid] = rintf(__saturatef(dst[tid]) * 31.0f);
    cg::sync(tile);
    dst[tid] = floorf(s_inner[15 - tid]);
  }
}

__device__ void outer_helper(float* buf, ushort* out_w, cg::thread_block cta) {
  cg::thread_group tile = cg::tiled_partition(cta, 16);
  inner_shared(buf, tile);
  ushort a = static_cast<ushort>(kTable[0]);
  ushort b = static_cast<ushort>(kTable[3]);
  swap_vals(a, b);
  float x = 1.0f, y = 2.0f;
  swap_vals(x, y);
  *out_w = static_cast<ushort>(a + static_cast<ushort>(x) + blockIdx.x);
}

__global__ void adv_kernel(const float* in, float* out, ushort* words) {
  cg::thread_block cta = cg::this_thread_block();
  __shared__ float buf[NUM_THREADS];
  buf[threadIdx.x] = helper_double_it(in[threadIdx.x]);
  cg::sync(cta);
  ushort w = 0;
  outer_helper(buf, &w, cta);
  cg::sync(cta);
  out[threadIdx.x] = buf[threadIdx.x];
  if (threadIdx.x == 0) {
    words[blockIdx.x] = w;
  }
}
)CUDA";
    muda::compiler::TranslationOptions adv_opts;
    adv_opts.include_dirs.push_back(hdr_dir.path().string());
    const auto adv_tr = muda::compiler::TranslateCudaToMsl(adv_src, adv_opts);
    if (!adv_tr.ok()) {
      std::cerr << "advanced CUDA translation failed [" << adv_tr.diagnostic_id()
                << "]: " << adv_tr.error() << " | " << adv_tr.detail << "\n";
      return 1;
    }
    const char* must_have[] = {
        "namespace cooperative_groups",
        "namespace cg = cooperative_groups;",
        "#define NUM_THREADS 64",
        "#define USE_TABLES 1",
        "constant int kTable[4] = {1, 2, 3, 4};",
        "inline float helper_double_it(",
        "swap_vals__ushort(",
        "swap_vals__float(",
        "__muda_smem_inner_shared_s_inner",
        "template <typename _MudaPtr0",
        "rint(",
        "saturate(",
        "floor(",
        "cooperative_groups::this_thread_block(threads_per_threadgroup, thread_position_in_threadgroup)",
        "threads_per_threadgroup [[threads_per_threadgroup]]",
        "_sync_tile(",
        "atomic_thread_fence(",
    };
    for (const char* needle : must_have) {
      if (adv_tr.msl.find(needle) == std::string::npos) {
        std::cerr << "advanced MSL missing '" << needle << "':\n" << adv_tr.msl << "\n";
        return 1;
      }
    }
    if (adv_tr.msl.find("thread_block{1024u, 0u}") != std::string::npos) {
      std::cerr << "MSL must not hardcode thread_block{1024u, 0u}:\n" << adv_tr.msl << "\n";
      return 1;
    }
    if (adv_tr.warnings.empty()) {
      std::cerr << "expected sub-32 tiled_partition warning in adv_tr.warnings\n";
      return 1;
    }
    if (adv_tr.msl.find("host_only_stub.h") != std::string::npos ||
        adv_tr.msl.find("dev_math_helper.h") != std::string::npos) {
      std::cerr << "MSL should not verbatim-copy #include lines:\n" << adv_tr.msl << "\n";
      return 1;
    }
  }

  // Test kernel syntax error rejected with actionable detail
  {
    const char* bad_kernel = R"CUDA(
__global__ void broken_k(float* out) {
  int x = ;
  out[0] = static_cast<float>(x);
}
)CUDA";
    const auto bad_tr = muda::compiler::TranslateCudaToMsl(bad_kernel);
    if (bad_tr.ok() || bad_tr.detail.empty()) {
      std::cerr << "syntax error inside kernel must fail translation with non-empty detail\n";
      return 1;
    }
  }

  std::cout << "translated vector_add and verified language constructs\n";
  return 0;
}
