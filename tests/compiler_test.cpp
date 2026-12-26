/**
 * @file compiler_test.cpp
 * @brief Tests CUDA-to-Metal compilation, MSL emission, object compilation, and executable linking.
 */

#include <dlfcn.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_runtime.h"
#include "muda/compiler/driver.hpp"
#include "muda/compiler/toolchain.hpp"
#include "test_utils.hpp"

namespace {

bool RunExecutableAndCheckOutput(const std::filesystem::path& exe_path,
                                 std::string_view expected_prefix) {
  const std::string cmd = "\"" + exe_path.string() + "\"";
  FILE* pipe = popen(cmd.c_str(), "r");
  if (pipe == nullptr) {
    return false;
  }
  char buffer[256] = {};
  std::string output;
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
  const int status = pclose(pipe);
  if (status != 0) {
    std::cerr << "executable exited with non-zero status: " << status << "\n";
    return false;
  }
  if (output.find(expected_prefix) == std::string::npos) {
    std::cerr << "unexpected executable output: " << output << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main() {
  const muda::testing::ScopedTempDir temp_dir("muda_compiler_test");
  if (!temp_dir.valid()) {
    std::cerr << "cannot create temp directory\n";
    return 1;
  }

  const std::filesystem::path sample_cu =
      std::filesystem::path(MUDA_SOURCE_DIR) / "samples/vector_add.cu";

  // 1. Test MSL source emission (-S mode) — works even without Metal toolchain
  {
    muda::compiler::CompileOptions msl_options;
    msl_options.input = sample_cu;
    msl_options.output = temp_dir.path() / "vector_add_only.metal";
    msl_options.output_kind = muda::compiler::OutputKind::kMslSource;

    const muda::compiler::CompileResult msl_result = muda::compiler::Compile(msl_options);
    if (msl_result.status != muda::compiler::Status::kOk) {
      std::cerr << "MSL emission failed [" << msl_result.diagnostic_id()
                << "]: " << msl_result.message() << "\n";
      return 1;
    }
    if (!std::filesystem::exists(msl_result.output_path)) {
      std::cerr << "missing emitted .metal file\n";
      return 1;
    }
  }

  // 1b. End-to-end GPU test (works via runtime JIT even without offline `xcrun metal`):
  //     DXT-style multi-helper kernel exercising cooperative_groups, divergent tile sync,
  //     __constant__ tables, hoisted __shared__, builtin propagation, T& refs, swap<T>,
  //     __saturatef/rintf, and macros.
  {
    const std::filesystem::path dxt_hdr = temp_dir.path() / "dxt_dev_helper.h";
    const std::filesystem::path host_hdr = temp_dir.path() / "dxt_host_helper.h";
    const std::filesystem::path dxt_cu = temp_dir.path() / "dxt_style.cu";
    {
      std::ofstream out(dxt_hdr);
      out << "__device__ inline float dxt_scale(float x) { return x * (1.0f / 255.0f); }\n";
    }
    {
      std::ofstream out(host_hdr);
      out << "inline int dxt_expected_word() { return 4; }\n";
    }
    {
      std::ofstream out(dxt_cu);
      out << R"CUDA(
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <cuda_runtime.h>
#include <cstdio>
#include "dxt_dev_helper.h"
#include "dxt_host_helper.h"

#define NUM_THREADS 64
#define USE_TABLES 1

__constant__ const int kProds[4] = {1, 2, 3, 4};

template <class T>
__device__ inline void my_swap(T& a, T& b) {
  T tmp = a;
  a = b;
  b = tmp;
}

__device__ void inner_tile_reverse(float* colors, cg::thread_group tile) {
  __shared__ float dps[16];
  const int tid = threadIdx.x;
  dps[tid] = colors[tid];
  cg::sync(tile);
  colors[tid] = rintf(__saturatef(dps[15 - tid]) * 31.0f);
}

__device__ void round_word(ushort* out_w, ushort val) {
  *out_w = val;
}

__device__ void load_and_swap(float* colors, ushort& out_w, cg::thread_block cta) {
  const int idx = threadIdx.x;
  cg::thread_group tile = cg::tiled_partition(cta, 16);
  if (idx < 16) {
    inner_tile_reverse(colors, tile);
  }
  ushort a = static_cast<ushort>(kProds[0]);
  ushort b = static_cast<ushort>(kProds[3]);
  my_swap(a, b);
  round_word(&out_w, a);
}

__global__ void dxt_style_kernel(const float* in, float* out, ushort* words) {
  cg::thread_block cta = cg::this_thread_block();
  __shared__ float colors[16];
  const int idx = threadIdx.x;
  if (idx < 16) {
    colors[idx] = dxt_scale(in[idx]);
  }
  cg::sync(cta);
  ushort w = 0;
  load_and_swap(colors, w, cta);
  cg::sync(cta);
  if (idx < 16) {
    out[idx] = colors[idx];
  }
  if (idx == 0) {
    words[blockIdx.x] = w;
  }
}

int main() {
  float h_in[16];
  float h_out[16] = {};
  ushort h_word[1] = {};
  for (int i = 0; i < 16; ++i) {
    h_in[i] = static_cast<float>(i * 17);
  }
  float* d_in = nullptr;
  float* d_out = nullptr;
  ushort* d_word = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&d_in), sizeof(h_in)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(h_out)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_word), sizeof(h_word)) != cudaSuccess) {
    return 1;
  }
  cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);
  dxt_style_kernel<<<1, NUM_THREADS>>>(d_in, d_out, d_word);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    return 2;
  }
  cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_word, d_word, sizeof(h_word), cudaMemcpyDeviceToHost);
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_word);
  if (h_word[0] != static_cast<ushort>(dxt_expected_word())) {
    std::printf("BAD_WORD=%u\n", static_cast<unsigned>(h_word[0]));
    return 3;
  }
  if (h_out[0] < 30.9f || h_out[15] > 0.1f) {
    std::printf("BAD_OUT=%f,%f\n", h_out[0], h_out[15]);
    return 4;
  }
  std::printf("DXT_STYLE_OK\n");
  return 0;
}
)CUDA";
    }
    const std::filesystem::path dxt_bin = temp_dir.path() / "dxt_style_bin";
    muda::compiler::CompileOptions dxt_opts;
    dxt_opts.input = dxt_cu;
    dxt_opts.output = dxt_bin;
    dxt_opts.output_kind = muda::compiler::OutputKind::kExecutable;
    dxt_opts.include_dirs.push_back(temp_dir.path());
    const auto dxt_res = muda::compiler::Compile(dxt_opts);
    if (dxt_res.status != muda::compiler::Status::kOk) {
      std::cerr << "dxt_style compile failed [" << dxt_res.diagnostic_id()
                << "]: " << dxt_res.message() << " | " << dxt_res.detail << "\n";
      return 1;
    }
    if (!RunExecutableAndCheckOutput(dxt_bin, "DXT_STYLE_OK")) {
      return 1;
    }
  }

  // 1c. End-to-end GPU test for templated __global__ kernel monomorphization.
  {
    const std::filesystem::path tmpl_cu = temp_dir.path() / "tmpl_global.cu";
    {
      std::ofstream out(tmpl_cu);
      out << R"CUDA(
#include <cuda_runtime.h>
#include <cstdio>

template <typename T, int TILE>
__global__ void fill_tiled(T* out) {
  __shared__ T smem[TILE];
  const int tid = threadIdx.x;
  smem[tid] = static_cast<T>(TILE + tid);
  __syncthreads();
  out[tid] = smem[tid];
}

int main() {
  float h_f[32] = {};
  int h_i[16] = {};
  float* d_f = nullptr;
  int* d_i = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&d_f), sizeof(h_f)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_i), sizeof(h_i)) != cudaSuccess) {
    return 1;
  }
  fill_tiled<float, 32><<<1, 32>>>(d_f);
  fill_tiled<int, 16><<<1, 16>>>(d_i);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    return 2;
  }
  cudaMemcpy(h_f, d_f, sizeof(h_f), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_i, d_i, sizeof(h_i), cudaMemcpyDeviceToHost);
  cudaFree(d_f);
  cudaFree(d_i);
  if (h_f[0] != 32.0f || h_f[31] != 63.0f || h_i[0] != 16 || h_i[15] != 31) {
    std::printf("BAD_TMPL=%f,%f,%d,%d\n", h_f[0], h_f[31], h_i[0], h_i[15]);
    return 3;
  }
  std::printf("TMPL_GLOBAL_OK\n");
  return 0;
}
)CUDA";
    }
    const std::filesystem::path tmpl_bin = temp_dir.path() / "tmpl_global_bin";
    muda::compiler::CompileOptions tmpl_opts;
    tmpl_opts.input = tmpl_cu;
    tmpl_opts.output = tmpl_bin;
    tmpl_opts.output_kind = muda::compiler::OutputKind::kExecutable;
    const auto tmpl_res = muda::compiler::Compile(tmpl_opts);
    if (tmpl_res.status != muda::compiler::Status::kOk) {
      std::cerr << "tmpl_global compile failed [" << tmpl_res.diagnostic_id()
                << "]: " << tmpl_res.message() << " | " << tmpl_res.detail << "\n";
      return 1;
    }
    if (!RunExecutableAndCheckOutput(tmpl_bin, "TMPL_GLOBAL_OK")) {
      return 1;
    }
  }

  // 1d. End-to-end GPU test for runtime-mutable __constant__ symbols (cudaMemcpyToSymbol /
  //     cudaMemcpyFromSymbol), included CUDA header using threadIdx/make_float3/cg::sync,
  //     multi-address-space reference overloads, __ldg, and __float_as_int/__int_as_float.
  {
    const std::filesystem::path adv_hdr = temp_dir.path() / "adv_cuda_math.h";
    const std::filesystem::path adv_cu = temp_dir.path() / "adv_symbols.cu";
    {
      std::ofstream out(adv_hdr);
      out << R"CUDA(
#pragma once
#include <cooperative_groups.h>
#include <vector_types.h>
namespace cg = cooperative_groups;
__device__ inline float3 load_shifted(const float* in, cg::thread_group tile) {
  int tid = threadIdx.x;
  float v = __ldg(&in[tid]);
  cg::sync(tile);
  return make_float3(v, v + 1.0f, v + 2.0f);
}
)CUDA";
    }
    {
      std::ofstream out(adv_cu);
      out << R"CUDA(
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include "adv_cuda_math.h"

namespace cg = cooperative_groups;

__constant__ float c_table[4];
__constant__ float c_scale;

template <typename T>
__device__ inline void any_swap(T& a, T& b) {
  T t = a;
  a = b;
  b = t;
}

__device__ float read_const_scaled(int idx) {
  return c_table[idx & 3] * c_scale;
}

__global__ void adv_symbol_kernel(const float* in, float* out) {
  cg::thread_block cta = cg::this_thread_block();
  cg::thread_group tile = cg::tiled_partition(cta, 16);
  __shared__ float s[4];
  int tid = threadIdx.x;
  float3 p = load_shifted(in, tile);
  if (tid < 4) {
    s[tid] = read_const_scaled(tid);
  }
  cg::sync(cta);
  if (tid == 0) {
    any_swap(s[0], s[1]);
  }
  cg::sync(cta);
  float local_a = p.x;
  float local_b = __int_as_float(__float_as_int(s[tid & 3]));
  any_swap(local_a, local_b);
  out[tid] = local_a + local_b;
}

int main() {
  float h_table[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  float h_scale = 2.0f;
  float h_table_back[4] = {};
  if (cudaMemcpyToSymbol(c_table, h_table, sizeof(h_table)) != cudaSuccess ||
      cudaMemcpyToSymbol(c_scale, &h_scale, sizeof(h_scale)) != cudaSuccess ||
      cudaMemcpyFromSymbol(h_table_back, c_table, sizeof(h_table_back)) != cudaSuccess) {
    return 1;
  }
  if (h_table_back[2] != 30.0f) {
    std::printf("BAD_SYM_ROUNDTRIP=%f\n", h_table_back[2]);
    return 2;
  }
  float h_in[16];
  float h_out[16] = {};
  for (int i = 0; i < 16; ++i) h_in[i] = static_cast<float>(i);
  float* d_in = nullptr;
  float* d_out = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&d_in), sizeof(h_in)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(h_out)) != cudaSuccess) {
    return 3;
  }
  cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);
  adv_symbol_kernel<<<1, 16>>>(d_in, d_out);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    return 4;
  }
  cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
  cudaFree(d_in);
  cudaFree(d_out);
  // After swap(s[0], s[1]), s[0] = 40.0f, s[1] = 20.0f, s[2] = 60.0f, s[3] = 80.0f.
  if (h_out[0] != 40.0f || h_out[1] != 21.0f || h_out[2] != 62.0f || h_out[3] != 83.0f) {
    std::printf("BAD_ADV=%f,%f,%f,%f\n", h_out[0], h_out[1], h_out[2], h_out[3]);
    return 5;
  }
  std::printf("ADV_SYMBOL_OK\n");
  return 0;
}
)CUDA";
    }
    const std::filesystem::path adv_bin = temp_dir.path() / "adv_symbols_bin";
    muda::compiler::CompileOptions adv_opts;
    adv_opts.input = adv_cu;
    adv_opts.output = adv_bin;
    adv_opts.output_kind = muda::compiler::OutputKind::kExecutable;
    adv_opts.include_dirs.push_back(temp_dir.path());
    const auto adv_res = muda::compiler::Compile(adv_opts);
    if (adv_res.status != muda::compiler::Status::kOk) {
      std::cerr << "adv_symbols compile failed [" << adv_res.diagnostic_id()
                << "]: " << adv_res.message() << " | " << adv_res.detail << "\n";
      return 1;
    }
    if (!RunExecutableAndCheckOutput(adv_bin, "ADV_SYMBOL_OK")) {
      return 1;
    }
  }

  // Test real cooperative_groups block/tile metadata, divergent sub-32 sync, and IEEE-754 safe math
  {
    const std::filesystem::path cg_cu = temp_dir.path() / "cg_safe_math.cu";
    {
      std::ofstream out(cg_cu);
      out << R"CUDA(
#include <cooperative_groups.h>
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

__global__ void cg_and_nan_kernel(const float* in_vals,
                                  unsigned int* out_meta,
                                  int* out_ranks,
                                  float* out_best,
                                  int* out_isnan) {
  cg::thread_block cta = cg::this_thread_block();
  cg::thread_group tile = cg::tiled_partition(cta, 16);
  const unsigned int tid = cta.thread_rank();

  out_meta[tid * 6 + 0] = cta.size();
  out_meta[tid * 6 + 1] = cta.thread_rank();
  out_meta[tid * 6 + 2] = tile.size();
  out_meta[tid * 6 + 3] = tile.thread_rank();
  out_meta[tid * 6 + 4] = tile.meta_group_rank();
  out_meta[tid * 6 + 5] = tile.meta_group_size();

  __shared__ int ranks[16];
  if (tid < 16) {
    int rank = 0;
    for (int i = 0; i < 16; ++i) {
      rank += (in_vals[i] < in_vals[tid]) ? 1 : 0;
    }
    ranks[tid] = rank;
    cg::sync(tile);
    for (int i = 0; i < 15; ++i) {
      if (static_cast<int>(tid) > i && ranks[tid] == ranks[i]) {
        ++ranks[tid];
      }
      cg::sync(tile);
    }
    out_ranks[tid] = ranks[tid];
  }

  if (tid == 0) {
    float x = in_vals[0];
    float denom = x - x;
    float err = 0.0f / denom;
    float best = 42.0f;
    if (err < best) {
      best = err;
    }
    out_best[0] = best;
    out_isnan[0] = (err != err) ? 1 : 0;
  }
}

int main() {
  constexpr unsigned int kThreads = 64;
  float h_in[16] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3};
  unsigned int h_meta[kThreads * 6] = {};
  int h_ranks[16] = {};
  float h_best = -1.0f;
  int h_isnan = 0;

  float* d_in = nullptr;
  unsigned int* d_meta = nullptr;
  int* d_ranks = nullptr;
  float* d_best = nullptr;
  int* d_isnan = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&d_in), sizeof(h_in)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_meta), sizeof(h_meta)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_ranks), sizeof(h_ranks)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_best), sizeof(float)) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&d_isnan), sizeof(int)) != cudaSuccess) {
    return 1;
  }
  cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);
  cg_and_nan_kernel<<<1, kThreads>>>(d_in, d_meta, d_ranks, d_best, d_isnan);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    return 2;
  }
  cudaMemcpy(h_meta, d_meta, sizeof(h_meta), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_ranks, d_ranks, sizeof(h_ranks), cudaMemcpyDeviceToHost);
  cudaMemcpy(&h_best, d_best, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(&h_isnan, d_isnan, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(d_in);
  cudaFree(d_meta);
  cudaFree(d_ranks);
  cudaFree(d_best);
  cudaFree(d_isnan);

  for (unsigned int t = 0; t < kThreads; ++t) {
    if (h_meta[t * 6 + 0] != kThreads || h_meta[t * 6 + 1] != t ||
        h_meta[t * 6 + 2] != 16u || h_meta[t * 6 + 3] != (t % 16u) ||
        h_meta[t * 6 + 4] != (t / 16u) || h_meta[t * 6 + 5] != 4u) {
      std::printf("BAD_META t=%u: %u %u %u %u %u %u\n", t,
                  h_meta[t * 6 + 0], h_meta[t * 6 + 1], h_meta[t * 6 + 2],
                  h_meta[t * 6 + 3], h_meta[t * 6 + 4], h_meta[t * 6 + 5]);
      return 3;
    }
  }
  const int expected_ranks[16] = {3, 0, 6, 1, 7, 13, 2, 10, 8, 4, 9, 12, 14, 11, 15, 5};
  for (int i = 0; i < 16; ++i) {
    if (h_ranks[i] != expected_ranks[i]) {
      std::printf("BAD_RANK i=%d got=%d exp=%d\n", i, h_ranks[i], expected_ranks[i]);
      return 4;
    }
  }
  if (h_best != 42.0f || h_isnan != 1) {
    std::printf("BAD_SAFE_MATH best=%f isnan=%d\n", h_best, h_isnan);
    return 5;
  }
  std::printf("CG_SAFE_MATH_OK\n");
  return 0;
}
)CUDA";
    }
    const std::filesystem::path cg_bin = temp_dir.path() / "cg_safe_math_bin";
    muda::compiler::CompileOptions cg_opts;
    cg_opts.input = cg_cu;
    cg_opts.output = cg_bin;
    cg_opts.output_kind = muda::compiler::OutputKind::kExecutable;
    const auto cg_res = muda::compiler::Compile(cg_opts);
    if (cg_res.status != muda::compiler::Status::kOk) {
      std::cerr << "cg_safe_math compile failed [" << cg_res.diagnostic_id()
                << "]: " << cg_res.message() << " | " << cg_res.detail << "\n";
      return 1;
    }
    if (!RunExecutableAndCheckOutput(cg_bin, "CG_SAFE_MATH_OK")) {
      return 1;
    }
  }

  if (!muda::compiler::MetalToolchainAvailable()) {
    std::cout << "skip: Metal toolchain unavailable\n";
    return 77;
  }

  // 2. Test .metallib compilation with kept intermediates
  {
    muda::compiler::CompileOptions options;
    options.input = sample_cu;
    options.output = temp_dir.path() / "vector_add.metallib";
    options.intermediates = muda::compiler::IntermediatePolicy::kKeep;

    const muda::compiler::CompileResult result = muda::compiler::Compile(options);
    if (result.status != muda::compiler::Status::kOk) {
      std::cerr << "compile failed [" << result.diagnostic_id() << "]: " << result.message()
                << "\n";
      return 1;
    }
    if (result.kernel_name != "vector_add") {
      std::cerr << "unexpected kernel name: " << result.kernel_name << "\n";
      return 1;
    }
    if (!std::filesystem::exists(result.metallib_path)) {
      std::cerr << "missing metallib\n";
      return 1;
    }
    if (!std::filesystem::exists(temp_dir.path() / "vector_add.metal")) {
      std::cerr << "missing generated Metal source\n";
      return 1;
    }
    if (!std::filesystem::exists(temp_dir.path() / "vector_add.air")) {
      std::cerr << "missing intermediate AIR file\n";
      return 1;
    }
  }

  // 3. Test compiler artifact cache v1 (miss on first compile, hit on second compile)
  {
    const std::filesystem::path cache_dir = temp_dir.path() / "cache_v1";
    muda::compiler::CompileOptions cache_opts;
    cache_opts.input = sample_cu;
    cache_opts.output = temp_dir.path() / "cached_1.metallib";
    cache_opts.output_kind = muda::compiler::OutputKind::kMetallib;
    cache_opts.cache_dir = cache_dir;

    const muda::compiler::CompileResult first = muda::compiler::Compile(cache_opts);
    if (first.status != muda::compiler::Status::kOk || first.cache_hit) {
      std::cerr << "first compile into fresh cache should succeed as a cache miss\n";
      return 1;
    }

    cache_opts.output = temp_dir.path() / "cached_2.metallib";
    const muda::compiler::CompileResult second = muda::compiler::Compile(cache_opts);
    if (second.status != muda::compiler::Status::kOk || !second.cache_hit) {
      std::cerr << "second compile with identical input should be a cache hit\n";
      return 1;
    }
    if (!std::filesystem::exists(second.metallib_path)) {
      std::cerr << "missing cached metallib output\n";
      return 1;
    }
  }

  // 4. Test host object (-c) compilation
  {
    muda::compiler::CompileOptions obj_options;
    obj_options.input = sample_cu;
    obj_options.output = temp_dir.path() / "vector_add.o";
    obj_options.output_kind = muda::compiler::OutputKind::kObject;

    const muda::compiler::CompileResult obj_result = muda::compiler::Compile(obj_options);
    if (obj_result.status != muda::compiler::Status::kOk) {
      std::cerr << "object compile failed [" << obj_result.diagnostic_id()
                << "]: " << obj_result.message() << "\n";
      return 1;
    }
    if (!std::filesystem::exists(obj_result.output_path)) {
      std::cerr << "missing compiled object file\n";
      return 1;
    }
  }

  // 4. Test standalone executable compilation and GPU execution
  {
    muda::compiler::CompileOptions exe_options;
    exe_options.input = sample_cu;
    exe_options.output = temp_dir.path() / "vector_add_bin";
    exe_options.output_kind = muda::compiler::OutputKind::kExecutable;

    const muda::compiler::CompileResult exe_result = muda::compiler::Compile(exe_options);
    if (exe_result.status != muda::compiler::Status::kOk) {
      std::cerr << "executable compile failed [" << exe_result.diagnostic_id()
                << "]: " << exe_result.message() << "\n";
      return 1;
    }
    if (!std::filesystem::exists(exe_result.output_path)) {
      std::cerr << "missing compiled executable\n";
      return 1;
    }
    if (!RunExecutableAndCheckOutput(exe_result.output_path, "3.000000")) {
      return 1;
    }
  }

  // 5. Test multi-kernel .cu file, preprocessor defines (-D), and shared library (-shared)
  {
    const std::filesystem::path multi_cu = temp_dir.path() / "multi_kernel_ext.cu";
    {
      std::ofstream out(multi_cu);
      out << "#include <cuda_runtime.h>\n"
          << "#ifndef SCALE_FACTOR\n"
          << "#define SCALE_FACTOR 1.0f\n"
          << "#endif\n"
          << "__global__ void k_scale(float* data, int n) {\n"
          << "  int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
          << "  if (idx < n) { data[idx] = data[idx] * SCALE_FACTOR; }\n"
          << "}\n"
          << "__global__ void k_bias(float* data, float bias, int n) {\n"
          << "  int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
          << "  if (idx < n) { data[idx] = data[idx] + bias; }\n"
          << "}\n"
          << "extern \"C\" int run_scale_and_bias(float* host_io, int n, float bias) {\n"
          << "  float* dev = nullptr;\n"
          << "  if (cudaMalloc(reinterpret_cast<void**>(&dev), static_cast<size_t>(n) * "
             "sizeof(float)) != cudaSuccess) return 1;\n"
          << "  if (cudaMemcpy(dev, host_io, static_cast<size_t>(n) * sizeof(float), "
             "cudaMemcpyHostToDevice) != cudaSuccess) return 2;\n"
          << "  k_scale<<<(n + 63) / 64, 64>>>(dev, n);\n"
          << "  k_bias<<<(n + 63) / 64, 64>>>(dev, bias, n);\n"
          << "  if (cudaDeviceSynchronize() != cudaSuccess) return 3;\n"
          << "  if (cudaMemcpy(host_io, dev, static_cast<size_t>(n) * sizeof(float), "
             "cudaMemcpyDeviceToHost) != cudaSuccess) return 4;\n"
          << "  cudaFree(dev);\n"
          << "  return 0;\n"
          << "}\n";
    }

    const std::filesystem::path dylib_path = temp_dir.path() / "libmulti_kernel_ext.dylib";
    muda::compiler::CompileOptions shared_opts;
    shared_opts.input = multi_cu;
    shared_opts.output = dylib_path;
    shared_opts.output_kind = muda::compiler::OutputKind::kSharedLibrary;
    shared_opts.position_independent = true;
    shared_opts.defines.emplace_back("-DSCALE_FACTOR=3.0f");

    const muda::compiler::CompileResult shared_res = muda::compiler::Compile(shared_opts);
    if (shared_res.status != muda::compiler::Status::kOk) {
      std::cerr << "shared library compile failed [" << shared_res.diagnostic_id()
                << "]: " << shared_res.message() << "\n";
      return 1;
    }

    void* handle = dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      std::cerr << "dlopen failed: " << dlerror() << "\n";
      return 1;
    }
    using RunFn = int (*)(float*, int, float);
    auto run_fn = reinterpret_cast<RunFn>(dlsym(handle, "run_scale_and_bias"));
    if (run_fn == nullptr) {
      std::cerr << "dlsym failed for run_scale_and_bias\n";
      dlclose(handle);
      return 1;
    }

    std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
    const int rc = run_fn(values.data(), static_cast<int>(values.size()), 0.5f);
    dlclose(handle);
    if (rc != 0) {
      std::cerr << "run_scale_and_bias returned error: " << rc << "\n";
      return 1;
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
      const float expected = static_cast<float>(i + 1) * 3.0f + 0.5f;
      if (!muda::testing::AreClose(values[i], expected)) {
        std::cerr << "mismatch at index " << i << ": got " << values[i] << ", expected " << expected
                  << "\n";
        return 1;
      }
    }
  }

  std::cout << "compiled and executed vector_add and multi-kernel shared library end-to-end\n";
  return 0;
}
