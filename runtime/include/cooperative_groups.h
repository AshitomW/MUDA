/**
 * @file cooperative_groups.h
 * @brief Clean-room CUDA Cooperative Groups header subset for MUDA (Apple Silicon Metal).
 */

#pragma once

#include <cstdint>

#include "vector_types.h"

#if defined(__CUDACC__) || defined(__CUDA__)
#define MUDA_CG_HD __host__ __device__ inline
#define MUDA_CG_D __device__ inline
#else
#define MUDA_CG_HD inline
#define MUDA_CG_D inline
#endif

namespace cooperative_groups {

struct thread_group {
  unsigned int _size = 1u;
  unsigned int _rank = 0u;
  unsigned int _meta_rank = 0u;
  unsigned int _meta_size = 1u;

  MUDA_CG_HD unsigned int size() const noexcept { return _size; }
  MUDA_CG_HD unsigned int thread_rank() const noexcept { return _rank; }
  MUDA_CG_HD unsigned int meta_group_rank() const noexcept { return _meta_rank; }
  MUDA_CG_HD unsigned int meta_group_size() const noexcept { return _meta_size; }
  MUDA_CG_D void sync() const {}
};

struct thread_block {
  unsigned int _size = 1u;
  unsigned int _rank = 0u;

  MUDA_CG_HD operator thread_group() const noexcept { return thread_group{_size, _rank, 0u, 1u}; }
  MUDA_CG_HD unsigned int size() const noexcept { return _size; }
  MUDA_CG_HD unsigned int thread_rank() const noexcept { return _rank; }
  MUDA_CG_D dim3 group_index() const noexcept { return dim3{0u, 0u, 0u}; }
  MUDA_CG_D dim3 thread_index() const noexcept { return dim3{0u, 0u, 0u}; }
  MUDA_CG_D dim3 group_dim() const noexcept { return dim3{1u, 1u, 1u}; }
  MUDA_CG_D void sync() const {}
};

template <unsigned int Size>
struct thread_block_tile {
  static constexpr unsigned int kSize = Size;
  unsigned int _rank = 0u;
  unsigned int _meta_rank = 0u;
  unsigned int _meta_size = 1u;

  MUDA_CG_HD operator thread_group() const noexcept {
    return thread_group{Size, _rank, _meta_rank, _meta_size};
  }
  MUDA_CG_HD constexpr unsigned int size() const noexcept { return Size; }
  MUDA_CG_HD unsigned int thread_rank() const noexcept { return _rank; }
  MUDA_CG_HD unsigned int meta_group_rank() const noexcept { return _meta_rank; }
  MUDA_CG_HD unsigned int meta_group_size() const noexcept { return _meta_size; }
  MUDA_CG_D void sync() const {}

  template <typename T>
  MUDA_CG_D T shfl(T var, int src_lane) const {
    (void)src_lane;
    return var;
  }
  template <typename T>
  MUDA_CG_D T shfl_down(T var, unsigned int delta) const {
    (void)delta;
    return var;
  }
  template <typename T>
  MUDA_CG_D T shfl_up(T var, unsigned int delta) const {
    (void)delta;
    return var;
  }
  template <typename T>
  MUDA_CG_D T shfl_xor(T var, int lane_mask) const {
    (void)lane_mask;
    return var;
  }
  MUDA_CG_D unsigned int ballot(int predicate) const { return predicate ? 1u : 0u; }
  MUDA_CG_D int any(int predicate) const { return predicate ? 1 : 0; }
  MUDA_CG_D int all(int predicate) const { return predicate ? 1 : 0; }
};

MUDA_CG_D thread_block this_thread_block() noexcept { return thread_block{}; }

MUDA_CG_D thread_group tiled_partition(const thread_group& parent, unsigned int tile_size) noexcept {
  const unsigned int s = tile_size > 0u ? tile_size : 1u;
  return thread_group{s, parent._rank % s, parent._rank / s, (parent._size + s - 1u) / s};
}

template <unsigned int Size>
MUDA_CG_D thread_block_tile<Size> tiled_partition(const thread_group& parent) noexcept {
  constexpr unsigned int s = Size > 0u ? Size : 1u;
  return thread_block_tile<Size>{parent._rank % s, parent._rank / s, (parent._size + s - 1u) / s};
}

MUDA_CG_D void sync(const thread_block&) {}

MUDA_CG_D void sync(const thread_group&) {}

template <unsigned int Size>
MUDA_CG_D void sync(const thread_block_tile<Size>&) {}

}  // namespace cooperative_groups

#undef MUDA_CG_HD
#undef MUDA_CG_D

