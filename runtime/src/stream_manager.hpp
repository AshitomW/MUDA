/**
 * @file stream_manager.hpp
 * @brief Manages Metal command queues, execution streams, and batching.
 */

#pragma once

#import <Metal/Metal.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "cuda_runtime.h"
#include "handle_table.hpp"
#include "stream_types.hpp"

namespace muda::runtime::cudart {

class MemoryManager;

class StreamManager {
 public:
  StreamManager() = default;
  ~StreamManager() = default;
  StreamManager(const StreamManager&) = delete;
  StreamManager& operator=(const StreamManager&) = delete;

  cudaError_t StreamCreate(cudaStream_t* out_stream, unsigned int flags,
                           id<MTLDevice> device) noexcept;
  cudaError_t StreamDestroy(cudaStream_t stream_handle) noexcept;
  cudaError_t StreamSynchronize(cudaStream_t stream_handle,
                                id<MTLCommandQueue> default_queue) noexcept;
  cudaError_t StreamQuery(cudaStream_t stream_handle) noexcept;
  cudaError_t SynchronizeDevice(id<MTLCommandQueue> default_queue) noexcept;

  cudaError_t ResolveStreamQueue(cudaStream_t stream_handle, id<MTLCommandQueue> default_queue,
                                 std::shared_ptr<StreamState>* out_stream,
                                 id<MTLCommandQueue>* out_queue) noexcept;

  [[nodiscard]] std::shared_ptr<StreamState> Lookup(cudaStream_t stream_handle) const noexcept;
  [[nodiscard]] std::vector<std::shared_ptr<StreamState>> SnapshotAll() const;
  std::vector<std::shared_ptr<StreamState>> DrainAll();

  void FlushStreamLocked(StreamState* stream) noexcept;
  void FlushDefaultStreamLocked() noexcept;
  void EnsureMetal4OrderedBeforeMetal3Locked(StreamState* stream_state) noexcept;
  void WaitForMetal4EventLocked(StreamState* stream_state, id<MTLSharedEvent> event,
                                std::uint64_t ticket) noexcept;
  bool TryRecordMetal4EventLocked(StreamState* stream_state, id<MTLSharedEvent> event,
                                  std::uint64_t ticket,
                                  std::weak_ptr<EventState> weak_event = {}) noexcept;
  void EndActiveEncodersLocked(StreamState* stream) noexcept;
  cudaError_t EncodeComputeDispatch(id<MTLComputePipelineState> pipeline, MTLSize grid_size,
                                    MTLSize block_size, std::span<const ComputeDispatchArg> args,
                                    std::size_t shared_mem_bytes, id<MTLCommandQueue> target_queue,
                                    StreamState* stream_state) noexcept;
  void CommitStreamCommandBufferLocked(StreamState* stream_state,
                                       id<MTLCommandBuffer> command_buffer) noexcept;
  void CommitStreamCommandBuffer(StreamState* stream, id<MTLCommandBuffer> command_buffer) noexcept;

  [[nodiscard]] bool HasPendingWork() const noexcept {
    return default_pending_commands_.load(std::memory_order_acquire) > 0 ||
           default_active_dispatches_.load(std::memory_order_relaxed) > 0 ||
           active_stream_count_.load(std::memory_order_acquire) > 0;
  }

  void RecordAsyncError(cudaError_t error) noexcept;
  [[nodiscard]] cudaError_t ConsumeAsyncError() noexcept;

  std::mutex& DefaultStreamMutex() noexcept { return default_stream_mutex_; }
  __strong id<MTLCommandBuffer>& DefaultActiveCommandBuffer() noexcept {
    return default_active_command_buffer_;
  }
  __strong id<MTLComputeCommandEncoder>& DefaultActiveEncoder() noexcept {
    return default_active_encoder_;
  }
  __strong id<MTLBlitCommandEncoder>& DefaultActiveBlitEncoder() noexcept {
    return default_active_blit_encoder_;
  }
  __strong id<MTLComputePipelineState>& DefaultActivePipeline() noexcept {
    return default_active_pipeline_;
  }
  std::size_t& DefaultActiveDispatches() noexcept { return default_active_dispatches_count_; }
  EncoderHazardState& DefaultEncoderState() noexcept { return default_encoder_state_; }
  void SetDefaultActiveDispatchesAtomic(std::size_t val) noexcept {
    default_active_dispatches_.store(val, std::memory_order_relaxed);
  }

  void SetMemoryManager(MemoryManager* memory) noexcept { memory_ = memory; }
  void Reset() noexcept;

 private:
  bool EnsureMetal4InitializedLocked(Metal4StreamState* m4, id<MTLDevice> device) noexcept;
  void FlushMetal4Locked(Metal4StreamState* m4, StreamState* stream_state) noexcept;
  void WaitForMetal4Locked(Metal4StreamState* m4) noexcept;
  cudaError_t EncodeMetal4ComputeDispatchLocked(Metal4StreamState* m4, StreamState* stream_state,
                                                id<MTLComputePipelineState> pipeline,
                                                MTLSize grid_size, MTLSize block_size,
                                                std::span<const ComputeDispatchArg> args,
                                                std::size_t shared_mem_bytes,
                                                id<MTLDevice> device) noexcept;

  MemoryManager* memory_ = nullptr;
  HandleTable<StreamState, HandleKind::kStream> streams_;
  std::atomic<std::size_t> active_stream_count_{0};
  std::atomic<std::uint64_t> default_pending_commands_{0};
  std::atomic<std::uint64_t> default_mtl3_pending_commands_{0};
  std::atomic<std::size_t> default_active_dispatches_{0};
  std::atomic<cudaError_t> async_error_{cudaSuccess};
  id<MTLCommandBuffer> default_last_command_buffer_ = nil;
  id<MTLCommandBuffer> default_active_command_buffer_ = nil;
  id<MTLComputeCommandEncoder> default_active_encoder_ = nil;
  id<MTLBlitCommandEncoder> default_active_blit_encoder_ = nil;
  id<MTLComputePipelineState> default_active_pipeline_ = nil;
  std::size_t default_active_dispatches_count_ = 0;
  EncoderHazardState default_encoder_state_{};
  Metal4StreamState default_metal4_{};
  std::mutex default_stream_mutex_;
};

}  // namespace muda::runtime::cudart
