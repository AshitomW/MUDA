/**
 * @file stream_manager.mm
 * @brief Manages Metal command queues, execution streams, and batching.
 */

#include "stream_manager.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <cstdlib>
#include <cstring>
#include <string_view>
#include <utility>

#include "error_state.hpp"
#include "memory_manager.hpp"

namespace muda::runtime::cudart {
namespace {

constexpr std::size_t kMetal4ScalarScratchBytes = 64u * 1024u;

[[nodiscard]] bool IsMetal4DisabledByEnv() noexcept {
  static const bool disabled = []() {
    const char* env = std::getenv("MUDA_DISABLE_METAL4");
    if (env == nullptr || env[0] == '\0') {
      return false;
    }
    const std::string_view sv(env);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "yes";
  }();
  return disabled;
}

[[nodiscard]] constexpr std::size_t AlignUp16(std::size_t value) noexcept {
  const std::size_t rem = value % 16u;
  return rem == 0 ? value : (value + (16u - rem));
}

struct EncoderImpCache {
  std::atomic<const void*> cls{nullptr};
  void (*set_buffer)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger) = nullptr;
  void (*set_buffer_offset)(id, SEL, NSUInteger, NSUInteger) = nullptr;
  void (*set_bytes)(id, SEL, const void*, NSUInteger, NSUInteger) = nullptr;
  void (*dispatch)(id, SEL, MTLSize, MTLSize) = nullptr;
};

EncoderImpCache g_encoder_imps{};
std::mutex g_encoder_imp_mutex;

void EnsureEncoderImps(id<MTLComputeCommandEncoder> enc, EncoderImpCache* out_imps) noexcept {
  Class cls = object_getClass(enc);
  const void* cls_ptr = (__bridge const void*)cls;
  if (g_encoder_imps.cls.load(std::memory_order_acquire) == cls_ptr) {
    out_imps->set_buffer = g_encoder_imps.set_buffer;
    out_imps->set_buffer_offset = g_encoder_imps.set_buffer_offset;
    out_imps->set_bytes = g_encoder_imps.set_bytes;
    out_imps->dispatch = g_encoder_imps.dispatch;
    return;
  }
  std::lock_guard<std::mutex> lock(g_encoder_imp_mutex);
  if (g_encoder_imps.cls.load(std::memory_order_relaxed) != cls_ptr) {
    g_encoder_imps.set_buffer =
        reinterpret_cast<void (*)(id, SEL, id<MTLBuffer>, NSUInteger, NSUInteger)>(
            class_getMethodImplementation(cls, @selector(setBuffer:offset:atIndex:)));
    g_encoder_imps.set_buffer_offset =
        reinterpret_cast<void (*)(id, SEL, NSUInteger, NSUInteger)>(
            class_getMethodImplementation(cls, @selector(setBufferOffset:atIndex:)));
    g_encoder_imps.set_bytes =
        reinterpret_cast<void (*)(id, SEL, const void*, NSUInteger, NSUInteger)>(
            class_getMethodImplementation(cls, @selector(setBytes:length:atIndex:)));
    g_encoder_imps.dispatch =
        reinterpret_cast<void (*)(id, SEL, MTLSize, MTLSize)>(
            class_getMethodImplementation(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:)));
    g_encoder_imps.cls.store(cls_ptr, std::memory_order_release);
  }
  out_imps->set_buffer = g_encoder_imps.set_buffer;
  out_imps->set_buffer_offset = g_encoder_imps.set_buffer_offset;
  out_imps->set_bytes = g_encoder_imps.set_bytes;
  out_imps->dispatch = g_encoder_imps.dispatch;
}

[[nodiscard]] constexpr bool IsValidStreamFlags(unsigned int flags) noexcept {
  return flags == cudaStreamDefault || flags == cudaStreamNonBlocking;
}

}  // namespace

void WaitForQueue(id<MTLCommandQueue> queue, id<MTLCommandBuffer> last_cmd,
                  std::atomic<std::uint64_t>* pending) noexcept {
  if (queue == nil) {
    return;
  }
  if (pending != nullptr && pending->load(std::memory_order_acquire) == 0) {
    return;
  }
  if (last_cmd != nil) {
    [last_cmd waitUntilCompleted];
    return;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    if (command_buffer != nil) {
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
    }
  }
}

cudaError_t StreamManager::StreamCreate(cudaStream_t* out_stream, unsigned int flags,
                                        id<MTLDevice> device) noexcept {
  if (out_stream == nullptr || !IsValidStreamFlags(flags)) {
    return RecordError(cudaErrorInvalidValue);
  }
  if (device == nil) {
    return RecordError(cudaErrorInitializationError);
  }
  @autoreleasepool {
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
      return RecordError(cudaErrorInitializationError);
    }
    if (memory_ != nullptr) {
      memory_->AttachResidencySetToQueue(queue);
    }
    auto state = std::make_shared<StreamState>();
    state->queue = queue;
    state->flags = flags;
    *out_stream = streams_.Insert<cudaStream_t>(std::move(state));
    active_stream_count_.fetch_add(1, std::memory_order_release);
    return cudaSuccess;
  }
}

cudaError_t StreamManager::StreamDestroy(cudaStream_t stream_handle) noexcept {
  if (stream_handle == nullptr) {
    return RecordError(cudaErrorInvalidResourceHandle);
  }
  std::shared_ptr<StreamState> state = streams_.Remove(stream_handle);
  if (state == nullptr) {
    return RecordError(cudaErrorInvalidResourceHandle);
  }
  active_stream_count_.fetch_sub(1, std::memory_order_release);
  @autoreleasepool {
    id<MTLCommandBuffer> s_last = nil;
    {
      std::lock_guard<std::mutex> stream_lock(state->mutex);
      FlushStreamLocked(state.get());
      WaitForMetal4Locked(&state->metal4);
      s_last = state->last_command_buffer;
    }
    WaitForQueue(state->queue, s_last, &state->pending_commands);
  }
  return cudaSuccess;
}

cudaError_t StreamManager::StreamSynchronize(cudaStream_t stream_handle,
                                             id<MTLCommandQueue> default_queue) noexcept {
  if (stream_handle == nullptr) {
    if (default_queue == nil) {
      return RecordError(cudaErrorInitializationError);
    }
    if (active_stream_count_.load(std::memory_order_acquire) == 0) {
      if (default_active_dispatches_.load(std::memory_order_relaxed) == 0 &&
          default_pending_commands_.load(std::memory_order_acquire) == 0) {
        return ConsumeAsyncError();
      }
      @autoreleasepool {
        id<MTLCommandBuffer> def_last = nil;
        {
          std::lock_guard<std::mutex> def_lock(default_stream_mutex_);
          FlushDefaultStreamLocked();
          WaitForMetal4Locked(&default_metal4_);
          def_last = default_last_command_buffer_;
        }
        WaitForQueue(default_queue, def_last, &default_pending_commands_);
        return ConsumeAsyncError();
      }
    }
    return SynchronizeDevice(default_queue);
  }
  std::shared_ptr<StreamState> stream = streams_.Lookup(stream_handle);
  if (stream == nullptr) {
    return RecordError(cudaErrorInvalidResourceHandle);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> s_last = nil;
    {
      std::lock_guard<std::mutex> stream_lock(stream->mutex);
      FlushStreamLocked(stream.get());
      WaitForMetal4Locked(&stream->metal4);
      s_last = stream->last_command_buffer;
    }
    WaitForQueue(stream->queue, s_last, &stream->pending_commands);
    return ConsumeAsyncError();
  }
}

cudaError_t StreamManager::StreamQuery(cudaStream_t stream_handle) noexcept {
  if (stream_handle == nullptr) {
    if (default_active_dispatches_.load(std::memory_order_relaxed) > 0) {
      std::lock_guard<std::mutex> def_lock(default_stream_mutex_);
      FlushDefaultStreamLocked();
    }
    return (default_pending_commands_.load(std::memory_order_acquire) > 0) ? cudaErrorNotReady
                                                                           : cudaSuccess;
  }
  std::shared_ptr<StreamState> stream = streams_.Lookup(stream_handle);
  if (stream == nullptr) {
    return RecordError(cudaErrorInvalidResourceHandle);
  }
  {
    std::lock_guard<std::mutex> stream_lock(stream->mutex);
    FlushStreamLocked(stream.get());
  }
  return (stream->pending_commands.load(std::memory_order_acquire) > 0) ? cudaErrorNotReady
                                                                        : cudaSuccess;
}

cudaError_t StreamManager::SynchronizeDevice(id<MTLCommandQueue> default_queue) noexcept {
  if (default_queue == nil) {
    return RecordError(cudaErrorInitializationError);
  }
  if (!HasPendingWork()) {
    return ConsumeAsyncError();
  }

  id<MTLCommandBuffer> default_last_cmd = nil;
  {
    std::lock_guard<std::mutex> def_lock(default_stream_mutex_);
    FlushDefaultStreamLocked();
    WaitForMetal4Locked(&default_metal4_);
    default_last_cmd = default_last_command_buffer_;
  }

  if (active_stream_count_.load(std::memory_order_acquire) == 0) {
    @autoreleasepool {
      WaitForQueue(default_queue, default_last_cmd, &default_pending_commands_);
      return ConsumeAsyncError();
    }
  }

  std::vector<std::shared_ptr<StreamState>> active_streams = streams_.SnapshotAll();
  for (const std::shared_ptr<StreamState>& stream : active_streams) {
    if (stream != nullptr) {
      std::lock_guard<std::mutex> stream_lock(stream->mutex);
      FlushStreamLocked(stream.get());
    }
  }

  @autoreleasepool {
    WaitForQueue(default_queue, default_last_cmd, &default_pending_commands_);
    for (const std::shared_ptr<StreamState>& stream : active_streams) {
      if (stream != nullptr) {
        id<MTLCommandBuffer> s_last = nil;
        {
          std::lock_guard<std::mutex> s_lock(stream->mutex);
          WaitForMetal4Locked(&stream->metal4);
          s_last = stream->last_command_buffer;
        }
        WaitForQueue(stream->queue, s_last, &stream->pending_commands);
      }
    }
    return ConsumeAsyncError();
  }
}

cudaError_t StreamManager::ResolveStreamQueue(cudaStream_t stream_handle,
                                              id<MTLCommandQueue> default_queue,
                                              std::shared_ptr<StreamState>* out_stream,
                                              id<MTLCommandQueue>* out_queue) noexcept {
  if (out_stream == nullptr || out_queue == nullptr) {
    return RecordError(cudaErrorInvalidValue);
  }
  if (stream_handle != nullptr) {
    std::shared_ptr<StreamState> state = streams_.Lookup(stream_handle);
    if (state == nullptr) {
      return RecordError(cudaErrorInvalidResourceHandle);
    }
    *out_stream = state;
    *out_queue = state->queue;
    return cudaSuccess;
  }
  if (default_queue == nil) {
    return RecordError(cudaErrorInitializationError);
  }
  *out_stream = nullptr;
  *out_queue = default_queue;
  return cudaSuccess;
}

std::shared_ptr<StreamState> StreamManager::Lookup(cudaStream_t stream_handle) const noexcept {
  return streams_.Lookup(stream_handle);
}

std::vector<std::shared_ptr<StreamState>> StreamManager::SnapshotAll() const {
  return streams_.SnapshotAll();
}

std::vector<std::shared_ptr<StreamState>> StreamManager::DrainAll() { return streams_.DrainAll(); }

void StreamManager::CommitStreamCommandBufferLocked(StreamState* stream_state,
                                                    id<MTLCommandBuffer> command_buffer) noexcept {
  std::atomic<cudaError_t>* async_error_ptr = &async_error_;
  std::atomic<std::uint64_t>* pending_counter =
      (stream_state != nullptr) ? &stream_state->pending_commands : &default_pending_commands_;
  std::atomic<std::uint64_t>* mtl3_counter = (stream_state != nullptr)
                                                 ? &stream_state->mtl3_pending_commands
                                                 : &default_mtl3_pending_commands_;
  pending_counter->fetch_add(1, std::memory_order_acq_rel);
  mtl3_counter->fetch_add(1, std::memory_order_acq_rel);

  if (stream_state != nullptr) {
    stream_state->last_command_buffer = command_buffer;
  } else {
    default_last_command_buffer_ = command_buffer;
  }

  [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> completed_buffer) {
    if (completed_buffer.error != nil) {
      cudaError_t expected = cudaSuccess;
      async_error_ptr->compare_exchange_strong(expected, cudaErrorLaunchFailure,
                                               std::memory_order_acq_rel);
    }
    mtl3_counter->fetch_sub(1, std::memory_order_acq_rel);
    pending_counter->fetch_sub(1, std::memory_order_acq_rel);
  }];
  [command_buffer commit];
}

void StreamManager::CommitStreamCommandBuffer(StreamState* stream,
                                              id<MTLCommandBuffer> command_buffer) noexcept {
  if (stream != nullptr) {
    std::lock_guard<std::mutex> stream_lock(stream->mutex);
    CommitStreamCommandBufferLocked(stream, command_buffer);
  } else {
    std::lock_guard<std::mutex> def_lock(default_stream_mutex_);
    CommitStreamCommandBufferLocked(nullptr, command_buffer);
  }
}

void StreamManager::EndActiveEncodersLocked(StreamState* stream) noexcept {
  if (stream != nullptr) {
    if (stream->active_encoder != nil) {
      [stream->active_encoder endEncoding];
      stream->active_encoder = nil;
      stream->active_pipeline = nil;
      stream->encoder_state.Reset();
    }
    if (stream->active_blit_encoder != nil) {
      [stream->active_blit_encoder endEncoding];
      stream->active_blit_encoder = nil;
    }
  } else {
    if (default_active_encoder_ != nil) {
      [default_active_encoder_ endEncoding];
      default_active_encoder_ = nil;
      default_active_pipeline_ = nil;
      default_encoder_state_.Reset();
    }
    if (default_active_blit_encoder_ != nil) {
      [default_active_blit_encoder_ endEncoding];
      default_active_blit_encoder_ = nil;
    }
  }
}

void StreamManager::FlushStreamLocked(StreamState* stream) noexcept {
  if (stream == nullptr) {
    return;
  }
  FlushMetal4Locked(&stream->metal4, stream);
  if (stream->active_command_buffer == nil) {
    return;
  }
  EndActiveEncodersLocked(stream);
  stream->active_dispatches = 0;
  CommitStreamCommandBufferLocked(stream, stream->active_command_buffer);
  stream->active_command_buffer = nil;
}

void StreamManager::FlushDefaultStreamLocked() noexcept {
  FlushMetal4Locked(&default_metal4_, nullptr);
  if (default_active_command_buffer_ == nil) {
    return;
  }
  EndActiveEncodersLocked(nullptr);
  default_active_dispatches_count_ = 0;
  default_active_dispatches_.store(0, std::memory_order_relaxed);
  CommitStreamCommandBufferLocked(nullptr, default_active_command_buffer_);
  default_active_command_buffer_ = nil;
}

bool StreamManager::EnsureMetal4InitializedLocked(Metal4StreamState* m4,
                                                  id<MTLDevice> device) noexcept {
  if (m4 == nullptr || device == nil) {
    return false;
  }
  if (m4->initialized) {
    return m4->available;
  }
  m4->initialized = true;
  m4->available = false;

  if (IsMetal4DisabledByEnv()) {
    return false;
  }
  if (@available(macOS 26.0, *)) {
    if (![device respondsToSelector:@selector(newMTL4CommandQueue)]) {
      return false;
    }
    @autoreleasepool {
      NSError* err = nil;
      id<MTL4CommandQueue> q = [device newMTL4CommandQueue];
      if (q == nil) {
        return false;
      }
      if (memory_ != nullptr) {
        id<MTLResidencySet> res_set = memory_->ResidencySet();
        if (res_set != nil) {
          [q addResidencySet:res_set];
        }
      }
      id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
      MTL4ArgumentTableDescriptor* at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
      at_desc.maxBufferBindCount = static_cast<NSUInteger>(kMaxEncoderBufferSlots);
      id<MTL4ArgumentTable> arg_table = [device newArgumentTableWithDescriptor:at_desc error:&err];
      id<MTLBuffer> scratch = [device newBufferWithLength:kMetal4ScalarScratchBytes
                                                  options:MTLResourceStorageModeShared];
      id<MTLSharedEvent> sync_ev = [device newSharedEvent];
      if (alloc == nil || arg_table == nil || scratch == nil || sync_ev == nil) {
        return false;
      }
      if (memory_ != nullptr) {
        memory_->RegisterBufferResidency(scratch);
      }
      m4->queue = q;
      m4->allocator = alloc;
      m4->arg_table = arg_table;
      m4->scalar_scratch = scratch;
      m4->scalar_offset = 0;
      m4->sync_event = sync_ev;
      m4->completion_sem = dispatch_semaphore_create(0);
      m4->available = true;
      return true;
    }
  }
  return false;
}

void StreamManager::WaitForMetal4Locked(Metal4StreamState* m4) noexcept {
  if (m4 == nullptr || !m4->available || m4->last_committed_ticket == 0) {
    return;
  }
  if (@available(macOS 26.0, *)) {
    while (m4->completed_ticket.load(std::memory_order_acquire) < m4->last_committed_ticket) {
      dispatch_semaphore_wait(m4->completion_sem, DISPATCH_TIME_FOREVER);
    }
    id<MTL4CommandAllocator> alloc = m4->allocator;
    if (alloc != nil) {
      [alloc reset];
    }
    m4->scalar_offset = 0;
  }
}

void StreamManager::EnsureMetal4OrderedBeforeMetal3Locked(StreamState* stream_state) noexcept {
  Metal4StreamState* m4 = (stream_state != nullptr) ? &stream_state->metal4 : &default_metal4_;
  if (m4 == nullptr || !m4->available) {
    return;
  }
  if (m4->active_command_buffer != nil) {
    FlushMetal4Locked(m4, stream_state);
  }
  if (m4->last_committed_ticket > 0 &&
      m4->completed_ticket.load(std::memory_order_acquire) < m4->last_committed_ticket) {
    WaitForMetal4Locked(m4);
  }
}

void StreamManager::WaitForMetal4EventLocked(StreamState* stream_state, id<MTLSharedEvent> event,
                                            std::uint64_t ticket) noexcept {
  Metal4StreamState* m4 = (stream_state != nullptr) ? &stream_state->metal4 : &default_metal4_;
  if (m4 == nullptr || !m4->available || event == nil) {
    return;
  }
  if (@available(macOS 26.0, *)) {
    if (m4->active_command_buffer != nil) {
      FlushMetal4Locked(m4, stream_state);
    }
    id<MTL4CommandQueue> q = m4->queue;
    [q waitForEvent:event value:ticket];
  }
}

void StreamManager::FlushMetal4Locked(Metal4StreamState* m4, StreamState* stream_state) noexcept {
  if (m4 == nullptr || !m4->available || m4->active_command_buffer == nil) {
    return;
  }
  (void)TryRecordMetal4EventLocked(stream_state, nil, 0, {});
}

bool StreamManager::TryRecordMetal4EventLocked(StreamState* stream_state, id<MTLSharedEvent> event,
                                               std::uint64_t event_ticket,
                                               std::weak_ptr<EventState> weak_event) noexcept {
  Metal4StreamState* m4 = (stream_state != nullptr) ? &stream_state->metal4 : &default_metal4_;
  if (m4 == nullptr || !m4->available) {
    return false;
  }
  const bool has_in_flight =
      (m4->last_committed_ticket > 0 &&
       m4->completed_ticket.load(std::memory_order_acquire) < m4->last_committed_ticket);
  if (m4->active_command_buffer == nil) {
    // Handle recently auto-flushed Metal 4 work so EventRecord does not signal early on Metal 3.
    if (event != nil && has_in_flight) {
      if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = m4->queue;
        [q signalEvent:event value:event_ticket];
        return true;
      }
    }
    return false;
  }
  if (@available(macOS 26.0, *)) {
    id<MTL4ComputeCommandEncoder> enc = m4->active_encoder;
    if (enc != nil) {
      [enc endEncoding];
      m4->active_encoder = nil;
      m4->active_pipeline = nil;
      m4->encoder_state.Reset();
    }
    id<MTL4CommandBuffer> cb = m4->active_command_buffer;
    [cb endCommandBuffer];
    m4->active_command_buffer = nil;
    m4->active_dispatches = 0;
    if (stream_state == nullptr) {
      default_active_dispatches_.store(0, std::memory_order_relaxed);
    }

    const std::uint64_t ticket = m4->next_ticket++;
    m4->last_committed_ticket = ticket;

    std::atomic<cudaError_t>* async_error_ptr = &async_error_;
    std::atomic<std::uint64_t>* pending_counter =
        (stream_state != nullptr) ? &stream_state->pending_commands : &default_pending_commands_;
    std::atomic<std::uint64_t>* completed_ptr = &m4->completed_ticket;
    dispatch_semaphore_t sem = m4->completion_sem;
    pending_counter->fetch_add(1, std::memory_order_acq_rel);

    dispatch_semaphore_t event_sem = nil;
    if (auto pre_event = weak_event.lock()) {
      pre_event->metal4_pending.store(true, std::memory_order_release);
      event_sem = pre_event->metal4_done_sem;
    }

    MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
      if (feedback.error != nil) {
        cudaError_t expected = cudaSuccess;
        async_error_ptr->compare_exchange_strong(expected, cudaErrorLaunchFailure,
                                                 std::memory_order_acq_rel);
      }
      if (auto locked_event = weak_event.lock()) {
        const double gpu_end = feedback.GPUEndTime;
        const double stamp = (gpu_end > 0.0)
                                 ? gpu_end
                                 : static_cast<double>([[NSProcessInfo processInfo] systemUptime]);
        locked_event->completion_timestamp_seconds.store(stamp, std::memory_order_release);
        locked_event->metal4_pending.store(false, std::memory_order_release);
      }
      if (event_sem != nil) {
        dispatch_semaphore_signal(event_sem);
      }
      std::uint64_t prev = completed_ptr->load(std::memory_order_relaxed);
      while (prev < ticket &&
             !completed_ptr->compare_exchange_weak(prev, ticket, std::memory_order_release,
                                                   std::memory_order_relaxed)) {
      }
      pending_counter->fetch_sub(1, std::memory_order_acq_rel);
      if (sem != nil) {
        dispatch_semaphore_signal(sem);
      }
    }];

    id<MTL4CommandQueue> q = m4->queue;
    id<MTL4CommandBuffer> cbs[1] = {cb};
    [q commit:cbs count:1 options:opts];
    if (m4->sync_event != nil) {
      [q signalEvent:m4->sync_event value:ticket];
    }
    if (event != nil) {
      [q signalEvent:event value:event_ticket];
    }
    return true;
  }
  return false;
}

cudaError_t StreamManager::EncodeMetal4ComputeDispatchLocked(
    Metal4StreamState* m4, StreamState* stream_state, id<MTLComputePipelineState> pipeline,
    MTLSize grid_size, MTLSize block_size, std::span<const ComputeDispatchArg> args,
    std::size_t shared_mem_bytes, id<MTLDevice> device) noexcept {
  if (@available(macOS 26.0, *)) {
    // Calculate scalar bytes required and rotate/flush scratch safely if full.
    std::size_t scalar_bytes_needed = 0;
    for (const ComputeDispatchArg& arg : args) {
      if (!arg.is_buffer) {
        scalar_bytes_needed += AlignUp16(arg.size);
      }
    }
    if (scalar_bytes_needed > kMetal4ScalarScratchBytes) {
      FlushMetal4Locked(m4, stream_state);
      WaitForMetal4Locked(m4);
      return cudaErrorUnsupportedLimit;
    }
    if (m4->scalar_offset + scalar_bytes_needed > kMetal4ScalarScratchBytes) {
      FlushMetal4Locked(m4, stream_state);
      WaitForMetal4Locked(m4);
    }

    if (m4->active_command_buffer == nil) {
      // Ensure previous commit finished before reusing the single command allocator.
      if (m4->last_committed_ticket > 0 &&
          m4->completed_ticket.load(std::memory_order_acquire) < m4->last_committed_ticket) {
        WaitForMetal4Locked(m4);
      } else if (m4->last_committed_ticket > 0) {
        id<MTL4CommandAllocator> alloc = m4->allocator;
        [alloc reset];
        m4->scalar_offset = 0;
      }
      id<MTL4CommandBuffer> cb = [device newCommandBuffer];
      if (cb == nil) {
        return RecordError(cudaErrorLaunchFailure);
      }
      id<MTL4CommandAllocator> alloc = m4->allocator;
      [cb beginCommandBufferWithAllocator:alloc];
      m4->active_command_buffer = cb;
      m4->active_dispatches = 0;
    }

    id<MTL4CommandBuffer> cb = m4->active_command_buffer;
    id<MTL4ComputeCommandEncoder> enc = m4->active_encoder;
    if (enc == nil) {
      enc = [cb computeCommandEncoder];
      if (enc == nil) {
        m4->active_command_buffer = nil;
        return RecordError(cudaErrorLaunchFailure);
      }
      m4->active_encoder = enc;
      m4->active_pipeline = nil;
      m4->encoder_state.Reset();
    }

    const bool pipeline_changed = (m4->active_pipeline != nil && m4->active_pipeline != pipeline);
    (void)pipeline_changed;
    if (m4->active_pipeline != pipeline) {
      [enc setComputePipelineState:pipeline];
      m4->active_pipeline = pipeline;
    }

    if (m4->active_dispatches > 0 && m4->encoder_state.dirty_count > 0) {
      // Metal 4 compute encoders dispatch concurrently by default, so any reused buffer
      // (even same pipeline/slot/offset) must be fenced with a dispatch barrier.
      bool needs_barrier = false;
      for (std::size_t idx = 0; idx < args.size(); ++idx) {
        const ComputeDispatchArg& arg = args[idx];
        if (arg.is_buffer) {
          const void* buf_ptr = (__bridge const void*)arg.buffer;
          if (m4->encoder_state.HasHazard(buf_ptr, arg.offset, idx, /*pipeline_changed=*/true)) {
            needs_barrier = true;
            break;
          }
        }
      }
      if (needs_barrier) {
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        m4->encoder_state.ClearHazards();
      }
    }

    id<MTL4ArgumentTable> arg_table = m4->arg_table;
    std::byte* scratch_base = static_cast<std::byte*>(m4->scalar_scratch.contents);
    const MTLGPUAddress scratch_gpu_base = m4->scalar_scratch.gpuAddress;

    for (std::size_t idx = 0; idx < args.size(); ++idx) {
      const ComputeDispatchArg& arg = args[idx];
      if (arg.is_buffer) {
        const void* buf_ptr = (__bridge const void*)arg.buffer;
        if (idx < kMaxEncoderBufferSlots) {
          BoundBufferSlot& slot = m4->encoder_state.slots[idx];
          if (!slot.valid || slot.buffer_ptr != buf_ptr || slot.offset != arg.offset) {
            [arg_table setAddress:(arg.buffer.gpuAddress + arg.offset) atIndex:idx];
            slot.buffer_ptr = buf_ptr;
            slot.offset = arg.offset;
            slot.valid = true;
          }
        } else {
          [arg_table setAddress:(arg.buffer.gpuAddress + arg.offset) atIndex:idx];
        }
        m4->encoder_state.MarkDirty(buf_ptr, arg.offset, idx);
      } else {
        const std::size_t aligned_sz = AlignUp16(arg.size);
        if (m4->scalar_offset + aligned_sz > kMetal4ScalarScratchBytes) {
          return RecordError(cudaErrorInvalidConfiguration);
        }
        std::memcpy(scratch_base + m4->scalar_offset, arg.bytes, arg.size);
        [arg_table setAddress:(scratch_gpu_base + m4->scalar_offset) atIndex:idx];
        m4->scalar_offset += aligned_sz;
        if (idx < kMaxEncoderBufferSlots) {
          m4->encoder_state.slots[idx].valid = false;
        }
      }
    }

    [enc setArgumentTable:arg_table];
    if (shared_mem_bytes > 0) {
      [enc setThreadgroupMemoryLength:AlignUp16(shared_mem_bytes) atIndex:0];
    }
    [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:block_size];
    m4->active_dispatches++;
    if (stream_state == nullptr) {
      default_active_dispatches_.store(m4->active_dispatches, std::memory_order_relaxed);
    }

    if (m4->active_dispatches >= kMaxBatchDispatches) {
      FlushMetal4Locked(m4, stream_state);
    }
    return cudaSuccess;
  }
  return RecordError(cudaErrorNotSupported);
}

cudaError_t StreamManager::EncodeComputeDispatch(
    id<MTLComputePipelineState> pipeline, MTLSize grid_size, MTLSize block_size,
    std::span<const ComputeDispatchArg> args, std::size_t shared_mem_bytes,
    id<MTLCommandQueue> target_queue, StreamState* stream_state) noexcept {
  if (pipeline == nil || target_queue == nil) {
    return RecordError(cudaErrorInvalidConfiguration);
  }

  std::unique_lock<std::mutex> lock =
      (stream_state != nullptr) ? std::unique_lock<std::mutex>(stream_state->mutex)
                                : std::unique_lock<std::mutex>(default_stream_mutex_);

  __strong id<MTLCommandBuffer>& active_cmd =
      (stream_state != nullptr) ? stream_state->active_command_buffer : default_active_command_buffer_;
  __strong id<MTLComputeCommandEncoder>& active_enc =
      (stream_state != nullptr) ? stream_state->active_encoder : default_active_encoder_;
  __strong id<MTLBlitCommandEncoder>& active_blit =
      (stream_state != nullptr) ? stream_state->active_blit_encoder : default_active_blit_encoder_;
  __strong id<MTLComputePipelineState>& active_pipe =
      (stream_state != nullptr) ? stream_state->active_pipeline : default_active_pipeline_;
  std::size_t& active_disp =
      (stream_state != nullptr) ? stream_state->active_dispatches : default_active_dispatches_count_;
  EncoderHazardState& enc_state =
      (stream_state != nullptr) ? stream_state->encoder_state : default_encoder_state_;

  Metal4StreamState& m4 = (stream_state != nullptr) ? stream_state->metal4 : default_metal4_;
  std::atomic<std::uint64_t>& mtl3_pending =
      (stream_state != nullptr) ? stream_state->mtl3_pending_commands
                                : default_mtl3_pending_commands_;
  id<MTLCommandBuffer> mtl3_last = (stream_state != nullptr) ? stream_state->last_command_buffer
                                                             : default_last_command_buffer_;

  if (active_cmd == nil && active_blit == nil &&
      EnsureMetal4InitializedLocked(&m4, target_queue.device)) {
    // Ensure any prior in-flight Metal 3 work (MPS/blit) finishes before starting Metal 4.
    if (mtl3_pending.load(std::memory_order_acquire) > 0) {
      WaitForQueue(target_queue, mtl3_last, &mtl3_pending);
    }
    const cudaError_t m4_err = EncodeMetal4ComputeDispatchLocked(
        &m4, stream_state, pipeline, grid_size, block_size, args, shared_mem_bytes,
        target_queue.device);
    if (m4_err != cudaErrorUnsupportedLimit) {
      return m4_err;
    }
    // Single dispatch scalar args exceeded 64 KiB Metal 4 scratch; fall through to Metal 3.
  }

  // If Metal 4 had uncommitted or in-flight work before switching to Metal 3, synchronize.
  EnsureMetal4OrderedBeforeMetal3Locked(stream_state);

  if (active_blit != nil) {
    [active_blit endEncoding];
    active_blit = nil;
  }

  if (active_cmd == nil) {
    active_cmd = [target_queue commandBufferWithUnretainedReferences];
    if (active_cmd == nil) {
      return RecordError(cudaErrorLaunchFailure);
    }
    active_disp = 0;
  }

  if (active_enc == nil) {
    active_enc = [active_cmd computeCommandEncoder];
    if (active_enc == nil) {
      active_cmd = nil;
      return RecordError(cudaErrorLaunchFailure);
    }
    active_pipe = nil;
    enc_state.Reset();
  }

  const bool pipeline_changed = (active_pipe != nil && active_pipe != pipeline);
  if (active_pipe != pipeline) {
    [active_enc setComputePipelineState:pipeline];
    active_pipe = pipeline;
  }

  if (active_disp > 0 && enc_state.dirty_count > 0) {
    bool needs_barrier = false;
    for (std::size_t idx = 0; idx < args.size(); ++idx) {
      const ComputeDispatchArg& arg = args[idx];
      if (arg.is_buffer) {
        const void* buf_ptr = (__bridge const void*)arg.buffer;
        if (enc_state.HasHazard(buf_ptr, arg.offset, idx, pipeline_changed)) {
          needs_barrier = true;
          break;
        }
      }
    }
    if (needs_barrier) {
      [active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      enc_state.ClearHazards();
    }
  }

  EncoderImpCache imps;
  EnsureEncoderImps(active_enc, &imps);

  for (std::size_t idx = 0; idx < args.size(); ++idx) {
    const ComputeDispatchArg& arg = args[idx];
    if (arg.is_buffer) {
      const void* buf_ptr = (__bridge const void*)arg.buffer;
      if (idx < kMaxEncoderBufferSlots) {
        BoundBufferSlot& slot = enc_state.slots[idx];
        if (slot.valid && slot.buffer_ptr == buf_ptr) {
          if (slot.offset != arg.offset) {
            imps.set_buffer_offset(active_enc, @selector(setBufferOffset:atIndex:), arg.offset, idx);
            slot.offset = arg.offset;
          }
        } else {
          imps.set_buffer(active_enc, @selector(setBuffer:offset:atIndex:), arg.buffer, arg.offset,
                          idx);
          slot.buffer_ptr = buf_ptr;
          slot.offset = arg.offset;
          slot.valid = true;
        }
      } else {
        imps.set_buffer(active_enc, @selector(setBuffer:offset:atIndex:), arg.buffer, arg.offset,
                        idx);
      }
      enc_state.MarkDirty(buf_ptr, arg.offset, idx);
    } else {
      imps.set_bytes(active_enc, @selector(setBytes:length:atIndex:), arg.bytes, arg.size, idx);
      if (idx < kMaxEncoderBufferSlots) {
        enc_state.slots[idx].valid = false;
      }
    }
  }

  if (shared_mem_bytes > 0) {
    [active_enc setThreadgroupMemoryLength:AlignUp16(shared_mem_bytes) atIndex:0];
  }

  imps.dispatch(active_enc, @selector(dispatchThreadgroups:threadsPerThreadgroup:), grid_size,
                block_size);
  active_disp++;
  if (stream_state == nullptr) {
    default_active_dispatches_.store(active_disp, std::memory_order_relaxed);
  }

  if (active_disp >= kMaxBatchDispatches) {
    if (stream_state != nullptr) {
      FlushStreamLocked(stream_state);
    } else {
      FlushDefaultStreamLocked();
    }
  }
  return cudaSuccess;
}

void StreamManager::RecordAsyncError(cudaError_t error) noexcept {
  cudaError_t expected = cudaSuccess;
  async_error_.compare_exchange_strong(expected, error, std::memory_order_acq_rel);
}

cudaError_t StreamManager::ConsumeAsyncError() noexcept {
  const cudaError_t prior = async_error_.exchange(cudaSuccess, std::memory_order_acq_rel);
  if (prior != cudaSuccess) {
    return RecordError(prior);
  }
  return cudaSuccess;
}

void StreamManager::Reset() noexcept {
  std::vector<std::shared_ptr<StreamState>> old_streams = streams_.DrainAll();
  active_stream_count_.store(0, std::memory_order_release);
  {
    std::lock_guard<std::mutex> def_lock(default_stream_mutex_);
    FlushDefaultStreamLocked();
    WaitForMetal4Locked(&default_metal4_);
    default_metal4_.Reset();
  }
  for (const std::shared_ptr<StreamState>& stream : old_streams) {
    if (stream != nullptr) {
      std::lock_guard<std::mutex> stream_lock(stream->mutex);
      FlushStreamLocked(stream.get());
      WaitForMetal4Locked(&stream->metal4);
    }
  }
  for (const std::shared_ptr<StreamState>& stream : old_streams) {
    if (stream != nullptr) {
      WaitForQueue(stream->queue);
    }
  }
  async_error_.store(cudaSuccess, std::memory_order_release);
}

}  // namespace muda::runtime::cudart
