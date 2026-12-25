/**
 * @file cuda_runtime.mm
 * @brief Implements the CUDA Runtime C API over modular Metal subcomponents.
 */

#include "cuda_runtime.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <unordered_map>

#include "device_manager.hpp"
#include "error_state.hpp"
#include "event_manager.hpp"
#include "launch_engine.hpp"
#include "memory_manager.hpp"
#include "runtime_context.hpp"
#include "stream_manager.hpp"
#include "transfer_manager.hpp"

namespace muda::runtime::cudart {
namespace {

template <typename Fn>
cudaError_t InvokeCAbi(Fn&& fn) noexcept {
  return fn();
}

template <typename Fn>
cudaError_t RunWithInit(Fn&& fn) noexcept {
  return InvokeCAbi([&] {
    auto& ctx = RuntimeContext::Instance();
    const cudaError_t init = ctx.EnsureInitialized();
    return (init != cudaSuccess) ? init : fn(ctx);
  });
}

struct ConstantSymbolEntry {
  void* dev_ptr = nullptr;
  size_t size = 0;
  bool initialized = false;
};

std::mutex& ConstantSymbolMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<const void*, ConstantSymbolEntry>& ConstantSymbolTable() {
  static std::unordered_map<const void*, ConstantSymbolEntry> table;
  return table;
}

cudaError_t EnsureConstantSymbolAllocatedLocked(const void* host_symbol,
                                                ConstantSymbolEntry* entry) {
  if (entry == nullptr || host_symbol == nullptr || entry->size == 0) {
    return cudaErrorInvalidValue;
  }
  if (!entry->initialized) {
    void* ptr = nullptr;
    const cudaError_t alloc_err = cudaMalloc(&ptr, entry->size);
    if (alloc_err != cudaSuccess) {
      return alloc_err;
    }
    const cudaError_t copy_err = cudaMemcpy(ptr, host_symbol, entry->size, cudaMemcpyHostToDevice);
    if (copy_err != cudaSuccess) {
      (void)cudaFree(ptr);
      return copy_err;
    }
    entry->dev_ptr = ptr;
    entry->initialized = true;
  }
  return cudaSuccess;
}

}  // namespace
}  // namespace muda::runtime::cudart

extern "C" {

cudaError_t cudaGetDeviceCount(int* count) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Devices().GetDeviceCount(count);
  });
}

cudaError_t cudaSetDevice(int device) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Devices().SetDevice(device);
  });
}

cudaError_t cudaGetDevice(int* device) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Devices().GetDevice(device); });
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Devices().GetDeviceProperties(prop, device); });
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Devices().GetDeviceAttribute(value, attr, device); });
}

cudaError_t cudaDeviceSynchronize(void) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Streams().SynchronizeDevice(ctx.DefaultQueue()); });
}

cudaError_t cudaDeviceReset(void) {
  return muda::runtime::cudart::InvokeCAbi(
      [&] { return muda::runtime::cudart::RuntimeContext::Instance().Reset(); });
}

cudaError_t cudaRuntimeGetVersion(int* runtimeVersion) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Devices().GetRuntimeVersion(
        runtimeVersion);
  });
}

cudaError_t cudaDriverGetVersion(int* driverVersion) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Devices().GetDriverVersion(
        driverVersion);
  });
}

cudaError_t cudaMalloc(void** devPtr, size_t size) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Memory().Allocate(devPtr, size, cudaMemAttachGlobal, cudaMemoryTypeDevice,
                                 ctx.Device());
  });
}

cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Memory().Allocate(devPtr, size, flags, cudaMemoryTypeManaged, ctx.Device());
  });
}

cudaError_t cudaMallocHost(void** ptr, size_t size) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Memory().AllocateHost(ptr, size, cudaHostAllocDefault, ctx.Device());
  });
}

cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Memory().AllocateHost(pHost, size, flags, ctx.Device()); });
}

cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Memory().AllocatePitch(devPtr, pitch, width, height, ctx.Device());
  });
}

cudaError_t cudaFree(void* devPtr) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    auto& ctx = muda::runtime::cudart::RuntimeContext::Instance();
    return ctx.Memory().Free(devPtr, ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaFreeHost(void* ptr) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    auto& ctx = muda::runtime::cudart::RuntimeContext::Instance();
    return ctx.Memory().FreeHost(ptr, ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Memory().MemGetInfo(free, total, ctx.Device()); });
}

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Memory().PointerGetAttributes(attributes, ptr); });
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().Memcpy(dst, src, count, kind, ctx.Memory(), ctx.Streams(),
                                  ctx.DefaultQueue());
  });
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().MemcpyAsync(dst, src, count, kind, stream, ctx.Memory(), ctx.Streams(),
                                       ctx.DefaultQueue());
  });
}

cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                         size_t height, cudaMemcpyKind kind) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().Memcpy2D(dst, dpitch, src, spitch, width, height, kind, ctx.Memory(),
                                    ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                              size_t width, size_t height, cudaMemcpyKind kind,
                              cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().Memcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream,
                                         ctx.Memory(), ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().Memset(devPtr, value, count, ctx.Memory(), ctx.Streams(),
                                  ctx.DefaultQueue());
  });
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().MemsetAsync(devPtr, value, count, stream, ctx.Memory(), ctx.Streams(),
                                       ctx.DefaultQueue());
  });
}

cudaError_t cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().Memset2D(devPtr, pitch, value, width, height, ctx.Memory(),
                                    ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  return cudaStreamCreateWithFlags(pStream, cudaStreamDefault);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Streams().StreamCreate(pStream, flags, ctx.Device()); });
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Streams().StreamDestroy(stream);
  });
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Streams().StreamSynchronize(stream, ctx.DefaultQueue()); });
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Streams().StreamQuery(stream); });
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Events().StreamWaitEvent(stream, event, flags, ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
  return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  return muda::runtime::cudart::RunWithInit(
      [&](auto& ctx) { return ctx.Events().EventCreate(event, flags, ctx.Device()); });
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    return muda::runtime::cudart::RuntimeContext::Instance().Events().EventDestroy(event);
  });
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Events().EventRecord(event, stream, ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    auto& ctx = muda::runtime::cudart::RuntimeContext::Instance();
    return ctx.Events().EventSynchronize(event, ctx.Streams());
  });
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
  return muda::runtime::cudart::InvokeCAbi(
      [&] { return muda::runtime::cudart::RuntimeContext::Instance().Events().EventQuery(event); });
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return muda::runtime::cudart::InvokeCAbi([&] {
    auto& ctx = muda::runtime::cudart::RuntimeContext::Instance();
    return ctx.Events().EventElapsedTime(ms, start, end, ctx.Streams());
  });
}

cudaError_t mudaRegisterKernelFromFile(const void* hostFunc, const char* metallibPath,
                                       const char* kernelName, const mudaKernelParamDesc* params,
                                       size_t paramCount) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Launcher().RegisterKernelFromFile(hostFunc, metallibPath, kernelName, params,
                                                 paramCount, ctx.Device());
  });
}

cudaError_t mudaRegisterKernelFromData(const void* hostFunc, const void* metallibData,
                                       size_t metallibSize, const char* kernelName,
                                       const mudaKernelParamDesc* params, size_t paramCount) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Launcher().RegisterKernelFromData(hostFunc, metallibData, metallibSize, kernelName,
                                                 params, paramCount, ctx.Device());
  });
}

cudaError_t mudaRegisterKernelFromSource(const void* hostFunc, const char* mslSource,
                                         size_t mslLength, const char* kernelName,
                                         const mudaKernelParamDesc* params, size_t paramCount) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Launcher().RegisterKernelFromSource(hostFunc, mslSource, mslLength, kernelName,
                                                   params, paramCount, ctx.Device());
  });
}

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args,
                             size_t sharedMem, cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Launcher().LaunchKernel(func, gridDim, blockDim, args, sharedMem, stream,
                                       ctx.Memory(), ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* memPool, int device) {
  if (memPool == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  if (device != 0) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidDevice);
  }
  *memPool = reinterpret_cast<cudaMemPool_t>(0x1);
  return cudaSuccess;
}

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t hStream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    if (hStream != nullptr && ctx.Streams().Lookup(hStream) == nullptr) {
      return muda::runtime::cudart::RecordError(cudaErrorInvalidResourceHandle);
    }
    return ctx.Memory().Allocate(devPtr, size, cudaMemAttachGlobal, cudaMemoryTypeDevice,
                                 ctx.Device());
  });
}

cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t hStream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    const cudaError_t sync = ctx.Streams().StreamSynchronize(hStream, ctx.DefaultQueue());
    if (sync != cudaSuccess) {
      return sync;
    }
    return ctx.Memory().Free(devPtr, ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaMemcpyBatchAsync(void* const* dsts, const void* const* srcs, const size_t* sizes,
                                 size_t count,
                                 [[maybe_unused]] const struct cudaMemcpyAttributes* attrs,
                                 [[maybe_unused]] const size_t* attrsIdxs,
                                 [[maybe_unused]] size_t numAttrs, cudaStream_t stream) {
  return muda::runtime::cudart::RunWithInit([&](auto& ctx) {
    return ctx.Transfers().MemcpyBatchAsync(dsts, srcs, sizes, count, stream, ctx.Memory(),
                                            ctx.Streams(), ctx.DefaultQueue());
  });
}

cudaError_t cudaStreamIsCapturing([[maybe_unused]] cudaStream_t stream,
                                  cudaStreamCaptureStatus* pCaptureStatus) {
  if (pCaptureStatus == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  *pCaptureStatus = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks,
                                                          [[maybe_unused]] const void* func,
                                                          int blockSize,
                                                          [[maybe_unused]] size_t dynamicSMemSize) {
  if (numBlocks == nullptr || blockSize <= 0 || blockSize > 1024) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  *numBlocks = (1024 / blockSize > 0) ? (1024 / blockSize) : 1;
  return cudaSuccess;
}

cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize,
                                               [[maybe_unused]] const void* func,
                                               [[maybe_unused]] size_t dynamicSMemSize,
                                               int blockSizeLimit) {
  if (minGridSize == nullptr || blockSize == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  const int chosen = (blockSizeLimit > 0 && blockSizeLimit < 256) ? blockSizeLimit : 256;
  *blockSize = chosen;
  *minGridSize = 8 * (1024 / chosen);
  return cudaSuccess;
}

cudaError_t cudaGetLastError(void) { return muda::runtime::cudart::ConsumeLastError(); }

cudaError_t cudaPeekAtLastError(void) { return muda::runtime::cudart::PeekLastError(); }

const char* cudaGetErrorName(cudaError_t error) { return muda::runtime::cudart::ErrorName(error); }

const char* cudaGetErrorString(cudaError_t error) {
  return muda::runtime::cudart::ErrorString(error);
}

cudaError_t mudaRegisterConstantSymbol(const void* hostSymbol, size_t size) {
  if (hostSymbol == nullptr || size == 0) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
  auto& table = muda::runtime::cudart::ConstantSymbolTable();
  auto it = table.find(hostSymbol);
  if (it == table.end()) {
    table.emplace(hostSymbol, muda::runtime::cudart::ConstantSymbolEntry{nullptr, size, false});
  } else if (it->second.size < size) {
    it->second.size = size;
  }
  return cudaSuccess;
}

void* mudaGetConstantSymbolAddress(const void* hostSymbol) {
  if (hostSymbol == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
  auto& table = muda::runtime::cudart::ConstantSymbolTable();
  auto it = table.find(hostSymbol);
  if (it == table.end()) {
    return nullptr;
  }
  if (muda::runtime::cudart::EnsureConstantSymbolAllocatedLocked(hostSymbol, &it->second) !=
      cudaSuccess) {
    return nullptr;
  }
  return it->second.dev_ptr;
}

cudaError_t mudaMemcpyToSymbolImpl(const void* symbol, const void* src, size_t count, size_t offset,
                                   cudaMemcpyKind kind, cudaStream_t stream) {
  if (symbol == nullptr || src == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  void* dev_base = nullptr;
  {
    std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
    auto& table = muda::runtime::cudart::ConstantSymbolTable();
    auto it = table.find(symbol);
    if (it == table.end()) {
      return muda::runtime::cudart::RecordError(cudaErrorSymbolNotFound);
    }
    if (offset > it->second.size || count > it->second.size - offset) {
      return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
    }
    const cudaError_t err =
        muda::runtime::cudart::EnsureConstantSymbolAllocatedLocked(symbol, &it->second);
    if (err != cudaSuccess) {
      return err;
    }
    dev_base = it->second.dev_ptr;
  }
  auto* dst = static_cast<std::uint8_t*>(dev_base) + offset;
  if (stream != nullptr) {
    return cudaMemcpyAsync(dst, src, count, kind, stream);
  }
  return cudaMemcpy(dst, src, count, kind);
}

cudaError_t mudaMemcpyFromSymbolImpl(void* dst, const void* symbol, size_t count, size_t offset,
                                     cudaMemcpyKind kind, cudaStream_t stream) {
  if (dst == nullptr || symbol == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  void* dev_base = nullptr;
  {
    std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
    auto& table = muda::runtime::cudart::ConstantSymbolTable();
    auto it = table.find(symbol);
    if (it == table.end()) {
      return muda::runtime::cudart::RecordError(cudaErrorSymbolNotFound);
    }
    if (offset > it->second.size || count > it->second.size - offset) {
      return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
    }
    const cudaError_t err =
        muda::runtime::cudart::EnsureConstantSymbolAllocatedLocked(symbol, &it->second);
    if (err != cudaSuccess) {
      return err;
    }
    dev_base = it->second.dev_ptr;
  }
  const auto* src = static_cast<const std::uint8_t*>(dev_base) + offset;
  if (stream != nullptr) {
    return cudaMemcpyAsync(dst, src, count, kind, stream);
  }
  return cudaMemcpy(dst, src, count, kind);
}

cudaError_t mudaGetSymbolAddressImpl(void** devPtr, const void* symbol) {
  if (devPtr == nullptr || symbol == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
  auto& table = muda::runtime::cudart::ConstantSymbolTable();
  auto it = table.find(symbol);
  if (it == table.end()) {
    return muda::runtime::cudart::RecordError(cudaErrorSymbolNotFound);
  }
  const cudaError_t err =
      muda::runtime::cudart::EnsureConstantSymbolAllocatedLocked(symbol, &it->second);
  if (err != cudaSuccess) {
    return err;
  }
  *devPtr = it->second.dev_ptr;
  return cudaSuccess;
}

cudaError_t mudaGetSymbolSizeImpl(size_t* size, const void* symbol) {
  if (size == nullptr || symbol == nullptr) {
    return muda::runtime::cudart::RecordError(cudaErrorInvalidValue);
  }
  std::lock_guard<std::mutex> lock(muda::runtime::cudart::ConstantSymbolMutex());
  auto& table = muda::runtime::cudart::ConstantSymbolTable();
  auto it = table.find(symbol);
  if (it == table.end()) {
    return muda::runtime::cudart::RecordError(cudaErrorSymbolNotFound);
  }
  *size = it->second.size;
  return cudaSuccess;
}

}  // extern "C"
