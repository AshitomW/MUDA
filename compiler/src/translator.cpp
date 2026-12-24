/**
 * @file translator.cpp
 * @brief Implements CUDA-to-MMIR extraction and MSL translation orchestration.
 *
 * Routes CUDA-C++ compilation through the Clang LibTooling frontend by default.
 * The legacy manual scanner/rewriter is deprecated and disabled unless built with
 * -DMUDA_ENABLE_LEGACY_COMPILER=ON.
 */

#include "muda/compiler/translator.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "muda/compiler/host_rewriter.hpp"
#include "muda/compiler/mmir.hpp"
#include "type_table.hpp"

#if MUDA_USE_CLANG_FRONTEND
#include "clang_frontend/clang_device_extractor.hpp"
#include "clang_frontend/clang_host_rewriter.hpp"
#endif

#if MUDA_ENABLE_LEGACY_COMPILER
#include "ast_extractor.hpp"
#endif

namespace muda::compiler {
namespace {

TranslationResult Failure(DiagnosticCode code) {
  TranslationResult result;
  result.code = code;
  return result;
}

#if MUDA_ENABLE_LEGACY_COMPILER
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

DiagnosticCode PopulateDeviceFunctionLegacy(const RawFunctionSlice& slice,
                                            mmir::DeviceFunction& dev_fn, Fp64Policy fp64_policy) {
  dev_fn.name = slice.name;
  if (slice.return_type == "void") {
    dev_fn.returns_void = true;
  } else {
    const std::optional<DataType> ret_type = ResolveCudaType(slice.return_type);
    if (!ret_type.has_value()) {
      return DiagnosticCode::kUnsupportedParameterType;
    }
    if (ret_type->scalar == ScalarType::kFloat64 && fp64_policy == Fp64Policy::kOff) {
      return DiagnosticCode::kNativeFp64Unsupported;
    }
    dev_fn.return_type = *ret_type;
  }

  const DiagnosticCode param_status =
      ParseParameterList(slice.parameter_list, &dev_fn.parameters, fp64_policy);
  if (param_status != DiagnosticCode::kOk) {
    return param_status;
  }

  return ExtractSharedMemoryAndLowerBody(slice.body, nullptr, &dev_fn.lowered_body,
                                         dev_fn.parameters, fp64_policy);
}

DiagnosticCode PopulateKernelFunctionLegacy(const RawFunctionSlice& slice,
                                            mmir::KernelFunction& kernel_fn,
                                            Fp64Policy fp64_policy) {
  kernel_fn.name = slice.name;
  kernel_fn.msl_name = slice.name;

  const DiagnosticCode param_status =
      ParseParameterList(slice.parameter_list, &kernel_fn.parameters, fp64_policy);
  if (param_status != DiagnosticCode::kOk) {
    return param_status;
  }

  return ExtractSharedMemoryAndLowerBody(slice.body, &kernel_fn.shared_allocations,
                                         &kernel_fn.lowered_body, kernel_fn.parameters,
                                         fp64_policy);
}

TranslationResult TranslateCudaToMslLegacyImpl(std::string_view source,
                                               const TranslationOptions& options) {
  std::vector<RawFunctionSlice> slices;
  const DiagnosticCode extract_status = ExtractFunctionsFromSource(source, &slices);
  if (extract_status != DiagnosticCode::kOk) {
    return Failure(extract_status);
  }

  mmir::Module module;
  module.fp64_policy = options.fp64_policy;
  ExtractIncludes(source, &module.includes);
  for (const RawFunctionSlice& slice : slices) {
    if (slice.kind == QualifierKind::kDevice) {
      mmir::DeviceFunction dev_fn;
      const DiagnosticCode status =
          PopulateDeviceFunctionLegacy(slice, dev_fn, options.fp64_policy);
      if (status != DiagnosticCode::kOk) {
        return Failure(status);
      }
      module.device_functions.push_back(std::move(dev_fn));
    } else {
      mmir::KernelFunction kernel_fn;
      const DiagnosticCode status =
          PopulateKernelFunctionLegacy(slice, kernel_fn, options.fp64_policy);
      if (status != DiagnosticCode::kOk) {
        return Failure(status);
      }
      module.kernels.push_back(std::move(kernel_fn));
    }
  }

  const DiagnosticCode verify_status = mmir::VerifyModule(module);
  if (verify_status != DiagnosticCode::kOk) {
    return Failure(verify_status);
  }

  TranslationResult result;
  result.code = DiagnosticCode::kOk;
  result.msl = mmir::EmitMslModule(module);

  result.kernels.reserve(module.kernels.size());
  for (const mmir::KernelFunction& kernel_fn : module.kernels) {
    TranslatedKernel tk;
    tk.name = kernel_fn.name;
    tk.msl_name = kernel_fn.msl_name;
    tk.parameters = kernel_fn.parameters;
    tk.uses_dynamic_shared_memory = kernel_fn.uses_dynamic_shared_memory();
    tk.msl = mmir::EmitMslKernel(module, kernel_fn);
    result.kernels.push_back(std::move(tk));
  }

  result.kernel = result.kernels.front();
  result.kernel.msl = result.msl;
  return result;
}

#pragma clang diagnostic pop
#endif

}  // namespace

TranslationResult TranslateCudaToMsl(std::string_view source, const TranslationOptions& options) {
  if (options.frontend == CompilerFrontend::kLegacy) {
#if MUDA_ENABLE_LEGACY_COMPILER
    return TranslateCudaToMslLegacyImpl(source, options);
#else
    return Failure(DiagnosticCode::kLegacyCompilerDisabled);
#endif
  }

#if MUDA_USE_CLANG_FRONTEND
  return clang_frontend::TranslateCudaToMslWithClang(source, options);
#elif MUDA_ENABLE_LEGACY_COMPILER
  return TranslateCudaToMslLegacyImpl(source, options);
#else
  return Failure(DiagnosticCode::kLegacyCompilerDisabled);
#endif
}

HostRewriteResult RewriteHostCudaToCpp(std::string_view cuda_source,
                                       std::span<const TranslatedKernel> kernels,
                                       std::span<const std::uint8_t> metallib_bytes,
                                       std::string_view msl_source, CompilerFrontend frontend,
                                       const TranslationOptions& options) {
  if (frontend == CompilerFrontend::kLegacy) {
#if MUDA_ENABLE_LEGACY_COMPILER
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return RewriteHostCudaToCppLegacy(cuda_source, kernels, metallib_bytes, msl_source);
#pragma clang diagnostic pop
#else
    return {DiagnosticCode::kLegacyCompilerDisabled, {}};
#endif
  }

#if MUDA_USE_CLANG_FRONTEND
  return clang_frontend::RewriteHostCudaToCppWithClang(cuda_source, kernels, metallib_bytes,
                                                       msl_source, options);
#elif MUDA_ENABLE_LEGACY_COMPILER
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  return RewriteHostCudaToCppLegacy(cuda_source, kernels, metallib_bytes, msl_source);
#pragma clang diagnostic pop
#else
  return {DiagnosticCode::kLegacyCompilerDisabled, {}};
#endif
}

#if !MUDA_ENABLE_LEGACY_COMPILER
HostRewriteResult RewriteHostCudaToCppLegacy(std::string_view /*cuda_source*/,
                                             std::span<const TranslatedKernel> /*kernels*/,
                                             std::span<const std::uint8_t> /*metallib_bytes*/,
                                             std::string_view /*msl_source*/) {
  return {DiagnosticCode::kLegacyCompilerDisabled, {}};
}
#endif

}  // namespace muda::compiler
