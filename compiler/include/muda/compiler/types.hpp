/**
 * @file types.hpp
 * @brief CUDA-to-MSL data types, address spaces, and diagnostic codes.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace muda::compiler {

/**
 * @brief Scalar element types supported by the compiler.
 */
enum class ScalarType : std::uint8_t {
  kBool,
  kInt8,
  kUInt8,
  kInt16,
  kUInt16,
  kInt32,
  kUInt32,
  kInt64,
  kUInt64,
  kFloat16,
  kFloat32,
  kFloat64,
};

/**
 * @brief Policy governing 64-bit floating point (double precision) operations.
 */
enum class Fp64Policy : std::uint8_t {
  kOff,
  kFast48,
  kIeee64,
};

[[nodiscard]] constexpr std::string_view Fp64PolicyName(Fp64Policy policy) noexcept {
  switch (policy) {
    case Fp64Policy::kOff:
      return "off";
    case Fp64Policy::kFast48:
      return "fast48";
    case Fp64Policy::kIeee64:
      return "ieee64";
  }
  return "off";
}

[[nodiscard]] inline Fp64Policy ParseFp64Policy(std::string_view name) noexcept {
  if (name == "fast48") {
    return Fp64Policy::kFast48;
  }
  if (name == "ieee64") {
    return Fp64Policy::kIeee64;
  }
  return Fp64Policy::kOff;
}

/**
 * @brief Vector lane counts supported by CUDA and MSL vector types.
 */
enum class VectorWidth : std::uint8_t {
  k1 = 1,
  k2 = 2,
  k3 = 3,
  k4 = 4,
};

/**
 * @brief Concrete scalar or vector data type.
 */
struct DataType {
  ScalarType scalar = ScalarType::kFloat32;
  VectorWidth width = VectorWidth::k1;

  constexpr bool operator==(const DataType&) const noexcept = default;
};

/**
 * @brief Memory address spaces in Metal Shading Language.
 */
enum class AddressSpace : std::uint8_t {
  kDevice,
  kConstant,
  kThreadgroup,
  kThread,
};

/**
 * @brief Memory access mutability qualifier.
 */
enum class AccessQualifier : std::uint8_t {
  kReadWrite,
  kReadOnly,
};

/**
 * @brief Kernel parameter binding category.
 */
enum class ParameterBindingKind : std::uint8_t {
  kBufferPointer,
  kConstantValue,
};

/**
 * @brief Target artifact format for a compilation invocation.
 */
enum class OutputKind : std::uint8_t {
  kAuto,
  kMetallib,
  kMslSource,
  kObject,
  kSharedLibrary,
  kExecutable,
};

/**
 * @brief Intermediate file retention policy during compilation.
 */
enum class IntermediatePolicy : std::uint8_t {
  kRemove,
  kKeep,
};

/**
 * @brief Optimization level passed to the device and host compilers.
 */
enum class OptimizationLevel : std::uint8_t {
  kO0,
  kO1,
  kO2,
  kO3,
  kFast,
};

[[nodiscard]] constexpr std::string_view OptimizationLevelFlag(OptimizationLevel level) noexcept {
  switch (level) {
    case OptimizationLevel::kO0:
      return "-O0";
    case OptimizationLevel::kO1:
      return "-O1";
    case OptimizationLevel::kO2:
      return "-O2";
    case OptimizationLevel::kO3:
      return "-O3";
    case OptimizationLevel::kFast:
      return "-Ofast";
  }
}

/**
 * @brief Metal Shading Language standard version.
 */
enum class MetalStandard : std::uint8_t {
  kMetal24,
  kMetal30,
  kMetal31,
  kMetal32,
  kMetal40,
};

[[nodiscard]] constexpr std::string_view MetalStandardFlag(MetalStandard std_ver) noexcept {
  switch (std_ver) {
    case MetalStandard::kMetal24:
      return "-std=metal2.4";
    case MetalStandard::kMetal30:
      return "-std=metal3.0";
    case MetalStandard::kMetal31:
      return "-std=metal3.1";
    case MetalStandard::kMetal32:
      return "-std=metal3.2";
    case MetalStandard::kMetal40:
      return "-std=metal4.0";
  }
}

/**
 * @brief CUDA-C++ compiler frontend selection.
 */
enum class CompilerFrontend : std::uint8_t {
  kClang,
  kLegacy,
};

[[nodiscard]] constexpr std::string_view CompilerFrontendName(CompilerFrontend frontend) noexcept {
  switch (frontend) {
    case CompilerFrontend::kClang:
      return "clang-20";
    case CompilerFrontend::kLegacy:
      return "legacy";
  }
  return "clang-20";
}

/**
 * @brief Stable compiler and driver diagnostic codes (ALY-C* / ALY-I* / ALY-M* / ALY-T*).
 */
enum class DiagnosticCode : std::uint8_t {
  kOk = 0,
  kMissingGlobalKernel,
  kMultipleKernelsUnsupported,
  kMalformedKernelDeclaration,
  kUnterminatedParameterList,
  kMissingKernelName,
  kNonVoidKernelReturn,
  kMissingKernelBody,
  kUnterminatedKernelBody,
  kUnsupportedConstruct,
  kEmptyKernelParameter,
  kMissingParameterName,
  kUnsupportedParameterType,
  kRecursionUnsupported,
  kFunctionPointerUnsupported,
  kDynamicParallelismUnsupported,
  kInvalidSharedMemoryDeclaration,
  kMalformedLaunchConfiguration,
  kNoInputFile,
  kToolchainNotFound,
  kCannotOpenInput,
  kCannotCreateOutputDir,
  kCannotWriteMetalSource,
  kMetalCompilationFailed,
  kMetallibLinkFailed,
  kHostCompilationFailed,
  kHostLinkFailed,
  kNativeFp64Unsupported,
  kLegacyCompilerDisabled,
};

[[nodiscard]] constexpr std::size_t ScalarByteSize(ScalarType scalar) noexcept {
  switch (scalar) {
    case ScalarType::kBool:
    case ScalarType::kInt8:
    case ScalarType::kUInt8:
      return 1;
    case ScalarType::kInt16:
    case ScalarType::kUInt16:
    case ScalarType::kFloat16:
      return 2;
    case ScalarType::kInt32:
    case ScalarType::kUInt32:
    case ScalarType::kFloat32:
      return 4;
    case ScalarType::kInt64:
    case ScalarType::kUInt64:
    case ScalarType::kFloat64:
      return 8;
  }
  return 0;
}

[[nodiscard]] constexpr std::size_t ByteSize(DataType type) noexcept {
  return ScalarByteSize(type.scalar) * static_cast<std::size_t>(type.width);
}

[[nodiscard]] constexpr std::string_view SelectVectorSpelling(VectorWidth width,
                                                              std::string_view w1,
                                                              std::string_view w2,
                                                              std::string_view w3,
                                                              std::string_view w4) noexcept {
  switch (width) {
    case VectorWidth::k1:
      return w1;
    case VectorWidth::k2:
      return w2;
    case VectorWidth::k3:
      return w3;
    case VectorWidth::k4:
      return w4;
  }
  return "";
}

[[nodiscard]] constexpr std::string_view MslTypeName(DataType type) noexcept {
  switch (type.scalar) {
    case ScalarType::kBool:
      return type.width == VectorWidth::k1 ? "bool" : "";
    case ScalarType::kInt8:
      return SelectVectorSpelling(type.width, "char", "char2", "char3", "char4");
    case ScalarType::kUInt8:
      return SelectVectorSpelling(type.width, "uchar", "uchar2", "uchar3", "uchar4");
    case ScalarType::kInt16:
      return SelectVectorSpelling(type.width, "short", "short2", "short3", "short4");
    case ScalarType::kUInt16:
      return SelectVectorSpelling(type.width, "ushort", "ushort2", "ushort3", "ushort4");
    case ScalarType::kInt32:
      return SelectVectorSpelling(type.width, "int", "int2", "int3", "int4");
    case ScalarType::kUInt32:
      return SelectVectorSpelling(type.width, "uint", "uint2", "uint3", "uint4");
    case ScalarType::kInt64:
      return SelectVectorSpelling(type.width, "long", "long2", "long3", "long4");
    case ScalarType::kUInt64:
      return SelectVectorSpelling(type.width, "ulong", "ulong2", "ulong3", "ulong4");
    case ScalarType::kFloat16:
      return SelectVectorSpelling(type.width, "half", "half2", "half3", "half4");
    case ScalarType::kFloat32:
      return SelectVectorSpelling(type.width, "float", "float2", "float3", "float4");
    case ScalarType::kFloat64:
      return SelectVectorSpelling(type.width, "muda_fp64", "muda_fp64_2", "muda_fp64_3",
                                  "muda_fp64_4");
  }
  return "";
}

[[nodiscard]] constexpr std::string_view CudaTypeName(DataType type) noexcept {
  switch (type.scalar) {
    case ScalarType::kBool:
      return type.width == VectorWidth::k1 ? "bool" : "";
    case ScalarType::kInt8:
      return SelectVectorSpelling(type.width, "signed char", "char2", "char3", "char4");
    case ScalarType::kUInt8:
      return SelectVectorSpelling(type.width, "unsigned char", "uchar2", "uchar3", "uchar4");
    case ScalarType::kInt16:
      return SelectVectorSpelling(type.width, "short", "short2", "short3", "short4");
    case ScalarType::kUInt16:
      return SelectVectorSpelling(type.width, "unsigned short", "ushort2", "ushort3", "ushort4");
    case ScalarType::kInt32:
      return SelectVectorSpelling(type.width, "int", "int2", "int3", "int4");
    case ScalarType::kUInt32:
      return SelectVectorSpelling(type.width, "unsigned int", "uint2", "uint3", "uint4");
    case ScalarType::kInt64:
      return SelectVectorSpelling(type.width, "long long", "long2", "long3", "long4");
    case ScalarType::kUInt64:
      return SelectVectorSpelling(type.width, "unsigned long long", "ulong2", "ulong3", "ulong4");
    case ScalarType::kFloat16:
      return SelectVectorSpelling(type.width, "half", "half2", "half3", "half4");
    case ScalarType::kFloat32:
      return SelectVectorSpelling(type.width, "float", "float2", "float3", "float4");
    case ScalarType::kFloat64:
      return SelectVectorSpelling(type.width, "double", "double2", "double3", "double4");
  }
  return "";
}

[[nodiscard]] constexpr std::string_view AddressSpaceName(AddressSpace space) noexcept {
  switch (space) {
    case AddressSpace::kDevice:
      return "device";
    case AddressSpace::kConstant:
      return "constant";
    case AddressSpace::kThreadgroup:
      return "threadgroup";
    case AddressSpace::kThread:
      return "thread";
  }
  return "";
}

[[nodiscard]] constexpr std::string_view DiagnosticId(DiagnosticCode code) noexcept {
  switch (code) {
    case DiagnosticCode::kOk:
      return "ALY-0000";
    case DiagnosticCode::kMissingGlobalKernel:
      return "ALY-C001";
    case DiagnosticCode::kMultipleKernelsUnsupported:
      return "ALY-C002";
    case DiagnosticCode::kMalformedKernelDeclaration:
      return "ALY-C003";
    case DiagnosticCode::kUnterminatedParameterList:
      return "ALY-C004";
    case DiagnosticCode::kMissingKernelName:
      return "ALY-C005";
    case DiagnosticCode::kNonVoidKernelReturn:
      return "ALY-C006";
    case DiagnosticCode::kMissingKernelBody:
      return "ALY-C007";
    case DiagnosticCode::kUnterminatedKernelBody:
      return "ALY-C008";
    case DiagnosticCode::kUnsupportedConstruct:
      return "ALY-C009";
    case DiagnosticCode::kEmptyKernelParameter:
      return "ALY-C010";
    case DiagnosticCode::kMissingParameterName:
      return "ALY-C011";
    case DiagnosticCode::kUnsupportedParameterType:
      return "ALY-C012";
    case DiagnosticCode::kRecursionUnsupported:
      return "ALY-C-101";
    case DiagnosticCode::kFunctionPointerUnsupported:
      return "ALY-C-102";
    case DiagnosticCode::kDynamicParallelismUnsupported:
      return "ALY-C-106";
    case DiagnosticCode::kInvalidSharedMemoryDeclaration:
      return "ALY-I-201";
    case DiagnosticCode::kMalformedLaunchConfiguration:
      return "ALY-C013";
    case DiagnosticCode::kNoInputFile:
      return "ALY-T001";
    case DiagnosticCode::kToolchainNotFound:
      return "ALY-T002";
    case DiagnosticCode::kCannotOpenInput:
      return "ALY-T003";
    case DiagnosticCode::kCannotCreateOutputDir:
      return "ALY-T004";
    case DiagnosticCode::kCannotWriteMetalSource:
      return "ALY-T005";
    case DiagnosticCode::kMetalCompilationFailed:
      return "ALY-M001";
    case DiagnosticCode::kMetallibLinkFailed:
      return "ALY-M002";
    case DiagnosticCode::kHostCompilationFailed:
      return "ALY-C014";
    case DiagnosticCode::kHostLinkFailed:
      return "ALY-T006";
    case DiagnosticCode::kNativeFp64Unsupported:
      return "ALY-C-401";
    case DiagnosticCode::kLegacyCompilerDisabled:
      return "ALY-C019";
  }
  return "ALY-X000";
}

[[nodiscard]] constexpr std::string_view DiagnosticMessage(DiagnosticCode code) noexcept {
  switch (code) {
    case DiagnosticCode::kOk:
      return "ok";
    case DiagnosticCode::kMissingGlobalKernel:
      return "no __global__ kernel found";
    case DiagnosticCode::kMultipleKernelsUnsupported:
      return "only one kernel is supported";
    case DiagnosticCode::kMalformedKernelDeclaration:
      return "malformed kernel declaration";
    case DiagnosticCode::kUnterminatedParameterList:
      return "unterminated kernel parameter list";
    case DiagnosticCode::kMissingKernelName:
      return "missing kernel name";
    case DiagnosticCode::kNonVoidKernelReturn:
      return "kernel return type must be void";
    case DiagnosticCode::kMissingKernelBody:
      return "missing kernel body";
    case DiagnosticCode::kUnterminatedKernelBody:
      return "unterminated kernel body";
    case DiagnosticCode::kUnsupportedConstruct:
      return "unsupported kernel construct";
    case DiagnosticCode::kEmptyKernelParameter:
      return "empty kernel parameter";
    case DiagnosticCode::kMissingParameterName:
      return "missing kernel parameter name";
    case DiagnosticCode::kUnsupportedParameterType:
      return "unsupported kernel parameter type";
    case DiagnosticCode::kRecursionUnsupported:
      return "device function recursion is not supported";
    case DiagnosticCode::kFunctionPointerUnsupported:
      return "device function pointers and indirect calls are not supported";
    case DiagnosticCode::kDynamicParallelismUnsupported:
      return "dynamic parallelism is not supported";
    case DiagnosticCode::kInvalidSharedMemoryDeclaration:
      return "invalid __shared__ memory declaration";
    case DiagnosticCode::kMalformedLaunchConfiguration:
      return "malformed <<<...>>> kernel launch configuration";
    case DiagnosticCode::kNoInputFile:
      return "no input file";
    case DiagnosticCode::kToolchainNotFound:
      return "Metal toolchain not found; install Xcode and run "
             "xcodebuild -downloadComponent metalToolchain";
    case DiagnosticCode::kCannotOpenInput:
      return "cannot open input file";
    case DiagnosticCode::kCannotCreateOutputDir:
      return "cannot create output directory";
    case DiagnosticCode::kCannotWriteMetalSource:
      return "cannot write generated Metal source";
    case DiagnosticCode::kMetalCompilationFailed:
      return "Metal compilation failed";
    case DiagnosticCode::kMetallibLinkFailed:
      return "Metal library link failed";
    case DiagnosticCode::kHostCompilationFailed:
      return "host C++ compilation failed";
    case DiagnosticCode::kHostLinkFailed:
      return "host executable linking failed";
    case DiagnosticCode::kNativeFp64Unsupported:
      return "native double precision (FP64) is not supported on Apple Silicon; enable emulation "
             "with "
             "--muda-fp64=fast48 or MUDA_FP64=fast48";
    case DiagnosticCode::kLegacyCompilerDisabled:
      return "legacy manual compiler frontend is deprecated and disabled; rebuild with "
             "-DMUDA_ENABLE_LEGACY_COMPILER=ON to use it";
  }
  return "unknown compiler error";
}

}  // namespace muda::compiler
