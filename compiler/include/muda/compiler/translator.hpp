/**
 * @file translator.hpp
 * @brief Converts the supported CUDA kernel subset into Metal Shading Language.
 */

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "muda/compiler/types.hpp"

namespace muda::compiler {

struct KernelParameter {
  std::string name;
  DataType type = {ScalarType::kFloat32, VectorWidth::k1};
  ParameterBindingKind binding_kind = ParameterBindingKind::kConstantValue;
  AddressSpace address_space = AddressSpace::kConstant;
  AccessQualifier access = AccessQualifier::kReadOnly;
  std::size_t buffer_index = 0;
  bool is_reference = false;
  bool is_mutable_constant = false;
  std::string custom_type_name;
  std::size_t custom_byte_size = 0;

  [[nodiscard]] constexpr bool is_pointer() const noexcept {
    return binding_kind == ParameterBindingKind::kBufferPointer;
  }

  [[nodiscard]] constexpr bool is_const() const noexcept {
    return access == AccessQualifier::kReadOnly;
  }

  [[nodiscard]] constexpr std::string_view metal_type() const noexcept {
    return custom_type_name.empty() ? MslTypeName(type) : std::string_view(custom_type_name);
  }

  [[nodiscard]] constexpr std::size_t byte_size() const noexcept {
    if (is_pointer()) {
      return sizeof(void*);
    }
    return custom_byte_size > 0 ? custom_byte_size : ByteSize(type);
  }
};

struct TranslatedKernel {
  std::string name;
  std::string msl_name;
  std::string template_base_name;
  std::vector<KernelParameter> parameters;
  std::size_t static_shared_memory_bytes = 0;
  bool uses_dynamic_shared_memory = false;
  std::string msl;
};

struct TranslationResult {
  DiagnosticCode code = DiagnosticCode::kMissingGlobalKernel;
  std::string detail;
  std::vector<std::string> warnings;
  TranslatedKernel kernel;
  std::vector<TranslatedKernel> kernels;
  std::string msl;

  [[nodiscard]] constexpr bool ok() const noexcept { return code == DiagnosticCode::kOk; }

  [[nodiscard]] constexpr std::string_view diagnostic_id() const noexcept {
    return DiagnosticId(code);
  }

  [[nodiscard]] constexpr std::string_view error() const noexcept {
    return code == DiagnosticCode::kOk ? std::string_view{} : DiagnosticMessage(code);
  }
};

struct TranslationOptions {
  Fp64Policy fp64_policy = Fp64Policy::kOff;
  CompilerFrontend frontend = CompilerFrontend::kClang;
  std::vector<std::string> include_dirs;
  std::vector<std::string> defines;
  std::string input_dir;
};

[[nodiscard]] TranslationResult TranslateCudaToMsl(std::string_view source,
                                                   const TranslationOptions& options = {});

}  // namespace muda::compiler
