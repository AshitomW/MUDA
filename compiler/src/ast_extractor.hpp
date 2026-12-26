/**
 * @file ast_extractor.hpp
 * @brief Lexical scanning and AST function slice extraction for CUDA sources.
 */

#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "muda/compiler/mmir.hpp"

namespace muda::compiler {

[[nodiscard]] inline bool IsSpace(char value) noexcept {
  return std::isspace(static_cast<unsigned char>(value)) != 0;
}

[[nodiscard]] inline bool IsIdentifierStart(char value) noexcept {
  return std::isalpha(static_cast<unsigned char>(value)) != 0 || value == '_';
}

[[nodiscard]] inline bool IsIdentifierChar(char value) noexcept {
  return std::isalnum(static_cast<unsigned char>(value)) != 0 || value == '_';
}

[[nodiscard]] std::string_view Trim(std::string_view text) noexcept;
[[nodiscard]] std::string NormalizeSpace(std::string_view text);
[[nodiscard]] std::size_t FindMatching(std::string_view text, std::size_t open, char open_char,
                                       char close_char) noexcept;
[[nodiscard]] std::vector<std::string_view> SplitParameters(std::string_view text);
void RemoveIdentifier(std::string& text, std::string_view identifier);

struct ParsedParameter {
  DiagnosticCode code = DiagnosticCode::kOk;
  KernelParameter parameter;
  std::string detail;
};

[[deprecated("Replaced by Clang LibTooling frontend; enable with -DMUDA_ENABLE_LEGACY_COMPILER=ON")]]
[[nodiscard]] ParsedParameter ParseParameter(
    std::string_view text, std::size_t index, Fp64Policy fp64_policy = Fp64Policy::kOff,
    bool is_device_fn = false, std::span<const std::string> template_type_names = {},
    std::string* out_detail = nullptr);
[[deprecated("Replaced by Clang LibTooling frontend; enable with -DMUDA_ENABLE_LEGACY_COMPILER=ON")]]
[[nodiscard]] DiagnosticCode ParseParameterList(
    std::string_view parameter_list, std::vector<KernelParameter>* out_params,
    Fp64Policy fp64_policy = Fp64Policy::kOff, bool is_device_fn = false,
    std::span<const std::string> template_type_names = {}, std::string* out_detail = nullptr);

enum class QualifierKind : std::uint8_t {
  kGlobal,
  kDevice,
};

struct RawFunctionSlice {
  QualifierKind kind = QualifierKind::kGlobal;
  std::string template_params;
  std::vector<std::string> template_type_names;
  std::string return_type;
  std::string name;
  std::string_view parameter_list;
  std::string_view body;
};

[[deprecated("Replaced by Clang LibTooling frontend; enable with -DMUDA_ENABLE_LEGACY_COMPILER=ON")]]
[[nodiscard]] DiagnosticCode ExtractFunctionsFromSource(
    std::string_view source, std::vector<RawFunctionSlice>* out_functions);

void ExtractIncludes(std::string_view source, std::vector<std::string>* out_includes);
void ExtractMacros(std::string_view source, std::vector<std::string>* out_macros);
void ExtractCooperativeGroupsInfo(std::string_view source, bool* out_uses_cg,
                                  std::vector<std::string>* out_aliases);
[[nodiscard]] DiagnosticCode ExtractConstantGlobals(
    std::string_view source, std::vector<std::string>* out_const_decls,
    std::vector<mmir::MutableConstantBinding>* out_mutable_consts,
    Fp64Policy fp64_policy = Fp64Policy::kOff, std::string* out_detail = nullptr);

[[deprecated("Replaced by Clang LibTooling frontend; enable with -DMUDA_ENABLE_LEGACY_COMPILER=ON")]]
[[nodiscard]] DiagnosticCode ExtractSharedMemoryAndLowerBody(
    std::string_view raw_body, std::vector<mmir::SharedAllocation>* out_shared,
    std::string* out_lowered_body, std::span<const KernelParameter> parameters = {},
    Fp64Policy fp64_policy = Fp64Policy::kOff, std::string* out_detail = nullptr);

}  // namespace muda::compiler
