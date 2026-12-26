/**
 * @file mmir.hpp
 * @brief Typed MUDA Metal Intermediate Representation (MMIR) for device functions and kernels.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "muda/compiler/translator.hpp"
#include "muda/compiler/types.hpp"

namespace muda::compiler::mmir {

namespace BuiltinFlag {
inline constexpr std::uint32_t kNone = 0u;
inline constexpr std::uint32_t kTid = 1u << 0;
inline constexpr std::uint32_t kTgid = 1u << 1;
inline constexpr std::uint32_t kTpt = 1u << 2;
inline constexpr std::uint32_t kTpg = 1u << 3;
inline constexpr std::uint32_t kSimdLane = 1u << 4;
inline constexpr std::uint32_t kSimdGroup = 1u << 5;
}  // namespace BuiltinFlag

struct SharedAllocation {
  std::string name;
  DataType element_type = {ScalarType::kFloat32, VectorWidth::k1};
  std::string custom_type_name;
  std::string count_expression;
  bool is_dynamic = false;
};

struct HoistedSharedParam {
  std::string mangled_name;
  std::string local_name;
  SharedAllocation alloc;
  bool is_own = false;
};

struct MutableConstantBinding {
  std::string name;
  DataType element_type = {ScalarType::kFloat32, VectorWidth::k1};
  std::string custom_type_name;
  std::size_t byte_size = 0;
  bool is_array = false;
};

struct DeviceFunction {
  std::string name;
  std::string template_base_name;
  std::string explicit_template_params;
  std::vector<std::string> template_prologue;
  DataType return_type = {ScalarType::kFloat32, VectorWidth::k1};
  std::string custom_return_type;
  bool returns_void = false;
  std::vector<KernelParameter> parameters;
  std::vector<MutableConstantBinding> mutable_constants;
  std::vector<SharedAllocation> shared_allocations;
  std::vector<HoistedSharedParam> hoisted_shared;
  std::uint32_t required_builtins = BuiltinFlag::kNone;
  std::string lowered_body;
};

struct KernelFunction {
  std::string name;
  std::string msl_name;
  std::string template_base_name;
  std::string explicit_template_params;
  std::vector<std::string> template_prologue;
  std::vector<KernelParameter> parameters;
  std::vector<MutableConstantBinding> mutable_constants;
  std::vector<SharedAllocation> shared_allocations;
  std::vector<HoistedSharedParam> hoisted_shared;
  std::uint32_t required_builtins = BuiltinFlag::kNone;
  std::string lowered_body;

  [[nodiscard]] bool uses_dynamic_shared_memory() const noexcept {
    for (const SharedAllocation& alloc : shared_allocations) {
      if (alloc.is_dynamic) {
        return true;
      }
    }
    return false;
  }
};

struct Module {
  std::vector<std::string> includes;
  std::vector<std::string> macro_defs;
  std::vector<std::string> type_decls;
  std::vector<std::string> constant_decls;
  std::vector<std::string> cg_namespace_aliases;
  std::vector<std::string> warnings;
  std::vector<DeviceFunction> device_functions;
  std::vector<KernelFunction> kernels;
  bool uses_cooperative_groups = false;
  bool uses_warp_size = false;
  Fp64Policy fp64_policy = Fp64Policy::kOff;
};

/**
 * @brief Verifies structural and semantic invariants of an MMIR Module.
 */
[[nodiscard]] DiagnosticCode VerifyModule(const Module& module) noexcept;

/**
 * @brief Emits deterministic Metal Shading Language source for a verified MMIR Module.
 */
[[nodiscard]] std::string EmitMslModule(const Module& module);

/**
 * @brief Emits standalone Metal Shading Language source for a single KernelFunction (and any
 *        device functions in the module).
 */
[[nodiscard]] std::string EmitMslKernel(const Module& module, const KernelFunction& kernel);

}  // namespace muda::compiler::mmir
