/**
 * @file mmir.cpp
 * @brief Implements MMIR verification and deterministic Metal Shading Language emission.
 */

#include "muda/compiler/mmir.hpp"

#include <cctype>
#include <string>
#include <string_view>

#include "muda_fp64_msl.hpp"

namespace muda::compiler::mmir {
namespace {

bool IsIdentifierStart(char value) noexcept {
  return std::isalpha(static_cast<unsigned char>(value)) != 0 || value == '_';
}

bool IsIdentifierChar(char value) noexcept {
  return std::isalnum(static_cast<unsigned char>(value)) != 0 || value == '_';
}

bool IsSpace(char value) noexcept { return std::isspace(static_cast<unsigned char>(value)) != 0; }

bool ContainsCallTo(std::string_view body, std::string_view fn_name) noexcept {
  for (std::size_t index = 0; index < body.size();) {
    if (!IsIdentifierStart(body[index])) {
      ++index;
      continue;
    }
    const std::size_t start = index;
    ++index;
    while (index < body.size() && IsIdentifierChar(body[index])) {
      ++index;
    }
    const std::string_view word = body.substr(start, index - start);
    if (word == fn_name) {
      std::size_t next = index;
      while (next < body.size() && IsSpace(body[next])) {
        ++next;
      }
      if (next < body.size() && body[next] == '(') {
        return true;
      }
    }
  }
  return false;
}

bool ModuleUsesSimdgroupMatrix(const Module& module) noexcept {
  for (const DeviceFunction& fn : module.device_functions) {
    if (fn.lowered_body.find("simdgroup_") != std::string::npos) {
      return true;
    }
  }
  for (const KernelFunction& kernel : module.kernels) {
    if (kernel.lowered_body.find("simdgroup_") != std::string::npos) {
      return true;
    }
  }
  return false;
}

bool TypeUsesFp64(DataType type) noexcept { return type.scalar == ScalarType::kFloat64; }

bool FunctionUsesFp64(const DeviceFunction& fn) noexcept {
  if (!fn.returns_void && TypeUsesFp64(fn.return_type)) {
    return true;
  }
  for (const KernelParameter& param : fn.parameters) {
    if (TypeUsesFp64(param.type)) {
      return true;
    }
  }
  return fn.lowered_body.find("muda_fp64") != std::string::npos;
}

bool KernelUsesFp64(const KernelFunction& kernel) noexcept {
  for (const KernelParameter& param : kernel.parameters) {
    if (TypeUsesFp64(param.type)) {
      return true;
    }
  }
  for (const SharedAllocation& shared : kernel.shared_allocations) {
    if (TypeUsesFp64(shared.element_type)) {
      return true;
    }
  }
  return kernel.lowered_body.find("muda_fp64") != std::string::npos;
}

bool ModuleUsesFp64(const Module& module) noexcept {
  for (const DeviceFunction& fn : module.device_functions) {
    if (FunctionUsesFp64(fn)) {
      return true;
    }
  }
  for (const KernelFunction& kernel : module.kernels) {
    if (KernelUsesFp64(kernel)) {
      return true;
    }
  }
  return false;
}

constexpr std::string_view GetMudaCooperativeGroupsMslPreamble() noexcept {
  return R"MSL(
namespace cooperative_groups {
inline void _sync_tile(uint tile_size, uint block_size) {
  if (tile_size >= block_size) {
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  } else if (tile_size == 32u && (block_size % 32u) == 0u) {
    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  } else if (tile_size < 32u) {
#if __METAL_VERSION__ >= 320
    atomic_thread_fence(mem_flags::mem_threadgroup | mem_flags::mem_device,
                        memory_order_seq_cst, thread_scope_simdgroup);
#else
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
#endif
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
}
struct thread_group {
  uint _size;
  uint _rank;
  uint _meta_rank;
  uint _meta_size;
  uint _block_size;
  inline void sync() const { _sync_tile(_size, _block_size); }
  inline uint size() const { return _size; }
  inline uint thread_rank() const { return _rank; }
  inline uint meta_group_rank() const { return _meta_rank; }
  inline uint meta_group_size() const { return _meta_size; }
};
struct thread_block {
  uint _size;
  uint _rank;
  uint3 _dim;
  uint3 _tid;
  inline operator thread_group() const { return thread_group{_size, _rank, 0u, 1u, _size}; }
  inline void sync() const {
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
  inline uint size() const { return _size; }
  inline uint thread_rank() const { return _rank; }
  inline uint3 group_dim() const { return _dim; }
  inline uint3 thread_index() const { return _tid; }
};
template <uint Size>
struct thread_block_tile {
  uint _rank;
  uint _meta_rank;
  uint _meta_size;
  uint _block_size;
  inline operator thread_group() const {
    return thread_group{Size, _rank, _meta_rank, _meta_size, _block_size};
  }
  inline void sync() const { _sync_tile(Size, _block_size); }
  inline constexpr uint size() const { return Size; }
  inline uint thread_rank() const { return _rank; }
  inline uint meta_group_rank() const { return _meta_rank; }
  inline uint meta_group_size() const { return _meta_size; }
  template <typename T> inline T shfl(T var, int src) const {
    if (Size < 32u && (Size & (Size - 1u)) == 0u) {
      uint base = (_meta_rank * Size) & 31u;
      uint lane = base + (static_cast<uint>(src) & (Size - 1u));
      return simd_shuffle(var, static_cast<ushort>(lane));
    }
    return simd_shuffle(var, static_cast<ushort>(src));
  }
  template <typename T> inline T shfl_down(T var, uint delta) const { return simd_shuffle_down(var, static_cast<ushort>(delta)); }
  template <typename T> inline T shfl_up(T var, uint delta) const { return simd_shuffle_up(var, static_cast<ushort>(delta)); }
  template <typename T> inline T shfl_xor(T var, int mask) const { return simd_shuffle_xor(var, static_cast<ushort>(mask)); }
  inline uint ballot(int pred) const { return static_cast<uint>(static_cast<ulong>(simd_ballot(pred != 0))); }
  inline int any(int pred) const { return simd_any(pred != 0) ? 1 : 0; }
  inline int all(int pred) const { return simd_all(pred != 0) ? 1 : 0; }
};
inline thread_block this_thread_block(uint3 _tpt, uint3 _tid) {
  uint _sz = _tpt.x * _tpt.y * _tpt.z;
  uint _rk = (_tid.z * _tpt.y + _tid.y) * _tpt.x + _tid.x;
  return thread_block{_sz, _rk, _tpt, _tid};
}
inline thread_group tiled_partition(thread_group parent, uint tile_size) {
  uint s = tile_size > 0u ? tile_size : 1u;
  return thread_group{s, parent._rank % s, parent._rank / s, (parent._size + s - 1u) / s,
                      parent._block_size};
}
template <uint Size>
inline thread_block_tile<Size> tiled_partition(thread_group parent) {
  constexpr uint s = Size > 0u ? Size : 1u;
  return thread_block_tile<Size>{parent._rank % s, parent._rank / s, (parent._size + s - 1u) / s,
                                 parent._block_size};
}
inline void sync(thread_block) {
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}
inline void sync(thread_group g) { g.sync(); }
template <uint Size>
inline void sync(thread_block_tile<Size> g) { g.sync(); }
}  // namespace cooperative_groups
)MSL";
}

std::string_view SharedElemMslType(const SharedAllocation& alloc) noexcept {
  return alloc.custom_type_name.empty() ? MslTypeName(alloc.element_type)
                                        : std::string_view(alloc.custom_type_name);
}

std::string_view MutableConstantMslType(const MutableConstantBinding& mc) noexcept {
  return mc.custom_type_name.empty() ? MslTypeName(mc.element_type)
                                     : std::string_view(mc.custom_type_name);
}

void EmitDeviceFunctionOverload(const DeviceFunction& fn, std::string_view ref_space,
                                std::string* out) {
  std::size_t ptr_template_count = 0;
  for (const KernelParameter& param : fn.parameters) {
    if (param.is_pointer()) {
      ++ptr_template_count;
    }
  }
  if (!fn.explicit_template_params.empty() || ptr_template_count > 0) {
    *out += "template <";
    bool need_comma = false;
    if (!fn.explicit_template_params.empty()) {
      *out += fn.explicit_template_params;
      need_comma = true;
    }
    for (std::size_t t = 0; t < ptr_template_count; ++t) {
      if (need_comma) {
        *out += ", ";
      }
      *out += "typename _MudaPtr";
      *out += std::to_string(t);
      need_comma = true;
    }
    *out += ">\n";
  }

  *out += "inline ";
  if (fn.returns_void) {
    *out += "void ";
  } else if (!fn.custom_return_type.empty()) {
    *out += fn.custom_return_type;
    out->push_back(' ');
  } else {
    *out += MslTypeName(fn.return_type);
    out->push_back(' ');
  }
  *out += fn.name;
  *out += "(";

  bool has_param = false;
  const auto append_sep = [&]() {
    if (has_param) {
      *out += ", ";
    }
    has_param = true;
  };

  std::size_t ptr_idx = 0;
  for (const KernelParameter& param : fn.parameters) {
    append_sep();
    if (param.is_pointer()) {
      *out += "_MudaPtr";
      *out += std::to_string(ptr_idx++);
      out->push_back(' ');
    } else if (param.is_reference) {
      *out += ref_space;
      out->push_back(' ');
      if (param.is_const()) {
        *out += "const ";
      }
      *out += param.metal_type();
      *out += "& ";
    } else {
      *out += param.metal_type();
      out->push_back(' ');
    }
    *out += param.name;
  }

  for (const MutableConstantBinding& mc : fn.mutable_constants) {
    append_sep();
    *out += "constant ";
    *out += MutableConstantMslType(mc);
    *out += mc.is_array ? "* " : "& ";
    *out += mc.name;
  }

  for (const HoistedSharedParam& hp : fn.hoisted_shared) {
    append_sep();
    *out += "threadgroup ";
    *out += SharedElemMslType(hp.alloc);
    *out += "* ";
    *out += hp.is_own ? hp.local_name : hp.mangled_name;
  }

  if ((fn.required_builtins & BuiltinFlag::kTid) != 0u) {
    append_sep();
    *out += "uint3 thread_position_in_threadgroup";
  }
  if ((fn.required_builtins & BuiltinFlag::kTgid) != 0u) {
    append_sep();
    *out += "uint3 threadgroup_position_in_grid";
  }
  if ((fn.required_builtins & BuiltinFlag::kTpt) != 0u) {
    append_sep();
    *out += "uint3 threads_per_threadgroup";
  }
  if ((fn.required_builtins & BuiltinFlag::kTpg) != 0u) {
    append_sep();
    *out += "uint3 threadgroups_per_grid";
  }
  if ((fn.required_builtins & BuiltinFlag::kSimdLane) != 0u) {
    append_sep();
    *out += "uint simd_lane_id";
  }
  if ((fn.required_builtins & BuiltinFlag::kSimdGroup) != 0u) {
    append_sep();
    *out += "uint simd_group_id";
  }

  *out += ")\n{\n";
  for (const std::string& line : fn.template_prologue) {
    *out += "  ";
    *out += line;
    out->push_back('\n');
  }
  *out += "  ";
  *out += fn.lowered_body;
  *out += "\n}\n\n";
}

void EmitDeviceFunctionMsl(const DeviceFunction& fn, std::string* out) {
  bool has_ref = false;
  bool all_refs_const = true;
  for (const KernelParameter& param : fn.parameters) {
    if (param.is_reference) {
      has_ref = true;
      if (!param.is_const()) {
        all_refs_const = false;
      }
    }
  }
  EmitDeviceFunctionOverload(fn, "thread", out);
  if (has_ref) {
    EmitDeviceFunctionOverload(fn, "threadgroup", out);
    EmitDeviceFunctionOverload(fn, "device", out);
    if (all_refs_const) {
      EmitDeviceFunctionOverload(fn, "constant", out);
    }
  }
}

void EmitKernelFunctionMsl(const KernelFunction& kernel, std::string* out) {
  const std::string& emitted_name = kernel.msl_name.empty() ? kernel.name : kernel.msl_name;
  if (!kernel.explicit_template_params.empty()) {
    *out += "template <";
    *out += kernel.explicit_template_params;
    *out += ">\n";
  }
  *out += "kernel void ";
  *out += emitted_name;
  *out += "(\n";

  bool has_entry = false;
  const auto append_comma = [&]() {
    if (has_entry) {
      *out += ",\n";
    }
    has_entry = true;
  };

  for (const KernelParameter& parameter : kernel.parameters) {
    append_comma();
    *out += "    ";
    *out += AddressSpaceName(parameter.address_space);
    out->push_back(' ');
    if (parameter.is_mutable_constant) {
      *out += parameter.metal_type();
      *out += parameter.is_reference ? "& " : "* ";
    } else if (parameter.is_pointer()) {
      if (parameter.is_const()) {
        *out += "const ";
      }
      *out += parameter.metal_type();
      *out += "* ";
    } else {
      *out += parameter.metal_type();
      *out += "& ";
    }
    *out += parameter.name;
    *out += " [[buffer(";
    *out += std::to_string(parameter.buffer_index);
    *out += ")]]";
  }

  for (const SharedAllocation& shared : kernel.shared_allocations) {
    if (shared.is_dynamic) {
      append_comma();
      *out += "    threadgroup ";
      *out += SharedElemMslType(shared);
      *out += "* ";
      *out += shared.name;
      *out += " [[threadgroup(0)]]";
      break;
    }
  }

  std::uint32_t builtins = kernel.required_builtins;
  constexpr std::uint32_t kTid = BuiltinFlag::kTid;
  constexpr std::uint32_t kTgid = BuiltinFlag::kTgid;
  constexpr std::uint32_t kTpt = BuiltinFlag::kTpt;
  constexpr std::uint32_t kTpg = BuiltinFlag::kTpg;
  constexpr std::uint32_t kSimdLane = BuiltinFlag::kSimdLane;
  constexpr std::uint32_t kSimdGroup = BuiltinFlag::kSimdGroup;
  {
    const std::string_view body = kernel.lowered_body;
    for (std::size_t i = 0; i < body.size();) {
      const char ch = body[i];
      if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_')) {
        ++i;
        continue;
      }
      const std::size_t start = i++;
      while (i < body.size()) {
        const char c = body[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '_')) {
          break;
        }
        ++i;
      }
      const std::string_view tok = body.substr(start, i - start);
      if (tok == "thread_position_in_threadgroup") {
        builtins |= kTid;
      } else if (tok == "threadgroup_position_in_grid") {
        builtins |= kTgid;
      } else if (tok == "threads_per_threadgroup") {
        builtins |= kTpt;
      } else if (tok == "threadgroups_per_grid") {
        builtins |= kTpg;
      } else if (tok == "simd_lane_id") {
        builtins |= kSimdLane;
      } else if (tok == "simd_group_id") {
        builtins |= kSimdGroup;
      }
      if (builtins == (kTid | kTgid | kTpt | kTpg | kSimdLane | kSimdGroup)) {
        break;
      }
    }
  }

  if ((builtins & kTid) != 0u) {
    append_comma();
    *out += "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]";
  }
  if ((builtins & kTgid) != 0u) {
    append_comma();
    *out += "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]";
  }
  if ((builtins & kTpt) != 0u) {
    append_comma();
    *out += "    uint3 threads_per_threadgroup [[threads_per_threadgroup]]";
  }
  if ((builtins & kTpg) != 0u) {
    append_comma();
    *out += "    uint3 threadgroups_per_grid [[threadgroups_per_grid]]";
  }
  if ((builtins & kSimdLane) != 0u) {
    append_comma();
    *out += "    uint simd_lane_id [[thread_index_in_simdgroup]]";
  }
  if ((builtins & kSimdGroup) != 0u) {
    append_comma();
    *out += "    uint simd_group_id [[simdgroup_index_in_threadgroup]]";
  }
  *out += ")\n{\n";

  for (const std::string& line : kernel.template_prologue) {
    *out += "  ";
    *out += line;
    out->push_back('\n');
  }

  for (const SharedAllocation& shared : kernel.shared_allocations) {
    if (!shared.is_dynamic) {
      *out += "  threadgroup ";
      *out += SharedElemMslType(shared);
      out->push_back(' ');
      *out += shared.name;
      out->push_back('[');
      *out += shared.count_expression;
      *out += "];\n";
    }
  }

  for (const HoistedSharedParam& hp : kernel.hoisted_shared) {
    if (!hp.alloc.is_dynamic) {
      *out += "  threadgroup ";
      *out += SharedElemMslType(hp.alloc);
      out->push_back(' ');
      *out += hp.mangled_name;
      out->push_back('[');
      *out += hp.alloc.count_expression;
      *out += "];\n";
    }
  }

  *out += "  ";
  *out += kernel.lowered_body;
  *out += "\n}\n";
}

}  // namespace

DiagnosticCode VerifyModule(const Module& module) noexcept {
  if (module.kernels.empty()) {
    return DiagnosticCode::kMissingGlobalKernel;
  }

  for (const DeviceFunction& fn : module.device_functions) {
    if (fn.name.empty()) {
      return DiagnosticCode::kMissingKernelName;
    }
    if (ContainsCallTo(fn.lowered_body, fn.name)) {
      return DiagnosticCode::kRecursionUnsupported;
    }
  }

  for (const KernelFunction& kernel : module.kernels) {
    if (kernel.name.empty()) {
      return DiagnosticCode::kMissingKernelName;
    }
    if (ContainsCallTo(kernel.lowered_body, kernel.name)) {
      return DiagnosticCode::kRecursionUnsupported;
    }
    std::size_t dynamic_shared_count = 0;
    for (const SharedAllocation& shared : kernel.shared_allocations) {
      if (shared.name.empty()) {
        return DiagnosticCode::kInvalidSharedMemoryDeclaration;
      }
      if (shared.is_dynamic) {
        ++dynamic_shared_count;
      } else if (shared.count_expression.empty()) {
        return DiagnosticCode::kInvalidSharedMemoryDeclaration;
      }
    }
    if (dynamic_shared_count > 1) {
      return DiagnosticCode::kInvalidSharedMemoryDeclaration;
    }
  }

  return DiagnosticCode::kOk;
}

std::string EmitMslModule(const Module& module) {
  std::string msl;
  msl.reserve(2048);
  msl += "#include <metal_stdlib>\n";
  if (ModuleUsesSimdgroupMatrix(module)) {
    msl += "#include <metal_simdgroup_matrix>\n";
  }
  msl += "using namespace metal;\n\n";
  for (const std::string& w : module.warnings) {
    msl += "// WARNING: ";
    msl += w;
    msl.push_back('\n');
  }
  if (!module.warnings.empty()) {
    msl.push_back('\n');
  }
  if (ModuleUsesFp64(module)) {
    msl += GetMudaFp64MslPreamble(module.fp64_policy);
    msl.push_back('\n');
  }
  if (module.uses_warp_size) {
    msl += "constant uint warpSize = 32u;\n\n";
  }
  if (module.uses_cooperative_groups) {
    msl += GetMudaCooperativeGroupsMslPreamble();
    msl.push_back('\n');
    for (const std::string& alias : module.cg_namespace_aliases) {
      msl += "namespace " + alias + " = cooperative_groups;\n";
    }
    if (!module.cg_namespace_aliases.empty()) {
      msl.push_back('\n');
    }
  }

  for (const std::string& macro : module.macro_defs) {
    msl += macro;
    msl.push_back('\n');
  }
  if (!module.macro_defs.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& inc : module.includes) {
    msl += inc;
    msl.push_back('\n');
  }
  if (!module.includes.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& ty : module.type_decls) {
    msl += ty;
    msl.push_back('\n');
  }
  if (!module.type_decls.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& cdecl : module.constant_decls) {
    msl += cdecl;
    msl.push_back('\n');
  }
  if (!module.constant_decls.empty()) {
    msl.push_back('\n');
  }

  for (const DeviceFunction& fn : module.device_functions) {
    EmitDeviceFunctionMsl(fn, &msl);
  }

  for (std::size_t index = 0; index < module.kernels.size(); ++index) {
    if (index > 0) {
      msl.push_back('\n');
    }
    EmitKernelFunctionMsl(module.kernels[index], &msl);
  }
  return msl;
}

std::string EmitMslKernel(const Module& module, const KernelFunction& kernel) {
  std::string msl;
  msl.reserve(2048);
  msl += "#include <metal_stdlib>\n";
  if (ModuleUsesSimdgroupMatrix(module) ||
      kernel.lowered_body.find("simdgroup_") != std::string::npos) {
    msl += "#include <metal_simdgroup_matrix>\n";
  }
  msl += "using namespace metal;\n\n";
  for (const std::string& w : module.warnings) {
    msl += "// WARNING: ";
    msl += w;
    msl.push_back('\n');
  }
  if (!module.warnings.empty()) {
    msl.push_back('\n');
  }
  if (KernelUsesFp64(kernel) || ModuleUsesFp64(module)) {
    msl += GetMudaFp64MslPreamble(module.fp64_policy);
    msl.push_back('\n');
  }
  if (module.uses_warp_size) {
    msl += "constant uint warpSize = 32u;\n\n";
  }
  if (module.uses_cooperative_groups) {
    msl += GetMudaCooperativeGroupsMslPreamble();
    msl.push_back('\n');
    for (const std::string& alias : module.cg_namespace_aliases) {
      msl += "namespace " + alias + " = cooperative_groups;\n";
    }
    if (!module.cg_namespace_aliases.empty()) {
      msl.push_back('\n');
    }
  }

  for (const std::string& macro : module.macro_defs) {
    msl += macro;
    msl.push_back('\n');
  }
  if (!module.macro_defs.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& inc : module.includes) {
    msl += inc;
    msl.push_back('\n');
  }
  if (!module.includes.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& ty : module.type_decls) {
    msl += ty;
    msl.push_back('\n');
  }
  if (!module.type_decls.empty()) {
    msl.push_back('\n');
  }

  for (const std::string& cdecl : module.constant_decls) {
    msl += cdecl;
    msl.push_back('\n');
  }
  if (!module.constant_decls.empty()) {
    msl.push_back('\n');
  }

  for (const DeviceFunction& fn : module.device_functions) {
    EmitDeviceFunctionMsl(fn, &msl);
  }
  EmitKernelFunctionMsl(kernel, &msl);
  return msl;
}

}  // namespace muda::compiler::mmir
