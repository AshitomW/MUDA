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
#include <unordered_map>
#include <unordered_set>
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

TranslationResult Failure(DiagnosticCode code, std::string detail = {}) {
  TranslationResult result;
  result.code = code;
  result.detail = std::move(detail);
  return result;
}

#if MUDA_ENABLE_LEGACY_COMPILER
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

constexpr std::uint32_t kAllLegacyBuiltinFlags[] = {
    mmir::BuiltinFlag::kTid,      mmir::BuiltinFlag::kTgid,     mmir::BuiltinFlag::kTpt,
    mmir::BuiltinFlag::kTpg,      mmir::BuiltinFlag::kSimdLane, mmir::BuiltinFlag::kSimdGroup,
};

std::string_view LegacyBuiltinParamName(std::uint32_t flag) noexcept {
  switch (flag) {
    case mmir::BuiltinFlag::kTid:
      return "thread_position_in_threadgroup";
    case mmir::BuiltinFlag::kTgid:
      return "threadgroup_position_in_grid";
    case mmir::BuiltinFlag::kTpt:
      return "threads_per_threadgroup";
    case mmir::BuiltinFlag::kTpg:
      return "threadgroups_per_grid";
    case mmir::BuiltinFlag::kSimdLane:
      return "simd_lane_id";
    case mmir::BuiltinFlag::kSimdGroup:
      return "simd_group_id";
    default:
      return "";
  }
}

std::size_t SkipLegacyNonCode(std::string_view text, std::size_t index) noexcept {
  if (index >= text.size()) {
    return index;
  }
  const char ch = text[index];
  const char next = (index + 1 < text.size()) ? text[index + 1] : '\0';
  if (ch == '/' && next == '/') {
    const std::size_t nl = text.find('\n', index + 2);
    return (nl == std::string_view::npos) ? text.size() : nl + 1;
  }
  if (ch == '/' && next == '*') {
    const std::size_t end_c = text.find("*/", index + 2);
    return (end_c == std::string_view::npos) ? text.size() : end_c + 2;
  }
  if (ch == '"' || ch == '\'') {
    const char quote = ch;
    std::size_t cur = index + 1;
    while (cur < text.size()) {
      const char c = text[cur++];
      if (c == '\\' && cur < text.size()) {
        ++cur;
        continue;
      }
      if (c == quote) {
        break;
      }
    }
    return cur;
  }
  return index;
}

bool AppendUniqueMc(std::vector<mmir::MutableConstantBinding>* dst,
                    const mmir::MutableConstantBinding& src) {
  for (const auto& existing : *dst) {
    if (existing.name == src.name) {
      return false;
    }
  }
  dst->push_back(src);
  return true;
}

bool AppendUniqueHoisted(std::vector<mmir::HoistedSharedParam>* dst,
                         const mmir::HoistedSharedParam& src) {
  for (const auto& existing : *dst) {
    if (existing.mangled_name == src.mangled_name) {
      return false;
    }
  }
  mmir::HoistedSharedParam copy = src;
  copy.is_own = false;
  copy.local_name = copy.mangled_name;
  dst->push_back(std::move(copy));
  return true;
}

struct BodyScanInfo {
  std::uint32_t builtins = mmir::BuiltinFlag::kNone;
  bool uses_warp_size = false;
  bool uses_sub32_tile = false;
  std::vector<std::string> callees;
  std::vector<std::string> mutable_const_refs;
};

bool ParseUnsignedTileSize(std::string_view text, std::uint64_t* out_val) noexcept {
  const std::string_view sv = Trim(text);
  if (sv.empty()) {
    return false;
  }
  std::uint64_t val = 0;
  std::size_t idx = 0;
  while (idx < sv.size() && sv[idx] >= '0' && sv[idx] <= '9') {
    val = val * 10u + static_cast<std::uint64_t>(sv[idx] - '0');
    ++idx;
  }
  if (idx == 0) {
    return false;
  }
  while (idx < sv.size() && (sv[idx] == 'u' || sv[idx] == 'U' || sv[idx] == 'l' || sv[idx] == 'L')) {
    ++idx;
  }
  if (idx != sv.size()) {
    return false;
  }
  *out_val = val;
  return true;
}

BodyScanInfo ScanLegacyBody(std::string_view body,
                            const std::unordered_set<std::string>& device_names,
                            const std::unordered_set<std::string>& mutable_const_names) {
  BodyScanInfo info;
  for (std::size_t i = 0; i < body.size();) {
    const std::size_t skipped = SkipLegacyNonCode(body, i);
    if (skipped > i) {
      i = skipped;
      continue;
    }
    if (!IsIdentifierStart(body[i])) {
      ++i;
      continue;
    }
    const std::size_t start = i++;
    while (i < body.size() && IsIdentifierChar(body[i])) {
      ++i;
    }
    const std::string_view word = body.substr(start, i - start);
    if (word == "thread_position_in_threadgroup") {
      info.builtins |= mmir::BuiltinFlag::kTid;
    } else if (word == "threadgroup_position_in_grid") {
      info.builtins |= mmir::BuiltinFlag::kTgid;
    } else if (word == "threads_per_threadgroup") {
      info.builtins |= mmir::BuiltinFlag::kTpt;
    } else if (word == "threadgroups_per_grid") {
      info.builtins |= mmir::BuiltinFlag::kTpg;
    } else if (word == "simd_lane_id") {
      info.builtins |= mmir::BuiltinFlag::kSimdLane;
    } else if (word == "simd_group_id") {
      info.builtins |= mmir::BuiltinFlag::kSimdGroup;
    } else if (word == "warpSize") {
      info.uses_warp_size = true;
    } else if (word == "tiled_partition") {
      std::size_t pos = i;
      while (pos < body.size() && IsSpace(body[pos])) {
        ++pos;
      }
      if (pos < body.size() && body[pos] == '<') {
        const std::size_t gt = FindMatching(body, pos, '<', '>');
        if (gt != std::string_view::npos) {
          std::uint64_t tile_n = 0;
          if (!ParseUnsignedTileSize(body.substr(pos + 1, gt - pos - 1), &tile_n) ||
              tile_n < 32u) {
            info.uses_sub32_tile = true;
          }
        }
      } else if (pos < body.size() && body[pos] == '(') {
        const std::size_t close = FindMatching(body, pos, '(', ')');
        if (close != std::string_view::npos) {
          const std::vector<std::string_view> args =
              SplitParameters(body.substr(pos + 1, close - pos - 1));
          if (args.size() >= 2) {
            std::uint64_t tile_n = 0;
            if (!ParseUnsignedTileSize(args[1], &tile_n) || tile_n < 32u) {
              info.uses_sub32_tile = true;
            }
          }
        }
      }
    }

    const std::string word_str(word);
    if (mutable_const_names.contains(word_str)) {
      info.mutable_const_refs.push_back(word_str);
    }

    // Check unqualified direct call `word(...)`
    bool qualified = false;
    if (start > 0) {
      std::size_t p = start;
      while (p > 0 && IsSpace(body[p - 1])) {
        --p;
      }
      if (p > 0 && (body[p - 1] == '.' || body[p - 1] == ':' || body[p - 1] == '>')) {
        qualified = true;
      }
    }
    if (!qualified && device_names.contains(word_str)) {
      std::size_t next = i;
      while (next < body.size() && IsSpace(body[next])) {
        ++next;
      }
      if (next < body.size() && body[next] == '(') {
        info.callees.push_back(word_str);
      }
    }
  }
  return info;
}

std::string RewriteLegacyCallSites(
    std::string_view body,
    const std::unordered_map<std::string, const mmir::DeviceFunction*>& device_map) {
  std::string out;
  out.reserve(body.size() + 128);
  for (std::size_t i = 0; i < body.size();) {
    const std::size_t skipped = SkipLegacyNonCode(body, i);
    if (skipped > i) {
      out.append(body.substr(i, skipped - i));
      i = skipped;
      continue;
    }
    if (!IsIdentifierStart(body[i])) {
      out.push_back(body[i++]);
      continue;
    }
    const std::size_t start = i++;
    while (i < body.size() && IsIdentifierChar(body[i])) {
      ++i;
    }
    const std::string_view word = body.substr(start, i - start);
    const std::string word_str(word);

    bool qualified = false;
    if (start > 0) {
      std::size_t p = start;
      while (p > 0 && IsSpace(body[p - 1])) {
        --p;
      }
      if (p > 0 && (body[p - 1] == '.' || body[p - 1] == ':' || body[p - 1] == '>')) {
        qualified = true;
      }
    }
    auto it = qualified ? device_map.end() : device_map.find(word_str);
    std::size_t next = i;
    while (next < body.size() && IsSpace(body[next])) {
      ++next;
    }
    if (it != device_map.end() && next < body.size() && body[next] == '(') {
      const mmir::DeviceFunction& callee = *it->second;
      std::string extra;
      for (const auto& mc : callee.mutable_constants) {
        if (!extra.empty()) {
          extra += ", ";
        }
        extra += mc.name;
      }
      for (const auto& hp : callee.hoisted_shared) {
        if (!extra.empty()) {
          extra += ", ";
        }
        extra += hp.mangled_name;
      }
      for (std::uint32_t flag : kAllLegacyBuiltinFlags) {
        if ((callee.required_builtins & flag) != 0u) {
          if (!extra.empty()) {
            extra += ", ";
          }
          extra += LegacyBuiltinParamName(flag);
        }
      }
      if (!extra.empty()) {
        const std::size_t close = FindMatching(body, next, '(', ')');
        if (close != std::string_view::npos) {
          const std::string_view inner = body.substr(next + 1, close - next - 1);
          out.append(word);
          out.append(body.substr(i, next - i + 1));
          out.append(RewriteLegacyCallSites(inner, device_map));
          if (!Trim(inner).empty()) {
            out += ", ";
          }
          out += extra;
          out.push_back(')');
          i = close + 1;
          continue;
        }
      }
    }
    out.append(word);
  }
  return out;
}

DiagnosticCode PopulateDeviceFunctionLegacy(const RawFunctionSlice& slice,
                                            mmir::DeviceFunction& dev_fn, Fp64Policy fp64_policy,
                                            std::string* out_detail) {
  dev_fn.name = slice.name;
  dev_fn.explicit_template_params = slice.template_params;
  if (slice.return_type == "void") {
    dev_fn.returns_void = true;
  } else {
    const std::optional<DataType> ret_type = ResolveCudaType(slice.return_type);
    if (ret_type.has_value()) {
      if (ret_type->scalar == ScalarType::kFloat64 && fp64_policy == Fp64Policy::kOff) {
        if (out_detail != nullptr) {
          *out_detail = "__device__ function '" + slice.name + "' returns double";
        }
        return DiagnosticCode::kNativeFp64Unsupported;
      }
      dev_fn.return_type = *ret_type;
    } else if (!slice.return_type.empty()) {
      dev_fn.custom_return_type = slice.return_type;
    } else {
      if (out_detail != nullptr) {
        *out_detail = "unsupported return type in __device__ function '" + slice.name + "'";
      }
      return DiagnosticCode::kUnsupportedParameterType;
    }
  }

  const DiagnosticCode param_status =
      ParseParameterList(slice.parameter_list, &dev_fn.parameters, fp64_policy,
                         /*is_device_fn=*/true, slice.template_type_names, out_detail);
  if (param_status != DiagnosticCode::kOk) {
    return param_status;
  }

  return ExtractSharedMemoryAndLowerBody(slice.body, &dev_fn.shared_allocations,
                                         &dev_fn.lowered_body, dev_fn.parameters, fp64_policy,
                                         out_detail);
}

DiagnosticCode PopulateKernelFunctionLegacy(const RawFunctionSlice& slice,
                                            mmir::KernelFunction& kernel_fn,
                                            Fp64Policy fp64_policy, std::string* out_detail) {
  kernel_fn.name = slice.name;
  kernel_fn.msl_name = slice.name;
  kernel_fn.explicit_template_params = slice.template_params;

  const DiagnosticCode param_status =
      ParseParameterList(slice.parameter_list, &kernel_fn.parameters, fp64_policy,
                         /*is_device_fn=*/false, slice.template_type_names, out_detail);
  if (param_status != DiagnosticCode::kOk) {
    return param_status;
  }

  return ExtractSharedMemoryAndLowerBody(slice.body, &kernel_fn.shared_allocations,
                                         &kernel_fn.lowered_body, kernel_fn.parameters, fp64_policy,
                                         out_detail);
}

TranslationResult TranslateCudaToMslLegacyImpl(std::string_view source,
                                               [[maybe_unused]] const TranslationOptions& options) {
  std::string detail;
  std::vector<RawFunctionSlice> slices;
  const DiagnosticCode extract_status = ExtractFunctionsFromSource(source, &slices);
  if (extract_status != DiagnosticCode::kOk) {
    return Failure(extract_status, detail);
  }

  mmir::Module module;
  module.fp64_policy = options.fp64_policy;
  ExtractMacros(source, &module.macro_defs);
  ExtractCooperativeGroupsInfo(source, &module.uses_cooperative_groups,
                               &module.cg_namespace_aliases);

  std::vector<std::string> unresolved_includes;
  ExtractIncludes(source, &unresolved_includes);
  if (!unresolved_includes.empty()) {
    std::string header_list;
    for (const std::string& inc : unresolved_includes) {
      const std::size_t q1 = inc.find('"');
      const std::size_t q2 = (q1 == std::string::npos) ? std::string::npos : inc.find('"', q1 + 1);
      const std::string name =
          (q1 != std::string::npos && q2 != std::string::npos) ? inc.substr(q1, q2 - q1 + 1) : inc;
      if (!header_list.empty()) {
        header_list += ", ";
      }
      header_list += name;
    }
    module.warnings.emplace_back(
        "Unresolved local header(s) in standalone/Wasm mode: " + header_list +
        " — device functions or types from those headers must be inlined or compiled with native "
        "mudac -I <dir>.");
  }

  std::vector<mmir::MutableConstantBinding> mutable_const_list;
  const DiagnosticCode const_status = ExtractConstantGlobals(
      source, &module.constant_decls, &mutable_const_list, options.fp64_policy, &detail);
  if (const_status != DiagnosticCode::kOk) {
    return Failure(const_status, detail);
  }

  for (const RawFunctionSlice& slice : slices) {
    if (slice.kind == QualifierKind::kDevice) {
      mmir::DeviceFunction dev_fn;
      const DiagnosticCode status =
          PopulateDeviceFunctionLegacy(slice, dev_fn, options.fp64_policy, &detail);
      if (status != DiagnosticCode::kOk) {
        return Failure(status, detail);
      }
      module.device_functions.push_back(std::move(dev_fn));
    } else {
      mmir::KernelFunction kernel_fn;
      const DiagnosticCode status =
          PopulateKernelFunctionLegacy(slice, kernel_fn, options.fp64_policy, &detail);
      if (status != DiagnosticCode::kOk) {
        return Failure(status, detail);
      }
      module.kernels.push_back(std::move(kernel_fn));
    }
  }

  // Call-graph propagation for builtins, hoisted __shared__, and mutable __constant__.
  std::unordered_set<std::string> device_names;
  for (const auto& fn : module.device_functions) {
    device_names.insert(fn.name);
  }
  std::unordered_map<std::string, mmir::MutableConstantBinding> mutable_const_map;
  std::unordered_set<std::string> mutable_const_names;
  for (const auto& mc : mutable_const_list) {
    mutable_const_names.insert(mc.name);
    mutable_const_map.emplace(mc.name, mc);
  }

  bool any_sub32_tile = false;
  std::vector<BodyScanInfo> device_scans;
  device_scans.reserve(module.device_functions.size());
  for (auto& fn : module.device_functions) {
    BodyScanInfo scan = ScanLegacyBody(fn.lowered_body, device_names, mutable_const_names);
    if (scan.uses_warp_size) {
      module.uses_warp_size = true;
    }
    if (scan.uses_sub32_tile) {
      any_sub32_tile = true;
    }
    fn.required_builtins = scan.builtins;
    for (const std::string& mc_name : scan.mutable_const_refs) {
      (void)AppendUniqueMc(&fn.mutable_constants, mutable_const_map.at(mc_name));
    }
    for (const auto& sa : fn.shared_allocations) {
      mmir::HoistedSharedParam hp;
      hp.mangled_name = "__muda_smem_" + fn.name + "_" + sa.name;
      hp.local_name = sa.name;
      hp.alloc = sa;
      hp.is_own = true;
      fn.hoisted_shared.push_back(std::move(hp));
    }
    device_scans.push_back(std::move(scan));
  }

  std::unordered_map<std::string, mmir::DeviceFunction*> device_mut_map;
  for (auto& fn : module.device_functions) {
    device_mut_map[fn.name] = &fn;
  }

  const std::size_t max_iters = module.device_functions.size() + 2;
  for (std::size_t iter = 0; iter < max_iters; ++iter) {
    bool changed = false;
    for (std::size_t i = 0; i < module.device_functions.size(); ++i) {
      auto& caller = module.device_functions[i];
      for (const std::string& cname : device_scans[i].callees) {
        if (cname == caller.name) {
          continue;
        }
        auto cit = device_mut_map.find(cname);
        if (cit == device_mut_map.end()) {
          continue;
        }
        const auto& callee = *cit->second;
        const std::uint32_t merged = caller.required_builtins | callee.required_builtins;
        if (merged != caller.required_builtins) {
          caller.required_builtins = merged;
          changed = true;
        }
        for (const auto& mc : callee.mutable_constants) {
          if (AppendUniqueMc(&caller.mutable_constants, mc)) {
            changed = true;
          }
        }
        for (const auto& hp : callee.hoisted_shared) {
          if (AppendUniqueHoisted(&caller.hoisted_shared, hp)) {
            changed = true;
          }
        }
      }
    }
    if (!changed) {
      break;
    }
  }

  std::unordered_map<std::string, const mmir::DeviceFunction*> device_const_map;
  for (const auto& fn : module.device_functions) {
    device_const_map[fn.name] = &fn;
  }

  for (auto& fn : module.device_functions) {
    fn.lowered_body = RewriteLegacyCallSites(fn.lowered_body, device_const_map);
  }

  for (auto& kernel_fn : module.kernels) {
    const BodyScanInfo kscan =
        ScanLegacyBody(kernel_fn.lowered_body, device_names, mutable_const_names);
    if (kscan.uses_warp_size) {
      module.uses_warp_size = true;
    }
    if (kscan.uses_sub32_tile) {
      any_sub32_tile = true;
    }
    kernel_fn.required_builtins = kscan.builtins;
    for (const std::string& mc_name : kscan.mutable_const_refs) {
      (void)AppendUniqueMc(&kernel_fn.mutable_constants, mutable_const_map.at(mc_name));
    }
    for (const std::string& cname : kscan.callees) {
      auto cit = device_const_map.find(cname);
      if (cit == device_const_map.end()) {
        continue;
      }
      const auto& callee = *cit->second;
      kernel_fn.required_builtins |= callee.required_builtins;
      for (const auto& mc : callee.mutable_constants) {
        (void)AppendUniqueMc(&kernel_fn.mutable_constants, mc);
      }
      for (const auto& hp : callee.hoisted_shared) {
        (void)AppendUniqueHoisted(&kernel_fn.hoisted_shared, hp);
      }
    }
    for (const auto& mc : kernel_fn.mutable_constants) {
      KernelParameter mp;
      mp.name = mc.name;
      mp.type = mc.element_type;
      mp.custom_type_name = mc.custom_type_name;
      mp.binding_kind = ParameterBindingKind::kBufferPointer;
      mp.address_space = AddressSpace::kConstant;
      mp.access = AccessQualifier::kReadOnly;
      mp.is_mutable_constant = true;
      mp.is_reference = !mc.is_array;
      mp.buffer_index = kernel_fn.parameters.size();
      kernel_fn.parameters.push_back(std::move(mp));
    }
    kernel_fn.lowered_body = RewriteLegacyCallSites(kernel_fn.lowered_body, device_const_map);
  }

  if (any_sub32_tile) {
    module.warnings.emplace_back(
        "Sub-32 cooperative_groups::tiled_partition detected: Metal has no masked sub-SIMD "
        "execution barrier; sync() uses a Metal 3.2 SIMD-scoped memory fence "
        "(atomic_thread_fence) instead of a divergent barrier.");
  }

  const DiagnosticCode verify_status = mmir::VerifyModule(module);
  if (verify_status != DiagnosticCode::kOk) {
    return Failure(verify_status, detail);
  }

  TranslationResult result;
  result.code = DiagnosticCode::kOk;
  result.warnings = module.warnings;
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
                                       [[maybe_unused]] const TranslationOptions& options) {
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
