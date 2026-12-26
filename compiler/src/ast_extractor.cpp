/**
 * @file ast_extractor.cpp
 * @brief Lexical scanning and AST function slice extraction for CUDA sources.
 */

#include "ast_extractor.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "type_table.hpp"

namespace muda::compiler {

std::string_view Trim(std::string_view text) noexcept {
  while (!text.empty() && IsSpace(text.front())) {
    text.remove_prefix(1);
  }
  while (!text.empty() && IsSpace(text.back())) {
    text.remove_suffix(1);
  }
  return text;
}

std::string NormalizeSpace(std::string_view text) {
  std::string result;
  result.reserve(text.size());
  bool in_space = false;
  for (char ch : text) {
    if (IsSpace(ch)) {
      if (!in_space && !result.empty()) {
        result.push_back(' ');
        in_space = true;
      }
      continue;
    }
    result.push_back(ch);
    in_space = false;
  }
  while (!result.empty() && IsSpace(result.back())) {
    result.pop_back();
  }
  return result;
}

std::size_t FindMatching(std::string_view text, std::size_t open, char open_char,
                         char close_char) noexcept {
  int depth = 0;
  bool in_line_comment = false;
  bool in_block_comment = false;
  bool in_string = false;
  bool in_char = false;

  for (std::size_t index = open; index < text.size(); ++index) {
    const char ch = text[index];
    const char next = (index + 1 < text.size()) ? text[index + 1] : '\0';

    if (in_line_comment) {
      if (ch == '\n')
        in_line_comment = false;
      continue;
    }
    if (in_block_comment) {
      if (ch == '*' && next == '/') {
        in_block_comment = false;
        ++index;
      }
      continue;
    }
    if (in_string) {
      if (ch == '\\')
        ++index;
      else if (ch == '"')
        in_string = false;
      continue;
    }
    if (in_char) {
      if (ch == '\\')
        ++index;
      else if (ch == '\'')
        in_char = false;
      continue;
    }

    if (ch == '/' && next == '/') {
      in_line_comment = true;
      ++index;
      continue;
    }
    if (ch == '/' && next == '*') {
      in_block_comment = true;
      ++index;
      continue;
    }
    if (ch == '"') {
      in_string = true;
      continue;
    }
    if (ch == '\'') {
      in_char = true;
      continue;
    }

    if (ch == open_char) {
      ++depth;
    } else if (ch == close_char) {
      --depth;
      if (depth == 0)
        return index;
    }
  }
  return std::string_view::npos;
}

std::vector<std::string_view> SplitParameters(std::string_view text) {
  std::vector<std::string_view> parameters;
  int paren_depth = 0;
  int template_depth = 0;
  std::size_t start = 0;

  for (std::size_t index = 0; index < text.size(); ++index) {
    const char ch = text[index];
    if (ch == '(')
      ++paren_depth;
    else if (ch == ')')
      --paren_depth;
    else if (ch == '<')
      ++template_depth;
    else if (ch == '>')
      --template_depth;
    else if (ch == ',' && paren_depth == 0 && template_depth == 0) {
      std::string_view slice = Trim(text.substr(start, index - start));
      if (!slice.empty())
        parameters.push_back(slice);
      start = index + 1;
    }
  }

  std::string_view trailing = Trim(text.substr(start));
  if (!trailing.empty())
    parameters.push_back(trailing);
  return parameters;
}

void RemoveIdentifier(std::string& text, std::string_view identifier) {
  std::size_t pos = 0;
  while ((pos = text.find(identifier, pos)) != std::string::npos) {
    const bool left_ok = (pos == 0) || !IsIdentifierChar(text[pos - 1]);
    const std::size_t right = pos + identifier.size();
    const bool right_ok = (right >= text.size()) || !IsIdentifierChar(text[right]);
    if (left_ok && right_ok) {
      text.erase(pos, identifier.size());
    } else {
      pos = right;
    }
  }
}

namespace {

std::size_t SkipNonCode(std::string_view text, std::size_t index) noexcept {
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

bool IsValidCustomTypeName(std::string_view name) noexcept {
  if (name.empty() || (!IsIdentifierStart(name.front()) && name.front() != ':')) {
    return false;
  }
  for (char ch : name) {
    if (!IsIdentifierChar(ch) && ch != ':' && ch != '<' && ch != '>' && ch != ',' && !IsSpace(ch)) {
      return false;
    }
  }
  return true;
}

std::string NormalizeCooperativeGroupType(std::string_view spelling) {
  const std::size_t colon = spelling.rfind("::");
  if (colon != std::string_view::npos) {
    const std::string_view tail = spelling.substr(colon + 2);
    if (tail == "thread_block" || tail == "thread_group" ||
        tail.starts_with("thread_block_tile")) {
      return "cooperative_groups::" + std::string(tail);
    }
  } else if (spelling == "thread_block" || spelling == "thread_group" ||
             spelling.starts_with("thread_block_tile")) {
    return "cooperative_groups::" + std::string(spelling);
  }
  return {};
}

bool ContainsTemplateTypeName(std::string_view type_name,
                              std::span<const std::string> template_type_names) noexcept {
  for (const std::string& tname : template_type_names) {
    if (type_name == tname) {
      return true;
    }
  }
  return false;
}

void ParseTemplateTypeNames(std::string_view template_params,
                            std::vector<std::string>* out_names) {
  if (out_names == nullptr) {
    return;
  }
  const std::vector<std::string_view> parts = SplitParameters(template_params);
  for (std::string_view part : parts) {
    std::string_view trimmed = Trim(part);
    const std::size_t eq = trimmed.find('=');
    if (eq != std::string_view::npos) {
      trimmed = Trim(trimmed.substr(0, eq));
    }
    std::size_t pos = 0;
    while (pos < trimmed.size() && IsSpace(trimmed[pos])) {
      ++pos;
    }
    const std::size_t kw_start = pos;
    while (pos < trimmed.size() && IsIdentifierChar(trimmed[pos])) {
      ++pos;
    }
    const std::string_view kw = trimmed.substr(kw_start, pos - kw_start);
    if (kw != "typename" && kw != "class") {
      continue;
    }
    while (pos < trimmed.size() && (IsSpace(trimmed[pos]) || trimmed[pos] == '.')) {
      ++pos;
    }
    const std::size_t id_start = pos;
    while (pos < trimmed.size() && IsIdentifierChar(trimmed[pos])) {
      ++pos;
    }
    if (pos > id_start) {
      out_names->emplace_back(trimmed.substr(id_start, pos - id_start));
    }
  }
}

std::string NormalizeMslConstantType(std::string_view raw_type, Fp64Policy fp64_policy,
                                     bool* out_fp64_err) {
  std::string cleaned = NormalizeSpace(raw_type);
  RemoveIdentifier(cleaned, "__constant__");
  RemoveIdentifier(cleaned, "static");
  RemoveIdentifier(cleaned, "const");
  RemoveIdentifier(cleaned, "volatile");
  RemoveIdentifier(cleaned, "constexpr");
  cleaned = NormalizeSpace(cleaned);
  if (const auto dt = ResolveCudaType(cleaned)) {
    if (dt->scalar == ScalarType::kFloat64 && fp64_policy == Fp64Policy::kOff) {
      if (out_fp64_err != nullptr) {
        *out_fp64_err = true;
      }
      return {};
    }
    return std::string(MslTypeName(*dt));
  }
  if (IsValidCustomTypeName(cleaned)) {
    return cleaned;
  }
  return {};
}

}  // namespace

ParsedParameter ParseParameter(std::string_view text, std::size_t index, Fp64Policy fp64_policy,
                               bool is_device_fn, std::span<const std::string> template_type_names,
                               std::string* out_detail) {
  const auto fail = [&](DiagnosticCode code, std::string msg) -> ParsedParameter {
    if (out_detail != nullptr && out_detail->empty()) {
      *out_detail = msg;
    }
    return {.code = code, .parameter = {}, .detail = std::move(msg)};
  };

  const std::string normalized = NormalizeSpace(text);
  if (normalized.empty()) {
    return fail(DiagnosticCode::kEmptyKernelParameter, "empty parameter");
  }
  if (normalized.find("(*") != std::string::npos) {
    return fail(DiagnosticCode::kFunctionPointerUnsupported,
                "function pointer parameter: " + normalized);
  }

  const std::size_t bracket_pos = normalized.find('[');
  const std::size_t eq_pos = normalized.find('=');
  const bool is_array =
      bracket_pos != std::string::npos && (eq_pos == std::string::npos || bracket_pos < eq_pos);

  std::size_t declaration_end = normalized.size();
  if (bracket_pos != std::string::npos && bracket_pos < declaration_end) {
    declaration_end = bracket_pos;
  }
  if (eq_pos != std::string::npos && eq_pos < declaration_end) {
    declaration_end = eq_pos;
  }

  const std::string declaration =
      NormalizeSpace(std::string_view(normalized).substr(0, declaration_end));
  std::size_t name_end = declaration.size();
  while (name_end > 0 && !IsIdentifierChar(declaration[name_end - 1])) {
    --name_end;
  }
  std::size_t name_start = name_end;
  while (name_start > 0 && IsIdentifierChar(declaration[name_start - 1])) {
    --name_start;
  }
  if (name_start == name_end) {
    return fail(DiagnosticCode::kMissingParameterName, "missing parameter name in: " + normalized);
  }

  KernelParameter parameter;
  parameter.name = declaration.substr(name_start, name_end - name_start);
  parameter.buffer_index = index;

  std::string type_spelling = declaration.substr(0, name_start);
  const bool is_pointer = is_array || (type_spelling.find('*') != std::string::npos);
  const bool is_reference = !is_pointer && (type_spelling.find('&') != std::string::npos);
  const bool is_const = type_spelling.find("const") != std::string::npos;

  parameter.is_reference = is_reference;
  parameter.binding_kind =
      is_pointer ? ParameterBindingKind::kBufferPointer : ParameterBindingKind::kConstantValue;
  if (is_pointer) {
    parameter.address_space = AddressSpace::kDevice;
    parameter.access = is_const ? AccessQualifier::kReadOnly : AccessQualifier::kReadWrite;
  } else if (is_reference) {
    parameter.address_space = AddressSpace::kThread;
    parameter.access = is_const ? AccessQualifier::kReadOnly : AccessQualifier::kReadWrite;
  } else {
    parameter.address_space = AddressSpace::kConstant;
    parameter.access = AccessQualifier::kReadOnly;
  }

  type_spelling.erase(std::remove(type_spelling.begin(), type_spelling.end(), '*'),
                      type_spelling.end());
  type_spelling.erase(std::remove(type_spelling.begin(), type_spelling.end(), '&'),
                      type_spelling.end());
  RemoveIdentifier(type_spelling, "const");
  RemoveIdentifier(type_spelling, "volatile");
  RemoveIdentifier(type_spelling, "__restrict__");
  RemoveIdentifier(type_spelling, "__restrict");
  RemoveIdentifier(type_spelling, "restrict");
  RemoveIdentifier(type_spelling, "struct");
  RemoveIdentifier(type_spelling, "class");
  RemoveIdentifier(type_spelling, "enum");

  const std::string clean_type = NormalizeSpace(type_spelling);
  if (const std::optional<DataType> resolved_type = ResolveCudaType(clean_type)) {
    if (resolved_type->scalar == ScalarType::kFloat64 && fp64_policy == Fp64Policy::kOff) {
      return fail(DiagnosticCode::kNativeFp64Unsupported,
                  "double parameter '" + parameter.name + "' requires --muda-fp64");
    }
    parameter.type = *resolved_type;
    return {DiagnosticCode::kOk, std::move(parameter), {}};
  }

  const std::string cg_type = NormalizeCooperativeGroupType(clean_type);
  if (!cg_type.empty()) {
    parameter.custom_type_name = cg_type;
    parameter.custom_byte_size = 8u;
    return {DiagnosticCode::kOk, std::move(parameter), {}};
  }

  if (ContainsTemplateTypeName(clean_type, template_type_names) ||
      (is_device_fn && IsValidCustomTypeName(clean_type)) ||
      IsValidCustomTypeName(clean_type)) {
    if (clean_type.empty()) {
      return fail(DiagnosticCode::kUnsupportedParameterType,
                  "unsupported parameter type in: " + normalized);
    }
    parameter.custom_type_name = clean_type;
    if (!is_pointer && !is_reference) {
      parameter.custom_byte_size = 4u;
    }
    return {DiagnosticCode::kOk, std::move(parameter), {}};
  }

  return fail(DiagnosticCode::kUnsupportedParameterType,
              "unsupported parameter type '" + clean_type + "' for '" + parameter.name + "'");
}

DiagnosticCode ParseParameterList(std::string_view parameter_list,
                                  std::vector<KernelParameter>* out_params,
                                  Fp64Policy fp64_policy, bool is_device_fn,
                                  std::span<const std::string> template_type_names,
                                  std::string* out_detail) {
  if (out_params == nullptr) {
    return DiagnosticCode::kEmptyKernelParameter;
  }
  out_params->clear();
  const std::vector<std::string_view> slices = SplitParameters(parameter_list);
  for (std::size_t index = 0; index < slices.size(); ++index) {
    ParsedParameter parsed =
        ParseParameter(slices[index], index, fp64_policy, is_device_fn, template_type_names,
                       out_detail);
    if (parsed.code != DiagnosticCode::kOk) {
      return parsed.code;
    }
    out_params->push_back(std::move(parsed.parameter));
  }
  return DiagnosticCode::kOk;
}

namespace {

DiagnosticCode ParseSharedMemoryDecl(std::string_view decl_text, bool is_extern,
                                     mmir::SharedAllocation* out_alloc, Fp64Policy fp64_policy) {
  const std::size_t bracket_open = decl_text.find('[');
  const std::size_t bracket_close = decl_text.rfind(']');
  if (bracket_open == std::string_view::npos || bracket_close == std::string_view::npos ||
      bracket_close < bracket_open) {
    return DiagnosticCode::kInvalidSharedMemoryDeclaration;
  }

  const std::string_view count_expr =
      Trim(decl_text.substr(bracket_open + 1, bracket_close - bracket_open - 1));
  if (is_extern && !count_expr.empty()) {
    return DiagnosticCode::kInvalidSharedMemoryDeclaration;
  }
  if (!is_extern && count_expr.empty()) {
    return DiagnosticCode::kInvalidSharedMemoryDeclaration;
  }

  const std::string_view type_and_name = Trim(decl_text.substr(0, bracket_open));
  std::size_t name_end = type_and_name.size();
  while (name_end > 0 && IsSpace(type_and_name[name_end - 1])) {
    --name_end;
  }
  std::size_t name_start = name_end;
  while (name_start > 0 && IsIdentifierChar(type_and_name[name_start - 1])) {
    --name_start;
  }
  if (name_start == name_end) {
    return DiagnosticCode::kInvalidSharedMemoryDeclaration;
  }

  const std::string type_str = NormalizeSpace(type_and_name.substr(0, name_start));
  out_alloc->name = std::string(type_and_name.substr(name_start, name_end - name_start));
  out_alloc->count_expression = std::string(count_expr);
  out_alloc->is_dynamic = is_extern;

  if (const std::optional<DataType> elem_type = ResolveCudaType(type_str)) {
    if (elem_type->scalar == ScalarType::kFloat64 && fp64_policy == Fp64Policy::kOff) {
      return DiagnosticCode::kNativeFp64Unsupported;
    }
    out_alloc->element_type = *elem_type;
    return DiagnosticCode::kOk;
  }
  if (IsValidCustomTypeName(type_str)) {
    out_alloc->custom_type_name = type_str;
    return DiagnosticCode::kOk;
  }
  return DiagnosticCode::kUnsupportedParameterType;
}

void CleanReturnType(std::string& return_type) {
  RemoveIdentifier(return_type, "__host__");
  RemoveIdentifier(return_type, "__device__");
  RemoveIdentifier(return_type, "__forceinline__");
  RemoveIdentifier(return_type, "__noinline__");
  RemoveIdentifier(return_type, "inline");
  RemoveIdentifier(return_type, "static");
  RemoveIdentifier(return_type, "constexpr");
  return_type = NormalizeSpace(return_type);
}

std::string LowerExpression(std::string_view expr) {
  std::string result;
  result.reserve(expr.size() + 16);
  for (std::size_t i = 0; i < expr.size();) {
    if (!IsIdentifierStart(expr[i])) {
      result.push_back(expr[i]);
      ++i;
      continue;
    }
    const std::size_t start = i;
    ++i;
    while (i < expr.size() && IsIdentifierChar(expr[i])) {
      ++i;
    }
    const std::string_view word = expr.substr(start, i - start);
    const std::string_view builtin_rep = BuiltinReplacement(word);
    std::size_t next = i;
    while (next < expr.size() && IsSpace(expr[next])) {
      ++next;
    }
    if (!builtin_rep.empty() && next < expr.size() && expr[next] == '.') {
      std::size_t axis = next + 1;
      while (axis < expr.size() && IsSpace(expr[axis])) {
        ++axis;
      }
      if (axis < expr.size() && (expr[axis] == 'x' || expr[axis] == 'y' || expr[axis] == 'z')) {
        result.append(builtin_rep);
        result.push_back('.');
        result.push_back(expr[axis]);
        i = axis + 1;
        continue;
      }
    }
    if (word == "__half") {
      result.append("half");
      continue;
    }
    if (word == "__half2") {
      result.append("half2");
      continue;
    }
    if ((word == "__ldg" || word == "__fdividef" || word == "__frcp_rn" || word == "__mul24" ||
         word == "__umul24" || word == "expm1f" || word == "log1pf" || word == "hypotf" ||
         word == "sincosf") &&
        next < expr.size() && expr[next] == '(') {
      const std::size_t close = FindMatching(expr, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::vector<std::string_view> args =
            SplitParameters(expr.substr(next + 1, close - next - 1));
        if (word == "__ldg" && !args.empty()) {
          result.append("(*(" + LowerExpression(args[0]) + "))");
          i = close + 1;
          continue;
        }
        if (word == "__fdividef" && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") / (" + LowerExpression(args[1]) + "))");
          i = close + 1;
          continue;
        }
        if (word == "__frcp_rn" && !args.empty()) {
          result.append("(1.0f / (" + LowerExpression(args[0]) + "))");
          i = close + 1;
          continue;
        }
        if ((word == "__mul24" || word == "__umul24") && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") * (" + LowerExpression(args[1]) + "))");
          i = close + 1;
          continue;
        }
        if (word == "expm1f" && !args.empty()) {
          result.append("(exp(" + LowerExpression(args[0]) + ") - 1.0f)");
          i = close + 1;
          continue;
        }
        if (word == "log1pf" && !args.empty()) {
          result.append("log(1.0f + (" + LowerExpression(args[0]) + "))");
          i = close + 1;
          continue;
        }
        if (word == "hypotf" && args.size() >= 2) {
          result.append("length(float2(" + LowerExpression(args[0]) + ", " +
                        LowerExpression(args[1]) + "))");
          i = close + 1;
          continue;
        }
        if (word == "sincosf" && args.size() >= 3) {
          result.append("([&](float __x, auto __s, auto __c) { *__s = sin(__x); *__c = cos(__x); }(" +
                        LowerExpression(args[0]) + ", " + LowerExpression(args[1]) + ", " +
                        LowerExpression(args[2]) + "))");
          i = close + 1;
          continue;
        }
      }
    }
    if (word == "this_thread_block" && next < expr.size() && expr[next] == '(') {
      const std::size_t close = FindMatching(expr, next, '(', ')');
      if (close != std::string_view::npos && Trim(expr.substr(next + 1, close - next - 1)).empty()) {
        result.append("this_thread_block(threads_per_threadgroup, thread_position_in_threadgroup)");
        i = close + 1;
        continue;
      }
    }
    const std::string_view math_rep = MathIntrinsicReplacement(word);
    if (!math_rep.empty() && next < expr.size() && expr[next] == '(') {
      result.append(math_rep);
      continue;
    }
    result.append(word);
  }
  return result;
}

std::string_view ExtractBaseIdentifier(std::string_view expr) {
  std::string_view trimmed = Trim(expr);
  if (!trimmed.empty() && trimmed.front() == '&') {
    trimmed = Trim(trimmed.substr(1));
  }
  std::size_t start = 0;
  while (start < trimmed.size() && !IsIdentifierStart(trimmed[start])) {
    ++start;
  }
  std::size_t end = start;
  while (end < trimmed.size() && IsIdentifierChar(trimmed[end])) {
    ++end;
  }
  return (end > start) ? trimmed.substr(start, end - start) : std::string_view{};
}

struct AtomicTargetInfo {
  std::string_view addr_space = "device";
  std::string_view atomic_type = "atomic_int";
  bool is_float = false;
};

AtomicTargetInfo ResolveAtomicTarget(std::string_view addr_expr, std::string_view val_expr,
                                     const std::vector<mmir::SharedAllocation>* shared_allocs,
                                     std::span<const KernelParameter> parameters) {
  const std::string_view base_id = ExtractBaseIdentifier(addr_expr);
  AtomicTargetInfo info;

  bool found = false;
  if (shared_allocs != nullptr) {
    for (const auto& alloc : *shared_allocs) {
      if (alloc.name == base_id) {
        info.addr_space = "threadgroup";
        info.is_float = (alloc.element_type.scalar == ScalarType::kFloat32);
        const bool is_uint = (alloc.element_type.scalar == ScalarType::kUInt32 ||
                              alloc.element_type.scalar == ScalarType::kUInt64);
        const bool is_64bit = (alloc.element_type.scalar == ScalarType::kInt64 ||
                               alloc.element_type.scalar == ScalarType::kUInt64);
        info.atomic_type = is_64bit ? (is_uint ? "atomic_ulong" : "atomic_long")
                                    : (is_uint ? "atomic_uint" : "atomic_int");
        found = true;
        break;
      }
    }
  }

  if (!found) {
    for (const auto& param : parameters) {
      if (param.name == base_id) {
        info.addr_space = "device";
        info.is_float = (param.type.scalar == ScalarType::kFloat32);
        const bool is_uint =
            (param.type.scalar == ScalarType::kUInt32 || param.type.scalar == ScalarType::kUInt64);
        const bool is_64bit =
            (param.type.scalar == ScalarType::kInt64 || param.type.scalar == ScalarType::kUInt64);
        info.atomic_type = is_64bit ? (is_uint ? "atomic_ulong" : "atomic_long")
                                    : (is_uint ? "atomic_uint" : "atomic_int");
        found = true;
        break;
      }
    }
  }

  if (!found) {
    info.addr_space = "device";
    if (val_expr.find('.') != std::string_view::npos ||
        (!val_expr.empty() && (val_expr.back() == 'f' || val_expr.back() == 'F'))) {
      info.is_float = true;
      info.atomic_type = "atomic_uint";
    } else if (!val_expr.empty() && (val_expr.back() == 'u' || val_expr.back() == 'U')) {
      info.atomic_type = "atomic_uint";
    } else {
      info.atomic_type = "atomic_int";
    }
  }

  return info;
}

}  // namespace

DiagnosticCode ExtractSharedMemoryAndLowerBody(std::string_view raw_body,
                                               std::vector<mmir::SharedAllocation>* out_shared,
                                               std::string* out_lowered_body,
                                               std::span<const KernelParameter> parameters,
                                               Fp64Policy fp64_policy, std::string* out_detail) {
  std::string body_without_shared;
  body_without_shared.reserve(raw_body.size());

  std::size_t cursor = 0;
  while (cursor < raw_body.size()) {
    const std::size_t skipped = SkipNonCode(raw_body, cursor);
    if (skipped > cursor) {
      body_without_shared.append(raw_body.substr(cursor, skipped - cursor));
      cursor = skipped;
      continue;
    }
    if (IsIdentifierStart(raw_body[cursor])) {
      const std::size_t word_start = cursor;
      std::size_t word_end = cursor + 1;
      while (word_end < raw_body.size() && IsIdentifierChar(raw_body[word_end])) {
        ++word_end;
      }
      const std::string_view first_word = raw_body.substr(word_start, word_end - word_start);

      bool is_extern_shared = false;
      std::size_t after_shared = word_end;
      if (first_word == "extern") {
        std::size_t next = word_end;
        while (next < raw_body.size() && IsSpace(raw_body[next]))
          ++next;
        std::size_t next_end = next;
        while (next_end < raw_body.size() && IsIdentifierChar(raw_body[next_end]))
          ++next_end;
        if (raw_body.substr(next, next_end - next) == "__shared__") {
          is_extern_shared = true;
          after_shared = next_end;
        }
      }

      if (first_word == "__shared__" || is_extern_shared) {
        if (out_shared == nullptr) {
          if (out_detail != nullptr) {
            *out_detail = "__shared__ declaration not permitted in this scope";
          }
          return DiagnosticCode::kUnsupportedConstruct;
        }
        const std::size_t semi = raw_body.find(';', after_shared);
        if (semi == std::string_view::npos) {
          if (out_detail != nullptr) {
            *out_detail = "unterminated __shared__ declaration";
          }
          return DiagnosticCode::kInvalidSharedMemoryDeclaration;
        }

        const std::string_view decl_chunk = Trim(raw_body.substr(after_shared, semi - after_shared));
        const std::vector<std::string_view> var_parts = SplitParameters(decl_chunk);
        if (var_parts.empty()) {
          return DiagnosticCode::kInvalidSharedMemoryDeclaration;
        }
        // Extract shared element type prefix for multi-variable declarations: float a[32], b[32]
        std::string shared_type_prefix;
        for (std::size_t vp = 0; vp < var_parts.size(); ++vp) {
          std::string part_str;
          const std::string_view part = Trim(var_parts[vp]);
          if (vp == 0) {
            part_str = std::string(part);
            const std::size_t bp = part.find('[');
            if (bp != std::string_view::npos) {
              const std::string_view tn = Trim(part.substr(0, bp));
              std::size_t ne = tn.size();
              while (ne > 0 && IsSpace(tn[ne - 1])) --ne;
              std::size_t ns = ne;
              while (ns > 0 && IsIdentifierChar(tn[ns - 1])) --ns;
              shared_type_prefix = NormalizeSpace(tn.substr(0, ns));
            }
          } else {
            part_str = shared_type_prefix + " " + std::string(part);
          }
          mmir::SharedAllocation alloc;
          const auto diag = ParseSharedMemoryDecl(part_str, is_extern_shared, &alloc, fp64_policy);
          if (diag != DiagnosticCode::kOk) {
            if (out_detail != nullptr) {
              *out_detail = "invalid __shared__ declaration: " + part_str;
            }
            return diag;
          }
          out_shared->push_back(std::move(alloc));
        }

        cursor = semi + 1;
        continue;
      }
    }
    body_without_shared.push_back(raw_body[cursor]);
    ++cursor;
  }

  std::string result;
  const std::string_view body = Trim(body_without_shared);
  result.reserve(body.size() + 64);

  for (std::size_t index = 0; index < body.size();) {
    const std::size_t skipped = SkipNonCode(body, index);
    if (skipped > index) {
      result.append(body.substr(index, skipped - index));
      index = skipped;
      continue;
    }
    if (body[index] == '<' && index + 2 < body.size() && body[index + 1] == '<' &&
        body[index + 2] == '<') {
      if (out_detail != nullptr) {
        *out_detail = "dynamic parallelism <<<...>>> inside device code is not supported";
      }
      return DiagnosticCode::kDynamicParallelismUnsupported;
    }
    if (!IsIdentifierStart(body[index])) {
      result.push_back(body[index]);
      ++index;
      continue;
    }

    const std::size_t start = index;
    ++index;
    while (index < body.size() && IsIdentifierChar(body[index]))
      ++index;
    const std::string_view word = body.substr(start, index - start);

    if (word == "__managed__" || word == "printf") {
      if (out_detail != nullptr) {
        *out_detail = "unsupported device construct: " + std::string(word);
      }
      return DiagnosticCode::kUnsupportedConstruct;
    }
    if (word == "double" || word == "double2" || word == "double3" || word == "double4") {
      if (fp64_policy == Fp64Policy::kOff) {
        return DiagnosticCode::kNativeFp64Unsupported;
      }
      if (word == "double") {
        result.append("muda_fp64");
      } else if (word == "double2") {
        result.append("muda_fp64_2");
      } else if (word == "double3") {
        result.append("muda_fp64_3");
      } else if (word == "double4") {
        result.append("muda_fp64_4");
      }
      continue;
    }

    const std::string_view builtin_rep = BuiltinReplacement(word);
    std::size_t next = index;
    while (next < body.size() && IsSpace(body[next]))
      ++next;

    if (!builtin_rep.empty() && next < body.size() && body[next] == '.') {
      std::size_t axis = next + 1;
      while (axis < body.size() && IsSpace(body[axis]))
        ++axis;
      if (axis < body.size() && (body[axis] == 'x' || body[axis] == 'y' || body[axis] == 'z')) {
        result.append(builtin_rep);
        result.push_back('.');
        result.push_back(body[axis]);
        index = axis + 1;
        continue;
      }
    }

    if (word == "this_thread_block" && next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos && Trim(body.substr(next + 1, close - next - 1)).empty()) {
        result.append("this_thread_block(threads_per_threadgroup, thread_position_in_threadgroup)");
        index = close + 1;
        continue;
      }
    }

    if (word == "__syncthreads" && next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        result.append("threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)");
        index = close + 1;
        continue;
      }
    }

    if (word == "__syncwarp" && next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        result.append("simdgroup_barrier(mem_flags::mem_none)");
        index = close + 1;
        continue;
      }
    }

    if ((word == "__threadfence" || word == "__threadfence_system") && next < body.size() &&
        body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        result.append("threadgroup_barrier(mem_flags::mem_device)");
        index = close + 1;
        continue;
      }
    }

    if (word == "__threadfence_block" && next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        result.append("threadgroup_barrier(mem_flags::mem_threadgroup)");
        index = close + 1;
        continue;
      }
    }

    if ((word == "__ldg" || word == "__fdividef" || word == "__frcp_rn" || word == "__mul24" ||
         word == "__umul24" || word == "expm1f" || word == "log1pf" || word == "hypotf" ||
         word == "sincosf") &&
        next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::vector<std::string_view> args =
            SplitParameters(body.substr(next + 1, close - next - 1));
        if (word == "__ldg" && !args.empty()) {
          result.append("(*(" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "__fdividef" && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") / (" + LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "__frcp_rn" && !args.empty()) {
          result.append("(1.0f / (" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if ((word == "__mul24" || word == "__umul24") && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") * (" + LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "expm1f" && !args.empty()) {
          result.append("(exp(" + LowerExpression(args[0]) + ") - 1.0f)");
          index = close + 1;
          continue;
        }
        if (word == "log1pf" && !args.empty()) {
          result.append("log(1.0f + (" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "hypotf" && args.size() >= 2) {
          result.append("length(float2(" + LowerExpression(args[0]) + ", " +
                        LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "sincosf" && args.size() >= 3) {
          result.append("([&](float __x, auto __s, auto __c) { *__s = sin(__x); *__c = cos(__x); }(" +
                        LowerExpression(args[0]) + ", " + LowerExpression(args[1]) + ", " +
                        LowerExpression(args[2]) + "))");
          index = close + 1;
          continue;
        }
      }
    }

    if ((word == "__shfl_sync" || word == "__shfl_down_sync" || word == "__shfl_up_sync" ||
         word == "__shfl_xor_sync" || word == "__ballot_sync" || word == "__any_sync" ||
         word == "__all_sync" || word == "__activemask" || word == "__ffs" || word == "__ffsll") &&
        next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::string_view arg_str = body.substr(next + 1, close - next - 1);
        const std::vector<std::string_view> args = SplitParameters(arg_str);
        if (word == "__shfl_sync" && args.size() >= 3) {
          result.append("simd_shuffle(");
          result.append(LowerExpression(args[1]));
          result.append(", static_cast<ushort>(");
          result.append(LowerExpression(args[2]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__shfl_down_sync" && args.size() >= 3) {
          result.append("simd_shuffle_down(");
          result.append(LowerExpression(args[1]));
          result.append(", static_cast<ushort>(");
          result.append(LowerExpression(args[2]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__shfl_up_sync" && args.size() >= 3) {
          result.append("simd_shuffle_up(");
          result.append(LowerExpression(args[1]));
          result.append(", static_cast<ushort>(");
          result.append(LowerExpression(args[2]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__shfl_xor_sync" && args.size() >= 3) {
          result.append("simd_shuffle_xor(");
          result.append(LowerExpression(args[1]));
          result.append(", static_cast<ushort>(");
          result.append(LowerExpression(args[2]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__ballot_sync" && args.size() >= 2) {
          result.append("static_cast<uint>(static_cast<ulong>(simd_ballot(");
          result.append(LowerExpression(args[1]));
          result.append(" != 0)))");
          index = close + 1;
          continue;
        }
        if (word == "__any_sync" && args.size() >= 2) {
          result.append("(simd_any(");
          result.append(LowerExpression(args[1]));
          result.append(" != 0) ? 1 : 0)");
          index = close + 1;
          continue;
        }
        if (word == "__all_sync" && args.size() >= 2) {
          result.append("(simd_all(");
          result.append(LowerExpression(args[1]));
          result.append(" != 0) ? 1 : 0)");
          index = close + 1;
          continue;
        }
        if (word == "__activemask") {
          result.append("static_cast<uint>(static_cast<ulong>(simd_ballot(true)))");
          index = close + 1;
          continue;
        }
        if (word == "__ffs" && !args.empty()) {
          result.append(
              "([&](auto __val) { return (__val == 0) ? 0 : static_cast<int>(ctz(__val) + 1u); }(");
          result.append(LowerExpression(args[0]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__ffsll" && !args.empty()) {
          result.append(
              "([&](auto __val) { return (__val == 0ull) ? 0 : static_cast<int>(ctz(__val) + 1u); "
              "}(");
          result.append(LowerExpression(args[0]));
          result.append("))");
          index = close + 1;
          continue;
        }
      }
    }

    if ((word == "__float2half" || word == "__half2float" || word == "__floats2half2_rn" ||
         word == "__float2half2_rn" || word == "__hadd" || word == "__hsub" || word == "__hmul" ||
         word == "__hadd2" || word == "__hsub2" || word == "__hmul2") &&
        next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::string_view arg_str = body.substr(next + 1, close - next - 1);
        const std::vector<std::string_view> args = SplitParameters(arg_str);
        if (word == "__float2half" && !args.empty()) {
          result.append("static_cast<half>(");
          result.append(LowerExpression(args[0]));
          result.append(")");
          index = close + 1;
          continue;
        }
        if (word == "__half2float" && !args.empty()) {
          result.append("static_cast<float>(");
          result.append(LowerExpression(args[0]));
          result.append(")");
          index = close + 1;
          continue;
        }
        if (word == "__floats2half2_rn" && args.size() >= 2) {
          result.append("half2(static_cast<half>(");
          result.append(LowerExpression(args[0]));
          result.append("), static_cast<half>(");
          result.append(LowerExpression(args[1]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if (word == "__float2half2_rn" && !args.empty()) {
          result.append("half2(static_cast<half>(");
          result.append(LowerExpression(args[0]));
          result.append("), static_cast<half>(");
          result.append(LowerExpression(args[0]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if ((word == "__hadd" || word == "__hadd2") && args.size() >= 2) {
          result.append("((");
          result.append(LowerExpression(args[0]));
          result.append(") + (");
          result.append(LowerExpression(args[1]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if ((word == "__hsub" || word == "__hsub2") && args.size() >= 2) {
          result.append("((");
          result.append(LowerExpression(args[0]));
          result.append(") - (");
          result.append(LowerExpression(args[1]));
          result.append("))");
          index = close + 1;
          continue;
        }
        if ((word == "__hmul" || word == "__hmul2") && args.size() >= 2) {
          result.append("((");
          result.append(LowerExpression(args[0]));
          result.append(") * (");
          result.append(LowerExpression(args[1]));
          result.append("))");
          index = close + 1;
          continue;
        }
      }
    }

    if ((word == "atomicAdd" || word == "atomicSub" || word == "atomicExch" ||
         word == "atomicMin" || word == "atomicMax" || word == "atomicAnd" || word == "atomicOr" ||
         word == "atomicXor" || word == "atomicInc" || word == "atomicDec" ||
         word == "atomicCAS") &&
        next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::string_view arg_str = body.substr(next + 1, close - next - 1);
        const std::vector<std::string_view> args = SplitParameters(arg_str);
        if (args.size() >= 2) {
          const AtomicTargetInfo target =
              ResolveAtomicTarget(args[0], args[1], out_shared, parameters);
          const std::string lowered_addr = LowerExpression(args[0]);
          const std::string lowered_val = LowerExpression(args[1]);

          if (word == "atomicAdd") {
            if (target.is_float) {
              result.append("([&](");
              result.append(target.addr_space);
              result.append(" auto* __a, float __v) { ");
              result.append(target.addr_space);
              result.append(" atomic_uint* __u = reinterpret_cast<");
              result.append(target.addr_space);
              result.append(
                  " atomic_uint*>(__a); uint __exp = atomic_load_explicit(__u, "
                  "memory_order_relaxed); while (!atomic_compare_exchange_weak_explicit(__u, "
                  "&__exp, as_type<uint>(as_type<float>(__exp) + __v), memory_order_relaxed, "
                  "memory_order_relaxed)) {} return as_type<float>(__exp); }(");
              result.append(lowered_addr);
              result.append(", ");
              result.append(lowered_val);
              result.append("))");
              index = close + 1;
              continue;
            }
            result.append("atomic_fetch_add_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicSub") {
            result.append("atomic_fetch_sub_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicExch") {
            if (target.is_float) {
              result.append("([&](");
              result.append(target.addr_space);
              result.append(" auto* __a, float __v) { ");
              result.append(target.addr_space);
              result.append(" atomic_uint* __u = reinterpret_cast<");
              result.append(target.addr_space);
              result.append(
                  " atomic_uint*>(__a); return as_type<float>(atomic_exchange_explicit(__u, "
                  "as_type<uint>(__v), memory_order_relaxed)); }(");
              result.append(lowered_addr);
              result.append(", ");
              result.append(lowered_val);
              result.append("))");
              index = close + 1;
              continue;
            }
            result.append("atomic_exchange_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicMin") {
            result.append("atomic_fetch_min_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicMax") {
            result.append("atomic_fetch_max_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicAnd") {
            result.append("atomic_fetch_and_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicOr") {
            result.append("atomic_fetch_or_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicXor") {
            result.append("atomic_fetch_xor_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("*>(");
            result.append(lowered_addr);
            result.append("), ");
            result.append(lowered_val);
            result.append(", memory_order_relaxed)");
            index = close + 1;
            continue;
          }

          if (word == "atomicInc") {
            result.append("([&](");
            result.append(target.addr_space);
            result.append(" auto* __a, auto __v) { ");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("* __u = reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append(
                "*>(__a); auto __exp = atomic_load_explicit(__u, memory_order_relaxed); while "
                "(true) { auto __desired = (__exp >= __v) ? 0u : (__exp + 1u); if "
                "(atomic_compare_exchange_weak_explicit(__u, &__exp, __desired, "
                "memory_order_relaxed, memory_order_relaxed)) { return __exp; } } }(");
            result.append(lowered_addr);
            result.append(", ");
            result.append(lowered_val);
            result.append("))");
            index = close + 1;
            continue;
          }

          if (word == "atomicDec") {
            result.append("([&](");
            result.append(target.addr_space);
            result.append(" auto* __a, auto __v) { ");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append("* __u = reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append(
                "*>(__a); auto __exp = atomic_load_explicit(__u, memory_order_relaxed); while "
                "(true) { auto __desired = ((__exp == 0u) || (__exp > __v)) ? __v : (__exp - 1u); "
                "if (atomic_compare_exchange_weak_explicit(__u, &__exp, __desired, "
                "memory_order_relaxed, memory_order_relaxed)) { return __exp; } } }(");
            result.append(lowered_addr);
            result.append(", ");
            result.append(lowered_val);
            result.append("))");
            index = close + 1;
            continue;
          }

          if (word == "atomicCAS" && args.size() >= 3) {
            const std::string lowered_cmp = LowerExpression(args[1]);
            const std::string lowered_desired = LowerExpression(args[2]);
            if (target.is_float) {
              result.append("([&](");
              result.append(target.addr_space);
              result.append(" auto* __p, float __cmp, float __v) { ");
              result.append(target.addr_space);
              result.append(" atomic_uint* __u = reinterpret_cast<");
              result.append(target.addr_space);
              result.append(
                  " atomic_uint*>(__p); uint __exp = as_type<uint>(__cmp); while "
                  "(!atomic_compare_exchange_weak_explicit(__u, &__exp, as_type<uint>(__v), "
                  "memory_order_relaxed, memory_order_relaxed)) { if (__exp != "
                  "as_type<uint>(__cmp)) { break; } } return as_type<float>(__exp); }(");
              result.append(lowered_addr);
              result.append(", ");
              result.append(lowered_cmp);
              result.append(", ");
              result.append(lowered_desired);
              result.append("))");
              index = close + 1;
              continue;
            }
            result.append("([&](");
            result.append(target.addr_space);
            result.append(
                " auto* __p, auto __cmp, auto __v) { auto __exp = __cmp; while "
                "(!atomic_compare_exchange_weak_explicit(reinterpret_cast<");
            result.append(target.addr_space);
            result.push_back(' ');
            result.append(target.atomic_type);
            result.append(
                "*>(__p), &__exp, __v, memory_order_relaxed, memory_order_relaxed)) { if (__exp != "
                "__cmp) { break; } } return __exp; }(");
            result.append(lowered_addr);
            result.append(", ");
            result.append(lowered_cmp);
            result.append(", ");
            result.append(lowered_desired);
            result.append("))");
            index = close + 1;
            continue;
          }
        }
      }
    }

    if (word == "__half") {
      result.append("half");
      continue;
    }
    if (word == "__half2") {
      result.append("half2");
      continue;
    }
    if ((word == "__ldg" || word == "__fdividef" || word == "__frcp_rn" || word == "__mul24" ||
         word == "__umul24" || word == "expm1f" || word == "log1pf" || word == "hypotf" ||
         word == "sincosf") &&
        next < body.size() && body[next] == '(') {
      const std::size_t close = FindMatching(body, next, '(', ')');
      if (close != std::string_view::npos) {
        const std::vector<std::string_view> args =
            SplitParameters(body.substr(next + 1, close - next - 1));
        if (word == "__ldg" && !args.empty()) {
          result.append("(*(" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "__fdividef" && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") / (" + LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "__frcp_rn" && !args.empty()) {
          result.append("(1.0f / (" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if ((word == "__mul24" || word == "__umul24") && args.size() >= 2) {
          result.append("((" + LowerExpression(args[0]) + ") * (" + LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "expm1f" && !args.empty()) {
          result.append("(exp(" + LowerExpression(args[0]) + ") - 1.0f)");
          index = close + 1;
          continue;
        }
        if (word == "log1pf" && !args.empty()) {
          result.append("log(1.0f + (" + LowerExpression(args[0]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "hypotf" && args.size() >= 2) {
          result.append("length(float2(" + LowerExpression(args[0]) + ", " +
                        LowerExpression(args[1]) + "))");
          index = close + 1;
          continue;
        }
        if (word == "sincosf" && args.size() >= 3) {
          result.append("([&](float __x, auto __s, auto __c) { *__s = sin(__x); *__c = cos(__x); }(" +
                        LowerExpression(args[0]) + ", " + LowerExpression(args[1]) + ", " +
                        LowerExpression(args[2]) + "))");
          index = close + 1;
          continue;
        }
      }
    }
    const std::string_view math_rep = MathIntrinsicReplacement(word);
    if (!math_rep.empty() && next < body.size() && body[next] == '(') {
      result.append(math_rep);
      continue;
    }

    result.append(word);
  }

  *out_lowered_body = std::move(result);
  return DiagnosticCode::kOk;
}

DiagnosticCode ExtractFunctionsFromSource(std::string_view source,
                                          std::vector<RawFunctionSlice>* out_slices) {
  if (out_slices == nullptr)
    return DiagnosticCode::kMalformedKernelDeclaration;
  out_slices->clear();

  std::size_t cursor = 0;
  while (cursor < source.size()) {
    if (source[cursor] == '/' && cursor + 1 < source.size() && source[cursor + 1] == '/') {
      const std::size_t nl = source.find('\n', cursor + 2);
      if (nl == std::string_view::npos)
        break;
      cursor = nl + 1;
      continue;
    }
    if (source[cursor] == '/' && cursor + 1 < source.size() && source[cursor + 1] == '*') {
      const std::size_t end_c = source.find("*/", cursor + 2);
      if (end_c == std::string_view::npos)
        break;
      cursor = end_c + 2;
      continue;
    }
    if (source[cursor] == '"' || source[cursor] == '\'') {
      const char quote = source[cursor++];
      while (cursor < source.size()) {
        const char ch = source[cursor++];
        if (ch == '\\' && cursor < source.size()) {
          ++cursor;
          continue;
        }
        if (ch == quote)
          break;
      }
      continue;
    }

    if (!IsIdentifierStart(source[cursor])) {
      ++cursor;
      continue;
    }

    const std::size_t word_start = cursor;
    ++cursor;
    while (cursor < source.size() && IsIdentifierChar(source[cursor]))
      ++cursor;
    const std::string_view word = source.substr(word_start, cursor - word_start);

    if (word != "__global__" && word != "__device__")
      continue;
    const QualifierKind kind =
        (word == "__global__") ? QualifierKind::kGlobal : QualifierKind::kDevice;

    const std::size_t open = source.find('(', cursor);
    const std::size_t semicolon = source.find(';', cursor);
    const std::size_t equals = source.find('=', cursor);
    if (open == std::string_view::npos ||
        (semicolon != std::string_view::npos && semicolon < open) ||
        (equals != std::string_view::npos && equals < open)) {
      continue;
    }

    const std::size_t close = FindMatching(source, open, '(', ')');
    if (close == std::string_view::npos)
      return DiagnosticCode::kUnterminatedParameterList;

    // Look backward across modifiers for an optional `template <...>` clause.
    std::string template_params;
    std::vector<std::string> template_type_names;
    {
      std::size_t back = word_start;
      while (back > 0) {
        while (back > 0 && IsSpace(source[back - 1])) {
          --back;
        }
        if (back > 0 && source[back - 1] == '>') {
          // Find matching '<' scanning backward with depth.
          int depth = 0;
          std::size_t lt = back;
          while (lt > 0) {
            --lt;
            if (source[lt] == '>') {
              ++depth;
            } else if (source[lt] == '<') {
              --depth;
              if (depth == 0) {
                break;
              }
            }
          }
          if (depth == 0) {
            std::size_t kw_end = lt;
            while (kw_end > 0 && IsSpace(source[kw_end - 1])) {
              --kw_end;
            }
            std::size_t kw_start = kw_end;
            while (kw_start > 0 && IsIdentifierChar(source[kw_start - 1])) {
              --kw_start;
            }
            if (source.substr(kw_start, kw_end - kw_start) == "template") {
              template_params =
                  NormalizeSpace(source.substr(lt + 1, back - lt - 2));
              ParseTemplateTypeNames(template_params, &template_type_names);
            }
          }
          break;
        }
        std::size_t mod_end = back;
        while (back > 0 && IsIdentifierChar(source[back - 1])) {
          --back;
        }
        const std::string_view mod = source.substr(back, mod_end - back);
        if (mod == "inline" || mod == "static" || mod == "__host__" ||
            mod == "__forceinline__" || mod == "__noinline__") {
          continue;
        }
        break;
      }
    }

    std::size_t name_end = open;
    while (name_end > cursor && IsSpace(source[name_end - 1]))
      --name_end;
    std::size_t name_start = name_end;
    while (name_start > cursor && IsIdentifierChar(source[name_start - 1]))
      --name_start;
    if (name_start == name_end)
      return DiagnosticCode::kMissingKernelName;

    std::string return_type = NormalizeSpace(source.substr(cursor, name_start - cursor));
    CleanReturnType(return_type);
    if (return_type.empty() && word_start > 0) {
      std::size_t r_end = word_start;
      while (r_end > 0 && IsSpace(source[r_end - 1])) {
        --r_end;
      }
      std::size_t r_start = r_end;
      while (r_start > 0 && (IsIdentifierChar(source[r_start - 1]) || source[r_start - 1] == '*')) {
        --r_start;
      }
      return_type = NormalizeSpace(source.substr(r_start, r_end - r_start));
      CleanReturnType(return_type);
    }

    if (kind == QualifierKind::kGlobal && return_type != "void") {
      return DiagnosticCode::kNonVoidKernelReturn;
    }

    std::size_t body_open = close + 1;
    while (body_open < source.size() && IsSpace(source[body_open]))
      ++body_open;
    if (body_open < source.size() && source[body_open] == ';') {
      cursor = body_open + 1;
      continue;  // forward declaration
    }
    if (body_open >= source.size() || source[body_open] != '{') {
      return DiagnosticCode::kMissingKernelBody;
    }

    const std::size_t body_close = FindMatching(source, body_open, '{', '}');
    if (body_close == std::string_view::npos)
      return DiagnosticCode::kUnterminatedKernelBody;

    out_slices->push_back(RawFunctionSlice{
        .kind = kind,
        .template_params = std::move(template_params),
        .template_type_names = std::move(template_type_names),
        .return_type = std::move(return_type),
        .name = std::string(source.substr(name_start, name_end - name_start)),
        .parameter_list = source.substr(open + 1, close - open - 1),
        .body = source.substr(body_open + 1, body_close - body_open - 1),
    });

    cursor = body_close + 1;
  }

  return DiagnosticCode::kOk;
}

void ExtractMacros(std::string_view source, std::vector<std::string>* out_macros) {
  if (out_macros == nullptr) {
    return;
  }
  std::size_t cursor = 0;
  bool in_block_comment = false;
  while (cursor < source.size()) {
    std::size_t line_end = source.find('\n', cursor);
    if (line_end == std::string_view::npos) {
      line_end = source.size();
    }
    std::string_view line = source.substr(cursor, line_end - cursor);
    if (in_block_comment) {
      const std::size_t end_c = line.find("*/");
      if (end_c != std::string_view::npos) {
        in_block_comment = false;
      }
      cursor = (line_end < source.size()) ? line_end + 1 : line_end;
      continue;
    }
    std::string_view sv = Trim(line);
    if (sv.starts_with("/*") && sv.find("*/") == std::string_view::npos) {
      in_block_comment = true;
      cursor = (line_end < source.size()) ? line_end + 1 : line_end;
      continue;
    }
    if (sv.starts_with('#')) {
      std::string_view directive = Trim(sv.substr(1));
      if (directive.starts_with("define") &&
          directive.size() > 6 && IsSpace(directive[6])) {
        std::string full_macro(sv);
        while (!full_macro.empty() && full_macro.back() == '\\' && line_end < source.size()) {
          const std::size_t next_start = line_end + 1;
          line_end = source.find('\n', next_start);
          if (line_end == std::string_view::npos) {
            line_end = source.size();
          }
          full_macro.push_back('\n');
          full_macro.append(source.substr(next_start, line_end - next_start));
        }
        std::string_view after_def = Trim(directive.substr(6));
        if (!after_def.starts_with("MUDA_")) {
          out_macros->push_back(std::move(full_macro));
        }
      }
    }
    cursor = (line_end < source.size()) ? line_end + 1 : line_end;
  }
}

void ExtractCooperativeGroupsInfo(std::string_view source, bool* out_uses_cg,
                                  std::vector<std::string>* out_aliases) {
  std::size_t cursor = 0;
  while (cursor < source.size()) {
    const std::size_t skipped = SkipNonCode(source, cursor);
    if (skipped > cursor) {
      cursor = skipped;
      continue;
    }
    if (!IsIdentifierStart(source[cursor])) {
      ++cursor;
      continue;
    }
    const std::size_t start = cursor++;
    while (cursor < source.size() && IsIdentifierChar(source[cursor])) {
      ++cursor;
    }
    const std::string_view word = source.substr(start, cursor - start);
    if (word == "cooperative_groups") {
      if (out_uses_cg != nullptr) {
        *out_uses_cg = true;
      }
      continue;
    }
    if (word == "namespace" && out_aliases != nullptr) {
      std::size_t pos = cursor;
      while (pos < source.size() && IsSpace(source[pos])) {
        ++pos;
      }
      const std::size_t alias_start = pos;
      while (pos < source.size() && IsIdentifierChar(source[pos])) {
        ++pos;
      }
      const std::string_view alias = source.substr(alias_start, pos - alias_start);
      while (pos < source.size() && IsSpace(source[pos])) {
        ++pos;
      }
      if (!alias.empty() && pos < source.size() && source[pos] == '=') {
        ++pos;
        while (pos < source.size() && IsSpace(source[pos])) {
          ++pos;
        }
        const std::size_t target_start = pos;
        while (pos < source.size() && IsIdentifierChar(source[pos])) {
          ++pos;
        }
        if (source.substr(target_start, pos - target_start) == "cooperative_groups") {
          if (out_uses_cg != nullptr) {
            *out_uses_cg = true;
          }
          const std::string alias_str(alias);
          if (std::find(out_aliases->begin(), out_aliases->end(), alias_str) ==
              out_aliases->end()) {
            out_aliases->push_back(alias_str);
          }
        }
      }
    }
  }
}

DiagnosticCode ExtractConstantGlobals(
    std::string_view source, std::vector<std::string>* out_const_decls,
    std::vector<mmir::MutableConstantBinding>* out_mutable_consts, Fp64Policy fp64_policy,
    std::string* out_detail) {
  const bool has_symbol_api = source.find("cudaMemcpyToSymbol") != std::string_view::npos ||
                              source.find("cudaGetSymbolAddress") != std::string_view::npos;
  int brace_depth = 0;
  std::size_t cursor = 0;
  while (cursor < source.size()) {
    const std::size_t skipped = SkipNonCode(source, cursor);
    if (skipped > cursor) {
      cursor = skipped;
      continue;
    }
    const char ch = source[cursor];
    if (ch == '{') {
      ++brace_depth;
      ++cursor;
      continue;
    }
    if (ch == '}') {
      if (brace_depth > 0) {
        --brace_depth;
      }
      ++cursor;
      continue;
    }
    if (brace_depth != 0 || !IsIdentifierStart(ch)) {
      ++cursor;
      continue;
    }
    const std::size_t word_start = cursor++;
    while (cursor < source.size() && IsIdentifierChar(source[cursor])) {
      ++cursor;
    }
    if (source.substr(word_start, cursor - word_start) != "__constant__") {
      continue;
    }
    // Scan to ';' at brace depth 0 so `{...}` initializers are kept intact.
    int init_depth = 0;
    std::size_t semi = cursor;
    while (semi < source.size()) {
      const std::size_t s = SkipNonCode(source, semi);
      if (s > semi) {
        semi = s;
        continue;
      }
      if (source[semi] == '{') {
        ++init_depth;
      } else if (source[semi] == '}' && init_depth > 0) {
        --init_depth;
      } else if (source[semi] == ';' && init_depth == 0) {
        break;
      }
      ++semi;
    }
    if (semi >= source.size()) {
      break;
    }
    const std::string_view stmt = Trim(source.substr(cursor, semi - cursor));
    cursor = semi + 1;
    if (stmt.empty() || stmt.find('(') != std::string_view::npos) {
      // Skip function-like or constructor calls unless inside initializer after '='.
      const std::size_t eq_check = stmt.find('=');
      if (stmt.empty() || eq_check == std::string_view::npos ||
          stmt.find('(') < eq_check) {
        continue;
      }
    }

    const std::size_t eq_pos = stmt.find('=');
    const std::string_view lhs = Trim((eq_pos == std::string_view::npos) ? stmt : stmt.substr(0, eq_pos));
    const std::string_view rhs = (eq_pos == std::string_view::npos) ? std::string_view{} : Trim(stmt.substr(eq_pos + 1));

    std::size_t bracket = lhs.find('[');
    const bool is_array = (bracket != std::string_view::npos);
    const std::string_view array_suffix = is_array ? Trim(lhs.substr(bracket)) : std::string_view{};
    const std::string_view type_and_name = is_array ? Trim(lhs.substr(0, bracket)) : lhs;

    std::size_t name_end = type_and_name.size();
    while (name_end > 0 && IsSpace(type_and_name[name_end - 1])) {
      --name_end;
    }
    std::size_t name_start = name_end;
    while (name_start > 0 && IsIdentifierChar(type_and_name[name_start - 1])) {
      --name_start;
    }
    if (name_start == name_end) {
      continue;
    }
    const std::string name(type_and_name.substr(name_start, name_end - name_start));
    bool fp64_err = false;
    const std::string msl_type =
        NormalizeMslConstantType(type_and_name.substr(0, name_start), fp64_policy, &fp64_err);
    if (fp64_err) {
      if (out_detail != nullptr) {
        *out_detail = "__constant__ double variable '" + name + "' requires --muda-fp64";
      }
      return DiagnosticCode::kNativeFp64Unsupported;
    }
    if (msl_type.empty()) {
      continue;
    }

    const bool has_init = !rhs.empty();
    const bool is_mutable =
        !has_init || (has_symbol_api && source.find(name) != std::string_view::npos);
    if (is_mutable) {
      if (out_mutable_consts != nullptr) {
        mmir::MutableConstantBinding mc;
        mc.name = name;
        mc.is_array = is_array;
        if (const auto dt = ResolveCudaType(msl_type)) {
          mc.element_type = *dt;
          mc.byte_size = ByteSize(*dt);
        } else {
          mc.custom_type_name = msl_type;
          mc.byte_size = 4u;
        }
        out_mutable_consts->push_back(std::move(mc));
      }
    } else if (out_const_decls != nullptr) {
      out_const_decls->push_back("constant " + msl_type + " " + name +
                                 std::string(array_suffix) + " = " + LowerExpression(rhs) + ";");
    }
  }
  return DiagnosticCode::kOk;
}

void ExtractIncludes(std::string_view source, std::vector<std::string>* out_includes) {
  if (out_includes == nullptr) {
    return;
  }
  std::size_t cursor = 0;
  while (cursor < source.size()) {
    const std::size_t line_end = source.find('\n', cursor);
    const std::string_view line = (line_end == std::string_view::npos)
                                      ? source.substr(cursor)
                                      : source.substr(cursor, line_end - cursor);
    std::string_view sv = line;
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
      sv.remove_prefix(1);
    }
    if (sv.starts_with('#')) {
      sv.remove_prefix(1);
      while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
        sv.remove_prefix(1);
      }
      if (sv.starts_with("include")) {
        sv.remove_prefix(7);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
          sv.remove_prefix(1);
        }
        if (sv.starts_with('"')) {
          if (line.find("cuda_runtime.h") == std::string_view::npos &&
              line.find("cuda.h") == std::string_view::npos &&
              line.find("cuda_fp16.h") == std::string_view::npos &&
              line.find("cuda_bf16.h") == std::string_view::npos &&
              line.find("cooperative_groups.h") == std::string_view::npos &&
              line.find("vector_types.h") == std::string_view::npos) {
            out_includes->emplace_back(Trim(line));
          }
        }
      }
    }
    if (line_end == std::string_view::npos) {
      break;
    }
    cursor = line_end + 1;
  }
}

}  // namespace muda::compiler
