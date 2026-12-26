/**
 * @file clang_device_extractor.cpp
 * @brief Clang LibTooling AST extractor lowering CUDA C++ device code to MMIR/MSL.
 */

#include "clang_device_extractor.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wdouble-promotion"
#pragma clang diagnostic ignored "-Wnon-virtual-dtor"
#pragma clang diagnostic ignored "-Woverloaded-virtual"
#pragma clang diagnostic ignored "-Wcomma"
#pragma clang diagnostic ignored "-Wcast-align"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wmissing-declarations"
#pragma clang diagnostic ignored "-Wnull-dereference"
#pragma clang diagnostic ignored "-Wimplicit-fallthrough"
#pragma clang diagnostic ignored "-Wnewline-eof"
#include <clang/AST/ASTConsumer.h>
#include <clang/AST/ASTContext.h>
#include <clang/AST/Attr.h>
#include <clang/AST/Decl.h>
#include <clang/AST/DeclCXX.h>
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/Expr.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/Stmt.h>
#include <clang/AST/Type.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Lex/Lexer.h>
#include <clang/Lex/MacroInfo.h>
#include <clang/Lex/PPCallbacks.h>
#include <clang/Lex/Preprocessor.h>
#include <clang/Rewrite/Core/Rewriter.h>
#include <llvm/ADT/SmallString.h>
#pragma clang diagnostic pop

#include "../type_table.hpp"
#include "clang_vfs_args.hpp"
#include "muda/compiler/mmir.hpp"

namespace muda::compiler::clang_frontend {
namespace {

[[nodiscard]] bool IsFromMainFile(const clang::SourceManager& sm, clang::SourceLocation loc) {
  if (loc.isInvalid()) {
    return false;
  }
  const clang::SourceLocation expansion = sm.getExpansionLoc(loc);
  return sm.isInMainFile(expansion);
}

[[nodiscard]] bool IsUserFile(const clang::SourceManager& sm, clang::SourceLocation loc) {
  if (loc.isInvalid()) {
    return false;
  }
  const clang::SourceLocation expansion = sm.getExpansionLoc(loc);
  if (!expansion.isValid() || sm.isInSystemHeader(expansion)) {
    return false;
  }
  const clang::PresumedLoc ploc = sm.getPresumedLoc(expansion);
  if (!ploc.isValid()) {
    return false;
  }
  const std::string_view fname = ploc.getFilename();
  if (fname == kVirtualPreamblePath || fname == "<built-in>" || fname == "<command line>") {
    return false;
  }
  return true;
}

[[nodiscard]] std::string FormatLocDetail(const clang::SourceManager& sm,
                                          clang::SourceLocation loc, std::string_view msg) {
  if (loc.isValid()) {
    const clang::PresumedLoc ploc = sm.getPresumedLoc(sm.getExpansionLoc(loc));
    if (ploc.isValid()) {
      return std::string(ploc.getFilename()) + ":" + std::to_string(ploc.getLine()) + ":" +
             std::to_string(ploc.getColumn()) + ": " + std::string(msg);
    }
  }
  return std::string(msg);
}

[[nodiscard]] bool IsCooperativeGroupsDecl(const clang::Decl* decl) {
  if (decl == nullptr) {
    return false;
  }
  for (const clang::DeclContext* dc = decl->getDeclContext(); dc != nullptr;
       dc = dc->getParent()) {
    if (const auto* ns = llvm::dyn_cast<clang::NamespaceDecl>(dc)) {
      if (ns->getNameAsString() == "cooperative_groups") {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] bool IsExternalMetalBuiltinCollision(std::string_view name) noexcept {
  static constexpr std::string_view kBuiltins[] = {
      "dot",       "cross",     "normalize",  "length",     "clamp",       "lerp",
      "mix",       "min",       "max",        "abs",        "floor",       "ceil",
      "round",     "rint",      "fmod",       "pow",        "sqrt",        "rsqrt",
      "exp",       "log",       "sin",        "cos",        "tan",         "tanh",
      "fminf",     "fmaxf",     "fabsf",      "floorf",     "ceilf",       "roundf",
      "rintf",     "fmodf",     "powf",       "sqrtf",      "rsqrtf",      "expf",
      "logf",      "sinf",      "cosf",       "tanf",       "tanhf",       "make_float2",
      "make_float3", "make_float4", "make_int2", "make_int3", "make_int4", "make_uint2",
      "make_uint3", "make_uint4", "make_double2", "make_double3", "make_double4", "make_half2",
  };
  for (std::string_view b : kBuiltins) {
    if (name == b) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] std::string GetSourceTextForRange(const clang::SourceManager& sm,
                                                const clang::LangOptions& lang_opts,
                                                clang::SourceRange range) {
  const clang::CharSourceRange char_range = sm.getExpansionRange(range);
  return clang::Lexer::getSourceText(char_range, sm, lang_opts).str();
}

[[nodiscard]] std::optional<DataType> ResolveQualType(clang::QualType qt,
                                                      const clang::ASTContext& ctx) {
  clang::QualType cur = qt.getUnqualifiedType();
  for (int depth = 0; depth < 8; ++depth) {
    clang::PrintingPolicy policy(ctx.getLangOpts());
    policy.SuppressTagKeyword = true;
    policy.Bool = true;
    const std::string spelling = cur.getAsString(policy);
    if (auto resolved = ResolveCudaType(spelling)) {
      return resolved;
    }
    if (const auto* rec = cur->getAsRecordDecl()) {
      if (auto resolved = ResolveCudaType(rec->getNameAsString())) {
        return resolved;
      }
    }
    if (cur->isBooleanType()) {
      return DataType{ScalarType::kBool, VectorWidth::k1};
    }
    if (cur->isBuiltinType()) {
      const auto* bt = cur->castAs<clang::BuiltinType>();
      switch (bt->getKind()) {
        case clang::BuiltinType::SChar:
        case clang::BuiltinType::Char_S:
          return DataType{ScalarType::kInt8, VectorWidth::k1};
        case clang::BuiltinType::UChar:
        case clang::BuiltinType::Char_U:
          return DataType{ScalarType::kUInt8, VectorWidth::k1};
        case clang::BuiltinType::Short:
          return DataType{ScalarType::kInt16, VectorWidth::k1};
        case clang::BuiltinType::UShort:
          return DataType{ScalarType::kUInt16, VectorWidth::k1};
        case clang::BuiltinType::Int:
          return DataType{ScalarType::kInt32, VectorWidth::k1};
        case clang::BuiltinType::UInt:
          return DataType{ScalarType::kUInt32, VectorWidth::k1};
        case clang::BuiltinType::Long:
        case clang::BuiltinType::LongLong:
          return DataType{ScalarType::kInt64, VectorWidth::k1};
        case clang::BuiltinType::ULong:
        case clang::BuiltinType::ULongLong:
          return DataType{ScalarType::kUInt64, VectorWidth::k1};
        case clang::BuiltinType::Half:
          return DataType{ScalarType::kFloat16, VectorWidth::k1};
        case clang::BuiltinType::Float:
          return DataType{ScalarType::kFloat32, VectorWidth::k1};
        case clang::BuiltinType::Double:
        case clang::BuiltinType::LongDouble:
          return DataType{ScalarType::kFloat64, VectorWidth::k1};
        default:
          break;
      }
    }
    const clang::QualType next = cur.getSingleStepDesugaredType(ctx).getUnqualifiedType();
    if (next == cur) {
      break;
    }
    cur = next;
  }
  return std::nullopt;
}

[[nodiscard]] std::string ResolveCustomMslType(clang::QualType qt, const clang::ASTContext& ctx,
                                                 bool* out_uses_cg = nullptr) {
  const clang::QualType cur = qt.getNonReferenceType().getUnqualifiedType();
  if (const auto* rec = cur->getAsCXXRecordDecl()) {
    if (IsCooperativeGroupsDecl(rec)) {
      if (out_uses_cg != nullptr) {
        *out_uses_cg = true;
      }
      clang::PrintingPolicy policy(ctx.getLangOpts());
      policy.SuppressTagKeyword = true;
      policy.FullyQualifiedName = false;
      std::string spelling = cur.getAsString(policy);
      if (spelling.starts_with("cg::")) {
        spelling = "cooperative_groups::" + spelling.substr(4);
      } else if (!spelling.starts_with("cooperative_groups::")) {
        spelling = "cooperative_groups::" + rec->getNameAsString();
        if (const auto* spec = llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(rec)) {
          const auto& targs = spec->getTemplateArgs();
          if (targs.size() > 0) {
            spelling += "<";
            for (unsigned i = 0; i < targs.size(); ++i) {
              if (i > 0) {
                spelling += ", ";
              }
              std::string abuf;
              llvm::raw_string_ostream aos(abuf);
              targs.get(i).print(policy, aos, false);
              spelling += aos.str();
            }
            spelling += ">";
          }
        }
      }
      return spelling;
    }
    if (rec->isTriviallyCopyable() && !rec->isInStdNamespace() &&
        IsUserFile(ctx.getSourceManager(), rec->getLocation())) {
      return rec->getNameAsString();
    }
  } else if (const auto* rec_c = cur->getAsRecordDecl()) {
    if (IsUserFile(ctx.getSourceManager(), rec_c->getLocation())) {
      return rec_c->getNameAsString();
    }
  } else if (const auto* ed = cur->getAs<clang::EnumType>()) {
    const auto* decl = ed->getDecl();
    if (decl != nullptr && IsUserFile(ctx.getSourceManager(), decl->getLocation())) {
      return decl->getNameAsString();
    }
  }
  return {};
}

[[nodiscard]] std::string StripDeviceQualifiersFromText(std::string_view text) {
  std::string out(text);
  static constexpr std::string_view kTokens[] = {
      "__forceinline__",
      "__noinline__",
      "__constant__",
      "__device__",
      "__host__",
  };
  for (std::string_view tok : kTokens) {
    std::size_t pos = 0;
    while ((pos = out.find(tok, pos)) != std::string::npos) {
      const bool left_ok = (pos == 0) ||
                           (!std::isalnum(static_cast<unsigned char>(out[pos - 1])) &&
                            out[pos - 1] != '_');
      const std::size_t end = pos + tok.size();
      const bool right_ok = (end == out.size()) ||
                            (!std::isalnum(static_cast<unsigned char>(out[end])) &&
                             out[end] != '_');
      if (left_ok && right_ok) {
        if (tok == "__forceinline__") {
          out.replace(pos, tok.size(), "inline");
          pos += 6;
        } else {
          out.erase(pos, tok.size());
        }
      } else {
        pos = end;
      }
    }
  }
  return out;
}

[[nodiscard]] std::string CanonicalParamSignature(const clang::FunctionDecl* decl,
                                                  const clang::ASTContext& ctx) {
  std::string sig;
  clang::PrintingPolicy policy(ctx.getLangOpts());
  policy.SuppressTagKeyword = true;
  for (unsigned i = 0; i < decl->getNumParams(); ++i) {
    if (i > 0) {
      sig += ",";
    }
    sig += decl->getParamDecl(i)->getType().getCanonicalType().getAsString(policy);
  }
  return sig;
}

[[nodiscard]] std::string BuiltinParamName(std::uint32_t flag) noexcept {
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

inline constexpr std::uint32_t kAllBuiltinFlags[] = {
    mmir::BuiltinFlag::kTid,      mmir::BuiltinFlag::kTgid,     mmir::BuiltinFlag::kTpt,
    mmir::BuiltinFlag::kTpg,      mmir::BuiltinFlag::kSimdLane, mmir::BuiltinFlag::kSimdGroup,
};

struct DeviceCallInfo {
  std::string mangled_name;
  std::vector<mmir::MutableConstantBinding> mutable_constants;
  std::vector<mmir::HoistedSharedParam> hoisted_shared;
  std::uint32_t required_builtins = mmir::BuiltinFlag::kNone;
};

struct AtomicInfo {
  std::string_view addr_space = "device";
  std::string_view atomic_type = "atomic_int";
  bool is_float = false;
};

[[nodiscard]] AtomicInfo InspectAtomicTarget(const clang::Expr* addr_expr,
                                             const clang::ASTContext& ctx,
                                             const std::unordered_set<std::string>& shared_names) {
  AtomicInfo info;
  if (addr_expr == nullptr) {
    return info;
  }

  const clang::Expr* cur = addr_expr->IgnoreParenImpCasts();
  while (cur != nullptr) {
    if (const auto* uo = llvm::dyn_cast<clang::UnaryOperator>(cur)) {
      cur = uo->getSubExpr()->IgnoreParenImpCasts();
      continue;
    }
    if (const auto* ase = llvm::dyn_cast<clang::ArraySubscriptExpr>(cur)) {
      cur = ase->getBase()->IgnoreParenImpCasts();
      continue;
    }
    if (const auto* bo = llvm::dyn_cast<clang::BinaryOperator>(cur)) {
      if (bo->getLHS()->getType()->isPointerType()) {
        cur = bo->getLHS()->IgnoreParenImpCasts();
        continue;
      }
      if (bo->getRHS()->getType()->isPointerType()) {
        cur = bo->getRHS()->IgnoreParenImpCasts();
        continue;
      }
    }
    break;
  }

  if (const auto* dre = llvm::dyn_cast_or_null<clang::DeclRefExpr>(cur)) {
    const auto* decl = dre->getDecl();
    if (decl->hasAttr<clang::CUDASharedAttr>() ||
        shared_names.contains(decl->getNameAsString())) {
      info.addr_space = "threadgroup";
    }
  }

  const clang::QualType ptr_ty = addr_expr->getType();
  if (ptr_ty->isPointerType()) {
    const auto dt = ResolveQualType(ptr_ty->getPointeeType(), ctx);
    if (dt.has_value()) {
      switch (dt->scalar) {
        case ScalarType::kFloat32:
          info.is_float = true;
          info.atomic_type = "atomic_uint";
          break;
        case ScalarType::kUInt32:
          info.atomic_type = "atomic_uint";
          break;
        case ScalarType::kInt32:
          info.atomic_type = "atomic_int";
          break;
        case ScalarType::kUInt64:
        case ScalarType::kInt64:
          info.atomic_type = "atomic_ulong";
          break;
        default:
          break;
      }
    }
  }
  return info;
}

class UserMacroCollector : public clang::PPCallbacks {
 public:
  UserMacroCollector(const clang::SourceManager& sm, const clang::LangOptions& lang_opts,
                     std::vector<std::string>* out_macros)
      : sm_(sm), lang_opts_(lang_opts), out_macros_(out_macros) {}

  void MacroDefined(const clang::Token& name_tok, const clang::MacroDirective* md) override {
    if (out_macros_ == nullptr || md == nullptr) {
      return;
    }
    const clang::MacroInfo* mi = md->getMacroInfo();
    if (mi == nullptr) {
      return;
    }
    const clang::SourceLocation loc = mi->getDefinitionLoc();
    if (!IsUserFile(sm_, loc)) {
      return;
    }
    const bool in_main = IsFromMainFile(sm_, loc);
    const std::string name = name_tok.getIdentifierInfo()->getName().str();
    if (!in_main && mi->isObjectLike() && mi->tokens_empty()) {
      return;  // skip header guards from included files
    }
    if (!in_main && name.starts_with("__")) {
      return;
    }
    if (name.starts_with("MUDA_")) {
      return;
    }
    if (!seen_.insert(name).second) {
      return;
    }

    const clang::SourceLocation exp_begin = sm_.getExpansionLoc(loc);
    const clang::SourceLocation exp_end = sm_.getExpansionLoc(mi->getDefinitionEndLoc());
    if (!exp_begin.isValid() || !exp_end.isValid()) {
      return;
    }
    if (mi->tokens_empty()) {
      std::string line = "#define " + name;
      if (mi->isFunctionLike()) {
        line += "(";
        for (unsigned i = 0; i < mi->getNumParams(); ++i) {
          if (i > 0) {
            line += ", ";
          }
          line += mi->params()[i]->getName().str();
        }
        line += ")";
      }
      out_macros_->push_back(std::move(line));
      return;
    }
    const clang::SourceLocation end_tok =
        clang::Lexer::getLocForEndOfToken(exp_end, 0, sm_, lang_opts_);
    if (!end_tok.isValid() || sm_.getFileID(exp_begin) != sm_.getFileID(end_tok)) {
      return;
    }
    const std::string def_body =
        clang::Lexer::getSourceText(clang::CharSourceRange::getCharRange(exp_begin, end_tok), sm_,
                                    lang_opts_)
            .str();
    out_macros_->push_back("#define " + def_body);
  }

 private:
  const clang::SourceManager& sm_;
  const clang::LangOptions& lang_opts_;
  std::vector<std::string>* out_macros_;
  std::unordered_set<std::string> seen_;
};

class BodyLoweringVisitor : public clang::RecursiveASTVisitor<BodyLoweringVisitor> {
 public:
  BodyLoweringVisitor(
      clang::ASTContext& ctx, clang::Rewriter& rewriter, Fp64Policy fp64_policy,
      std::vector<mmir::SharedAllocation>* out_shared, bool allow_shared,
      const std::unordered_map<const clang::FunctionDecl*, DeviceCallInfo>* device_call_map,
      bool* out_uses_cg, bool* out_uses_warp_size = nullptr)
      : ctx_(ctx),
        sm_(ctx.getSourceManager()),
        lang_opts_(ctx.getLangOpts()),
        rewriter_(rewriter),
        fp64_policy_(fp64_policy),
        out_shared_(out_shared),
        allow_shared_(allow_shared),
        device_call_map_(device_call_map),
        out_uses_cg_(out_uses_cg),
        out_uses_warp_size_(out_uses_warp_size) {}

  void SeedSharedNames(const std::vector<mmir::SharedAllocation>& allocs) {
    for (const auto& a : allocs) {
      shared_names_.insert(a.name);
    }
  }

  [[nodiscard]] DiagnosticCode error() const noexcept { return error_; }
  [[nodiscard]] const std::string& error_detail() const noexcept { return error_detail_; }
  bool ShouldStop() const noexcept { return error_ != DiagnosticCode::kOk; }

  bool VisitCUDAKernelCallExpr(clang::CUDAKernelCallExpr* expr) {
    SetError(DiagnosticCode::kDynamicParallelismUnsupported, expr->getBeginLoc(),
             "kernel launch <<<...>>> inside device code is not supported");
    return false;
  }

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (ShouldStop() || !IsUserFile(sm_, decl->getLocation())) {
      return !ShouldStop();
    }
    if (decl->hasAttr<clang::CUDAConstantAttr>() || decl->hasAttr<clang::HIPManagedAttr>()) {
      SetError(DiagnosticCode::kUnsupportedConstruct, decl->getLocation(),
               "function-scope __constant__/__managed__ variable '" + decl->getNameAsString() +
                   "' is not supported");
      return false;
    }

    if (decl->hasAttr<clang::CUDASharedAttr>()) {
      if (!allow_shared_) {
        SetError(DiagnosticCode::kInvalidSharedMemoryDeclaration, decl->getLocation(),
                 "invalid __shared__ declaration '" + decl->getNameAsString() + "'");
        return false;
      }
      mmir::SharedAllocation alloc;
      alloc.name = decl->getNameAsString();
      const clang::QualType var_ty = decl->getType();

      clang::QualType elem_qt;
      if (const auto* arr = ctx_.getAsConstantArrayType(var_ty)) {
        elem_qt = arr->getElementType();
        llvm::SmallString<32> size_str;
        arr->getSize().toString(size_str, 10, false);
        alloc.count_expression = size_str.str().str();
        alloc.is_dynamic = false;
      } else if (const auto* inc_arr = ctx_.getAsIncompleteArrayType(var_ty)) {
        if (!decl->hasExternalStorage()) {
          SetError(DiagnosticCode::kInvalidSharedMemoryDeclaration, decl->getLocation(),
                   "non-extern unsized __shared__ array '" + alloc.name + "'");
          return false;
        }
        elem_qt = inc_arr->getElementType();
        alloc.is_dynamic = true;
      } else if (const auto* dep_arr = llvm::dyn_cast<clang::DependentSizedArrayType>(var_ty)) {
        elem_qt = dep_arr->getElementType();
        alloc.count_expression =
            GetSourceTextForRange(sm_, lang_opts_, dep_arr->getSizeExpr()->getSourceRange());
        alloc.is_dynamic = false;
      } else {
        SetError(DiagnosticCode::kInvalidSharedMemoryDeclaration, decl->getLocation(),
                 "__shared__ variable '" + alloc.name + "' must be an array");
        return false;
      }

      const auto elem_dt = ResolveQualType(elem_qt, ctx_);
      if (elem_dt.has_value()) {
        alloc.element_type = *elem_dt;
      } else {
        std::string custom = ResolveCustomMslType(elem_qt, ctx_, out_uses_cg_);
        if (custom.empty()) {
          SetError(DiagnosticCode::kInvalidSharedMemoryDeclaration, decl->getLocation(),
                   "unsupported __shared__ element type for '" + alloc.name + "'");
          return false;
        }
        alloc.custom_type_name = std::move(custom);
      }

      if (elem_dt.has_value() && alloc.element_type.scalar == ScalarType::kFloat64 &&
          fp64_policy_ == Fp64Policy::kOff) {
        SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
                 "__shared__ double array '" + alloc.name + "' requires --muda-fp64");
        return false;
      }

      shared_names_.insert(alloc.name);
      if (out_shared_ != nullptr) {
        out_shared_->push_back(std::move(alloc));
      }
      return true;
    }

    const auto local_dt = ResolveQualType(decl->getType(), ctx_);
    if (local_dt.has_value() && local_dt->scalar == ScalarType::kFloat64 &&
        fp64_policy_ == Fp64Policy::kOff) {
      SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
               "double variable '" + decl->getNameAsString() + "' requires --muda-fp64");
      return false;
    }
    return true;
  }

  bool TraverseDeclStmt(clang::DeclStmt* stmt) {
    if (ShouldStop() || stmt == nullptr || !IsUserFile(sm_, stmt->getBeginLoc())) {
      return ShouldStop() ? false
                          : clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseDeclStmt(stmt);
    }
    bool has_shared = false;
    for (clang::Decl* d : stmt->decls()) {
      if (const auto* vd = llvm::dyn_cast<clang::VarDecl>(d)) {
        if (vd->hasAttr<clang::CUDASharedAttr>()) {
          has_shared = true;
          break;
        }
      }
    }
    if (has_shared) {
      const clang::SourceLocation begin = sm_.getExpansionLoc(stmt->getBeginLoc());
      clang::SourceLocation end = sm_.getExpansionLoc(stmt->getEndLoc());
      end = clang::Lexer::getLocForEndOfToken(end, 0, sm_, lang_opts_);
      if (begin.isValid() && end.isValid()) {
        rewriter_.RemoveText(clang::CharSourceRange::getCharRange(begin, end));
      }
      for (clang::Decl* d : stmt->decls()) {
        if (auto* vd = llvm::dyn_cast<clang::VarDecl>(d)) {
          if (!VisitVarDecl(vd) || ShouldStop()) {
            return false;
          }
        }
      }
      return true;
    }
    return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseDeclStmt(stmt);
  }

  bool VisitTypeLoc(clang::TypeLoc tl) {
    if (ShouldStop() || !IsUserFile(sm_, tl.getBeginLoc())) {
      return !ShouldStop();
    }
    const clang::QualType qt = tl.getType();
    if (qt->isFunctionPointerType()) {
      SetError(DiagnosticCode::kFunctionPointerUnsupported, tl.getBeginLoc(),
               "function pointer type is not supported in device code");
      return false;
    }
    if (const auto* rec = qt->getAsRecordDecl()) {
      if (IsCooperativeGroupsDecl(rec) && out_uses_cg_ != nullptr) {
        *out_uses_cg_ = true;
      }
    }
    if (tl.getTypeLocClass() != clang::TypeLoc::Builtin &&
        tl.getTypeLocClass() != clang::TypeLoc::Typedef &&
        tl.getTypeLocClass() != clang::TypeLoc::Record) {
      return true;
    }
    const std::string raw_text = GetSourceTextForRange(sm_, lang_opts_, tl.getSourceRange());
    if (raw_text == "double" || raw_text == "double2" || raw_text == "double3" ||
        raw_text == "double4") {
      if (fp64_policy_ == Fp64Policy::kOff) {
        SetError(DiagnosticCode::kNativeFp64Unsupported, tl.getBeginLoc(),
                 "type '" + raw_text + "' requires --muda-fp64");
        return false;
      }
      const std::string_view rep = (raw_text == "double")    ? "muda_fp64"
                                   : (raw_text == "double2") ? "muda_fp64_2"
                                   : (raw_text == "double3") ? "muda_fp64_3"
                                                             : "muda_fp64_4";
      ReplaceRange(tl.getSourceRange(), rep);
    } else if (raw_text == "__half") {
      ReplaceRange(tl.getSourceRange(), "half");
    } else if (raw_text == "__half2") {
      ReplaceRange(tl.getSourceRange(), "half2");
    }
    return true;
  }

  bool VisitDeclRefExpr(clang::DeclRefExpr* expr) {
    if (ShouldStop() || !IsUserFile(sm_, expr->getBeginLoc())) {
      return !ShouldStop();
    }
    const clang::ValueDecl* val_decl = expr->getDecl();
    if (IsCooperativeGroupsDecl(val_decl) && out_uses_cg_ != nullptr) {
      *out_uses_cg_ = true;
    }
    const std::string name = val_decl->getNameAsString();
    if (name == "warpSize" && out_uses_warp_size_ != nullptr) {
      *out_uses_warp_size_ = true;
    }
    const std::string_view builtin_rep = BuiltinReplacement(name);
    if (!builtin_rep.empty()) {
      ReplaceRange(expr->getSourceRange(), builtin_rep);
      return true;
    }
    return true;
  }

  bool TraverseCallExpr(clang::CallExpr* call) {
    if (ShouldStop() || call == nullptr) {
      return !ShouldStop();
    }
    if (!IsUserFile(sm_, call->getBeginLoc())) {
      return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
    }
    if (llvm::isa<clang::CUDAKernelCallExpr>(call)) {
      SetError(DiagnosticCode::kDynamicParallelismUnsupported, call->getBeginLoc(),
               "kernel launch <<<...>>> inside device code is not supported");
      return false;
    }

    const clang::FunctionDecl* callee = call->getDirectCallee();
    if (callee == nullptr) {
      const clang::Expr* callee_expr = call->getCallee()->IgnoreParenImpCasts();
      if (callee_expr->getType()->isFunctionPointerType()) {
        SetError(DiagnosticCode::kFunctionPointerUnsupported, call->getBeginLoc(),
                 "indirect call through function pointer is not supported");
        return false;
      }
      return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
    }

    if (IsCooperativeGroupsDecl(callee)) {
      if (out_uses_cg_ != nullptr) {
        *out_uses_cg_ = true;
      }
      if (callee->getNameAsString() == "this_thread_block" && call->getNumArgs() == 0) {
        ReplaceRange(call->getSourceRange(),
                     "cooperative_groups::this_thread_block(threads_per_threadgroup, "
                     "thread_position_in_threadgroup)");
        return !ShouldStop();
      }
      return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
    }

    const std::string name = callee->getNameAsString();
    if (name == "printf") {
      SetError(DiagnosticCode::kUnsupportedConstruct, call->getBeginLoc(),
               "device printf() is not supported");
      return false;
    }

    auto arg_text = [&](unsigned i) -> std::string {
      return RewriteSubExpr(call->getArg(i));
    };

    if (name == "__syncthreads") {
      ReplaceRange(call->getSourceRange(),
                   "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)");
      return !ShouldStop();
    }
    if (name == "__syncwarp") {
      ReplaceRange(call->getSourceRange(), "simdgroup_barrier(mem_flags::mem_none)");
      return !ShouldStop();
    }
    if (name == "__threadfence" || name == "__threadfence_system") {
      ReplaceRange(call->getSourceRange(), "threadgroup_barrier(mem_flags::mem_device)");
      return !ShouldStop();
    }
    if (name == "__threadfence_block") {
      ReplaceRange(call->getSourceRange(), "threadgroup_barrier(mem_flags::mem_threadgroup)");
      return !ShouldStop();
    }

    if (name == "__shfl_sync" && call->getNumArgs() >= 3) {
      ReplaceRange(call->getSourceRange(),
                   "simd_shuffle(" + arg_text(1) + ", static_cast<ushort>(" + arg_text(2) + "))");
      return !ShouldStop();
    }
    if (name == "__shfl_down_sync" && call->getNumArgs() >= 3) {
      ReplaceRange(call->getSourceRange(), "simd_shuffle_down(" + arg_text(1) +
                                               ", static_cast<ushort>(" + arg_text(2) + "))");
      return !ShouldStop();
    }
    if (name == "__shfl_up_sync" && call->getNumArgs() >= 3) {
      ReplaceRange(call->getSourceRange(), "simd_shuffle_up(" + arg_text(1) +
                                               ", static_cast<ushort>(" + arg_text(2) + "))");
      return !ShouldStop();
    }
    if (name == "__shfl_xor_sync" && call->getNumArgs() >= 3) {
      ReplaceRange(call->getSourceRange(), "simd_shuffle_xor(" + arg_text(1) +
                                               ", static_cast<ushort>(" + arg_text(2) + "))");
      return !ShouldStop();
    }
    if (name == "__ballot_sync" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(),
                   "static_cast<uint>(static_cast<ulong>(simd_ballot(" + arg_text(1) + " != 0)))");
      return !ShouldStop();
    }
    if (name == "__any_sync" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "(simd_any(" + arg_text(1) + " != 0) ? 1 : 0)");
      return !ShouldStop();
    }
    if (name == "__all_sync" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "(simd_all(" + arg_text(1) + " != 0) ? 1 : 0)");
      return !ShouldStop();
    }
    if (name == "__activemask") {
      ReplaceRange(call->getSourceRange(),
                   "static_cast<uint>(static_cast<ulong>(simd_ballot(true)))");
      return !ShouldStop();
    }
    if (name == "__ffs" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(),
                   "([&](auto __val) { return (__val == 0) ? 0 : static_cast<int>(ctz(__val) + "
                   "1u); }(" +
                       arg_text(0) + "))");
      return !ShouldStop();
    }
    if (name == "__ffsll" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(),
                   "([&](auto __val) { return (__val == 0ull) ? 0 : static_cast<int>(ctz(__val) + "
                   "1u); }(" +
                       arg_text(0) + "))");
      return !ShouldStop();
    }
    if (name == "__ldg" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "(*(" + arg_text(0) + "))");
      return !ShouldStop();
    }
    if (name == "__fdividef" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "((" + arg_text(0) + ") / (" + arg_text(1) + "))");
      return !ShouldStop();
    }
    if (name == "__frcp_rn" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "(1.0f / (" + arg_text(0) + "))");
      return !ShouldStop();
    }
    if ((name == "__mul24" || name == "__umul24") && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "((" + arg_text(0) + ") * (" + arg_text(1) + "))");
      return !ShouldStop();
    }
    if (name == "expm1f" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "(exp(" + arg_text(0) + ") - 1.0f)");
      return !ShouldStop();
    }
    if (name == "log1pf" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "log(1.0f + (" + arg_text(0) + "))");
      return !ShouldStop();
    }
    if (name == "hypotf" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(),
                   "length(float2(" + arg_text(0) + ", " + arg_text(1) + "))");
      return !ShouldStop();
    }
    if (name == "sincosf" && call->getNumArgs() >= 3) {
      ReplaceRange(call->getSourceRange(),
                   "([&](float __x, auto __s, auto __c) { *__s = sin(__x); *__c = cos(__x); }(" +
                       arg_text(0) + ", " + arg_text(1) + ", " + arg_text(2) + "))");
      return !ShouldStop();
    }

    if (name == "__float2half" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "static_cast<half>(" + arg_text(0) + ")");
      return !ShouldStop();
    }
    if (name == "__half2float" && call->getNumArgs() >= 1) {
      ReplaceRange(call->getSourceRange(), "static_cast<float>(" + arg_text(0) + ")");
      return !ShouldStop();
    }
    if (name == "__floats2half2_rn" && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "half2(static_cast<half>(" + arg_text(0) +
                                               "), static_cast<half>(" + arg_text(1) + "))");
      return !ShouldStop();
    }
    if (name == "__float2half2_rn" && call->getNumArgs() >= 1) {
      const std::string a0 = arg_text(0);
      ReplaceRange(call->getSourceRange(),
                   "half2(static_cast<half>(" + a0 + "), static_cast<half>(" + a0 + "))");
      return !ShouldStop();
    }
    if ((name == "__hadd" || name == "__hadd2") && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "((" + arg_text(0) + ") + (" + arg_text(1) + "))");
      return !ShouldStop();
    }
    if ((name == "__hsub" || name == "__hsub2") && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "((" + arg_text(0) + ") - (" + arg_text(1) + "))");
      return !ShouldStop();
    }
    if ((name == "__hmul" || name == "__hmul2") && call->getNumArgs() >= 2) {
      ReplaceRange(call->getSourceRange(), "((" + arg_text(0) + ") * (" + arg_text(1) + "))");
      return !ShouldStop();
    }

    if ((name == "atomicAdd" || name == "atomicSub" || name == "atomicExch" ||
         name == "atomicMin" || name == "atomicMax" || name == "atomicAnd" || name == "atomicOr" ||
         name == "atomicXor" || name == "atomicInc" || name == "atomicDec" ||
         name == "atomicCAS") &&
        call->getNumArgs() >= 2) {
      const AtomicInfo info = InspectAtomicTarget(call->getArg(0), ctx_, shared_names_);
      const std::string addr = arg_text(0);
      const std::string val = arg_text(1);
      const std::string as_str(info.addr_space);
      const std::string at_str(info.atomic_type);

      if (name == "atomicAdd") {
        if (info.is_float) {
          ReplaceRange(
              call->getSourceRange(),
              "([&](" + as_str + " auto* __a, float __v) { " + as_str +
                  " atomic_uint* __u = reinterpret_cast<" + as_str +
                  " atomic_uint*>(__a); uint __exp = atomic_load_explicit(__u, "
                  "memory_order_relaxed); while (!atomic_compare_exchange_weak_explicit(__u, "
                  "&__exp, as_type<uint>(as_type<float>(__exp) + __v), memory_order_relaxed, "
                  "memory_order_relaxed)) {} return as_type<float>(__exp); }(" +
                  addr + ", " + val + "))");
        } else {
          ReplaceRange(call->getSourceRange(),
                       "atomic_fetch_add_explicit(reinterpret_cast<" + as_str + " " + at_str +
                           "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        }
        return !ShouldStop();
      }
      if (name == "atomicSub") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_sub_explicit(reinterpret_cast<" + as_str + " " + at_str +
                         "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicExch") {
        if (info.is_float) {
          ReplaceRange(call->getSourceRange(),
                       "([&](" + as_str + " auto* __a, float __v) { " + as_str +
                           " atomic_uint* __u = reinterpret_cast<" + as_str +
                           " atomic_uint*>(__a); return as_type<float>(atomic_exchange_explicit("
                           "__u, as_type<uint>(__v), memory_order_relaxed)); }(" +
                           addr + ", " + val + "))");
        } else {
          ReplaceRange(call->getSourceRange(),
                       "atomic_exchange_explicit(reinterpret_cast<" + as_str + " " + at_str +
                           "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        }
        return !ShouldStop();
      }
      if (name == "atomicMin") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_min_explicit(reinterpret_cast<" + as_str + " " + at_str +
                         "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicMax") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_max_explicit(reinterpret_cast<" + as_str + " " + at_str +
                         "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicAnd") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_and_explicit(reinterpret_cast<" + as_str + " " + at_str +
                         "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicOr") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_or_explicit(reinterpret_cast<" + as_str + " " + at_str + "*>(" +
                         addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicXor") {
        ReplaceRange(call->getSourceRange(),
                     "atomic_fetch_xor_explicit(reinterpret_cast<" + as_str + " " + at_str +
                         "*>(" + addr + "), " + val + ", memory_order_relaxed)");
        return !ShouldStop();
      }
      if (name == "atomicInc") {
        ReplaceRange(
            call->getSourceRange(),
            "([&](" + as_str + " auto* __a, auto __v) { " + as_str + " " + at_str +
                "* __u = reinterpret_cast<" + as_str + " " + at_str +
                "*>(__a); auto __exp = atomic_load_explicit(__u, memory_order_relaxed); while "
                "(true) { auto __desired = (__exp >= __v) ? 0u : (__exp + 1u); if "
                "(atomic_compare_exchange_weak_explicit(__u, &__exp, __desired, "
                "memory_order_relaxed, memory_order_relaxed)) { return __exp; } } }(" +
                addr + ", " + val + "))");
        return !ShouldStop();
      }
      if (name == "atomicDec") {
        ReplaceRange(
            call->getSourceRange(),
            "([&](" + as_str + " auto* __a, auto __v) { " + as_str + " " + at_str +
                "* __u = reinterpret_cast<" + as_str + " " + at_str +
                "*>(__a); auto __exp = atomic_load_explicit(__u, memory_order_relaxed); while "
                "(true) { auto __desired = ((__exp == 0u) || (__exp > __v)) ? __v : (__exp - 1u); "
                "if (atomic_compare_exchange_weak_explicit(__u, &__exp, __desired, "
                "memory_order_relaxed, memory_order_relaxed)) { return __exp; } } }(" +
                addr + ", " + val + "))");
        return !ShouldStop();
      }
      if (name == "atomicCAS" && call->getNumArgs() >= 3) {
        const std::string desired = arg_text(2);
        if (info.is_float) {
          ReplaceRange(
              call->getSourceRange(),
              "([&](" + as_str + " auto* __p, float __cmp, float __v) { " + as_str +
                  " atomic_uint* __u = reinterpret_cast<" + as_str +
                  " atomic_uint*>(__p); uint __exp = as_type<uint>(__cmp); while "
                  "(!atomic_compare_exchange_weak_explicit(__u, &__exp, as_type<uint>(__v), "
                  "memory_order_relaxed, memory_order_relaxed)) { if (__exp != "
                  "as_type<uint>(__cmp)) { break; } } return as_type<float>(__exp); }(" +
                  addr + ", " + val + ", " + desired + "))");
        } else {
          ReplaceRange(
              call->getSourceRange(),
              "([&](" + as_str +
                  " auto* __p, auto __cmp, auto __v) { auto __exp = __cmp; while "
                  "(!atomic_compare_exchange_weak_explicit(reinterpret_cast<" +
                  as_str + " " + at_str +
                  "*>(__p), &__exp, __v, memory_order_relaxed, memory_order_relaxed)) { if "
                  "(__exp != __cmp) { break; } } return __exp; }(" +
                  addr + ", " + val + ", " + desired + "))");
        }
        return !ShouldStop();
      }
    }

    const std::string_view math_rep = MathIntrinsicReplacement(name);
    if (!math_rep.empty()) {
      ReplaceRange(call->getCallee()->getSourceRange(), math_rep);
      for (unsigned i = 0; i < call->getNumArgs(); ++i) {
        if (!TraverseStmt(call->getArg(i))) {
          return false;
        }
      }
      return true;
    }

    // Check extracted __device__ callees for template mangling + hidden shared/builtin args.
    if (device_call_map_ != nullptr) {
      const auto it = device_call_map_->find(callee->getCanonicalDecl());
      if (it != device_call_map_->end()) {
        const DeviceCallInfo& info = it->second;
        if (callee->isFunctionTemplateSpecialization()) {
          ReplaceRange(call->getCallee()->getSourceRange(), info.mangled_name);
        }
        for (unsigned i = 0; i < call->getNumArgs(); ++i) {
          if (!TraverseStmt(call->getArg(i))) {
            return false;
          }
        }
        std::string extra;
        for (const auto& mc : info.mutable_constants) {
          if (!extra.empty()) {
            extra += ", ";
          }
          extra += mc.name;
        }
        for (const auto& hp : info.hoisted_shared) {
          if (!extra.empty()) {
            extra += ", ";
          }
          extra += hp.mangled_name;
        }
        for (std::uint32_t flag : kAllBuiltinFlags) {
          if ((info.required_builtins & flag) != 0u) {
            if (!extra.empty()) {
              extra += ", ";
            }
            extra += BuiltinParamName(flag);
          }
        }
        if (!extra.empty()) {
          const clang::SourceLocation rparen = sm_.getExpansionLoc(call->getRParenLoc());
          if (rparen.isValid()) {
            const std::string prefix = (call->getNumArgs() > 0) ? ", " : "";
            rewriter_.InsertTextBefore(rparen, prefix + extra);
          }
        }
        return !ShouldStop();
      }
    }

    return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
  }

 private:
  void SetError(DiagnosticCode code, clang::SourceLocation loc, std::string_view msg) {
    if (error_ == DiagnosticCode::kOk) {
      error_ = code;
      error_detail_ = FormatLocDetail(sm_, loc, msg);
    }
  }

  void ReplaceRange(clang::SourceRange range, std::string_view replacement) {
    clang::SourceLocation raw_begin = range.getBegin();
    clang::SourceLocation raw_end = range.getEnd();
    if (!raw_begin.isValid() || !raw_end.isValid()) {
      return;
    }

    clang::SourceLocation begin;
    clang::SourceLocation end;
    if (raw_begin.isMacroID() || raw_end.isMacroID()) {
      if (sm_.isMacroArgExpansion(raw_begin) && sm_.isMacroArgExpansion(raw_end)) {
        begin = sm_.getSpellingLoc(raw_begin);
        end = clang::Lexer::getLocForEndOfToken(sm_.getSpellingLoc(raw_end), 0, sm_, lang_opts_);
      } else {
        SetError(DiagnosticCode::kUnsupportedConstruct, raw_begin,
                 "device builtin or intrinsic inside macro body cannot be safely lowered");
        return;
      }
    } else {
      begin = sm_.getExpansionLoc(raw_begin);
      end = clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(raw_end), 0, sm_, lang_opts_);
    }

    if (!begin.isValid() || !end.isValid() || sm_.getFileID(begin) != sm_.getFileID(end)) {
      return;
    }
    const unsigned start_off = sm_.getFileOffset(begin);
    const unsigned end_off = sm_.getFileOffset(end);
    if (end_off < start_off) {
      return;
    }
    for (const auto& [rs, re] : replaced_intervals_) {
      if (start_off < re && rs < end_off) {
        return;
      }
    }
    replaced_intervals_.emplace_back(start_off, end_off);
    rewriter_.ReplaceText(clang::CharSourceRange::getCharRange(begin, end), replacement);
  }

  std::string RewriteSubExpr(clang::Expr* expr) {
    if (expr == nullptr) {
      return "";
    }
    clang::Rewriter sub_rw(sm_, lang_opts_);
    BodyLoweringVisitor sub_visitor(ctx_, sub_rw, fp64_policy_, out_shared_, allow_shared_,
                                    device_call_map_, out_uses_cg_, out_uses_warp_size_);
    sub_visitor.shared_names_ = shared_names_;
    sub_visitor.TraverseStmt(expr);
    if (sub_visitor.ShouldStop()) {
      error_ = sub_visitor.error_;
      error_detail_ = sub_visitor.error_detail_;
    }
    const clang::SourceLocation begin = sm_.getExpansionLoc(expr->getBeginLoc());
    const clang::SourceLocation end =
        clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(expr->getEndLoc()), 0, sm_, lang_opts_);
    if (!begin.isValid() || !end.isValid()) {
      return "";
    }
    return sub_rw.getRewrittenText(clang::CharSourceRange::getCharRange(begin, end));
  }

  clang::ASTContext& ctx_;
  clang::SourceManager& sm_;
  const clang::LangOptions& lang_opts_;
  clang::Rewriter& rewriter_;
  Fp64Policy fp64_policy_;
  std::vector<mmir::SharedAllocation>* out_shared_;
  bool allow_shared_;
  const std::unordered_map<const clang::FunctionDecl*, DeviceCallInfo>* device_call_map_;
  bool* out_uses_cg_;
  bool* out_uses_warp_size_;
  std::unordered_set<std::string> shared_names_;
  std::vector<std::pair<unsigned, unsigned>> replaced_intervals_;
  DiagnosticCode error_ = DiagnosticCode::kOk;
  std::string error_detail_;
};

// Lightweight read-only body scan for call-graph, builtins, __shared__, POD types, and CG usage.
class CallAndBuiltinScanner : public clang::RecursiveASTVisitor<CallAndBuiltinScanner> {
 public:
  CallAndBuiltinScanner(clang::ASTContext& ctx, Fp64Policy fp64_policy)
      : ctx_(ctx), sm_(ctx.getSourceManager()), lang_opts_(ctx.getLangOpts()),
        fp64_policy_(fp64_policy) {}

  bool VisitDeclRefExpr(clang::DeclRefExpr* expr) {
    if (expr == nullptr) {
      return true;
    }
    const clang::ValueDecl* val = expr->getDecl();
    if (IsCooperativeGroupsDecl(val)) {
      uses_cg = true;
    }
    const std::string name = val->getNameAsString();
    if (name == "threadIdx") {
      required_builtins |= mmir::BuiltinFlag::kTid;
    } else if (name == "blockIdx") {
      required_builtins |= mmir::BuiltinFlag::kTgid;
    } else if (name == "blockDim") {
      required_builtins |= mmir::BuiltinFlag::kTpt;
    } else if (name == "gridDim") {
      required_builtins |= mmir::BuiltinFlag::kTpg;
    } else if (name == "warpSize") {
      uses_warp_size = true;
    }
    if (const auto* vd = llvm::dyn_cast<clang::VarDecl>(val)) {
      if (vd->isFileVarDecl() && IsUserFile(sm_, vd->getLocation())) {
        referenced_globals.push_back(vd->getCanonicalDecl());
      }
    }
    return true;
  }

  bool VisitCallExpr(clang::CallExpr* call) {
    if (call == nullptr) {
      return true;
    }
    if (const clang::FunctionDecl* callee = call->getDirectCallee()) {
      if (IsCooperativeGroupsDecl(callee)) {
        uses_cg = true;
        const std::string cname = callee->getNameAsString();
        if (cname == "this_thread_block") {
          required_builtins |= (mmir::BuiltinFlag::kTid | mmir::BuiltinFlag::kTpt);
        } else if (cname == "tiled_partition") {
          bool is_sub32 = false;
          if (const auto* targs = callee->getTemplateSpecializationArgs()) {
            if (targs->size() >= 1 && targs->get(0).getKind() == clang::TemplateArgument::Integral) {
              const llvm::APSInt val = targs->get(0).getAsIntegral();
              if (val.isNonNegative() && val.getZExtValue() < 32ull) {
                is_sub32 = true;
              }
            }
          }
          if (!is_sub32 && call->getNumArgs() >= 2) {
            clang::Expr::EvalResult eval_res;
            if (call->getArg(1)->EvaluateAsInt(eval_res, ctx_)) {
              const llvm::APSInt val = eval_res.Val.getInt();
              if (val.isNonNegative() && val.getZExtValue() < 32ull) {
                is_sub32 = true;
              }
            } else {
              is_sub32 = true;
            }
          }
          if (is_sub32) {
            uses_sub32_tile = true;
          }
        }
      } else {
        const std::string cname = callee->getNameAsString();
        if (cname == "__shfl_sync" || cname == "__shfl_down_sync" || cname == "__shfl_up_sync" ||
            cname == "__shfl_xor_sync") {
          // simd_shuffle doesn't need extra builtin params
        }
        callees.push_back(callee->getCanonicalDecl());
      }
    }
    return true;
  }

  bool VisitTypeLoc(clang::TypeLoc tl) {
    const clang::QualType qt = tl.getType().getNonReferenceType().getUnqualifiedType();
    if (const auto* rec = qt->getAsRecordDecl()) {
      if (IsCooperativeGroupsDecl(rec)) {
        uses_cg = true;
      } else if (IsUserFile(sm_, rec->getLocation()) &&
                 !ResolveCudaType(rec->getNameAsString()).has_value()) {
        referenced_tags.push_back(rec->getCanonicalDecl());
      }
    } else if (const auto* et = qt->getAs<clang::EnumType>()) {
      if (const auto* ed = et->getDecl()) {
        if (IsUserFile(sm_, ed->getLocation())) {
          referenced_tags.push_back(ed->getCanonicalDecl());
        }
      }
    }
    return true;
  }

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (decl == nullptr || !decl->hasAttr<clang::CUDASharedAttr>()) {
      return true;
    }
    mmir::SharedAllocation alloc;
    alloc.name = decl->getNameAsString();
    const clang::QualType var_ty = decl->getType();
    clang::QualType elem_qt;
    if (const auto* arr = ctx_.getAsConstantArrayType(var_ty)) {
      elem_qt = arr->getElementType();
      llvm::SmallString<32> size_str;
      arr->getSize().toString(size_str, 10, false);
      alloc.count_expression = size_str.str().str();
      alloc.is_dynamic = false;
    } else if (const auto* inc_arr = ctx_.getAsIncompleteArrayType(var_ty)) {
      if (!decl->hasExternalStorage()) {
        return true;  // validated in Pass 2
      }
      elem_qt = inc_arr->getElementType();
      alloc.is_dynamic = true;
    } else if (const auto* dep_arr = llvm::dyn_cast<clang::DependentSizedArrayType>(var_ty)) {
      elem_qt = dep_arr->getElementType();
      alloc.count_expression =
          GetSourceTextForRange(sm_, lang_opts_, dep_arr->getSizeExpr()->getSourceRange());
      alloc.is_dynamic = false;
    } else {
      return true;
    }
    const auto elem_dt = ResolveQualType(elem_qt, ctx_);
    if (elem_dt.has_value()) {
      if (elem_dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
        return true;
      }
      alloc.element_type = *elem_dt;
    } else {
      std::string custom = ResolveCustomMslType(elem_qt, ctx_, &uses_cg);
      if (custom.empty()) {
        return true;
      }
      alloc.custom_type_name = std::move(custom);
    }
    shared_allocs.push_back(std::move(alloc));
    return true;
  }

  std::uint32_t required_builtins = mmir::BuiltinFlag::kNone;
  bool uses_cg = false;
  bool uses_warp_size = false;
  bool uses_sub32_tile = false;
  std::vector<const clang::FunctionDecl*> callees;
  std::vector<const clang::VarDecl*> referenced_globals;
  std::vector<const clang::TagDecl*> referenced_tags;
  std::vector<mmir::SharedAllocation> shared_allocs;

 private:
  clang::ASTContext& ctx_;
  const clang::SourceManager& sm_;
  const clang::LangOptions& lang_opts_;
  Fp64Policy fp64_policy_;
};

class DeviceExtractorVisitor : public clang::RecursiveASTVisitor<DeviceExtractorVisitor> {
 public:
  DeviceExtractorVisitor(clang::ASTContext& ctx, Fp64Policy fp64_policy, std::string_view full_source,
                         mmir::Module* out_module,
                         std::vector<std::pair<unsigned, unsigned>>* out_device_ranges)
      : ctx_(ctx),
        sm_(ctx.getSourceManager()),
        lang_opts_(ctx.getLangOpts()),
        fp64_policy_(fp64_policy),
        full_source_(full_source),
        module_(out_module),
        device_ranges_(out_device_ranges),
        source_has_symbol_api_(full_source.find("cudaMemcpyToSymbol") != std::string_view::npos ||
                               full_source.find("cudaGetSymbolAddress") != std::string_view::npos) {}

  [[nodiscard]] DiagnosticCode error() const noexcept { return error_; }
  [[nodiscard]] const std::string& error_detail() const noexcept { return error_detail_; }

  bool shouldVisitTemplateInstantiations() const { return true; }

  bool VisitNamespaceAliasDecl(clang::NamespaceAliasDecl* decl) {
    if (decl == nullptr || !IsUserFile(sm_, decl->getLocation())) {
      return true;
    }
    if (const auto* target = llvm::dyn_cast_or_null<clang::NamespaceDecl>(decl->getNamespace())) {
      if (target->getNameAsString() == "cooperative_groups") {
        module_->uses_cooperative_groups = true;
        const std::string alias = decl->getNameAsString();
        if (std::find(module_->cg_namespace_aliases.begin(), module_->cg_namespace_aliases.end(),
                      alias) == module_->cg_namespace_aliases.end()) {
          module_->cg_namespace_aliases.push_back(alias);
        }
      }
    }
    return true;
  }

  bool VisitTypedefNameDecl(clang::TypedefNameDecl* decl) {
    if (decl == nullptr || !IsFromMainFile(sm_, decl->getLocation())) {
      return true;
    }
    if (!decl->getDeclContext()->isTranslationUnit()) {
      return true;
    }
    const std::string name = decl->getNameAsString();
    if (name == "uchar" || name == "ushort" || name == "uint" || name == "ulong") {
      return true;
    }
    if (decl->getUnderlyingType()->isFunctionPointerType()) {
      return true;
    }
    if (auto dt = ResolveQualType(decl->getUnderlyingType(), ctx_)) {
      if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
        return true;
      }
      module_->type_decls.push_back("using " + name + " = " + std::string(MslTypeName(*dt)) + ";");
    }
    return true;
  }

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (error_ != DiagnosticCode::kOk || decl == nullptr || !decl->isFileVarDecl() ||
        !IsUserFile(sm_, decl->getLocation())) {
      return error_ == DiagnosticCode::kOk;
    }
    if (decl->hasAttr<clang::HIPManagedAttr>()) {
      SetError(DiagnosticCode::kUnsupportedConstruct, decl->getLocation(),
               "__managed__ variable '" + decl->getNameAsString() + "' is not supported");
      return false;
    }
    if (decl->hasAttr<clang::CUDAConstantAttr>()) {
      const bool needs_mutable =
          !decl->hasInit() ||
          (source_has_symbol_api_ &&
           full_source_.find(decl->getNameAsString()) != std::string_view::npos);
      if (needs_mutable) {
        mmir::MutableConstantBinding mc;
        if (BuildMutableConstantBinding(decl, &mc)) {
          mutable_constant_map_[decl->getCanonicalDecl()] = std::move(mc);
        }
        return error_ == DiagnosticCode::kOk;
      }
      if (!IsFromMainFile(sm_, decl->getLocation())) {
        constant_candidates_[decl->getCanonicalDecl()] = decl;
        return true;
      }
      if (!EmitConstantGlobalDecl(decl)) {
        return false;
      }
      return true;
    }
    if (decl->hasInit() && (decl->isConstexpr() || decl->getType().isConstQualified()) &&
        !IsCooperativeGroupsDecl(decl)) {
      constant_candidates_[decl->getCanonicalDecl()] = decl;
    }
    return true;
  }

  bool VisitFunctionDecl(clang::FunctionDecl* decl) {
    if (error_ != DiagnosticCode::kOk || decl == nullptr) {
      return error_ == DiagnosticCode::kOk;
    }
    if (!decl->isThisDeclarationADefinition() || !decl->hasBody()) {
      return true;
    }
    if (decl->getDescribedFunctionTemplate() != nullptr) {
      return true;  // skip uninstantiated patterns; concrete specializations are visited
    }
    const bool in_main = IsFromMainFile(sm_, decl->getLocation());
    const bool in_user = IsUserFile(sm_, decl->getLocation());
    if (!in_user) {
      return true;
    }
    if (IsCooperativeGroupsDecl(decl)) {
      return true;
    }

    const bool is_global = decl->hasAttr<clang::CUDAGlobalAttr>();
    const bool is_device = decl->hasAttr<clang::CUDADeviceAttr>();
    if (!is_global && !is_device) {
      return true;
    }
    if (is_global && !in_main) {
      return true;
    }
    if (!in_main && (decl->isOverloadedOperator() ||
                     IsExternalMetalBuiltinCollision(decl->getNameAsString()))) {
      return true;
    }

    const std::string mangled = MangleFunctionName(decl, ctx_);
    const std::string key = (is_global ? "G:" : "D:") + mangled + ":" +
                            CanonicalParamSignature(decl, ctx_);
    if (!seen_fn_keys_.insert(key).second) {
      return true;
    }

    if (in_main && device_ranges_ != nullptr) {
      const clang::SourceLocation begin = sm_.getExpansionLoc(decl->getBeginLoc());
      const clang::SourceLocation end = clang::Lexer::getLocForEndOfToken(
          sm_.getExpansionLoc(decl->getEndLoc()), 0, sm_, lang_opts_);
      if (begin.isValid() && end.isValid() && sm_.isInMainFile(begin) && sm_.isInMainFile(end)) {
        const unsigned start_off = sm_.getFileOffset(begin);
        const unsigned end_off = sm_.getFileOffset(end);
        if (end_off >= start_off) {
          device_ranges_->emplace_back(start_off, end_off);
        }
      }
    }

    if (is_global) {
      collected_kernels_.push_back(decl);
    } else {
      collected_devices_[decl->getCanonicalDecl()] = decl;
      collected_device_order_.push_back(decl);
    }
    return true;
  }

  DiagnosticCode Finalize() {
    if (error_ != DiagnosticCode::kOk) {
      return error_;
    }

    // 1. Scan all collected kernels and device helpers.
    struct ScanRecord {
      clang::FunctionDecl* decl = nullptr;
      std::string mangled_name;
      CallAndBuiltinScanner scan;
    };

    std::unordered_map<const clang::FunctionDecl*, ScanRecord> kernel_scans;
    std::unordered_map<const clang::FunctionDecl*, ScanRecord> device_scans;

    auto scan_one = [&](clang::FunctionDecl* d) -> ScanRecord {
      ScanRecord rec{d, MangleFunctionName(d, ctx_), CallAndBuiltinScanner(ctx_, fp64_policy_)};
      rec.scan.TraverseStmt(d->getBody());
      return rec;
    };

    for (clang::FunctionDecl* k : collected_kernels_) {
      kernel_scans.emplace(k->getCanonicalDecl(), scan_one(k));
    }
    for (clang::FunctionDecl* d : collected_device_order_) {
      device_scans.emplace(d->getCanonicalDecl(), scan_one(d));
    }

    // 2. Reachability BFS from all kernels to find active __device__ helpers.
    std::unordered_set<const clang::FunctionDecl*> active_devices;
    std::queue<const clang::FunctionDecl*> work;
    for (clang::FunctionDecl* k : collected_kernels_) {
      const auto& ks = kernel_scans.at(k->getCanonicalDecl());
      if (ks.scan.uses_cg) {
        module_->uses_cooperative_groups = true;
      }
      if (ks.scan.uses_warp_size) {
        module_->uses_warp_size = true;
      }
      for (const clang::FunctionDecl* c : ks.scan.callees) {
        if (collected_devices_.contains(c) && active_devices.insert(c).second) {
          work.push(c);
        }
      }
    }
    while (!work.empty()) {
      const clang::FunctionDecl* cur = work.front();
      work.pop();
      const auto& ds = device_scans.at(cur);
      if (ds.scan.uses_cg) {
        module_->uses_cooperative_groups = true;
      }
      if (ds.scan.uses_warp_size) {
        module_->uses_warp_size = true;
      }
      for (const clang::FunctionDecl* c : ds.scan.callees) {
        if (collected_devices_.contains(c) && active_devices.insert(c).second) {
          work.push(c);
        }
      }
    }

    // Also include main-file __device__ helpers even if unreferenced by a kernel (preserves
    // existing single-TU error checks like recursion/fp64/unsupported tests).
    for (clang::FunctionDecl* d : collected_device_order_) {
      if (IsFromMainFile(sm_, d->getLocation())) {
        const auto canon = d->getCanonicalDecl();
        if (active_devices.insert(canon).second) {
          if (device_scans.at(canon).scan.uses_cg) {
            module_->uses_cooperative_groups = true;
          }
          if (device_scans.at(canon).scan.uses_warp_size) {
            module_->uses_warp_size = true;
          }
        }
      }
    }

    // 3. Emit referenced user POD types and constexpr/static const globals.
    std::unordered_set<const clang::TagDecl*> emitted_tags;
    auto maybe_emit_tag = [&](const clang::TagDecl* td) {
      if (td == nullptr || !emitted_tags.insert(td).second) {
        return;
      }
      const auto* def = td->getDefinition();
      if (def == nullptr || !IsUserFile(sm_, def->getLocation()) || IsCooperativeGroupsDecl(def)) {
        return;
      }
      if (ResolveCudaType(def->getNameAsString()).has_value()) {
        return;
      }
      std::string text =
          StripDeviceQualifiersFromText(GetSourceTextForRange(sm_, lang_opts_, def->getSourceRange()));
      if (!text.empty()) {
        if (text.back() != ';') {
          text.push_back(';');
        }
        module_->type_decls.push_back(std::move(text));
      }
    };

    auto maybe_emit_globals = [&](const std::vector<const clang::VarDecl*>& refs) -> bool {
      for (const clang::VarDecl* gv : refs) {
        if (mutable_constant_map_.contains(gv)) {
          continue;
        }
        const auto it = constant_candidates_.find(gv);
        if (it == constant_candidates_.end()) {
          continue;
        }
        clang::VarDecl* vd = it->second;
        if (!EmitConstantGlobalDecl(vd)) {
          return false;
        }
      }
      return true;
    };

    for (clang::FunctionDecl* k : collected_kernels_) {
      const auto& ks = kernel_scans.at(k->getCanonicalDecl());
      for (const auto* td : ks.scan.referenced_tags) {
        maybe_emit_tag(td);
      }
      if (!maybe_emit_globals(ks.scan.referenced_globals)) {
        return error_;
      }
    }
    for (const clang::FunctionDecl* dc : active_devices) {
      const auto& ds = device_scans.at(dc);
      for (const auto* td : ds.scan.referenced_tags) {
        maybe_emit_tag(td);
      }
      if (!maybe_emit_globals(ds.scan.referenced_globals)) {
        return error_;
      }
    }

    // 4. Topological sort active __device__ functions (callees before callers).
    std::vector<const clang::FunctionDecl*> topo_devices;
    std::unordered_map<const clang::FunctionDecl*, int> visit_state;  // 0=unvisited,1=active,2=done
    std::function<void(const clang::FunctionDecl*)> dfs = [&](const clang::FunctionDecl* fn) {
      if (visit_state[fn] != 0) {
        return;
      }
      visit_state[fn] = 1;
      for (const clang::FunctionDecl* c : device_scans.at(fn).scan.callees) {
        if (active_devices.contains(c)) {
          dfs(c);
        }
      }
      visit_state[fn] = 2;
      topo_devices.push_back(fn);
    };
    for (clang::FunctionDecl* d : collected_device_order_) {
      const auto canon = d->getCanonicalDecl();
      if (active_devices.contains(canon)) {
        dfs(canon);
      }
    }

    // 5. Fixed-point propagation of mutable_constants, required_builtins, and hoisted_shared.
    auto append_unique_mc = [](std::vector<mmir::MutableConstantBinding>* dst,
                               const mmir::MutableConstantBinding& src) -> bool {
      for (const auto& existing : *dst) {
        if (existing.name == src.name) {
          return false;
        }
      }
      dst->push_back(src);
      return true;
    };

    std::unordered_map<const clang::FunctionDecl*, DeviceCallInfo> device_call_map;
    for (const clang::FunctionDecl* dc : topo_devices) {
      const auto& rec = device_scans.at(dc);
      DeviceCallInfo info;
      info.mangled_name = rec.mangled_name;
      info.required_builtins = rec.scan.required_builtins;
      for (const clang::VarDecl* gv : rec.scan.referenced_globals) {
        const auto mit = mutable_constant_map_.find(gv);
        if (mit != mutable_constant_map_.end()) {
          (void)append_unique_mc(&info.mutable_constants, mit->second);
        }
      }
      for (const auto& sa : rec.scan.shared_allocs) {
        mmir::HoistedSharedParam hp;
        hp.mangled_name = "__muda_smem_" + rec.mangled_name + "_" + sa.name;
        hp.local_name = sa.name;
        hp.alloc = sa;
        hp.is_own = true;
        info.hoisted_shared.push_back(std::move(hp));
      }
      device_call_map.emplace(dc, std::move(info));
    }

    auto append_unique_hoisted = [](std::vector<mmir::HoistedSharedParam>* dst,
                                    const mmir::HoistedSharedParam& src) -> bool {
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
    };

    const std::size_t max_iters = topo_devices.size() + 2;
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
      bool changed = false;
      for (const clang::FunctionDecl* dc : topo_devices) {
        auto& caller_info = device_call_map.at(dc);
        for (const clang::FunctionDecl* c : device_scans.at(dc).scan.callees) {
          const auto cit = device_call_map.find(c);
          if (cit == device_call_map.end() || c == dc) {
            continue;
          }
          const auto& callee_info = cit->second;
          const std::uint32_t merged = caller_info.required_builtins | callee_info.required_builtins;
          if (merged != caller_info.required_builtins) {
            caller_info.required_builtins = merged;
            changed = true;
          }
          for (const auto& mc : callee_info.mutable_constants) {
            if (append_unique_mc(&caller_info.mutable_constants, mc)) {
              changed = true;
            }
          }
          for (const auto& hp : callee_info.hoisted_shared) {
            if (append_unique_hoisted(&caller_info.hoisted_shared, hp)) {
              changed = true;
            }
          }
        }
      }
      if (!changed) {
        break;
      }
    }

    // 6. Lower active __device__ functions in topological order.
    for (const clang::FunctionDecl* dc : topo_devices) {
      clang::FunctionDecl* decl = collected_devices_.at(dc);
      const auto& rec = device_scans.at(dc);
      const auto& info = device_call_map.at(dc);

      mmir::DeviceFunction dev_fn;
      dev_fn.name = rec.mangled_name;
      if (decl->isFunctionTemplateSpecialization()) {
        dev_fn.template_base_name = decl->getNameAsString();
        if (!BuildTemplatePrologue(decl, &dev_fn.template_prologue)) {
          return error_;
        }
      }
      if (decl->getReturnType()->isVoidType()) {
        dev_fn.returns_void = true;
      } else {
        const auto ret_dt = ResolveQualType(decl->getReturnType(), ctx_);
        if (ret_dt.has_value()) {
          if (ret_dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
            SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
                     "__device__ function '" + dev_fn.name +
                         "' returns double (requires --muda-fp64)");
            return error_;
          }
          dev_fn.return_type = *ret_dt;
        } else {
          std::string custom =
              ResolveCustomMslType(decl->getReturnType(), ctx_, &module_->uses_cooperative_groups);
          if (custom.empty()) {
            SetError(DiagnosticCode::kUnsupportedParameterType, decl->getLocation(),
                     "unsupported return type in __device__ function '" + dev_fn.name + "'");
            return error_;
          }
          dev_fn.custom_return_type = std::move(custom);
        }
      }

      const DiagnosticCode param_err =
          ExtractParameters(decl, /*is_device_fn=*/true, &dev_fn.parameters);
      if (param_err != DiagnosticCode::kOk) {
        error_ = param_err;
        return error_;
      }

      dev_fn.mutable_constants = info.mutable_constants;
      dev_fn.shared_allocations = rec.scan.shared_allocs;
      dev_fn.hoisted_shared = info.hoisted_shared;
      dev_fn.required_builtins = info.required_builtins;

      const DiagnosticCode body_err =
          LowerBody(decl, /*allow_shared=*/true, &dev_fn.shared_allocations, &device_call_map,
                    &dev_fn.lowered_body);
      if (body_err != DiagnosticCode::kOk) {
        error_ = body_err;
        return error_;
      }
      module_->device_functions.push_back(std::move(dev_fn));
    }

    // 7. Lower __global__ kernels and propagate hoisted_shared / builtins from callees.
    for (clang::FunctionDecl* decl : collected_kernels_) {
      if (const auto* body = decl->getBody()) {
        const clang::SourceLocation b = sm_.getExpansionLoc(body->getBeginLoc());
        const clang::SourceLocation e = sm_.getExpansionLoc(body->getEndLoc());
        if (b.isValid() && e.isValid()) {
          const std::string raw =
              clang::Lexer::getSourceText(clang::CharSourceRange::getTokenRange(b, e), sm_,
                                          lang_opts_)
                  .str();
          if (raw.find("<<<") != std::string::npos) {
            SetError(DiagnosticCode::kDynamicParallelismUnsupported, b,
                     "kernel launch <<<...>>> inside '" + decl->getNameAsString() + "'");
            return error_;
          }
        }
      }

      if (!decl->getReturnType()->isVoidType()) {
        SetError(DiagnosticCode::kNonVoidKernelReturn, decl->getLocation(),
                 "kernel '" + decl->getNameAsString() + "' must return void");
        return error_;
      }

      const auto& rec = kernel_scans.at(decl->getCanonicalDecl());
      mmir::KernelFunction kernel_fn;
      kernel_fn.name = rec.mangled_name;
      kernel_fn.msl_name = kernel_fn.name;
      if (decl->isFunctionTemplateSpecialization()) {
        kernel_fn.template_base_name = decl->getNameAsString();
        if (!BuildTemplatePrologue(decl, &kernel_fn.template_prologue)) {
          return error_;
        }
      }

      const DiagnosticCode param_err =
          ExtractParameters(decl, /*is_device_fn=*/false, &kernel_fn.parameters);
      if (param_err != DiagnosticCode::kOk) {
        error_ = param_err;
        return error_;
      }

      kernel_fn.required_builtins = rec.scan.required_builtins;
      for (const clang::VarDecl* gv : rec.scan.referenced_globals) {
        const auto mit = mutable_constant_map_.find(gv);
        if (mit != mutable_constant_map_.end()) {
          (void)append_unique_mc(&kernel_fn.mutable_constants, mit->second);
        }
      }
      for (const clang::FunctionDecl* c : rec.scan.callees) {
        const auto cit = device_call_map.find(c);
        if (cit == device_call_map.end()) {
          continue;
        }
        kernel_fn.required_builtins |= cit->second.required_builtins;
        for (const auto& mc : cit->second.mutable_constants) {
          (void)append_unique_mc(&kernel_fn.mutable_constants, mc);
        }
        for (const auto& hp : cit->second.hoisted_shared) {
          (void)append_unique_hoisted(&kernel_fn.hoisted_shared, hp);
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

      const DiagnosticCode body_err =
          LowerBody(decl, /*allow_shared=*/true, &kernel_fn.shared_allocations, &device_call_map,
                    &kernel_fn.lowered_body, /*collect_shared=*/true);
      if (body_err != DiagnosticCode::kOk) {
        error_ = body_err;
        return error_;
      }
      module_->kernels.push_back(std::move(kernel_fn));
    }

    bool any_sub32_tile = false;
    for (clang::FunctionDecl* k : collected_kernels_) {
      if (kernel_scans.at(k->getCanonicalDecl()).scan.uses_sub32_tile) {
        any_sub32_tile = true;
        break;
      }
    }
    if (!any_sub32_tile) {
      for (const clang::FunctionDecl* dc : active_devices) {
        if (device_scans.at(dc).scan.uses_sub32_tile) {
          any_sub32_tile = true;
          break;
        }
      }
    }
    if (any_sub32_tile) {
      module_->warnings.emplace_back(
          "Sub-32 cooperative_groups::tiled_partition detected: Metal has no masked sub-SIMD "
          "execution barrier; sync() uses a Metal 3.2 SIMD-scoped memory fence "
          "(atomic_thread_fence) instead of a divergent barrier.");
    }

    return DiagnosticCode::kOk;
  }

 private:
  void SetError(DiagnosticCode code, clang::SourceLocation loc, std::string_view msg) {
    if (error_ == DiagnosticCode::kOk) {
      error_ = code;
      error_detail_ = FormatLocDetail(sm_, loc, msg);
    }
  }

  bool BuildMutableConstantBinding(const clang::VarDecl* decl,
                                   mmir::MutableConstantBinding* out) {
    const clang::QualType raw_ty = decl->getType().getUnqualifiedType();
    clang::QualType elem_qt = raw_ty;
    bool is_array = false;
    if (const auto* arr = ctx_.getAsConstantArrayType(raw_ty)) {
      elem_qt = arr->getElementType().getUnqualifiedType();
      is_array = true;
    }
    out->name = decl->getNameAsString();
    out->is_array = is_array;
    out->byte_size = static_cast<std::size_t>(ctx_.getTypeSizeInChars(raw_ty).getQuantity());
    const auto dt = ResolveQualType(elem_qt, ctx_);
    if (dt.has_value()) {
      if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
        SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
                 "__constant__ double variable '" + out->name + "' requires --muda-fp64");
        return false;
      }
      out->element_type = *dt;
    } else {
      std::string custom = ResolveCustomMslType(elem_qt, ctx_, &module_->uses_cooperative_groups);
      if (custom.empty()) {
        SetError(DiagnosticCode::kUnsupportedConstruct, decl->getLocation(),
                 "unsupported __constant__ type for '" + out->name + "'");
        return false;
      }
      out->custom_type_name = std::move(custom);
    }
    return true;
  }

  bool EmitConstantGlobalDecl(clang::VarDecl* decl) {
    const clang::VarDecl* canon = decl->getCanonicalDecl();
    if (!emitted_constants_.insert(canon).second) {
      return true;
    }

    const clang::QualType raw_ty = decl->getType().getUnqualifiedType();
    clang::QualType elem_qt = raw_ty;
    std::string array_suffix;
    if (const auto* arr = ctx_.getAsConstantArrayType(raw_ty)) {
      elem_qt = arr->getElementType().getUnqualifiedType();
      llvm::SmallString<32> size_str;
      arr->getSize().toString(size_str, 10, false);
      array_suffix = "[" + std::string(size_str.data(), size_str.size()) + "]";
    }

    std::string msl_type;
    const auto dt = ResolveQualType(elem_qt, ctx_);
    if (dt.has_value()) {
      if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
        SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
                 "__constant__ double variable '" + decl->getNameAsString() +
                     "' requires --muda-fp64");
        return false;
      }
      msl_type = std::string(MslTypeName(*dt));
    } else {
      msl_type = ResolveCustomMslType(elem_qt, ctx_, &module_->uses_cooperative_groups);
    }
    if (msl_type.empty()) {
      SetError(DiagnosticCode::kUnsupportedConstruct, decl->getLocation(),
               "unsupported __constant__ type for '" + decl->getNameAsString() + "'");
      return false;
    }

    const clang::Expr* init = decl->getInit();
    if (init == nullptr) {
      return true;
    }
    std::string init_text = GetSourceTextForRange(sm_, lang_opts_, init->getSourceRange());
    if (init_text.empty()) {
      return true;
    }
    // Rewrite common CUDA vector constructors inside constant initializers.
    clang::Rewriter init_rw(sm_, lang_opts_);
    BodyLoweringVisitor init_visitor(ctx_, init_rw, fp64_policy_, nullptr, false, nullptr,
                                     &module_->uses_cooperative_groups);
    init_visitor.TraverseStmt(const_cast<clang::Expr*>(init));
    if (init_visitor.error() == DiagnosticCode::kOk) {
      const clang::SourceLocation b = sm_.getExpansionLoc(init->getBeginLoc());
      const clang::SourceLocation e =
          clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(init->getEndLoc()), 0, sm_,
                                            lang_opts_);
      if (b.isValid() && e.isValid()) {
        init_text = init_rw.getRewrittenText(clang::CharSourceRange::getCharRange(b, e));
      }
    }

    module_->constant_decls.push_back("constant " + msl_type + " " + decl->getNameAsString() +
                                      array_suffix + " = " + init_text + ";");
    return true;
  }

  bool BuildTemplatePrologue(const clang::FunctionDecl* decl,
                             std::vector<std::string>* out_prologue) {
    const clang::FunctionTemplateDecl* tmpl = decl->getPrimaryTemplate();
    const clang::TemplateArgumentList* args = decl->getTemplateSpecializationArgs();
    if (tmpl == nullptr || args == nullptr) {
      return true;
    }
    const clang::TemplateParameterList* params = tmpl->getTemplateParameters();
    const unsigned count = std::min(params->size(), args->size());
    for (unsigned i = 0; i < count; ++i) {
      const clang::NamedDecl* param = params->getParam(i);
      const clang::TemplateArgument& arg = args->get(i);
      const std::string pname = param->getNameAsString();
      if (pname.empty()) {
        continue;
      }
      if (llvm::isa<clang::TemplateTypeParmDecl>(param) &&
          arg.getKind() == clang::TemplateArgument::Type) {
        const clang::QualType aqt = arg.getAsType();
        const auto dt = ResolveQualType(aqt, ctx_);
        std::string msl_t;
        if (dt.has_value()) {
          if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
            SetError(DiagnosticCode::kNativeFp64Unsupported, decl->getLocation(),
                     "template argument 'double' requires --muda-fp64");
            return false;
          }
          msl_t = std::string(MslTypeName(*dt));
        } else {
          msl_t = ResolveCustomMslType(aqt, ctx_, &module_->uses_cooperative_groups);
        }
        if (msl_t.empty()) {
          clang::PrintingPolicy policy(ctx_.getLangOpts());
          policy.SuppressTagKeyword = true;
          msl_t = aqt.getUnqualifiedType().getAsString(policy);
        }
        out_prologue->push_back("using " + pname + " = " + msl_t + ";");
      } else if (const auto* nttp = llvm::dyn_cast<clang::NonTypeTemplateParmDecl>(param)) {
        if (arg.getKind() == clang::TemplateArgument::Integral) {
          const auto dt = ResolveQualType(nttp->getType(), ctx_);
          const std::string_view msl_t = dt.has_value() ? MslTypeName(*dt) : "int";
          llvm::SmallString<32> vstr;
          arg.getAsIntegral().toString(vstr, 10, arg.getAsIntegral().isSigned());
          out_prologue->push_back("constexpr " + std::string(msl_t) + " " + pname + " = " +
                                  std::string(vstr.data(), vstr.size()) + ";");
        }
      }
    }
    return true;
  }

  DiagnosticCode ExtractParameters(clang::FunctionDecl* decl, bool is_device_fn,
                                   std::vector<KernelParameter>* out_params) {
    for (unsigned i = 0; i < decl->getNumParams(); ++i) {
      const clang::ParmVarDecl* pvd = decl->getParamDecl(i);
      const clang::QualType raw_ty = pvd->getType();

      if (raw_ty->isFunctionPointerType()) {
        SetError(DiagnosticCode::kFunctionPointerUnsupported, pvd->getLocation(),
                 "function pointer parameter '" + pvd->getNameAsString() + "' is not supported");
        return DiagnosticCode::kFunctionPointerUnsupported;
      }

      KernelParameter param;
      param.name = pvd->getNameAsString();
      if (param.name.empty()) {
        param.name = "_arg" + std::to_string(i);
        if (!is_device_fn) {
          SetError(DiagnosticCode::kMissingParameterName, pvd->getLocation(),
                   "kernel parameter " + std::to_string(i) + " in '" + decl->getNameAsString() +
                       "' is missing a name");
          return DiagnosticCode::kMissingParameterName;
        }
      }
      param.buffer_index = static_cast<std::size_t>(i);

      if (raw_ty->isPointerType()) {
        const clang::QualType pointee = raw_ty->getPointeeType();
        if (pointee->isFunctionType()) {
          SetError(DiagnosticCode::kFunctionPointerUnsupported, pvd->getLocation(),
                   "function pointer parameter '" + param.name + "' is not supported");
          return DiagnosticCode::kFunctionPointerUnsupported;
        }
        const auto dt = ResolveQualType(pointee, ctx_);
        if (dt.has_value()) {
          if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
            SetError(DiagnosticCode::kNativeFp64Unsupported, pvd->getLocation(),
                     "double pointer parameter '" + param.name + "' requires --muda-fp64");
            return DiagnosticCode::kNativeFp64Unsupported;
          }
          param.type = *dt;
        } else {
          std::string custom =
              ResolveCustomMslType(pointee, ctx_, &module_->uses_cooperative_groups);
          if (custom.empty()) {
            SetError(DiagnosticCode::kUnsupportedParameterType, pvd->getLocation(),
                     "unsupported pointer parameter type for '" + param.name + "' in '" +
                         decl->getNameAsString() + "'");
            return DiagnosticCode::kUnsupportedParameterType;
          }
          param.custom_type_name = std::move(custom);
        }
        param.binding_kind = ParameterBindingKind::kBufferPointer;
        param.address_space = AddressSpace::kDevice;
        param.access =
            pointee.isConstQualified() ? AccessQualifier::kReadOnly : AccessQualifier::kReadWrite;
      } else if (is_device_fn && raw_ty->isLValueReferenceType()) {
        // shortcut: __device__ T& assumes thread address space; add threadgroup/device overloads
        // if shared/global elements are passed by ref
        const clang::QualType pointee = raw_ty.getNonReferenceType();
        const auto dt = ResolveQualType(pointee, ctx_);
        if (dt.has_value()) {
          if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
            SetError(DiagnosticCode::kNativeFp64Unsupported, pvd->getLocation(),
                     "double reference parameter '" + param.name + "' requires --muda-fp64");
            return DiagnosticCode::kNativeFp64Unsupported;
          }
          param.type = *dt;
        } else {
          std::string custom =
              ResolveCustomMslType(pointee, ctx_, &module_->uses_cooperative_groups);
          if (custom.empty()) {
            SetError(DiagnosticCode::kUnsupportedParameterType, pvd->getLocation(),
                     "unsupported reference parameter type for '" + param.name + "' in '" +
                         decl->getNameAsString() + "'");
            return DiagnosticCode::kUnsupportedParameterType;
          }
          param.custom_type_name = std::move(custom);
        }
        param.is_reference = true;
        param.binding_kind = ParameterBindingKind::kConstantValue;
        param.address_space = AddressSpace::kThread;
        param.access =
            pointee.isConstQualified() ? AccessQualifier::kReadOnly : AccessQualifier::kReadWrite;
      } else {
        const auto dt = ResolveQualType(raw_ty, ctx_);
        if (dt.has_value()) {
          if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
            SetError(DiagnosticCode::kNativeFp64Unsupported, pvd->getLocation(),
                     "double parameter '" + param.name + "' requires --muda-fp64");
            return DiagnosticCode::kNativeFp64Unsupported;
          }
          param.type = *dt;
        } else {
          std::string custom =
              ResolveCustomMslType(raw_ty, ctx_, &module_->uses_cooperative_groups);
          if (custom.empty()) {
            SetError(DiagnosticCode::kUnsupportedParameterType, pvd->getLocation(),
                     "unsupported parameter type '" + raw_ty.getAsString() + "' for '" +
                         param.name + "' in '" + decl->getNameAsString() + "'");
            return DiagnosticCode::kUnsupportedParameterType;
          }
          param.custom_type_name = std::move(custom);
          param.custom_byte_size =
              static_cast<std::size_t>(ctx_.getTypeSizeInChars(raw_ty).getQuantity());
        }
        param.binding_kind = ParameterBindingKind::kConstantValue;
        param.address_space = AddressSpace::kConstant;
        param.access = AccessQualifier::kReadOnly;
      }
      out_params->push_back(std::move(param));
    }
    return DiagnosticCode::kOk;
  }

  DiagnosticCode LowerBody(
      clang::FunctionDecl* decl, bool allow_shared,
      std::vector<mmir::SharedAllocation>* shared_list,
      const std::unordered_map<const clang::FunctionDecl*, DeviceCallInfo>* device_call_map,
      std::string* out_lowered, bool collect_shared = false) {
    clang::Stmt* body = decl->getBody();
    const auto* compound = llvm::dyn_cast_or_null<clang::CompoundStmt>(body);
    if (compound == nullptr) {
      SetError(DiagnosticCode::kMissingKernelBody, decl->getLocation(),
               "missing body for '" + decl->getNameAsString() + "'");
      return DiagnosticCode::kMissingKernelBody;
    }

    clang::Rewriter rewriter(sm_, lang_opts_);
    std::vector<mmir::SharedAllocation> dummy_shared;
    std::vector<mmir::SharedAllocation>* sink =
        collect_shared ? shared_list : &dummy_shared;
    BodyLoweringVisitor visitor(ctx_, rewriter, fp64_policy_, sink, allow_shared, device_call_map,
                                &module_->uses_cooperative_groups, &module_->uses_warp_size);
    if (shared_list != nullptr) {
      visitor.SeedSharedNames(*shared_list);
    }
    visitor.TraverseStmt(body);
    if (visitor.error() != DiagnosticCode::kOk) {
      error_ = visitor.error();
      error_detail_ = visitor.error_detail();
      return visitor.error();
    }

    const clang::SourceLocation lbrace = sm_.getExpansionLoc(compound->getLBracLoc());
    const clang::SourceLocation rbrace = sm_.getExpansionLoc(compound->getRBracLoc());
    if (!lbrace.isValid() || !rbrace.isValid()) {
      SetError(DiagnosticCode::kUnterminatedKernelBody, decl->getLocation(),
               "unterminated body for '" + decl->getNameAsString() + "'");
      return DiagnosticCode::kUnterminatedKernelBody;
    }
    const clang::SourceLocation content_begin = lbrace.getLocWithOffset(1);
    if (content_begin == rbrace) {
      out_lowered->clear();
      return DiagnosticCode::kOk;
    }
    *out_lowered =
        rewriter.getRewrittenText(clang::CharSourceRange::getCharRange(content_begin, rbrace));
    return DiagnosticCode::kOk;
  }

  clang::ASTContext& ctx_;
  clang::SourceManager& sm_;
  const clang::LangOptions& lang_opts_;
  Fp64Policy fp64_policy_;
  std::string_view full_source_;
  mmir::Module* module_;
  std::vector<std::pair<unsigned, unsigned>>* device_ranges_;
  bool source_has_symbol_api_ = false;
  std::unordered_set<std::string> seen_fn_keys_;
  std::unordered_set<const clang::VarDecl*> emitted_constants_;
  std::unordered_map<const clang::VarDecl*, clang::VarDecl*> constant_candidates_;
  std::unordered_map<const clang::VarDecl*, mmir::MutableConstantBinding> mutable_constant_map_;
  std::vector<clang::FunctionDecl*> collected_kernels_;
  std::unordered_map<const clang::FunctionDecl*, clang::FunctionDecl*> collected_devices_;
  std::vector<clang::FunctionDecl*> collected_device_order_;
  DiagnosticCode error_ = DiagnosticCode::kOk;
  std::string error_detail_;
};

class DeviceExtractorConsumer : public clang::ASTConsumer {
 public:
  DeviceExtractorConsumer(clang::ASTContext& ctx, Fp64Policy fp64_policy,
                          std::string_view full_source, mmir::Module* out_module,
                          std::vector<std::pair<unsigned, unsigned>>* out_device_ranges,
                          DiagnosticCode* out_error, std::string* out_error_detail)
      : visitor_(ctx, fp64_policy, full_source, out_module, out_device_ranges),
        out_error_(out_error),
        out_error_detail_(out_error_detail) {}

  void HandleTranslationUnit(clang::ASTContext& ctx) override {
    visitor_.TraverseDecl(ctx.getTranslationUnitDecl());
    *out_error_ = visitor_.Finalize();
    if (out_error_detail_ != nullptr) {
      *out_error_detail_ = visitor_.error_detail();
    }
  }

 private:
  DeviceExtractorVisitor visitor_;
  DiagnosticCode* out_error_;
  std::string* out_error_detail_;
};

class DeviceExtractorAction : public clang::ASTFrontendAction {
 public:
  DeviceExtractorAction(Fp64Policy fp64_policy, std::string_view full_source,
                        mmir::Module* out_module,
                        std::vector<std::pair<unsigned, unsigned>>* out_device_ranges,
                        DiagnosticCode* out_error, std::string* out_error_detail)
      : fp64_policy_(fp64_policy),
        full_source_(full_source),
        module_(out_module),
        device_ranges_(out_device_ranges),
        out_error_(out_error),
        out_error_detail_(out_error_detail) {}

  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance& compiler,
                                                        llvm::StringRef) override {
    compiler.getPreprocessor().addPPCallbacks(std::make_unique<UserMacroCollector>(
        compiler.getSourceManager(), compiler.getLangOpts(), &module_->macro_defs));
    return std::make_unique<DeviceExtractorConsumer>(compiler.getASTContext(), fp64_policy_,
                                                     full_source_, module_, device_ranges_,
                                                     out_error_, out_error_detail_);
  }

 private:
  Fp64Policy fp64_policy_;
  std::string_view full_source_;
  mmir::Module* module_;
  std::vector<std::pair<unsigned, unsigned>>* device_ranges_;
  DiagnosticCode* out_error_;
  std::string* out_error_detail_;
};

}  // namespace

TranslationResult TranslateCudaToMslWithClang(std::string_view source,
                                              const TranslationOptions& options) {
  TranslationResult result;
  mmir::Module module;
  module.fp64_policy = options.fp64_policy;

  DiagnosticCode extract_error = DiagnosticCode::kOk;
  std::string extract_detail;
  std::vector<std::pair<unsigned, unsigned>> device_ranges;
  std::vector<ClangErrorDiagnostic> errors;
  auto action = std::make_unique<DeviceExtractorAction>(options.fp64_policy, source, &module,
                                                        &device_ranges, &extract_error,
                                                        &extract_detail);
  (void)RunClangFrontendAction(source, /*device_only=*/true, std::move(action), &errors, options);

  if (extract_error != DiagnosticCode::kOk) {
    result.code = extract_error;
    result.detail = std::move(extract_detail);
    return result;
  }

  for (const ClangErrorDiagnostic& err : errors) {
    const std::string& msg = err.message;
    if (msg.find("kernel launch") != std::string::npos ||
        msg.find("global function call") != std::string::npos ||
        msg.find("call to __global__ function") != std::string::npos ||
        msg.find("dynamic parallelism") != std::string::npos ||
        msg.find("cudaLaunchKernel") != std::string::npos) {
      result.code = DiagnosticCode::kDynamicParallelismUnsupported;
      result.detail = FormatClangDiagnostic(err);
      return result;
    }
  }

  for (const ClangErrorDiagnostic& err : errors) {
    if (!err.in_main_file) {
      continue;
    }
    for (const auto& [start_off, end_off] : device_ranges) {
      if (err.offset >= start_off && err.offset <= end_off) {
        result.code = DiagnosticCode::kMalformedKernelDeclaration;
        result.detail = FormatClangDiagnostic(err);
        return result;
      }
    }
  }

  const DiagnosticCode verify_status = mmir::VerifyModule(module);
  if (verify_status != DiagnosticCode::kOk) {
    result.code = verify_status;
    if (!errors.empty()) {
      for (const ClangErrorDiagnostic& err : errors) {
        if (err.in_main_file) {
          result.detail = FormatClangDiagnostic(err);
          break;
        }
      }
      if (result.detail.empty()) {
        result.detail = FormatClangDiagnostic(errors.front());
      }
    }
    return result;
  }

  result.code = DiagnosticCode::kOk;
  result.warnings = module.warnings;
  result.msl = mmir::EmitMslModule(module);
  result.kernels.reserve(module.kernels.size());
  for (const mmir::KernelFunction& kernel_fn : module.kernels) {
    TranslatedKernel tk;
    tk.name = kernel_fn.name;
    tk.msl_name = kernel_fn.msl_name;
    tk.template_base_name = kernel_fn.template_base_name;
    tk.parameters = kernel_fn.parameters;
    tk.uses_dynamic_shared_memory = kernel_fn.uses_dynamic_shared_memory();
    tk.msl = mmir::EmitMslKernel(module, kernel_fn);
    result.kernels.push_back(std::move(tk));
  }
  result.kernel = result.kernels.front();
  result.kernel.msl = result.msl;
  return result;
}

}  // namespace muda::compiler::clang_frontend
