/**
 * @file clang_device_extractor.cpp
 * @brief Clang LibTooling AST extractor lowering CUDA C++ device code to MMIR/MSL.
 */

#include "clang_device_extractor.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <string_view>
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
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/Expr.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/Stmt.h>
#include <clang/AST/Type.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Lex/Lexer.h>
#include <clang/Rewrite/Core/Rewriter.h>
#include <llvm/ADT/SmallString.h>
#pragma clang diagnostic pop

#include "../type_table.hpp"
#include "clang_vfs_args.hpp"
#include "muda/compiler/mmir.hpp"

namespace muda::compiler::clang_frontend {
namespace {

[[nodiscard]] std::string_view TrimView(std::string_view text) noexcept {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1);
  }
  return text;
}

void ExtractUserIncludes(std::string_view source, std::vector<std::string>* out_includes) {
  if (out_includes == nullptr) {
    return;
  }
  std::size_t cursor = 0;
  while (cursor < source.size()) {
    const std::size_t line_end = source.find('\n', cursor);
    const std::string_view line = (line_end == std::string_view::npos)
                                      ? source.substr(cursor)
                                      : source.substr(cursor, line_end - cursor);
    std::string_view sv = TrimView(line);
    if (sv.starts_with('#')) {
      sv.remove_prefix(1);
      sv = TrimView(sv);
      if (sv.starts_with("include")) {
        sv.remove_prefix(7);
        sv = TrimView(sv);
        if (sv.starts_with('"') && line.find("cuda_runtime.h") == std::string_view::npos &&
            line.find("cuda.h") == std::string_view::npos &&
            line.find("cuda_fp16.h") == std::string_view::npos) {
          out_includes->emplace_back(TrimView(line));
        }
      }
    }
    if (line_end == std::string_view::npos) {
      break;
    }
    cursor = line_end + 1;
  }
}

[[nodiscard]] bool IsFromMainFile(const clang::SourceManager& sm, clang::SourceLocation loc) {
  if (loc.isInvalid()) {
    return false;
  }
  const clang::SourceLocation expansion = sm.getExpansionLoc(loc);
  return sm.isInMainFile(expansion);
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
    // Check record name for struct typedefs like float4, __half, ulong4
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

[[nodiscard]] std::string GetSourceTextForRange(const clang::SourceManager& sm,
                                                const clang::LangOptions& lang_opts,
                                                clang::SourceRange range) {
  const clang::CharSourceRange char_range = sm.getExpansionRange(range);
  return clang::Lexer::getSourceText(char_range, sm, lang_opts).str();
}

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

  // Check if the expression references a __shared__ variable directly or via array subscript / &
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

class BodyLoweringVisitor : public clang::RecursiveASTVisitor<BodyLoweringVisitor> {
 public:
  BodyLoweringVisitor(clang::ASTContext& ctx, clang::Rewriter& rewriter, Fp64Policy fp64_policy,
                      std::vector<mmir::SharedAllocation>* out_shared)
      : ctx_(ctx),
        sm_(ctx.getSourceManager()),
        lang_opts_(ctx.getLangOpts()),
        rewriter_(rewriter),
        fp64_policy_(fp64_policy),
        out_shared_(out_shared) {}

  [[nodiscard]] DiagnosticCode error() const noexcept { return error_; }

  bool ShouldStop() const noexcept { return error_ != DiagnosticCode::kOk; }

  bool VisitCUDAKernelCallExpr(clang::CUDAKernelCallExpr* expr) {
    (void)expr;
    error_ = DiagnosticCode::kDynamicParallelismUnsupported;
    return false;
  }

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (ShouldStop() || !IsFromMainFile(sm_, decl->getLocation())) {
      return !ShouldStop();
    }
    if (decl->hasAttr<clang::CUDAConstantAttr>() || decl->hasAttr<clang::HIPManagedAttr>()) {
      error_ = DiagnosticCode::kUnsupportedConstruct;
      return false;
    }

    if (decl->hasAttr<clang::CUDASharedAttr>()) {
      if (out_shared_ == nullptr) {
        error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
        return false;
      }
      mmir::SharedAllocation alloc;
      alloc.name = decl->getNameAsString();
      const clang::QualType var_ty = decl->getType();

      if (const auto* arr = ctx_.getAsConstantArrayType(var_ty)) {
        const auto elem_dt = ResolveQualType(arr->getElementType(), ctx_);
        if (!elem_dt.has_value()) {
          error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
          return false;
        }
        alloc.element_type = *elem_dt;
        llvm::SmallString<32> size_str;
        arr->getSize().toString(size_str, 10, false);
        alloc.count_expression = size_str.str().str();
        alloc.is_dynamic = false;
      } else if (const auto* inc_arr = ctx_.getAsIncompleteArrayType(var_ty)) {
        if (!decl->hasExternalStorage()) {
          error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
          return false;
        }
        const auto elem_dt = ResolveQualType(inc_arr->getElementType(), ctx_);
        if (!elem_dt.has_value()) {
          error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
          return false;
        }
        alloc.element_type = *elem_dt;
        alloc.is_dynamic = true;
      } else if (const auto* dep_arr = llvm::dyn_cast<clang::DependentSizedArrayType>(var_ty)) {
        const auto elem_dt = ResolveQualType(dep_arr->getElementType(), ctx_);
        if (!elem_dt.has_value()) {
          error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
          return false;
        }
        alloc.element_type = *elem_dt;
        alloc.count_expression =
            GetSourceTextForRange(sm_, lang_opts_, dep_arr->getSizeExpr()->getSourceRange());
        alloc.is_dynamic = false;
      } else {
        error_ = DiagnosticCode::kInvalidSharedMemoryDeclaration;
        return false;
      }

      if (alloc.element_type.scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
        error_ = DiagnosticCode::kNativeFp64Unsupported;
        return false;
      }

      shared_names_.insert(alloc.name);
      out_shared_->push_back(std::move(alloc));
      return true;
    }

    // Check local variable types for FP64 / __half rewriting.
    const auto local_dt = ResolveQualType(decl->getType(), ctx_);
    if (local_dt.has_value() && local_dt->scalar == ScalarType::kFloat64 &&
        fp64_policy_ == Fp64Policy::kOff) {
      error_ = DiagnosticCode::kNativeFp64Unsupported;
      return false;
    }
    return true;
  }

  bool TraverseDeclStmt(clang::DeclStmt* stmt) {
    if (ShouldStop() || stmt == nullptr || !IsFromMainFile(sm_, stmt->getBeginLoc())) {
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
    if (ShouldStop() || !IsFromMainFile(sm_, tl.getBeginLoc())) {
      return !ShouldStop();
    }
    const clang::QualType qt = tl.getType();
    if (qt->isFunctionPointerType()) {
      error_ = DiagnosticCode::kFunctionPointerUnsupported;
      return false;
    }
    // Only replace outermost simple spellings (avoid Elaborated wrappers duplicating inner edits).
    if (tl.getTypeLocClass() != clang::TypeLoc::Builtin &&
        tl.getTypeLocClass() != clang::TypeLoc::Typedef &&
        tl.getTypeLocClass() != clang::TypeLoc::Record) {
      return true;
    }
    const std::string raw_text = GetSourceTextForRange(sm_, lang_opts_, tl.getSourceRange());
    if (raw_text == "double" || raw_text == "double2" || raw_text == "double3" ||
        raw_text == "double4") {
      if (fp64_policy_ == Fp64Policy::kOff) {
        error_ = DiagnosticCode::kNativeFp64Unsupported;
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
    if (ShouldStop() || !IsFromMainFile(sm_, expr->getBeginLoc())) {
      return !ShouldStop();
    }
    const std::string name = expr->getDecl()->getNameAsString();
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
    if (!IsFromMainFile(sm_, call->getBeginLoc())) {
      return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
    }
    if (llvm::isa<clang::CUDAKernelCallExpr>(call)) {
      error_ = DiagnosticCode::kDynamicParallelismUnsupported;
      return false;
    }

    const clang::FunctionDecl* callee = call->getDirectCallee();
    if (callee == nullptr) {
      const clang::Expr* callee_expr = call->getCallee()->IgnoreParenImpCasts();
      if (callee_expr->getType()->isFunctionPointerType()) {
        error_ = DiagnosticCode::kFunctionPointerUnsupported;
        return false;
      }
      return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
    }

    const std::string name = callee->getNameAsString();
    if (name == "printf" || name == "cooperative_groups") {
      error_ = DiagnosticCode::kUnsupportedConstruct;
      return false;
    }

    auto arg_text = [&](unsigned i) -> std::string {
      return RewriteSubExpr(call->getArg(i));
    };

    if (name == "__syncthreads") {
      ReplaceRange(call->getSourceRange(),
                   "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)");
      return true;
    }
    if (name == "__syncwarp") {
      ReplaceRange(call->getSourceRange(), "simdgroup_barrier(mem_flags::mem_none)");
      return true;
    }
    if (name == "__threadfence" || name == "__threadfence_system") {
      ReplaceRange(call->getSourceRange(), "threadgroup_barrier(mem_flags::mem_device)");
      return true;
    }
    if (name == "__threadfence_block") {
      ReplaceRange(call->getSourceRange(), "threadgroup_barrier(mem_flags::mem_threadgroup)");
      return true;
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
      return true;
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

    return clang::RecursiveASTVisitor<BodyLoweringVisitor>::TraverseCallExpr(call);
  }

 private:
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
        // Avoid clobbering a macro invocation token with a partial sub-expression replacement.
        error_ = DiagnosticCode::kUnsupportedConstruct;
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
    BodyLoweringVisitor sub_visitor(ctx_, sub_rw, fp64_policy_, out_shared_);
    sub_visitor.shared_names_ = shared_names_;
    sub_visitor.TraverseStmt(expr);
    if (sub_visitor.ShouldStop()) {
      error_ = sub_visitor.error_;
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
  std::unordered_set<std::string> shared_names_;
  std::vector<std::pair<unsigned, unsigned>> replaced_intervals_;
  DiagnosticCode error_ = DiagnosticCode::kOk;
};

class DeviceExtractorVisitor : public clang::RecursiveASTVisitor<DeviceExtractorVisitor> {
 public:
  DeviceExtractorVisitor(clang::ASTContext& ctx, Fp64Policy fp64_policy, mmir::Module* out_module,
                         std::vector<std::pair<unsigned, unsigned>>* out_device_ranges)
      : ctx_(ctx),
        sm_(ctx.getSourceManager()),
        lang_opts_(ctx.getLangOpts()),
        fp64_policy_(fp64_policy),
        module_(out_module),
        device_ranges_(out_device_ranges) {}

  [[nodiscard]] DiagnosticCode error() const noexcept { return error_; }

  bool shouldVisitTemplateInstantiations() const { return true; }

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (error_ != DiagnosticCode::kOk || !IsFromMainFile(sm_, decl->getLocation())) {
      return error_ == DiagnosticCode::kOk;
    }
    if (decl->isFileVarDecl() &&
        (decl->hasAttr<clang::CUDAConstantAttr>() || decl->hasAttr<clang::HIPManagedAttr>())) {
      error_ = DiagnosticCode::kUnsupportedConstruct;
      return false;
    }
    return true;
  }

  bool VisitFunctionDecl(clang::FunctionDecl* decl) {
    if (error_ != DiagnosticCode::kOk) {
      return false;
    }
    if (!decl->isThisDeclarationADefinition() || !decl->hasBody()) {
      return true;
    }
    if (!IsFromMainFile(sm_, decl->getLocation())) {
      return true;
    }
    // Reject templated __global__ kernels explicitly until full monomorphization is supported.
    if (decl->hasAttr<clang::CUDAGlobalAttr>() &&
        (decl->getDescribedFunctionTemplate() != nullptr ||
         decl->isFunctionTemplateSpecialization())) {
      error_ = DiagnosticCode::kUnsupportedConstruct;
      return false;
    }
    // Skip uninstantiated __device__ template patterns; concrete instantiations are visited via
    // shouldVisitTemplateInstantiations() == true.
    if (decl->getDescribedFunctionTemplate() != nullptr) {
      return true;
    }

    const bool is_global = decl->hasAttr<clang::CUDAGlobalAttr>();
    const bool is_device = decl->hasAttr<clang::CUDADeviceAttr>();
    if (!is_global && !is_device) {
      return true;
    }

    // Deduplicate identical definitions encountered during traversal.
    const std::string key = (is_global ? "G:" : "D:") + decl->getNameAsString() + ":" +
                            std::to_string(sm_.getFileOffset(sm_.getExpansionLoc(decl->getLocation())));
    if (!seen_.insert(key).second) {
      return true;
    }

    if (device_ranges_ != nullptr) {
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

    // Detect dynamic parallelism inside body before Clang drops invalid call nodes.
    if (const auto* body = decl->getBody()) {
      const clang::SourceLocation b = sm_.getExpansionLoc(body->getBeginLoc());
      const clang::SourceLocation e = sm_.getExpansionLoc(body->getEndLoc());
      if (b.isValid() && e.isValid()) {
        const std::string raw =
            clang::Lexer::getSourceText(clang::CharSourceRange::getTokenRange(b, e), sm_, lang_opts_)
                .str();
        if (raw.find("<<<") != std::string::npos) {
          error_ = DiagnosticCode::kDynamicParallelismUnsupported;
          return false;
        }
      }
    }

    if (is_global) {
      if (!decl->getReturnType()->isVoidType()) {
        error_ = DiagnosticCode::kNonVoidKernelReturn;
        return false;
      }
      mmir::KernelFunction kernel_fn;
      kernel_fn.name = decl->getNameAsString();
      kernel_fn.msl_name = kernel_fn.name;
      const DiagnosticCode param_err = ExtractParameters(decl, &kernel_fn.parameters);
      if (param_err != DiagnosticCode::kOk) {
        error_ = param_err;
        return false;
      }
      const DiagnosticCode body_err =
          LowerBody(decl, &kernel_fn.shared_allocations, &kernel_fn.lowered_body);
      if (body_err != DiagnosticCode::kOk) {
        error_ = body_err;
        return false;
      }
      module_->kernels.push_back(std::move(kernel_fn));
    } else {
      mmir::DeviceFunction dev_fn;
      dev_fn.name = decl->getNameAsString();
      if (decl->getReturnType()->isVoidType()) {
        dev_fn.returns_void = true;
      } else {
        const auto ret_dt = ResolveQualType(decl->getReturnType(), ctx_);
        if (!ret_dt.has_value()) {
          error_ = DiagnosticCode::kUnsupportedParameterType;
          return false;
        }
        if (ret_dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
          error_ = DiagnosticCode::kNativeFp64Unsupported;
          return false;
        }
        dev_fn.return_type = *ret_dt;
      }
      const DiagnosticCode param_err = ExtractParameters(decl, &dev_fn.parameters);
      if (param_err != DiagnosticCode::kOk) {
        error_ = param_err;
        return false;
      }
      const DiagnosticCode body_err = LowerBody(decl, nullptr, &dev_fn.lowered_body);
      if (body_err != DiagnosticCode::kOk) {
        error_ = body_err;
        return false;
      }
      module_->device_functions.push_back(std::move(dev_fn));
    }

    return true;
  }

 private:
  DiagnosticCode ExtractParameters(clang::FunctionDecl* decl,
                                   std::vector<KernelParameter>* out_params) {
    for (unsigned i = 0; i < decl->getNumParams(); ++i) {
      const clang::ParmVarDecl* pvd = decl->getParamDecl(i);
      const clang::QualType raw_ty = pvd->getType();

      if (raw_ty->isFunctionPointerType()) {
        return DiagnosticCode::kFunctionPointerUnsupported;
      }

      KernelParameter param;
      param.name = pvd->getNameAsString();
      if (param.name.empty()) {
        return DiagnosticCode::kMissingParameterName;
      }
      param.buffer_index = static_cast<std::size_t>(i);

      if (raw_ty->isPointerType()) {
        const clang::QualType pointee = raw_ty->getPointeeType();
        if (pointee->isFunctionType()) {
          return DiagnosticCode::kFunctionPointerUnsupported;
        }
        const auto dt = ResolveQualType(pointee, ctx_);
        if (!dt.has_value()) {
          return DiagnosticCode::kUnsupportedParameterType;
        }
        if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
          return DiagnosticCode::kNativeFp64Unsupported;
        }
        param.type = *dt;
        param.binding_kind = ParameterBindingKind::kBufferPointer;
        param.address_space = AddressSpace::kDevice;
        param.access =
            pointee.isConstQualified() ? AccessQualifier::kReadOnly : AccessQualifier::kReadWrite;
      } else {
        const auto dt = ResolveQualType(raw_ty, ctx_);
        if (!dt.has_value()) {
          return DiagnosticCode::kUnsupportedParameterType;
        }
        if (dt->scalar == ScalarType::kFloat64 && fp64_policy_ == Fp64Policy::kOff) {
          return DiagnosticCode::kNativeFp64Unsupported;
        }
        param.type = *dt;
        param.binding_kind = ParameterBindingKind::kConstantValue;
        param.address_space = AddressSpace::kConstant;
        param.access = AccessQualifier::kReadOnly;
      }
      out_params->push_back(std::move(param));
    }
    return DiagnosticCode::kOk;
  }

  DiagnosticCode LowerBody(clang::FunctionDecl* decl,
                           std::vector<mmir::SharedAllocation>* out_shared,
                           std::string* out_lowered) {
    clang::Stmt* body = decl->getBody();
    const auto* compound = llvm::dyn_cast_or_null<clang::CompoundStmt>(body);
    if (compound == nullptr) {
      return DiagnosticCode::kMissingKernelBody;
    }

    clang::Rewriter rewriter(sm_, lang_opts_);
    BodyLoweringVisitor visitor(ctx_, rewriter, fp64_policy_, out_shared);
    visitor.TraverseStmt(body);
    if (visitor.error() != DiagnosticCode::kOk) {
      return visitor.error();
    }

    const clang::SourceLocation lbrace = sm_.getExpansionLoc(compound->getLBracLoc());
    const clang::SourceLocation rbrace = sm_.getExpansionLoc(compound->getRBracLoc());
    if (!lbrace.isValid() || !rbrace.isValid()) {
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
  mmir::Module* module_;
  std::vector<std::pair<unsigned, unsigned>>* device_ranges_;
  std::unordered_set<std::string> seen_;
  DiagnosticCode error_ = DiagnosticCode::kOk;
};

class DeviceExtractorConsumer : public clang::ASTConsumer {
 public:
  DeviceExtractorConsumer(clang::ASTContext& ctx, Fp64Policy fp64_policy, mmir::Module* out_module,
                          std::vector<std::pair<unsigned, unsigned>>* out_device_ranges,
                          DiagnosticCode* out_error)
      : visitor_(ctx, fp64_policy, out_module, out_device_ranges), out_error_(out_error) {}

  void HandleTranslationUnit(clang::ASTContext& ctx) override {
    visitor_.TraverseDecl(ctx.getTranslationUnitDecl());
    *out_error_ = visitor_.error();
  }

 private:
  DeviceExtractorVisitor visitor_;
  DiagnosticCode* out_error_;
};

class DeviceExtractorAction : public clang::ASTFrontendAction {
 public:
  DeviceExtractorAction(Fp64Policy fp64_policy, mmir::Module* out_module,
                        std::vector<std::pair<unsigned, unsigned>>* out_device_ranges,
                        DiagnosticCode* out_error)
      : fp64_policy_(fp64_policy),
        module_(out_module),
        device_ranges_(out_device_ranges),
        out_error_(out_error) {}

  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance& compiler,
                                                        llvm::StringRef) override {
    return std::make_unique<DeviceExtractorConsumer>(compiler.getASTContext(), fp64_policy_,
                                                     module_, device_ranges_, out_error_);
  }

 private:
  Fp64Policy fp64_policy_;
  mmir::Module* module_;
  std::vector<std::pair<unsigned, unsigned>>* device_ranges_;
  DiagnosticCode* out_error_;
};

}  // namespace

TranslationResult TranslateCudaToMslWithClang(std::string_view source,
                                              const TranslationOptions& options) {
  TranslationResult result;
  mmir::Module module;
  module.fp64_policy = options.fp64_policy;
  ExtractUserIncludes(source, &module.includes);

  DiagnosticCode extract_error = DiagnosticCode::kOk;
  std::vector<std::pair<unsigned, unsigned>> device_ranges;
  std::vector<ClangErrorDiagnostic> errors;
  auto action = std::make_unique<DeviceExtractorAction>(options.fp64_policy, &module,
                                                        &device_ranges, &extract_error);
  (void)RunClangFrontendAction(source, /*device_only=*/true, std::move(action), &errors, options);

  if (extract_error != DiagnosticCode::kOk) {
    result.code = extract_error;
    return result;
  }

  // Clang Sema may reject kernel launches inside __global__/__device__ before constructing
  // CUDAKernelCallExpr; map those diagnostics cleanly to ALY-C-106.
  for (const ClangErrorDiagnostic& err : errors) {
    const std::string& msg = err.message;
    if (msg.find("kernel launch") != std::string::npos ||
        msg.find("global function call") != std::string::npos ||
        msg.find("__global__ function") != std::string::npos ||
        msg.find("dynamic parallelism") != std::string::npos ||
        msg.find("cudaLaunchKernel") != std::string::npos) {
      result.code = DiagnosticCode::kDynamicParallelismUnsupported;
      return result;
    }
  }

  // Reject Clang diagnostics that land inside an extracted __global__/__device__ definition,
  // while ignoring macOS libc++ header noise under nvptx64 and host-only main() diagnostics.
  for (const ClangErrorDiagnostic& err : errors) {
    if (!err.in_main_file) {
      continue;
    }
    for (const auto& [start_off, end_off] : device_ranges) {
      if (err.offset >= start_off && err.offset <= end_off) {
        result.code = DiagnosticCode::kMalformedKernelDeclaration;
        return result;
      }
    }
  }

  const DiagnosticCode verify_status = mmir::VerifyModule(module);
  if (verify_status != DiagnosticCode::kOk) {
    result.code = verify_status;
    return result;
  }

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

}  // namespace muda::compiler::clang_frontend
