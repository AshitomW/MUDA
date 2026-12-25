/**
 * @file clang_host_rewriter.cpp
 * @brief Clang LibTooling AST-based CUDA host rewriter for <<<...>>> launches and stubs.
 */

#include "clang_host_rewriter.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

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
#include <clang/AST/Expr.h>
#include <clang/AST/ExprCXX.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Lex/Lexer.h>
#include <clang/Rewrite/Core/Rewriter.h>
#pragma clang diagnostic pop

#include "clang_vfs_args.hpp"

namespace muda::compiler::clang_frontend {
namespace {

std::string FormatParameterCppDeclaration(const KernelParameter& param) {
  std::string decl;
  const std::string_view type_name =
      param.custom_type_name.empty() ? CudaTypeName(param.type)
                                     : std::string_view(param.custom_type_name);
  if (param.is_pointer()) {
    if (param.is_const()) {
      decl += "const ";
    }
    decl += type_name;
    decl += "* ";
  } else {
    decl += type_name;
    decl += " ";
  }
  decl += param.name;
  return decl;
}

std::string GenerateKernelStubAndLauncher(const TranslatedKernel& kernel) {
  std::string code;
  code += "static void __muda_host_stub_" + kernel.name + "() {}\n";
  code += "static inline void __muda_launch_" + kernel.name +
          "(dim3 __muda_grid, dim3 __muda_block, "
          "size_t __muda_shared, cudaStream_t __muda_stream";
  for (const KernelParameter& param : kernel.parameters) {
    if (param.is_mutable_constant) {
      continue;
    }
    code += ", ";
    code += FormatParameterCppDeclaration(param);
  }
  code += ") {\n";
  if (kernel.parameters.empty()) {
    code += "  (void)cudaLaunchKernel(reinterpret_cast<const void*>(&__muda_host_stub_" +
            kernel.name + "), __muda_grid, __muda_block, nullptr, __muda_shared, __muda_stream);\n";
  } else {
    for (std::size_t index = 0; index < kernel.parameters.size(); ++index) {
      const KernelParameter& param = kernel.parameters[index];
      if (param.is_mutable_constant) {
        code += "  void* __muda_csym_" + std::to_string(index) +
                " = mudaGetConstantSymbolAddress(&" + param.name + ");\n";
      }
    }
    code += "  void* __muda_args[" + std::to_string(kernel.parameters.size()) + "] = {";
    for (std::size_t index = 0; index < kernel.parameters.size(); ++index) {
      if (index > 0) {
        code += ", ";
      }
      if (kernel.parameters[index].is_mutable_constant) {
        code += "&__muda_csym_" + std::to_string(index);
      } else {
        code += "const_cast<void*>(static_cast<const void*>(&" + kernel.parameters[index].name +
                "))";
      }
    }
    code += "};\n";
    code += "  (void)cudaLaunchKernel(reinterpret_cast<const void*>(&__muda_host_stub_" +
            kernel.name +
            "), __muda_grid, __muda_block, __muda_args, __muda_shared, __muda_stream);\n";
  }
  code += "}\n";
  return code;
}

std::string GenerateEmbeddedRegistration(std::span<const TranslatedKernel> kernels,
                                         std::span<const std::uint8_t> metallib_bytes,
                                         std::string_view msl_source) {
  std::string code;
  code += "\nnamespace {\n";
  if (!metallib_bytes.empty()) {
    code += "alignas(16) constexpr unsigned char __muda_embedded_metallib[] = {";
    for (std::size_t index = 0; index < metallib_bytes.size(); ++index) {
      if (index % 16 == 0) {
        code += "\n  ";
      } else {
        code += " ";
      }
      code += std::to_string(static_cast<unsigned int>(metallib_bytes[index])) + "u,";
    }
    code += "\n};\n";
  } else if (!msl_source.empty()) {
    code += "alignas(16) constexpr char __muda_embedded_msl[] = {";
    for (std::size_t index = 0; index < msl_source.size(); ++index) {
      if (index % 16 == 0) {
        code += "\n  ";
      } else {
        code += " ";
      }
      code += std::to_string(static_cast<int>(static_cast<unsigned char>(msl_source[index]))) + ",";
    }
    code += " 0\n};\n";
  }

  for (const TranslatedKernel& kernel : kernels) {
    if (!kernel.parameters.empty()) {
      code += "constexpr mudaKernelParamDesc __muda_params_" + kernel.name + "[] = {\n";
      for (const KernelParameter& param : kernel.parameters) {
        const char* kind_str =
            param.is_pointer() ? "mudaKernelParamBuffer" : "mudaKernelParamBytes";
        code += "  {" + std::string(kind_str) + ", " + std::to_string(param.byte_size()) + "u},\n";
      }
      code += "};\n";
    }
  }

  std::unordered_set<std::string> registered_const_syms;
  auto emit_const_registrations = [&]() {
    for (const TranslatedKernel& kernel : kernels) {
      for (const KernelParameter& param : kernel.parameters) {
        if (param.is_mutable_constant && registered_const_syms.insert(param.name).second) {
          code += "  (void)mudaRegisterConstantSymbol(&" + param.name + ", sizeof(" + param.name +
                  "));\n";
        }
      }
    }
  };

  if (!metallib_bytes.empty()) {
    code += "__attribute__((constructor)) void __muda_register_all_kernels() {\n";
    emit_const_registrations();
    for (const TranslatedKernel& kernel : kernels) {
      const std::string& msl_entry = kernel.msl_name.empty() ? kernel.name : kernel.msl_name;
      const std::string params_ptr =
          kernel.parameters.empty() ? "nullptr" : ("__muda_params_" + kernel.name);
      code +=
          "  (void)mudaRegisterKernelFromData(reinterpret_cast<const void*>(&__muda_host_stub_" +
          kernel.name + "), __muda_embedded_metallib, sizeof(__muda_embedded_metallib), \"" +
          msl_entry + "\", " + params_ptr + ", " + std::to_string(kernel.parameters.size()) +
          "u);\n";
    }
    code += "}\n";
  } else if (!msl_source.empty()) {
    code += "__attribute__((constructor)) void __muda_register_all_kernels() {\n";
    emit_const_registrations();
    for (const TranslatedKernel& kernel : kernels) {
      const std::string& msl_entry = kernel.msl_name.empty() ? kernel.name : kernel.msl_name;
      const std::string params_ptr =
          kernel.parameters.empty() ? "nullptr" : ("__muda_params_" + kernel.name);
      code +=
          "  (void)mudaRegisterKernelFromSource(reinterpret_cast<const void*>(&__muda_host_stub_" +
          kernel.name + "), __muda_embedded_msl, sizeof(__muda_embedded_msl) - 1, \"" + msl_entry +
          "\", " + params_ptr + ", " + std::to_string(kernel.parameters.size()) + "u);\n";
    }
    code += "}\n";
  }
  code += "}  // namespace\n";
  return code;
}

const TranslatedKernel* FindKernelByName(std::span<const TranslatedKernel> kernels,
                                         std::string_view name) noexcept {
  for (const TranslatedKernel& kernel : kernels) {
    if (kernel.name == name) {
      return &kernel;
    }
  }
  return nullptr;
}

class HostRewriterVisitor : public clang::RecursiveASTVisitor<HostRewriterVisitor> {
 public:
  HostRewriterVisitor(clang::ASTContext& ctx, clang::Rewriter& rewriter,
                      std::span<const TranslatedKernel> kernels,
                      std::vector<std::pair<unsigned, unsigned>>* out_excluded_ranges)
      : ctx_(ctx),
        sm_(ctx.getSourceManager()),
        lang_opts_(ctx.getLangOpts()),
        rewriter_(rewriter),
        kernels_(kernels),
        excluded_ranges_(out_excluded_ranges) {}

  bool VisitVarDecl(clang::VarDecl* decl) {
    if (decl == nullptr || !sm_.isInMainFile(sm_.getExpansionLoc(decl->getLocation()))) {
      return true;
    }
    if (const auto* attr = decl->getAttr<clang::CUDAConstantAttr>()) {
      RemoveAttrRange(attr->getRange());
    }
    return true;
  }

  bool TraverseFunctionTemplateDecl(clang::FunctionTemplateDecl* tmpl) {
    if (tmpl == nullptr || !sm_.isInMainFile(sm_.getExpansionLoc(tmpl->getLocation()))) {
      return clang::RecursiveASTVisitor<HostRewriterVisitor>::TraverseFunctionTemplateDecl(tmpl);
    }
    const clang::FunctionDecl* decl = tmpl->getTemplatedDecl();
    if (decl == nullptr) {
      return true;
    }
    const bool is_global = decl->hasAttr<clang::CUDAGlobalAttr>();
    const bool is_device = decl->hasAttr<clang::CUDADeviceAttr>();
    const bool is_host = decl->hasAttr<clang::CUDAHostAttr>();

    if (is_global) {
      RecordExcludedRange(tmpl->getSourceRange());
      if (decl->isThisDeclarationADefinition()) {
        const std::string base_name = decl->getNameAsString();
        std::string launchers;
        for (const TranslatedKernel& kernel : kernels_) {
          if (kernel.template_base_name == base_name) {
            launchers += GenerateKernelStubAndLauncher(kernel);
          }
        }
        ReplaceRange(tmpl->getSourceRange(), launchers);
      } else {
        RemoveDeclWithTrailingSemicolon(tmpl->getSourceRange());
      }
      return true;
    }

    if (is_device && !is_host) {
      RecordExcludedRange(tmpl->getSourceRange());
      if (decl->isThisDeclarationADefinition()) {
        ReplaceRange(tmpl->getSourceRange(), "");
      } else {
        RemoveDeclWithTrailingSemicolon(tmpl->getSourceRange());
      }
      return true;
    }

    if (is_device) {
      if (const auto* attr = decl->getAttr<clang::CUDADeviceAttr>()) {
        RemoveAttrRange(attr->getRange());
      }
    }
    if (is_host) {
      if (const auto* attr = decl->getAttr<clang::CUDAHostAttr>()) {
        RemoveAttrRange(attr->getRange());
      }
    }
    return true;
  }

  bool TraverseFunctionDecl(clang::FunctionDecl* decl) {
    if (decl == nullptr || !sm_.isInMainFile(sm_.getExpansionLoc(decl->getLocation()))) {
      return clang::RecursiveASTVisitor<HostRewriterVisitor>::TraverseFunctionDecl(decl);
    }
    if (decl->getDescribedFunctionTemplate() != nullptr) {
      return true;
    }

    const bool is_global = decl->hasAttr<clang::CUDAGlobalAttr>();
    const bool is_device = decl->hasAttr<clang::CUDADeviceAttr>();
    const bool is_host = decl->hasAttr<clang::CUDAHostAttr>();

    if (is_global) {
      RecordExcludedRange(decl->getSourceRange());
      if (decl->isThisDeclarationADefinition()) {
        const std::string name = decl->getNameAsString();
        const TranslatedKernel* kernel = FindKernelByName(kernels_, name);
        if (kernel != nullptr) {
          ReplaceRange(decl->getSourceRange(), GenerateKernelStubAndLauncher(*kernel));
        } else {
          ReplaceRange(decl->getSourceRange(), "");
        }
      } else {
        RemoveDeclWithTrailingSemicolon(decl->getSourceRange());
      }
      return true;
    }

    if (is_device && !is_host) {
      RecordExcludedRange(decl->getSourceRange());
      if (decl->isThisDeclarationADefinition()) {
        ReplaceRange(decl->getSourceRange(), "");
      } else {
        RemoveDeclWithTrailingSemicolon(decl->getSourceRange());
      }
      return true;
    }

    if (is_device) {
      if (const auto* attr = decl->getAttr<clang::CUDADeviceAttr>()) {
        RemoveAttrRange(attr->getRange());
      }
    }
    if (is_host) {
      if (const auto* attr = decl->getAttr<clang::CUDAHostAttr>()) {
        RemoveAttrRange(attr->getRange());
      }
    }
    return clang::RecursiveASTVisitor<HostRewriterVisitor>::TraverseFunctionDecl(decl);
  }

  bool TraverseCUDAKernelCallExpr(clang::CUDAKernelCallExpr* call) {
    if (call == nullptr || !sm_.isInMainFile(sm_.getExpansionLoc(call->getBeginLoc()))) {
      return clang::RecursiveASTVisitor<HostRewriterVisitor>::TraverseCUDAKernelCallExpr(call);
    }
    const clang::FunctionDecl* callee = call->getDirectCallee();
    if (callee == nullptr) {
      error_ = DiagnosticCode::kMalformedLaunchConfiguration;
      return false;
    }
    const clang::CallExpr* config = call->getConfig();
    if (config == nullptr || config->getNumArgs() < 2) {
      error_ = DiagnosticCode::kMalformedLaunchConfiguration;
      return false;
    }

    auto expr_text = [&](const clang::Expr* e) -> std::string {
      if (e == nullptr || llvm::isa<clang::CXXDefaultArgExpr>(e)) {
        return "";
      }
      const clang::SourceLocation b = sm_.getExpansionLoc(e->getBeginLoc());
      const clang::SourceLocation end =
          clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(e->getEndLoc()), 0, sm_, lang_opts_);
      return clang::Lexer::getSourceText(clang::CharSourceRange::getCharRange(b, end), sm_,
                                         lang_opts_)
          .str();
    };

    const std::string grid = expr_text(config->getArg(0));
    const std::string block = expr_text(config->getArg(1));
    std::string shared = config->getNumArgs() >= 3 ? expr_text(config->getArg(2)) : "";
    std::string stream = config->getNumArgs() >= 4 ? expr_text(config->getArg(3)) : "";
    if (shared.empty()) {
      shared = "0u";
    }
    if (stream.empty()) {
      stream = "nullptr";
    }

    const std::string launch_name = MangleFunctionName(callee, ctx_);
    std::string replacement = "__muda_launch_" + launch_name + "(dim3(" + grid +
                              "), dim3(" + block + "), static_cast<size_t>(" + shared +
                              "), static_cast<cudaStream_t>(" + stream + ")";
    for (unsigned i = 0; i < call->getNumArgs(); ++i) {
      const std::string arg = expr_text(call->getArg(i));
      if (!arg.empty()) {
        replacement += ", ";
        replacement += arg;
      }
    }
    replacement += ")";
    ReplaceRange(call->getSourceRange(), replacement);
    return true;
  }

  [[nodiscard]] DiagnosticCode error() const noexcept { return error_; }

 private:
  void ReplaceRange(clang::SourceRange range, std::string_view replacement) {
    const clang::SourceLocation begin = sm_.getExpansionLoc(range.getBegin());
    const clang::SourceLocation end =
        clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(range.getEnd()), 0, sm_, lang_opts_);
    if (!begin.isValid() || !end.isValid()) {
      return;
    }
    rewriter_.ReplaceText(clang::CharSourceRange::getCharRange(begin, end), replacement);
  }

  void RemoveAttrRange(clang::SourceRange range) {
    const clang::SourceLocation begin = sm_.getExpansionLoc(range.getBegin());
    const clang::SourceLocation end =
        clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(range.getEnd()), 0, sm_, lang_opts_);
    if (!begin.isValid() || !end.isValid()) {
      return;
    }
    rewriter_.RemoveText(clang::CharSourceRange::getCharRange(begin, end));
  }

  void RemoveDeclWithTrailingSemicolon(clang::SourceRange range) {
    const clang::SourceLocation begin = sm_.getExpansionLoc(range.getBegin());
    clang::SourceLocation end =
        clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(range.getEnd()), 0, sm_, lang_opts_);
    if (!begin.isValid() || !end.isValid()) {
      return;
    }
    if (const auto next_tok = clang::Lexer::findNextToken(
            sm_.getExpansionLoc(range.getEnd()), sm_, lang_opts_)) {
      if (next_tok->is(clang::tok::semi)) {
        end = clang::Lexer::getLocForEndOfToken(next_tok->getLocation(), 0, sm_, lang_opts_);
      }
    }
    rewriter_.RemoveText(clang::CharSourceRange::getCharRange(begin, end));
  }

  void RecordExcludedRange(clang::SourceRange range) {
    if (excluded_ranges_ == nullptr) {
      return;
    }
    const clang::SourceLocation begin = sm_.getExpansionLoc(range.getBegin());
    const clang::SourceLocation end =
        clang::Lexer::getLocForEndOfToken(sm_.getExpansionLoc(range.getEnd()), 0, sm_, lang_opts_);
    if (!begin.isValid() || !end.isValid() || !sm_.isInMainFile(begin) || !sm_.isInMainFile(end)) {
      return;
    }
    const unsigned start_off = sm_.getFileOffset(begin);
    const unsigned end_off = sm_.getFileOffset(end);
    if (end_off >= start_off) {
      excluded_ranges_->emplace_back(start_off, end_off);
    }
  }

  const clang::ASTContext& ctx_;
  const clang::SourceManager& sm_;
  const clang::LangOptions& lang_opts_;
  clang::Rewriter& rewriter_;
  std::span<const TranslatedKernel> kernels_;
  std::vector<std::pair<unsigned, unsigned>>* excluded_ranges_;
  DiagnosticCode error_ = DiagnosticCode::kOk;
};

class HostRewriterConsumer : public clang::ASTConsumer {
 public:
  HostRewriterConsumer(clang::ASTContext& ctx, std::span<const TranslatedKernel> kernels,
                       std::string* out_body,
                       std::vector<std::pair<unsigned, unsigned>>* out_excluded_ranges,
                       DiagnosticCode* out_error)
      : rewriter_(ctx.getSourceManager(), ctx.getLangOpts()),
        visitor_(ctx, rewriter_, kernels, out_excluded_ranges),
        out_body_(out_body),
        out_error_(out_error) {}

  void HandleTranslationUnit(clang::ASTContext& ctx) override {
    visitor_.TraverseDecl(ctx.getTranslationUnitDecl());
    *out_error_ = visitor_.error();
    const clang::FileID main_id = ctx.getSourceManager().getMainFileID();
    if (const auto* buf = rewriter_.getRewriteBufferFor(main_id)) {
      *out_body_ = std::string(buf->begin(), buf->end());
    } else {
      *out_body_ = ctx.getSourceManager().getBufferData(main_id).str();
    }
  }

 private:
  clang::Rewriter rewriter_;
  HostRewriterVisitor visitor_;
  std::string* out_body_;
  DiagnosticCode* out_error_;
};

class HostRewriterAction : public clang::ASTFrontendAction {
 public:
  HostRewriterAction(std::span<const TranslatedKernel> kernels, std::string* out_body,
                     std::vector<std::pair<unsigned, unsigned>>* out_excluded_ranges,
                     DiagnosticCode* out_error)
      : kernels_(kernels),
        out_body_(out_body),
        excluded_ranges_(out_excluded_ranges),
        out_error_(out_error) {}

  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance& compiler,
                                                        llvm::StringRef) override {
    return std::make_unique<HostRewriterConsumer>(compiler.getASTContext(), kernels_, out_body_,
                                                  excluded_ranges_, out_error_);
  }

 private:
  std::span<const TranslatedKernel> kernels_;
  std::string* out_body_;
  std::vector<std::pair<unsigned, unsigned>>* excluded_ranges_;
  DiagnosticCode* out_error_;
};

}  // namespace

HostRewriteResult RewriteHostCudaToCppWithClang(std::string_view cuda_source,
                                                std::span<const TranslatedKernel> kernels,
                                                std::span<const std::uint8_t> metallib_bytes,
                                                std::string_view msl_source,
                                                const TranslationOptions& options) {
  if (kernels.empty()) {
    return {DiagnosticCode::kMissingGlobalKernel, {}};
  }

  std::string body_rewritten;
  DiagnosticCode error = DiagnosticCode::kOk;
  std::vector<std::pair<unsigned, unsigned>> excluded_ranges;
  std::vector<ClangErrorDiagnostic> errors;
  auto action =
      std::make_unique<HostRewriterAction>(kernels, &body_rewritten, &excluded_ranges, &error);
  (void)RunClangFrontendAction(cuda_source, /*device_only=*/false, std::move(action), &errors,
                               options);

  if (error != DiagnosticCode::kOk) {
    return {error, {}};
  }
  for (const ClangErrorDiagnostic& err : errors) {
    if (!err.in_main_file) {
      continue;
    }
    if (err.message.find("cudaConfigureCall") != std::string::npos) {
      continue;
    }
    bool in_excluded = false;
    for (const auto& [start_off, end_off] : excluded_ranges) {
      if (err.offset >= start_off && err.offset <= end_off) {
        in_excluded = true;
        break;
      }
    }
    if (!in_excluded) {
      return {DiagnosticCode::kHostCompilationFailed, {}};
    }
  }

  std::string full_cpp;
  const std::size_t payload_size =
      !metallib_bytes.empty() ? metallib_bytes.size() : msl_source.size();
  full_cpp.reserve(body_rewritten.size() + payload_size * 5 + 1024);
  full_cpp += "#include <cuda_runtime.h>\n";
  full_cpp += "#include <cstddef>\n";
  full_cpp +=
      "#ifndef MUDA_HOST_SCALAR_ALIASES\n#define MUDA_HOST_SCALAR_ALIASES\n"
      "using uchar = unsigned char;\n"
      "using ushort = unsigned short;\n"
      "using uint = unsigned int;\n"
      "using ulong = unsigned long long;\n"
      "#endif\n"
      "#ifndef MUDA_HOST_DEVICE_STUBS\n#define MUDA_HOST_DEVICE_STUBS\n"
      "namespace {\n"
      "[[maybe_unused]] inline constexpr uint3 threadIdx{0u, 0u, 0u};\n"
      "[[maybe_unused]] inline constexpr uint3 blockIdx{0u, 0u, 0u};\n"
      "[[maybe_unused]] inline constexpr dim3 blockDim{1u, 1u, 1u};\n"
      "[[maybe_unused]] inline constexpr dim3 gridDim{1u, 1u, 1u};\n"
      "[[maybe_unused]] inline constexpr int warpSize = 32;\n"
      "}  // namespace\n"
      "inline void __syncthreads() {}\n"
      "inline void __syncwarp(unsigned int = 0xFFFFFFFFu) {}\n"
      "inline void __threadfence() {}\n"
      "inline void __threadfence_block() {}\n"
      "inline void __threadfence_system() {}\n"
      "inline float __saturatef(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }\n"
      "template <typename T> inline T __ldg(const T* p) { return *p; }\n"
      "#endif\n";
  full_cpp += body_rewritten;
  full_cpp += GenerateEmbeddedRegistration(kernels, metallib_bytes, msl_source);
  return {DiagnosticCode::kOk, std::move(full_cpp)};
}

}  // namespace muda::compiler::clang_frontend
