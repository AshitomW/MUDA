/**
 * @file clang_vfs_args.hpp
 * @brief Shared virtual filesystem and Clang invocation argument builder for MUDA's Clang frontend.
 */

#pragma once

#include <memory>
#include <string>
#include <string_view>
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
#include <clang/AST/ASTContext.h>
#include <clang/AST/Decl.h>
#include <clang/AST/DeclTemplate.h>
#include <clang/AST/PrettyPrinter.h>
#include <clang/AST/TemplateBase.h>
#include <clang/Basic/SourceManager.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Tooling/Tooling.h>
#include <llvm/ADT/IntrusiveRefCntPtr.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/VirtualFileSystem.h>
#include <llvm/Support/raw_ostream.h>
#pragma clang diagnostic pop

#include "cuda_builtin_preamble.hpp"
#include "muda/compiler/translator.hpp"

namespace muda::compiler::clang_frontend {

[[nodiscard]] inline llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> MakeVirtualCudaVfs(
    std::string_view input_source) {
  auto in_mem = llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  in_mem->addFile(std::string(kVirtualPreamblePath), 0,
                  llvm::MemoryBuffer::getMemBufferCopy(kCudaBuiltinPreamble, kVirtualPreamblePath));
  in_mem->addFile(std::string(kVirtualInputPath), 0,
                  llvm::MemoryBuffer::getMemBufferCopy(input_source, kVirtualInputPath));

  auto overlay = llvm::makeIntrusiveRefCnt<llvm::vfs::OverlayFileSystem>(
      llvm::vfs::getRealFileSystem());
  overlay->pushOverlay(std::move(in_mem));
  return overlay;
}

[[nodiscard]] inline std::vector<std::string> BuildClangCudaArgs(
    bool device_only, const TranslationOptions& options = {}) {
  std::vector<std::string> args = {
      "clang++",
      "-x",
      "cuda",
      device_only ? "--cuda-device-only" : "--cuda-host-only",
      "--cuda-gpu-arch=sm_80",
      "-nocudalib",
      "-nocudainc",
      "-std=c++20",
      "-fsyntax-only",
      "-ferror-limit=0",
      "-w",
      "-Wno-everything",
      "-Xclang",
      "-fcuda-allow-variadic-functions",
  };

#ifdef MUDA_CLANG_RESOURCE_DIR
  args.emplace_back("-resource-dir");
  args.emplace_back(MUDA_CLANG_RESOURCE_DIR);
#endif
#ifdef MUDA_MACOS_SDK_PATH
  args.emplace_back("-isysroot");
  args.emplace_back(MUDA_MACOS_SDK_PATH);
#endif
#ifdef MUDA_CLANG_CXX_INCLUDE_DIR
  args.emplace_back("-isystem");
  args.emplace_back(MUDA_CLANG_CXX_INCLUDE_DIR);
#endif
#ifdef MUDA_CLANG_RESOURCE_DIR
  args.emplace_back("-isystem");
  args.emplace_back(std::string(MUDA_CLANG_RESOURCE_DIR) + "/include");
#endif
#ifdef MUDA_MACOS_SDK_PATH
  args.emplace_back("-isystem");
  args.emplace_back(std::string(MUDA_MACOS_SDK_PATH) + "/usr/include");
#endif
#ifdef MUDA_DEFAULT_RUNTIME_INCLUDE_DIR
  args.emplace_back("-isystem");
  args.emplace_back(MUDA_DEFAULT_RUNTIME_INCLUDE_DIR);
#endif
  if (!options.input_dir.empty()) {
    args.emplace_back("-I");
    args.emplace_back(options.input_dir);
  }
  for (const std::string& inc : options.include_dirs) {
    if (!inc.empty()) {
      args.emplace_back("-I");
      args.emplace_back(inc);
    }
  }
  for (const std::string& def : options.defines) {
    if (def.empty()) {
      continue;
    }
    if (def.starts_with("-D") || def.starts_with("-U")) {
      args.emplace_back(def);
    } else {
      args.emplace_back("-D" + def);
    }
  }

  args.emplace_back("-include");
  args.emplace_back(std::string(kVirtualPreamblePath));
  args.emplace_back(std::string(kVirtualInputPath));
  return args;
}

[[nodiscard]] inline std::string SanitizeMangledToken(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    const auto ch = static_cast<unsigned char>(c);
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
        ch == '_') {
      out.push_back(static_cast<char>(ch));
    } else if (ch == '*') {
      out += "ptr";
    } else if (ch == '&') {
      out += "ref";
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') {
    out.pop_back();
  }
  return out.empty() ? std::string("T") : out;
}

[[nodiscard]] inline std::string MangleTemplateArg(const clang::TemplateArgument& arg,
                                                   const clang::ASTContext& ctx) {
  switch (arg.getKind()) {
    case clang::TemplateArgument::Type: {
      clang::PrintingPolicy policy(ctx.getLangOpts());
      policy.SuppressTagKeyword = true;
      policy.Bool = true;
      const clang::QualType qt = arg.getAsType().getCanonicalType().getUnqualifiedType();
      std::string spelling = qt.getAsString(policy);
      if (spelling == "unsigned int") {
        spelling = "uint";
      } else if (spelling == "unsigned short") {
        spelling = "ushort";
      } else if (spelling == "unsigned char") {
        spelling = "uchar";
      } else if (spelling == "unsigned long long") {
        spelling = "ull";
      } else if (spelling == "long long") {
        spelling = "ll";
      }
      return SanitizeMangledToken(spelling);
    }
    case clang::TemplateArgument::Integral: {
      const llvm::APSInt val = arg.getAsIntegral();
      if (val.isSigned() && val.isNegative()) {
        llvm::SmallString<32> s;
        (-val).toString(s, 10, false);
        return "neg" + std::string(s.data(), s.size());
      }
      llvm::SmallString<32> s;
      val.toString(s, 10, false);
      return std::string(s.data(), s.size());
    }
    default:
      break;
  }
  std::string buf;
  llvm::raw_string_ostream os(buf);
  clang::PrintingPolicy policy(ctx.getLangOpts());
  arg.print(policy, os, false);
  return SanitizeMangledToken(os.str());
}

[[nodiscard]] inline std::string MangleFunctionName(const clang::FunctionDecl* decl,
                                                    const clang::ASTContext& ctx) {
  if (decl == nullptr) {
    return "";
  }
  std::string base = decl->getNameAsString();
  if (!decl->isFunctionTemplateSpecialization()) {
    return base;
  }
  const clang::TemplateArgumentList* args = decl->getTemplateSpecializationArgs();
  if (args == nullptr || args->size() == 0) {
    return base;
  }
  for (unsigned i = 0; i < args->size(); ++i) {
    base += "__";
    base += MangleTemplateArg(args->get(i), ctx);
  }
  return base;
}

struct ClangErrorDiagnostic {
  bool in_main_file = false;
  unsigned offset = 0;
  std::string file;
  unsigned line = 0;
  unsigned col = 0;
  std::string message;
};

[[nodiscard]] inline std::string FormatClangDiagnostic(const ClangErrorDiagnostic& err) {
  std::string out;
  if (!err.file.empty() && err.line > 0) {
    out += err.file + ":" + std::to_string(err.line);
    if (err.col > 0) {
      out += ":" + std::to_string(err.col);
    }
    out += ": ";
  }
  out += err.message;
  return out;
}

[[nodiscard]] inline bool RunClangFrontendAction(
    std::string_view input_source, bool device_only,
    std::unique_ptr<clang::FrontendAction> action,
    std::vector<ClangErrorDiagnostic>* out_errors = nullptr,
    const TranslationOptions& options = {}) {
  auto vfs = MakeVirtualCudaVfs(input_source);
  auto file_mgr = llvm::makeIntrusiveRefCnt<clang::FileManager>(clang::FileSystemOptions{}, vfs);
  auto pch_ops = std::make_shared<clang::PCHContainerOperations>();

  // Suppress default "N errors generated" summary printed to stderr by clang::tooling.
  class QuietDiagConsumer : public clang::DiagnosticConsumer {
   public:
    explicit QuietDiagConsumer(std::vector<ClangErrorDiagnostic>* out) : out_(out) {}
    void HandleDiagnostic(clang::DiagnosticsEngine::Level level,
                          const clang::Diagnostic& info) override {
      clang::DiagnosticConsumer::HandleDiagnostic(level, info);
      if (out_ != nullptr && level >= clang::DiagnosticsEngine::Error) {
        llvm::SmallString<128> msg;
        info.FormatDiagnostic(msg);
        bool in_main_file = false;
        unsigned offset = 0;
        std::string file;
        unsigned line = 0;
        unsigned col = 0;
        if (info.hasSourceManager() && info.getLocation().isValid()) {
          const clang::SourceManager& sm = info.getSourceManager();
          const clang::SourceLocation exp = sm.getExpansionLoc(info.getLocation());
          if (exp.isValid()) {
            const clang::PresumedLoc ploc = sm.getPresumedLoc(exp);
            if (ploc.isValid()) {
              file = ploc.getFilename();
              line = ploc.getLine();
              col = ploc.getColumn();
            }
            if (sm.isInMainFile(exp)) {
              in_main_file = true;
              offset = sm.getFileOffset(exp);
            }
          }
        }
        out_->push_back(ClangErrorDiagnostic{
            .in_main_file = in_main_file,
            .offset = offset,
            .file = std::move(file),
            .line = line,
            .col = col,
            .message = std::string(msg.data(), msg.size()),
        });
      }
    }

   private:
    std::vector<ClangErrorDiagnostic>* out_;
  };
  QuietDiagConsumer quiet_consumer(out_errors);

  const std::vector<std::string> args = BuildClangCudaArgs(device_only, options);
  clang::tooling::ToolInvocation invocation(args, std::move(action), file_mgr.get(), pch_ops);
  invocation.setDiagnosticConsumer(&quiet_consumer);
  const bool ok = invocation.run();
  return ok;
}

}  // namespace muda::compiler::clang_frontend

