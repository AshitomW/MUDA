/**
 * @file clang_host_rewriter.hpp
 * @brief Clang LibTooling AST-based CUDA host rewriter for <<<...>>> launches and stubs.
 */

#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "muda/compiler/host_rewriter.hpp"
#include "muda/compiler/translator.hpp"

namespace muda::compiler::clang_frontend {

/**
 * @brief Uses Clang LibTooling (--cuda-host-only) + clang::Rewriter to replace
 *        __global__ definitions with host stubs/launchers, strip __device__ qualifiers,
 *        rewrite <<<grid, block, shared, stream>>> launch expressions, and append
 *        embedded metallib/MSL registration.
 */
[[nodiscard]] HostRewriteResult RewriteHostCudaToCppWithClang(
    std::string_view cuda_source, std::span<const TranslatedKernel> kernels,
    std::span<const std::uint8_t> metallib_bytes, std::string_view msl_source = {},
    const TranslationOptions& options = {});

}  // namespace muda::compiler::clang_frontend

