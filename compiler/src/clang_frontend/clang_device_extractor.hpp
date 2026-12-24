/**
 * @file clang_device_extractor.hpp
 * @brief Clang LibTooling AST extractor that lowers CUDA C++ device code to MMIR/MSL.
 */

#pragma once

#include <string_view>

#include "muda/compiler/translator.hpp"

namespace muda::compiler::clang_frontend {

/**
 * @brief Parses CUDA C++ source with Clang LibTooling (--cuda-device-only), extracts
 *        __global__ kernels, __device__ helpers, template instantiations, and __shared__
 *        allocations into MMIR, and emits deterministic Metal Shading Language.
 */
[[nodiscard]] TranslationResult TranslateCudaToMslWithClang(std::string_view source,
                                                              const TranslationOptions& options);

}  // namespace muda::compiler::clang_frontend

