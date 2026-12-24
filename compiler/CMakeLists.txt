set(MUDA_COMPILER_SOURCES
  src/cache.cpp
  src/cubin/cubin_translator.cpp
  src/cubin/elf_reader.cpp
  src/cubin/fatbin.cpp
  src/cubin/sass_decoder.cpp
  src/cubin/sass_lifter.cpp
  src/driver.cpp
  src/mmir.cpp
  src/muda_fp64_msl.cpp
  src/process.cpp
  src/ptx/arena.cpp
  src/ptx/cfg.cpp
  src/ptx/lexer.cpp
  src/ptx/parser.cpp
  src/ptx/ptx_to_mmir.cpp
  src/ptx/structurizer.cpp
  src/ptx/tokens.cpp
  src/ptx/type_inference.cpp
  src/toolchain.cpp
  src/translator.cpp
  src/type_table.cpp
)

if(MUDA_USE_CLANG_FRONTEND)
  if(NOT DEFINED Clang_DIR AND EXISTS "/opt/homebrew/opt/llvm/lib/cmake/clang")
    list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/llvm/lib/cmake")
  endif()
  find_package(LLVM CONFIG REQUIRED)
  find_package(Clang CONFIG REQUIRED)
  list(APPEND MUDA_COMPILER_SOURCES
    src/clang_frontend/clang_device_extractor.cpp
    src/clang_frontend/clang_host_rewriter.cpp
  )

  execute_process(
    COMMAND xcrun --show-sdk-path
    OUTPUT_VARIABLE MUDA_MACOS_SDK_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  set(MUDA_CLANG_RESOURCE_DIR "${LLVM_LIBRARY_DIRS}/clang/${LLVM_VERSION_MAJOR}")
  set(MUDA_CLANG_CXX_INCLUDE_DIR "${LLVM_INSTALL_PREFIX}/include/c++/v1")
  if(NOT EXISTS "${MUDA_CLANG_CXX_INCLUDE_DIR}")
    set(MUDA_CLANG_CXX_INCLUDE_DIR "${MUDA_MACOS_SDK_PATH}/usr/include/c++/v1")
  endif()

  # Ensure all build-tree binaries and dylibs find libclang-cpp.dylib / libLLVM.dylib
  list(APPEND CMAKE_BUILD_RPATH "${LLVM_LIBRARY_DIRS}")
  set(CMAKE_BUILD_RPATH "${CMAKE_BUILD_RPATH}" PARENT_SCOPE)
  list(APPEND CMAKE_INSTALL_RPATH "${LLVM_LIBRARY_DIRS}")
  set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_RPATH}" PARENT_SCOPE)
endif()

# Deprecated manual CUDA-C++ scanner/rewriter — kept in repository, disabled by default.
if(MUDA_ENABLE_LEGACY_COMPILER)
  list(APPEND MUDA_COMPILER_SOURCES
    src/ast_extractor.cpp
    src/host_rewriter.cpp
  )
endif()

add_library(muda_compiler ${MUDA_COMPILER_SOURCES})
add_library(muda::compiler ALIAS muda_compiler)

target_include_directories(
  muda_compiler
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${MUDA_GENERATED_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(MUDA_USE_CLANG_FRONTEND)
  target_include_directories(
    muda_compiler
    SYSTEM PRIVATE
      ${LLVM_INCLUDE_DIRS}
      ${CLANG_INCLUDE_DIRS}
  )
  target_link_libraries(
    muda_compiler
    PUBLIC
      clang-cpp
      LLVM
  )
  target_compile_definitions(
    muda_compiler
    PRIVATE
      MUDA_USE_CLANG_FRONTEND=1
      MUDA_CLANG_RESOURCE_DIR="${MUDA_CLANG_RESOURCE_DIR}"
      MUDA_MACOS_SDK_PATH="${MUDA_MACOS_SDK_PATH}"
      MUDA_CLANG_CXX_INCLUDE_DIR="${MUDA_CLANG_CXX_INCLUDE_DIR}"
  )
else()
  target_compile_definitions(muda_compiler PRIVATE MUDA_USE_CLANG_FRONTEND=0)
endif()

if(MUDA_ENABLE_LEGACY_COMPILER)
  target_compile_definitions(muda_compiler PRIVATE MUDA_ENABLE_LEGACY_COMPILER=1)
else()
  target_compile_definitions(muda_compiler PRIVATE MUDA_ENABLE_LEGACY_COMPILER=0)
endif()

target_compile_definitions(
  muda_compiler
  PRIVATE
    MUDA_DEFAULT_RUNTIME_INCLUDE_DIR="${PROJECT_SOURCE_DIR}/runtime/include"
    MUDA_DEFAULT_RUNTIME_LIB_FILE="$<TARGET_FILE:muda_runtime>"
    MUDA_DEFAULT_CUDA_DYLIB_FILE="$<TARGET_FILE:cuda>"
)

target_compile_features(muda_compiler PUBLIC cxx_std_20)
target_link_libraries(muda_compiler PRIVATE muda_warnings)

install(TARGETS muda_compiler ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
