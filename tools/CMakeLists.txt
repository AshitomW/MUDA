add_executable(mudac mudac/main.cpp)
target_link_libraries(mudac PRIVATE muda::compiler muda_warnings)

add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/nvcc"
  COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE:mudac>" "${CMAKE_CURRENT_BINARY_DIR}/nvcc"
  DEPENDS mudac
  COMMENT "Creating nvcc -> mudac symlink"
  VERBATIM
)
add_custom_target(nvcc_symlink ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/nvcc")

add_executable(muda muda/main.cpp)
target_link_libraries(muda PRIVATE muda::runtime muda_warnings)
target_compile_definitions(
  muda
  PRIVATE
    MUDA_BUILD_ROOT_DIR="${PROJECT_BINARY_DIR}"
    MUDA_SOURCE_ROOT_DIR="${PROJECT_SOURCE_DIR}"
    MUDA_INSTALL_PREFIX="${CMAKE_INSTALL_PREFIX}"
)

install(TARGETS mudac muda RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/nvcc" DESTINATION ${CMAKE_INSTALL_BINDIR})
