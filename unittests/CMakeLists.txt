# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The GoogleTest binaries. Each one arrives with the code it tests, so this
# file grows a subdirectory per phase rather than listing targets that do not
# exist yet.
#
# npu_add_unittest exists because LLVM's add_unittest cannot be used here: it
# links llvm_gtest by name and nothing else, while the top level CMakeLists
# may have found a system GoogleTest instead (NPU_GTEST_LIBRARIES). Otherwise
# it does what add_unittest does: the binary lands in the build directory that
# mirrors its source directory, where test/Unit's lit config looks for it, and
# its name must end in "Tests" for that config to find it.

add_custom_target(NPUUnitTests)
set_target_properties(NPUUnitTests PROPERTIES FOLDER "Tests")

function(npu_add_unittest test_name)
  if(NOT test_name MATCHES "Tests$")
    message(FATAL_ERROR
      "Unit test binary ${test_name} must end in 'Tests', or test/Unit's lit "
      "config will never find it and its tests will silently never run.")
  endif()
  add_llvm_executable(${test_name} IGNORE_EXTERNALIZE_DEBUGINFO NO_INSTALL_RPATH
                      ${ARGN})
  set(outdir ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_CFG_INTDIR})
  set_output_directory(${test_name} BINARY_DIR ${outdir} LIBRARY_DIR ${outdir})
  llvm_update_compile_flags(${test_name})
  target_link_libraries(${test_name} PRIVATE ${NPU_GTEST_LIBRARIES})
  set_target_properties(${test_name} PROPERTIES FOLDER "Tests/Unit")
  add_dependencies(NPUUnitTests ${test_name})
endfunction()

add_subdirectory(Dialect)
add_subdirectory(ObjDump)
add_subdirectory(Registration)
add_subdirectory(Runtime)
add_subdirectory(Target)
