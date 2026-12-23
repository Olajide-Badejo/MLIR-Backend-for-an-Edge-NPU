# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Derived in shape from mlir/examples/standalone/test/CMakeLists.txt, with the
# unit test suite wired the way mlir/test/CMakeLists.txt wires MLIR's own: a
# second lit site config in Unit/, which the main suite discovers as a nested
# suite, so check-npu runs the lit tests and the GoogleTest binaries together.

llvm_canonicalize_cmake_booleans(
        NPU_HAVE_MLIR_PYTHON_BINDINGS
        NPU_ENABLE_UNITTESTS
)

configure_lit_site_cfg(
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
        ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
        MAIN_CONFIG
        ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(NPU_TEST_DEPENDS
        FileCheck count not
        npu-objdump npu-opt npu-translate
        )

if(NPU_ENABLE_UNITTESTS)
  # set_llvm_build_mode gives LLVM_BUILD_MODE, which the GoogleTest lit format
  # uses to find binaries under a multi-config generator. Ninja is single
  # config, where it is ".".
  set_llvm_build_mode()
  configure_lit_site_cfg(
          ${CMAKE_CURRENT_SOURCE_DIR}/Unit/lit.site.cfg.py.in
          ${CMAKE_CURRENT_BINARY_DIR}/Unit/lit.site.cfg.py
          MAIN_CONFIG
          ${CMAKE_CURRENT_SOURCE_DIR}/Unit/lit.cfg.py
  )
  list(APPEND NPU_TEST_DEPENDS NPUUnitTests)
endif()

add_lit_testsuite(check-npu "Running the npu regression tests"
        ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${NPU_TEST_DEPENDS}
        )
set_target_properties(check-npu PROPERTIES FOLDER "Tests")

add_lit_testsuites(NPU ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${NPU_TEST_DEPENDS})
