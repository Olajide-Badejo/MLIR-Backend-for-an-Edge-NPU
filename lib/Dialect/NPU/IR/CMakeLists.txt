# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# MLIRNPU, the npu dialect, in the shape of
# mlir/examples/standalone/lib/Standalone/CMakeLists.txt. The shape arithmetic
# is in the same library because every verifier uses it; the unit tests link
# it from here too, so they test the code the verifiers run.

add_mlir_dialect_library(MLIRNPU
  NPUCanonicalization.cpp
  NPUDialect.cpp
  NPUOps.cpp
  NPUShapeUtils.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Dialect/NPU

  DEPENDS
  MLIRNPUOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  MLIRBytecodeOpInterface
  MLIRSideEffectInterfaces
  )
