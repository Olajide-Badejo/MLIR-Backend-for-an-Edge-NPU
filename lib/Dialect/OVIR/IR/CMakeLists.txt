# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# MLIROVIR, the ovir dialect. It links MLIRNPU for the shared shape arithmetic
# (NPUShapeUtils.h): broadcasting and the matrix product are the same formulas
# in OpenVINO as in ONNX, and writing them twice is how two phases come to
# disagree about a shape (ADR 0025).

add_mlir_dialect_library(MLIROVIR
  OVIRDialect.cpp
  OVIROps.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Dialect/OVIR

  DEPENDS
  MLIROVIROpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  MLIRNPU
  MLIRBytecodeOpInterface
  MLIRSideEffectInterfaces
  )
