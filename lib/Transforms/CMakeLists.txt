# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The npu dialect's transformation passes: the INT8 quantization pass
# (ADR 0049) and the hard sigmoid fold of -O2 (ADR 0058).

add_mlir_library(NPUTransforms
  FoldHardSigmoid.cpp
  Quantize.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Transforms

  DEPENDS
  NPUTransformsPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRFuncDialect
  MLIRNPU
  )
