# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The -O0 lowering from npu to ovir (ADR 0033).

add_mlir_conversion_library(NPUToOVIR
  NPUToOVIR.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Conversion

  DEPENDS
  NPUConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRFuncDialect
  MLIRNPU
  MLIROVIR
  )
