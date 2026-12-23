# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The OpenVINO IR writer behind npu-translate --ovir-to-ir (ADR 0035).

add_mlir_translation_library(NPUTargetOpenVINOIR
  OVIRToIR.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRSupport
  MLIRTranslateLib
  MLIROVIR
  )
