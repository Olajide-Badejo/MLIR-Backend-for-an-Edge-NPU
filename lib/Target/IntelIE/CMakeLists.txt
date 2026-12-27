# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The Intel IE dialect emitter behind npu-translate --ovir-to-intel-ie, the
# hybrid path of N2 (ADR 0065).

add_mlir_translation_library(NPUTargetIntelIE
  OVIRToIE.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRSupport
  MLIRTranslateLib
  MLIROVIR
  )
