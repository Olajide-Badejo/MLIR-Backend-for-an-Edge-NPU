# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPURegistration: the registry every tool and the unit tests share: the npu
# and ovir dialects (MLIRNPU, MLIROVIR), the lowering between them
# (NPUToOVIR), the quantization pass (NPUTransforms) and the upstream
# dialects, extensions and passes. The three MLIRRegisterAll* libraries are named here rather than through the
# MLIR_DIALECT_LIBS global property, because they carry the dialect,
# conversion and extension libraries as their own PUBLIC link interface, which
# is the exact set mlir-opt links.

add_mlir_library(NPURegistration
  Registration.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRNPU
  MLIROVIR
  NPUToOVIR
  NPUTransforms
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  )
