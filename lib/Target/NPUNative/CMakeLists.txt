# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The native backend of N3 (ADR 0066). NPUNativeElf is the ELF writer and
# reader, with no MLIR dependency so that npu-objdump can use it for the
# round trip. NPUNativeEmitter is the encoder of one convolution, also
# without MLIR; NPUTargetNative reads it from an ovir module behind
# npu-translate --ovir-to-native.

add_mlir_library(NPUNativeElf
  Elf.cpp

  PARTIAL_SOURCES_INTENDED

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target/NPUNative

  LINK_COMPONENTS
  BinaryFormat
  Support
  )

add_mlir_library(NPUNativeEmitter
  Emitter.cpp

  PARTIAL_SOURCES_INTENDED

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target/NPUNative

  LINK_COMPONENTS
  BinaryFormat
  Support

  LINK_LIBS PUBLIC
  NPUNativeElf
  NPUObjDump
  )

add_mlir_translation_library(NPUTargetNative
  OVIRToNative.cpp

  PARTIAL_SOURCES_INTENDED

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRSupport
  MLIRTranslateLib
  MLIROVIR
  NPUNativeEmitter
  )
