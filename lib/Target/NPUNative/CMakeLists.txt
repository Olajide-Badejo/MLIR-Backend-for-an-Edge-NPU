# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The native backend of N3 (ADR 0066). NPUNativeElf is the ELF writer and
# reader, with no MLIR dependency so that npu-objdump can use it for the
# round trip.

add_mlir_library(NPUNativeElf
  Elf.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Target/NPUNative

  LINK_COMPONENTS
  BinaryFormat
  Support
  )
