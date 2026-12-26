# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUObjDump: the ELF inventory behind npu-objdump (spec Section 10, ADR
# 0020) and the NPU 5010 descriptor decoder (N1, ADR 0064), whose field
# tables are the generated NPU5010Registers.inc beside the sources. The
# parser is llvm::object's ELFFile, from the LLVM build this project already
# links; no NPU specific ELF library is used.

add_mlir_library(NPUObjDump
  Decoder.cpp
  ElfInventory.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/ObjDump

  LINK_COMPONENTS
  BinaryFormat
  Object
  Support
  )
