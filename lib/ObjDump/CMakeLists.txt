# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUObjDump: the ELF inventory behind npu-objdump (spec Section 10, ADR
# 0020). The parser is llvm::object's ELFFile, from the LLVM build this
# project already links; no NPU specific ELF library is used.

add_mlir_library(NPUObjDump
  ElfInventory.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/ObjDump

  LINK_COMPONENTS
  BinaryFormat
  Object
  Support
  )
