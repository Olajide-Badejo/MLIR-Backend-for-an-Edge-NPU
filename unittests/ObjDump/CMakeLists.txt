# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUObjDumpTests: the ELF inventory on ELF images built in memory, so each
# test states exactly the bytes it feeds the parser.

npu_add_unittest(NPUObjDumpTests
  ElfInventoryTest.cpp
  )

target_link_libraries(NPUObjDumpTests
  PRIVATE
  NPUObjDump
  LLVMSupport
  LLVMTestingSupport
  )
