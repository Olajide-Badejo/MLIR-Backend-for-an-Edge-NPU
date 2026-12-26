# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUObjDumpTests: the ELF inventory and the descriptor decoder on ELF
# images built in memory (ElfBuilder.h), so each test states exactly the
# bytes it feeds the parser.

npu_add_unittest(NPUObjDumpTests
  DecoderTest.cpp
  ElfInventoryTest.cpp
  )

target_link_libraries(NPUObjDumpTests
  PRIVATE
  NPUObjDump
  LLVMSupport
  LLVMTestingSupport
  )
