# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUNativeTests: the native backend of N3 (ADR 0066) and N4 (ADR 0067), its
# ELF writer and reader on images stated in the tests, its emitter on layers
# and its program writer on networks stated in the tests.

npu_add_unittest(NPUNativeTests
  ElfWriterTest.cpp
  EmitterTest.cpp
  NetworkTest.cpp
  )

target_link_libraries(NPUNativeTests
  PRIVATE
  NPUNativeElf
  NPUNativeEmitter
  LLVMSupport
  LLVMTestingSupport
  )
