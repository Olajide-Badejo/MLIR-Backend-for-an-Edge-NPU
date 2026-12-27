# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUNativeTests: the native backend of N3 (ADR 0066), its ELF writer and
# reader on images stated in the tests, and its emitter on layers stated in
# the tests.

npu_add_unittest(NPUNativeTests
  ElfWriterTest.cpp
  EmitterTest.cpp
  )

target_link_libraries(NPUNativeTests
  PRIVATE
  NPUNativeElf
  NPUNativeEmitter
  LLVMSupport
  LLVMTestingSupport
  )
