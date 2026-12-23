# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPURuntimeTests: the parts of npu-run's runtime that need no device, the
# .npy reader and writer, the statistics, the argument descriptors and the
# lining up of layer profiles by name. They
# link the same NPURuntime library npu-run links, so what is tested here is
# what runs.

npu_add_unittest(NPURuntimeTests
  ArgumentTest.cpp
  NpyTest.cpp
  ProfileTest.cpp
  StatsTest.cpp
  )

target_link_libraries(NPURuntimeTests
  PRIVATE
  NPURuntime
  LLVMSupport
  LLVMTestingSupport
  )
