# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPUDialectTests: the shared shape arithmetic of the npu dialect, linked from
# MLIRNPU, the library the verifiers run from.

npu_add_unittest(NPUDialectTests
  ShapeUtilsTest.cpp
  )

target_link_libraries(NPUDialectTests
  PRIVATE
  MLIRNPU
  MLIRIR
  MLIRSupport
  )
