# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPURegistrationTests: the registry npu-opt runs on, tested through the same
# library npu-opt links, so the test cannot pass against a copy that drifted.

npu_add_unittest(NPURegistrationTests
  RegistrationTest.cpp
  )

target_link_libraries(NPURegistrationTests
  PRIVATE
  NPURegistration
  MLIRParser
  MLIRIR
  MLIRSupport
  )
