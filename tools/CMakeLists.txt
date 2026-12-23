# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# npu-opt from P0; npu-run and npu-objdump from P1 (Sections 9 and 10 of the
# specification); npu-translate from P4 (Section 7).

# The commit the tools were built from, for the manifests they write. The
# target runs on every build; the header changes only when the commit or the
# dirty state does (cmake/NPUGitVersion.cmake).
add_custom_target(npu-git-version
  COMMAND ${CMAKE_COMMAND}
          -DNPU_SOURCE_DIR=${NPU_SOURCE_DIR}
          -DNPU_OUTPUT=${NPU_BINARY_DIR}/include/NPU/GitVersion.h
          -P ${NPU_SOURCE_DIR}/cmake/NPUGitVersion.cmake
  BYPRODUCTS ${NPU_BINARY_DIR}/include/NPU/GitVersion.h
  COMMENT "Recording the git commit for the tool manifests"
  VERBATIM)

add_subdirectory(npu-objdump)
add_subdirectory(npu-opt)
add_subdirectory(npu-run)
add_subdirectory(npu-translate)
