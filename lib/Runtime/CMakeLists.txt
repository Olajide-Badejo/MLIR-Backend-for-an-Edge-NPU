# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPURuntime: the pieces of npu-run's runtime that need no device (the .npy
# reader and writer, the statistics, the argument descriptors). The Level
# Zero session and graph join it in the next change.
#
# Level Zero is not linked: ze_loader.dll is loaded at run time from System32
# (ADR 0018), so this library builds and links on a machine with no NPU and
# no Level Zero SDK. The vendored headers are a PUBLIC include so that a
# target using NPU/Runtime/*.h sees the same declarations. They are marked
# SYSTEM because they are third party code that this project does not
# reformat or warn about.

add_mlir_library(NPURuntime
  Argument.cpp
  Npy.cpp
  Stats.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Runtime

  LINK_COMPONENTS
  Support
  )

target_include_directories(NPURuntime SYSTEM PUBLIC
  ${NPU_SOURCE_DIR}/third_party/level-zero/include
  ${NPU_SOURCE_DIR}/third_party/level-zero-npu-extensions/include
  )
