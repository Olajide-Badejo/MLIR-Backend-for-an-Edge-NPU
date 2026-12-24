# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# NPURuntime: npu-run's Level Zero runtime (ADR 0019) and the pieces of it
# that need no device (the .npy reader and writer, the statistics, the
# argument descriptors, the lining up of layer profiles by name), which the
# unit tests link on their own.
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
  Profile.cpp
  Runtime.cpp
  Stats.cpp
  Watchdog.cpp
  ZeApi.cpp

  ADDITIONAL_HEADER_DIRS
  ${NPU_SOURCE_DIR}/include/NPU/Runtime

  LINK_COMPONENTS
  Support
  )

target_include_directories(NPURuntime SYSTEM PUBLIC
  ${NPU_SOURCE_DIR}/third_party/level-zero/include
  ${NPU_SOURCE_DIR}/third_party/level-zero-npu-extensions/include
  )

# GetFileVersionInfoW and VerQueryValueW, for the loader's and the driver's
# file versions in the manifest. version.lib is part of the Windows SDK.
if(WIN32)
  target_link_libraries(NPURuntime PRIVATE version)
endif()
