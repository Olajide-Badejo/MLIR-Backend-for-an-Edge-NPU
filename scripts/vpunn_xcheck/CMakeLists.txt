# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The VPUNN cross-check tool (ADR 0047). Not part of this project's build:
# configure it on its own, pointing VPUNN_SOURCE_DIR at a checkout of
# https://github.com/intel/npu-nn-cost-model (the commit ADR 0047 records):
#
#   cmake -G Ninja -S scripts/vpunn_xcheck -B <build dir>
#         -DCMAKE_BUILD_TYPE=Release -DVPUNN_SOURCE_DIR=<checkout>
#   cmake --build <build dir> --target xcheck
#
# VPUNN fetches FlatBuffers into the build directory and falls back to its
# own BLAS; nothing is installed.
cmake_minimum_required(VERSION 3.20)
project(vpunn_xcheck CXX)
if(NOT VPUNN_SOURCE_DIR)
  message(FATAL_ERROR "set VPUNN_SOURCE_DIR to a checkout of intel/npu-nn-cost-model")
endif()
set(VPUNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(VPUNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(VPUNN_BUILD_APPS OFF CACHE BOOL "" FORCE)
add_subdirectory(${VPUNN_SOURCE_DIR} vpunn)
add_executable(xcheck xcheck.cpp)
target_link_libraries(xcheck PRIVATE npu_costmodel vpunn_common_settings)
