# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# npu-objdump (spec Section 10, docs/RUNTIME.md). It needs no device and no
# Level Zero, so it builds and runs on every CI runner.

add_llvm_executable(npu-objdump npu-objdump.cpp)
llvm_update_compile_flags(npu-objdump)
target_link_libraries(npu-objdump PRIVATE NPUObjDump NPUNativeElf LLVMSupport)
add_dependencies(npu-objdump npu-git-version)
