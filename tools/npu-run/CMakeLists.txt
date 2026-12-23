# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# npu-run (spec Section 9, docs/RUNTIME.md). It links no Level Zero library;
# NPURuntime loads ze_loader.dll at run time (ADR 0018).

add_llvm_executable(npu-run npu-run.cpp)
llvm_update_compile_flags(npu-run)
target_link_libraries(npu-run PRIVATE NPURuntime LLVMSupport)
# NPU/GitVersion.h, regenerated on every build (cmake/NPUGitVersion.cmake).
add_dependencies(npu-run npu-git-version)
