@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
call C:\dev\n0\scripts\env.cmd || exit /b 1
ninja -C C:\dev\n0\build\cip -j %N0_JOBS% openvino_intel_npu_compiler openvino_intel_npu_compiler_loader openvino_intel_npu_vm_runtime || exit /b 4
echo BUILD-NPU-OK
