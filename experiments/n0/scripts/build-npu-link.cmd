@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
call C:\dev\n0\scripts\env.cmd || exit /b 1
rem The full PDB merge makes the final link need more memory than the laptop has free; FASTLINK keeps /OPT:REF /OPT:ICF and the code, and leaves the debug types in the object files.
set _LINK_=/DEBUG:FASTLINK
ninja -C C:\dev\n0\build\cip -j 1 openvino_intel_npu_compiler openvino_intel_npu_compiler_loader openvino_intel_npu_vm_runtime || exit /b 4
echo BUILD-NPU-OK
