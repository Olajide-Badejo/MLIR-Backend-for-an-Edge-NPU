@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
call C:\dev\n0\scripts\env.cmd || exit /b 1
rem The embedded cost model data translation units need up to 9 GB each, so they build one at a time.
ninja -C C:\dev\n0\build\cip -j 1 build-modules\npu_compiler\src\vpux_compiler\src\NPU37XX\CMakeFiles\npu_compiler_npu37xx.dir\dialect\VPU\utils\cost_model\cost_model_data_2_7.cpp.obj build-modules\npu_compiler\src\vpux_compiler\src\NPU40XX\CMakeFiles\npu_compiler_npu40xx.dir\dialect\VPU\utils\cost_model\cost_model_data_4_0.cpp.obj build-modules\npu_compiler\src\vpux_compiler\src\NPU50XX\CMakeFiles\npu_compiler_npu50xx.dir\dialect\VPU\utils\cost_model\cost_model_data_5_1.cpp.obj build-modules\npu_compiler\src\vpux_compiler\src\NPU60XX\CMakeFiles\npu_compiler_npu60xx.dir\dialect\VPU\utils\cost_model_data_6_1.cpp.obj || exit /b 6
echo BUILD-COSTDATA-OK
