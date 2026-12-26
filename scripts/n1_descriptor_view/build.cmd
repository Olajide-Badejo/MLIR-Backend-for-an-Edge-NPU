@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
@rem
@rem Builds descriptor_view.exe (N1, Stage A; ADR 0064) against Intel's
@rem npu_compiler sources at C:\dev\n0\src and the headers N0's build
@rem generated in C:\dev\n0\build\cip, with the Visual Studio 2022 Build
@rem Tools that built the compiler (C:\dev\n0\scripts\env.cmd). It links
@rem two static libraries of that build, LLVMSupport (LLVM's containers) and
@rem npu_elf (Intel's ELF library, for its logger). The product goes to
@rem C:\dev\n0\work\n1\viewtool, outside this repository.
@rem
@rem   scripts\n1_descriptor_view\build.cmd
setlocal
call C:\dev\n0\scripts\env.cmd || exit /b 1
set "SRC=C:\dev\n0\src\npu_compiler"
set "GEN=C:\dev\n0\build\cip\build-modules\npu_compiler"
set "OUT=C:\dev\n0\work\n1\viewtool"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++17 /EHsc /MT /O2 /DNDEBUG /utf-8 /permissive- /W3 ^
  /wd4244 /wd4267 /wd4996 /D_CRT_SECURE_NO_WARNINGS /D_SCL_SECURE_NO_WARNINGS ^
  /experimental:external /external:anglebrackets /external:W0 ^
  /I "%SRC%\src\vpux_compiler\include" ^
  /I "%SRC%\src\vpux_utils\include" ^
  /I "%SRC%\thirdparty\elf\core\include" ^
  /I "%GEN%\src\vpux_compiler\include" ^
  /I "%GEN%\src\vpux_compiler\tblgen" ^
  /I "%SRC%\src\vpux_compiler\tblgen" ^
  /I "%SRC%\thirdparty\llvm-project\mlir\include" ^
  /I "%GEN%\thirdparty\llvm-project\llvm\tools\mlir\include" ^
  /I "%SRC%\thirdparty\llvm-project\llvm\include" ^
  /I "%GEN%\thirdparty\llvm-project\llvm\include" ^
  /Fo"%OUT%\\" /Fe"%OUT%\descriptor_view.exe" ^
  "%~dp0descriptor_view.cpp" ^
  /link "%GEN%\thirdparty\llvm-project\llvm\lib\LLVMSupport.lib" ^
  "%GEN%\thirdparty\llvm-project\llvm\lib\LLVMDemangle.lib" ^
  "C:\dev\n0\src\openvino\bin\intel64\Release\npu_elf.lib" ^
  ntdll.lib ws2_32.lib psapi.lib shell32.lib ole32.lib uuid.lib advapi32.lib || exit /b 2
echo DESCRIPTOR-VIEW-OK
