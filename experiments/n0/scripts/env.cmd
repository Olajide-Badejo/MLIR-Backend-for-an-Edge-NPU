@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
@rem The N0 build environment: CMake, Ninja (1.13.2, on PATH) and the MSVC x64 tools.
set "PATH=C:\Program Files\CMake\bin;%PATH%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
