@echo off
@rem SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
@rem
@rem SPDX-License-Identifier: MIT
call C:\dev\n0\scripts\env.cmd || exit /b 1
set _LINK_=/DEBUG:FASTLINK
ninja -C C:\dev\n0\build\cip -j %N0_JOBS% vpux-opt vpux-translate || exit /b 5
echo BUILD-TOOLS-OK
