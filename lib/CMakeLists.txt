# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# One subdirectory per library. The dialects, passes and translation arrive in
# their phases. P1 adds the Level Zero runtime behind npu-run and the ELF
# inventory behind npu-objdump; P2 adds the npu dialect; P4 adds the ovir
# dialect, the lowering from npu to ovir and the OpenVINO IR serializer; P7
# adds the quantization pass.

add_subdirectory(Conversion)
add_subdirectory(Dialect)
add_subdirectory(ObjDump)
add_subdirectory(Registration)
add_subdirectory(Runtime)
add_subdirectory(Target)
add_subdirectory(Transforms)
