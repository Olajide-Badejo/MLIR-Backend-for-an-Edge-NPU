# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-compile: ONNX to an Intel NPU blob through this project's compiler.

The import, the -O0 lowering and the OpenVINO IR serializer are this
project's; the compilation of the IR to a blob is OpenVINO's NPU plugin, with
its compiler, platform and hints pinned (``pins.py``). See docs/PIPELINE.md.

    python -m npu_compile model.onnx --out-dir out [--mode offline|device|both]
"""

from .pipeline import (
    IR,
    Blob,
    CompileError,
    CompilerUnavailableError,
    build_ir,
    compile_blob,
    compile_onnx,
    lower,
    name_signature,
    serialize,
)

__all__ = [
    "IR",
    "Blob",
    "CompileError",
    "CompilerUnavailableError",
    "build_ir",
    "compile_blob",
    "compile_onnx",
    "lower",
    "name_signature",
    "serialize",
]
