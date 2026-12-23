# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The ONNX frontend of release 3.0.0: importer, suite and reference interpreter.

`import_model` turns an ONNX model at the pinned opset into `npu` dialect IR
that `npu-opt` has verified (docs/FRONTEND.md). The reference interpreter
(`refexec`) executes that IR in numpy, independently of onnxruntime, as the
second reference of law 1 (ADR 0029).
"""

from .diagnostics import ONNXImportError, VerificationError
from .onnx_importer import PINNED_OPSET, ImportedModule, import_model, import_model_file

__all__ = [
    "PINNED_OPSET",
    "ImportedModule",
    "ONNXImportError",
    "VerificationError",
    "import_model",
    "import_model_file",
]
