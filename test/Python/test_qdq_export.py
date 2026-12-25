# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The QDQ export (``npu_quant.qdq_export``): onnxruntime on the exported
model computes what the reference interpreter computes on the quantized
module, so the 38 by 3 check's second reference checks the same model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from conftest import find_tool
from npu_compile.pipeline import Quantization, quantize
from npu_frontend import refexec
from npu_frontend.mlir_reader import read_function
from npu_frontend.verify import verify
from npu_quant.qdq_export import qdq_model
from test_quantization_calibration import tiny_model, tiny_statistics


@pytest.fixture(autouse=True)
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))


def _ort(model: object, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(
        model.SerializeToString(),  # type: ignore[attr-defined]
        providers=["CPUExecutionProvider"],
    )
    return np.asarray(session.run(None, {"x": x})[0], dtype=np.float64)


@pytest.mark.parametrize("config", ["minmax-symmetric", "mse-asymmetric"])
def test_the_export_computes_the_quantized_module(tmp_path: Path, config: str) -> None:
    npu_text, statistics = tiny_statistics(tmp_path)
    quantized = quantize(npu_text, Quantization(statistics, config))
    function = read_function(verify(quantized).generic)
    exported = qdq_model(tiny_model(), function)
    rng = np.random.default_rng(11)
    worst_float = 0.0
    for _ in range(4):
        x = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
        reference = refexec.execute(function, [x], samples=0)[0].value
        scale = float(np.max(np.abs(reference))) or 1.0
        error = float(np.max(np.abs(_ort(exported, x) - reference))) / scale
        assert error < 1e-3, error
        worst_float = max(
            worst_float,
            float(np.max(np.abs(_ort(tiny_model(), x) - reference))) / scale,
        )
    # The same check against the float model fails: the quantizers are
    # visible at this tolerance, so the export is not passing by accident.
    assert worst_float > 1e-3, worst_float
