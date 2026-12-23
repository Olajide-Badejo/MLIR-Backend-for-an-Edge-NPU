# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The reference interpreter against onnxruntime on one model (law 1).

Shared by the mapping tests, the suite tests and
`scripts/suite_agreement.py`, so all three compare the same way.

onnxruntime runs with every graph optimisation disabled: the comparison is
against the literal semantics of the ONNX graph, and the optimiser would
otherwise fuse nodes and rewrite QuantizeLinear/DequantizeLinear pairs into
integer kernels, which compute something else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from onnx import ModelProto

from . import refexec, tolerances
from .mlir_reader import read_function
from .onnx_importer import ImportedModule


@dataclass(frozen=True)
class OutputAgreement:
    name: str
    max_abs_error: float
    max_bound: float
    median_bound: float
    max_abs_reference: float
    ratio: float
    passed: bool


def run_onnxruntime(
    model: ModelProto, inputs: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Every graph output, from onnxruntime's CPU provider, unoptimised."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, dict(inputs)), strict=True))


def compare(
    model: ModelProto,
    imported: ImportedModule,
    inputs: Mapping[str, np.ndarray],
    *,
    samples: int = refexec.SAMPLES,
) -> list[OutputAgreement]:
    """Each output's distance from the reference, against its tolerance."""
    expected = run_onnxruntime(model, inputs)
    function = read_function(imported.generic)
    bounded = refexec.execute(
        function, [inputs[name] for name in imported.argument_names], samples=samples
    )
    results = []
    for name, reference in zip(imported.result_names, bounded, strict=True):
        measured = tolerances.compare(expected[name], reference.value, reference.error)
        results.append(
            OutputAgreement(
                name=name,
                max_abs_error=float(measured["max_abs_error"]),
                max_bound=float(measured["max_bound"]),
                median_bound=float(measured["median_bound"]),
                max_abs_reference=float(measured["max_abs_reference"]),
                ratio=float(measured["ratio"]),
                passed=bool(measured["passed"]),
            )
        )
    return results
