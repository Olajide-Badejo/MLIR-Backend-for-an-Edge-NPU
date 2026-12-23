# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The reference interpreter and its derived tolerance (ADR 0029).

Three things are checked here that the mapping tests do not:

- the interpreter implements exactly the ops of `NPUOps.td`;
- the two measured constants of `tolerances.py` still hold for the pinned
  onnxruntime on this machine;
- the tolerance can fail: a module with a fault of the kind an importer
  makes (transposed pads, a wrong epsilon), or an answer at the wrong
  precision, is outside it. A tolerance that passes everything is not a
  check.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool
from npu_frontend import agreement, import_model, refexec, tolerances
from npu_frontend.mapping_cases import CASES, seeded_inputs
from npu_frontend.mlir_reader import read_function
from onnx import TensorProto, helper

NPU_OPS_TD = REPO / "include" / "NPU" / "Dialect" / "NPU" / "IR" / "NPUOps.td"


def test_the_interpreter_implements_every_dialect_op() -> None:
    text = NPU_OPS_TD.read_text(encoding="utf-8")
    ops = set(re.findall(r'^def NPU_\w+Op\s*:\s*NPU_\w+<"([a-z_0-9]+)"', text, re.M))
    assert set(refexec.OPS) == ops


# -- The measured constants --------------------------------------------------


def _onnxruntime(op: str, x: np.ndarray, **attributes: Any) -> np.ndarray:
    element = TensorProto.FLOAT if x.dtype == np.float32 else TensorProto.FLOAT16
    graph = helper.make_graph(
        [helper.make_node(op, ["x"], ["y"], **attributes)],
        "g",
        [helper.make_tensor_value_info("x", element, list(x.shape))],
        [helper.make_tensor_value_info("y", element, list(x.shape))],
    )
    built = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    built.ir_version = 10
    out = agreement.run_onnxruntime(built, {"x": x})["y"]
    return np.asarray(out, dtype=np.float64)


_ERF = np.vectorize(math.erf)
_EXACT: dict[str, tuple[Callable[[np.ndarray], np.ndarray], dict[str, object]]] = {
    "Sigmoid": (lambda x: 1.0 / (1.0 + np.exp(-x)), {}),
    "Gelu": (lambda x: 0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0))), {}),
    "HardSigmoid": (
        lambda x: np.clip(x / 6.0 + 0.5, 0.0, 1.0),
        {"alpha": 1.0 / 6.0, "beta": 0.5},
    ),
    "HardSwish": (lambda x: x * np.clip(x / 6.0 + 0.5, 0.0, 1.0), {}),
}


@pytest.mark.parametrize("dtype", [np.float32, np.float16], ids=["f32", "f16"])
@pytest.mark.parametrize("op", sorted(_EXACT))
def test_elementary_function_constants(op: str, dtype: type) -> None:
    """ELEMENTARY_ERROR bounds onnxruntime's kernel against the exact function.

    The sweep that set the constant: a grid over [-40, 40] and normal
    samples at scale 3. The error is in units of `u * max(|x|, 1)`, the
    scale `refexec` perturbs an elementary function's result by.
    """
    rng = np.random.default_rng(20261223)
    grid = np.linspace(-40.0, 40.0, 200001)
    x: np.ndarray = np.concatenate([grid, rng.standard_normal(100000) * 3.0]).astype(
        dtype
    )
    exact, attributes = _EXACT[op]
    reference = exact(x.astype(np.float64))
    measured = _onnxruntime(op, x.reshape(1, -1), **attributes).reshape(-1)
    element = "f32" if dtype == np.float32 else "f16"
    scale = tolerances.UNIT_ROUNDOFF[element] * np.maximum(np.abs(x), 1.0)
    worst = float(np.max(np.abs(measured - reference) / scale))
    assert worst <= tolerances.ELEMENTARY_ERROR, worst


def test_softmax_constant() -> None:
    """SOFTMAX_ERROR bounds onnxruntime's softmax, in units of `u * p`.

    Measured on the standalone Softmax kernel, the one `Attention` calls on
    the CPU provider, over ViT-Tiny's 197 key positions at three logit
    scales. Probabilities below 1e-20 are covered by the underflow term
    instead, so they are left out of the relative measure.
    """
    rng = np.random.default_rng(20261223)
    worst = 0.0
    for scale in (1.0, 5.0, 20.0):
        logits = (rng.standard_normal((200, 197)) * scale).astype(np.float32)
        measured = _onnxruntime("Softmax", logits, axis=-1)
        exact = logits.astype(np.float64)
        exponentials = np.exp(exact - exact.max(axis=-1, keepdims=True))
        p = exponentials / exponentials.sum(axis=-1, keepdims=True)
        mask = p > 1e-20
        relative = np.abs(measured - p)[mask] / (
            tolerances.UNIT_ROUNDOFF["f32"] * p[mask]
        )
        worst = max(worst, float(relative.max()))
    assert worst <= tolerances.SOFTMAX_ERROR, worst


# -- The tolerance can fail --------------------------------------------------


@pytest.fixture
def npu_opt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))


def _worst_ratio(case_name: str, edit: Callable[[str], str] | None = None) -> float:
    """The case's worst ratio, after `edit` is applied to the imported module."""
    (case,) = [case for case in CASES if case.name == case_name]
    model = case.build()
    imported = import_model(model)
    generic = imported.generic if edit is None else edit(imported.generic)
    inputs = seeded_inputs(model)
    expected = agreement.run_onnxruntime(model, inputs)
    function = read_function(generic)
    (bounded,) = refexec.execute(function, [inputs[n] for n in imported.argument_names])
    (name,) = imported.result_names
    return float(
        tolerances.compare(expected[name], bounded.value, bounded.error)["ratio"]
    )


def _replace(old: str, new: str) -> Callable[[str], str]:
    def edit(text: str) -> str:
        assert text.count(old) == 1, old
        return text.replace(old, new)

    return edit


@pytest.mark.usefixtures("npu_opt")
@pytest.mark.parametrize(
    ("case_name", "edit"),
    [
        # Pads read in the wrong order: the same output shape, so the
        # verifier accepts it, and every border value moves.
        (
            "conv",
            _replace("pads = array<i64: 1, 2, 2, 1>", "pads = array<i64: 2, 1, 1, 2>"),
        ),
        # An epsilon of 1e-4 for 1e-5: a relative change near 1e-4 at unit
        # variance, small next to the values and large next to f32 rounding.
        (
            "batch_norm",
            _replace("epsilon = 9.99999974E-6 : f32", "epsilon = 9.99999974E-5 : f32"),
        ),
        (
            "layer_norm",
            _replace("epsilon = 9.99999997E-7 : f32", "epsilon = 9.99999997E-5 : f32"),
        ),
    ],
    ids=["conv_transposed_pads", "batch_norm_epsilon", "layer_norm_epsilon"],
)
def test_an_importer_fault_fails_the_tolerance(
    case_name: str, edit: Callable[[str], str]
) -> None:
    assert _worst_ratio(case_name) <= 1.0
    assert _worst_ratio(case_name, edit) > 1.0


@pytest.mark.usefixtures("npu_opt")
def test_an_f16_answer_fails_the_f32_tolerance() -> None:
    """The f32 bound is tighter than f16 precision: rounding onnxruntime's
    f32 answer to f16 is a precision bug the comparison must see."""
    (case,) = [case for case in CASES if case.name == "conv"]
    model = case.build()
    imported = import_model(model)
    inputs = seeded_inputs(model)
    (name,) = imported.result_names
    expected = agreement.run_onnxruntime(model, inputs)[name]
    function = read_function(imported.generic)
    (bounded,) = refexec.execute(function, [inputs[n] for n in imported.argument_names])
    exact = tolerances.compare(expected, bounded.value, bounded.error)
    assert exact["passed"]
    rounded = expected.astype(np.float16).astype(np.float32)
    assert not tolerances.compare(rounded, bounded.value, bounded.error)["passed"]


def test_without_samples_the_bound_is_zero() -> None:
    """`samples = 0` gives the exact value alone, and a zero bound demands
    exact agreement: the tolerance comes from the samples and nowhere else."""
    function = read_function(
        '"builtin.module"() ({\n'
        '  "func.func"() <{function_type = (tensor<2xf32>) -> tensor<2xf32>, '
        'sym_name = "main"}> ({\n'
        '  ^bb0(%arg0: tensor<2xf32> loc("x")):\n'
        '    %0 = "npu.sigmoid"(%arg0) : (tensor<2xf32>) -> tensor<2xf32> loc("s")\n'
        '    "func.return"(%0) : (tensor<2xf32>) -> () loc("r")\n'
        '  }) : () -> () loc("f")\n'
        '}) : () -> () loc("m")\n'
    )
    (bounded,) = refexec.execute(
        function, [np.array([0.0, 1.0], np.float32)], samples=0
    )
    assert np.allclose(bounded.value, 1.0 / (1.0 + np.exp(-np.array([0.0, 1.0]))))
    assert not np.any(bounded.error)
    (sampled,) = refexec.execute(function, [np.array([0.0, 1.0], np.float32)])
    assert np.all(sampled.error > 0)
