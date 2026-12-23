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

import dataclasses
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


# -- The FP16 model of an NPU run, and its INT8 part (ADRs 0036, 0037) --------


def _module(body: str, argument: str, result: str) -> str:
    return (
        '"builtin.module"() ({\n'
        f'  "func.func"() <{{function_type = ({argument}) -> {result}, '
        'sym_name = "main"}> ({\n'
        f'  ^bb0(%arg0: {argument} loc("x")):\n'
        f"{body}"
        '  }) : () -> () loc("f")\n'
        '}) : () -> () loc("m")\n'
    )


_QDQ = (
    '    %0 = "npu.quantize"(%arg0) <{axis = 1 : i64, scales = array<f32: '
    "2.000000e-02, 3.000000e-02, 5.000000e-02, 4.000000e-02>, zero_points = "
    'array<i64: -3, 0, 5, 1>}> : (tensor<1x4x1x4096xf32>) -> tensor<1x4x1x4096xi8> loc("q")\n'
    '    %1 = "npu.dequantize"(%0) <{axis = 1 : i64, scales = array<f32: '
    "2.000000e-02, 3.000000e-02, 5.000000e-02, 4.000000e-02>, zero_points = "
    'array<i64: -3, 0, 5, 1>}> : (tensor<1x4x1x4096xi8>) -> tensor<1x4x1x4096xf32> loc("d")\n'
)
_QDQ_TYPE = "tensor<1x4x1x4096xf32>"
_SCALES = np.array([0.02, 0.03, 0.05, 0.04], np.float32).astype(np.float64)
_ZEROS = np.array([-3.0, 0.0, 5.0, 1.0])


def _npu_fake_quantize(x: np.ndarray, *, clamp: bool = True) -> np.ndarray:
    """What the NPU computes for the pair (measured, experiments/p4/
    kernel_error.json): the f16 input on the grid between the f16 limits,
    position ties rounded up, the result rounded to f16."""
    x16 = x.astype(np.float16).astype(np.float64)
    shape = (1, 4, 1, 1)
    s, z = _SCALES.reshape(shape), _ZEROS.reshape(shape)
    low = (s * (-128 - z)).astype(np.float16).astype(np.float64)
    high = (s * (127 - z)).astype(np.float16).astype(np.float64)
    step = (high - low) / 255
    level = np.floor((x16 - low) / step + 0.5)
    if clamp:
        level = np.clip(level, 0, 255)
    return (low + level * step).astype(np.float16).astype(np.float64)


def _qdq_input() -> np.ndarray:
    rng = np.random.default_rng(20261223)
    return (rng.standard_normal((1, 4, 1, 4096)) * 2.0).astype(np.float32)


def test_the_int8_bound_covers_the_npu_quantizer_and_only_it() -> None:
    """The f16 limit grid moves hundreds of levels from ONNX's (measured on
    the device for this very quantizer); the discrete bound covers the grid
    the NPU uses, and fails a quantizer that is one level off everywhere, and
    one that does not clamp (D-0080's behaviour)."""
    function = read_function(
        _module(
            _QDQ + '    "func.return"(%1) : (' + _QDQ_TYPE + ') -> () loc("r")\n',
            _QDQ_TYPE,
            _QDQ_TYPE,
        )
    )
    x = _qdq_input()
    (bounded,) = refexec.execute(function, [x], arithmetic=tolerances.NPU_O0)
    assert bounded.discrete is not None
    npu = _npu_fake_quantize(x)
    onnx_level = np.clip(
        np.rint(x / _SCALES.reshape(1, 4, 1, 1)) + _ZEROS.reshape(1, 4, 1, 1), -128, 127
    )
    onnx_value = (onnx_level - _ZEROS.reshape(1, 4, 1, 1)) * _SCALES.reshape(1, 4, 1, 1)
    assert np.sum(np.abs(npu - onnx_value) > 0.5 * _SCALES.min()) > 0
    good = tolerances.compare(npu, bounded.value, bounded.error, bounded.discrete)
    assert good["passed"], good
    step = _SCALES.reshape(1, 4, 1, 1)
    off = tolerances.compare(npu + step, bounded.value, bounded.error, bounded.discrete)
    assert not off["passed"]
    loud = x.copy()
    loud[0, :, 0, :8] = 12.0
    (bounded,) = refexec.execute(function, [loud], arithmetic=tolerances.NPU_O0)
    unclamped = _npu_fake_quantize(loud, clamp=False)
    assert not tolerances.compare(
        unclamped, bounded.value, bounded.error, bounded.discrete
    )["passed"]


def test_without_a_quantizer_there_is_no_discrete_bound() -> None:
    function = read_function(
        _module(
            '    %0 = "npu.sigmoid"(%arg0) : (tensor<2xf32>) -> tensor<2xf32> loc("s")\n'
            '    "func.return"(%0) : (tensor<2xf32>) -> () loc("r")\n',
            "tensor<2xf32>",
            "tensor<2xf32>",
        )
    )
    (bounded,) = refexec.execute(
        function, [np.array([0.0, 1.0], np.float32)], arithmetic=tolerances.NPU_O0
    )
    assert bounded.discrete is None


def test_a_bound_through_an_op_without_a_rule_is_refused() -> None:
    """A quantized activation into a layer norm: the interpreter has no
    deterministic step bound through it, and says so rather than drop it."""
    body = (
        _QDQ
        + '    %2 = "npu.constant"() <{value = dense<1.000000e+00> : tensor<4096xf32>}> : () -> tensor<4096xf32> loc("g")\n'
        + '    %3 = "npu.constant"() <{value = dense<0.000000e+00> : tensor<4096xf32>}> : () -> tensor<4096xf32> loc("b")\n'
        + '    %4 = "npu.layer_norm"(%1, %2, %3) <{epsilon = 9.99999974E-6 : f32}> : ('
        + _QDQ_TYPE
        + ", tensor<4096xf32>, tensor<4096xf32>) -> "
        + _QDQ_TYPE
        + ' loc("ln")\n'
        + '    "func.return"(%4) : ('
        + _QDQ_TYPE
        + ') -> () loc("r")\n'
    )
    function = read_function(_module(body, _QDQ_TYPE, _QDQ_TYPE))
    with pytest.raises(refexec.ExecutionError, match="no deterministic bound"):
        refexec.execute(function, [_qdq_input()], arithmetic=tolerances.NPU_O0)


@pytest.mark.usefixtures("npu_opt")
def test_an_npu_contraction_accumulates_in_f32(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR 0036: a contraction's sum has the error scale of an f32 sum,
    whatever the compute type; with an f16 accumulator the same run's scale
    would be larger, so the setting is what the bound uses."""
    (case,) = [c for c in CASES if c.name == "matmul"]
    model = case.build()
    imported = import_model(model)
    inputs = seeded_inputs(model)
    function = read_function(imported.generic)
    arguments = [inputs[n] for n in imported.argument_names]
    (f32_sum,) = refexec.execute(function, arguments, arithmetic=tolerances.NPU_O0)
    monkeypatch.setattr(tolerances, "CONTRACTION_ACCUMULATOR", "f16")
    (f16_sum,) = refexec.execute(function, arguments, arithmetic=tolerances.NPU_O0)
    assert float(np.mean(f16_sum.error)) > 1.2 * float(np.mean(f32_sum.error))


def test_the_npu_bound_covers_the_entry_flush_and_gradual_underflow_does_not() -> None:
    """The NPU's f32 to f16 entry conversion gives 0 for an argument below
    2^-14 (ADR 0037, `experiments/p4/kernel_error.json`). The NPU model's
    bound covers that answer; with gradual underflow at the entry, the model
    of P3, it does not."""
    function = read_function(
        _module(
            '    %0 = "npu.mul"(%arg0, %arg0) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32> loc("m")\n'
            '    %1 = "npu.add"(%0, %arg0) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32> loc("a")\n'
            '    "func.return"(%1) : (tensor<8xf32>) -> () loc("r")\n',
            "tensor<8xf32>",
            "tensor<8xf32>",
        )
    )
    x = np.array([3e-5, -4e-5, 1e-6, 5e-5, 1.0, -2.0, 0.5, 3.0], np.float32)
    flushed = x.astype(np.float16).astype(np.float64)
    flushed[np.abs(x) < 2.0**-14] = 0.0
    npu = (flushed * flushed).astype(np.float16).astype(np.float64)
    npu = (npu + flushed).astype(np.float16).astype(np.float64)
    (bounded,) = refexec.execute(function, [x], arithmetic=tolerances.NPU_O0)
    assert tolerances.compare(npu, bounded.value, bounded.error)["passed"]
    gradual = dataclasses.replace(tolerances.NPU_O0, entry_flush=None)
    (without,) = refexec.execute(function, [x], arithmetic=gradual)
    assert not tolerances.compare(npu, without.value, without.error)["passed"]
