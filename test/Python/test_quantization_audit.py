# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The P7-B audit's tools (`npu_quant.audit`): variants of a quantized
function with chosen quantizers off, a per channel activation quantizer,
and TensorRT's entropy search as published; and the cross-check summary,
recomputed from the committed per image files."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import REPO
from npu_frontend import refexec
from npu_frontend.mlir_reader import Function, read_function
from npu_quant import audit, methods

_TYPE = "tensor<1x2x1x2xf32>"
_W_TYPE = "tensor<2x2x1x1xf32>"
_W_I8 = "tensor<2x2x1x1xi8>"
_CONV = (
    "dilations = array<i64: 1, 1>, pads = array<i64: 0, 0, 0, 0>, "
    "strides = array<i64: 1, 1>"
)
# Float weights [[1, 0.5], [-0.25, 2]] (OIHW); as i8 at scales 1/127 and 2/127
# per output channel: [[127, 64], [-16, 127]] (0.5 * 127 = 63.5 rounds to 64).
_W_F32_HEX = "0000803F0000003F000080BE00000040"
_W_I8_HEX = "7F40F07F"


def _module(body: str) -> str:
    return (
        '"builtin.module"() ({\n'
        f'  "func.func"() <{{function_type = ({_TYPE}) -> {_TYPE}, '
        'sym_name = "main"}> ({\n'
        f'  ^bb0(%arg0: {_TYPE} loc("x")):\n'
        f"{body}"
        '  }) : () -> () loc("f")\n'
        '}) : () -> () loc("m")\n'
    )


def _float() -> Function:
    return read_function(
        _module(
            f'    %0 = "npu.relu"(%arg0) : ({_TYPE}) -> {_TYPE} loc("act")\n'
            f'    %1 = "npu.constant"() <{{value = dense<"0x{_W_F32_HEX}"> : '
            f'{_W_TYPE}}}> : () -> {_W_TYPE} loc("conv/w")\n'
            f'    %2 = "npu.conv2d"(%0, %1) <{{{_CONV}}}> : ({_TYPE}, {_W_TYPE}) '
            f'-> {_TYPE} loc("conv")\n'
            f'    "func.return"(%2) : ({_TYPE}) -> () loc("r")\n'
        )
    )


def _quantized() -> Function:
    q = "scales = array<f32: 5.000000e-01>, zero_points = array<i64: 0>"
    w = (
        "axis = 0 : i64, scales = array<f32: 7.87401571E-3, 0.0157480314>, "
        "zero_points = array<i64: 0, 0>"
    )
    u8 = "tensor<1x2x1x2xui8>"
    return read_function(
        _module(
            f'    %0 = "npu.relu"(%arg0) : ({_TYPE}) -> {_TYPE} loc("act")\n'
            f'    %1 = "npu.quantize"(%0) <{{{q}}}> : ({_TYPE}) -> {u8} '
            'loc("act/quantize")\n'
            f'    %2 = "npu.dequantize"(%1) <{{{q}}}> : ({u8}) -> {_TYPE} '
            'loc("act/dequantize")\n'
            f'    %3 = "npu.constant"() <{{value = dense<"0x{_W_I8_HEX}"> : '
            f'{_W_I8}}}> : () -> {_W_I8} loc("conv/weights_i8")\n'
            f'    %4 = "npu.dequantize"(%3) <{{{w}}}> : ({_W_I8}) -> {_W_TYPE} '
            'loc("conv/weights")\n'
            f'    %5 = "npu.conv2d"(%2, %4) <{{{_CONV}}}> : ({_TYPE}, {_W_TYPE}) '
            f'-> {_TYPE} loc("conv")\n'
            f'    "func.return"(%5) : ({_TYPE}) -> () loc("r")\n'
        )
    )


_X = np.array([[[[0.3, 1.1]], [[0.7, -2.0]]]], np.float32)


def _run(function: Function) -> np.ndarray:
    return np.asarray(refexec.execute(function, [_X], samples=0)[0].value)


def test_the_pairs_are_found_by_their_producers_name() -> None:
    pairs = audit.activation_pairs(_quantized())
    assert [p.name for p in pairs] == ["act"]
    assert audit.producer_in(_float(), _quantized(), pairs[0]).name == "relu"


def test_everything_off_is_the_float_model() -> None:
    off = audit.variant(_quantized(), _float(), activations=set(), float_weights=None)
    assert not any(op.name in ("quantize", "dequantize") for op in off.operations)
    np.testing.assert_array_equal(_run(off), _run(_float()))


def test_everything_on_is_the_quantized_model() -> None:
    on = audit.variant(_quantized(), _float(), activations=None, float_weights=[])
    np.testing.assert_array_equal(_run(on), _run(_quantized()))
    assert not np.array_equal(_run(on), _run(_float()))


def test_activations_alone_and_weights_alone() -> None:
    float_out = _run(_float())
    acts = _run(
        audit.variant(_quantized(), _float(), activations=None, float_weights=None)
    )
    weights = _run(
        audit.variant(_quantized(), _float(), activations=set(), float_weights=[])
    )
    # relu(x) = [0.3, 1.1], [0.7, 0]; on the 0.5 grid [0.5, 1.0], [0.5, 0].
    relu = np.maximum(_X, 0).astype(np.float64)
    grid = np.rint(relu / 0.5) * 0.5
    w = np.array([[1.0, 0.5], [-0.25, 2.0]])
    np.testing.assert_allclose(acts[0, :, 0], w @ grid[0, :, 0], rtol=1e-12)
    w8 = np.array([[127, 64], [-16, 127]]) * np.array(
        [[np.float32(1 / 127)], [np.float32(2 / 127)]], np.float64
    )
    np.testing.assert_allclose(weights[0, :, 0], w8 @ relu[0, :, 0], rtol=1e-6)
    assert not np.allclose(acts, float_out) and not np.allclose(weights, float_out)


def test_a_per_channel_pair_uses_each_channels_scale() -> None:
    changed = audit.per_channel(
        _quantized(), "act", np.array([0.1, 0.25]), np.array([0, 0])
    )
    out = _run(audit.variant(changed, _float(), activations=None, float_weights=None))
    relu = np.maximum(_X, 0).astype(np.float64)
    grid = (
        np.rint(relu / np.array([0.1, 0.25])[None, :, None, None])
        * np.array([0.1, 0.25])[None, :, None, None]
    )
    w = np.array([[1.0, 0.5], [-0.25, 2.0]])
    np.testing.assert_allclose(out[0, :, 0], w @ grid[0, :, 0], rtol=1e-12)
    with pytest.raises(ValueError, match="2 channels"):
        audit.per_channel(_quantized(), "act", np.array([0.1]), np.array([0]))


def _signed(function: Function) -> Function:
    """`function` with its activation pair stored `i8` instead of `ui8`."""
    out = copy.copy(function)
    out.operations = []
    for op in function.operations:
        if op.name in ("quantize", "dequantize"):
            op = copy.copy(op)
            if op.result_type.element_type == "ui8":
                op.result_type = dataclasses.replace(op.result_type, element_type="i8")
        out.operations.append(op)
    return out


def test_per_channel_zero_points_fit_the_pairs_storage() -> None:
    """D-0098: the per channel counterfactual gave a pair stored `i8` the
    zero points of `ui8` (0 to 255), which the `i8` grid clips."""
    signed = _signed(_quantized())
    with pytest.raises(ValueError, match="i8"):
        audit.per_channel(signed, "act", np.array([0.1, 0.25]), np.array([200, 0]))
    low, high = np.array([-1.0, 0.0]), np.array([3.0, 5.0])
    scales, unsigned = audit.per_channel_minmax(low, high)
    same, signed_zeros = audit.per_channel_minmax(low, high, storage="i8")
    np.testing.assert_array_equal(scales, same)
    np.testing.assert_array_equal(signed_zeros, unsigned - 128)


def test_retune_changes_the_scale_only() -> None:
    changed = audit.retune(_quantized(), "act", 0.25, 0)
    pair = audit.activation_pairs(changed)[0]
    assert pair.quantize.attributes["scales"] == [0.25]
    assert pair.dequantize.attributes["scales"] == [0.25]
    assert (
        pair.quantize.result_type
        == audit.activation_pairs(_quantized())[0].quantize.result_type
    )


def test_the_float_counterpart_of_a_matmul_is_not_its_bias_add() -> None:
    """A Gemm imports as a matmul and the add of its bias under one name;
    the culprit record took the last op of that name, the add, and read its
    bias as the matmul's weights."""
    x, w, b, y = (
        "tensor<1x2xf32>",
        "tensor<2x3xf32>",
        "tensor<3xf32>",
        "tensor<1x3xf32>",
    )
    function = read_function(
        '"builtin.module"() ({\n'
        f'  "func.func"() <{{function_type = ({x}) -> {y}, sym_name = "main"}}> ({{\n'
        f'  ^bb0(%arg0: {x} loc("x")):\n'
        f'    %0 = "npu.constant"() <{{value = dense<1.0> : {w}}}> : () -> {w} '
        'loc("fc/w")\n'
        f'    %1 = "npu.matmul"(%arg0, %0) : ({x}, {w}) -> {y} loc("fc")\n'
        f'    %2 = "npu.constant"() <{{value = dense<0.5> : {b}}}> : () -> {b} '
        'loc("fc/b")\n'
        f'    %3 = "npu.add"(%1, %2) : ({y}, {b}) -> {y} loc("fc")\n'
        f'    "func.return"(%3) : ({y}) -> () loc("r")\n'
        '  }) : () -> () loc("f")\n'
        '}) : () -> () loc("m")\n'
    )
    matmul = next(op for op in function.operations if op.name == "matmul")
    assert audit.float_counterpart(function, matmul) is matmul


def test_per_channel_minmax_matches_the_per_tensor_rule() -> None:
    scales, zeros = audit.per_channel_minmax(
        np.array([0.0, -1.0]), np.array([2.55, 1.55])
    )
    assert scales[0] == pytest.approx(0.01)
    assert zeros[0] == 0
    p = methods.parameters(-1.0, 1.55, symmetric=False, nonnegative=False)
    assert (scales[1], zeros[1]) == (p.scale, p.zero_point)


def _spiked(zero_fraction: float) -> np.ndarray:
    """A ReLU6 like |x| histogram: a spike of zeros in bin 0, a falling body
    and a spike of saturated values in the last bin."""
    body = np.exp(-np.arange(2048) / 300.0) * 1000.0
    counts = np.floor(body).astype(np.int64)
    counts[-1] = 400
    counts[0] = int(zero_fraction / (1 - zero_fraction) * counts.sum())
    return counts


def test_trt_keeps_everything_of_a_flat_histogram() -> None:
    flat = np.full(2048, 100, dtype=np.int64)
    assert audit.trt_entropy(flat, 128) == 2048
    assert audit.nvidia_entropy(flat, unsigned=False) == 2048


def test_a_zero_spike_drives_the_published_search_to_clip() -> None:
    """The finding of the audit: with most of the mass at 0, TensorRT's
    search as published clips far below the maximum, and replacing the first
    bin's count (pytorch-quantization) keeps nearly the whole range."""
    counts = _spiked(0.6)
    clipped = audit.trt_entropy(counts, 128)
    kept = audit.nvidia_entropy(counts, unsigned=True)
    assert clipped < 1024 < kept
    project = methods.entropy_symmetric(methods.Histogram(0.0, 6.0, counts), 256)
    assert project < 3.0


def test_the_committed_entropy_thresholds_are_recomputed() -> None:
    """No device and no dataset: the audit's thresholds for `mobilenet_v2`
    from the committed calibration histograms, on the three ReLU6 outputs
    the audit names and the classifier's input."""
    target = REPO / "experiments" / "p7" / "audit" / "mobilenet_v2-entropy.json"
    if not target.is_file():
        pytest.skip("no entropy audit committed yet")
    committed = json.loads(target.read_text(encoding="utf-8"))
    calibration = REPO / "experiments" / "p7" / "calibration" / "mobilenet_v2.json"
    values = {
        v["key"]: v
        for v in json.loads(calibration.read_text(encoding="utf-8"))["values"]
    }
    rows = {r["key"]: r for r in committed["thresholds"]}
    for key in ("op:52", "op:64", "op:72", "op:202"):
        value, row = values[key], rows[key]
        counts = np.asarray(value["absolute_histogram"], dtype=np.int64)
        top = max(abs(value["min"]), abs(value["max"]))
        width = top / len(counts)
        levels = methods.symmetric_levels(value["min"] >= 0.0)
        assert row["project"] == value["parameters"]["entropy-symmetric"]["range"][1]
        assert row["trt_128_levels"] == pytest.approx(
            audit.trt_entropy(counts, 128) * width
        )
        assert row["nvidia_pytorch_quantization"] == pytest.approx(
            audit.nvidia_entropy(counts, value["min"] >= 0.0) * width
        )
        histogram = methods.Histogram(0.0, top, counts)
        assert methods.entropy_symmetric(histogram, levels) == pytest.approx(
            row["project"], rel=1e-6
        )


def test_kl_and_smooth() -> None:
    assert audit.kl(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == 0.0
    assert audit.kl(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == float("inf")
    smoothed = audit.smooth(np.array([2.0, 0.0, 2.0]))
    assert smoothed is not None and smoothed[1] == pytest.approx(0.0001)
    assert audit.smooth(np.zeros(3)) is None


def crosscheck_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "crosscheck", REPO / "scripts" / "crosscheck.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["crosscheck"] = module
    spec.loader.exec_module(module)
    return module


def test_the_committed_crosscheck_summary_is_recomputed() -> None:
    """No device and no dataset: the summary from the per image files."""
    target = REPO / "experiments" / "p7" / "crosscheck" / "summary.json"
    if not target.is_file():
        pytest.skip("no cross-check summary committed yet")
    module = crosscheck_script()
    text = json.dumps(module.summary_document(), indent=1, sort_keys=True) + "\n"
    assert text == target.read_text(encoding="utf-8")


def test_the_crosscheck_summary_sees_one_changed_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = crosscheck_script()
    folder = REPO / "experiments" / "p7" / "crosscheck"
    runs = sorted(folder.glob("*/*.json"))
    if not runs:
        pytest.skip("no cross-check runs committed yet")
    copy = tmp_path / "crosscheck"
    for run in runs:
        target = copy / run.parent.name / run.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(run.read_bytes())
    first = copy / runs[0].parent.name / runs[0].name
    document = json.loads(first.read_text(encoding="utf-8"))
    ranks = document["ranks"]
    document["ranks"] = ("5" if ranks[0] == "0" else "0") + ranks[1:]
    first.write_text(json.dumps(document), encoding="utf-8")
    original = module.summary_document()
    monkeypatch.setattr(module, "OUT", copy)
    assert module.summary_document() != original


def nncf_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "nncf_ptq", REPO / "scripts" / "nncf_ptq.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["nncf_ptq"] = module
    spec.loader.exec_module(module)
    return module


def test_the_nncf_bypass_keeps_a_depthwise_weight_quantizer(tmp_path: Path) -> None:
    """D-0096: NNCF writes a depthwise convolution's weights as Constant,
    Convert, Reshape, FakeQuantize; the bypass took that quantizer for an
    activation one and removed it too."""
    ov = pytest.importorskip("openvino")
    ops = pytest.importorskip("openvino.opset13")
    x = ops.parameter([1, 2, 4, 4], np.float32, name="x")
    lo, hi = ops.constant(np.float32(-1.0)), ops.constant(np.float32(1.0))
    act = ops.fake_quantize(x, lo, hi, lo, hi, 256)
    weights = ops.constant(np.ones((2, 1, 3, 3), np.float16))
    shaped = ops.reshape(
        ops.convert(weights, "f32"), ops.constant(np.array([2, 1, 1, 3, 3])), False
    )
    wlo = ops.constant(np.full((2, 1, 1, 1, 1), -1.0, np.float32))
    whi = ops.constant(np.full((2, 1, 1, 1, 1), 1.0, np.float32))
    wq = ops.fake_quantize(shaped, wlo, whi, wlo, whi, 255)
    y = ops.group_convolution(act, wq, [1, 1], [1, 1], [1, 1], [1, 1])
    xml = tmp_path / "model.xml"
    ov.save_model(ov.Model([y], [x], "dw"), str(xml), compress_to_fp16=False)
    module = nncf_script()
    model, removed = module.bypassed(ov.Core(), xml)
    assert removed == 1
    kinds = [op.get_type_name() for op in model.get_ordered_ops()]
    assert kinds.count("FakeQuantize") == 1
