# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The D-0080 guard's arithmetic (ADR 0050): that it passes a device that
applied every quantizer and goes red on one that dropped any.

The device is emulated here by the reference interpreter: an output that
applied every quantizer is the quantized module's exact output plus a small
noise, one that dropped quantizer `i` is the exact output of the module
without it. The guard on the real device is `scripts/int8_guard.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from conftest import find_tool
from npu_quant import calibration, guard
from onnx import TensorProto, helper, numpy_helper

# =============================================================================
# The attribution fit on hand made directions.
# =============================================================================


def synthetic(columns: int, rows: int = 400, seed: int = 0) -> guard.Attribution:
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(rows, columns))
    reference = rng.normal(size=rows)
    pairs = [guard.Quantizer(f"%q{i}", f"%d{i}", f"q{i}") for i in range(columns)]
    return guard.Attribution(
        pairs, reference, directions, reference + directions.sum(axis=1)
    )


def test_a_device_that_applied_every_quantizer_passes() -> None:
    refs = synthetic(3)
    noise = np.random.default_rng(1).normal(scale=0.01, size=refs.reference.shape)
    result = guard.attribute(refs, refs.reference + noise)
    assert result["passed"]
    assert result["dropped"] == [] and result["unobservable"] == []
    assert result["max_abs_c"] < 0.01


def test_a_device_that_dropped_one_quantizer_fails_on_it() -> None:
    refs = synthetic(3)
    device = refs.reference + refs.directions[:, 1]
    result = guard.attribute(refs, device)
    assert not result["passed"]
    assert result["dropped"] == ["q1"]
    assert abs(result["rows"][1]["c"] - 1.0) < 1e-9


def test_a_device_that_dropped_every_quantizer_fails() -> None:
    refs = synthetic(4)
    result = guard.attribute(refs, refs.all_removed)
    assert not result["passed"]
    assert result["dropped"] == ["q0", "q1", "q2", "q3"]
    assert result["distance_to_all_removed"] < 1e-9


def test_a_quantizer_the_outputs_cannot_show_fails() -> None:
    refs = synthetic(2)
    refs.directions[:, 1] = 0.0  # removing it changes nothing visible
    result = guard.attribute(refs, refs.reference)
    assert not result["passed"]
    assert result["unobservable"] == ["q0", "q1"]  # rank deficient: no std at all


def test_a_noisy_fit_is_unobservable_not_applied() -> None:
    # Tiny directions under a large residual: c near 0 but its standard
    # error is far above the bound, so the check refuses to call it applied.
    refs = synthetic(2)
    refs.directions *= 1e-3
    noise = np.random.default_rng(2).normal(size=refs.reference.shape)
    result = guard.attribute(refs, refs.reference + noise)
    assert not result["passed"]
    assert result["unobservable"] == ["q0", "q1"]


# =============================================================================
# The profile check.
# =============================================================================


class Op:
    def __init__(self, name: str, location: str) -> None:
        self.name, self.location = name, location


def profile(monkeypatch: pytest.MonkeyPatch, layers: list[dict[str, Any]]) -> Any:
    ops = [Op("conv2d", "conv1"), Op("conv2d", "conv2"), Op("matmul", "fc")]
    monkeypatch.setattr(guard, "quantized_ops", lambda function: ops)
    return guard.profile_check(None, layers)  # type: ignore[arg-type]


def layer(name: str, layer_type: str, exec_type: str = "DPU") -> dict[str, Any]:
    return {"name": name, "layer_type": layer_type, "exec_type": exec_type}


def test_every_quantized_op_found_by_name_on_the_dpu_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = profile(
        monkeypatch,
        [
            layer("conv1", "Convolution"),
            layer("conv2", "Convolution"),
            layer("fc", "MatMul"),
            layer("conv1/quantize", "FakeQuantize", "Shave"),
        ],
    )
    assert result["passed"] and result["present_on_dpu"] == 3
    assert {r["matched_by"] for r in result["rows"]} == {"name"}
    assert all(r["precision"] is None for r in result["rows"])
    assert result["fake_quantize_layers"] == [
        {"name": "conv1/quantize", "exec_type": "Shave"}
    ]


def test_a_renamed_fused_layer_is_matched_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = profile(
        monkeypatch,
        [
            layer("conv1", "Convolution"),
            layer("Multiply_17639", "Convolution"),
            layer("fc", "MatMul"),
        ],
    )
    assert result["passed"]
    row = result["rows"][1]
    assert (row["layer"], row["matched_by"]) == (
        "Multiply_17639",
        "a renamed contraction layer",
    )


def test_a_missing_layer_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    result = profile(
        monkeypatch,
        [layer("conv1", "Convolution"), layer("fc", "MatMul"), layer("x", "Add")],
    )
    assert not result["passed"]
    assert result["missing"] == ["conv2"]


def test_a_layer_off_the_dpu_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    result = profile(
        monkeypatch,
        [
            layer("conv1", "Convolution"),
            layer("conv2", "Convolution", "Shave"),
            layer("fc", "MatMul"),
        ],
    )
    assert not result["passed"]
    assert result["not_a_dpu_contraction"] == ["conv2"]


# =============================================================================
# The whole guard on a quantized module, with an emulated device.
# =============================================================================


def two_layer_model() -> onnx.ModelProto:
    """conv, relu, conv, relu, flatten, gemm: three activation quantizers
    (the input, each ReLU's output) and three quantized ops."""
    rng = np.random.default_rng(11)

    def tensor(name: str, *shape: int) -> onnx.TensorProto:
        return numpy_helper.from_array(
            rng.normal(scale=0.5, size=shape).astype(np.float32), name
        )

    nodes = [
        helper.make_node(
            "Conv", ["x", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node(
            "Conv", ["r1", "w2", "b2"], ["c2"], name="conv2", pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["c2"], ["r2"], name="relu2"),
        helper.make_node("Flatten", ["r2"], ["f"], name="flatten"),
        helper.make_node("Gemm", ["f", "fc"], ["y"], name="fc", transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "two_layer",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6])],
        [
            tensor("w1", 4, 2, 3, 3),
            tensor("b1", 4),
            tensor("w2", 4, 4, 3, 3),
            tensor("b2", 4),
            tensor("fc", 6, 64),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 11
    return model


@pytest.fixture(scope="module")
def quantized(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from npu_compile.pipeline import Quantization, quantize
    from npu_frontend import import_model
    from npu_frontend.mlir_reader import read_function
    from npu_frontend.verify import verify

    mp = pytest.MonkeyPatch()
    mp.setenv("NPU_OPT", str(find_tool("npu-opt")))
    tmp = tmp_path_factory.mktemp("guard")
    imported = import_model(two_layer_model())
    function = read_function(imported.generic)
    rng = np.random.default_rng(5)
    feeds = [rng.normal(size=(1, 2, 4, 4)).astype(np.float32) for _ in range(8)]
    stats = calibration.collect(function, lambda: ([x] for x in feeds))
    path = Path(tmp) / "two_layer.json"
    calibration.write(
        path, calibration.document("two_layer", function, imported.generic, stats, {})
    )

    def build(activations: bool) -> Any:
        text = quantize(
            imported.text, Quantization(path, "minmax-symmetric", activations)
        )
        return read_function(verify(text).generic)

    stress = [[x * guard.STRESS_GAIN] for x in feeds]
    yield build(True), build(False), stress
    mp.undo()


def test_the_module_has_its_quantizers_and_quantized_ops(quantized: Any) -> None:
    function, doctored, _ = quantized
    assert len(guard.activation_quantizers(function)) == 3
    assert [op.location for op in guard.quantized_ops(function)] == [
        "conv1",
        "conv2",
        "fc",
    ]
    assert guard.activation_quantizers(doctored) == []
    assert len(guard.quantized_ops(doctored)) == 3


def test_without_removes_exactly_the_named_quantizers(quantized: Any) -> None:
    function, _, _ = quantized
    pairs = guard.activation_quantizers(function)
    reduced = guard.without(function, pairs[1:2])
    assert guard.activation_quantizers(reduced) == [pairs[0], pairs[2]]
    assert len(reduced.operations) == len(function.operations) - 2


def test_the_guard_passes_an_applied_device_and_fails_a_doctored_one(
    quantized: Any,
) -> None:
    function, doctored, stress = quantized
    refs = guard.attribution_references(function, stress)
    scale = float(np.max(np.abs(refs.reference)))
    noise = np.random.default_rng(3).normal(
        scale=1e-3 * scale, size=refs.reference.shape
    )
    applied = guard.attribute(refs, refs.reference + noise)
    assert applied["passed"], applied

    # The doctored module (weights quantized, no activation quantizer) run
    # exactly: what a device that dropped every quantizer computes.
    dropped_all = guard.exact_outputs(doctored, stress)
    result = guard.attribute(refs, dropped_all)
    assert not result["passed"]

    # One dropped quantizer is named.
    pairs = guard.activation_quantizers(function)
    one = guard.exact_outputs(guard.without(function, pairs[1:2]), stress)
    result = guard.attribute(refs, one)
    assert not result["passed"]
    assert result["dropped"] == [pairs[1].location]


def test_the_bound_check_passes_the_exact_reference(quantized: Any) -> None:
    function, _, stress = quantized
    feeds = [[x / guard.STRESS_GAIN for x in feed] for feed in stress]
    from npu_frontend import refexec

    device = [
        [r.value for r in refexec.execute(function, feed, samples=0)] for feed in feeds
    ]
    assert guard.bound_check(function, feeds, device)["passed"]


# =============================================================================
# Checks 2 and 3: the differential and the planted quantizer.
# =============================================================================


def test_the_differential_passes_quantizers_whose_removal_shows() -> None:
    rng = np.random.default_rng(4)
    refs = [rng.normal(size=50) for _ in range(3)]
    device = [r * 0.95 + rng.normal(scale=0.05, size=50) for r in refs]
    result = guard.differential_check(["a", "b", "c"], refs, device)
    assert result["passed"] and result["device_inert"] == []
    assert 0.8 < result["min_ratio"] <= result["max_ratio"] < 1.1


def test_the_differential_names_a_quantizer_inert_on_the_device() -> None:
    rng = np.random.default_rng(5)
    refs = [rng.normal(size=50) for _ in range(3)]
    device = [refs[0], np.zeros(50), refs[2]]  # b's removal changes nothing
    result = guard.differential_check(["a", "b", "c"], refs, device)
    assert not result["passed"] and result["device_inert"] == ["b"]
    # D-0100: the verdict says what the check shows, not "dropped".
    verdicts = [r["verdict"] for r in result["rows"]]
    assert verdicts == [
        guard.VERDICT_APPLIED,
        guard.VERDICT_DEVICE_INERT,
        guard.VERDICT_APPLIED,
    ]
    assert "dropped" not in result


def test_device_inert_reads_reports_from_before_d0100() -> None:
    assert guard.device_inert({"dropped": ["x"]}) == ["x"]
    assert guard.device_inert({"device_inert": ["y"]}) == ["y"]
    assert guard.device_inert({}) == []


def test_the_differential_reports_the_direction_without_gating_on_it() -> None:
    # A deep network's rounding noise: the device's change has the size of
    # the reference's and another realisation (module docstring).
    rng = np.random.default_rng(6)
    ref = rng.normal(size=500)
    result = guard.differential_check(["a"], [ref], [rng.normal(size=500)])
    assert result["passed"] and abs(result["rows"][0]["cos"]) < 0.2
    half = guard.differential_check(["a"], [ref], [0.4 * ref])
    assert not half["passed"] and half["device_inert"] == ["a"]


def test_an_inert_quantizer_is_listed_not_failed() -> None:
    rng = np.random.default_rng(7)
    live = rng.normal(size=20)
    result = guard.differential_check(
        ["dead", "live"], [np.zeros(20), live], [np.zeros(20), live]
    )
    assert result["passed"] and result["inert"] == ["dead"]
    only_dead = guard.differential_check(["dead"], [np.zeros(20)], [np.zeros(20)])
    assert not only_dead["passed"]  # nothing shown at all


def test_the_planted_check_is_red_only_on_a_dropped_quantizer() -> None:
    rng = np.random.default_rng(8)
    ref = rng.normal(size=30)
    assert guard.planted_check(ref, np.zeros(30))["failed_as_required"]
    assert not guard.planted_check(ref, ref)["failed_as_required"]


def test_the_presence_check_sees_a_pair_that_shows_on_one_input() -> None:
    # D-0100: the pair's effect is sparse; it shows on one input of many.
    rng = np.random.default_rng(9)
    base = [rng.normal(size=10) for _ in range(6)]
    without = [b.copy() for b in base]
    without[4][3] += 2.0**-10
    result = guard.presence_check([str(k) for k in range(6)], base, without)
    assert result["differ_on"] == 1 and result["verdict"] == guard.VERDICT_IN_BLOB


def test_the_presence_check_goes_red_on_two_equal_blobs() -> None:
    # The red proof: a pair absent from the blob gives equal outputs.
    rng = np.random.default_rng(10)
    base = [rng.normal(size=10) for _ in range(6)]
    result = guard.presence_check(
        [str(k) for k in range(6)], base, [b.copy() for b in base]
    )
    assert result["differ_on"] == 0
    assert result["verdict"] == guard.VERDICT_NOT_DISTINGUISHED


def test_the_presence_inputs_are_the_gains_then_the_noise() -> None:
    regular = [[np.ones((1, 3), np.float32)], [np.full((1, 3), 2.0, np.float32)]]
    labels, inputs = guard.presence_inputs(regular)
    assert len(inputs) == 2 * len(guard.PRESENCE_GAINS) + guard.PRESENCE_NOISE_SEEDS
    assert labels[0] == "input 0 times 0.25" and labels[-1] == "noise seed 7"
    np.testing.assert_array_equal(inputs[1][0], np.full((1, 3), 0.5, np.float32))
    assert all(x[0].dtype == np.float32 for x in inputs)


MODULE = """module {
  func.func @main(%arg0: tensor<1x4xf32> loc("x")) -> tensor<1x4xf32> {
    %0 = npu.quantize %arg0 {scales = array<f32: 0.1>, zero_points = array<i64: 0>} : tensor<1x4xf32> to tensor<1x4xi8> loc(#loc1)
    %1 = npu.dequantize %0 {scales = array<f32: 0.1>, zero_points = array<i64: 0>} : tensor<1x4xi8> to tensor<1x4xf32> loc(#loc2)
    %2 = npu.relu %1 : (tensor<1x4xf32>) -> tensor<1x4xf32> loc(#loc3)
    return %2 : tensor<1x4xf32> loc(#loc4)
  } loc(#loc)
} loc(#loc)
#loc = loc(unknown)
#loc1 = loc("input0/quantize")
#loc2 = loc("input0/dequantize")
#loc3 = loc("r")
#loc4 = loc("ret")
"""


def test_remove_pair_rewires_the_uses_to_the_quantize_input() -> None:
    text = guard.remove_pair(MODULE, "input0/dequantize")
    assert "npu.quantize" not in text and "npu.dequantize" not in text
    assert "%2 = npu.relu %arg0 " in text
    with pytest.raises(guard.GuardError, match="no quantizer"):
        guard.remove_pair(MODULE, "other/dequantize")
    with pytest.raises(guard.GuardError, match="not a dequantize"):
        guard.remove_pair(MODULE, "input0/quantize")


#: A pair as a QDQ ONNX model imports it (the mb_qdq members): the two
#: nodes' own names, no `/quantize` and `/dequantize` suffix.
IMPORTED_MODULE = MODULE.replace('"input0/quantize"', '"quantize_x"').replace(
    '"input0/dequantize"', '"dequantize_x"'
)


def test_remove_pair_finds_an_imported_pair_from_its_dequantize() -> None:
    text = guard.remove_pair(IMPORTED_MODULE, "dequantize_x")
    assert "npu.quantize" not in text and "npu.dequantize" not in text
    assert "%2 = npu.relu %arg0 " in text
    with pytest.raises(guard.GuardError, match="no location"):
        guard.remove_pair(IMPORTED_MODULE, "dequantize_y")
    with pytest.raises(guard.GuardError, match="not a dequantize"):
        guard.remove_pair(IMPORTED_MODULE, "quantize_x")
    # The pass's naming takes the existing path, unchanged.
    existing = guard.remove_pair(MODULE, "input0/dequantize")
    renamed = existing.replace('"input0/quantize"', '"quantize_x"')
    assert renamed.replace('"input0/dequantize"', '"dequantize_x"') == text


def test_plant_adds_a_pair_on_the_result() -> None:
    text = guard.plant(MODULE, 0.25)
    assert "%planted_q = npu.quantize %2 {scales = array<f32: 0.25>" in text
    assert "return %planted_d : tensor<1x4xf32>" in text
    assert text.count("npu.quantize") == 2


def test_the_text_edits_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    from npu_frontend.mlir_reader import read_function
    from npu_frontend.verify import verify

    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    removed = read_function(
        verify(guard.remove_pair(MODULE, "input0/dequantize")).generic
    )
    assert guard.activation_quantizers(removed) == []
    planted = read_function(verify(guard.plant(MODULE, 0.5)).generic)
    assert [q.location for q in guard.activation_quantizers(planted)] == [
        "input0/dequantize",
        "planted/dequantize",
    ]
