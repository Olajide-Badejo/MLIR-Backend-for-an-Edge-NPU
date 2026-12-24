# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model (npu_cost; ADR 0045 and 0046), without a device.

The inventory's mapping rules on small hand made IRs; the constants file's
labels (law 4) and the trace of every calibrated constant to committed sweep
results, none of them a suite member; the model's arithmetic; and the
committed calibration and validation reports, recomputed here from the
committed inventories, results and constants. Each check is shown able to
fail.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
from npu_bench import results
from npu_cost import calibrate, data, inventory, model, validate

REPO = Path(__file__).resolve().parents[2]
P6 = REPO / "experiments" / "p6"
SWEEP_INVENTORY = P6 / "inventory" / "sweep.json"
SUITE_INVENTORY = P6 / "inventory" / "suite.json"
CALIBRATION = P6 / "calibration.json"
VALIDATION = P6 / "validation_error.json"


# =============================================================================
# Small IRs.
# =============================================================================


def _port(pid: int, dims: tuple[int, ...], precision: str) -> str:
    inner = "".join(f"<dim>{d}</dim>" for d in dims)
    return f'<port id="{pid}" precision="{precision}">{inner}</port>'


class IR:
    """A hand made OpenVINO IR: layers with ports, and edges between them."""

    def __init__(self) -> None:
        self.layers: list[str] = []
        self.edges: list[str] = []
        self.ports: dict[str, tuple[int, int]] = {}  # name: (inputs, outputs)
        self.ids: dict[str, int] = {}

    def add(
        self,
        name: str,
        kind: str,
        inputs: list[tuple[str, tuple[int, ...]]],
        out: tuple[int, ...] | None,
        *,
        precision: str = "FP16",
        data: dict[str, str] | None = None,
    ) -> str:
        lid = len(self.layers)
        self.ids[name] = lid
        ins = "".join(_port(i, dims, "FP16") for i, (_, dims) in enumerate(inputs))
        outs = _port(len(inputs), out, precision) if out is not None else ""
        attrs = " ".join(f'{k}="{v}"' for k, v in (data or {}).items())
        self.layers.append(
            f'<layer id="{lid}" name="{name}" type="{kind}" version="opset1">'
            + (f"<data {attrs}/>" if attrs else "")
            + (f"<input>{ins}</input>" if inputs else "")
            + (f"<output>{outs}</output>" if out is not None else "")
            + "</layer>"
        )
        self.ports[name] = (len(inputs), 1 if out is not None else 0)
        for i, (src, _) in enumerate(inputs):
            if src:
                self.edges.append(
                    f'<edge from-layer="{self.ids[src]}" '
                    f'from-port="{self.ports[src][0]}" '
                    f'to-layer="{lid}" to-port="{i}"/>'
                )
        return name

    def text(self) -> str:
        return (
            '<?xml version="1.0"?><net name="t" version="11"><layers>'
            + "".join(self.layers)
            + "</layers><edges>"
            + "".join(self.edges)
            + "</edges></net>"
        )


def _conv_relu() -> inventory.Graph:
    """input -> Convolution (+ bias Add) -> Relu -> output."""
    ir = IR()
    ir.add("x", "Parameter", [], (1, 16, 8, 8))
    ir.add("w", "Const", [], (32, 16, 3, 3))
    ir.add(
        "conv", "Convolution", [("x", (1, 16, 8, 8)), ("w", (32, 16, 3, 3))],
        (1, 32, 8, 8), data={"strides": "1,1"},
    )  # fmt: skip
    ir.add("b", "Const", [], (1, 32, 1, 1))
    ir.add(
        "bias", "Add", [("conv", (1, 32, 8, 8)), ("b", (1, 32, 1, 1))], (1, 32, 8, 8)
    )
    ir.add("relu", "Relu", [("bias", (1, 32, 8, 8))], (1, 32, 8, 8))
    ir.add("out", "Result", [("relu", (1, 32, 8, 8))], None)
    return inventory.parse_ir(ir.text())


def _layer(name: str, layer_type: str, exec_type: str = "DPU") -> dict[str, str]:
    return {"name": name, "layer_type": layer_type, "exec_type": exec_type}


# =============================================================================
# The inventory.
# =============================================================================


def test_a_layer_named_after_a_node_is_that_node_and_absorbs_its_fusions() -> None:
    graph = _conv_relu()
    (record,) = inventory.map_profile(graph, [_layer("conv", "Convolution")])
    assert record.mapping == "source" and record.node == "conv"
    assert record.fused == ["bias", "relu"]
    f = record.features
    assert f is not None
    assert f["macs"] == 32 * 8 * 8 * 16 * 3 * 3
    assert f["weight_bytes"] == 32 * 16 * 3 * 3 * 2
    assert (f["kh"], f["kw"], f["cin"], f["cout"]) == (3, 3, 16, 32)
    # The input is a graph input, the output (through the fused Relu) a
    # graph output: both held in NCHW.
    assert [(t["role"], t["boundary"]) for t in f["tensors"]] == [
        ("in", True),
        ("out", True),
    ]


def test_a_renamed_layer_is_paired_by_type_and_a_compiler_layer_is_kept() -> None:
    graph = _conv_relu()
    profile = [
        _layer("Multiply_87388", "Convolution"),
        _layer("Copy_12", "Copy", "DMA"),
    ]
    renamed, inserted = inventory.map_profile(graph, profile)
    assert (renamed.mapping, renamed.node) == ("renamed", "conv")
    assert renamed.features is not None and renamed.features["kind"] == "Convolution"
    # A layer with no IR node is reported as its own class, never dropped.
    assert (inserted.mapping, inserted.node, inserted.features) == (
        "compiler",
        None,
        None,
    )


def test_every_profiled_layer_is_inventoried_and_the_check_goes_red() -> None:
    graph = _conv_relu()
    profile = [_layer("conv", "Convolution"), _layer("Copy_12", "Copy", "DMA")]
    records = inventory.map_profile(graph, profile)
    assert [r.name for r in records] == [p["name"] for p in profile]
    assert _dropped(records, profile) == []
    assert _dropped(records[:1], profile) == ["Copy_12"]


def _dropped(records: list[Any], profile: list[dict[str, Any]]) -> list[str]:
    kept = {r["name"] if isinstance(r, dict) else r.name for r in records}
    return [p["name"] for p in profile if p["name"] not in kept]


def test_a_dequantized_weight_is_a_weight_not_an_activation() -> None:
    # Found on the sweep: an INT8 MatMul's weight, a Const through Convert
    # and Multiply, was counted as an 8 MB activation input.
    ir = IR()
    ir.add("x", "Parameter", [], (1, 64))
    for i in range(4):
        ir.add(f"r{i}", "Const", [], (1,))
    ir.add(
        "fq", "FakeQuantize",
        [("x", (1, 64))] + [(f"r{i}", (1,)) for i in range(4)], (1, 64),
        data={"levels": "256"},
    )  # fmt: skip
    ir.add("wq", "Const", [], (64, 32), precision="I8")
    ir.add("wc", "Convert", [("wq", (64, 32))], (64, 32))
    ir.add("s", "Const", [], (1, 32))
    ir.add("w", "Multiply", [("wc", (64, 32)), ("s", (1, 32))], (64, 32))
    ir.add("mm", "MatMul", [("fq", (1, 64)), ("w", (64, 32))], (1, 32))
    ir.add("out", "Result", [("mm", (1, 32))], None)
    graph = inventory.parse_ir(ir.text())
    f = inventory.features(graph, graph.by_name["mm"])
    assert f["precision"] == "int8"
    assert f["weight_bytes"] == 64 * 32
    assert [t["role"] for t in f["tensors"]] == ["in", "out"]
    assert f["in_bytes"] == 64 * 2
    # A Multiply of two activations is not a weight.
    ir2 = IR()
    ir2.add("a", "Parameter", [], (64, 32))
    ir2.add("c", "Convert", [("a", (64, 32))], (64, 32))
    ir2.add("b", "Parameter", [], (64, 32))
    ir2.add("m", "Multiply", [("c", (64, 32)), ("b", (64, 32))], (64, 32))
    ir2.add("y", "Parameter", [], (1, 64))
    ir2.add("mm", "MatMul", [("y", (1, 64)), ("m", (64, 32))], (1, 32))
    g2 = inventory.parse_ir(ir2.text())
    f2 = inventory.features(g2, g2.by_name["mm"])
    assert f2["weight_bytes"] == 0 and len(f2["tensors"]) == 3


def test_the_fusion_rules_predict_the_layers() -> None:
    # SiLU (x * sigmoid(x)) joins the convolution; a squeeze and excitation
    # scale (x * sigmoid(y)) is its own layer; a same shape Multiply of two
    # activations is predicted on the SHAVE (inferred.multiply_on_shave).
    ir = IR()
    ir.add("x", "Parameter", [], (1, 16, 8, 8))
    ir.add("w", "Const", [], (16, 16, 1, 1))
    ir.add("conv", "Convolution", [("x", (1, 16, 8, 8)), ("w", (16, 16, 1, 1))],
           (1, 16, 8, 8), data={"strides": "1,1"})  # fmt: skip
    ir.add("sig", "Sigmoid", [("conv", (1, 16, 8, 8))], (1, 16, 8, 8))
    ir.add("silu", "Multiply", [("conv", (1, 16, 8, 8)), ("sig", (1, 16, 8, 8))],
           (1, 16, 8, 8))  # fmt: skip
    ir.add("y", "Parameter", [], (1, 16, 1, 1))
    ir.add("gate", "Sigmoid", [("y", (1, 16, 1, 1))], (1, 16, 1, 1))
    ir.add("se", "Multiply", [("silu", (1, 16, 8, 8)), ("gate", (1, 16, 1, 1))],
           (1, 16, 8, 8))  # fmt: skip
    ir.add("z", "Parameter", [], (1, 16, 8, 8))
    ir.add("prod", "Multiply", [("se", (1, 16, 8, 8)), ("z", (1, 16, 8, 8))],
           (1, 16, 8, 8))  # fmt: skip
    ir.add("out", "Result", [("prod", (1, 16, 8, 8))], None)
    graph = inventory.parse_ir(ir.text())
    layers = {r.name: r for r in inventory.predict_layers(graph)}
    assert "silu" not in layers and "sig" in layers["conv"].fused
    assert layers["se"].exec_type == "DPU"
    assert layers["prod"].exec_type == "Shave"
    assert layers["conv"].layer_type == "Convolution"


def test_compare_counts_what_the_prediction_misses() -> None:
    graph = _conv_relu()
    measured = inventory.map_profile(
        graph, [_layer("conv", "Convolution"), _layer("Copy_1", "Copy", "DMA")]
    )
    result = inventory.compare(inventory.predict_layers(graph), measured)
    assert result["matched"] == 1 and result["compiler_layers"] == ["Copy_1"]
    assert result["exact"] is False


@pytest.mark.parametrize("path", [SWEEP_INVENTORY, SUITE_INVENTORY])
def test_the_committed_inventories_keep_every_layer(path: Path) -> None:
    document = data.load_inventory(path)
    assert document["schema"] == data.INVENTORY_SCHEMA
    for name, entry in document["models"].items():
        layers = data.records(entry["layers"])
        assert layers, name
        for record in layers:
            assert record.mapping in inventory.MAPPINGS, (name, record.name)
            # A layer mapped to an IR node has the features the model reads.
            assert (record.node is None) == (record.features is None), record.name


# =============================================================================
# The constants (law 4).
# =============================================================================


def _constants_document() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(model.CONSTANTS_PATH.read_text("utf-8"))
    return document


def test_the_committed_constants_are_all_labelled() -> None:
    document = _constants_document()
    model.validate_constants(document)
    table = document["constants"]
    # DEVICE_GOPS is an assumption, never a calibrated fact.
    for name in ("peak_gops_fp16", "peak_gops_int8"):
        assert table[name]["status"] == "assumption"
        assert table[name]["source"] == "driver property"
    statuses = {entry["status"] for entry in table.values()}
    assert statuses == set(model.STATUSES)


@pytest.mark.parametrize(
    "breakage",
    [
        lambda t: t["conv.t0_us"].pop("status"),
        lambda t: t["conv.t0_us"].pop("unit"),
        lambda t: t["peak_gops_fp16"].pop("source"),
        lambda t: t["peak_gops_fp16"].update(source="a hunch"),
        lambda t: t["conv.t0_us"]["fit"].update(result_files=[]),
        lambda t: t["conv.t0_us"].update(status="measured"),
        lambda t: t["conv.t0_us"].update(value="fast"),
        lambda t: t["conv.t0_us"].update(value=math.inf),
        lambda t: next(e for e in t.values() if e["status"] == "inferred").pop(
            "evidence"
        ),
    ],
)
def test_an_unlabelled_constant_is_refused(breakage: Any) -> None:
    document = _constants_document()
    breakage(document["constants"])
    with pytest.raises(model.ConstantsError):
        model.validate_constants(document)


def _fit_files(document: dict[str, Any]) -> set[Path]:
    files: set[Path] = set()
    for entry in document["constants"].values():
        if entry["status"] == "calibrated":
            for pattern in entry["fit"]["result_files"]:
                files.update(REPO.glob(pattern))
        if entry["status"] == "inferred":
            for pattern in entry["evidence"]["result_files"]:
                files.update(REPO.glob(pattern))
    return files


def _suite_members_among(files: set[Path]) -> list[str]:
    """Fit files that are not sweep results: a suite member, or anything
    without a ``manifest.sweep_model`` (law 4: never fit on the suite)."""
    bad = []
    for path in sorted(files):
        if not results.is_result(path):
            bad.append(path.name)
            continue
        document = results.load_result(path)
        if "sweep_model" not in document["manifest"] or not document["cell"][
            "member"
        ].startswith("sw_"):
            bad.append(path.name)
    return bad


def test_every_calibrated_constant_traces_to_sweep_results_only() -> None:
    document = _constants_document()
    files = _fit_files(document)
    assert len(files) >= 2 * 152
    assert _suite_members_among(files) == []
    # And the check goes red on a fit that read the suite.
    doctored = copy.deepcopy(document)
    doctored["constants"]["conv.t0_us"]["fit"]["result_files"] = [
        "experiments/p5/variance-steady/*.json"
    ]
    assert _suite_members_among(_fit_files(doctored))


# =============================================================================
# The model's arithmetic.
# =============================================================================


def _toy_constants() -> model.Constants:
    values = {
        "peak_gops_fp16": 6.0,
        "peak_gops_int8": 12.0,
        "tiles": 3,
        "cmx_bytes": 1000.0,
        "dpu.channel_grain": 16,
        "roofline.smooth_power": 1.0,
        "conv.t0_us": 2.0,
        "conv.efficiency": 0.5,
        "conv.out_rate": 1000.0,
        "conv.weight_rate": 2000.0,
        "dma.spatial.t0_us": 1.0,
        "dma.spatial.bytes_per_us": 100.0,
        "dma.spatial.us_per_row": 0.5,
        "dma.spatial.spill_us_per_byte": 0.01,
        "dma.convert.t0_us": 3.0,
        "dma.convert.bytes_per_us": 50.0,
        "dma.convert.us_per_row": 0.0,
        "dma.weight_bytes_per_us": 10.0,
        "wall.inference_us": 20.0,
        "wall.layer_us": 1.0,
        "wall.dpu_parallel": 2.0,
        "wall.shave_parallel": 4.0,
        "wall.dma_parallel": 3.0,
    }
    return model.Constants({"constants": {k: {"value": v} for k, v in values.items()}})


def _toy_conv() -> dict[str, Any]:
    return {
        "kind": "Convolution", "cin": 3, "cout": 20, "groups": 1, "ho": 2, "wo": 2,
        "kh": 1, "kw": 1, "macs": 240, "weight_bytes": 120, "precision": "fp16",
        "tensors": [
            {"role": "in", "dims": [1, 3, 2, 2], "bytes": 24, "boundary": True},
            {"role": "out", "dims": [1, 20, 2, 2], "bytes": 160, "boundary": False},
        ],
    }  # fmt: skip


def test_the_arithmetic_of_a_layer() -> None:
    c = _toy_constants()
    f = _toy_conv()
    # Padded to the grain: 16 * 32 * 2 * 2 multiply accumulates, at a tile's
    # peak (6 GOPS / 2 / 3 tiles = 1000 per us) times 0.5.
    assert model.padded_macs(f, 16) == 16 * 32 * 4
    assert model.peak_macs_per_us_per_tile(c, "fp16") == pytest.approx(1000.0)
    macs_term = 16 * 32 * 4 / 500.0
    out_term = 80 / 1000.0
    weight_term = 120 / 2000.0
    busy = model.compute_busy("conv", f, c)
    assert busy == pytest.approx(2.0 + macs_term + out_term + weight_term)
    # DMA: rows are N*C*H of the NCHW graph input, N*H of the internal
    # output, plus one per output channel of the weights.
    assert model.dma_terms(f) == (184.0, 3 * 2 + 2 + 20, 120.0)
    dma = model.dma_busy("conv", f, c)
    assert dma == pytest.approx(1.0 + 184 / 100 + 28 * 0.5 + 120 / 10 + 0.0)
    p = model.predict_layer("conv", "Convolution", "DPU", f, c)
    assert p.cls == "conv"
    assert p.wall_us == pytest.approx(max(busy / 2.0, dma / 3.0) + 1.0)
    total, layers = model.predict_model(
        [("conv", "Convolution", "DPU", f), ("cv", "Convert", "DMA", {})], c
    )
    assert layers[1].wall_us == pytest.approx(3.0 / 3.0 + 1.0)
    assert total == pytest.approx(20.0 + p.wall_us + layers[1].wall_us)


def test_the_spill_and_the_smooth_maximum() -> None:
    c = _toy_constants()
    f = _toy_conv()
    f["tensors"][1]["bytes"] = 1500
    assert model.spill_bytes(f, c["cmx_bytes"]) == 1524 - 1000
    assert model.smooth_max([3.0, 4.0], 2.0) == pytest.approx(5.0)
    assert model.smooth_max([3.0, 4.0], 64.0) == pytest.approx(4.0, rel=1e-3)
    assert model.smooth_max([0.0, -1.0], 2.0) == 0.0


def test_a_class_without_constants_falls_back_and_says_so() -> None:
    c = _toy_constants()
    assert model.resolve("conv_int8", c) == "conv"
    assert model.layer_class("Convolution", "DPU", {"precision": "int8"}) == (
        "conv_int8"
    )
    assert model.layer_class("Add", "DPU", {}) == "eltwise_const"
    assert model.layer_class("Add", "DPU", {"broadcast": True}) == ("eltwise_broadcast")
    assert model.layer_class("Convert", "DMA", {}) == "convert"
    assert model.layer_class("Gather", "Shave", {}) == "shave_other"


# =============================================================================
# The committed reports, recomputed.
# =============================================================================


def _validation_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    report = json.loads(VALIDATION.read_text(encoding="utf-8"))
    paths = sorted(
        {REPO / f for m in report["members"].values() for f in m["result_files"]}
    )
    return report, data.measured_models(paths, REPO)


def test_the_committed_validation_error_is_recomputed() -> None:
    report, measured = _validation_inputs()
    inv = data.load_inventory(SUITE_INVENTORY)
    constants = model.load_constants()
    again = validate.validate(
        inv, measured, constants, prediction=report["prediction_id"]
    )
    assert results.dumps(again) + "\n" == VALIDATION.read_text(encoding="utf-8")
    assert len(report["members"]) == 38
    # Every profiled layer is in the report: SHAVE and DMA layers too.
    for name, m in measured.items():
        assert len(report["layers"][name]) == len(m.layers), name
    units = {row["type"].split("/")[1] for v in report["layers"].values() for row in v}
    assert units == {"DPU", "Shave", "DMA"}
    # The check goes red when a constant moves.
    document = copy.deepcopy(constants.document)
    document["constants"]["conv.efficiency"]["value"] *= 1.01
    moved = validate.validate(
        inv, measured, model.Constants(document), prediction=report["prediction_id"]
    )
    assert results.dumps(moved) + "\n" != VALIDATION.read_text(encoding="utf-8")


def test_the_validation_names_its_prediction_and_never_read_a_sweep() -> None:
    report, _ = _validation_inputs()
    assert report["prediction_id"] == "p6-cost-model-error"
    for name, member in report["members"].items():
        assert not name.startswith("sw_")
        for f in member["result_files"]:
            document = results.load_result(REPO / f)
            assert document["prediction_id"] == "p6-cost-model-error"
            assert "sweep_model" not in document["manifest"]


def test_the_calibration_is_reproduced_from_the_sweep() -> None:
    document = _constants_document()
    globs = sorted(
        {
            pattern
            for entry in document["constants"].values()
            if entry["status"] == "calibrated"
            for pattern in entry["fit"]["result_files"]
        }
    )
    paths = sorted(p for pattern in globs for p in REPO.glob(pattern))
    measured = data.measured_models(paths, REPO)
    inv = data.load_inventory(SWEEP_INVENTORY)
    layers = calibrate.sweep_layers(inv, measured)
    base = {k: {"value": v["value"]} for k, v in calibrate.ASSUMPTIONS.items()}
    compute, choice = calibrate.fit_compute(layers, base)
    dma, weight_rate = calibrate.fit_dma(layers)
    wall = calibrate.fit_wall(layers, measured)
    table = document["constants"]
    assert table["dpu.channel_grain"]["value"] == choice["channel_grain"]
    assert table["roofline.smooth_power"]["value"] == choice["smooth_power"]
    fitted = {f"{c}.{k}": v for c, p in compute.items() for k, v in p.items()}
    fitted.update({f"dma.{g}.{k}": v for g, p in dma.items() for k, v in p.items()})
    fitted["dma.weight_bytes_per_us"] = weight_rate
    fitted.update(wall)
    calibrated = {k for k, e in table.items() if e["status"] == "calibrated"}
    assert calibrated - {"dpu.channel_grain", "roofline.smooth_power"} == set(fitted)
    for name, value in fitted.items():
        # Loose enough for another platform's floating point to walk the
        # search a slightly different way; a fit on other data moves far more.
        assert table[name]["value"] == pytest.approx(value, rel=1e-3, abs=1e-6), name
    inferred = calibrate.infer_properties(layers, globs)
    for name, entry in inferred.items():
        assert table[name]["value"] == entry["value"], name
    # The comparison goes red on a constant edited by one percent.
    edited = table["conv.efficiency"]["value"] * 1.01
    assert edited != pytest.approx(fitted["conv.efficiency"], rel=1e-3, abs=1e-6)


# =============================================================================
# The cross-check against Intel's VPUNN cost model (ADR 0047).
# =============================================================================

INTEL = P6 / "intel_crosscheck.json"


def _intel_summary(layers: list[dict[str, Any]]) -> dict[str, Any]:
    by_class: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for row in layers:
        if "not_compared" in row:
            continue
        pairs = by_class.setdefault(row["class"], {"vpunn": [], "ours": []})
        pairs["vpunn"].append((row["vpunn_us_1_tile"], row["measured_busy_us"]))
        pairs["ours"].append((row["predicted_busy_us"], row["measured_busy_us"]))
    return {
        cls: {
            "vpunn_1_tile": calibrate.error_summary(p["vpunn"]),
            "this_model": calibrate.error_summary(p["ours"]),
        }
        for cls, p in sorted(by_class.items())
    }


def test_the_intel_crosscheck_is_recomputed_from_its_layers() -> None:
    document = json.loads(INTEL.read_text(encoding="utf-8"))
    manifest = document["manifest"]
    assert manifest["git_dirty"] is False and len(manifest["vpunn_commit"]) == 40
    assert manifest["vpunn_device"] == "NPU_5_0"
    stored = {
        cls: {k: v[k] for k in ("vpunn_1_tile", "this_model")}
        for cls, v in document["by_class"].items()
    }
    assert _intel_summary(document["layers"]) == stored
    # Every validated DPU layer is listed, compared or with its reason.
    report = json.loads(VALIDATION.read_text(encoding="utf-8"))
    dpu = sum(
        1 for v in report["layers"].values() for r in v if r["type"].endswith("/DPU")
    )
    assert len(document["layers"]) == dpu
    # This project's numbers in it are the validation's.
    ours = {
        (m, r["layer"]): r["predicted_busy_us"]
        for m, v in report["layers"].items()
        for r in v
    }
    for row in document["layers"]:
        assert row["predicted_busy_us"] == ours[(row["member"], row["layer"])]
    # And the check goes red when a layer's number moves.
    moved = copy.deepcopy(document["layers"])
    first = next(r for r in moved if "not_compared" not in r)
    first["vpunn_us_1_tile"] *= 2.0
    assert _intel_summary(moved) != stored
