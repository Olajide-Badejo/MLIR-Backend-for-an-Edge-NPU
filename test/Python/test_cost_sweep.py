# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model's sweep generator (npu_cost.sweep) and its result field.

Every sweep model is deterministic, named by its parameters, made of ops the
suite already has, never a suite member, and lowers through this project's
pipeline; a result's ``manifest.sweep_model`` is checked by the schema.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from npu_bench import results
from npu_cost import sweep
from npu_frontend import onnx_importer
from npu_frontend.op_mapping import CONVERTERS

REPO = Path(__file__).resolve().parents[2]


def test_the_opset_is_the_importers() -> None:
    assert sweep.OPSET == onnx_importer.PINNED_OPSET


def test_names_are_unique_and_spell_the_parameters() -> None:
    models = sweep.sweep()
    assert len({m.name for m in models}) == len(models) == len(sweep.SWEEP)
    for model in models:
        for key, value in model.params:
            assert f"_{key}{value}" in model.name
        assert model.name.startswith(f"sw_{model.op}_")
        assert model.precision in sweep.PRECISIONS


def test_a_model_is_deterministic() -> None:
    for name in ("sw_conv_ci64_co64_h28_k1_s1_f16", "sw_matmul_m197_k768_n768_i8"):
        model = sweep.SWEEP[name]
        assert model.serialized() == model.serialized()
        assert model.sha256 == sweep.SWEEP[name].sha256
    # Two models of the same op and different parameters differ.
    a = sweep.SWEEP["sw_conv_ci64_co64_h28_k1_s1_f16"].sha256
    b = sweep.SWEEP["sw_conv_ci32_co32_h28_k1_s1_f16"].sha256
    assert a != b


def test_every_op_is_one_the_frontend_maps() -> None:
    # Law 2: the sweep adds no op type the suite does not already need.
    for model in sweep.sweep():
        for node in model.model().graph.node:
            assert node.op_type in CONVERTERS, (model.name, node.op_type)


def test_no_sweep_model_is_a_suite_member() -> None:
    suite = json.loads((REPO / "models" / "suite.json").read_text(encoding="utf-8"))
    members = {name for group in ("trained", "synthetic", "microbenchmarks")
               for name in suite[group]}  # fmt: skip
    assert not members & set(sweep.SWEEP)
    assert all(not name.startswith("sw_") for name in members)


def test_the_sweep_crosses_the_regimes() -> None:
    # ADR 0045's design: working sets on both sides of the presumed 4.5 MB
    # scratchpad, channel counts off the 16 grid, every op of the brief.
    ops = {m.op for m in sweep.sweep()}
    assert {"conv", "depthwise", "matmul", "add", "mul", "maxpool", "avgpool"} <= ops
    assert {m.precision for m in sweep.sweep()} == set(sweep.PRECISIONS)
    sizes = []
    for model in sweep.sweep():
        graph = model.model().graph
        total = 0
        for info in list(graph.input) + list(graph.output):
            count = 1
            for dim in info.type.tensor_type.shape.dim:
                count *= dim.dim_value
            total += count * 2
        total += sum(len(init.raw_data) for init in graph.initializer)
        sizes.append(total)
    assert min(sizes) < 64 * 1024
    assert max(sizes) > 12 * 1024 * 1024
    assert sum(s > 4.5 * 1024 * 1024 for s in sizes) >= 8
    odd = [m for m in sweep.sweep() if m.parameters.get("ci", 16) % 16]
    assert len(odd) >= 5


def test_the_record_names_the_model() -> None:
    model = sweep.SWEEP["sw_add_c64_h56_f32io"]
    record = model.record()
    assert record["generator"] == sweep.GENERATOR
    assert record["params"] == {"c": 64, "h": 56}
    assert record["model_sha256"] == model.sha256
    assert set(record) == set(results.SWEEP_MODEL_KEYS)


def test_every_model_lowers_through_the_pipeline(tmp_path: Path) -> None:
    from conftest import find_tool

    find_tool("npu-opt")
    find_tool("npu-translate")
    from npu_compile.pipeline import build_ir

    for index, model in enumerate(sweep.sweep()):
        ir = build_ir(model.model(), tmp_path / str(index), model.name)
        assert ir.xml.is_file() and ir.bin.is_file()


# =============================================================================
# The schema's sweep_model field.
# =============================================================================


def a_sweep_result() -> dict[str, Any]:
    from test_result_schema import a_latency_result

    model = sweep.SWEEP["sw_conv_ci16_co16_h28_k1_s1_f16"]
    result = a_latency_result()
    result["cell"] = results.cell(model.name, "sweep", "fp16", "latency")
    manifest = result["manifest"]
    assert isinstance(manifest, dict)
    manifest["blob"]["model_sha256"] = model.sha256
    manifest["sweep_model"] = model.record()
    return result


def test_a_sweep_result_validates() -> None:
    results.validate_result(a_sweep_result())


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda m: m["sweep_model"].pop("params"), "missing"),
        (lambda m: m["sweep_model"].update(params={"c": "64"}), "names to integers"),
        (lambda m: m["sweep_model"].update(model_sha256="0" * 64), "not the model"),
        (lambda m: m["sweep_model"].update(name="sw_other"), "differs from cell"),
    ],
)
def test_a_broken_sweep_record_is_refused(change: object, words: str) -> None:
    result = copy.deepcopy(a_sweep_result())
    change(result["manifest"])  # type: ignore[operator]
    with pytest.raises(results.ResultSchemaError, match=words):
        results.validate_result(result)


# =============================================================================
# The harness keeps each layer's busy times (ADR 0045).
# =============================================================================


def _load_harness() -> Any:
    import importlib.util

    path = REPO / "scripts" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_benchmarks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_harness_keeps_the_busy_times() -> None:
    harness = _load_harness()

    def summary(median: float) -> dict[str, float]:
        keys = ("min", "p5", "p25", "median", "p75", "p95", "max", "mean")
        return {"n": 3, **{k: median for k in keys}}

    report = {
        "profile": {
            "layers": [
                {
                    "name": name,
                    "layer_type": "Convolution",
                    "exec_type": "DPU",
                    "samples_duration_ns": [1000, 2000, 3000],
                    "dpu_ns": summary(4000.0),
                    "sw_ns": summary(0.0),
                    "dma_ns": summary(6000.0),
                    "last": {"start_ns": start},
                }
                for name, start in (("a", 10_000), ("b", 12_500))
            ]
        }
    }
    layers = harness.profile_layers(report)
    assert [layer["name"] for layer in layers] == ["a", "b"]
    assert layers[0]["dpu_us"]["median"] == pytest.approx(4.0)
    assert layers[0]["dma_us"]["median"] == pytest.approx(6.0)
    assert layers[0]["sw_us"]["n"] == 3
    assert layers[1]["start_us_last_run"] == pytest.approx(2.5)
    assert layers[0]["duration_us"]["median"] == pytest.approx(2.0)
    # A report from an npu-run without busy times keeps the span alone.
    del report["profile"]["layers"][0]["dpu_ns"]
    assert harness.profile_layers(report)[0]["dpu_us"] is None
