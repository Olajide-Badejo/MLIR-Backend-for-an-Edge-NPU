# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The accumulation study (ADR 0036): its probes, its hypotheses, its result.

Without a device: every probe is a valid model whose inputs and weights are
exact in f16, every contraction probe has a pattern on which each f16
accumulation hypothesis is wrong (so the study can refute it), and the
committed result's verdicts follow from its own measurements. With the NPU
(`npu` marker): the study runs again and must reach the same verdicts.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from conftest import REPO, find_tool
from npu_compile import accumulation

RESULT = REPO / "experiments" / "p4" / "accumulation.json"
CONTRACTIONS = (
    "MatMul",
    "Convolution",
    "GroupConvolution",
    "ScaledDotProductAttention",
)


@pytest.fixture(scope="module")
def probes() -> list[accumulation.Probe]:
    return accumulation.probes()


def test_every_probe_is_exact_in_f16(probes: list[accumulation.Probe]) -> None:
    for probe in probes:
        for array in probe.inputs.values():
            assert accumulation.is_f16(array), probe.name
        for initializer in probe.model.graph.initializer:
            from onnx import numpy_helper

            assert accumulation.is_f16(numpy_helper.to_array(initializer)), probe.name
        # Each pattern's terms are products of f16 values.
        for pattern in probe.patterns:
            assert accumulation.is_f16(pattern.x) and accumulation.is_f16(pattern.w)


def test_the_probes_read_back_their_patterns(probes: list[accumulation.Probe]) -> None:
    """The model computes the patterns' sums at the places `read` takes them:
    onnxruntime's f32 kernels must land within f32 accumulation error of each
    exact sum (`wide` is built to lose its 1 in f32, so it is left out)."""
    from npu_frontend.agreement import run_onnxruntime

    for probe in probes:
        output = run_onnxruntime(probe.model, probe.inputs)
        (values,) = output.values()
        measured = probe.read(np.asarray(values, np.float64))
        for pattern, value in zip(probe.patterns, measured, strict=True):
            if pattern.name == "wide":
                continue
            scale = np.sum(np.abs(pattern.terms)) / probe.divisor
            exact = pattern.exact / probe.divisor
            assert abs(value - exact) <= 1e-5 * scale, (probe.name, pattern.name)


def test_each_contraction_probe_can_refute_f16_accumulation(
    probes: list[accumulation.Probe],
) -> None:
    for probe in probes:
        if probe.op not in CONTRACTIONS:
            continue
        predicted = accumulation.predictions(probe)
        reference = predicted["exact_then_f16"]
        for hypothesis in accumulation.F16_ACCUMULATION:
            differs = ~accumulation.same(predicted[hypothesis], reference)
            assert differs.any(), (probe.name, hypothesis)


def test_the_hypotheses_on_known_sums() -> None:
    ones = np.ones(4096)
    assert accumulation.HYPOTHESES["f16_sequential"](ones) == 2048.0
    assert accumulation.HYPOTHESES["f16_pairwise"](ones) == 4096.0
    assert accumulation.HYPOTHESES["exact_then_f16"](ones) == 4096.0
    terms = np.array([4096.0 * 4096.0, 1.0, -4096.0 * 4096.0])
    assert accumulation.HYPOTHESES["f32_sequential"](terms) == 0.0
    assert accumulation.HYPOTHESES["exact_then_f32"](terms) == 1.0
    products = np.array([64.0625 * 64.0625, -64.0 * 64.125])
    assert accumulation.HYPOTHESES["f16_products_exact_sum"](products) == 0.0
    assert accumulation.HYPOTHESES["exact_then_f16"](products) == 2.0**-8
    assert accumulation.f16_toward_zero(1.0 + 0.75 * 2.0**-10) == 1.0


def test_the_committed_verdicts_follow_from_the_measurements(
    probes: list[accumulation.Probe],
) -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    by_name = {p.name: p for p in probes}
    assert {r["name"] for r in result["probes"]} == set(by_name)
    for entry in result["probes"]:
        probe = by_name[entry["name"]]
        measured = np.array([p["measured"] for p in entry["patterns"]])
        again = accumulation.classify(probe, measured)
        assert again["hypotheses"] == entry["hypotheses"], probe.name
        assert entry["npu_run_equals_openvino_bitwise"]
        if probe.op in CONTRACTIONS:
            assert entry["verdict"]["f16_accumulation_refuted"], probe.name
    assert result["f16_accumulation_refuted_for_every_contraction"]
    assert not result["git_dirty"]


@pytest.mark.npu
def test_the_study_reaches_the_same_verdicts_on_the_npu(tmp_path: object) -> None:
    """The re-measurement: the study again, into a scratch file, and the same
    hypotheses must be refuted and consistent as in the committed result."""
    from pathlib import Path

    for tool in ("npu-opt", "npu-translate", "npu-run"):
        find_tool(tool)
    out = Path(str(tmp_path)) / "accumulation.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "accumulation_study.py"),
            "--json",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    fresh = json.loads(out.read_text(encoding="utf-8"))
    committed = json.loads(RESULT.read_text(encoding="utf-8"))
    for a, b in zip(fresh["probes"], committed["probes"], strict=True):
        assert a["verdict"] == b["verdict"], a["name"]
