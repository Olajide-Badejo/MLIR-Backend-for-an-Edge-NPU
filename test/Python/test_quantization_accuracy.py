# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Accuracy, its intervals and paired deltas (`npu_quant.accuracy`), the
committed summary recomputed from the per image files, and the rule that
no INT8 accuracy is run without a passing D-0080 guard report."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import REPO
from npu_quant import accuracy


def evaluate_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "evaluate", REPO / "scripts" / "evaluate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate"] = module
    spec.loader.exec_module(module)
    return module


def test_ranks_count_larger_logits_and_earlier_ties() -> None:
    logits = np.array(
        [
            [0.1, 0.9, 0.5],  # label 1 is the largest: rank 0
            [0.1, 0.9, 0.5],  # label 0 is below 2 others: rank 2
            [0.5, 0.2, 0.5],  # label 2 ties class 0, which comes first: rank 1
            [0.5, 0.2, 0.5],  # label 0 ties class 2, which comes after: rank 0
        ]
    )
    assert accuracy.ranks_of(logits, [1, 0, 2, 0]) == "0210"


def test_ranks_stop_at_five() -> None:
    logits = np.arange(10, dtype=np.float64)[None, :]
    assert accuracy.ranks_of(logits, [0]) == "5"  # nine classes above it
    assert accuracy.ranks_of(logits, [5]) == "4"


def test_top1_takes_the_first_of_ties() -> None:
    assert accuracy.top1_of(np.array([[1.0, 3.0, 3.0]])) == [1]


def test_hits() -> None:
    assert accuracy.hits("0145", 1).tolist() == [True, False, False, False]
    assert accuracy.hits("0145", 5).tolist() == [True, True, True, False]
    with pytest.raises(ValueError, match="not kept"):
        accuracy.hits("0", 6)


def test_wilson_against_a_hand_value() -> None:
    # 70 of 100, z = 1.959964: z^2 = 3.841459; denominator 1 + z^2/100 =
    # 1.0384146; centre (0.7 + z^2/200) / 1.0384146 = 0.6926013; half width
    # z * sqrt(0.21/100 + z^2/40000) / 1.0384146 = 0.0884498.
    lo, hi = accuracy.wilson(70, 100)
    assert math.isclose(lo, 0.6926013 - 0.0884498, abs_tol=2e-7)
    assert math.isclose(hi, 0.6926013 + 0.0884498, abs_tol=2e-7)
    assert accuracy.wilson(0, 10)[0] == 0.0
    assert math.isclose(accuracy.wilson(10, 10)[1], 1.0)


def test_paired_delta_from_the_discordant_pairs() -> None:
    # 10 images; the variant gains image 0 and loses images 1 and 2:
    # delta (1 - 2) / 10 = -0.1, se sqrt(3 - 1/10) / 10 = 0.17029.
    reference = "1000000555"
    variant = "0550000555"
    d = accuracy.paired_delta(variant, reference, 1)
    assert (d["gained"], d["lost"], d["n"]) == (1, 2, 10)
    assert math.isclose(d["delta"], -0.1)
    se = math.sqrt(2.9) / 10
    assert math.isclose(d["ci95"][0], -0.1 - accuracy.Z95 * se)
    assert math.isclose(d["ci95"][1], -0.1 + accuracy.Z95 * se)


def test_identical_runs_have_a_zero_width_delta() -> None:
    d = accuracy.paired_delta("01234", "01234", 1)
    assert d["delta"] == 0.0 and d["ci95"] == [0.0, 0.0]


def test_a_delta_needs_the_same_images() -> None:
    with pytest.raises(ValueError, match="same images"):
        accuracy.paired_delta("01", "012", 1)


def test_the_summary_pairs_each_run_with_the_references() -> None:
    s = accuracy.summary(
        {"fp32": "0055", "fp16": "0105", "int8-x": "5505"},
        {"fp32": "fp32", "fp16": "fp16"},
    )
    assert s["fp32"]["top1"]["value"] == 0.5
    assert "delta_vs_fp32" not in s["fp32"]
    assert s["int8-x"]["delta_vs_fp32"]["top1"]["delta"] == -0.25
    # top-1: the variant has only image 2, the reference images 0 and 1.
    assert s["int8-x"]["delta_vs_fp32"]["top1"]["lost"] == 2
    # top-5 against fp16 ("0105"): images 0 and 1 lost, none gained.
    assert s["int8-x"]["delta_vs_fp16"]["top5"]["gained"] == 0
    assert s["int8-x"]["delta_vs_fp16"]["top5"]["lost"] == 2


def test_the_committed_summary_is_recomputed_from_the_per_image_files() -> None:
    evaluate = evaluate_script()
    target = evaluate.OUT / "summary.json"
    if not target.is_file():
        pytest.skip("no accuracy summary is committed yet")
    computed = json.dumps(evaluate.summary_document(), indent=1, sort_keys=True)
    assert target.read_text(encoding="utf-8") == computed + "\n"


def test_the_committed_p8_summary_is_recomputed_from_the_per_image_files() -> None:
    evaluate = evaluate_script()
    target = evaluate.OUT_P8 / "summary.json"
    if not target.is_file():
        pytest.skip("no P8 accuracy summary is committed yet")
    computed = json.dumps(evaluate.p8_summary_document(), indent=1, sort_keys=True)
    assert target.read_text(encoding="utf-8") == computed + "\n"


def test_every_committed_accuracy_file_agrees_with_its_ranks() -> None:
    checked = 0
    paths = [
        *(REPO / "experiments" / "p7" / "accuracy").glob("*/*-*.json"),
        *(REPO / "experiments" / "p8" / "accuracy").glob("*/*-*.json"),
    ]
    for path in sorted(paths):
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["listing"]["images"] == len(document["ranks"]), path.name
        assert document["top1"] == accuracy.accuracy(document["ranks"], 1), path.name
        assert document["top5"] == accuracy.accuracy(document["ranks"], 5), path.name
        top1 = [int(c) for c in document["top1_class"].split()]
        assert len(top1) == len(document["ranks"])
        checked += 1
    if not checked:
        pytest.skip("no accuracy file is committed yet")


def test_every_committed_int8_accuracy_names_a_passing_guard_of_its_blob() -> None:
    """This project's INT8 runs and NNCF's: each names a passing D-0080 guard
    or NNCF report of the very blob it ran."""
    checked = 0
    root = REPO / "experiments" / "p7" / "accuracy"
    quantized_o2 = [
        path
        for path in (REPO / "experiments" / "p8" / "accuracy").glob("*/*-O2*.json")
        if json.loads(path.read_text(encoding="utf-8"))["manifest"]["optimization"][
            "quantization"
        ]
    ]
    for path in sorted(
        [*root.glob("*/*-int8-*.json"), *root.glob("*/*-nncf.json"), *quantized_o2]
    ):
        document = json.loads(path.read_text(encoding="utf-8"))
        guard = document["manifest"]["guard"]
        report = json.loads((REPO / guard["report"]).read_text(encoding="utf-8"))
        assert report["passed"], path.name
        assert report["blob"]["sha256"] == document["manifest"]["blob"]["sha256"]
        checked += 1
    if not checked:
        pytest.skip("no INT8 accuracy file is committed yet")


def test_an_int8_run_is_refused_without_a_passing_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate = evaluate_script()
    monkeypatch.setattr(evaluate, "GUARD", tmp_path)
    with pytest.raises(evaluate.Refused, match="no D-0080 guard report"):
        evaluate.guard_report("resnet18", "minmax-symmetric", "PLUGIN")
    (tmp_path / "resnet18-minmax-symmetric-PLUGIN.json").write_text(
        json.dumps({"passed": False}), encoding="utf-8"
    )
    with pytest.raises(evaluate.Refused, match="not shown to be INT8"):
        evaluate.guard_report("resnet18", "minmax-symmetric", "PLUGIN")
    (tmp_path / "resnet18-minmax-symmetric-PLUGIN.json").write_text(
        json.dumps({"passed": True}), encoding="utf-8"
    )
    assert evaluate.guard_report("resnet18", "minmax-symmetric", "PLUGIN")["passed"]


def test_the_committed_headline_is_recomputed_by_its_rule() -> None:
    spec = importlib.util.spec_from_file_location(
        "headline", REPO / "scripts" / "headline.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = REPO / "experiments" / "p7" / "headline.json"
    if not target.is_file():
        pytest.skip("no headline is committed yet")
    computed = json.dumps(module.document(), indent=1, sort_keys=True) + "\n"
    assert target.read_text(encoding="utf-8") == computed


def test_the_committed_p7_summary_is_recomputed_from_the_result_files() -> None:
    spec = importlib.util.spec_from_file_location(
        "quant_summary", REPO / "scripts" / "quant_summary.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = REPO / "experiments" / "p7" / "summary.json"
    if not target.is_file():
        pytest.skip("no P7 summary is committed yet")
    computed = json.dumps(module.document(), indent=1, sort_keys=True) + "\n"
    assert target.read_text(encoding="utf-8") == computed
