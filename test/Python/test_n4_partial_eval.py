# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""``scripts/n4_partial_eval.py``: the partial record of N4-C evaluated
offline, on made-up run directories. Nothing here touches the NPU.

The committed partial record is accepted and any other bytes are refused;
an output that is not the one the record holds is refused; the
evaluation answers only what the completed calls can answer and marks the
device failure as falsifying the prediction.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import REPO


def _load() -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    path = REPO / "scripts" / "n4_partial_eval.py"
    spec = importlib.util.spec_from_file_location("n4_partial_eval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n4_partial_eval"] = module
    spec.loader.exec_module(module)
    return module


ev = _load()
run = ev.n4_device_run
#: The labels of the calls that completed in N4-C, in order.
COMPLETED = (
    "resnet_installed_before",
    "mb_conv_installed_before",
    "resnet_one_tile",
    "resnet_native_t1",
)


def sha(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def partial(by_label: dict[str, np.ndarray]) -> dict[str, Any]:
    """A partial record: every completed label on every seed, then a failure."""
    runs: list[dict[str, Any]] = []
    for label in COMPLETED:
        member = run.BLOBS[dict(run.ORDER)[label]].member
        for seed in run.SEEDS:
            runs.append(
                {
                    "position": len(runs) + 1,
                    "label": label,
                    "member": member,
                    "seed": seed,
                    "ok": True,
                    "outputs": [{"sha256": sha(by_label[label])}],
                }
            )
    failure = {
        "position": len(runs) + 1,
        "label": "mb_conv_native_t3",
        "seed": run.SEEDS[0],
        "kind": "npu_run_failed",
    }
    runs.append({**failure, "member": run.LAYER})
    return {
        "prediction_id": run.PREDICTION_ID,
        "members": [run.NETWORK, run.LAYER],
        "runs": runs,
        "failure": failure,
    }


def calls(by_label: dict[str, np.ndarray], us: float = 40.0) -> dict[Any, Any]:
    report = {
        "result": "pass",
        "output_hashes_per_run": [["a"], ["a"]],
        "timing": {"device_us": {"median": us}},
    }
    return {
        (label, seed): {"outputs": [by_label[label].copy()], "report": report}
        for label in COMPLETED
        for seed in run.SEEDS
    }


def prepared(value: np.ndarray) -> dict[str, Any]:
    bounds = {
        seed: [
            SimpleNamespace(value=value, error=np.full_like(value, 0.01), discrete=None)
        ]
        for seed in run.SEEDS
    }
    one = run.n0_device_run.Prepared(["x"], {}, bounds, ["y"])
    return {run.NETWORK: one, run.LAYER: one}


A = np.array([1.0, 2.0], dtype=np.float16)
NEAR = np.array([1.0, 2.001], dtype=np.float16)
FAR = np.array([1.0, 3.0], dtype=np.float16)


def test_the_committed_partial_record_is_accepted_and_no_other() -> None:
    record = ev.load_partial(ev.PARTIAL)
    assert record["failure"]["position"] == 13
    assert record["failure"]["label"] == "mb_conv_native_t3"
    assert sum(1 for r in record["runs"] if r.get("ok")) == 12


def test_an_edited_partial_record_is_refused(tmp_path: Path) -> None:
    edited = tmp_path / "device-run.json"
    edited.write_bytes(ev.PARTIAL.read_bytes() + b"\n")
    with pytest.raises(ev.Refused, match="edited"):
        ev.load_partial(edited)


def test_an_output_that_is_not_the_recorded_one_is_refused(tmp_path: Path) -> None:
    record = partial(dict.fromkeys(COMPLETED, A))
    first = record["runs"][0]
    directory = tmp_path / "runs" / f"{first['label']}_{first['seed']}"
    directory.mkdir(parents=True)
    (directory / "npu_run.json").write_text(json.dumps({"result": "pass"}))
    np.save(directory / "output0_y.npy", A)
    assert ev.load_call(first, tmp_path)["outputs"][0].tobytes() == A.tobytes()
    np.save(directory / "output0_y.npy", NEAR)
    with pytest.raises(ev.Refused, match="sha256"):
        ev.load_call(first, tmp_path)
    with pytest.raises(ev.Refused, match="does not exist"):
        ev.load_call(record["runs"][1], tmp_path)


def test_the_completed_calls_answer_what_they_can() -> None:
    pytest.importorskip("onnx")
    by_label = dict.fromkeys(COMPLETED, A)
    by_label["resnet_one_tile"] = NEAR
    found = ev.evaluate(
        partial(by_label), calls(by_label), prepared(A.astype(np.float64))
    )
    assert len(found["per_call"]) == 12
    checks = found["checks"]
    assert checks["all_completed_within_tolerance"]
    assert checks["all_completed_timed_runs_equal"]
    assert checks["resnet_native_t1_equals_installed"] is True
    assert checks["resnet_native_t1_equals_one_tile"] is False
    assert checks["resnet_one_tile_equals_installed"] is False
    seed = found["per_seed"][str(run.SEEDS[0])]
    assert seed["resnet_native_t1_vs_one_tile"]["max_abs"][0] > 0
    assert seed["resnet_native_t1_vs_one_tile"]["both_within_tolerance"]
    ratio = found["timing"]["resnet_native_t1_over_installed_before"]
    assert ratio["value"] == pytest.approx(1.0) and ratio["in_bracket"] is True
    status = {i["item"]: i for i in found["prediction_items"]}
    answered = [k for k, i in status.items() if i["status"] == "answered"]
    falsified = [k for k, i in status.items() if i["status"] == "falsified"]
    assert len(answered) == 2 and all(status[k]["value"] for k in answered)
    assert falsified == ["what would falsify it: a device failure on any emitter blob"]
    assert "call 13" in status[falsified[0]]["how"]
    assert sum(i["status"] == "unanswered" for i in status.values()) == 5


def test_an_output_outside_tolerance_is_found() -> None:
    pytest.importorskip("onnx")
    by_label = dict.fromkeys(COMPLETED, A)
    by_label["resnet_native_t1"] = FAR
    found = ev.evaluate(
        partial(by_label), calls(by_label), prepared(A.astype(np.float64))
    )
    assert not found["checks"]["all_completed_within_tolerance"]
    item = next(
        i
        for i in found["prediction_items"]
        if i["item"].startswith("resnet_block on one")
    )
    assert item["status"] == "answered" and item["value"] is False


def test_the_eval_work_must_not_be_the_runs(tmp_path: Path) -> None:
    code = ev.main(["--work", str(tmp_path), "--eval-work", str(tmp_path / "again")])
    assert code == ev.EXIT_REFUSED
