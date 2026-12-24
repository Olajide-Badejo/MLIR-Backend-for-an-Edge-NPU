# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-run, the oracle and the profile cross-check on the NPU.

Every test here but the first needs the device and is marked ``npu``: where
OpenVINO sees no NPU it is skipped with the reason (conftest.py). The tools
come from ``conftest.find_tool``.

``test_oracle_goes_red_on_a_flipped_byte`` is the proof that the oracle's
gate can fail: one bit of npu-run's output is flipped before the comparison
(``--inject-flip``) and the oracle must exit 1 and say which model failed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool

FIXTURE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"
ORACLE = REPO / "scripts" / "oracle_run.py"
CROSSCHECK = REPO / "scripts" / "profile_crosscheck.py"


@pytest.fixture(scope="module")
def npu_run() -> Path:
    return find_tool("npu-run")


def run_script(script: Path, *args: str) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=900,
    )
    return proc.returncode, proc.stdout + proc.stderr


def test_usage_errors_need_no_device(npu_run: Path, tmp_path: Path) -> None:
    # A missing blob and a zero iteration count are refused before Level
    # Zero is loaded, so this runs on any machine the tool was built on,
    # and the JSON report is still written, with the reason.
    for args, reason in (
        ([str(tmp_path / "absent.blob")], "absent.blob"),
        ([str(FIXTURE), "--iterations", "0"], "--iterations must be at least 1"),
    ):
        report_path = tmp_path / "report.json"
        proc = subprocess.run(
            [str(npu_run), *args, "--json", str(report_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 1, proc.stderr
        assert reason in proc.stderr
        report = json.loads(report_path.read_text("utf-8"))
        assert report["schema"] == "npu-run/1"
        assert report["result"] == "fail"
        assert reason in report["error"]


@pytest.mark.npu
def test_info_reports_the_device_and_extensions(npu_run: Path, tmp_path: Path) -> None:
    report_path = tmp_path / "info.json"
    proc = subprocess.run(
        [str(npu_run), "--info", "--json", str(report_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(report_path.read_text("utf-8"))
    session = report["manifest"]["session"]
    assert session["device"]["name"]
    assert session["graph_extension"]["name"].startswith("ZE_extension_graph")
    assert session["profiling_extension"]["name"] == "ZE_extension_profiling_data"


@pytest.mark.npu
def test_runs_the_fixture_blob(npu_run: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.npy"
    report_path = tmp_path / "run.json"
    proc = subprocess.run(
        [
            str(npu_run),
            str(FIXTURE),
            "--zero-inputs",
            "--warmup",
            "1",
            "--iterations",
            "5",
            "--hash-outputs",
            f"--output=0={out}",
            "--json",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    report: dict[str, Any] = json.loads(report_path.read_text("utf-8"))
    assert report["result"] == "pass"
    manifest_blob = report["manifest"]["blob"]
    assert manifest_blob["file"] == FIXTURE.name
    assert manifest_blob["sha256"] == (
        "ce74c15b3ced24f0efb6522b371c672c25c030805bbf7c197b68e79acd48d580"
    )
    timing = report["timing"]
    assert timing["device_us"]["n"] == 5
    assert 0 < timing["device_us"]["median"] <= timing["host_latency_us"]["median"]
    # Zero input through conv, bias and ReLU: deterministic, run to run.
    hashes = report["output_hashes_per_run"]
    assert len(hashes) == 5 and all(h == hashes[0] for h in hashes)
    arr = np.load(out)
    assert arr.shape == (1, 16, 32, 32) and arr.dtype == np.float32
    assert np.all(arr >= 0)


@pytest.mark.npu
def test_idle_time_before_each_timed_run(npu_run: Path, tmp_path: Path) -> None:
    # --idle-us puts at least that much idle time before every timed run,
    # outside the timed region, and the report records what each run got.
    report_path = tmp_path / "idle.json"
    proc = subprocess.run(
        [
            str(npu_run), str(FIXTURE), "--zero-inputs", "--warmup", "1",
            "--iterations", "4", "--idle-us", "20000", "--json", str(report_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    report: dict[str, Any] = json.loads(report_path.read_text("utf-8"))
    assert report["config"]["idle_us"] == 20000
    idle = report["timing"]["samples_idle_ns"]
    assert len(idle) == 4 and all(v >= 20_000_000 for v in idle)
    # Back to back, the idle time is host bookkeeping only.
    back_to_back = tmp_path / "b2b.json"
    proc = subprocess.run(
        [
            str(npu_run), str(FIXTURE), "--zero-inputs", "--iterations", "4",
            "--json", str(back_to_back),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    report = json.loads(back_to_back.read_text("utf-8"))
    assert report["config"]["idle_us"] == 0
    assert all(v < 20_000_000 for v in report["timing"]["samples_idle_ns"])


@pytest.mark.npu
def test_warmup_by_time(npu_run: Path, tmp_path: Path) -> None:
    # --warmup-ms keeps warming up past the --warmup count until that much
    # time has passed, and the report says how many runs that took.
    report_path = tmp_path / "warm.json"
    proc = subprocess.run(
        [
            str(npu_run), str(FIXTURE), "--zero-inputs", "--warmup", "1",
            "--warmup-ms", "200", "--iterations", "2", "--json", str(report_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    report: dict[str, Any] = json.loads(report_path.read_text("utf-8"))
    assert report["config"]["warmup_ms"] == 200
    assert report["timing"]["warmup_elapsed_ms"] >= 200
    assert report["timing"]["warmup_runs"] > 1


@pytest.mark.npu
def test_oracle_agrees_bitwise_and_deterministically(tmp_path: Path) -> None:
    npu_run = find_tool("npu-run")
    report_path = tmp_path / "oracle.json"
    code, output = run_script(
        ORACLE,
        "--npu-run",
        str(npu_run),
        "--models",
        "conv,matmul",
        "--sessions",
        "2",
        "--runs",
        "3",
        "--json",
        str(report_path),
    )
    assert code == 0, output
    report = json.loads(report_path.read_text("utf-8"))
    assert report["result"] == "pass"
    for name in ("conv", "matmul"):
        model = report["models"][name]
        assert model["pass"] is True, name
        assert all(c["bitwise_equal"] for c in model["outputs"]), name


@pytest.mark.npu
def test_oracle_goes_red_on_a_flipped_byte(tmp_path: Path) -> None:
    npu_run = find_tool("npu-run")
    report_path = tmp_path / "oracle.json"
    code, output = run_script(
        ORACLE,
        "--npu-run",
        str(npu_run),
        "--models",
        "conv",
        "--sessions",
        "1",
        "--runs",
        "2",
        "--inject-flip",
        "--json",
        str(report_path),
    )
    assert code == 1, output
    report = json.loads(report_path.read_text("utf-8"))
    assert report["result"] == "fail"
    assert report["models"]["conv"]["pass"] is False
    comparison = report["models"]["conv"]["outputs"][0]
    assert comparison["bitwise_equal"] is False
    assert comparison["differing_bytes"] >= 1


@pytest.mark.npu
def test_profile_crosscheck_agrees_on_layers(tmp_path: Path) -> None:
    npu_run = find_tool("npu-run")
    report_path = tmp_path / "profile.json"
    code, output = run_script(
        CROSSCHECK,
        "--npu-run",
        str(npu_run),
        "--models",
        "conv",
        "--samples",
        "3",
        "--json",
        str(report_path),
    )
    assert code == 0, output
    model = json.loads(report_path.read_text("utf-8"))["models"]["conv"]
    assert model["names_and_order_agree"] is True
    # Each layer's samples are its own, lined up by name (D-0086).
    assert model["npu_run_aligned_by"] == "name"
    assert isinstance(model["npu_run_runs_reordered"], int)
    assert model["types_agree"] is True
    assert model["exec_types_agree"] is True
