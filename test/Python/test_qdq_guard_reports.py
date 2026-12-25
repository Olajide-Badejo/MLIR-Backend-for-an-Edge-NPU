# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The four `mb_qdq_*` microbenchmarks passed the D-0080 guard (P9), and
the blobs the guard checked are the blobs every earlier phase measured.

They arrive as QDQ ONNX with their own quantizers and no calibration file,
so until P9 the guard could not build them (PHASE_STATE open question 9 of
P8). `scripts/int8_guard.py --configs imported` takes the pairs from the
imported module. Every level compiles them to one blob, so one report per
member covers P4's suite run, P5's cells and P8's three levels: this test
requires the report's blob to be the blob of each.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
GUARD = REPO / "experiments" / "p9" / "mb-qdq-guard"
MEMBERS = (
    "mb_qdq_conv_per_tensor_i8",
    "mb_qdq_matmul_per_tensor_i8",
    "mb_qdq_conv_per_channel_i8",
    "mb_qdq_matmul_per_channel_i8",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("member", MEMBERS)
def test_the_qdq_member_passed_the_guard_on_its_measured_blob(member: str) -> None:
    report = _json(GUARD / f"{member}-imported-PLUGIN.json")
    assert report["passed"] and not report["git_dirty"]
    assert report["config"] == "imported" and report["calibration"]["file"] is None
    assert report["red_proof"] == "planted"
    assert report["differential"]["device_inert"] == []
    blob = report["blob"]["sha256"]
    levels = _json(REPO / "experiments" / "p8" / "levels" / "summary.json")
    assert {
        level: entry["blob_sha256"]
        for level, entry in levels["members"][member]["levels"].items()
    } == {"O0": blob, "O1": blob, "O2": blob}
    p4 = {
        m["name"]: m
        for m in _json(REPO / "experiments" / "p4" / "suite_o0.json")["members"]
    }
    assert p4[member]["manifest"]["blob"]["sha256"] == blob
    p5 = REPO / "experiments" / "p5" / "variance-steady"
    assert blob in (p5 / f"{member}-O0-int8-qdq-variance.json").read_text("utf-8")
