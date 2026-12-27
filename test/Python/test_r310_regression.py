# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Release 3.1.0's offline regression check (``scripts/r310_regression.py``).

The committed record must say that every default-path blob compiled with
the NPU hidden equals the blob 3.0.0 recorded for it, and that the four
native blobs that ran on the device are written again byte for byte;
every verdict must recompute from the records it names. Each rule is shown
failing. Nothing here compiles or needs the NPU.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
RECORD = REPO / "experiments" / "r310" / "offline-regression.json"


def _load() -> ModuleType:
    path = REPO / "scripts" / "r310_regression.py"
    spec = importlib.util.spec_from_file_location("r310_regression", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["r310_regression"] = module
    spec.loader.exec_module(module)
    return module


r310 = _load()


def _members() -> list[str]:
    return sorted(m["name"] for m in r310.read_json(r310.P4)["members"])


@pytest.fixture(scope="module")
def record() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(RECORD.read_text(encoding="utf-8"))
    return document


def test_the_plan_covers_every_recorded_plugin_blob() -> None:
    members = _members()
    assert len(members) == 38
    cells = r310.plan(members)
    by_level = {
        level: [c for c in cells if c["level"] == level] for level in r310.LEVELS
    }
    # -O0 for every member, against P4 (and P8 where P8 compiled with PLUGIN).
    assert len(by_level["O0"]) == 38
    assert all(c["references"][0]["record"] == r310.P4 for c in by_level["O0"])
    driver = {n["member"] for n in r310.not_offline(members)}
    assert driver == {"mobilenet_v3_small", "efficientnet_b0"}
    for level in ("O1", "O2"):
        assert {c["member"] for c in by_level[level]} == set(members) - driver
    assert len(r310.not_offline(members)) == 6


def test_the_record_is_from_a_clean_tree_with_the_npu_hidden(
    record: dict[str, Any],
) -> None:
    assert record["schema"] == r310.SCHEMA
    assert record["manifest"]["git_dirty"] is False
    assert record["manifest"]["no_driver_path"] == r310.NO_DRIVER
    assert record["summary"]["npu_hidden_in_every_compile"] is True


def test_every_default_path_blob_and_every_native_blob_is_unchanged(
    record: dict[str, Any],
) -> None:
    summary = record["summary"]
    assert summary["members"] == 38
    assert summary["cells_differing"] == []
    assert summary["cells_unchanged"] == summary["cells"] == 110
    assert summary["comparisons_equal"] == summary["comparisons"]
    assert summary["native_equal"] == summary["native_blobs"] == 4
    assert summary["all_unchanged"] is True


def test_every_verdict_recomputes_from_the_records_it_names(
    record: dict[str, Any],
) -> None:
    assert r310.check(record) == []


def test_a_differing_blob_is_caught(record: dict[str, Any]) -> None:
    broken = copy.deepcopy(record)
    broken["default_path"][0]["blob_sha256"] = "0" * 64
    assert not r310.verdict(broken["default_path"][0])
    # The stored verdict no longer recomputes, and the summary does not.
    problems = r310.check(broken)
    assert any("verdict does not recompute" in p for p in problems)
    assert "the summary does not recompute" in problems
    broken["default_path"][0]["unchanged"] = False
    broken["summary"] = r310.summarize(broken)
    assert broken["summary"]["all_unchanged"] is False
    assert broken["summary"]["cells_differing"] == [
        f"{broken['default_path'][0]['member']} {broken['default_path'][0]['level']}"
    ]


def test_a_reference_that_is_not_the_recorded_blob_is_caught(
    record: dict[str, Any],
) -> None:
    broken = copy.deepcopy(record)
    cell = broken["default_path"][0]
    cell["references"][0]["sha256"] = cell["blob_sha256"] = "1" * 64
    assert any("references are not the recorded blobs" in p for p in r310.check(broken))


def test_a_native_blob_that_is_not_the_one_that_ran_is_caught(
    record: dict[str, Any],
) -> None:
    broken = copy.deepcopy(record)
    broken["native"][1]["recorded_sha256"] = broken["native"][1]["blob_sha256"] = (
        "2" * 64
    )
    assert any("not the device run's" in p for p in r310.check(broken))
    dropped = copy.deepcopy(record)
    dropped["native"].pop()
    dropped["summary"] = r310.summarize(dropped)
    assert "the native blobs are not the four that ran" in r310.check(dropped)


def test_the_native_references_are_the_device_runs_blobs() -> None:
    shas = {n["key"]: r310.field(n["record"], n["keys"]) for n in r310.NATIVE}
    assert {k: v[:8] for k, v in shas.items()} == {
        "mb_conv_c64_h56_k3_f16.t1": "5e0263b9",
        "mb_conv_c64_h56_k3_f16.t3": "ca7f3cfe",
        "resnet_block.t1": "2059872b",
        "resnet_block.t3": "716b4aa0",
    }
