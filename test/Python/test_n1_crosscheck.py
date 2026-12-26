# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The N1 hardware notes against their cross-check.

Always: every status in ``docs/HARDWARE_NOTES.md`` is the one the committed
cross-check (``experiments/n1/crosscheck.json``) gives it, and that result
records no disagreement. Where ``C:/dev/n0`` holds the N1 work (the pinned
sources, the seven members' blobs and the compiler's view of them), the
generated field tables are regenerated and compared, and the cross-check is
run again into a temporary file and must give the same statuses. Nothing
here touches the NPU; the cross-check only reads blobs.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO

NOTES = REPO / "docs" / "HARDWARE_NOTES.md"
RESULT = REPO / "experiments" / "n1" / "crosscheck.json"
N0 = Path("C:/dev/n0")
N1_WORK = N0 / "work" / "n1"
NC_SOURCE = N0 / "src" / "npu_compiler"
VIEW_TOOL = N1_WORK / "viewtool" / "descriptor_view.exe"
OBJDUMP = REPO / "build" / "bin" / "npu-objdump.exe"

ROW = re.compile(
    r"^\| ((?:PLAT|ELF|CMX|BAR|INV|VAR|DMA)-(?:\d\d|F\d{3})) \|.*\| ([^|]+?) \|$"
)


def note_statuses() -> dict[str, str]:
    found: dict[str, str] = {}
    for line in NOTES.read_text("utf-8").splitlines():
        m = ROW.match(line.rstrip())
        if m:
            found[m.group(1)] = m.group(2).strip()
    return found


def result() -> dict[str, Any]:
    document: dict[str, Any] = json.loads(RESULT.read_text("utf-8"))
    return document


def test_the_notes_carry_the_committed_statuses() -> None:
    doc = result()
    want = {**doc["fact_status"], **doc["field_status"]}
    got = note_statuses()
    assert got == want


def test_the_committed_crosscheck_records_no_disagreement() -> None:
    summary = result()["summary"]
    assert len(summary["members"]) == 7
    assert summary["field_mismatches"] == 0
    assert summary["layout_mismatches"] == []
    assert summary["unexplained_bits"] == 0
    assert summary["structure_problems"] == 0
    assert summary["facts_disagreeing"] == []
    assert result()["manifest"]["device_run"] is False


def test_no_status_is_unchecked() -> None:
    assert "unchecked" not in set(note_statuses().values())


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, cwd=REPO, timeout=600
    )


@pytest.mark.skipif(
    not NC_SOURCE.is_dir(), reason="no pinned npu_compiler under C:/dev/n0"
)
def test_the_generated_field_tables_are_current() -> None:
    done = run_script(str(REPO / "scripts" / "n1_register_tables.py"), "--check")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.skipif(
    not (N1_WORK / "ir").is_dir()
    or not (N1_WORK / "view").is_dir()
    or not VIEW_TOOL.is_file(),
    reason="no N1 work (blobs, compiler view, descriptor_view) under C:/dev/n0",
)
@pytest.mark.skipif(not OBJDUMP.is_file(), reason="npu-objdump is not built")
def test_the_crosscheck_reproduces(tmp_path: Path) -> None:
    out = tmp_path / "crosscheck.json"
    done = run_script(str(REPO / "scripts" / "n1_crosscheck.py"), "--out", str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    again: dict[str, Any] = json.loads(out.read_text("utf-8"))
    committed = result()
    assert again["fact_status"] == committed["fact_status"]
    assert again["field_status"] == committed["field_status"]
    assert again["summary"] == committed["summary"]
    for name, member in again["members"].items():
        assert member["installed_blob_sha256"] == (
            committed["members"][name]["installed_blob_sha256"]
        )
