# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The definition of done of spec Section 21, read from the committed
results (`docs/RELEASE.md`, which names this file as the one command that
re-verifies items 1, 3 and 7). Nothing here needs the NPU: the results were
measured on it, and these tests check that the committed files say what
the release claims.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from npu_suite import manifest as suite

REPO = Path(__file__).resolve().parents[2]
LEVELS = REPO / "experiments" / "p8" / "levels"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _members() -> set[str]:
    return {m.name for m in suite.members(suite.load_manifest())}


def test_item_1_every_member_passes_both_references_at_every_level() -> None:
    summary = _json(LEVELS / "summary.json")
    assert set(summary["members"]) == _members()
    for name, row in summary["members"].items():
        assert set(row["levels"]) == {"O0", "O1", "O2"}, name
        for level, cell in row["levels"].items():
            assert cell["passed"], f"{name} at {level}"
    assert summary["cells"] == summary["cells_passed"] == 3 * len(_members())


def test_item_3_npu_run_agrees_with_openvino_on_every_committed_blob() -> None:
    suite_o0 = _json(REPO / "experiments" / "p4" / "suite_o0.json")
    assert {m["name"] for m in suite_o0["members"]} == _members()
    for member in suite_o0["members"]:
        assert member["checks"]["npu_run_equals_openvino_bitwise"], member["name"]
    for name in _members():
        document = _json(LEVELS / f"{name}.json")
        for level, record in document["levels"].items():
            checks = record["checks"]
            assert checks["npu_run_equals_openvino_bitwise"], f"{name} {level}"
            assert checks["npu_run_deterministic"], f"{name} {level}"
    oracle = _json(REPO / "experiments" / "p1" / "oracle.json")
    assert oracle["result"] == "pass"


def test_item_7_the_docs_set_is_complete() -> None:
    docs = REPO / "docs"
    for name in (
        "ARCHITECTURE.md",
        "DIALECT_REFERENCE.md",
        "OVIR_REFERENCE.md",
        "PASSES.md",
        "FRONTEND.md",
        "RUNTIME.md",
        "MEASUREMENT.md",
        "BUILD.md",
        "DESIGN_DECISIONS.md",
        "ENGINEERING_LOG.md",
        "DEFECT_LOG.md",
        "GATES.md",
        "RELEASE.md",
        "README.md",
    ):
        assert (docs / name).is_file(), name
    index = (docs / "README.md").read_text(encoding="utf-8")
    for path in sorted(docs.glob("*.md")):
        if path.name != "README.md":
            assert path.name in index, f"docs/README.md does not list {path.name}"
    adrs = sorted((docs / "adr").glob("[0-9][0-9][0-9][0-9]-*.md"))
    table = (docs / "DESIGN_DECISIONS.md").read_text(encoding="utf-8")
    for adr in adrs:
        assert adr.name in table, f"DESIGN_DECISIONS.md does not list {adr.name}"
