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


# =============================================================================
# Release 3.1.0: Option 2's gates (spec Section 19), read from the committed
# records (docs/RELEASE.md, the 3.1.0 section). Nothing here runs anything.
# =============================================================================

N = REPO / "experiments"


def test_n0_gate_a_self_built_blob_runs_and_matches_the_installed_output() -> None:
    reproduce = _json(N / "n0" / "reproduce.json")
    assert reproduce["prediction"]["confirmed"]
    comparison = reproduce["comparison"]["selfbuilt_vs_installed"]
    assert comparison["differing_bytes_by_region"] == {
        "info.compiler.hash": comparison["differing_bytes"]
    }
    run = _json(N / "n0" / "device-run.json")
    assert run["passed"] and run["failure"] is None
    assert run["checks"]["selfbuilt_equals_installed"]


def test_n1_gate_the_notes_agree_with_the_blobs_through_npu_objdump() -> None:
    crosscheck = _json(N / "n1" / "crosscheck.json")
    assert crosscheck["fact_disagreements"] == {}
    assert crosscheck["facts_without_a_note"] == []
    assert crosscheck["field_rows_not_matching_the_notes"] in ([], {})
    assert all(
        status.startswith("checked") for status in crosscheck["fact_status"].values()
    )
    reproduce = _json(N / "n1" / "reproduce.json")
    assert reproduce["summary"]["agreeing_count"] == len(crosscheck["members"])


def test_n2_gate_a_suite_model_runs_through_the_hybrid_path() -> None:
    hybrid = _json(N / "n2" / "hybrid.json")
    assert hybrid["summary"]["prediction_confirmed"]
    assert hybrid["summary"]["equal_count"] == len(hybrid["summary"]["compiled"])
    run = _json(N / "n2" / "device-run.json")
    assert run["passed"] and run["failure"] is None
    assert "lenet" in run["members"] and run["checks"]["lenet.hybrid_passed"]


def test_n3_gate_the_emitters_output_matches_and_its_timing_is_compared() -> None:
    comparison = _json(N / "n3" / "comparison.json")
    assert comparison["verdict"]["all_differences_explained"]
    assert comparison["main"]["differing_bytes_outside_hash_and_perf"] == 0
    run = _json(N / "n3" / "device-run.json")
    assert run["passed"] and run["failure"] is None
    assert run["checks"]["native_equals_one_tile"]
    assert run["checks"]["all_within_tolerance"]
    for name, bracket in run["timing"]["brackets"].items():
        assert bracket[0] <= run["timing"][name] <= bracket[1], name


def test_n4_gate_a_small_network_runs_natively() -> None:
    for name in ("comparison.json", "comparison-n4c.json"):
        assert _json(N / "n4" / name)["verdict"] == "explained", name
    first = _json(N / "n4" / "device-run.json")
    assert not first["passed"]
    assert first["failure"]["label"] == "mb_conv_native_t3"
    second = _json(N / "n4" / "device-run-2.json")
    assert second["passed"] and second["failure"] is None
    for check in (
        "mb_conv_native_t3_equals_installed",
        "resnet_native_t3_equals_native_t1",
        "resnet_native_t1_and_one_tile_within_tolerance",
        "all_within_tolerance",
        "no_device_failure",
    ):
        assert second["checks"][check], check
    # The fixed blobs are the ones the second run approved and ran.
    fixed = _json(N / "n4" / "fixed-blobs.json")["blobs"]
    assert set(second["approved"]) == {
        fixed["mb_conv_c64_h56_k3_f16.t3"]["n4c"]["sha256"],
        fixed["resnet_block.t3"]["n4c"]["sha256"],
    }


def test_the_default_path_is_unchanged_in_every_option2_phase() -> None:
    for record in (
        N / "n2" / "default-path.json",
        N / "n3" / "default-path.json",
        N / "n4" / "default-path.json",
        N / "n4" / "default-path-n4c.json",
    ):
        assert _json(record)["summary"]["all_unchanged"], record.name
    regression = _json(N / "r310" / "offline-regression.json")
    assert regression["summary"]["all_unchanged"]
