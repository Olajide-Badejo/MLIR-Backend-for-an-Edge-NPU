# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""scripts/check-reachability.py against fixture dialects, and the real tree.

Each fixture is a small NPUOps.td and EXEMPTIONS.md written to a temporary
directory, so every failure mode is shown failing on purpose: an unexempted
op, a stale exemption, a closed gap still exempted, a missing classification,
a malformed entry, and an exemption whose phase has arrived. The last test
runs the checker on the committed tree, which is what CI's lint job does.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from conftest import REPO

SCRIPT = REPO / "scripts" / "check-reachability.py"

ALL_LAYERS = "import,lowering,serialization,compiler,execution,model"

TWO_OPS = """
def NPU_AddOp : NPU_BinaryOp<"add"> {
  let description = [{
    Reachability: imported computation.
  }];
}

def NPU_LongNameOp
    : NPU_Op<"long_name", [Pure]> {
  let description = [{
    Reachability: imported computation.
  }];
}
"""


def exemptions(*entries: str) -> str:
    block = "\n".join(entries)
    return f"# Exemptions\n\n## EXEMPT\n\n```\n# op layers date phase reason\n{block}\n```\n"


def run(
    tmp_path: Path,
    ops: str,
    exempt: str,
    evidence: dict[str, list[str]] | None = None,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    (tmp_path / "NPUOps.td").write_text(ops, encoding="utf-8")
    (tmp_path / "EXEMPTIONS.md").write_text(exempt, encoding="utf-8")
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    for layer, names in (evidence or {}).items():
        (evidence_dir / f"{layer}.json").write_text(
            json.dumps(
                {
                    "schema": "npu-reachability-evidence/1",
                    "layer": layer,
                    "ops": {name: "fixture" for name in names},
                }
            ),
            encoding="utf-8",
        )
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--ops-td",
            str(tmp_path / "NPUOps.td"),
            "--exemptions",
            str(tmp_path / "EXEMPTIONS.md"),
            "--evidence-dir",
            str(evidence_dir),
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_op_exempted_passes(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
        ),
    )
    assert result.returncode == 0, result.stdout
    assert "check-reachability: pass" in result.stdout
    assert "2 operations: 2 imported computation" in result.stdout


def test_one_unexempted_op_fails(tmp_path: Path) -> None:
    result = run(
        tmp_path, TWO_OPS, exemptions(f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture")
    )
    assert result.returncode == 1
    assert "npu.long_name  missing: " + ALL_LAYERS.replace(",", ", ") in result.stdout
    assert not re.search(r"npu\.add\s+missing", result.stdout)


def test_one_unexempted_layer_fails(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            "npu.long_name import,lowering,serialization,compiler,execution "
            "2026-12-23 P4 fixture",
        ),
    )
    assert result.returncode == 1
    assert "npu.long_name  missing: model" in result.stdout


def test_evidence_meets_a_layer(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            "npu.long_name lowering,serialization,compiler,execution,model "
            "2026-12-23 P4 fixture",
        ),
        {"import": ["npu.long_name"]},
    )
    assert result.returncode == 0, result.stdout
    assert "layers with an evidence file: import." in result.stdout


def test_exemption_for_a_missing_op_fails(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
            "npu.gone import 2026-12-23 P3 fixture",
        ),
    )
    assert result.returncode == 1
    assert "exempts npu.gone, which is not an operation" in result.stdout


def test_exemption_for_a_closed_gap_fails(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
        ),
        {"import": ["npu.add"]},
    )
    assert result.returncode == 1
    assert "the import evidence now covers it" in result.stdout


def test_unknown_layer_and_malformed_line_fail(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        TWO_OPS,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
            "npu.add simulation 2026-12-23 P4 fixture",
            "npu.add import 23 December P4 fixture",
        ),
    )
    assert result.returncode == 1
    assert "from 'simulation', which is not one of the layers" in result.stdout
    assert "is not an entry of the form" in result.stdout


def test_missing_classification_fails(tmp_path: Path) -> None:
    ops = TWO_OPS.replace("Reachability: imported computation.", "", 1)
    result = run(
        tmp_path,
        ops,
        exemptions(
            f"npu.add {ALL_LAYERS} 2026-12-23 P4 fixture",
            f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
        ),
    )
    assert result.returncode == 1
    assert "npu.add (NPU_AddOp) carries no classification" in result.stdout


def test_structural_op_is_not_held_to_import(tmp_path: Path) -> None:
    ops = TWO_OPS.replace(
        "Reachability: imported computation.", "Reachability: structural.", 1
    )
    entries = [
        "npu.add lowering,serialization,compiler,execution,model 2026-12-23 P4 x",
        f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
    ]
    assert run(tmp_path, ops, exemptions(*entries)).returncode == 0
    result = run(tmp_path, ops, exemptions(*entries, "npu.add import 2026-12-23 P4 x"))
    assert result.returncode == 1
    assert "structural op npu.add from 'import', which it is never held to" in (
        result.stdout
    )


def test_due_phase_fails_its_own_entries(tmp_path: Path) -> None:
    entries = exemptions(
        f"npu.add {ALL_LAYERS} 2026-12-23 P3 fixture",
        f"npu.long_name {ALL_LAYERS} 2026-12-23 P4 fixture",
    )
    assert run(tmp_path, TWO_OPS, entries, None, "--due", "P2").returncode == 0
    result = run(tmp_path, TWO_OPS, entries, None, "--due", "P3")
    assert result.returncode == 1
    assert "npu.add from 'import' until P3" in result.stdout
    assert "npu.long_name from" not in result.stdout


def test_the_committed_tree_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
    # From P3 the import and model layers have evidence; the four P4 layers
    # are held by exemptions alone, and every one must be gone by the P4 gate.
    assert "layers with an evidence file: import, model." in result.stdout
    p3 = subprocess.run(
        [sys.executable, str(SCRIPT), "--due", "P3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stdout
    due = subprocess.run(
        [sys.executable, str(SCRIPT), "--due", "P4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert due.returncode == 1
