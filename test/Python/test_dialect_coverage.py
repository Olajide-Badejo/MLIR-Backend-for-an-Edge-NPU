# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""scripts/dialect_coverage.py on the committed tree and on broken copies.

Each broken copy is the committed dialect and lit tests copied to a
temporary root with one thing taken away or added, so every way the check
can fail is shown failing: a verifier rule with no test, an op with no
generic form test, a diagnostic it cannot read, a census op type no op
names, and a Census name the census does not record.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import REPO

SCRIPT = REPO / "scripts" / "dialect_coverage.py"
IR = Path("include/NPU/Dialect/NPU/IR")
OPS_CPP = Path("lib/Dialect/NPU/IR/NPUOps.cpp")
TESTS = Path("test/Dialect/NPU")
COPIED = (
    IR / "NPUOps.td",
    IR / "NPUDialect.td",
    OPS_CPP,
    Path("docs/DIALECT_REFERENCE.md"),
    Path("experiments/p2/op_census.json"),
)


def run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--quiet"],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for relative in COPIED:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, tmp_path / relative)
    shutil.copytree(REPO / TESTS, tmp_path / TESTS)
    return tmp_path


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} is not in {path}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_the_committed_tree_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
    assert "rule: expects the slice to lie inside the input" in result.stdout


def test_the_copy_passes(tree: Path) -> None:
    assert run(tree).returncode == 0


def test_an_untested_rule_fails(tree: Path) -> None:
    invalid = tree / TESTS / "invalid-data-movement.mlir"
    text = invalid.read_text(encoding="utf-8")
    edited = "\n".join(
        line
        for line in text.splitlines()
        if "expects the element count to be unchanged" not in line
    )
    invalid.write_text(edited, encoding="utf-8")
    result = run(tree)
    assert result.returncode == 1
    assert "no expected-error exercises the rule 'expects the element count" in (
        result.stdout
    )


def test_an_op_without_a_generic_test_fails(tree: Path) -> None:
    edit(
        tree / TESTS / "ops-elementwise.mlir",
        '// GENERIC: "npu.gelu"',
        "// gelu generic check removed",
    )
    result = run(tree)
    assert result.returncode == 1
    assert "npu.gelu has no lit test of its generic form." in result.stdout


def test_an_unreadable_diagnostic_fails(tree: Path) -> None:
    with (tree / OPS_CPP).open("a", encoding="utf-8") as source:
        source.write('\nstatic void hidden(Operation *op) { op->emitError("x"); }\n')
    result = run(tree)
    assert result.returncode == 1
    assert 'a diagnostic not written as emitOpError() << "<literal>"' in result.stdout


def test_a_census_op_type_with_no_op_fails(tree: Path) -> None:
    edit(tree / IR / "NPUOps.td", "Census: Sigmoid.", "Census: Relu.")
    result = run(tree)
    assert result.returncode == 1
    assert "the census records Sigmoid, which no op's Census line names" in (
        result.stdout
    )


def test_a_census_name_the_census_lacks_fails(tree: Path) -> None:
    edit(tree / IR / "NPUOps.td", "Census: Sigmoid.", "Census: Sigmoid, Tanh.")
    result = run(tree)
    assert result.returncode == 1
    assert "a Census line names Tanh, which the census does not record" in (
        result.stdout
    )
