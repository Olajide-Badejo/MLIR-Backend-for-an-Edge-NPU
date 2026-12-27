# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""scripts/ovir_coverage.py on the committed tree and on broken copies.

Each broken copy is the committed sources and lit tests copied to a
temporary root with one thing taken away or changed, so every way the check
can fail is shown failing: an untested rule in each of the three layers, an
OpenVINO line that disagrees with the class arguments, a Serves line naming
no npu op, an npu op nothing serves, an npu op with no lowering test, and an
ovir op with no serialized layer test.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import REPO

SCRIPT = REPO / "scripts" / "ovir_coverage.py"
OPS_TD = Path("include/NPU/Dialect/OVIR/IR/OVIROps.td")
COPIED = (
    OPS_TD,
    Path("include/NPU/Dialect/NPU/IR/NPUOps.td"),
    Path("lib/Dialect/OVIR/IR/OVIROps.cpp"),
    Path("lib/Conversion/NPUToOVIR/NPUToOVIR.cpp"),
    Path("lib/Target/OpenVINOIR/OVIRToIR.cpp"),
    Path("lib/Target/IntelIE/OVIRToIE.cpp"),
    Path("lib/Target/NPUNative/OVIRToNative.cpp"),
    Path("lib/Target/NPUNative/Program.cpp"),
    Path("lib/Target/NPUNative/Encoding.h"),
    Path("include/NPU/Target/NPUNative/Network.h"),
    Path("docs/OVIR_REFERENCE.md"),
)
TEST_DIRS = (
    Path("test/Dialect/OVIR"),
    Path("test/Conversion/NPUToOVIR"),
    Path("test/Target/OpenVINOIR"),
    Path("test/Target/IntelIE"),
    Path("test/Target/NPUNative"),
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
    for relative in TEST_DIRS:
        shutil.copytree(REPO / relative, tmp_path / relative)
    return tmp_path


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} is not in {path}"
    path.write_text(text.replace(old, new), encoding="utf-8")


def drop_lines(path: Path, fragment: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert fragment in text, f"{fragment!r} is not in {path}"
    kept = [line for line in text.splitlines() if fragment not in line]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def failure(tree: Path) -> str:
    result = run(tree)
    assert result.returncode == 1, result.stdout
    assert "ovir-coverage: FAIL" in result.stdout
    return result.stdout


def test_the_committed_tree_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout
    assert "ovir.ScaledDotProductAttention: serialized layer" in result.stdout
    assert "npu.layer_norm: lowering" in result.stdout


def test_the_copy_passes(tree: Path) -> None:
    result = run(tree)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("test_file", "rule"),
    [
        (
            "test/Dialect/OVIR/invalid-data-movement.mlir",
            "expects every step to be nonzero",
        ),
        (
            "test/Conversion/NPUToOVIR/invalid-lowering.mlir",
            "needs a constant that overflows",
        ),
        ("test/Target/OpenVINOIR/invalid.mlir", "sits beside the model's function"),
        (
            "test/Target/IntelIE/invalid.mlir",
            "is not covered by the Intel IE emitter",
        ),
        (
            "test/Target/NPUNative/invalid.mlir",
            "has a dilation other than 1",
        ),
    ],
)
def test_an_untested_rule_fails(tree: Path, test_file: str, rule: str) -> None:
    drop_lines(tree / test_file, rule)
    assert rule in failure(tree)


def test_an_openvino_line_that_disagrees_fails(tree: Path) -> None:
    edit(tree / OPS_TD, "OpenVINO: Slice-8.", "OpenVINO: Slice-1.")
    assert "class arguments" in failure(tree)


def test_a_serves_line_naming_no_npu_op_fails(tree: Path) -> None:
    edit(tree / OPS_TD, "Serves: npu.relu.", "Serves: npu.relu, npu.tanh.")
    assert "npu.tanh, which is not an op" in failure(tree)


def test_an_npu_op_nothing_serves_fails(tree: Path) -> None:
    edit(tree / OPS_TD, "Serves: npu.gelu.", "Serves: npu.relu.")
    assert "npu.gelu is in no ovir op's Serves line" in failure(tree)


def test_an_npu_op_with_no_lowering_test_fails(tree: Path) -> None:
    drop_lines(tree / "test/Conversion/NPUToOVIR/lower-ops.mlir", "npu.gelu")
    assert "npu.gelu has no lit test of its lowering" in failure(tree)


def test_an_op_with_no_serialized_layer_test_fails(tree: Path) -> None:
    drop_lines(tree / "test/Target/OpenVINOIR/data.mlir", 'type="HSwish"')
    assert "ovir.HSwish has no lit test of its serialized layer" in failure(tree)


def test_a_diagnostic_it_cannot_read_fails(tree: Path) -> None:
    edit(
        tree / "lib/Target/OpenVINOIR/OVIRToIR.cpp",
        'return op.emitOpError() << "is not an ovir operation',
        'return op.emitError("x") << "is not an ovir operation',
    )
    assert "a diagnostic not written as" in failure(tree)
