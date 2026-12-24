# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The C++ coverage floor's arithmetic (scripts/cpp_coverage.py, ADR 0043),
shown passing and failing on a small Cobertura file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "cpp_coverage.py"
ROOT = "C:\\work\\npu-mlir"

# lib/Runtime/Stats.cpp is linked into two binaries; line 3 runs only in the
# second. The LLVM header, the vendored header, the generated file and the
# test are not this project's sources and must not count.
COBERTURA = f"""<?xml version="1.0" encoding="utf-8"?>
<coverage line-rate="0.5" version="1.9">
  <packages>
    <package name="npu-run.exe">
      <classes>
        <class name="a" filename="{ROOT}\\lib\\Runtime\\Stats.cpp">
          <lines>
            <line number="1" hits="4"/><line number="2" hits="1"/>
            <line number="3" hits="0"/><line number="4" hits="0"/>
          </lines>
        </class>
        <class name="b" filename="C:\\llvm\\include\\llvm\\ADT\\StringRef.h">
          <lines><line number="1" hits="0"/></lines>
        </class>
        <class name="c" filename="{ROOT}\\third_party\\level-zero\\include\\ze_api.h">
          <lines><line number="1" hits="0"/></lines>
        </class>
      </classes>
    </package>
    <package name="NPURuntimeTests.exe">
      <classes>
        <class name="a" filename="{ROOT}\\lib\\Runtime\\Stats.cpp">
          <lines>
            <line number="1" hits="0"/><line number="2" hits="0"/>
            <line number="3" hits="2"/><line number="4" hits="0"/>
          </lines>
        </class>
        <class name="d" filename="{ROOT}\\build\\include\\NPU\\Dialect\\Ops.h.inc">
          <lines><line number="1" hits="0"/></lines>
        </class>
        <class name="e" filename="{ROOT}\\unittests\\Runtime\\StatsTest.cpp">
          <lines><line number="1" hits="0"/></lines>
        </class>
        <class name="f" filename="{ROOT.lower()}\\tools\\npu-run\\npu-run.cpp">
          <lines><line number="1" hits="1"/><line number="2" hits="0"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>
"""


def run(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "coverage.xml"
    path.write_text(COBERTURA, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--root", ROOT, *extra],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_lines_merge_over_binaries_and_only_own_sources_count(tmp_path: Path) -> None:
    # Stats.cpp: lines 1, 2, 3 covered by one binary or the other, 4 not;
    # npu-run.cpp: 1 of 2. Six lines, four covered.
    completed = run(tmp_path, "--floor", "60")
    assert completed.returncode == 0, completed.stderr
    assert "total: 66.7 % of 6 lines" in completed.stdout


def test_below_the_floor_is_red(tmp_path: Path) -> None:
    completed = run(tmp_path, "--floor", "70")
    assert completed.returncode == 1
    assert "below the floor" in completed.stderr


def test_a_file_with_none_of_the_sources_is_refused(tmp_path: Path) -> None:
    completed = run(tmp_path, "--root", "D:\\elsewhere")
    assert completed.returncode == 2
