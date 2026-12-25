# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Red proofs for the gates that had none of their own (spec Section 21,
item 6; `docs/GATES.md`).

Each test feeds a gate an input it must refuse and requires the refusal:

* the linters CI runs (reuse, ruff, black, mypy, clang-format), each on a
  small file with exactly one fault, with the project's own configuration,
  and pytest itself, on a failing test and on a run that collects none;
* every summary `--check` tool, and the README check, each against its
  committed file with one character changed: the tool passes on the
  committed file and fails on the changed one, so a `--check` that compared
  nothing would be caught;
* the levels check of P8, its tolerance and bitwise verdicts each fed an
  output it must refuse;
* check-npu, as lit and FileCheck on a copy of the harness test with one
  CHECK line changed, and the dialect references' staleness step, on a
  generated reference with one word changed (both need the build, and CI's
  build-and-test job runs them);
* the suite's hash check, on a cached model that is not the manifest's.

A linter that is not installed is a skip that names it; in CI the lock
installs all of them (`.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = Path(sys.executable).parent


def _tool(name: str) -> str:
    found = shutil.which(name, path=str(SCRIPTS)) or shutil.which(name)
    if found is None:
        pytest.skip(f"{name} is not installed in this environment")
    return found


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


# =============================================================================
# The linters.
# =============================================================================


def _project(tmp_path: Path) -> Path:
    """A copy of the project's lint configuration, with no sources."""
    shutil.copy(REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    return tmp_path


def test_reuse_goes_red_on_a_file_without_spdx(tmp_path: Path) -> None:
    reuse = _tool("reuse")
    root = tmp_path / "proj"
    (root / "LICENSES").mkdir(parents=True)
    shutil.copy(REPO / "LICENSES" / "MIT.txt", root / "LICENSES" / "MIT.txt")
    good = root / "good.py"
    # REUSE-IgnoreStart
    good.write_text(
        "# SPDX-FileCopyrightText: 2026 Olajide Badejo\n"
        "#\n# SPDX-License-Identifier: MIT\nX = 1\n",
        encoding="utf-8",
    )
    # REUSE-IgnoreEnd
    assert _run([reuse, "--root", str(root), "lint"], root).returncode == 0
    (root / "bad.py").write_text("X = 1\n", encoding="utf-8")
    assert _run([reuse, "--root", str(root), "lint"], root).returncode != 0


def test_ruff_goes_red_on_an_unused_import(tmp_path: Path) -> None:
    ruff = _tool("ruff")
    root = _project(tmp_path)
    (root / "ok.py").write_text("import os\n\nprint(os.sep)\n", encoding="utf-8")
    assert _run([ruff, "check", "ok.py"], root).returncode == 0
    (root / "bad.py").write_text("import os\n", encoding="utf-8")
    assert _run([ruff, "check", "bad.py"], root).returncode != 0


def test_black_goes_red_on_unformatted_code(tmp_path: Path) -> None:
    black = _tool("black")
    root = _project(tmp_path)
    (root / "ok.py").write_text("x = [1, 2]\n", encoding="utf-8")
    assert _run([black, "--check", "ok.py"], root).returncode == 0
    (root / "bad.py").write_text("x = [ 1,2 ]\n", encoding="utf-8")
    assert _run([black, "--check", "bad.py"], root).returncode != 0


def test_mypy_goes_red_on_an_untyped_function(tmp_path: Path) -> None:
    mypy = _tool("mypy")
    root = _project(tmp_path)
    (root / "ok.py").write_text("def f(x: int) -> int:\n    return x\n", "utf-8")
    assert _run([mypy, "ok.py"], root).returncode == 0
    (root / "bad.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    assert _run([mypy, "bad.py"], root).returncode != 0


def test_clang_format_goes_red_on_unformatted_cpp(tmp_path: Path) -> None:
    clang_format = _tool("clang-format")
    shutil.copy(REPO / ".clang-format", tmp_path / ".clang-format")
    ok = tmp_path / "ok.cpp"
    ok.write_text("int f(int x) { return x; }\n", encoding="utf-8")
    command = [clang_format, "--dry-run", "--Werror"]
    assert _run([*command, "ok.cpp"], tmp_path).returncode == 0
    bad = tmp_path / "bad.cpp"
    bad.write_text("int   f( int x ){return x;}\n", encoding="utf-8")
    assert _run([*command, "bad.cpp"], tmp_path).returncode != 0


def test_pytest_goes_red_on_a_failing_test_and_on_none_collected(
    tmp_path: Path,
) -> None:
    """The pytest steps of CI, with the project's configuration: one failing
    test is exit 1, and a run that collects nothing is exit 5, never 0."""
    project = _project(tmp_path)
    tests = project / "test" / "Python"
    tests.mkdir(parents=True)
    (tests / "test_one.py").write_text(
        "def test_passes() -> None:\n    assert True\n", encoding="utf-8"
    )
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    assert _run(command, project).returncode == 0
    (tests / "test_two.py").write_text(
        "def test_fails() -> None:\n    assert False\n", encoding="utf-8"
    )
    assert _run(command, project).returncode == 1
    (tests / "test_one.py").unlink()
    (tests / "test_two.py").unlink()
    assert _run(command, project).returncode == 5


# =============================================================================
# The summary --check tools and the README check.
# =============================================================================


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"red_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _change_one_character(text: str, before: str | None = None) -> str:
    """The committed text with its last digit changed, or the last digit
    before the marker `before`."""
    end = text.index(before) if before is not None else len(text)
    for i in range(end - 1, -1, -1):
        if text[i].isdigit():
            return text[:i] + str((int(text[i]) + 1) % 10) + text[i + 1 :]
    raise AssertionError("no digit to change")


#: (script, its --check arguments, the committed file it compares).
CHECKS = [
    ("quant_summary", ["--check"], "experiments/p7/summary.json"),
    ("headline", ["--check"], "experiments/p7/headline.json"),
    ("crosscheck", ["summary", "--check"], "experiments/p7/crosscheck/summary.json"),
    ("evaluate", ["summary", "--check"], "experiments/p7/accuracy/summary.json"),
    ("evaluate", ["summary", "--check"], "experiments/p8/accuracy/summary.json"),
    ("ablation", ["--check"], "experiments/p8/ablation/summary.json"),
    ("levels_agreement", ["summary", "--check"], "experiments/p8/levels/summary.json"),
    ("cpu_partition", ["summary", "--check"], "experiments/p8/cpu/summary.json"),
    (
        "mixed_precision",
        ["policy", "--check"],
        "experiments/p8/mixed_precision/policy.json",
    ),
    ("readme_measured", ["--check"], "README.md"),
]


def _with_changed(
    monkeypatch: pytest.MonkeyPatch, target: Path
) -> Callable[[Any], str]:
    original = Path.read_text
    # The README check regenerates only its marked sections: change a
    # number inside one.
    before = "<!-- measured:end -->" if target.name == "README.md" else None
    changed = _change_one_character(original(target, encoding="utf-8"), before)

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.resolve() == target.resolve():
            return changed
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    return read_text


@pytest.mark.parametrize(
    "script, arguments, committed",
    CHECKS,
    ids=[f"{s}:{Path(c).parent.name or c}" for s, _, c in CHECKS],
)
def test_a_check_passes_on_the_committed_file_and_fails_on_a_changed_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: str,
    arguments: list[str],
    committed: str,
) -> None:
    module = _load(script)
    assert module.main(arguments) == 0, capsys.readouterr()
    _with_changed(monkeypatch, REPO / committed)
    assert module.main(arguments) != 0


def test_changing_one_character_changes_the_last_digit() -> None:
    assert _change_one_character("a 19 b") == "a 10 b"
    assert _change_one_character(textwrap.dedent("x 9\ny")) == "x 0\ny"
    assert _change_one_character("1 <m> 2", before="<m>") == "2 <m> 2"
    with pytest.raises(AssertionError):
        _change_one_character("none")


# =============================================================================
# The levels check (`scripts/levels_agreement.py`, P8): its two verdicts on
# a cell, the tolerance comparison and the bitwise comparison, each fed an
# output it must refuse.
# =============================================================================


def test_the_levels_tolerance_check_goes_red_outside_the_bound() -> None:
    import numpy as np

    levels_agreement = _load("levels_agreement")
    reference = np.array([1.0, -2.0, 0.5])
    sigma = np.array([0.01, 0.01, 0.01])
    inside = levels_agreement.agreement(reference + 0.001, reference, sigma, None)
    assert inside["passed"] is True
    outside = levels_agreement.agreement(reference + 1.0, reference, sigma, None)
    assert outside["passed"] is False
    assert outside["ratio"] > 1.0
    exact = levels_agreement.agreement(
        np.array([0.0, 1e-9]), np.zeros(2), np.zeros(2), None
    )
    assert exact["passed"] is False


def test_the_levels_bitwise_check_goes_red_on_one_changed_bit() -> None:
    import numpy as np

    levels_agreement = _load("levels_agreement")
    a = np.arange(6, dtype=np.float16).reshape(2, 3)
    b = a.copy()
    assert levels_agreement.bitwise_equal([a], [b])
    b.view(np.uint16)[1, 2] ^= 1
    assert not levels_agreement.bitwise_equal([a], [b])
    assert not levels_agreement.bitwise_equal([a], [a.astype(np.float32)])


# =============================================================================
# check-npu: lit with FileCheck, the way the suite runs them. A copy of the
# P0 harness test passes in a scratch suite and fails with one CHECK line
# changed, so a lit run that checked nothing would be caught. Needs the
# built npu-opt and the LLVM tools its build was configured with.
# =============================================================================


def _llvm_tools_dir(npu_opt: Path) -> Path:
    import re

    site = npu_opt.parent.parent / "test" / "lit.site.cfg.py"
    if not site.is_file():
        pytest.skip(f"no lit site config at {site}")
    found = re.search(
        r'config\.llvm_tools_dir = lit_config\.substitute\("([^"]+)"\)',
        site.read_text(encoding="utf-8"),
    )
    if found is None:
        pytest.skip(f"{site} names no llvm_tools_dir")
    return Path(found.group(1))


LIT_CONFIG = """\
import os

import lit.formats

config.name = "red"
config.test_format = lit.formats.ShTest(False)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.test_source_root
config.environment["PATH"] = os.pathsep.join(
    [{tools!r}, {llvm!r}, os.environ.get("PATH", "")]
)
"""


def test_check_npu_goes_red_on_a_changed_check_line(tmp_path: Path) -> None:
    from conftest import find_tool

    npu_opt = find_tool("npu-opt")
    llvm = _llvm_tools_dir(npu_opt)
    lit = llvm / "llvm-lit.py"
    if not lit.is_file():
        pytest.skip(f"no llvm-lit.py in {llvm}")
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "lit.cfg.py").write_text(
        LIT_CONFIG.format(tools=str(npu_opt.parent), llvm=str(llvm)),
        encoding="utf-8",
    )
    source = (REPO / "test" / "Smoke" / "npu-opt-roundtrip.mlir").read_text(
        encoding="utf-8"
    )
    test = suite / "roundtrip.mlir"
    test.write_text(source, encoding="utf-8")
    green = _run([sys.executable, str(lit), "-q", str(suite)], cwd=tmp_path)
    assert green.returncode == 0, green.stdout + green.stderr

    check = "// ROUNDTRIP: arith.addf"
    assert check in source
    test.write_text(source.replace(check, "// ROUNDTRIP: arith.mulf"), encoding="utf-8")
    red = _run([sys.executable, str(lit), "-q", str(suite)], cwd=tmp_path)
    assert red.returncode != 0
    assert "roundtrip.mlir" in red.stdout + red.stderr


# =============================================================================
# The suite's hash check (CI's suite job): a cached model whose bytes are not
# the manifest's is refused before anything reads it.
# =============================================================================


def test_the_suite_refuses_a_model_whose_hash_is_not_the_manifests(
    tmp_path: Path,
) -> None:
    import npu_suite.manifest as suite

    member = next(m for m in suite.members(suite.load_manifest()) if m.name == "lenet")
    path = member.onnx_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the exported model")
    with pytest.raises(ValueError, match="the manifest pins"):
        suite.load_verified(member, tmp_path)


# =============================================================================
# The dialect references are current (CI's build-and-test): the copy step of
# `npu-dialect-doc` run on the build's generated reference must reproduce
# the committed file exactly, and a committed file with one word changed
# must differ, which is what the step's `git diff --exit-code` reports. Needs
# the generated reference, which `npu-dialect-doc` writes into the build.
# =============================================================================


@pytest.mark.parametrize(
    "dialect, committed",
    [("NPU", "DIALECT_REFERENCE.md"), ("OVIR", "OVIR_REFERENCE.md")],
)
def test_a_stale_dialect_reference_is_caught(
    tmp_path: Path, dialect: str, committed: str
) -> None:
    from conftest import find_tool

    build = find_tool("npu-opt").parent.parent
    generated = build / "docs" / dialect / f"{dialect}DialectReference.md"
    if not generated.is_file():
        pytest.skip(
            f"{generated} does not exist; run cmake --build <build> --target "
            "npu-dialect-doc"
        )
    sources = list((REPO / "include" / "NPU" / "Dialect" / dialect / "IR").glob("*.td"))
    if max(s.stat().st_mtime for s in sources) > generated.stat().st_mtime:
        # A build whose generated reference predates the ODS source tests
        # the build, not the step; CI regenerates it just before this test.
        pytest.skip(
            f"{generated} is older than the ODS source; run cmake --build "
            "<build> --target npu-dialect-doc"
        )
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not on PATH")

    def write(source: Path, output: Path) -> bytes:
        done = _run(
            [
                cmake,
                f"-DGENERATED={source}",
                f"-DOUTPUT={output}",
                f"-DDIALECT={dialect}",
                "-P",
                str(REPO / "cmake" / "WriteDialectReference.cmake"),
            ],
            cwd=tmp_path,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return output.read_bytes()

    current = (REPO / "docs" / committed).read_bytes()
    assert write(generated, tmp_path / "current.md") == current
    # An ODS description changed and the reference not regenerated.
    text = generated.read_bytes()
    edited = tmp_path / "edited.md"
    edited.write_bytes(text.replace(b"operation", b"operator", 1))
    assert edited.read_bytes() != text
    assert write(edited, tmp_path / "stale.md") != current
