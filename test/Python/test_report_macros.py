# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Law 3 for the report: every number in it traces to a committed result.

`report/scripts/results_to_tex.py` writes the report's macros and tables
from committed results (ADR 0062). This test checks, independently of the
script's own reading:

* the committed `report/generated/` files are what the script writes now;
* every macro's printed value is a faithful rounding (at the precision
  printed) of the field it names, read again here from a file tracked by
  git under `experiments/`;
* the tables set from the README's measured sections are exactly the
  README's tables, which `test_traceability.py` traces, and every number of
  the recheck and QDQ guard tables is a field of the files they name;
* every macro the report uses is defined, and every defined macro is used;
* no number appears in the report's prose except through a macro, beyond
  a short list of names that contain digits (defect and ADR ids, phase and
  level names, the architecture, release tags, issue numbers).

Each rule is shown failing.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "report"


def _load() -> ModuleType:
    path = REPORT / "scripts" / "results_to_tex.py"
    spec = importlib.util.spec_from_file_location("results_to_tex", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["results_to_tex"] = module
    spec.loader.exec_module(module)
    return module


tex = _load()


def is_a_faithful_rounding(printed: str, value: float) -> bool:
    digits = len(printed.split(".")[1]) if "." in printed else 0
    return round(float(value), digits) == float(printed)


def numeric_leaves(value: Any) -> set[float]:
    found: set[float] = set()
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, int | float):
        found.add(float(value))
    elif isinstance(value, dict):
        for child in value.values():
            found |= numeric_leaves(child)
    elif isinstance(value, list):
        for child in value:
            found |= numeric_leaves(child)
    return found


def tracked(path: str) -> bool:
    done = subprocess.run(
        ["git", "ls-files", "--error-unmatch", path],
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    return done.returncode == 0


# =============================================================================
# The macros.
# =============================================================================


def macro_problems(macros: tuple[Any, ...]) -> list[str]:
    problems = []
    for macro in macros:
        if not macro.source.startswith("experiments/"):
            problems.append(f"\\{macro.name}: {macro.source} is not a result")
            continue
        value: Any = json.loads((REPO / macro.source).read_text(encoding="utf-8"))
        for key in macro.keys:
            value = value[key]
        shown = tex.printed(macro)
        if macro.fmt == "count":
            ok = shown == str(len(value))
        elif macro.fmt == "ov":
            ok = str(value).startswith(shown + "-")
        elif macro.fmt == "str":
            ok = shown == str(value)
        elif macro.fmt == "sha8":
            ok = (
                re.fullmatch(r"[0-9a-f]{64}", str(value)) is not None
                and len(shown) == 8
                and str(value).startswith(shown)
            )
        elif macro.fmt == "checked":
            statuses = list(value.values())
            ok = shown == str(
                len(statuses)
                - sum(1 for v in statuses if v == "not exercised by these members")
            ) and all(
                v.startswith("checked on ") or v == "not exercised by these members"
                for v in statuses
            )
        else:
            ok = is_a_faithful_rounding(shown, value)
        if not ok:
            problems.append(f"\\{macro.name} = {shown} is not {macro.source}")
    return problems


def test_the_generated_files_are_current() -> None:
    assert tex.main(["--check"]) == 0


def test_the_check_goes_red_on_a_stale_generated_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """report.yml's `--check` step: one generated file that is not what the
    results give fails it."""
    target = (tex.OUT / "macros.tex").resolve()
    original = Path.read_text

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        text = original(self, *args, **kwargs)
        return text + "%\n" if self.resolve() == target else text

    monkeypatch.setattr(Path, "read_text", read_text)
    assert tex.main(["--check"]) == 1


def test_every_macro_traces_to_a_committed_result() -> None:
    assert macro_problems(tex.MACROS) == []
    for source in {m.source for m in tex.MACROS}:
        assert tracked(source), f"{source} is not committed"


def test_a_macro_that_names_another_value_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong = tex.Macro("Wrong", tex.LEVELS, ("cells",), "d")
    monkeypatch.setattr(tex, "printed", lambda macro: "113")
    assert macro_problems((wrong,)) == [f"\\Wrong = 113 is not {tex.LEVELS}"]
    outside = tex.Macro("Outside", "models/suite.json", ("schema",), "str")
    assert macro_problems((outside,))[0].startswith("\\Outside:")


def test_a_shortened_sha_or_a_checked_count_that_is_wrong_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sha = tex.Macro(
        "Sha", tex.N3_RUN, ("manifest", "blobs", "native", "sha256"), "sha8"
    )
    assert macro_problems((sha,)) == []
    checked = tex.Macro("Rows", tex.N1_CROSSCHECK, ("field_status",), "checked")
    assert macro_problems((checked,)) == []
    monkeypatch.setattr(tex, "printed", lambda macro: "deadbeef")
    assert macro_problems((sha,)) == [f"\\Sha = deadbeef is not {tex.N3_RUN}"]
    monkeypatch.setattr(tex, "printed", lambda macro: "454")
    assert macro_problems((checked,)) == [f"\\Rows = 454 is not {tex.N1_CROSSCHECK}"]


# =============================================================================
# The tables.
# =============================================================================


def test_the_readme_tables_are_the_readmes() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    pairs = {
        "tab_fp16.tex": ("<!-- measured:begin -->", "<!-- measured:end -->"),
        "tab_cost.tex": ("<!-- cost-model:begin -->", "<!-- cost-model:end -->"),
        "tab_int8.tex": ("<!-- int8:begin -->", "<!-- int8:end -->"),
        "tab_levels.tex": ("<!-- levels:begin -->", "<!-- levels:end -->"),
    }
    for name, (begin, end) in pairs.items():
        block = readme.split(begin, 1)[1].split(end, 1)[0]
        rows = tex.markdown_rows(block)
        committed = (REPORT / "generated" / name).read_text(encoding="utf-8")
        for row in rows[1:]:
            assert " & ".join(tex.cell(c) for c in row) + r" \\" in committed, name


def _cell_numbers(path: Path) -> list[str]:
    body = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.endswith(r"\\") and not line.startswith(("Case", "Member")):
            stripped = re.sub(r"\\texttt\{[^}]*\}", "", line)
            body.extend(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", stripped))
    return body


def test_every_number_of_the_p9_tables_is_a_field_of_its_files() -> None:
    recheck = set()
    for name in ("presence", "clamp", "reproduce"):
        recheck |= numeric_leaves(
            json.loads((tex.RECHECK / f"{name}.json").read_text(encoding="utf-8"))
        )
    for number in _cell_numbers(REPORT / "generated" / "tab_recheck.tex"):
        assert any(is_a_faithful_rounding(number, v) for v in recheck), number
    guard = set()
    for path in tex.QDQ_GUARD.glob("*.json"):
        guard |= numeric_leaves(json.loads(path.read_text(encoding="utf-8")))
    numbers = _cell_numbers(REPORT / "generated" / "tab_qdq_guard.tex")
    assert numbers
    for number in numbers:
        assert any(is_a_faithful_rounding(number, v) for v in guard), number


def _leaves_and_lengths(value: Any) -> set[float]:
    """The numeric leaves of a record, and the lengths of its lists (a
    table may print how many runs or seeds a record holds)."""
    found = numeric_leaves(value)
    if isinstance(value, dict):
        for child in value.values():
            found |= _leaves_and_lengths(child)
    elif isinstance(value, list):
        found.add(float(len(value)))
        for child in value:
            found |= _leaves_and_lengths(child)
    return found


def test_every_number_of_the_option2_runs_table_is_a_field_of_its_record() -> None:
    rows = tex.option2_runs_rows()
    assert [r[0] for r in rows[1:]] == [name for name, _ in tex.OPTION2_RUNS]
    for (_, source), row in zip(tex.OPTION2_RUNS, rows[1:], strict=True):
        assert tracked(source), source
        document = json.loads((REPO / source).read_text(encoding="utf-8"))
        assert row[2] == str(len(document["runs"]))
        assert row[3] == str(len(document["inputs"]["seeds"]))
        assert row[4] == str(document["npu_run"]["timed_runs"])
        assert row[5].startswith("yes" if document["passed"] else "no")
        leaves = _leaves_and_lengths(document)
        for number in re.findall(r"(?<![\w.])\d+(?![\w.])", " ".join(row[2:])):
            assert any(is_a_faithful_rounding(number, v) for v in leaves), number
    committed = (REPORT / "generated" / "tab_option2_runs.tex").read_text(
        encoding="utf-8"
    )
    for row in rows[1:]:
        assert " & ".join(tex.cell(c) for c in row) + r" \\" in committed


def test_every_number_of_the_n4_structure_table_is_a_field_of_the_comparison() -> None:
    document = json.loads((REPO / tex.N4_COMPARISON).read_text(encoding="utf-8"))
    leaves = numeric_leaves(document)
    numbers = _cell_numbers(REPORT / "generated" / "tab_option2_structure.tex")
    assert numbers
    for number in numbers:
        assert any(is_a_faithful_rounding(number, v) for v in leaves), number
    for stage, _ in tex.N4_STAGES:
        s = document["stages"][stage]
        assert s["prediction"]["matches"], stage
        row = next(r for r in tex.n4_structure_rows()[1:] if r[0] == stage)
        assert (
            row[2].split(" / ")[:2]
            == [str(s["prediction"]["predicted"]["sections"])] * 2
        )


# =============================================================================
# The prose.
# =============================================================================


def sources() -> dict[str, str]:
    files = [REPORT / "main.tex", *sorted((REPORT / "sections").glob("*.tex"))]
    return {
        p.relative_to(REPO).as_posix(): p.read_text(encoding="utf-8") for p in files
    }


_USED = re.compile(r"\\([A-Z][A-Za-z]+)\b")
#: Names that contain digits and are not numbers.
_NAMES = [
    r"D-\d{4}",
    r"ADRs? \d{4}(?:(?:,| and| to) \d{4})*",
    r"ADR\s+\d{4}",
    r"\d{4}(?= and| to|\))",  # the second id of "ADRs 0027 and 0029"
    r"Section~?\\?\w*\s?\d+(?:\.\d+)?",
    r"Sections? \d+(?:\.\d+)?",
    r"\bP\d\b",
    r"\bN\d\b",
    r"-O\d",
    r"NPU 5010",
    r"platform 5010",
    r"v?\d+\.\d+\.\d+",
    r"\\#\d+",
    r"\d{4}-\d{2}-\d{2}",
    r"\b11pt\b",
    r"margin=\d+in",
    r"\[\d+(?:\.\d+)?em\]",
    r"Apache 2\.0",
    r"top-\d",
    r"[Ll]aws? \d",
    r"Option \d",
]


def prose_numbers(text: str) -> list[str]:
    text = re.sub(r"(?<!\\)%.*", "", text)
    for command in ("texttt", "cite", "ref", "label", "input", "url", "bibliography"):
        text = re.sub(rf"\\{command}\{{[^}}]*\}}", "", text)
    text = re.sub(r"\\[A-Za-z]+", "", text)
    for name in _NAMES:
        text = re.sub(name, "", text)
    # A digit run that continues a word is part of a name (f16, INT8,
    # sha256, NPU_5_0), not a number.
    return re.findall(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?(?![A-Za-z_\d])", text)


def test_every_macro_used_is_defined_and_every_defined_one_used() -> None:
    defined = {m.name for m in tex.MACROS}
    used = set()
    for text in sources().values():
        used |= {m for m in _USED.findall(text) if m in defined or m[0].isupper()}
    # LaTeX's own commands that start with a capital letter.
    used -= {"LaTeX", "TeX"}
    assert used - defined == set(), "used and not defined"
    assert defined - used == set(), "defined and not used"


def test_no_number_in_the_prose_is_typed_by_hand() -> None:
    found = {name: prose_numbers(text) for name, text in sources().items()}
    assert {k: v for k, v in found.items() if v} == {}


def test_a_typed_number_in_the_prose_is_caught() -> None:
    assert prose_numbers("the median error is 41.2 percent") == ["41.2"]
    assert prose_numbers("over \\CostLayers{} layers (D-0093, ADR 0054)") == []
    assert prose_numbers("\\texttt{node\\_mean\\_11} at \\texttt{-O2}") == []
    assert prose_numbers("issue openvinotoolkit/openvino\\#40750") == []
    assert prose_numbers("f16 and INT8 with sha256") == []
    assert prose_numbers("it took 300 runs") == ["300"]
