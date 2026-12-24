# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Law 3: every number in the README traces to a committed result file.

Ported in shape from v2's ``test/Python/test_traceability.py`` at e1a94d3
(ADR 0039). The README's measured section sits between two markers. Each
row of its table names a suite member, and every number in the row must be
a faithful rounding (at the precision printed) of a field of that member's
committed result files; every number in the section's prose must be a
faithful rounding of a field of some committed result. Outside the section,
no number with a unit of measurement may appear at all, so a figure typed
into the introduction cannot dodge the check. Each rule is shown failing.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import pytest
from npu_bench import predictions, results

REPO: Final[Path] = Path(__file__).resolve().parents[2]
README: Final[Path] = REPO / "README.md"
BEGIN: Final[str] = "<!-- measured:begin -->"
END: Final[str] = "<!-- measured:end -->"

_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")

#: A number followed by a unit: what a measurement looks like in prose.
_MEASUREMENT = re.compile(
    r"(?<![\w.])\d+(?:\.\d+)?\s*(?:us|µs|ms|ns|s|%|percent|W|mW|mJ|inferences|/s)\b"
)

#: Numbers a measured section may print that are not measurements: the
#: optimisation level and the device's architecture.
NOT_MEASUREMENTS: Final[frozenset[str]] = frozenset({"0", "5010"})


def numeric_leaves(value: Any) -> set[float]:
    found: set[float] = set()
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, int | float):
        found.add(float(value))
    elif isinstance(value, dict):
        for key, child in value.items():
            if key.startswith("samples") or key in ("manifest", "content_hash"):
                continue
            found |= numeric_leaves(child)
    elif isinstance(value, list):
        for child in value:
            found |= numeric_leaves(child)
    return found


def quotable_by_member() -> dict[str, set[float]]:
    """Per member, every number of its results' metrics (samples excluded)."""
    by_member: dict[str, set[float]] = {}
    for path in results.committed_results(REPO):
        document = results.load_result(path)
        member = document["cell"]["member"]
        by_member.setdefault(member, set()).update(numeric_leaves(document["metrics"]))
    return by_member


def is_a_faithful_rounding(printed: str, recorded: set[float]) -> bool:
    value = float(printed)
    digits = len(printed.split(".")[1]) if "." in printed else 0
    return any(round(candidate, digits) == value for candidate in recorded)


def section(text: str) -> str:
    if BEGIN not in text or END not in text:
        return ""
    return text.split(BEGIN, 1)[1].split(END, 1)[0]


def table_rows(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or set(stripped) <= set("|-: "):
            continue
        rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    return rows[1:]  # the header row names columns, not numbers


def untraced(text: str, by_member: dict[str, set[float]]) -> list[str]:
    """Every problem with the README's numbers, as readable lines."""
    problems: list[str] = []
    block = section(text)
    everything = set().union(*by_member.values()) if by_member else set()
    for row in table_rows(block):
        member = row[0].strip("` ")
        if member not in by_member:
            problems.append(
                f"the row {row[0]!r} names no member with a committed result"
            )
            continue
        for cell in row[1:]:
            for match in _NUMBER.finditer(cell):
                if not is_a_faithful_rounding(match.group(1), by_member[member]):
                    problems.append(f"{match.group(1)} in the row of {member}")
    prose = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("|")
    )
    for match in _NUMBER.finditer(re.sub(r"`[^`]*`|\[[^\]]*\]\([^)]*\)", "", prose)):
        number = match.group(1)
        if number not in NOT_MEASUREMENTS and not is_a_faithful_rounding(
            number, everything
        ):
            problems.append(f"{number} in the measured section's prose")
    outside = text.replace(block, "") if block else text
    for match in _MEASUREMENT.finditer(re.sub(r"`[^`]*`", "", outside)):
        problems.append(f"{match.group(0)!r} outside the measured section")
    return problems


# =============================================================================
# The committed README.
# =============================================================================


def test_the_readme_has_a_measured_table_covering_the_suite() -> None:
    rows = table_rows(section(README.read_text(encoding="utf-8")))
    assert rows, "the README has no measured table between the markers"
    assert (
        len(rows) == 38
    ), f"the measured table has {len(rows)} rows, not the suite's 38"


def test_every_number_in_the_readme_traces_to_a_committed_result() -> None:
    by_member = quotable_by_member()
    assert by_member, "no committed result files"
    problems = untraced(README.read_text(encoding="utf-8"), by_member)
    assert not problems, "untraced numbers in README.md:\n" + "\n".join(problems)


def test_the_readme_results_were_measured_at_real_clean_commits() -> None:
    predictions.require_full_history("resolving the README results' commits")
    for path in results.committed_results(REPO):
        document = results.load_result(path)
        sha = document["manifest"]["git_sha"]
        assert predictions.commit_exists(
            sha
        ), f"{path.name} names {sha}, not a commit here"
        assert document["manifest"]["git_dirty"] is False, path.name


# =============================================================================
# The check, failing.
# =============================================================================

SAMPLE = f"""Intro with no figures.

{BEGIN}
Median device time over 6 sessions.

| Member | Device median (us) | IQR |
|---|---|---|
| `m` | 60.5 | 1.25 |
{END}
"""


def test_a_traced_readme_passes() -> None:
    assert untraced(SAMPLE, {"m": {60.4987, 1.25, 6.0}}) == []


def test_a_typed_number_in_the_table_is_caught() -> None:
    problems = untraced(SAMPLE.replace("60.5", "61.5"), {"m": {60.4987, 1.25, 6.0}})
    assert problems == ["61.5 in the row of m"]


def test_a_number_from_another_member_is_caught() -> None:
    problems = untraced(SAMPLE, {"m": {1.25, 6.0}, "other": {60.5}})
    assert problems == ["60.5 in the row of m"]


def test_a_typed_number_in_the_prose_is_caught() -> None:
    problems = untraced(
        SAMPLE.replace("6 sessions", "7 sessions"), {"m": {60.5, 1.25, 6.0}}
    )
    assert problems == ["7 in the measured section's prose"]


def test_a_measurement_outside_the_section_is_caught() -> None:
    text = SAMPLE.replace("Intro with no figures.", "It runs ResNet-18 in 0.8 ms.")
    problems = untraced(text, {"m": {60.5, 1.25, 6.0}})
    assert problems == ["'0.8 ms' outside the measured section"]


def test_a_readme_without_the_section_has_no_rows() -> None:
    assert table_rows(section("no markers")) == []


@pytest.mark.parametrize(
    ("printed", "recorded", "expected"),
    [
        ("60.5", {60.4987}, True),
        ("60.50", {60.4987}, True),
        ("60.49", {60.4987}, False),
        ("61", {60.6}, True),
        ("60", {60.6}, False),
    ],
)
def test_faithful_rounding(printed: str, recorded: set[float], expected: bool) -> None:
    assert is_a_faithful_rounding(printed, recorded) is expected
