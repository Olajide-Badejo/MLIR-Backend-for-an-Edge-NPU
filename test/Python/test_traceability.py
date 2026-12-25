# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Law 3: every number in the README traces to a committed result file.

Ported in shape from v2's ``test/Python/test_traceability.py`` at e1a94d3
(ADR 0039). The README's measured section sits between two markers. Each
row of its table names a suite member, and every number in the row must be
a faithful rounding (at the precision printed) of a field of that member's
committed result files; every number in the section's prose must be a
faithful rounding of a field of some committed result. The cost model's
section (its own markers) traces each row to its summary in
``experiments/p6/validation_error.json``, a report CI recomputes from
committed results (``test_cost_model.py``). Outside the two sections, no
number with a unit of measurement may appear at all, so a figure typed
into the introduction cannot dodge the check. Each rule is shown failing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Final

import pytest
from npu_bench import predictions, results

REPO: Final[Path] = Path(__file__).resolve().parents[2]
README: Final[Path] = REPO / "README.md"
BEGIN: Final[str] = "<!-- measured:begin -->"
END: Final[str] = "<!-- measured:end -->"
COST_BEGIN: Final[str] = "<!-- cost-model:begin -->"
COST_END: Final[str] = "<!-- cost-model:end -->"
VALIDATION: Final[Path] = REPO / "experiments" / "p6" / "validation_error.json"
INT8_BEGIN: Final[str] = "<!-- int8:begin -->"
INT8_END: Final[str] = "<!-- int8:end -->"
P7_SUMMARY: Final[Path] = REPO / "experiments" / "p7" / "summary.json"
LEVELS_BEGIN: Final[str] = "<!-- levels:begin -->"
LEVELS_END: Final[str] = "<!-- levels:end -->"
ABLATION: Final[Path] = REPO / "experiments" / "p8" / "ablation" / "summary.json"
P8_ACCURACY: Final[Path] = REPO / "experiments" / "p8" / "accuracy" / "summary.json"

#: Numbers the levels section may print that are not measurements: the
#: confidence level, the optimization levels, the protocol's phase and the
#: session numbers.
LEVELS_NOT_MEASUREMENTS: Final[frozenset[str]] = frozenset(
    {"95", "0", "1", "2", "5", "7"}
)

#: A number with its sign, a plus included: the INT8 section prints deltas.
_DELTA = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)(?![\w.])")

#: Numbers the INT8 section's prose may print that are not measurements:
#: the interval's confidence level and the optimisation level.
INT8_NOT_MEASUREMENTS: Final[frozenset[str]] = frozenset({"95", "0"})

_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")

#: A number with its sign: the cost model section prints signed biases.
_SIGNED = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])")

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


def section(text: str, begin: str = BEGIN, end: str = END) -> str:
    if begin not in text or end not in text:
        return ""
    return text.split(begin, 1)[1].split(end, 1)[0]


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
    cost = section(outside, COST_BEGIN, COST_END)
    outside = outside.replace(cost, "") if cost else outside
    int8 = section(outside, INT8_BEGIN, INT8_END)
    outside = outside.replace(int8, "") if int8 else outside
    levels = section(outside, LEVELS_BEGIN, LEVELS_END)
    outside = outside.replace(levels, "") if levels else outside
    for match in _MEASUREMENT.finditer(re.sub(r"`[^`]*`", "", outside)):
        problems.append(f"{match.group(0)!r} outside the measured section")
    return problems


def cost_untraced(text: str, report: dict[str, Any]) -> list[str]:
    """Every number of the cost model section that is not a rounding of its
    summary in the validation report (which CI recomputes from committed
    results, ``test_cost_model.py``): a layer type's row from that type's
    summary, the pooled and per member rows from theirs, the prose from
    those and from a member's device time error."""
    problems: list[str] = []
    block = section(text, COST_BEGIN, COST_END)
    pooled = numeric_leaves(report["busy_all_layers"])
    device = numeric_leaves(report["device"])
    per_member = {
        float(m[k])
        for m in report.get("members", {}).values()
        for k in ("ape", "signed_pct")
    }
    for row in table_rows(block):
        label = row[0].strip("` ")
        if label == "All layers":
            recorded = pooled
        elif label.startswith("Device time"):
            recorded = device
        elif label in report["busy_by_layer_type"]:
            recorded = numeric_leaves(report["busy_by_layer_type"][label])
        else:
            problems.append(f"the row {row[0]!r} names no layer type of the report")
            continue
        for cell in row[1:]:
            for match in _SIGNED.finditer(cell):
                if not is_a_faithful_rounding(match.group(1), recorded):
                    problems.append(f"{match.group(1)} in the row of {label}")
    prose = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("|")
    )
    for match in _NUMBER.finditer(re.sub(r"`[^`]*`|\[[^\]]*\]\([^)]*\)", "", prose)):
        number = match.group(1)
        if number not in NOT_MEASUREMENTS and not is_a_faithful_rounding(
            number, pooled | device | per_member
        ):
            problems.append(f"{number} in the cost model section's prose")
    return problems


def int8_untraced(text: str, summary: dict[str, Any]) -> list[str]:
    """Every number of the INT8 section that is not a rounding of P7's
    summary (which CI recomputes from the committed accuracy, guard and
    latency files, ``test_quantization_accuracy.py``): a row's numbers from
    that member's accuracy and latency entries, the prose from the whole
    summary."""
    problems: list[str] = []
    block = section(text, INT8_BEGIN, INT8_END)
    everything = numeric_leaves(summary)
    for row in table_rows(block):
        member = row[0].strip("` ")
        if member not in summary.get("accuracy", {}):
            problems.append(f"the row {row[0]!r} names no member of the summary")
            continue
        recorded = numeric_leaves(summary["accuracy"][member]) | numeric_leaves(
            summary["latency"]["members"].get(member, {})
        )
        for cell in row[1:]:
            for match in _DELTA.finditer(re.sub(r"`[^`]*`", "", cell)):
                if not is_a_faithful_rounding(match.group(1), recorded):
                    problems.append(f"{match.group(1)} in the INT8 row of {member}")
    prose = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("|")
    )
    for match in _NUMBER.finditer(re.sub(r"`[^`]*`|\[[^\]]*\]\([^)]*\)", "", prose)):
        number = match.group(1)
        if number not in INT8_NOT_MEASUREMENTS and not is_a_faithful_rounding(
            number, everything
        ):
            problems.append(f"{number} in the INT8 section's prose")
    return problems


def levels_untraced(
    text: str, ablation: dict[str, Any], accuracy: dict[str, Any]
) -> list[str]:
    """Every number of the levels section that is not a rounding of P8's
    ablation summary or accuracy summary (both recomputed in CI): a row's
    numbers from that member's entries in either, the prose from both
    whole."""
    problems: list[str] = []
    block = section(text, LEVELS_BEGIN, LEVELS_END)
    everything = numeric_leaves(ablation) | numeric_leaves(accuracy)
    for row in table_rows(block):
        member = row[0].strip("` ")
        if member not in ablation.get("members", {}):
            problems.append(f"the row {row[0]!r} names no member of the ablation")
            continue
        recorded = numeric_leaves(ablation["members"][member]) | numeric_leaves(
            accuracy.get("datasets", {}).get("imagenetv2", {}).get(member, {})
        )
        for cell in row[1:]:
            for match in _DELTA.finditer(re.sub(r"`[^`]*`", "", cell)):
                if not is_a_faithful_rounding(match.group(1), recorded):
                    problems.append(f"{match.group(1)} in the levels row of {member}")
    prose = "\n".join(
        line for line in block.splitlines() if not line.strip().startswith("|")
    )
    for match in _NUMBER.finditer(re.sub(r"`[^`]*`|\[[^\]]*\]\([^)]*\)", "", prose)):
        number = match.group(1)
        if number not in LEVELS_NOT_MEASUREMENTS and not is_a_faithful_rounding(
            number, everything
        ):
            problems.append(f"{number} in the levels section's prose")
    return problems


def test_a_typed_levels_number_is_caught() -> None:
    ablation = {
        "members": {
            "m": {
                "variants": {
                    "O2": {"device_us": {"sessions": {"s1": {"median": 240.3}}}}
                }
            }
        }
    }
    accuracy = {
        "datasets": {
            "imagenetv2": {
                "m": {
                    "runs": {
                        "O2": {
                            "percent": {
                                "top1": 56.91,
                                "delta_vs_fp32": {"top1": {"delta": -0.36}},
                            }
                        }
                    }
                }
            }
        }
    }
    sample = (
        f"{LEVELS_BEGIN}\nTwo sessions, 95 percent intervals.\n\n"
        "| Model | O2 | Top-1 | Delta |\n|---|---|---|---|\n"
        f"| `m` | 240 | 56.9 | -0.36 |\n{LEVELS_END}\n"
    )
    assert levels_untraced(sample, ablation, accuracy) == []
    assert levels_untraced(
        sample.replace("| 240 |", "| 241 |"), ablation, accuracy
    ) == ["241 in the levels row of m"]
    assert levels_untraced(sample.replace("-0.36", "+0.36"), ablation, accuracy) == [
        "+0.36 in the levels row of m"
    ]
    assert levels_untraced(sample.replace("Two", "Two 3.5"), ablation, accuracy) == [
        "3.5 in the levels section's prose"
    ]


def test_every_levels_number_traces_to_the_p8_summaries() -> None:
    text = README.read_text(encoding="utf-8")
    if LEVELS_BEGIN not in text:
        pytest.skip("the README has no levels section yet")
    assert table_rows(section(text, LEVELS_BEGIN, LEVELS_END)), "no levels table"
    ablation = json.loads(ABLATION.read_text(encoding="utf-8"))
    accuracy = json.loads(P8_ACCURACY.read_text(encoding="utf-8"))
    problems = levels_untraced(text, ablation, accuracy)
    assert not problems, "untraced levels numbers:\n" + "\n".join(problems)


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


def test_every_cost_model_number_traces_to_the_validation_report() -> None:
    text = README.read_text(encoding="utf-8")
    assert table_rows(section(text, COST_BEGIN, COST_END)), "no cost model table"
    report = json.loads(VALIDATION.read_text(encoding="utf-8"))
    problems = cost_untraced(text, report)
    assert not problems, "untraced cost model numbers:\n" + "\n".join(problems)


def test_every_int8_number_traces_to_the_p7_summary() -> None:
    text = README.read_text(encoding="utf-8")
    assert table_rows(section(text, INT8_BEGIN, INT8_END)), "no INT8 table"
    summary = json.loads(P7_SUMMARY.read_text(encoding="utf-8"))
    problems = int8_untraced(text, summary)
    assert not problems, "untraced INT8 numbers:\n" + "\n".join(problems)


def test_a_typed_int8_number_is_caught() -> None:
    summary = {
        "accuracy": {"m": {"runs": {"fp32": {"percent": {"top1": 57.27}}}}},
        "latency": {"members": {"m": {"device_us": {"int8": [650.2, 655.9]}}}},
        "other": {"n": 10000},
    }
    sample = (
        f"{INT8_BEGIN}\n10000 images, 95 percent intervals.\n\n"
        "| Model | FP32 | Delta | Device |\n|---|---|---|---|\n"
        f"| `m` | 57.3 | -57.3 | 650 / 656 |\n{INT8_END}\n"
    )
    # A sign is part of the number.
    assert int8_untraced(sample, summary) == ["-57.3 in the INT8 row of m"]
    sample = sample.replace("-57.3", "+57.27")
    assert int8_untraced(sample, summary) == []
    assert int8_untraced(sample.replace("| 57.3 |", "| 57.4 |"), summary) == [
        "57.4 in the INT8 row of m"
    ]
    assert int8_untraced(sample.replace("650 /", "651 /"), summary) == [
        "651 in the INT8 row of m"
    ]
    assert int8_untraced(sample.replace("10000", "10001"), summary) == [
        "10001 in the INT8 section's prose"
    ]
    # A measurement beside the section, outside it, is caught.
    text = sample + "INT8 is 2 ms faster.\n"
    assert untraced(text, {}) == ["'2 ms' outside the measured section"]


def test_a_typed_cost_model_number_is_caught() -> None:
    report = {
        "busy_all_layers": {"n": 9, "median_ape": 21.04, "p90_ape": 50.0},
        "device": {"n": 3, "median_ape": 12.34, "p90_ape": 30.0},
        "busy_by_layer_type": {
            "MatMul/DPU": {"n": 4, "median_ape": 7.04, "bias_pct": -3.01}
        },
    }
    sample = (
        f"{COST_BEGIN}\nmedian 21.0 percent, device 12.3 percent.\n\n"
        "| Layer type | Layers | Median | Bias |\n|---|---|---|---|\n"
        "| `MatMul/DPU` | 4 | 7.0 | -3.0 |\n"
        f"| All layers | 9 | 21.0 | 21.0 |\n{COST_END}\n"
    )
    assert cost_untraced(sample, report) == []
    # A sign is part of the number.
    assert cost_untraced(sample.replace("| -3.0 |", "| 3.0 |"), report) == [
        "3.0 in the row of MatMul/DPU"
    ]
    assert cost_untraced(sample.replace("| 7.0 |", "| 7.5 |"), report) == [
        "7.5 in the row of MatMul/DPU"
    ]
    # A number from another row's summary is not this row's.
    assert cost_untraced(sample.replace("| 4 | 7.0 |", "| 9 | 7.0 |"), report) == [
        "9 in the row of MatMul/DPU"
    ]
    assert cost_untraced(sample.replace("device 12.3", "device 13.3"), report) == [
        "13.3 in the cost model section's prose"
    ]
    # And a measurement typed beside the section, outside both, is caught.
    text = sample + "It predicts within 5 percent.\n"
    assert untraced(text, {}) == ["'5 percent' outside the measured section"]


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
