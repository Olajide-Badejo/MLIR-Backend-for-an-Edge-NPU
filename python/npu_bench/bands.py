# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The regression baseline's two halves: exact correctness, banded timing.

**Correctness is exact, per blob** (ADR 0021, P4). Two rules:

- the same compiler input (the IR's ``.xml`` and ``.bin``, under the same
  pins and versions) must give the same blob: a changed blob for an
  unchanged input is a regression;
- the same blob on the same inputs must give the same outputs, bit for bit:
  a changed output hash for an unchanged blob is a regression.

A changed input, or a changed driver, compiler or OpenVINO version, is not a
regression but a reason to re-baseline (spec Section 20): the comparison is
then between two different programs or two different toolchains, and the
check says so instead of passing or failing.

**Timing is banded, never equal** (spec Section 15). A band is derived from
the variance study's session medians (ADR 0041): its centre is the median of
the session medians, and its half width is the largest of

- `WIDEN` times the largest deviation of a session median from the centre:
  with six sessions, the largest observed deviation underestimates the
  range a seventh session can land in (the chance a new session falls
  outside the range of six is 2/7), and doubling it covers that;
- `RELATIVE_FLOOR` of the centre, so a member that happened to be very
  steady over six sessions does not get a band narrower than the machine
  holds from one day to the next;
- an absolute floor per metric (`ABSOLUTE_FLOOR_US`): a few timer ticks for
  device time, the scheduler's granularity for host latency.

A check measures a session median with the same number of runs as the study
and fails when it is outside the band, in either direction: a member that
got much faster for no reason is as suspicious as one that got slower.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

WIDEN: Final[float] = 2.0
RELATIVE_FLOOR: Final[float] = 0.02
ABSOLUTE_FLOOR_US: Final[dict[str, float]] = {"device_us": 1.0, "host_us": 10.0}

BAND_RULE: Final[str] = (
    "centre: the median of the session medians; half width: the largest of "
    f"{WIDEN} times the largest deviation of a session median from the centre, "
    f"{RELATIVE_FLOOR} of the centre, and the metric's absolute floor "
    f"({ABSOLUTE_FLOOR_US})"
)

#: The fields of the compiler's input and of its environment: if any of them
#: changed, the baseline does not describe this program.
INPUT_FIELDS: Final[tuple[str, ...]] = ("model_sha256", "xml_sha256", "bin_sha256")
TOOLCHAIN_FIELDS: Final[tuple[str, ...]] = (
    "driver_version",
    "compiler_type",
    "compiler_version",
    "openvino_version",
    "device_architecture",
)


def derive_band(session_medians: Sequence[float], metric: str) -> dict[str, Any]:
    """The band of one member and one metric, from its session medians."""
    if metric not in ABSOLUTE_FLOOR_US:
        raise ValueError(f"no absolute floor for {metric!r}")
    data = np.asarray(session_medians, dtype=np.float64)
    if data.size < 2:
        raise ValueError("a band needs at least two sessions")
    centre = float(np.median(data))
    deviation = float(np.max(np.abs(data - centre)))
    candidates = {
        "widened_deviation": WIDEN * deviation,
        "relative_floor": RELATIVE_FLOOR * centre,
        "absolute_floor": ABSOLUTE_FLOOR_US[metric],
    }
    reason = max(candidates, key=lambda k: candidates[k])
    half = candidates[reason]
    return {
        "metric": metric,
        "centre": centre,
        "low": centre - half,
        "high": centre + half,
        "half_width": half,
        "half_width_rel": half / centre if centre else None,
        "set_by": reason,
        "sessions": int(data.size),
        "max_session_deviation": deviation,
        "rule": BAND_RULE,
    }


def in_band(band: dict[str, Any], value: float) -> bool:
    return bool(band["low"] <= value <= band["high"])


def describe(band: dict[str, Any]) -> str:
    """A band as printed. A lower limit below zero, which a member whose
    session medians spread widely can get, shows as 0, slowdown only: no
    median can fall below it. The arithmetic keeps the negative limit."""
    if band["low"] < 0:
        return f"[0 (slowdown only), {band['high']:.2f}]"
    return f"[{band['low']:.2f}, {band['high']:.2f}]"


@dataclass(frozen=True)
class Finding:
    """One comparison of a check against the baseline."""

    member: str
    kind: str
    """``regression``, ``rebaseline`` or ``pass``."""
    what: str
    metric: str | None = None
    """The timing metric outside its band, for a timing regression."""

    def as_json(self) -> dict[str, str | None]:
        return {
            "member": self.member,
            "kind": self.kind,
            "what": self.what,
            "metric": self.metric,
        }


def compare(
    member: str, baseline: dict[str, Any], observed: dict[str, Any]
) -> list[Finding]:
    """A check of one member against its baseline entry.

    ``observed`` has the keys of a baseline entry: the input fields, the
    toolchain fields, ``blob_sha256``, ``inputs`` (name to sha256),
    ``output_sha256`` and, for timing, ``device_us`` and ``host_us`` (the
    check session's medians).
    """
    findings: list[Finding] = []
    changed_toolchain = [
        f
        for f in TOOLCHAIN_FIELDS
        if baseline["toolchain"][f] != observed["toolchain"][f]
    ]
    if changed_toolchain:
        return [
            Finding(
                member,
                "rebaseline",
                f"the toolchain changed ({', '.join(changed_toolchain)}): re-baseline "
                "and record it in docs/BREAKING_CHANGES.md (spec Section 20)",
            )
        ]
    changed_input = [f for f in INPUT_FIELDS if baseline[f] != observed[f]]
    if changed_input:
        return [
            Finding(
                member,
                "rebaseline",
                f"the compiler's input changed ({', '.join(changed_input)}): a "
                "different program, so neither its blob nor its timing compares",
            )
        ]
    if baseline["blob_sha256"] != observed["blob_sha256"]:
        return [
            Finding(
                member,
                "regression",
                f"the blob changed for an unchanged input: "
                f"{baseline['blob_sha256'][:12]} became {observed['blob_sha256'][:12]}",
            )
        ]
    if baseline["inputs"] != observed["inputs"]:
        return [
            Finding(
                member,
                "rebaseline",
                "the seeded inputs changed; outputs do not compare",
            )
        ]
    if baseline["output_sha256"] != observed["output_sha256"]:
        findings.append(
            Finding(
                member,
                "regression",
                "an output changed for an unchanged blob and input (ADR 0021: the "
                "same blob gives the same bits)",
            )
        )
    for metric in ("device_us", "host_us"):
        band = baseline["bands"][metric]
        value = observed[metric]
        if not in_band(band, value):
            findings.append(
                Finding(
                    member,
                    "regression",
                    f"{metric} median {value:.2f} is outside its band "
                    f"{describe(band)}",
                    metric,
                )
            )
    if not findings:
        findings.append(Finding(member, "pass", "blob, outputs and both bands hold"))
    return findings


def needs_confirming(findings: list[Finding]) -> bool:
    """Whether a member's only regressions are timing ones, which a second
    session confirms or clears (ADR 0041)."""
    regressions = [f for f in findings if f.kind == "regression"]
    return bool(regressions) and all(f.metric is not None for f in regressions)


def confirm(first: list[Finding], second: list[Finding]) -> list[Finding]:
    """One member's findings after a confirming session: a timing regression
    stands only if the same metric is outside its band in both sessions.

    Six sessions undersample the small members' switching between clock
    levels, so one check session lands outside a band now and then with
    nothing changed (two of 38 members in the first full check). A real
    slowdown moves every session; a level switch does not repeat on cue."""
    again = {f.metric for f in second if f.kind == "regression" and f.metric}
    kept = [f for f in first if f.metric is None or f.metric in again]
    cleared = [f for f in first if f.metric is not None and f.metric not in again]
    if not [f for f in kept if f.kind == "regression"]:
        member = first[0].member
        what = "; ".join(f.what for f in cleared)
        return [
            Finding(
                member,
                "pass",
                f"blob and outputs hold; {what}, but not in the confirming session",
            )
        ]
    return kept
