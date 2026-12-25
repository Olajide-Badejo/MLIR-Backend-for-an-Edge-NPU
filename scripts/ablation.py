#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The leave one out ablations of -O1 and -O2, from the committed cells (P8).

    python scripts/ablation.py [--check]

Reads the latency cells under ``experiments/p8/latency/<session>/<variant>/``
(``run_benchmarks.py latency`` at the P5 protocol, two sessions, the
variants of ``npu_compile.levels``: ``O0``, ``O1``, ``O2`` and the -O2
leave one out variants ``O2-no-<piece>``) and writes
``experiments/p8/ablation/summary.json``:

* per member and variant: the device time and host latency medians of each
  session with their 95 percent bootstrap intervals, the median over the
  sessions, and the **envelope**, from the lowest session interval's low end
  to the highest one's high end;
* per member and comparison (``O1`` against ``O0``, ``O2`` against ``O1``,
  ``O2`` against ``O0``, and ``O2`` against each ``O2-no-<piece>``, which
  is the gain of that piece): the ratio of the medians over the sessions,
  each session's ratio, whether the two envelopes overlap, and the verdict
  of the stated rule (ADR 0060): a **gain** or a **loss** only when the
  envelopes do not overlap and both sessions' ratios lie on the same side
  of 1; otherwise **no change beyond the overlap**;
* per member and variant: the profile, summed by layer type and execution
  unit (the layer count, the summed span and the summed DPU, SHAVE and DMA
  busy times of the first session), and per comparison the layer types
  whose count or unit differs: the profile difference that explains a gain.

A variant whose blob equals the one it is compared with is the same
computation; the comparison says so and is no change by construction.
``--check`` recomputes the file and compares; CI does the same.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Final

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

LATENCY: Final[Path] = REPO / "experiments" / "p8" / "latency"
OUT: Final[Path] = REPO / "experiments" / "p8" / "ablation" / "summary.json"
GUARD: Final[Path] = REPO / "experiments" / "p8" / "guard"
SCHEMA: Final[str] = "npu-ablation-summary/1"
SESSIONS: Final[tuple[str, ...]] = ("s1", "s2")
METRICS: Final[tuple[str, ...]] = ("device_us", "host_us")
#: (name, variant, baseline): the variant's time over the baseline's.
COMPARISONS: Final[tuple[tuple[str, str, str], ...]] = (
    ("O1 vs O0", "O1", "O0"),
    ("O2 vs O1", "O2", "O1"),
    ("O2 vs O0", "O2", "O0"),
    ("quantize", "O2", "O2-no-quantize"),
    ("mixed_precision", "O2", "O2-no-mixed-precision"),
    ("fold_hard_sigmoid", "O2", "O2-no-fold-hard-sigmoid"),
)


def load(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def cells() -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """member -> variant -> session -> latency cell."""
    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for session in SESSIONS:
        for folder in sorted((LATENCY / session).glob("*")):
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*-latency.json")):
                document = load(path)
                member = document["cell"]["member"]
                out.setdefault(member, {}).setdefault(folder.name, {})[
                    session
                ] = document
    return out


def metric_entry(by_session: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    sessions = {}
    for session, document in sorted(by_session.items()):
        summary = document["metrics"][metric]
        sessions[session] = {
            "median": summary["median"],
            "ci95": [summary["ci95_low"], summary["ci95_high"]],
            "iqr": summary["iqr"],
        }
    medians = [s["median"] for s in sessions.values()]
    return {
        "sessions": sessions,
        "median_of_sessions": statistics.median(medians),
        "envelope": [
            min(s["ci95"][0] for s in sessions.values()),
            max(s["ci95"][1] for s in sessions.values()),
        ],
    }


def profile_entry(document: dict[str, Any]) -> dict[str, Any]:
    profile = document["metrics"].get("profile")
    if not profile:
        return {}
    groups: dict[str, dict[str, Any]] = {}
    for layer in profile["layers"]:
        key = f"{layer['layer_type']} on {layer['exec_type']}"
        entry = groups.setdefault(
            key,
            {"layers": 0, "span_us": 0.0, "dpu_us": 0.0, "sw_us": 0.0, "dma_us": 0.0},
        )
        entry["layers"] += 1
        entry["span_us"] += layer["duration_us"]["median"]
        for busy in ("dpu_us", "sw_us", "dma_us"):
            if layer.get(busy):
                entry[busy] += layer[busy]["median"] or 0.0
    return {
        k: {f: round(v, 3) if isinstance(v, float) else v for f, v in e.items()}
        for k, e in sorted(groups.items())
    }


def profile_difference(
    variant: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    out = {}
    for key in sorted(set(variant) | set(baseline)):
        a, b = variant.get(key, {}), baseline.get(key, {})
        if a.get("layers") != b.get("layers"):
            out[key] = {
                "layers": [b.get("layers", 0), a.get("layers", 0)],
                "sw_us": [b.get("sw_us", 0.0), a.get("sw_us", 0.0)],
                "dpu_us": [b.get("dpu_us", 0.0), a.get("dpu_us", 0.0)],
            }
    return out


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Variant ``a`` against baseline ``b``, one metric."""
    ratio = a["median_of_sessions"] / b["median_of_sessions"]
    per_session = {
        s: a["sessions"][s]["median"] / b["sessions"][s]["median"]
        for s in a["sessions"]
        if s in b["sessions"]
    }
    overlap = (
        a["envelope"][0] <= b["envelope"][1] and b["envelope"][0] <= a["envelope"][1]
    )
    if not overlap and per_session and all(r < 1 for r in per_session.values()):
        verdict = "gain"
    elif not overlap and per_session and all(r > 1 for r in per_session.values()):
        verdict = "loss"
    else:
        verdict = "no change beyond the overlap"
    return {
        "ratio": round(ratio, 4),
        "session_ratios": {s: round(r, 4) for s, r in per_session.items()},
        "envelopes_overlap": overlap,
        "verdict": verdict,
    }


def document() -> dict[str, Any]:
    members: dict[str, Any] = {}
    for member, variants in sorted(cells().items()):
        entry: dict[str, Any] = {"variants": {}, "comparisons": {}}
        for variant, by_session in sorted(variants.items()):
            first = by_session[min(by_session)]
            entry["variants"][variant] = {
                "precision": first["cell"]["precision"],
                "opt_level": first["cell"]["opt_level"],
                # The pins record says which compiler built the blob; the
                # manifest's own compiler fields are OpenVINO's default
                # (PLUGIN) whatever the blob.
                "compiler_type": first["manifest"]["pins"]["compiler_type"],
                "blob_sha256": first["manifest"]["blob"]["sha256"],
                "sessions": sorted(by_session),
                **{m: metric_entry(by_session, m) for m in METRICS},
                "profile": profile_entry(first),
            }
        for name, variant, baseline in COMPARISONS:
            a = entry["variants"].get(variant)
            b = entry["variants"].get(baseline)
            if a is None or b is None:
                continue
            same_blob = a["blob_sha256"] == b["blob_sha256"]
            result: dict[str, Any] = {
                "variant": variant,
                "baseline": baseline,
                "same_blob": same_blob,
                **{m: compare(a[m], b[m]) for m in METRICS},
                "profile_difference": profile_difference(a["profile"], b["profile"]),
            }
            if same_blob:
                # The rule's own answer is kept beside the verdict: two
                # measurements of one blob are the null control of the rule.
                for m in METRICS:
                    result[m]["rule_on_the_same_blob"] = result[m]["verdict"]
                    result[m]["verdict"] = "no change: the same blob"
            entry["comparisons"][name] = result
        members[member] = entry
    environment: dict[str, Any] = {}
    for variants in cells().values():
        for by_session in variants.values():
            for document_ in by_session.values():
                manifest = document_["manifest"]
                for key in ("driver_version", "openvino_version"):
                    environment.setdefault(key, set()).add(str(manifest[key]))
                environment.setdefault("compiler_type", set()).add(
                    str(manifest["pins"]["compiler_type"])
                )
    # The compilers' versions as the guard reports record them for each
    # compiler type (the latency manifest records only the default's).
    versions: dict[str, set[str]] = {}
    for path in sorted(GUARD.glob("*.json")):
        recorded = load(path)["environment"].get("compiler_versions", {})
        for ctype, version in recorded.items():
            versions.setdefault(ctype, set()).add(str(version))
    environment["compiler_version"] = {
        f"{v} ({ctype})" for ctype, vs in versions.items() for v in vs
    }
    null_comparisons, null_changes = 0, 0
    null_members: set[str] = set()
    for name_, entry_ in members.items():
        for comparison in entry_["comparisons"].values():
            if comparison["same_blob"]:
                null_comparisons += 1
                if comparison["device_us"]["rule_on_the_same_blob"] in ("gain", "loss"):
                    null_changes += 1
                    null_members.add(name_)
    return {
        "schema": SCHEMA,
        "rule": (
            "a gain or a loss only when the two variants' envelopes (lowest "
            "session ci95 low to highest session ci95 high) do not overlap and "
            "both sessions' ratios are on the same side of 1; otherwise no "
            "change beyond the overlap"
        ),
        "environment": {k: sorted(v) for k, v in sorted(environment.items())},
        "null_control": {
            "what": (
                "comparisons of two measurements of one blob: how often the "
                "rule, applied to device time, would call a change"
            ),
            "comparisons": null_comparisons,
            "rule_says_change": null_changes,
            "members": sorted(null_members),
        },
        "members": members,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    if args.check:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print("ablation summary: identical" if same else "ablation summary: DIFFERS")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
