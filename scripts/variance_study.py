#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The variance study of spec Section 15 (P5, ADR 0041).

Measures, for every suite member, the run to run spread within a session
and the session to session spread across separate sessions, before any
optimisation claim. A session is a fresh process after a cooldown: one
``scripts/run_benchmarks.py latency`` run over every member, in an order
shuffled by the session's index.

    python scripts/variance_study.py run --work DIR --raw DIR
        [--sessions 6] [--spacing-min 15] [--runs 200] [--warmup 20] [--warmup-ms 0]
        [--profile-runs 30]
    python scripts/variance_study.py summarise --raw DIR
        [--out experiments/p5/variance] [--prediction p5-session-spread]

``run`` starts session k at ``k * spacing`` after the first, so the
sessions spread over ``(sessions - 1) * spacing`` minutes, and logs each
session's start, end and exit status in ``RAW/study.json``. A session that
fails stops the study; a device timeout is reported and nothing is done to
the device.

``summarise`` reads every session's latency cells, refuses a study whose
sessions ran different code, blobs, drivers or compilers, and writes one
``variance`` result per member (every session's samples and manifest, the
spread within and across sessions, the bimodality of the whole model's
device time and of every profiled layer, and the runs a cell needs) plus
``summary.json``, which answers the prediction.

Exit status: 0 done; 1 a session or a check failed; 2 not on AC power or no
NPU; 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import predictions, results, stats  # noqa: E402

SUMMARY_SCHEMA = "npu-variance-summary/1"
DEFAULT_OUT = REPO / "experiments" / "p5" / "variance"
PREDICTION = "p5-session-spread"

#: Session timeout: a session that has not finished in this long is stopped
#: and reported (each of its npu-run processes has its own timeouts).
SESSION_TIMEOUT_S = 3600

#: The runs per cell considered when deciding how many a cell needs.
CANDIDATE_RUNS = (10, 20, 50, 100, 200)

#: Bootstrap resamples per candidate N when sizing a cell.
SIZING_RESAMPLES = 400

#: Manifest fields every session must share for the study to be one study.
SHARED = (
    "git_sha",
    "driver_version",
    "compiler_type",
    "compiler_version",
    "openvino_version",
    "device_architecture",
)


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


# =============================================================================
# run
# =============================================================================


def run(args: argparse.Namespace) -> int:
    args.raw.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {
        "schema": "npu-variance-study-log/1",
        "config": {
            "sessions": args.sessions,
            "spacing_min": args.spacing_min,
            "runs": args.runs,
            "warmup": args.warmup,
            "warmup_ms": args.warmup_ms,
            "profile_runs": args.profile_runs,
            "cooldown_s": args.cooldown_s,
        },
        "sessions": [],
    }
    log_path = args.raw / "study.json"
    first = time.time()
    for index in range(1, args.sessions + 1):
        start_at = first + (index - 1) * args.spacing_min * 60
        wait = start_at - time.time()
        if wait > 0:
            print(f"session s{index}: waiting {wait / 60:.1f} min", flush=True)
            time.sleep(wait)
        label = f"s{index}"
        command = [
            sys.executable, str(REPO / "scripts" / "run_benchmarks.py"), "latency",
            "--work", str(args.work), "--out", str(args.raw / label),
            "--session", label, "--order-seed", str(index),
            "--runs", str(args.runs), "--warmup", str(args.warmup),
            "--warmup-ms", str(args.warmup_ms),
            "--profile-runs", str(args.profile_runs),
            "--cooldown-s", str(args.cooldown_s),
        ]  # fmt: skip
        entry: dict[str, Any] = {"label": label, "started_utc": now()}
        print(f"session {label}: started {entry['started_utc']}", flush=True)
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=SESSION_TIMEOUT_S, check=False,
            )  # fmt: skip
            entry["exit"] = completed.returncode
            entry["stderr_tail"] = completed.stderr[-2000:]
        except subprocess.TimeoutExpired:
            entry["exit"] = "timeout"
        entry["ended_utc"] = now()
        log["sessions"].append(entry)
        log_path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
        print(
            f"session {label}: exit {entry['exit']} at {entry['ended_utc']}", flush=True
        )
        if entry["exit"] != 0:
            return 3 if entry["exit"] in (3, "timeout") else 1
    return 0


# =============================================================================
# summarise
# =============================================================================


def relative(value: float, centre: float) -> float:
    return value / centre if centre else float("nan")


def across(medians: list[float]) -> dict[str, Any]:
    """The spread of per session medians."""
    data = np.asarray(medians, dtype=np.float64)
    centre = float(np.median(data))
    deviation = float(np.max(np.abs(data - centre)))
    mad = float(np.median(np.abs(data - centre)))
    return {
        "session_medians": [float(v) for v in data],
        "median_of_session_medians": centre,
        "range": float(data.max() - data.min()),
        "range_rel": relative(float(data.max() - data.min()), centre),
        "max_deviation": deviation,
        "max_deviation_rel": relative(deviation, centre),
        "robust_sd": 1.4826 * mad,
        "robust_sd_rel": relative(1.4826 * mad, centre),
    }


def within(sessions: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    iqr_rel = [relative(s[metric]["iqr"], s[metric]["median"]) for s in sessions]
    ci_rel = [
        relative(s[metric]["ci95_high"] - s[metric]["ci95_low"], s[metric]["median"])
        for s in sessions
    ]
    return {
        "iqr_rel_per_session": iqr_rel,
        "iqr_rel_median": float(np.median(iqr_rel)),
        "iqr_rel_max": float(np.max(iqr_rel)),
        "ci95_width_rel_per_session": ci_rel,
        "ci95_width_rel_max": float(np.max(ci_rel)),
    }


def ci_half_width_rel(samples: np.ndarray, n: int, seed: int) -> float:
    """The mean half width of the 95 percent interval of the median of ``n``
    runs, relative to the median: the session's runs resampled as if a cell
    had run only ``n``."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, samples.size, size=(SIZING_RESAMPLES, n))
    medians = np.median(samples[picks], axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return float((high - low) / 2.0 / np.median(samples))


def runs_needed(
    sessions_samples: list[np.ndarray], max_deviation_rel: float
) -> dict[str, Any]:
    """The smallest N whose median interval is at most half the largest
    session deviation, so that within session noise is not what decides a
    band (ADR 0041)."""
    target = 0.5 * max_deviation_rel
    widths = {}
    for n in CANDIDATE_RUNS:
        if n > min(s.size for s in sessions_samples):
            continue
        widths[str(n)] = float(
            np.max([ci_half_width_rel(s, n, 1000 + n) for s in sessions_samples])
        )
    chosen = next((int(n) for n, w in widths.items() if w <= target), None)
    record: dict[str, Any] = {
        "rule": (
            "the smallest N whose 95 percent interval half width of the median "
            "(the worst session, bootstrap of that session's runs) is at most "
            "half the largest deviation of a session median from the median of "
            "session medians"
        ),
        "target_half_width_rel": target,
        "ci95_half_width_rel_by_runs": widths,
        "runs": chosen,
    }
    if chosen is None:
        record["runs_null_reason"] = (
            "no candidate reaches the target: the session to session spread is "
            "smaller than the within session interval at every N tried, so the "
            "band is set by the within session noise and the largest N is used"
        )
    return record


LAYERS_BY_POSITION = (
    "the sessions were profiled by an npu-run that built each layer's samples "
    "by position in the driver's list, whose order changes from run to run "
    "where branches run side by side, so a sample can mix two layers "
    "(D-0086); the per layer modes are measured again, by name, in "
    "experiments/p5/shave_modes.json"
)


def layer_modes(sessions: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Every profiled layer's durations, pooled over sessions by layer name,
    with the bimodality verdict, and per session the share of runs in the
    high mode. None when a session's layers were lined up by position
    (``LAYERS_BY_POSITION``)."""
    profiles = [session["profile"] for session in sessions]
    if profiles[0] is None:
        return []
    if any(p.get("layers_aligned_by") != "name" for p in profiles):
        return None
    by_name = [{layer["name"]: layer for layer in p["layers"]} for p in profiles]
    names = [layer["name"] for layer in profiles[-1]["layers"]]
    if any(set(layers) != set(names) for layers in by_name):
        raise ValueError("the sessions profiled different sets of layers")
    out = []
    for name in names:
        per_session = [layers[name]["samples_duration_ns"] or [] for layers in by_name]
        pooled = [v for samples in per_session for v in samples]
        verdict = stats.bimodality(np.asarray(pooled) * 1e-3)
        if verdict["bimodal"]:
            threshold = verdict["threshold"]
            verdict["high_share_per_session"] = [
                float(np.mean(np.asarray(s) * 1e-3 > threshold)) if s else None
                for s in per_session
            ]
        last = by_name[-1][name]
        out.append(
            {
                "name": name,
                "layer_type": last["layer_type"],
                "exec_type": last["exec_type"],
                "duration_us_pooled": (
                    stats.summary(np.asarray(pooled) * 1e-3) if pooled else None
                ),
                "modes": verdict,
            }
        )
    return out


def session_conditions(cells: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Each session's recorded condition label (``band_study.py``), or None
    for a session from before conditions were recorded."""
    out: dict[str, Any] = {}
    for group in cells.values():
        for cell in group:
            condition = cell["manifest"].get("condition") or {}
            out[cell["manifest"]["session"]] = condition.get("label")
    return dict(sorted(out.items(), key=lambda kv: int(kv[0].lstrip("s"))))


def summarise(args: argparse.Namespace) -> int:
    cells: dict[str, list[dict[str, Any]]] = {}
    for session_dir in sorted(p for p in args.raw.iterdir() if p.is_dir()):
        for path in sorted(session_dir.glob("*.json")):
            result = results.load_result(path)
            cells.setdefault(result["cell"]["member"], []).append(result)
    if not cells:
        print(f"no latency cells under {args.raw}", file=sys.stderr)
        return 1
    args.prediction = args.prediction or None
    labels = {c["manifest"]["session"] for group in cells.values() for c in group}
    prediction_sha = (
        predictions.landing_sha(args.prediction) if args.prediction else None
    )
    if args.prediction and prediction_sha is None:
        print(f"the prediction {args.prediction} is not committed", file=sys.stderr)
        return 1
    summary_rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for member, group in sorted(cells.items()):
        group.sort(key=lambda c: int(c["manifest"]["session"].lstrip("s")))
        if {c["manifest"]["session"] for c in group} != labels:
            print(f"{member}: not measured in every session", file=sys.stderr)
            return 1
        for key in SHARED:
            values = {json.dumps(c["manifest"][key]) for c in group}
            if len(values) != 1:
                print(
                    f"{member}: the sessions differ in {key}: {values}", file=sys.stderr
                )
                return 1
        blobs = {c["manifest"]["blob"]["sha256"] for c in group}
        outputs = {json.dumps(c["metrics"]["output_sha256"]) for c in group}
        sessions = []
        for c in group:
            m = c["metrics"]
            sessions.append(
                {
                    "label": c["manifest"]["session"],
                    "warmup": m["warmup"],
                    "warmup_ms": m.get("warmup_ms", 0),
                    "warmup_done": m.get("warmup_done"),
                    "manifest": c["manifest"],
                    "device_us": m["device_us"],
                    "host_us": m["host_us"],
                    "host_overhead_us": m["host_overhead_us"],
                    "samples_device_ns": m["samples_device_ns"],
                    "samples_host_ns": m["samples_host_ns"],
                    "output_sha256": m["output_sha256"],
                    "profile": m["profile"],
                    "device_modes": stats.bimodality(
                        np.asarray(m["samples_device_ns"]) * 1e-3
                    ),
                }
            )
        device_samples = [
            np.asarray(s["samples_device_ns"], dtype=np.float64) * 1e-3
            for s in sessions
        ]
        host_samples = [
            np.asarray(s["samples_host_ns"], dtype=np.float64) * 1e-3 for s in sessions
        ]
        across_device = across([s["device_us"]["median"] for s in sessions])
        across_host = across([s["host_us"]["median"] for s in sessions])
        pooled_device = np.concatenate(device_samples)
        layers = layer_modes(sessions)
        metrics: dict[str, Any] = {
            "sessions": sessions,
            "within_session": {
                "device_us": within(sessions, "device_us"),
                "host_us": within(sessions, "host_us"),
            },
            "across_sessions": {
                "device_us": across_device,
                "host_us": across_host,
                "sessions": len(sessions),
                "first_started_utc": sessions[0]["manifest"]["timestamp_utc"],
                "last_started_utc": sessions[-1]["manifest"]["timestamp_utc"],
                "blob_identical": len(blobs) == 1,
                "output_identical": len(outputs) == 1,
            },
            "bimodality": {
                "device_us_pooled": stats.bimodality(pooled_device),
                "device_us_sessions_bimodal": sum(
                    s["device_modes"]["bimodal"] for s in sessions
                ),
                "layers": layers,
            },
            "runs_per_cell": {
                "device_us": runs_needed(
                    device_samples, across_device["max_deviation_rel"]
                ),
                "host_us": runs_needed(host_samples, across_host["max_deviation_rel"]),
            },
        }
        top = dict(group[0]["manifest"])
        top["session"] = ",".join(s["label"] for s in sessions)
        # Each session's condition is in its own manifest (band_study.py).
        top.pop("condition", None)
        top["run_order_position"] = None
        document: dict[str, Any] = {
            "schema": results.SCHEMA,
            "schema_version": results.SCHEMA_VERSION,
            "kind": "variance",
            "cell": results.cell(
                member,
                group[0]["cell"]["group"],
                group[0]["cell"]["precision"],
                "variance",
            ),
            "content_hash": group[0]["content_hash"],
            "manifest": top,
            "metrics": metrics,
            "energy": results.energy_block(),
            "prediction_id": args.prediction,
            "prediction_sha": prediction_sha,
        }
        if layers is None:
            metrics["bimodality"]["layers_null_reason"] = LAYERS_BY_POSITION
        results.write_result(document, args.out)
        bimodal = (
            None
            if layers is None
            else [layer for layer in layers if layer["modes"]["bimodal"]]
        )
        summary_rows.append(
            {
                "member": member,
                "precision": document["cell"]["precision"],
                "device_median_us": across_device["median_of_session_medians"],
                "device_iqr_rel_median": metrics["within_session"]["device_us"][
                    "iqr_rel_median"
                ],
                "device_session_range_rel": across_device["range_rel"],
                "device_session_max_deviation_rel": across_device["max_deviation_rel"],
                "host_median_us": across_host["median_of_session_medians"],
                "host_iqr_rel_median": metrics["within_session"]["host_us"][
                    "iqr_rel_median"
                ],
                "host_session_range_rel": across_host["range_rel"],
                "host_session_max_deviation_rel": across_host["max_deviation_rel"],
                "device_runs_needed": metrics["runs_per_cell"]["device_us"]["runs"],
                "host_runs_needed": metrics["runs_per_cell"]["host_us"]["runs"],
                "device_bimodal_pooled": metrics["bimodality"]["device_us_pooled"][
                    "bimodal"
                ],
                "device_sessions_bimodal": metrics["bimodality"][
                    "device_us_sessions_bimodal"
                ],
                "bimodal_layers": (
                    None if bimodal is None else [layer["name"] for layer in bimodal]
                ),
                "bimodal_layer_exec_types": (
                    None
                    if bimodal is None
                    else sorted({layer["exec_type"] for layer in bimodal})
                ),
                "blob_identical": len(blobs) == 1,
                "output_identical": len(outputs) == 1,
            }
        )
        print(
            f"{member}: device {across_device['median_of_session_medians']:.1f} us, "
            f"session range {100 * across_device['range_rel']:.2f} %, host "
            f"{across_host['median_of_session_medians']:.1f} us, range "
            f"{100 * across_host['range_rel']:.2f} %",
            flush=True,
        )

    def spread(key: str) -> dict[str, float]:
        values = [row[key] for row in summary_rows]
        return {
            "median_over_members": float(np.median(values)),
            "max_over_members": float(np.max(values)),
            "worst_member": summary_rows[int(np.argmax(values))]["member"],
        }

    sha, dirty = results.git_state()
    summary = {
        "schema": SUMMARY_SCHEMA,
        "written_by": "scripts/variance_study.py summarise",
        "summarised_at_git_sha": sha,
        "summarised_at_git_dirty": dirty,
        "measured_at_git_sha": next(iter(cells.values()))[0]["manifest"]["git_sha"],
        "sessions": sorted(labels, key=lambda label: int(label.lstrip("s"))),
        "session_conditions": session_conditions(cells),
        "members": len(summary_rows),
        "prediction_id": args.prediction,
        "prediction_sha": prediction_sha,
        "answer": {
            "device_session_range_rel": spread("device_session_range_rel"),
            "host_session_range_rel": spread("host_session_range_rel"),
            "device_iqr_rel_median": spread("device_iqr_rel_median"),
            "host_iqr_rel_median": spread("host_iqr_rel_median"),
        },
        "rows": summary_rows,
    }
    (args.out / "summary.json").write_text(
        results.dumps(summary) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--sessions", type=int, default=6)
    p.add_argument("--spacing-min", type=float, default=15.0)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--warmup-ms", type=int, default=0)
    p.add_argument("--profile-runs", type=int, default=30)
    p.add_argument("--cooldown-s", type=float, default=2.0)
    p = sub.add_parser("summarise")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--prediction", default=PREDICTION)
    args = parser.parse_args(argv)
    return run(args) if args.mode == "run" else summarise(args)


if __name__ == "__main__":
    sys.exit(main())
