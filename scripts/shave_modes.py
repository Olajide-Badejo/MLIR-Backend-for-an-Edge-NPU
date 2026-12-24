#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Which layers have bimodal times, and what decides the mode (P5, ADR 0041).

P1 found SHAVE layer times in two modes, about 6 us and 28 to 40 us, and
guessed that run history decides which (``experiments/p1``). The variance
study's per layer samples cannot answer it: the npu-run that recorded them
built a layer's samples by position, and the driver's order changes between
runs (D-0086). This measures it again with layers lined up by name:

1. **Survey.** Every member's profiling blob in three fresh npu-run
   processes (the second study's warmup, ``WARM_MS`` of back to back runs,
   then 60 runs each), pooled per layer by name:
   which layers are bimodal, their execution unit, the layer that starts
   just before each in the last run, and how many runs listed the layers in
   another order than the last.
2. **Conditions.** Every member with a bimodal layer, under controlled run
   histories, reporting per condition the share of runs in the high mode of
   each bimodal layer (by the survey's threshold) and the whole model's
   device time on the pinned blob:

   - **warmup**: none; the first study's 20 runs; the second study's 20
     runs and ``WARM_MS`` (the clock settled, ADR 0041); all back to back;
   - **idle time before each run** (``npu-run --idle-us``) after the
     second study's warmup: gaps from 200 us up to 100 ms.

    python scripts/shave_modes.py --work DIR
        [--members a,b] [--runs 60] [--json experiments/p5/shave_modes.json]

Exit status: 0 measured; 2 no NPU, no tools, not on AC power; 3 the NPU did
not answer.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import run_benchmarks as harness  # noqa: E402
from npu_bench import environment, results, stats  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402

SCHEMA = "npu-shave-modes/1"
WARM_MS = 2000
IDLE_US = (200, 1000, 5000, 20000, 100000)
#: (warmup runs, warmup ms, idle us) per condition.
PLAN = [
    (0, 0, 0),
    (harness.DEFAULT_WARMUP, 0, 0),
    (harness.DEFAULT_WARMUP, WARM_MS, 0),
] + [(harness.DEFAULT_WARMUP, WARM_MS, idle) for idle in IDLE_US]


SURVEY_PROCESSES = 3
VARIANCE = REPO / "experiments" / "p5" / "variance-steady"


def whole_model_threshold(member: str, precision: str) -> float | None:
    """The second variance study's split of the member's pooled device time, if
    the study found it bimodal (device time is unaffected by D-0086)."""
    path = VARIANCE / f"{member}-O0-{precision}-variance.json"
    if not path.exists():
        return None
    device = results.load_result(path)["metrics"]["bimodality"]["device_us_pooled"]
    return float(device["threshold"]) if device["bimodal"] else None


def survey(
    work: Path, name: str, entry: dict[str, Any], *, runs: int, scratch: Path
) -> dict[str, Any]:
    """Profiles the member in fresh processes and pools each layer by name."""
    base = work / name
    feeds = {key: base / v["file"] for key, v in entry["inputs"].items()}
    pooled: dict[str, list[float]] = {}
    reordered = []
    last_profile: dict[str, Any] = {}
    for process in range(SURVEY_PROCESSES):
        time.sleep(1.0)
        report = harness.npu_run(
            base / entry["profiling_blob"]["file"], feeds, scratch / f"s{process}",
            warmup=harness.DEFAULT_WARMUP, runs=runs, profile=True,
            warmup_ms=WARM_MS,
        )  # fmt: skip
        last_profile = report["profile"]
        if last_profile.get("aligned_by") != "name" or not last_profile.get(
            "layers_aligned"
        ):
            raise RuntimeError(
                f"{name}: npu-run did not line the layers up by name: "
                f"{last_profile.get('alignment_error', 'an npu-run before D-0086')}"
            )
        reordered.append(last_profile["runs_reordered"])
        for layer in last_profile["layers"]:
            pooled.setdefault(layer["name"], []).extend(
                v * 1e-3 for v in layer["samples_duration_ns"]
            )
    by_start = sorted(
        last_profile["layers"], key=lambda layer: layer["last"]["start_ns"]
    )
    before = {
        later["name"]: earlier
        for earlier, later in zip(by_start, by_start[1:], strict=False)
    }
    layers = []
    for layer in last_profile["layers"]:
        samples = pooled[layer["name"]]
        previous = before.get(layer["name"])
        layers.append(
            {
                "name": layer["name"],
                "layer_type": layer["layer_type"],
                "exec_type": layer["exec_type"],
                "starts_after": None if previous is None else previous["name"],
                "starts_after_exec_type": (
                    None if previous is None else previous["exec_type"]
                ),
                "duration_us": stats.summary(samples),
                "modes": stats.bimodality(np.asarray(samples)),
            }
        )
    return {
        "processes": SURVEY_PROCESSES,
        "runs_per_process": runs,
        "warmup": harness.DEFAULT_WARMUP,
        "warmup_ms": WARM_MS,
        "runs_reordered_per_process": reordered,
        "layers": layers,
        "bimodal_layers": [x["name"] for x in layers if x["modes"]["bimodal"]],
    }


def high_share(samples: list[float], threshold: float) -> float:
    return float(np.mean(np.asarray(samples, dtype=np.float64) > threshold))


def condition(
    work: Path,
    name: str,
    entry: dict[str, Any],
    known: dict[str, Any],
    *,
    warmup: int,
    warmup_ms: int,
    idle_us: int,
    runs: int,
    scratch: Path,
) -> dict[str, Any]:
    base = work / name
    feeds = {key: base / v["file"] for key, v in entry["inputs"].items()}
    profiled = harness.npu_run(
        base / entry["profiling_blob"]["file"], feeds, scratch / "p",
        warmup=warmup, runs=runs, profile=True, idle_us=idle_us,
        warmup_ms=warmup_ms,
    )  # fmt: skip
    plain = harness.npu_run(
        base / entry["blob"]["file"], feeds, scratch / "t",
        warmup=warmup, runs=runs, idle_us=idle_us, warmup_ms=warmup_ms,
    )  # fmt: skip
    layers = {}
    for layer in profiled["profile"]["layers"]:
        if layer["name"] in known["layers"]:
            samples = [v * 1e-3 for v in layer["samples_duration_ns"]]
            threshold = known["layers"][layer["name"]]
            layers[layer["name"]] = {
                "exec_type": layer["exec_type"],
                "threshold_us": threshold,
                "high_share": high_share(samples, threshold),
                "first_run_high": bool(samples[0] > threshold),
                "duration_us": stats.summary(samples),
                "samples_duration_us": samples,
            }
    device = [v * 1e-3 for v in plain["timing"]["samples_device_ns"]]
    record: dict[str, Any] = {
        "warmup": warmup,
        "warmup_ms": warmup_ms,
        "idle_us": idle_us,
        "runs": runs,
        "idle_us_measured": stats.summary(
            plain["timing"]["samples_idle_ns"], scale=1e-3
        ),
        "layers": layers,
        "device_us": stats.summary(device),
        "device_modes": stats.bimodality(device),
        "samples_device_us": device,
    }
    if known["device_threshold_us"] is not None:
        record["device_high_share"] = high_share(device, known["device_threshold_us"])
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", type=harness.csv)
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p5" / "shave_modes.json"
    )
    args = parser.parse_args(argv)

    try:
        prepared = harness.load_prepared(args.work, args.members)
        names = args.members or sorted(prepared["members"])
        state = environment.snapshot(cpu_interval_s=1.0)
        harness.require_ac(state)
        npu = results.npu_environment(harness.openvino_core())
        surveyed = {}
        members = {}
        with tempfile.TemporaryDirectory(prefix="npu-shave-") as temporary:
            for name in names:
                entry = prepared["members"][name]
                surveyed[name] = survey(
                    args.work, name, entry, runs=args.runs,
                    scratch=Path(temporary) / name / "survey",
                )  # fmt: skip
                found = surveyed[name]["bimodal_layers"]
                print(
                    f"{name}: runs reordered "
                    f"{surveyed[name]['runs_reordered_per_process']}, bimodal "
                    f"layers {found}",
                    flush=True,
                )
            for name in names:
                if not surveyed[name]["bimodal_layers"]:
                    continue
                entry = prepared["members"][name]
                known = {
                    "layers": {
                        layer["name"]: layer["modes"]["threshold"]
                        for layer in surveyed[name]["layers"]
                        if layer["modes"]["bimodal"]
                    },
                    "device_threshold_us": whole_model_threshold(
                        name, entry["precision"]
                    ),
                }
                conditions = []
                for warmup, warmup_ms, idle in PLAN:
                    time.sleep(harness.DEFAULT_COOLDOWN_S)
                    conditions.append(
                        condition(
                            args.work, name, entry, known,
                            warmup=warmup, warmup_ms=warmup_ms, idle_us=idle,
                            runs=args.runs, scratch=Path(temporary) / name,
                        )
                    )  # fmt: skip
                    last = conditions[-1]
                    shares = ", ".join(
                        f"{layer} {v['high_share']:.2f}"
                        for layer, v in last["layers"].items()
                    )
                    print(
                        f"{name}: warmup {warmup} and {warmup_ms} ms, idle {idle} us: "
                        f"device median "
                        f"{last['device_us']['median']:.1f} us; high share {shares}",
                        flush=True,
                    )
                members[name] = {
                    "blob_sha256": entry["blob"]["sha256"],
                    "profiling_blob_sha256": entry["profiling_blob"]["sha256"],
                    "thresholds_us": known["layers"],
                    "device_threshold_us": known["device_threshold_us"],
                    "conditions": conditions,
                }
    except harness.EnvironmentRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except DeviceTimeout as exc:
        print(
            f"the NPU did not answer: {exc}. Nothing is done to the device.",
            file=sys.stderr,
        )
        return 3
    document = {
        "schema": SCHEMA,
        "manifest": results.manifest(
            npu=npu, state=state, tools={"npu-run": harness.tool_record("npu-run")},
            blob=None, pins=harness.pins_record(),
        ),  # fmt: skip
        "content_hash": results.content_hash(),
        "thresholds_from": (
            "the survey: each bimodal layer's split of its pooled durations; "
            "the whole model's from experiments/p5/variance-steady"
        ),
        "plan_warmup_warmup_ms_idle_us": [list(p) for p in PLAN],
        "survey": surveyed,
        "members": members,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
