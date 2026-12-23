#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""What decides the mode of the bimodal SHAVE layer times (P5, ADR 0041).

P1 found SHAVE layer times in two modes, about 6 us and 28 to 40 us, and
guessed that run history decides which (``experiments/p1``). This runs the
members the variance study found bimodal layers in under controlled run
histories and reports, per condition, the share of runs in the high mode of
every bimodal layer and the whole model's device time:

- **idle time before each run** (``npu-run --idle-us``): 0 (back to back,
  as the study ran), then increasing gaps up to 100 ms;
- **warmup**: none, or the study's 20 runs, at no idle time.

Each condition is a fresh npu-run process on the profiling blob (layers)
and one on the pinned blob (device time without the profiler). The mode
threshold of each layer is the variance study's (``experiments/p5/variance``),
so a run is called high or low by the same line everywhere.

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
VARIANCE = REPO / "experiments" / "p5" / "variance"
IDLE_US = (0, 200, 1000, 5000, 20000, 100000)
WARMUPS = (0, harness.DEFAULT_WARMUP)


def bimodal_members() -> dict[str, dict[str, Any]]:
    """Per member with a bimodal layer in the study: each bimodal layer's
    threshold, and the whole model's device time threshold if bimodal."""
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(VARIANCE.glob("*-variance.json")):
        document = results.load_result(path)
        layers = {
            layer["name"]: layer["modes"]["threshold"]
            for layer in document["metrics"]["bimodality"]["layers"]
            if layer["modes"]["bimodal"]
        }
        if layers:
            device = document["metrics"]["bimodality"]["device_us_pooled"]
            found[document["cell"]["member"]] = {
                "layers": layers,
                "device_threshold_us": (
                    device["threshold"] if device["bimodal"] else None
                ),
            }
    return found


def high_share(samples: list[float], threshold: float) -> float:
    return float(np.mean(np.asarray(samples, dtype=np.float64) > threshold))


def condition(
    work: Path,
    name: str,
    entry: dict[str, Any],
    known: dict[str, Any],
    *,
    warmup: int,
    idle_us: int,
    runs: int,
    scratch: Path,
) -> dict[str, Any]:
    base = work / name
    feeds = {key: base / v["file"] for key, v in entry["inputs"].items()}
    profiled = harness.npu_run(
        base / entry["profiling_blob"]["file"], feeds, scratch / "p",
        warmup=warmup, runs=runs, profile=True, idle_us=idle_us,
    )  # fmt: skip
    plain = harness.npu_run(
        base / entry["blob"]["file"], feeds, scratch / "t",
        warmup=warmup, runs=runs, idle_us=idle_us,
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

    known = bimodal_members()
    names = args.members or sorted(known)
    try:
        prepared = harness.load_prepared(args.work, names)
        state = environment.snapshot(cpu_interval_s=1.0)
        harness.require_ac(state)
        npu = results.npu_environment(harness.openvino_core())
        members = {}
        with tempfile.TemporaryDirectory(prefix="npu-shave-") as temporary:
            for name in names:
                entry = prepared["members"][name]
                conditions = []
                plan = [(w, 0) for w in WARMUPS] + [
                    (harness.DEFAULT_WARMUP, idle) for idle in IDLE_US if idle
                ]
                for warmup, idle in plan:
                    time.sleep(harness.DEFAULT_COOLDOWN_S)
                    conditions.append(
                        condition(
                            args.work, name, entry, known[name],
                            warmup=warmup, idle_us=idle, runs=args.runs,
                            scratch=Path(temporary) / name,
                        )
                    )  # fmt: skip
                    last = conditions[-1]
                    shares = ", ".join(
                        f"{layer} {v['high_share']:.2f}"
                        for layer, v in last["layers"].items()
                    )
                    print(
                        f"{name}: warmup {warmup}, idle {idle} us: device median "
                        f"{last['device_us']['median']:.1f} us; high share {shares}",
                        flush=True,
                    )
                members[name] = {
                    "blob_sha256": entry["blob"]["sha256"],
                    "profiling_blob_sha256": entry["profiling_blob"]["sha256"],
                    "bimodal_layers_in_study": known[name]["layers"],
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
        "thresholds_from": "experiments/p5/variance (each bimodal layer's pooled threshold)",
        "idle_us": list(IDLE_US),
        "warmups": list(WARMUPS),
        "members": members,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
