#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""How a member's device time moves over a long back to back run (P5, ADR 0041).

The variance study's sessions show device time falling through the 200 timed
runs of the large members (``resnet18`` from about 810 us to about 520 us),
with a lag one autocorrelation near 1: a trend, not noise. This runs every
member once, in a fresh npu-run process with no warmup, for about
``--seconds`` of back to back execution (at most ``--max-runs`` runs), and
reports how the device time moves:

- the median of the first 20 runs, and of the last tenth of the runs;
- when it settles: the first run after which every rolling median of 20
  runs stays within ``SETTLE_BAND`` of the last tenth's median, in runs and
  in milliseconds of elapsed host time since the first submit;
- the lag one autocorrelation, and every sample.

    python scripts/clock_ramp.py --work DIR [--members a,b]
        [--seconds 2] [--max-runs 30000] [--json experiments/p5/clock_ramp.json]

Exit status: 0 measured; 2 no NPU, no tools, not on AC power; 3 the NPU did
not answer.
"""

from __future__ import annotations

import argparse
import math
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

SCHEMA = "npu-clock-ramp/1"
WINDOW = 20
SETTLE_BAND = 0.03
MIN_RUNS = 200


def settle(device: np.ndarray, host: np.ndarray) -> dict[str, Any]:
    """Where the rolling median of ``WINDOW`` runs enters, and stays in, the
    band around the median of the last tenth of the runs."""
    tail = device[-max(WINDOW, len(device) // 10) :]
    final = float(np.median(tail))
    rolling = np.array(
        [np.median(device[i : i + WINDOW]) for i in range(len(device) - WINDOW + 1)]
    )
    outside = np.nonzero(np.abs(rolling - final) > SETTLE_BAND * final)[0]
    index = 0 if len(outside) == 0 else int(outside[-1]) + 1
    elapsed_ms = np.concatenate([[0.0], np.cumsum(host) * 1e-6])
    return {
        "final_median_us": final,
        "first_window_median_us": float(np.median(device[:WINDOW])),
        "first_over_final": float(np.median(device[:WINDOW]) / final),
        "settled_at_run": index,
        "settled_after_ms": float(elapsed_ms[index]),
        "settled_within_run": index + WINDOW <= len(device) - len(tail),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", type=harness.csv)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--max-runs", type=int, default=30000)
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p5" / "clock_ramp.json"
    )
    args = parser.parse_args(argv)

    try:
        prepared = harness.load_prepared(args.work, args.members)
        names = args.members or sorted(prepared["members"])
        state = environment.snapshot(cpu_interval_s=1.0)
        harness.require_ac(state)
        npu = results.npu_environment(harness.openvino_core())
        members = {}
        with tempfile.TemporaryDirectory(prefix="npu-ramp-") as temporary:
            for name in names:
                entry = prepared["members"][name]
                base = args.work / name
                feeds = {k: base / v["file"] for k, v in entry["inputs"].items()}
                blob = base / entry["blob"]["file"]
                time.sleep(harness.DEFAULT_COOLDOWN_S)
                probe = harness.npu_run(
                    blob, feeds, Path(temporary) / name / "probe", warmup=0, runs=20
                )
                per_run_s = float(np.median(probe["timing"]["samples_host_ns"])) * 1e-9
                runs = min(
                    args.max_runs, max(MIN_RUNS, math.ceil(args.seconds / per_run_s))
                )
                time.sleep(harness.DEFAULT_COOLDOWN_S)
                report = harness.npu_run(
                    blob, feeds, Path(temporary) / name / "ramp", warmup=0, runs=runs
                )
                device = np.asarray(report["timing"]["samples_device_ns"]) * 1e-3
                host = np.asarray(report["timing"]["samples_host_ns"], dtype=np.float64)
                record = {
                    "blob_sha256": entry["blob"]["sha256"],
                    "runs": runs,
                    "warmup": 0,
                    "elapsed_ms": float(host.sum() * 1e-6),
                    "lag1_autocorrelation": float(
                        np.corrcoef(device[:-1], device[1:])[0, 1]
                    ),
                    "device_us": stats.summary(device),
                    "samples_device_ns": report["timing"]["samples_device_ns"],
                    **settle(device, host),
                }
                members[name] = record
                print(
                    f"{name}: {runs} runs over {record['elapsed_ms']:.0f} ms; first 20 "
                    f"{record['first_window_median_us']:.1f} us, last tenth "
                    f"{record['final_median_us']:.1f} us; settled at run "
                    f"{record['settled_at_run']} ({record['settled_after_ms']:.0f} ms)",
                    flush=True,
                )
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
        "window": WINDOW,
        "settle_band": SETTLE_BAND,
        "seconds_target": args.seconds,
        "max_runs": args.max_runs,
        "members": members,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
