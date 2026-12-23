#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""How a member's device time moves over a long back to back run (P5, ADR 0041).

The variance study's sessions show device time falling through the 200 timed
runs of the large members (``resnet18`` from about 810 us to about 520 us),
with a lag one autocorrelation near 1: a trend, not noise. This runs every
member once, in a fresh npu-run process with no warmup, for between
``--seconds`` and twice that of back to back execution (at most
``--max-runs`` runs), and reports how the device time moves:

- the median of the first 20 runs, and of the last tenth of the runs;
- when it settles: the start of the first 100 ms window of wall time whose
  median is within ``SETTLE_BAND`` of the last tenth's median, and the
  share of later windows outside that band;
- the lag one autocorrelation; the first ``FIRST`` samples as measured,
  and the median of every block of ``WINDOW`` runs with the wall time at
  its end (a long run has tens of thousands of samples).

    python scripts/clock_ramp.py --work DIR [--members a,b]
        [--seconds 4] [--max-runs 100000] [--json experiments/p5/clock_ramp.json]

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
SETTLE_BAND = 0.05
WINDOW_MS = 100.0
MIN_RUNS = 200
FIRST = 400


def settle(device: np.ndarray, elapsed_ms: np.ndarray) -> dict[str, Any]:
    """When the device time reaches its steady level. ``elapsed_ms[i]`` is
    the wall time from the first submit to the return of run ``i``.

    The steady level is the median of the last tenth of the runs. The runs
    are grouped into windows of ``WINDOW_MS`` of wall time; the device time
    has settled at the start of the first window whose median is within
    ``SETTLE_BAND`` of the steady level. Small members keep moving by a
    few percent after that, so the share of later windows outside the band
    is reported beside it rather than folded into the definition."""
    tail = max(WINDOW, len(device) // 10)
    final = float(np.median(device[-tail:]))
    index = (elapsed_ms // WINDOW_MS).astype(np.int64)
    windows = np.unique(index)
    medians = np.array([np.median(device[index == w]) for w in windows])
    inside = np.abs(medians - final) <= SETTLE_BAND * final
    first = int(np.argmax(inside)) if inside.any() else None
    blocks = len(device) // WINDOW
    block_medians = np.median(device[: blocks * WINDOW].reshape(blocks, WINDOW), axis=1)
    return {
        "final_median_us": final,
        "first_window_median_us": float(block_medians[0]),
        "first_over_final": float(block_medians[0] / final),
        "settled_after_ms": (
            None if first is None else float(windows[first] * WINDOW_MS)
        ),
        "windows_outside_after_settling": (
            None if first is None else float(np.mean(~inside[first + 1 :]))
        ),
        "window_median_device_us": [round(float(v), 2) for v in medians],
        "block_median_device_us": [round(float(v), 2) for v in block_medians],
        "block_end_elapsed_ms": [
            round(float(elapsed_ms[(i + 1) * WINDOW - 1]), 2) for i in range(blocks)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", type=harness.csv)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--max-runs", type=int, default=100000)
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
                # The device can get up to twice as fast as the probe saw.
                runs = min(
                    args.max_runs,
                    max(MIN_RUNS, math.ceil(args.seconds / (0.5 * per_run_s))),
                )
                time.sleep(harness.DEFAULT_COOLDOWN_S)
                report = harness.npu_run(
                    blob, feeds, Path(temporary) / name / "ramp", warmup=0, runs=runs
                )
                timing = report["timing"]
                device = np.asarray(timing["samples_device_ns"]) * 1e-3
                wall = np.asarray(timing["samples_host_ns"], dtype=np.float64)
                wall += np.asarray(timing["samples_idle_ns"], dtype=np.float64)
                elapsed_ms = np.cumsum(wall) * 1e-6
                record = {
                    "blob_sha256": entry["blob"]["sha256"],
                    "runs": runs,
                    "warmup": 0,
                    "elapsed_ms": float(elapsed_ms[-1]),
                    "lag1_autocorrelation": float(
                        np.corrcoef(device[:-1], device[1:])[0, 1]
                    ),
                    "device_us": stats.summary(device),
                    "samples_device_ns_first": timing["samples_device_ns"][:FIRST],
                    **settle(device, elapsed_ms),
                }
                members[name] = record
                print(
                    f"{name}: {runs} runs over {record['elapsed_ms']:.0f} ms; first 20 "
                    f"{record['first_window_median_us']:.1f} us, last tenth "
                    f"{record['final_median_us']:.1f} us; settled after "
                    f"{record['settled_after_ms']} ms, then "
                    f"{record['windows_outside_after_settling']} of windows outside",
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
        "first_samples_kept": FIRST,
        "settle_band": SETTLE_BAND,
        "window_ms": WINDOW_MS,
        "seconds_target": args.seconds,
        "max_runs": args.max_runs,
        "members": members,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
