#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Which power and energy sources Windows 11 Home exposes, and how far they
can be trusted for the NPU (spec Section 15, TO VERIFY P5; ADR 0042).

Read only, with what ships with Windows: no install, no setting changed.

1. **Inventory.** The performance counter sets ``Energy Meter`` (the
   processor's RAPL domains, exposed by Windows' Energy Meter Interface) and
   ``Power Meter``, every instance and one sample; the ETW providers whose
   names mention power, energy or the NPU (``logman query providers``);
   whether ``powercfg /srumutil`` (the Energy Estimation Engine's data in
   the system resource usage monitor) runs without elevation.
2. **Trust.** The package RAPL energy over idle windows, and over windows of
   back to back inference of one suite member on the NPU (npu-run, the
   pinned blob): the idle draw's own spread against the increase under
   load. Nothing here is reported as an energy per inference; the
   increase over the idle median, and how much the idle draw moves, are
   what decide whether such a figure could be trusted.

    python scripts/energy_sources.py --work DIR [--member resnet18]
        [--windows 8] [--window-s 10] [--json experiments/p5/energy_sources.json]

``Energy Meter``'s Energy counter is cumulative, in picowatt hours (its
Power counter is in milliwatts; the two agree on that unit), and its Time
counter is in milliseconds.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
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

SCHEMA = "npu-energy-sources/1"
PKG = r"\Energy Meter(RAPL_Package0_PKG)"
PWH_TO_J = 3.6e-9


def run_text(command: list[str], timeout: int = 60) -> tuple[int | str, str]:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return type(exc).__name__, ""
    return completed.returncode, completed.stdout + completed.stderr


def counter_set(name: str) -> dict[str, Any]:
    code, text = run_text(["typeperf", "-qx", name])
    counters = [line.strip() for line in text.splitlines() if line.startswith("\\")]
    record: dict[str, Any] = {"listed": counters, "exit": code}
    if counters:
        sample = environment.typeperf(counters)
        record["sample"] = (
            sample if isinstance(sample, str) else dict(zip(*sample, strict=True))
        )
    return record


def providers() -> dict[str, Any]:
    code, text = run_text(["logman", "query", "providers"])
    keep = [
        " ".join(line.split())
        for line in text.splitlines()
        if any(w in line.lower() for w in ("power", "energy", "npu", "thermal"))
    ]
    return {"exit": code, "matching": keep}


def srumutil(scratch: Path) -> dict[str, Any]:
    out = scratch / "srum.csv"
    code, text = run_text(
        ["powercfg", "/srumutil", "/output", str(out), "/csv"], timeout=120
    )
    return {
        "exit": code,
        "message": " ".join(text.split())[:400],
        "wrote_a_file": out.is_file(),
    }


def package_energy() -> tuple[float, float]:
    """The cumulative package energy in joules and the Time counter in
    seconds, from one sample."""
    sample = environment.typeperf([PKG + r"\Energy", PKG + r"\Time"])
    if isinstance(sample, str):
        raise RuntimeError(sample)
    values = dict(zip(*sample, strict=True))
    energy = next(v for k, v in values.items() if k.endswith("\\Energy"))
    clock = next(v for k, v in values.items() if k.endswith("\\Time"))
    return energy * PWH_TO_J, clock * 1e-3


def idle_window(seconds: float) -> dict[str, float]:
    e0, t0 = package_energy()
    time.sleep(seconds)
    e1, t1 = package_energy()
    return {"joules": e1 - e0, "seconds": t1 - t0, "watts": (e1 - e0) / (t1 - t0)}


def load_window(
    work: Path, name: str, entry: dict[str, Any], seconds: float, scratch: Path
) -> dict[str, Any]:
    base = work / name
    feeds = {key: base / v["file"] for key, v in entry["inputs"].items()}
    probe = harness.npu_run(
        base / entry["blob"]["file"], feeds, scratch / "probe", warmup=5, runs=20
    )
    per_run_s = probe["timing"]["host_latency_us"]["median"] * 1e-6
    runs = max(100, int(seconds / per_run_s))
    e0, t0 = package_energy()
    report = harness.npu_run(
        base / entry["blob"]["file"], feeds, scratch / "load", warmup=5, runs=runs
    )
    e1, t1 = package_energy()
    return {
        "joules": e1 - e0,
        "seconds": t1 - t0,
        "watts": (e1 - e0) / (t1 - t0),
        "inferences": runs,
        "device_us_median": report["timing"]["device_us"]["median"],
        "host_us_median": report["timing"]["host_latency_us"]["median"],
        "note": (
            "the window includes two typeperf calls and npu-run's setup, which "
            "is why it is longer than the inference time"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--member", default="resnet18")
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--window-s", type=float, default=10.0)
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p5" / "energy_sources.json"
    )
    args = parser.parse_args(argv)
    scratch = args.work / "energy"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        prepared = harness.load_prepared(args.work, [args.member])
        state = environment.snapshot(cpu_interval_s=1.0)
        harness.require_ac(state)
        npu = results.npu_environment(harness.openvino_core())
        inventory = {
            "energy_meter": counter_set("Energy Meter"),
            "power_meter": counter_set("Power Meter"),
            "etw_providers": providers(),
            "powercfg_srumutil": srumutil(scratch),
        }
        idle, load = [], []
        entry = prepared["members"][args.member]
        for _ in range(args.windows):
            idle.append(idle_window(args.window_s))
            load.append(
                load_window(args.work, args.member, entry, args.window_s, scratch)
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
    idle_w = [w["watts"] for w in idle]
    load_w = [w["watts"] for w in load]
    increase = float(np.median(load_w) - np.median(idle_w))
    document = {
        "schema": SCHEMA,
        "manifest": results.manifest(
            npu=npu, state=state, tools={"npu-run": harness.tool_record("npu-run")},
            blob=None, pins=harness.pins_record(),
        ),  # fmt: skip
        "content_hash": results.content_hash(),
        "inventory": inventory,
        "trust": {
            "member": args.member,
            "blob_sha256": entry["blob"]["sha256"],
            "counter": PKG + r"\Energy (picowatt hours) and \Time (milliseconds)",
            "domain": (
                "the whole processor package: CPU cores, graphics, NPU, memory "
                "controller and the rest of the uncore. No NPU domain is exposed"
            ),
            "idle_windows": idle,
            "load_windows": load,
            "idle_watts": stats.summary(idle_w),
            "load_watts": stats.summary(load_w),
            "increase_of_medians_watts": increase,
            "idle_range_watts": float(max(idle_w) - min(idle_w)),
            "idle_range_over_increase": (
                float((max(idle_w) - min(idle_w)) / increase) if increase else None
            ),
        },
        "energy_per_inference": None,
        "energy_per_inference_null_reason": results.NULL_REASONS[
            "npu_energy_mj_per_inference"
        ],
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    print(
        f"package idle median {np.median(idle_w):.2f} W, under load "
        f"{np.median(load_w):.2f} W, idle range {max(idle_w) - min(idle_w):.2f} W"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
