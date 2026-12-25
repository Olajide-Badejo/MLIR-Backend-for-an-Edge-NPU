#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Does any part of a suite member run faster end to end on the CPU? (P8)

    python scripts/cpu_partition.py measure --work DIR [--members a,b]
        [--prediction ID]
    python scripts/cpu_partition.py summary [--check]

Spec Section 13 puts CPU partitioning in -O2 only "where measured cost says
so". This measures the cost that decides it, with no partitioning machinery
(ADR 0061):

1. **The whole member on the CPU**: the member's -O0 OpenVINO IR (the one
   the NPU compiles) compiled for OpenVINO's CPU plugin with
   ``PERFORMANCE_HINT=LATENCY`` and nothing else set, then the P5 protocol
   on the host clock: 20 warmup inferences, 2000 ms of back to back work,
   then 200 timed synchronous inferences, each from the call to its return.
   That is the CPU's end to end latency, set beside the NPU's host latency
   of the same member at -O0 (``experiments/p8/latency/<s>/O0/``).
2. **The largest SHAVE layer on the CPU**: one ``ScaledDotProductAttention``
   at ViT-Tiny's shape (1 x 3 x 197 x 64, f32) alone on the CPU, the same
   protocol, against that layer's span on the NPU in ViT-Tiny's -O0 profile.
   A split that moved it would also pay a round trip to the host and back
   for each of the twelve, at least the NPU's fixed submission cost.
3. **The round trip**: the smallest NPU host latency of the suite at -O0,
   which bounds from below what any split adds per NPU segment.

Writes ``experiments/p8/cpu/<member>.json`` and ``attention.json``;
``summary`` writes ``experiments/p8/cpu/summary.json`` from them and the
committed -O0 NPU cells, and ``--check`` recomputes it. Nothing here changes
a setting; the machine must be on AC power and otherwise quiet.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import environment, predictions, stats  # noqa: E402
from npu_bench.results import git_state  # noqa: E402
from npu_compile.pipeline import build_ir, sha256_file  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

OUT: Final[Path] = REPO / "experiments" / "p8" / "cpu"
NPU_CELLS: Final[Path] = REPO / "experiments" / "p8" / "latency"
SCHEMA: Final[str] = "npu-cpu-latency/1"
SUMMARY_SCHEMA: Final[str] = "npu-cpu-partition-summary/1"
WARMUP: Final[int] = 20
WARMUP_MS: Final[int] = 2000
RUNS: Final[int] = 200
ATTENTION_SHAPE: Final[tuple[int, ...]] = (1, 3, 197, 64)
CONFIG: Final[dict[str, str]] = {"PERFORMANCE_HINT": "LATENCY"}


def time_requests(compiled: Any, feed: list[np.ndarray]) -> dict[str, Any]:
    """The P5 protocol on the host clock for one compiled CPU model."""
    request = compiled.create_infer_request()
    for _ in range(WARMUP):
        request.infer(feed)
    end = time.perf_counter() + WARMUP_MS / 1000.0
    warm = 0
    while time.perf_counter() < end:
        request.infer(feed)
        warm += 1
    samples = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        request.infer(feed)
        samples.append(time.perf_counter_ns() - start)
    return {
        "warmup": WARMUP,
        "warmup_ms": WARMUP_MS,
        "warmup_runs_in_ms": warm,
        "runs": RUNS,
        "host_us": stats.summary(samples, scale=1e-3),
        "samples_host_ns": samples,
    }


def manifest(core: Any) -> dict[str, Any]:
    import openvino as ov

    sha, dirty = git_state()
    state = environment.snapshot(cpu_interval_s=1.0)
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "openvino_version": ov.__version__,
        "cpu_device_name": str(core.get_property("CPU", "FULL_DEVICE_NAME")),
        "cpu_inference_precision": str(
            core.get_property("CPU", "INFERENCE_PRECISION_HINT")
        ),
        "config": CONFIG,
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": environment.cpu_model(),
        "power_source": state.get("power_source"),
        "power_mode": state.get("power_mode"),
        "vendor_profile": state.get("vendor_profile"),
        "cpu_load_at_start": state.get("cpu_load"),
        "thermal_at_start": state.get("thermal"),
    }


def measure(args: argparse.Namespace) -> int:
    import openvino as ov

    state = environment.snapshot(cpu_interval_s=0.2)
    if not environment.on_ac(state):
        print("refused: not on AC power", file=sys.stderr)
        return 2
    prediction = None
    if args.prediction:
        landed = predictions.landing_sha(args.prediction)
        if landed is None:
            print(f"refused: {args.prediction} is not committed", file=sys.stderr)
            return 1
        prediction = (args.prediction, landed)
    core = ov.Core()
    every = {m.name: m for m in suite.members(suite.load_manifest())}
    names = args.members.split(",") if args.members else list(every)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        member = every[name]
        model = suite.load_verified(member, suite.cache_root())
        ir = build_ir(model, args.work / name, name)
        compiled = core.compile_model(core.read_model(str(ir.xml)), "CPU", CONFIG)
        inputs = seeded_inputs(model)
        feed = [inputs[i.get_any_name()] for i in compiled.inputs]
        timing = time_requests(compiled, feed)
        document = {
            "schema": SCHEMA,
            "member": name,
            "group": member.group,
            "what": "the member's -O0 OpenVINO IR on OpenVINO's CPU plugin",
            "xml_sha256": sha256_file(ir.xml),
            "bin_sha256": sha256_file(ir.bin),
            "prediction_id": prediction[0] if prediction else None,
            "prediction_sha": prediction[1] if prediction else None,
            "manifest": manifest(core),
            **timing,
        }
        (OUT / f"{name}.json").write_text(
            json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"{name}: CPU {timing['host_us']['median']:.1f} us", flush=True)
    if not args.members or "vit_tiny_patch16_224" in names:
        from openvino import opset13

        q, k, v = (
            opset13.parameter(ATTENTION_SHAPE, np.float32, name=n) for n in "qkv"
        )
        sdpa = opset13.scaled_dot_product_attention(q, k, v, causal=False)
        model = ov.Model([sdpa], [q, k, v], "attention")
        compiled = core.compile_model(model, "CPU", CONFIG)
        rng = np.random.default_rng(20261225)
        feed = [rng.standard_normal(ATTENTION_SHAPE).astype(np.float32) for _ in "qkv"]
        timing = time_requests(compiled, feed)
        document = {
            "schema": SCHEMA,
            "member": "attention",
            "what": (
                "one ScaledDotProductAttention-13 at ViT-Tiny's shape "
                f"{list(ATTENTION_SHAPE)}, f32, on OpenVINO's CPU plugin"
            ),
            "prediction_id": prediction[0] if prediction else None,
            "prediction_sha": prediction[1] if prediction else None,
            "manifest": manifest(core),
            **timing,
        }
        (OUT / "attention.json").write_text(
            json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"attention: CPU {timing['host_us']['median']:.1f} us", flush=True)
    return 0


def npu_cells() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(NPU_CELLS.glob("s*/O0/*-latency.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        out.setdefault(document["cell"]["member"], []).append(document)
    return out


def summary_document() -> dict[str, Any]:
    npu = npu_cells()
    members = {}
    for path in sorted(OUT.glob("*.json")):
        if path.name in ("summary.json", "attention.json"):
            continue
        cpu = json.loads(path.read_text(encoding="utf-8"))
        name = cpu["member"]
        cells = npu.get(name, [])
        npu_host = (
            statistics.median(c["metrics"]["host_us"]["median"] for c in cells)
            if cells
            else None
        )
        cpu_host = cpu["host_us"]["median"]
        members[name] = {
            "group": cpu["group"],
            "cpu_host_us": round(cpu_host, 2),
            "cpu_ci95": [
                round(cpu["host_us"]["ci95_low"], 2),
                round(cpu["host_us"]["ci95_high"], 2),
            ],
            "npu_host_us": None if npu_host is None else round(npu_host, 2),
            "npu_sessions": len(cells),
            "cpu_over_npu": None if npu_host is None else round(cpu_host / npu_host, 3),
            "faster": (
                None if npu_host is None else ("cpu" if cpu_host < npu_host else "npu")
            ),
        }
    attention: dict[str, Any] | None = None
    attention_path = OUT / "attention.json"
    vit = npu.get("vit_tiny_patch16_224", [])
    if attention_path.is_file() and vit:
        cpu = json.loads(attention_path.read_text(encoding="utf-8"))
        spans = []
        for cell in vit:
            layers = (cell["metrics"].get("profile") or {}).get("layers", [])
            spans += [
                layer["sw_us"]["median"]
                for layer in layers
                if layer["layer_type"] == "ScaledDotProductAttention"
            ]
        attention = {
            "cpu_host_us": round(cpu["host_us"]["median"], 2),
            "npu_shave_busy_us_median": (
                round(statistics.median(spans), 2) if spans else None
            ),
            "layers": len(spans),
        }
    hosts = [m["npu_host_us"] for m in members.values() if m["npu_host_us"]]
    return {
        "schema": SUMMARY_SCHEMA,
        "members": members,
        "attention": attention,
        "smallest_npu_host_us": round(min(hosts), 2) if hosts else None,
        "cpu_faster_members": sorted(
            n for n, m in members.items() if m["faster"] == "cpu"
        ),
    }


def summary(args: argparse.Namespace) -> int:
    target = OUT / "summary.json"
    text = json.dumps(summary_document(), indent=1, sort_keys=True) + "\n"
    if args.check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print("summary: identical" if same else "summary: DIFFERS")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(REPO).as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("measure")
    one.add_argument("--work", type=Path, required=True)
    one.add_argument("--members")
    one.add_argument("--prediction")
    total = commands.add_parser("summary")
    total.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    return measure(args) if args.command == "measure" else summary(args)


if __name__ == "__main__":
    sys.exit(main())
