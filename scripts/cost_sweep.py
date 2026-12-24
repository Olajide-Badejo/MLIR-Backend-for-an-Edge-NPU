#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model's microbenchmark sweep on the NPU (ADR 0045).

    python scripts/cost_sweep.py list [--ops conv,matmul]
    python scripts/cost_sweep.py prepare --work DIR [--models a,b] [--ops conv]
    python scripts/cost_sweep.py latency --work DIR --out DIR
        [--session LABEL] [--order-seed N] [--models a,b]
        [--runs N] [--warmup N] [--warmup-ms MS] [--profile-runs N] [--cooldown-s S]

``prepare`` builds every model of `npu_cost.sweep` (or the named subset),
saves its ONNX file, compiles it with npu-compile's pins and once more
with ``PERF_COUNT=YES`` for the profile, and saves its seeded input, the
way ``run_benchmarks.py prepare`` does for a suite member; its
``prepared.json`` names every blob by sha256 and every model by its
parameters and its sha256.

``latency`` measures each prepared model with the benchmark harness's
latency cell (``run_benchmarks.latency_cell``, the P5 protocol: 20 warmup
runs, then 2000 ms of back to back runs, then 200 timed runs, and a
profiled process of 30 runs after the same warmup), adds the model's
record (``manifest.sweep_model``) and writes the result through the
schema. The cells are named ``<model>-O0-<precision>-latency`` and their
group is ``sweep``; no sweep model is a suite member.

Every device wait has a timeout; a timeout stops the sweep (exit 3) and
nothing is done to the device. Exit status: 0 done; 1 a failure; 2 no NPU,
no tools, not on AC power; 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import json
import random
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
from npu_bench import environment, results  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_cost import sweep  # noqa: E402

#: The P5 protocol (ADR 0041): the cost model predicts the settled clock.
DEFAULT_WARMUP_MS = 2000

#: The group of a sweep cell; never a suite group.
GROUP = "sweep"


def cell_precision(model: sweep.SweepModel) -> str:
    """The precision a sweep cell records: what the NPU computes in. A model
    with f32 inputs and outputs computes in f16 (ADR 0033)."""
    return "int8-qdq" if model.precision == "int8-qdq" else "fp16"


def select(models: list[str] | None, ops: list[str] | None) -> list[sweep.SweepModel]:
    chosen = list(sweep.SWEEP.values())
    if models:
        unknown = [m for m in models if m not in sweep.SWEEP]
        if unknown:
            raise SystemExit(f"not sweep models: {unknown}")
        chosen = [sweep.SWEEP[m] for m in models]
    if ops:
        chosen = [m for m in chosen if m.op in ops]
    return chosen


def prepare(work: Path, chosen: list[sweep.SweepModel]) -> int:
    import openvino as ov
    from npu_compile.pipeline import compile_blob, compile_onnx
    from npu_frontend.mapping_cases import seeded_inputs

    core = ov.Core()
    work.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {}
    for model in chosen:
        start = time.perf_counter()
        name = model.name
        out = work / name
        out.mkdir(parents=True, exist_ok=True)
        proto = model.model()
        onnx_path = out / f"{name}.onnx"
        onnx_path.write_bytes(proto.SerializeToString())
        compiled = compile_onnx(onnx_path, out, name=name, mode="offline", repeats=0)
        if compiled["model"]["sha256"] != model.sha256:
            raise RuntimeError(f"{name}: the compiled model is not the generated one")
        profiling = compile_blob(
            core,
            out / f"{name}.xml",
            offline=True,
            repeats=0,
            extra_config={"PERF_COUNT": "YES"},
        )
        (out / f"{name}.profile.blob").write_bytes(profiling.data)
        inputs: dict[str, dict[str, str]] = {}
        for key, array in seeded_inputs(proto).items():
            path = out / f"input_{len(inputs)}.npy"
            np.save(path, array)
            inputs[key] = {"file": path.name, "sha256": harness.sha256_file(path)}
        record[name] = {
            "group": GROUP,
            "precision": cell_precision(model),
            "sweep_model": model.record(),
            "model_sha256": compiled["model"]["sha256"],
            "ir": compiled["ir"],
            "interface": compiled["interface"],
            "blob": compiled["blob"],
            "profiling_blob": {
                "file": f"{name}.profile.blob",
                "sha256": profiling.sha256,
                "bytes": len(profiling.data),
                "config": profiling.config,
                "equals_pinned_blob": profiling.sha256 == compiled["blob"]["sha256"],
            },
            "inputs": inputs,
            "compile_manifest": f"{name}.manifest.json",
            "compile_environment": compiled["environment"],
        }
        print(
            f"{name}: blob {compiled['blob']['sha256'][:12]} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    sha, dirty = results.git_state()
    document = {
        "schema": harness.PREPARED_SCHEMA,
        "git_sha": sha,
        "git_dirty": dirty,
        "content_hash": results.content_hash(),
        "pins": harness.pins_record(),
        "members": record,
    }
    (work / "prepared.json").write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return harness.EXIT_OK


def latency(args: argparse.Namespace) -> int:
    prepared = harness.load_prepared(args.work, args.models)
    harness.require_ac(environment.snapshot(cpu_interval_s=0.2))
    npu = results.npu_environment(harness.openvino_core())
    names = list(prepared["members"])
    if args.order_seed is not None:
        random.Random(args.order_seed).shuffle(names)
    with tempfile.TemporaryDirectory(prefix="npu-sweep-") as temporary:
        for position, name in enumerate(names):
            entry = prepared["members"][name]
            cell = harness.latency_cell(
                args.work, name, entry, npu,
                runs=args.runs, warmup=args.warmup, warmup_ms=args.warmup_ms,
                profile_runs=args.profile_runs, cooldown_s=args.cooldown_s,
                session=args.session, position=position, scratch=Path(temporary),
            )  # fmt: skip
            cell["manifest"]["sweep_model"] = entry["sweep_model"]
            results.write_result(cell, args.out)
            device = cell["metrics"]["device_us"]
            print(
                f"[{position + 1}/{len(names)}] {name}: device median "
                f"{device['median']:.1f} us",
                flush=True,
            )
    return harness.EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("list", help="the sweep's models")
    p.add_argument("--ops", type=harness.csv)
    p = sub.add_parser("prepare", help="build and compile the sweep's models")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--models", type=harness.csv)
    p.add_argument("--ops", type=harness.csv)
    p = sub.add_parser("latency", help="measure the prepared models")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=harness.csv)
    p.add_argument("--session", help="a label recorded in every manifest")
    p.add_argument("--order-seed", type=int, help="shuffle the cell order")
    p.add_argument("--runs", type=int, default=harness.DEFAULT_RUNS)
    p.add_argument("--warmup", type=int, default=harness.DEFAULT_WARMUP)
    p.add_argument("--warmup-ms", type=int, default=DEFAULT_WARMUP_MS)
    p.add_argument("--profile-runs", type=int, default=harness.DEFAULT_PROFILE_RUNS)
    p.add_argument("--cooldown-s", type=float, default=harness.DEFAULT_COOLDOWN_S)
    args = parser.parse_args(argv)
    if args.mode == "list":
        for model in select(None, args.ops):
            print(f"{model.name} {model.sha256}")
        return harness.EXIT_OK
    try:
        if args.mode == "prepare":
            return prepare(args.work, select(args.models, args.ops))
        return latency(args)
    except harness.EnvironmentRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return harness.EXIT_ENVIRONMENT
    except DeviceTimeout as exc:
        print(
            f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
            file=sys.stderr,
        )
        return harness.EXIT_TIMEOUT


if __name__ == "__main__":
    sys.exit(main())
