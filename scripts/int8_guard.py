#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Run the D-0080 guard on INT8 models of the suite (ADR 0050).

    python scripts/int8_guard.py --work DIR [--members a,b] [--configs c,d]
        [--compiler-type PLUGIN|DRIVER] [--jobs N] [--out experiments/p7/guard]

For each member and calibration configuration: build the quantized model
with npu-compile's pipeline and the committed statistics file, compute the
reference outputs the guard needs (in `--jobs` processes, on the CPU), then
on the NPU run the model on the guard's regular and stressed inputs, the
weights only (doctored) model on the stressed inputs, and the profiling
blob once per fresh request; and write one report per model,
`<member>-<config>-<compiler>.json`, with every check (`npu_quant.guard`).

The report names the blob by sha256: the accuracy and latency scripts run
an INT8 blob only if a report with that sha256 passed. Blobs are kept in
`--work` for them. Exit status: 0 every model passed; 1 a model failed the
guard (its report says which check); 2 no NPU or no tools; 3 the NPU did
not answer.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_compile.pipeline import Quantization, build_ir, sha256_file  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import device, feeds, guard, methods  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-int8-guard/1"
TRAINED = ("resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0")
SYNTHETIC = (
    "lenet",
    "lenet_batched",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
)
CALIBRATION = REPO / "experiments" / "p7" / "calibration"
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3


def git(*args: str) -> str | None:
    completed = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def model_of(member: str) -> Any:
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    return suite.load_verified(members[member], suite.cache_root())


def regular_feeds(member: str) -> list[list[np.ndarray]]:
    return feeds.guard_feeds(
        member, model_of(member), member in TRAINED, suite.cache_root()
    )


def build(member: str, config: str, work: Path, activations: bool = True) -> Any:
    folder = work / member / config / ("int8" if activations else "weights_only")
    return build_ir(
        model_of(member),
        folder,
        member,
        quantization=Quantization(CALIBRATION / f"{member}.json", config, activations),
    )


def references_job(args: tuple[str, str, str]) -> str:
    """Compute and save the attribution references of one model (a worker)."""
    member, config, work_text = args
    work = Path(work_text)
    ir = build(member, config, work)
    function = read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)
    target = ir.npu.parent / "attribution.npz"
    key = sha256_file(ir.npu)
    if target.is_file():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["key"]) == key:
                return f"{member} {config}: cached"
    stress = feeds.stressed(regular_feeds(member), guard.STRESS_GAIN)
    refs = guard.attribution_references(function, stress)
    np.savez(
        target,
        key=np.array(key),
        reference=refs.reference,
        directions=refs.directions,
        all_removed=refs.all_removed,
        quantize=np.array([q.quantize for q in refs.quantizers]),
        dequantize=np.array([q.dequantize for q in refs.quantizers]),
        location=np.array([q.location for q in refs.quantizers]),
    )
    return f"{member} {config}: {len(refs.quantizers)} quantizers"


def load_references(path: Path, key: str) -> guard.Attribution:
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["key"]) != key:
            raise guard.GuardError(f"{path} was computed for another module")
        pairs = [
            guard.Quantizer(str(q), str(d), str(loc))
            for q, d, loc in zip(
                saved["quantize"], saved["dequantize"], saved["location"], strict=True
            )
        ]
        return guard.Attribution(
            pairs,
            saved["reference"].copy(),
            saved["directions"].copy(),
            saved["all_removed"].copy(),
        )


def guard_model(
    core: Any, member: str, config: str, compiler: str, work: Path
) -> dict[str, Any]:
    ir = build(member, config, work)
    function = read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)
    refs = load_references(ir.npu.parent / "attribution.npz", sha256_file(ir.npu))
    regular = regular_feeds(member)
    stress = feeds.stressed(regular, guard.STRESS_GAIN)

    blob = device.compile_ir(core, ir.xml, compiler)
    blob_dir = ir.npu.parent / compiler
    blob_dir.mkdir(parents=True, exist_ok=True)
    (blob_dir / f"{member}.blob").write_bytes(blob.data)
    runner = device.Runner(core, blob.data)
    on_regular = [runner.run(feed) for feed in regular]
    on_stress = [runner.run(feed) for feed in stress]
    del runner
    bound = guard.bound_check(function, regular, on_regular)
    attribution = guard.attribute(refs, guard.flatten(on_stress))

    doctored_ir = build(member, config, work, activations=False)
    doctored_blob = device.compile_ir(core, doctored_ir.xml, compiler)
    doctored_runner = device.Runner(core, doctored_blob.data)
    doctored_out = [doctored_runner.run(feed) for feed in stress]
    del doctored_runner
    doctored = guard.attribute(refs, guard.flatten(doctored_out))
    doctored_failed = not doctored["passed"]

    profiling_blob = device.compile_ir(core, ir.xml, compiler, profiling=True)
    profiler = device.Runner(core, profiling_blob.data, profiling=True)
    layers = profiler.profile(regular[0], runs=3)
    del profiler
    profile = guard.profile_check(function, layers)

    for block in (attribution, doctored):
        block["rows"] = [
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
            for r in block["rows"]
        ]
    passed = bool(
        bound["passed"]
        and attribution["passed"]
        and doctored_failed
        and profile["passed"]
    )
    calibration_file = CALIBRATION / f"{member}.json"
    return {
        "schema": SCHEMA,
        "member": member,
        "config": config,
        "compiler_type": compiler,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "environment": device.environment(core, compiler),
        "calibration": {
            "file": calibration_file.name,
            "sha256": sha256_file(calibration_file),
        },
        "model_sha256": suite.sha256_file(
            {m.name: m for m in suite.members(suite.load_manifest())}[member].onnx_path(
                suite.cache_root()
            )
        ),
        "ir": {
            "npu_mlir_sha256": sha256_file(ir.npu),
            "xml_sha256": sha256_file(ir.xml),
            "bin_sha256": sha256_file(ir.bin),
        },
        "blob": {"sha256": blob.sha256, "bytes": len(blob.data), "config": blob.config},
        "profiling_blob": {
            "sha256": profiling_blob.sha256,
            "bytes": len(profiling_blob.data),
        },
        "doctored_blob": {
            "sha256": doctored_blob.sha256,
            "bytes": len(doctored_blob.data),
        },
        "inputs": {
            "regular": (
                f"selection split positions {list(feeds.GUARD_IMAGES)}"
                if member in TRAINED
                else f"seeded_inputs seeds {list(feeds.GUARD_SEEDS)}"
            ),
            "stress_gain": guard.STRESS_GAIN,
        },
        "thresholds": {
            "attribution": guard.ATTRIBUTION_THRESHOLD,
            "observable_std": guard.OBSERVABLE_STD,
        },
        "bound": bound,
        "attribution": attribution,
        "doctored": {**doctored, "failed_as_required": bool(doctored_failed)},
        "profile": profile,
        "profile_layers": layers,
        "passed": passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", default=",".join(TRAINED + SYNTHETIC))
    parser.add_argument("--configs", default=",".join(methods.CONFIGS))
    parser.add_argument(
        "--compiler-type", choices=device.COMPILER_TYPES, default="PLUGIN"
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "p7" / "guard"
    )
    args = parser.parse_args(argv)

    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    members = args.members.split(",")
    configs = args.configs.split(",")
    jobs = [(m, c, str(args.work)) for m in members for c in configs]
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(references_job, jobs):
            print(
                f"references: {message} ({time.perf_counter() - start:.0f} s)",
                flush=True,
            )
    args.out.mkdir(parents=True, exist_ok=True)
    status = EXIT_OK
    for member, config, _ in jobs:
        try:
            report = guard_model(core, member, config, args.compiler_type, args.work)
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
        path = args.out / f"{member}-{config}-{args.compiler_type}.json"
        path.write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        a, d = report["attribution"], report["doctored"]
        print(
            f"{member} {config} {args.compiler_type}: passed {report['passed']}; bound "
            f"{max(report['bound']['max_ratio_per_input']):.3g}; attribution max |c| "
            f"{a['max_abs_c']:.3f} max std {a['max_std']:.3f} ({a['quantizers']}); "
            f"doctored min c {d['min_c']:.3f}; profile "
            f"{report['profile']['present_on_dpu']}/{report['profile']['quantized_ops']}",
            flush=True,
        )
        if not report["passed"]:
            status = EXIT_FAILED
    return status


if __name__ == "__main__":
    sys.exit(main())
