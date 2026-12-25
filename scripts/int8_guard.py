#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Run the D-0080 guard on INT8 models of the suite (ADR 0050).

    python scripts/int8_guard.py --work DIR [--members a,b] [--configs c,d]
        [--compiler-type PLUGIN|DRIVER] [--jobs N] [--out experiments/p7/guard]
        [--stage all|differential]
    python scripts/int8_guard.py --work DIR --members a,b --configs O2[,O2-no-P]
        --compiler-type member --out experiments/p8/guard

The configuration ``imported`` (P9) guards a member that arrives
quantized, the `mb_qdq_*` microbenchmarks: its quantizer pairs are the ones
the QDQ ONNX model imports with, its build is the -O0 import with no
calibration file, and its weights only model is the same module with every
activation pair removed. Every level compiles these members to the same
blob, so one report covers all three.

A configuration that starts with ``O2`` is an -O2 build (P8, ADR 0059):
the level or leave one out variant of ``npu_compile.levels``, at the
member's headline configuration, mixed precision policy and hard sigmoid
fold; its weights only model is the same build with ``activations=false``,
and every model the differential compiles is lowered by -O2's own pipeline.
``--compiler-type member`` takes each member's own (ADR 0054). The report is
``<member>-<variant>-<compiler>.json``.

For each member and calibration configuration: build the quantized model
with npu-compile's pipeline and the committed statistics file, compute the
reference outputs the guard needs (in `--jobs` processes, on the CPU), then
on the NPU run the model on the guard's regular and stressed inputs, the
weights only (doctored) model on the stressed inputs, and the profiling
blob once per fresh request; and write one report per model,
`<member>-<config>-<compiler>.json`, with every check (`npu_quant.guard`).

`--stage differential` then adds checks 2 and 3 of guard schema 2 to an
existing report: per activation quantizer, the model without it compiled
and run on the stressed inputs, and the model with a planted quantizer on
its output, which must fall below the threshold. It recompiles the model
and refuses if the blob is not the one the report names, and it sets the
report's `passed` from the schema 2 gate. A quantizer below the threshold
is named inert on the device at the guard's inputs, not dropped (D-0100).

`--stage presence` then asks, for each such quantizer of an existing
report, whether the pair is in the blob at all: the blobs with and without
it run on the inputs of `npu_quant.guard.presence_inputs`, and outputs that
differ on any input show it is. It adds `presence` to the report and never
changes `passed`: the gate stays conservative.

The report names the blob by sha256: the accuracy and latency scripts run
an INT8 blob only if a report with that sha256 passed. Blobs are kept in
`--work` for them. Exit status: 0 every model passed; 1 a model failed the
guard (its report says which check); 2 no NPU or no tools; 3 the NPU did
not answer.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_compile import levels  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_compile.pipeline import (  # noqa: E402
    Optimization,
    Quantization,
    build_ir,
    lower,
    serialize,
    sha256_file,
)
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import device, feeds, guard, methods  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-int8-guard/2"
#: The input scales a quantizer inert on the stress inputs is looked at again
#: with (1 is the regular inputs).
INERT_GAINS = (1.0, 0.5, 0.25, 2.0)
STRESS_AND_INERT_GAINS = "4, 1, 0.5, 0.25, 2"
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
#: The configuration of a member that arrives quantized (QDQ ONNX).
IMPORTED = "imported"
QDQ_MEMBERS = (
    "mb_qdq_conv_per_tensor_i8",
    "mb_qdq_matmul_per_tensor_i8",
    "mb_qdq_conv_per_channel_i8",
    "mb_qdq_matmul_per_channel_i8",
)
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


def is_variant(config: str) -> bool:
    """Whether ``config`` names an -O2 build rather than a P7 configuration."""
    return config.startswith("O2")


def is_imported(config: str) -> bool:
    """Whether ``config`` guards the quantizers a QDQ model imports with."""
    return config == IMPORTED


def optimization_of(member: str, config: str, activations: bool = True) -> Optimization:
    """The build a guard job checks: P7's -O0 INT8 route at ``config``, the
    -O2 variant ``config`` names, or the -O0 import of a QDQ member."""
    if is_imported(config):
        return Optimization("O0")
    if not is_variant(config):
        return Optimization(
            "O0", Quantization(CALIBRATION / f"{member}.json", config, activations)
        )
    level, without = levels.parse_variant(config)
    optimization = levels.optimization(member, level, without)
    if optimization.quantization is None:
        raise guard.GuardError(f"{member} at {config} quantizes nothing to guard")
    return dataclasses.replace(
        optimization,
        quantization=dataclasses.replace(
            optimization.quantization, activations=activations
        ),
    )


def level_of(config: str) -> str:
    return "O2" if is_variant(config) else "O0"


def compiler_of(member: str, requested: str) -> str:
    return levels.compiler_type(member) if requested == "member" else requested


def build(member: str, config: str, work: Path, activations: bool = True) -> Any:
    folder = work / member / config / ("int8" if activations else "weights_only")
    if is_imported(config):
        return build_imported(member, work, folder, activations)
    return build_ir(
        model_of(member),
        folder,
        member,
        optimization=optimization_of(member, config, activations),
    )


def build_imported(member: str, work: Path, folder: Path, activations: bool) -> Any:
    """The -O0 import of a QDQ member; without ``activations``, the same
    module with every activation pair removed, lowered and serialized."""
    ir = build_ir(model_of(member), work / member / IMPORTED / "int8", member)
    if activations:
        return ir
    text = ir.npu.read_text(encoding="utf-8")
    function = read_function(verify(text).generic)
    for pair in guard.activation_quantizers(function):
        text = guard.remove_pair(text, pair.location)
    folder.mkdir(parents=True, exist_ok=True)
    stripped = dataclasses.replace(
        ir,
        npu=folder / ir.npu.name,
        ovir=folder / ir.ovir.name,
        xml=folder / ir.xml.name,
        bin=folder / ir.bin.name,
    )
    ovir_text = lower(text, level="O0")
    stripped.npu.write_text(text, encoding="utf-8", newline="\n")
    stripped.ovir.write_text(ovir_text, encoding="utf-8", newline="\n")
    serialize(ovir_text, stripped.xml, stripped.bin)
    return stripped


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
    # Evidence, not the gate (guard schema 2): see npu_quant.guard.
    attribution_gate = bool(
        bound["passed"]
        and attribution["passed"]
        and doctored_failed
        and profile["passed"]
    )
    calibration_file = CALIBRATION / f"{member}.json"
    optimization = optimization_of(member, config)
    if is_imported(config):
        calibration: dict[str, Any] = {
            "file": None,
            "sha256": None,
            "null_reason": "the member arrives quantized: its pairs are imported",
        }
    else:
        assert optimization.quantization is not None
        calibration = {
            "file": calibration_file.name,
            "sha256": sha256_file(calibration_file),
        }
    return {
        "schema": SCHEMA,
        "member": member,
        "config": (
            IMPORTED
            if optimization.quantization is None
            else optimization.quantization.config
        ),
        "variant": config if is_variant(config) else None,
        "optimization": optimization.record(),
        "compiler_type": compiler,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "environment": device.environment(core, compiler),
        "calibration": calibration,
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
        "attribution_and_doctored_passed": attribution_gate,
        "gate": "pending: the differential stage sets passed",
        "passed": False,
    }


def stress_outputs(runner: device.Runner, stress: list[list[np.ndarray]]) -> np.ndarray:
    return guard.flatten([runner.run(feed) for feed in stress])


def differential_stage(
    core: Any, member: str, config: str, compiler: str, work: Path, out: Path
) -> dict[str, Any]:
    """Checks 2 and 3 of guard schema 2, added to the report in `out`."""
    path = out / f"{member}-{config}-{compiler}.json"
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    ir = build(member, config, work)
    text = ir.npu.read_text(encoding="utf-8")
    if sha256_file(ir.npu) != report["ir"]["npu_mlir_sha256"]:
        raise guard.GuardError(f"{path.name}: the module is not the one checked")
    refs = load_references(ir.npu.parent / "attribution.npz", sha256_file(ir.npu))
    stress = feeds.stressed(regular_feeds(member), guard.STRESS_GAIN)
    blob = device.compile_ir(core, ir.xml, compiler)
    if blob.sha256 != report["blob"]["sha256"]:
        raise guard.GuardError(
            f"{path.name}: the blob compiled now is not the one checked"
        )
    base = stress_outputs(device.Runner(core, blob.data), stress)

    folder = ir.npu.parent / "differential"
    folder.mkdir(parents=True, exist_ok=True)
    scale = float(np.max(np.abs(refs.reference))) / 64.0
    planted_text = guard.plant(text, scale)
    variants = [
        (q.location, guard.remove_pair(text, q.location)) for q in refs.quantizers
    ]
    variants.append((guard.PLANTED, planted_text))

    def lowered(item: tuple[int, tuple[str, str]]) -> Path:
        index, (_, npu_text) = item
        xml = folder / f"v{index}.xml"
        serialize(lower(npu_text, level=level_of(config)), xml, xml.with_suffix(".bin"))
        return xml

    with ThreadPoolExecutor(max_workers=6) as pool:
        xmls = list(pool.map(lowered, enumerate(variants)))
    changes = []
    for xml in xmls:
        variant_blob = device.compile_ir(core, xml, compiler)
        changes.append(
            stress_outputs(device.Runner(core, variant_blob.data), stress) - base
        )
    references = [refs.directions[:, i] for i in range(len(refs.quantizers))]
    device_changes = changes[:-1]
    checked_on = ["stress"] * len(references)
    function = read_function(verify(text).generic)
    # A quantizer inert on the stress inputs may only be saturated there (a
    # squeeze and excitation gate at 0 or 1): look again on the regular
    # inputs and on scaled copies of them, in `INERT_GAINS` order, and judge
    # it on the first where the reference sees it.
    inert = [i for i, r in enumerate(references) if not np.any(r)]
    if inert:
        regular = regular_feeds(member)
        variant_blobs = {i: device.compile_ir(core, xmls[i], compiler) for i in inert}
        base_runner = device.Runner(core, blob.data)
        for gain in INERT_GAINS:
            pending = [i for i in inert if checked_on[i] == "stress"]
            if not pending:
                break
            inputs = feeds.stressed(regular, gain)
            q_out = guard.exact_outputs(function, inputs)
            base_out = stress_outputs(base_runner, inputs)
            for i in pending:
                change = (
                    guard.exact_outputs(
                        guard.without(function, [refs.quantizers[i]]), inputs
                    )
                    - q_out
                )
                if not np.any(change):
                    continue
                references[i] = change
                device_changes[i] = (
                    stress_outputs(device.Runner(core, variant_blobs[i].data), inputs)
                    - base_out
                )
                checked_on[i] = f"inputs times {gain:g}"
        for i in inert:
            if checked_on[i] == "stress":
                checked_on[i] = f"inert at gains {STRESS_AND_INERT_GAINS}"
    differential = guard.differential_check(
        [q.location for q in refs.quantizers], references, device_changes
    )
    for row, where in zip(differential["rows"], checked_on, strict=True):
        row["checked_on"] = where
    planted_fn = read_function(verify(planted_text).generic)
    planted_ref = guard.exact_outputs(planted_fn, stress) - guard.exact_outputs(
        function, stress
    )
    planted = guard.planted_check(planted_ref, changes[-1])
    planted["scale"] = scale
    for row in differential["rows"]:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 6)
    report["schema"] = SCHEMA
    report["differential"] = differential
    report["planted"] = planted
    report["differential_at"] = {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "thresholds": {"ratio": guard.DIFFERENTIAL_RATIO},
    }
    report["red_proof"] = (
        "planted"
        if planted["failed_as_required"]
        else ("doctored" if report["doctored"]["failed_as_required"] else None)
    )
    report["gate"] = "bound, differential, a red proof, profile (schema 2)"
    report["passed"] = bool(
        report["bound"]["passed"]
        and differential["passed"]
        and report["red_proof"] is not None
        and report["profile"]["passed"]
    )
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return report


def presence_stage(
    core: Any, member: str, config: str, compiler: str, work: Path, out: Path
) -> dict[str, Any]:
    """The presence check (D-0100) of every quantizer the report's
    differential found inert on the device, added to the report in `out`."""
    path = out / f"{member}-{config}-{compiler}.json"
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    inert = guard.device_inert(report.get("differential") or {})
    ir = build(member, config, work)
    text = ir.npu.read_text(encoding="utf-8")
    if sha256_file(ir.npu) != report["ir"]["npu_mlir_sha256"]:
        raise guard.GuardError(f"{path.name}: the module is not the one checked")
    blob = device.compile_ir(core, ir.xml, compiler)
    if blob.sha256 != report["blob"]["sha256"]:
        raise guard.GuardError(
            f"{path.name}: the blob compiled now is not the one checked"
        )
    labels, inputs = guard.presence_inputs(regular_feeds(member))
    rows = {}
    if inert:
        base_runner = device.Runner(core, blob.data)
        base = [np.asarray(base_runner.run(f)[0]) for f in inputs]
        del base_runner
        folder = ir.npu.parent / "presence"
        folder.mkdir(parents=True, exist_ok=True)
        for location in inert:
            xml = folder / (location.replace("/", "_") + ".xml")
            serialize(
                lower(guard.remove_pair(text, location), level=level_of(config)),
                xml,
                xml.with_suffix(".bin"),
            )
            variant = device.compile_ir(core, xml, compiler)
            runner = device.Runner(core, variant.data)
            without = [np.asarray(runner.run(f)[0]) for f in inputs]
            del runner
            check = guard.presence_check(labels, base, without)
            check["blob_without_pair_sha256"] = variant.sha256
            rows[location] = check
    report["presence"] = {
        "quantizers": rows,
        "inputs": len(inputs),
        "git_sha": git("rev-parse", "HEAD"),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
    }
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return report


def run_presence(core: Any, jobs: list[tuple[str, str, str]], args: Any) -> int:
    for member, config, _ in jobs:
        compiler = compiler_of(member, args.compiler_type)
        try:
            report = presence_stage(core, member, config, compiler, args.work, args.out)
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
        for location, check in report["presence"]["quantizers"].items():
            print(
                f"{member} {config} {compiler} {location}: differ on "
                f"{check['differ_on']} of {check['inputs']}: {check['verdict']}",
                flush=True,
            )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", default=",".join(TRAINED + SYNTHETIC))
    parser.add_argument("--configs", default=",".join(methods.CONFIGS))
    parser.add_argument(
        "--compiler-type", choices=(*device.COMPILER_TYPES, "member"), default="PLUGIN"
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "p7" / "guard"
    )
    parser.add_argument(
        "--stage", choices=("all", "differential", "presence"), default="all"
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
    if args.stage == "differential":
        return run_differential(core, jobs, args)
    if args.stage == "presence":
        return run_presence(core, jobs, args)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for message in pool.map(references_job, jobs):
            print(
                f"references: {message} ({time.perf_counter() - start:.0f} s)",
                flush=True,
            )
    args.out.mkdir(parents=True, exist_ok=True)
    for member, config, _ in jobs:
        compiler = compiler_of(member, args.compiler_type)
        try:
            report = guard_model(core, member, config, compiler, args.work)
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
        path = args.out / f"{member}-{config}-{compiler}.json"
        path.write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        a, d = report["attribution"], report["doctored"]
        print(
            f"{member} {config} {compiler}: attribution gate "
            f"{report['attribution_and_doctored_passed']}; bound "
            f"{max(report['bound']['max_ratio_per_input']):.3g}; attribution max |c| "
            f"{a['max_abs_c']:.3f} max std {a['max_std']:.3f} ({a['quantizers']}); "
            f"doctored min c {d['min_c']:.3f}; profile "
            f"{report['profile']['present_on_dpu']}/{report['profile']['quantized_ops']}",
            flush=True,
        )
    return run_differential(core, jobs, args)


def run_differential(core: Any, jobs: list[tuple[str, str, str]], args: Any) -> int:
    status = EXIT_OK
    for member, config, _ in jobs:
        start = time.perf_counter()
        compiler = compiler_of(member, args.compiler_type)
        try:
            report = differential_stage(
                core, member, config, compiler, args.work, args.out
            )
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
        d, p = report["differential"], report["planted"]
        print(
            f"{member} {config} {compiler}: passed {report['passed']}; "
            f"differential ratio {d['min_ratio']:.3f} to {d['max_ratio']:.3f}, min cos "
            f"{d['min_cos']:.3f}, inert on the device at the guard's inputs "
            f"{guard.device_inert(d)}, inert {len(d['inert'])}; "
            f"planted ratio {p['ratio']:.3g}; red proof {report['red_proof']} "
            f"({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
        if not report["passed"]:
            status = EXIT_FAILED
    return status


if __name__ == "__main__":
    sys.exit(main())
