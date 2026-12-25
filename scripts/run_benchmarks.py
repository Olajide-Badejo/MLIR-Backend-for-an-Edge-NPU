#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The benchmark harness of spec Section 15: one result file per cell.

Ported in shape from v2's ``experiments/run_benchmarks.py`` at e1a94d3
(ADR 0040): a cell matrix computed rather than written out, cells run
serially, every cell through the result schema (``npu_bench.results``).
Nothing of v2's simulator is here; the numbers are the NPU's.

    python scripts/run_benchmarks.py prepare --work DIR [--members a,b]
        [--quantize HEADLINE.json | --nncf DIR | --level O0|O1|O2 [--without P,Q]]
    python scripts/run_benchmarks.py latency --work DIR --out DIR
        [--runs N] [--warmup N] [--warmup-ms MS] [--profile-runs N] [--cooldown-s S]
        [--session LABEL] [--order-seed N] [--members a,b]
        [--condition cold|warm --condition-detail TEXT] [--prediction ID]
    python scripts/run_benchmarks.py throughput --work DIR --out DIR
        [--in-flight 1,2,4] [--window-s S] [--windows N] [--members a,b]
    python scripts/run_benchmarks.py compile --work DIR --out DIR
        [--processes N] [--warm N] [--members a,b]

The cell matrix is suite member x optimisation level (``O0``, ``O1``,
``O2``, spec Section 13) x precision (what the member is: ``fp16``, or
``int8-qdq`` for the members with quantize and dequantize; ``int8-<config>``
for an INT8 build) x mode (``latency``, ``throughput``, ``compile``). Cells
are named ``<member>-<level>-<precision>-<mode>``.

``prepare`` compiles every member once with npu-compile's pins (offline,
the blob the device runs, ADR 0034), and once more with ``PERF_COUNT=YES``
for the per layer profile (a different blob, recorded as such), and saves
the seeded input. Its ``prepared.json`` names every blob by sha256, and
every later mode runs exactly those blobs.

``prepare --quantize`` builds each member with ``npu-quantize`` at the
configuration a JSON file names for it (``{"member": "<config>"}``, the P7
headline), precision ``int8-<config>``, and refuses a member whose D-0080
guard report (``experiments/p7/guard``) did not pass or names another blob
(ADR 0050). ``prepare --nncf DIR`` takes ``DIR/<member>/model.xml``, an NNCF
quantized IR, precision ``int8-nncf``, refused unless its
``experiments/p7/nncf`` report passed for the same blob.
``prepare --level O0|O1|O2`` builds every member at that level
(``npu_compile.levels``), with its compiler type at every level;
``--without`` switches -O2 pieces off for a leave one out ablation
(``quantize``, ``mixed_precision``, ``fold_hard_sigmoid``). A quantized
-O2 build is refused unless its guard report
(``experiments/p8/guard/<member>-<variant>-<compiler>.json``) passed for
the same blob (ADR 0050). Each variant goes in its own ``--work``
directory, and every cell names its variant in ``manifest.optimization``.

``latency``: per cell, a cooldown, the machine state (CPU load, thermal),
then one npu-run process: ``--warmup`` untimed runs and ``--runs`` back to
back timed runs; device time from the global timestamps, host latency, host
overhead. Then a second npu-run process on the profiling blob for the per
layer profile, whose own device time is kept apart from the cell's. The
order of cells is shuffled with ``--order-seed`` so that a position effect
cannot pass for a member effect.

``throughput``: K requests in flight through OpenVINO's asynchronous API
(ADR 0040), each member in a fresh process under a process timeout, every
wait under ``wait_for``.

``compile``: per member, ``--processes`` fresh processes, each compiling the
member's IR once cold (the first compile in the process, which loads the
compiler library) and ``--warm`` times warm, with npu-compile's pins plus
``NPU_BYPASS_UMD_CACHING=YES``; no ``CACHE_DIR``, so every compile compiles.
Each blob must equal the pinned blob.

Performance cells refuse to run on battery (spec Section 15). Every device
wait has a timeout; a timeout stops the run (exit 3) and nothing is done to
the device. Exit status: 0 done; 1 a failure; 2 no NPU, no tools, not on AC
power; 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import environment, predictions, results, stats  # noqa: E402
from npu_compile import pins  # noqa: E402
from npu_compile.device import (  # noqa: E402
    NPU_RUN_SETUP_TIMEOUT_MS,
    NPU_RUN_TIMEOUT_MS,
    PROCESS_TIMEOUT_S,
    DeviceTimeout,
)
from npu_frontend.verify import find_tool  # noqa: E402

PREPARED_SCHEMA = "npu-bench-prepared/1"
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3

#: Defaults of the latency cell. The variance study (ADR 0041) is what
#: decides how many runs a cell needs; these are its outcome.
DEFAULT_RUNS = 200
DEFAULT_WARMUP = 20
DEFAULT_PROFILE_RUNS = 30
DEFAULT_COOLDOWN_S = 2.0

#: OpenVINO's wait on one inference, in milliseconds.
OPENVINO_WAIT_MS = 10_000


class EnvironmentRefusal(RuntimeError):
    """The harness will not measure here (no NPU, no tools, battery)."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# prepare
# =============================================================================


def precision_of(npu_mlir: Path) -> str:
    """``int8-qdq`` if the imported module quantizes, else ``fp16``."""
    text = npu_mlir.read_text(encoding="utf-8")
    return "int8-qdq" if re.search(r"\bnpu\.quantize\b", text) else "fp16"


P7 = REPO / "experiments" / "p7"


def guarded(report_path: Path, blob_sha256: str) -> None:
    """Refuse a quantized blob whose guard report did not pass for it."""
    if not report_path.is_file():
        raise EnvironmentRefusal(f"no guard report {report_path.name}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["passed"]:
        raise EnvironmentRefusal(f"{report_path.name} did not pass")
    if report["blob"]["sha256"] != blob_sha256:
        raise EnvironmentRefusal(
            f"{report_path.name} checked blob {report['blob']['sha256'][:12]}, "
            f"not {blob_sha256[:12]}"
        )


def compile_nncf(core: Any, source: Path, out: Path, name: str) -> dict[str, Any]:
    """The `compile_onnx` record of an NNCF IR, copied in as `<name>.xml`."""
    import shutil

    from npu_compile.pipeline import compile_blob, environment

    xml, binary = out / f"{name}.xml", out / f"{name}.bin"
    shutil.copyfile(source, xml)
    shutil.copyfile(source.with_suffix(".bin"), binary)
    blob = compile_blob(core, xml, offline=True, repeats=0)
    (out / f"{name}.blob").write_bytes(blob.data)
    model = core.read_model(str(xml))
    return {
        "model": {"sha256": None},
        "interface": {
            "inputs": [i.get_any_name() for i in model.inputs],
            "outputs": [o.get_any_name() for o in model.outputs],
        },
        "ir": {"xml_sha256": sha256_file(xml), "bin_sha256": sha256_file(binary)},
        "blob": {
            "file": f"{name}.blob",
            "sha256": blob.sha256,
            "bytes": len(blob.data),
        },
        "environment": environment(core, pins.COMPILER_TYPE),
    }


P8 = REPO / "experiments" / "p8"


def prepare(
    work: Path,
    members: list[str] | None,
    quantize: Path | None = None,
    nncf: Path | None = None,
    compiler_type: str = "PLUGIN",
    level: str | None = None,
    without: list[str] | None = None,
) -> int:
    import openvino as ov
    from npu_compile import levels
    from npu_compile.pipeline import Quantization, compile_blob, compile_onnx
    from npu_frontend.mapping_cases import seeded_inputs
    from npu_suite import manifest as suite

    every = {m.name: m for m in suite.members(suite.load_manifest())}
    document = json.loads(quantize.read_text(encoding="utf-8")) if quantize else {}
    headline: dict[str, str] = {
        k: v for k, v in document.get("headline", document).items() if v
    }
    compilers: dict[str, str] = document.get("compiler_type", {})
    names = members or (list(headline) if quantize else list(every))
    core = ov.Core()
    work.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {}
    for name in names:
        start = time.perf_counter()
        member = every[name]
        model = suite.load_verified(member, suite.cache_root())
        out = work / name
        out.mkdir(parents=True, exist_ok=True)
        ctype = compilers.get(name, compiler_type) if quantize else compiler_type
        optimization = None
        if level is not None:
            ctype = levels.compiler_type(name)
            optimization = levels.optimization(name, level, without or ())
        if optimization is not None:
            compiled = compile_onnx(
                member.onnx_path(suite.cache_root()),
                out,
                name=name,
                mode="offline" if ctype == "PLUGIN" else "device",
                compiler_type=ctype,
                repeats=0,
                optimization=optimization,
            )
            if optimization.quantization is not None:
                guarded(
                    P8
                    / "guard"
                    / f"{name}-{levels.variant(level or 'O2', without or ())}-{ctype}.json",
                    compiled["blob"]["sha256"],
                )
        elif nncf is not None:
            compiled = compile_nncf(core, nncf / name / "model.xml", out, name)
            compiled["model"]["sha256"] = suite.sha256_file(
                member.onnx_path(suite.cache_root())
            )
            guarded(P7 / "nncf" / f"{name}-PLUGIN.json", compiled["blob"]["sha256"])
        else:
            config = headline.get(name) if quantize else None
            if quantize and config is None:
                raise EnvironmentRefusal(f"{quantize.name} names no config for {name}")
            compiled = compile_onnx(
                member.onnx_path(suite.cache_root()),
                out,
                name=name,
                mode="offline" if ctype == "PLUGIN" else "device",
                compiler_type=ctype,
                repeats=0,
                quantization=(
                    Quantization(P7 / "calibration" / f"{name}.json", config, True)
                    if config
                    else None
                ),
            )
            if config:
                guarded(
                    P7 / "guard" / f"{name}-{config}-{ctype}.json",
                    compiled["blob"]["sha256"],
                )
        profiling = compile_blob(
            core,
            out / f"{name}.xml",
            offline=ctype == "PLUGIN",
            compiler_type=ctype,
            repeats=0,
            extra_config={"PERF_COUNT": "YES"},
        )
        (out / f"{name}.profile.blob").write_bytes(profiling.data)
        inputs: dict[str, dict[str, str]] = {}
        for key, array in seeded_inputs(model).items():
            path = out / f"input_{len(inputs)}.npy"
            np.save(path, array)
            inputs[key] = {"file": path.name, "sha256": sha256_file(path)}
        if optimization is not None:
            precision = levels.precision(
                name,
                optimization,
                (out / f"{name}.npu.mlir").read_text(encoding="utf-8"),
            )
        elif nncf is not None:
            precision = "int8-nncf"
        elif quantize:
            precision = f"int8-{headline[name]}"
        else:
            precision = precision_of(out / f"{name}.npu.mlir")
        record[name] = {
            "group": member.group,
            "compiler_type": ctype,
            "opt_level": level or "O0",
            "optimization": (
                None
                if optimization is None
                else {
                    "variant": levels.variant(level or "O0", without or ()),
                    **optimization.record(),
                }
            ),
            "precision": precision,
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
            "compile_manifest": None if nncf is not None else f"{name}.manifest.json",
            "compile_environment": compiled["environment"],
        }
        print(
            f"{name}: {record[name]['precision']}, blob "
            f"{compiled['blob']['sha256'][:12]} ({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    sha, dirty = results.git_state()
    document = {
        "schema": PREPARED_SCHEMA,
        "git_sha": sha,
        "git_dirty": dirty,
        "content_hash": results.content_hash(),
        "pins": pins_record(compiler_type),
        "members": record,
    }
    (work / "prepared.json").write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return EXIT_OK


def pins_record(compiler_type: str | None = None) -> dict[str, Any]:
    compiler_type = compiler_type or pins.COMPILER_TYPE
    return {
        "compiler_type": compiler_type,
        "platform": pins.PLATFORM if compiler_type == "PLUGIN" else "the device",
        "inference_precision_hint": pins.INFERENCE_PRECISION,
        "performance_hint": pins.PERFORMANCE_HINT,
    }


def load_prepared(work: Path, members: list[str] | None) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        (work / "prepared.json").read_text(encoding="utf-8")
    )
    if document.get("schema") != PREPARED_SCHEMA:
        raise EnvironmentRefusal(f"{work / 'prepared.json'} is not {PREPARED_SCHEMA}")
    if members:
        unknown = [m for m in members if m not in document["members"]]
        if unknown:
            raise EnvironmentRefusal(f"not prepared: {unknown}")
        document["members"] = {m: document["members"][m] for m in members}
    for name, entry in document["members"].items():
        blob = work / name / entry["blob"]["file"]
        if sha256_file(blob) != entry["blob"]["sha256"]:
            raise EnvironmentRefusal(f"{blob} is not the prepared blob")
    return document


# =============================================================================
# The machine and the device.
# =============================================================================


def require_ac(state: dict[str, Any]) -> None:
    if not environment.on_ac(state):
        raise EnvironmentRefusal(
            "not on AC power: spec Section 15 requires AC for every performance "
            f"cell (power source: {state.get('power_source')}, "
            f"{state.get('power_source_null_reason', '')})"
        )


def openvino_core() -> Any:
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        raise EnvironmentRefusal(f"no NPU: OpenVINO sees {core.available_devices}")
    return core


def blob_record(work: Path, name: str, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "file": entry["blob"]["file"],
        "sha256": entry["blob"]["sha256"],
        "bytes": entry["blob"]["bytes"],
        "model_sha256": entry["model_sha256"],
        "xml_sha256": entry["ir"]["xml_sha256"],
        "bin_sha256": entry["ir"]["bin_sha256"],
        "inputs": entry["inputs"],
    }


def npu_run(
    blob: Path,
    inputs: dict[str, Path],
    out: Path,
    *,
    warmup: int,
    runs: int,
    profile: bool = False,
    idle_us: int = 0,
    warmup_ms: int = 0,
) -> dict[str, Any]:
    """One npu-run process; its JSON report. Every wait has a timeout."""
    out.mkdir(parents=True, exist_ok=True)
    report = out / "npu_run.json"
    command = [str(find_tool("npu-run")), str(blob)]
    for key, path in inputs.items():
        command += ["--input", f"{key}={path}"]
    command += [
        "--warmup", str(warmup), "--iterations", str(runs),
        "--timeout-ms", str(NPU_RUN_TIMEOUT_MS),
        "--setup-timeout-ms", str(NPU_RUN_SETUP_TIMEOUT_MS),
        "--json", str(report), "--quiet",
    ]  # fmt: skip
    if profile:
        command.append("--profile")
    if idle_us:
        command += ["--idle-us", str(idle_us)]
    if warmup_ms:
        command += ["--warmup-ms", str(warmup_ms)]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DeviceTimeout(
            f"npu-run did not exit within {PROCESS_TIMEOUT_S} s"
        ) from exc
    if completed.returncode in (3, 4):
        raise DeviceTimeout(
            f"npu-run exit {completed.returncode}: {completed.stderr.strip()}"
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"npu-run exit {completed.returncode}: {completed.stderr.strip()}"
        )
    parsed: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
    return parsed


def tool_record(name: str, report: dict[str, Any] | None = None) -> dict[str, Any]:
    path = find_tool(name)
    record: dict[str, Any] = {"name": path.name, "sha256": sha256_file(path)}
    if report is not None:
        manifest = report.get("manifest", {})
        record["git_sha"] = manifest.get("git_sha")
        record["git_dirty"] = manifest.get("git_dirty")
        driver = manifest.get("session", {}).get("driver", {})
        record["driver_umd_file_version"] = driver.get("umd_file_version")
        record["driver_api_version"] = driver.get("api_version")
    return record


# =============================================================================
# latency
# =============================================================================


#: The order statistics npu-run writes for a layer's busy times.
BUSY_SUMMARY_KEYS = ("n", "min", "p5", "p25", "median", "p75", "p95", "max", "mean")


def busy_summary(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """npu-run's summary of a layer's busy time, in microseconds.

    npu-run writes the order statistics of ``dpu_ns``, ``sw_ns`` and
    ``dma_ns`` over the profiled runs, not their samples, so this is its
    summary scaled, without a bootstrap interval (ADR 0045)."""
    if not summary:
        return None
    return {
        key: summary[key] if key == "n" else summary[key] * 1e-3
        for key in BUSY_SUMMARY_KEYS
        if key in summary
    }


def profile_layers(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Every profiled layer: its span (``duration_us``, the first task's
    start to the last compute task's end) with every sample, and its busy
    time on each engine (``dpu_us``, ``sw_us``, ``dma_us``, summed over its
    tasks), from npu-run's report. The busy times joined at P6 (ADR 0045);
    results from before then have the span only."""
    raw = (report.get("profile") or {}).get("layers", [])
    starts = [layer["last"]["start_ns"] for layer in raw if layer.get("last")]
    first = min(starts) if starts else 0
    layers = []
    for layer in raw:
        samples = layer.get("samples_duration_ns")
        last = layer.get("last") or {}
        layers.append(
            {
                "name": layer["name"],
                "layer_type": layer["layer_type"],
                "exec_type": layer["exec_type"],
                "duration_us": (
                    stats.summary(samples, scale=1e-3) if samples else None
                ),
                "samples_duration_ns": samples,
                "dpu_us": busy_summary(layer.get("dpu_ns")),
                "sw_us": busy_summary(layer.get("sw_ns")),
                "dma_us": busy_summary(layer.get("dma_ns")),
                "start_us_last_run": (
                    (last["start_ns"] - first) * 1e-3 if "start_ns" in last else None
                ),
            }
        )
    return layers


def latency_cell(
    work: Path,
    name: str,
    entry: dict[str, Any],
    npu: dict[str, Any],
    *,
    runs: int,
    warmup: int,
    warmup_ms: int,
    profile_runs: int,
    cooldown_s: float,
    session: str | None,
    position: int | None,
    scratch: Path,
    condition: dict[str, str] | None = None,
) -> dict[str, Any]:
    time.sleep(cooldown_s)
    state = environment.snapshot(cpu_interval_s=1.0)
    require_ac(state)
    base = work / name
    feeds = {key: base / v["file"] for key, v in entry["inputs"].items()}
    report = npu_run(
        base / entry["blob"]["file"], feeds, scratch / name / "timed",
        warmup=warmup, runs=runs, warmup_ms=warmup_ms,
    )  # fmt: skip
    timing = report["timing"]
    metrics: dict[str, Any] = {
        "warmup": warmup,
        "warmup_ms": warmup_ms,
        "warmup_done": {
            "runs": timing["warmup_runs"],
            "elapsed_ms": timing["warmup_elapsed_ms"],
        },
        "runs": runs,
        "host_us": stats.summary(timing["samples_host_ns"], scale=1e-3),
        "samples_host_ns": timing["samples_host_ns"],
        "samples_device_ns": timing["samples_device_ns"],
        "host_latency_what": timing["host_latency_what"],
        "output_sha256": [o["sha256"] for o in report["outputs"]],
    }
    if timing["samples_device_ns"]:
        device = np.asarray(timing["samples_device_ns"], dtype=np.float64)
        host = np.asarray(timing["samples_host_ns"], dtype=np.float64)
        metrics["device_us"] = stats.summary(device, scale=1e-3)
        metrics["host_overhead_us"] = stats.summary(host - device, scale=1e-3)
        metrics["device_time_source"] = timing["device_time_source"]
    else:
        metrics.update(results.null("device_us"))
        metrics.update(results.null("host_overhead_us"))
        metrics["device_time_source"] = timing.get("device_time_note", "none")
    if profile_runs > 0:
        profiled = npu_run(
            base / entry["profiling_blob"]["file"], feeds, scratch / name / "profiled",
            warmup=warmup, runs=profile_runs, profile=True, warmup_ms=warmup_ms,
        )  # fmt: skip
        layer_profile = profiled.get("profile") or {}
        metrics["profile"] = {
            "blob_sha256": entry["profiling_blob"]["sha256"],
            "blob_equals_pinned": entry["profiling_blob"]["equals_pinned_blob"],
            "compile_config": entry["profiling_blob"]["config"],
            "runs": profile_runs,
            "warmup": warmup,
            "warmup_ms": warmup_ms,
            "source": layer_profile.get("source"),
            "device_us_while_profiling": (
                stats.summary(profiled["timing"]["samples_device_ns"], scale=1e-3)
                if profiled["timing"]["samples_device_ns"]
                else None
            ),
            "samples_device_ns_while_profiling": profiled["timing"][
                "samples_device_ns"
            ],
            "samples_idle_ns": profiled["timing"].get("samples_idle_ns"),
            # npu-run lines up each run's layers by name (D-0086); an
            # npu-run from before that fix built them by position.
            "layers_aligned_by": layer_profile.get("aligned_by", "position"),
            "runs_reordered": layer_profile.get("runs_reordered"),
            "alignment_error": layer_profile.get("alignment_error"),
            "layers": profile_layers(profiled),
        }
    else:
        metrics.update(results.null("profile"))
    return {
        "schema": results.SCHEMA,
        "schema_version": results.SCHEMA_VERSION,
        "kind": "latency",
        "cell": results.cell(
            name,
            entry["group"],
            entry["precision"],
            "latency",
            entry.get("opt_level", "O0"),
        ),
        "content_hash": results.content_hash(),
        "manifest": results.manifest(
            npu=npu,
            state=state,
            tools={"npu-run": tool_record("npu-run", report)},
            blob=blob_record(work, name, entry),
            pins=pins_record(entry.get("compiler_type")),
            session=session,
            run_order_position=position,
            cooldown_s=cooldown_s,
            condition=condition,
            optimization=entry.get("optimization"),
        ),
        "metrics": metrics,
        "energy": results.energy_block(),
        "prediction_id": None,
        "prediction_sha": None,
    }


def prediction_pair(identifier: str | None) -> tuple[str | None, str | None]:
    """The prediction a run answers and the commit that added it; refuses a
    prediction that is not committed, so a measurement can never precede
    the prediction it names (law 4, test_predictions.py)."""
    if not identifier:
        return None, None
    landed = predictions.landing_sha(identifier)
    if landed is None:
        raise EnvironmentRefusal(f"the prediction {identifier} is not committed")
    return identifier, landed


def latency(args: argparse.Namespace) -> int:
    prepared = load_prepared(args.work, args.members)
    prediction_id, prediction_sha = prediction_pair(args.prediction)
    require_ac(environment.snapshot(cpu_interval_s=0.2))
    core = openvino_core()
    npu = results.npu_environment(core)
    del core
    names = list(prepared["members"])
    condition = (
        {"label": args.condition, "detail": args.condition_detail or ""}
        if args.condition
        else None
    )
    if args.order_seed is not None:
        random.Random(args.order_seed).shuffle(names)
    with tempfile.TemporaryDirectory(prefix="npu-bench-") as temporary:
        for position, name in enumerate(names):
            cell = latency_cell(
                args.work, name, prepared["members"][name], npu,
                runs=args.runs, warmup=args.warmup, warmup_ms=args.warmup_ms,
                profile_runs=args.profile_runs,
                cooldown_s=args.cooldown_s, session=args.session, position=position,
                scratch=Path(temporary), condition=condition,
            )  # fmt: skip
            cell["prediction_id"], cell["prediction_sha"] = (
                prediction_id,
                prediction_sha,
            )
            results.write_result(cell, args.out)
            device = cell["metrics"]["device_us"]
            print(
                f"{name}: device median {device['median']:.1f} us "
                f"(IQR {device['iqr']:.2f}), host median "
                f"{cell['metrics']['host_us']['median']:.1f} us",
                flush=True,
            )
    return EXIT_OK


# =============================================================================
# throughput
# =============================================================================


def complete_one(pending: deque[Any]) -> None:
    """Wait for the oldest request in flight and submit it again."""
    request = pending.popleft()
    if not request.wait_for(OPENVINO_WAIT_MS):
        raise DeviceTimeout(f"an inference did not finish within {OPENVINO_WAIT_MS} ms")
    request.start_async()
    pending.append(request)


def throughput_member(args: argparse.Namespace) -> int:
    """One member's throughput, in this (fresh) process."""
    import openvino as ov

    core = openvino_core()
    blob = args.blob.read_bytes()
    feed = [np.load(p) for p in args.inputs]
    compiled = core.import_model(io.BytesIO(blob), "NPU")
    try:
        optimal: int | None = int(
            compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
        )
    except Exception:  # noqa: BLE001 - recorded as null with its reason
        optimal = None
    record: dict[str, Any] = {"optimal_number_of_infer_requests": optimal, "rates": []}
    for k in args.in_flight:
        requests = []
        for _ in range(k):
            request = compiled.create_infer_request()
            for index, array in enumerate(feed):
                request.set_input_tensor(index, ov.Tensor(np.ascontiguousarray(array)))
            requests.append(request)
        pending: deque[Any] = deque()
        for request in requests:
            request.start_async()
            pending.append(request)

        warm_until = time.perf_counter() + args.window_s
        while time.perf_counter() < warm_until:
            complete_one(pending)
        rates = []
        for _ in range(args.windows):
            start = time.perf_counter()
            done = 0
            while time.perf_counter() - start < args.window_s:
                complete_one(pending)
                done += 1
            rates.append(done / (time.perf_counter() - start))
        while pending:
            if not pending.popleft().wait_for(OPENVINO_WAIT_MS):
                raise DeviceTimeout("an inference did not finish while draining")
        record["rates"].append({"in_flight": k, "samples": rates})
        del requests
    args.json.write_text(json.dumps(record), encoding="utf-8")
    return EXIT_OK


def throughput(args: argparse.Namespace) -> int:
    prepared = load_prepared(args.work, args.members)
    require_ac(environment.snapshot(cpu_interval_s=0.2))
    npu = results.npu_environment(openvino_core())
    budget = PROCESS_TIMEOUT_S + len(args.in_flight) * (args.windows + 2) * (
        args.window_s + 10
    )
    with tempfile.TemporaryDirectory(prefix="npu-bench-") as temporary:
        for position, (name, entry) in enumerate(prepared["members"].items()):
            time.sleep(args.cooldown_s)
            state = environment.snapshot(cpu_interval_s=1.0)
            require_ac(state)
            base = args.work / name
            out = Path(temporary) / f"{name}.json"
            ordered = [
                base / entry["inputs"][key]["file"]
                for key in entry["interface"]["inputs"]
            ]
            command = [
                sys.executable, str(Path(__file__).resolve()), "_throughput-member",
                "--blob", str(base / entry["blob"]["file"]),
                "--in-flight", ",".join(str(k) for k in args.in_flight),
                "--window-s", str(args.window_s), "--windows", str(args.windows),
                "--json", str(out), "--inputs", *[str(p) for p in ordered],
            ]  # fmt: skip
            try:
                completed = subprocess.run(
                    command, capture_output=True, text=True, timeout=budget, check=False
                )
            except subprocess.TimeoutExpired as exc:
                raise DeviceTimeout(
                    f"{name}: the throughput process did not exit in {budget} s"
                ) from exc
            if completed.returncode == EXIT_TIMEOUT:
                raise DeviceTimeout(f"{name}: {completed.stderr.strip()}")
            if completed.returncode != 0:
                raise RuntimeError(f"{name}: throughput failed:\n{completed.stderr}")
            measured = json.loads(out.read_text(encoding="utf-8"))
            metrics: dict[str, Any] = {
                "route": (
                    "OpenVINO 2026.5.1 asynchronous API: import_model of the pinned "
                    "blob, K infer requests kept in flight, the oldest waited on "
                    f"(wait_for {OPENVINO_WAIT_MS} ms) and resubmitted (ADR 0040)"
                ),
                "in_flight": list(args.in_flight),
                "window_s": args.window_s,
                "windows": args.windows,
                "inferences_per_s": [
                    {"in_flight": r["in_flight"], "rate": stats.summary(r["samples"]),
                     "samples": r["samples"]}
                    for r in measured["rates"]
                ],  # fmt: skip
            }
            if measured["optimal_number_of_infer_requests"] is None:
                metrics.update(results.null("optimal_number_of_infer_requests"))
            else:
                metrics["optimal_number_of_infer_requests"] = measured[
                    "optimal_number_of_infer_requests"
                ]
            cell = {
                "schema": results.SCHEMA,
                "schema_version": results.SCHEMA_VERSION,
                "kind": "throughput",
                "cell": results.cell(
                    name,
                    entry["group"],
                    entry["precision"],
                    "throughput",
                    entry.get("opt_level", "O0"),
                ),
                "content_hash": results.content_hash(),
                "manifest": results.manifest(
                    npu=npu, state=state, tools={}, blob=blob_record(args.work, name, entry),
                    pins=pins_record(entry.get("compiler_type")), run_order_position=position, cooldown_s=args.cooldown_s,
                    optimization=entry.get("optimization"),
                ),  # fmt: skip
                "metrics": metrics,
                "energy": results.energy_block(),
                "prediction_id": None,
                "prediction_sha": None,
            }
            results.write_result(cell, args.out)
            print(
                f"{name}: "
                + ", ".join(
                    f"K={r['in_flight']} {r['rate']['median']:.0f}/s"
                    for r in metrics["inferences_per_s"]
                ),
                flush=True,
            )
    return EXIT_OK


# =============================================================================
# compile
# =============================================================================

#: The compile time cells' extra property: the driver's cache bypassed. The
#: pinned PLUGIN compiler does not use it (ADR 0034); it is set so that
#: "cold" holds whatever compiler a later phase pins, and each blob is
#: checked against the pinned one.
COMPILE_EXTRA = {"NPU_BYPASS_UMD_CACHING": "YES"}


def compile_process(args: argparse.Namespace) -> int:
    import openvino as ov
    from npu_compile.pipeline import compile_blob

    core = ov.Core()
    blob = compile_blob(
        core,
        args.xml,
        offline=args.compiler_type == "PLUGIN",
        compiler_type=args.compiler_type,
        repeats=args.warm,
        extra_config=dict(COMPILE_EXTRA),
    )
    record = {
        "cold_ms": blob.cold_ms,
        "warm_ms": blob.warm_ms,
        "sha256": blob.sha256,
        "deterministic": blob.deterministic,
        "config": blob.config,
        "cache_dir": str(core.get_property("NPU", "CACHE_DIR")),
    }
    args.json.write_text(json.dumps(record), encoding="utf-8")
    return EXIT_OK


def compile_cells(args: argparse.Namespace) -> int:
    prepared = load_prepared(args.work, args.members)
    npu = results.npu_environment(openvino_core())
    with tempfile.TemporaryDirectory(prefix="npu-bench-") as temporary:
        for position, (name, entry) in enumerate(prepared["members"].items()):
            state = environment.snapshot(cpu_interval_s=1.0)
            cold, warm, hashes, configs, cache_dirs = [], [], [], [], []
            for index in range(args.processes):
                out = Path(temporary) / f"{name}-{index}.json"
                command = [
                    sys.executable, str(Path(__file__).resolve()), "_compile-process",
                    "--xml", str(args.work / name / f"{name}.xml"),
                    "--warm", str(args.warm), "--json", str(out),
                    "--compiler-type", entry.get("compiler_type", "PLUGIN"),
                ]  # fmt: skip
                completed = subprocess.run(
                    command, capture_output=True, text=True,
                    timeout=PROCESS_TIMEOUT_S * 4, check=False,
                )  # fmt: skip
                if completed.returncode != 0:
                    raise RuntimeError(f"{name}: compile failed:\n{completed.stderr}")
                measured = json.loads(out.read_text(encoding="utf-8"))
                cold.append(measured["cold_ms"])
                warm += measured["warm_ms"]
                hashes.append(measured["sha256"])
                configs.append(measured["config"])
                cache_dirs.append(measured["cache_dir"])
            metrics = {
                "processes": args.processes,
                "warm_per_process": args.warm,
                "cold_ms": stats.summary(cold),
                "warm_ms": stats.summary(warm),
                "samples_cold_ms": cold,
                "samples_warm_ms": warm,
                "cache_state": {
                    "compile_config": configs[0],
                    "openvino_cache_dir": cache_dirs[0] or "",
                    "openvino_model_cache": (
                        "off: no CACHE_DIR is set, so OpenVINO caches no compiled model"
                    ),
                    "driver_cache": (
                        "bypassed: NPU_BYPASS_UMD_CACHING=YES. The pinned PLUGIN "
                        "compiler runs in process and does not use the driver's "
                        "cache in any case (ADR 0034)"
                        if entry.get("compiler_type", "PLUGIN") == "PLUGIN"
                        else "bypassed: NPU_BYPASS_UMD_CACHING=YES. The DRIVER "
                        "compiler runs in the driver, which would otherwise "
                        "return a cached blob (ADR 0054)"
                    ),
                    "cold_means": (
                        "the first compile in a fresh process, which includes "
                        "loading the compiler library"
                    ),
                    "warm_means": "a later compile of the same IR in the same process",
                },
                "blob_equals_pinned": all(h == entry["blob"]["sha256"] for h in hashes),
            }
            cell = {
                "schema": results.SCHEMA,
                "schema_version": results.SCHEMA_VERSION,
                "kind": "compile",
                "cell": results.cell(
                    name,
                    entry["group"],
                    entry["precision"],
                    "compile",
                    entry.get("opt_level", "O0"),
                ),
                "content_hash": results.content_hash(),
                "manifest": results.manifest(
                    npu=npu, state=state, tools={}, blob=blob_record(args.work, name, entry),
                    pins=pins_record(entry.get("compiler_type")), run_order_position=position,
                    optimization=entry.get("optimization"),
                ),  # fmt: skip
                "metrics": metrics,
                "energy": results.energy_block(),
                "prediction_id": None,
                "prediction_sha": None,
            }
            results.write_result(cell, args.out)
            print(
                f"{name}: cold median {metrics['cold_ms']['median']:.0f} ms, warm "
                f"median {metrics['warm_ms']['median']:.0f} ms, blob equals pinned "
                f"{metrics['blob_equals_pinned']}",
                flush=True,
            )
            if not metrics["blob_equals_pinned"]:
                return EXIT_FAILED
    return EXIT_OK


# =============================================================================
# The command line.
# =============================================================================


def csv(text: str) -> list[str]:
    return [part for part in text.split(",") if part]


def ints(text: str) -> list[int]:
    return [int(part) for part in csv(text)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    def common(p: argparse.ArgumentParser, out: bool = True) -> None:
        p.add_argument("--work", type=Path, required=True, help="prepare's directory")
        p.add_argument("--members", type=csv, help="a comma separated subset")
        if out:
            p.add_argument("--out", type=Path, default=results.RESULTS_DIR)

    p = sub.add_parser("prepare", help="compile every member once")
    common(p, out=False)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--quantize", type=Path, help="member -> INT8 config JSON")
    variant.add_argument("--nncf", type=Path, help="DIR/<member>/model.xml")
    variant.add_argument(
        "--level",
        choices=("O0", "O1", "O2"),
        help="build at this level with the member's compiler type (P8)",
    )
    p.add_argument(
        "--without",
        type=csv,
        default=[],
        help="-O2 pieces to switch off: quantize, mixed_precision, fold_hard_sigmoid",
    )
    p.add_argument(
        "--compiler-type",
        choices=("PLUGIN", "DRIVER"),
        default="PLUGIN",
        help="for every member, unless the --quantize file or the level names one",
    )
    p = sub.add_parser("latency", help="device time and host latency per member")
    common(p)
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--warmup-ms", type=int, default=0)
    p.add_argument("--profile-runs", type=int, default=DEFAULT_PROFILE_RUNS)
    p.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S)
    p.add_argument("--session", help="a label recorded in every manifest")
    p.add_argument("--order-seed", type=int, help="shuffle the cell order")
    p.add_argument(
        "--condition",
        choices=results.CONDITIONS,
        help="the laptop's condition before the session, recorded in every manifest",
    )
    p.add_argument("--condition-detail", help="what made the condition, recorded")
    p.add_argument("--prediction", help="the committed prediction these cells answer")
    p = sub.add_parser("throughput", help="K requests in flight")
    common(p)
    p.add_argument("--in-flight", type=ints, default=[1, 2, 4])
    p.add_argument("--window-s", type=float, default=1.0)
    p.add_argument("--windows", type=int, default=10)
    p.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S)
    p = sub.add_parser("compile", help="compile time, cold and warm")
    common(p)
    p.add_argument("--processes", type=int, default=5)
    p.add_argument("--warm", type=int, default=4)
    p = sub.add_parser("_throughput-member")
    p.add_argument("--blob", type=Path, required=True)
    p.add_argument("--inputs", type=Path, nargs="*", default=[])
    p.add_argument("--in-flight", type=ints, required=True)
    p.add_argument("--window-s", type=float, required=True)
    p.add_argument("--windows", type=int, required=True)
    p.add_argument("--json", type=Path, required=True)
    p = sub.add_parser("_compile-process")
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--warm", type=int, required=True)
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--compiler-type", choices=("PLUGIN", "DRIVER"), default="PLUGIN")
    args = parser.parse_args(argv)

    handlers = {
        "prepare": lambda a: prepare(
            a.work, a.members, a.quantize, a.nncf, a.compiler_type, a.level, a.without
        ),
        "latency": latency,
        "throughput": throughput,
        "compile": compile_cells,
        "_throughput-member": throughput_member,
        "_compile-process": compile_process,
    }
    try:
        return int(handlers[args.mode](args))
    except EnvironmentRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    except DeviceTimeout as exc:
        print(
            f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
            file=sys.stderr,
        )
        return EXIT_TIMEOUT


if __name__ == "__main__":
    sys.exit(main())
