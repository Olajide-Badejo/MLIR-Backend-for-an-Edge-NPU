#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P4: models compiled by npu-compile, run on the NPU, checked twice.

Two sets of members:

- **part A** (the default): the four P1 reference shapes, then ``lenet``,
  ``conv_bn_relu_stack`` and ``mb_conv_c64_h56_k3_f32``, with two
  measurements for ADRs 0033 and 0034 (the same model lowered with
  ``compute-precision=f32`` and compiled for the NPU; the f16 IR compiled
  with the DRIVER compiler). Writes ``experiments/p4/part-a.json``.
- **the suite** (``--suite``): every member of ``models/suite.json``, the 38
  of P3. Writes ``experiments/p4/suite_o0.json`` and, from what the run did,
  the law 2 evidence of the lowering, serialization, compiler and execution
  layers (``experiments/reachability``).

For each member:

1. ``python -m npu_compile --mode both`` in a fresh process, so the first
   compile is cold; its manifest says whether the offline blob equals the
   on-device one, and the cache state (no ``CACHE_DIR``: every PLUGIN
   compile compiles).
2. The blob through **npu-run** and through **OpenVINO** (``import_model``
   of the same bytes). The two must agree **bitwise** (ADR 0021).
3. The NPU's output against the **reference interpreter** (ADR 0029) and
   **onnxruntime**, under the **derived FP16 tolerance** (ADR 0037): the
   reference interpreter's error scale for the NPU's arithmetic
   (``tolerances.NPU_O0``: f16 values, f32 contraction sums (ADR 0036), the
   NPU's measured kernels, the INT8-aware quantizer bound). Against
   onnxruntime, whose own evaluation is inexact too, the bound is that of
   the two evaluations together (``tolerances.combined``).
4. For a trained model, top-1 agreement with onnxruntime f32 over
   ``TOP1_SEEDS`` seeded inputs: a sanity signal, not an accuracy claim.

Every device wait has a timeout (``npu_compile.device``). A timeout stops the
run and is reported; nothing is done to the device.

    python scripts/npu_agreement.py [--suite] [--members a,b] [--json PATH]
        [--work DIR] [--inject flip|offset]

Exit status: 0 every check passed; 1 a check failed; 2 no NPU or no tools;
3 the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import onnx  # noqa: E402
from npu_compile import pins  # noqa: E402
from npu_compile.device import (  # noqa: E402
    PROCESS_TIMEOUT_S,
    DeviceTimeout,
    bitwise_equal,
    run_npu_run,
    run_openvino,
)
from npu_compile.pipeline import build_ir, compile_blob  # noqa: E402
from npu_compile.references import REFERENCES  # noqa: E402
from npu_compile.references import inputs as reference_inputs  # noqa: E402
from npu_frontend import import_model, refexec, tolerances  # noqa: E402
from npu_frontend.agreement import run_onnxruntime  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import find_tool  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-agreement/2"
PART_A = (
    "conv",
    "matmul",
    "eltwise",
    "cnn",
    "lenet",
    "conv_bn_relu_stack",
    "mb_conv_c64_h56_k3_f32",
)
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3

#: Timed npu-run runs per member, after one warmup. Enough for a median that
#: says where a model sits; the variance study is P5's.
ITERATIONS = 20

#: Seeded inputs per trained model for the top-1 sanity signal.
TOP1_SEEDS = 16
SEED = 20261223

EVIDENCE_SCHEMA = "npu-reachability-evidence/1"
EVIDENCE_DIR = REPO / "experiments" / "reachability"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def suite_members() -> dict[str, suite.Member]:
    return {m.name: m for m in suite.members(suite.load_manifest())}


def load_member(
    name: str, work: Path
) -> tuple[onnx.ModelProto, Path, dict[str, np.ndarray], str]:
    """The model, its file, its seeded input and its group."""
    if name in REFERENCES:
        model = REFERENCES[name]()
        path = work / f"{name}.onnx"
        path.write_bytes(model.SerializeToString())
        return model, path, reference_inputs(name), "reference"
    member = suite_members()[name]
    model = suite.load_verified(member, suite.cache_root())
    return (
        model,
        member.onnx_path(suite.cache_root()),
        seeded_inputs(model),
        member.group,
    )


def npu_compile(path: Path, out: Path, name: str) -> dict[str, Any]:
    """npu-compile in a fresh process, so its first compile is cold.

    It runs in `python/`, so both paths go to it absolute (D-0101).
    """
    path, out = path.resolve(), out.resolve()
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "npu_compile",
            str(path),
            "--out-dir",
            str(out),
            "--name",
            name,
            "--mode",
            "both",
        ],
        cwd=REPO / "python",
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT_S * 4,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"npu-compile failed for {name}:\n{completed.stderr}")
    manifest: dict[str, Any] = json.loads(
        (out / f"{name}.manifest.json").read_text(encoding="utf-8")
    )
    return manifest


def agreement(
    actual: np.ndarray,
    reference: np.ndarray,
    sigma: np.ndarray,
    discrete: np.ndarray | None,
) -> dict[str, Any]:
    measured = tolerances.compare(actual, reference, sigma, discrete)
    return {
        key: (bool(v) if isinstance(v, bool | np.bool_) else float(v))
        for key, v in measured.items()
    }


def top1(
    core: Any, model: onnx.ModelProto, blob: bytes, names: list[str]
) -> dict[str, Any]:
    """Top-1 of the NPU's output against onnxruntime f32's, over seeded
    inputs (the blob through OpenVINO, which agrees bitwise with npu-run)."""
    agree = 0
    margins = []
    for index in range(TOP1_SEEDS):
        inputs = seeded_inputs(model, SEED + index)
        npu = run_openvino(core, blob, [inputs[n] for n in names])[0].reshape(-1)
        ort = next(iter(run_onnxruntime(model, inputs).values())).reshape(-1)
        agree += int(np.argmax(npu) == np.argmax(ort))
        ordered = np.sort(ort.astype(np.float64))
        margins.append(float(ordered[-1] - ordered[-2]))
    return {
        "inputs": TOP1_SEEDS,
        "seeds": f"{SEED} to {SEED + TOP1_SEEDS - 1} "
        "(npu_frontend.mapping_cases.seeded_inputs)",
        "agree": agree,
        "rate": agree / TOP1_SEEDS,
        "onnxruntime_top1_margin_min": min(margins),
        "onnxruntime_top1_margin_median": float(np.median(margins)),
    }


def run_member(
    name: str,
    core: Any,
    work: Path,
    *,
    inject: str | None = None,
    adr_measurements: bool = True,
) -> dict[str, Any]:
    out = work / name
    out.mkdir(parents=True, exist_ok=True)
    model, path, inputs, group = load_member(name, work)
    imported = import_model(model)
    op_counts = imported.op_counts()
    manifest = npu_compile(path, out, name)
    # npu-compile runs every stage or fails naming the one that failed: the
    # lowering, the serialization (read by OpenVINO's read_model inside the
    # compile) and the compiler, offline for 5010 and on the device.
    stages = {
        "lowered": (out / f"{name}.ovir.mlir").is_file(),
        "serialized_and_read": (out / f"{name}.xml").is_file(),
        "compiled": {"offline", "device"} <= set(manifest["compiles"]),
    }
    blob_path = out / f"{name}.blob"
    blob = blob_path.read_bytes()

    feed_paths = {}
    for key, array in inputs.items():
        feed_paths[key] = out / f"input_{key}.npy"
        np.save(feed_paths[key], array)
    npu_outputs, npu_report = run_npu_run(
        blob_path, feed_paths, out / "npu_run", iterations=ITERATIONS
    )
    feed = [inputs[n] for n in imported.argument_names]
    ov_outputs = run_openvino(core, blob, feed)
    if inject == "flip":
        # One byte of npu-run's first output changed: the bitwise check fails.
        raw = bytearray(npu_outputs[0].tobytes())
        raw[0] ^= 0x01
        npu_outputs[0] = np.frombuffer(bytes(raw), npu_outputs[0].dtype).reshape(
            npu_outputs[0].shape
        )
    elif inject == "offset":
        # The NPU's first output moved by 1 everywhere: the tolerance fails.
        ov_outputs[0] = ov_outputs[0] + np.asarray(1.0, ov_outputs[0].dtype)
    bitwise = bitwise_equal(npu_outputs, ov_outputs)
    per_run = npu_report.get("output_hashes_per_run", [])
    distinct_runs = {tuple(run) for run in per_run}

    function = read_function(imported.generic)
    start = time.perf_counter()
    on_npu = refexec.execute(function, feed, arithmetic=tolerances.NPU_O0)
    by_onnxruntime = refexec.execute(function, feed)
    reference_s = time.perf_counter() - start
    ort = run_onnxruntime(model, inputs)
    outputs = []
    for index, result_name in enumerate(imported.result_names):
        npu = ov_outputs[index].astype(np.float64)
        bounded = on_npu[index]
        outputs.append(
            {
                "name": result_name,
                "shape": list(npu.shape),
                "vs_reference_interpreter": agreement(
                    npu, bounded.value, bounded.error, bounded.discrete
                ),
                "vs_onnxruntime": agreement(
                    npu,
                    ort[result_name].astype(np.float64),
                    tolerances.combined(bounded.error, by_onnxruntime[index].error),
                    bounded.discrete,
                ),
                "onnxruntime_vs_reference_ratio": agreement(
                    ort[result_name], bounded.value, by_onnxruntime[index].error, None
                )["ratio"],
            }
        )

    result: dict[str, Any] = {
        "name": name,
        "group": group,
        "model_sha256": manifest["model"]["sha256"],
        "npu_ops": op_counts,
        "manifest": manifest,
        "npu_run": {
            "warmup": 1,
            "timed_runs": len(per_run),
            "device_us_median": npu_report.get("timing", {})
            .get("device_us", {})
            .get("median"),
            "host_latency_us_median": npu_report.get("timing", {})
            .get("host_latency_us", {})
            .get("median"),
            "distinct_output_hash_sets": len(distinct_runs),
        },
        "outputs": outputs,
        "reference_interpreter_s": round(reference_s, 1),
    }
    if group == "trained":
        result["top1"] = top1(core, model, blob, list(imported.argument_names))
    if adr_measurements:
        result.update(
            adr_records(name, model, inputs, out, core, manifest, ov_outputs, on_npu)
        )

    checks = {
        **stages,
        "npu_run_equals_openvino_bitwise": bitwise,
        "npu_run_deterministic": len(per_run) > 0 and len(distinct_runs) == 1,
        "within_tolerance_vs_reference": all(
            o["vs_reference_interpreter"]["passed"] for o in outputs
        ),
        "within_tolerance_vs_onnxruntime": all(
            o["vs_onnxruntime"]["passed"] for o in outputs
        ),
        "offline_equals_device": bool(manifest["offline_equals_device"]),
        "compile_deterministic": all(
            c["deterministic"] for c in manifest["compiles"].values()
        ),
    }
    result["checks"] = checks
    result["passed"] = all(checks.values())
    return result


def adr_records(
    name: str,
    model: onnx.ModelProto,
    inputs: dict[str, np.ndarray],
    out: Path,
    core: Any,
    manifest: dict[str, Any],
    ov_outputs: list[np.ndarray],
    bounded: list[refexec.Bounded],
) -> dict[str, Any]:
    """Part A's two measurements for ADRs 0033 and 0034."""
    feed = list(inputs.values())
    # ADR 0033: the same model lowered at f32, compiled for the NPU.
    ir32 = build_ir(model, out / "f32", name, compute_precision="f32")
    blob32 = compile_blob(core, ir32.xml, offline=True, repeats=0)
    out32 = run_openvino(core, blob32.data, feed)
    f32_ir = {
        "xml_sha256": sha256(ir32.xml.read_bytes()),
        "blob_sha256": blob32.sha256,
        "blob_equals_f16_ir_blob": blob32.sha256 == manifest["blob"]["sha256"],
        "outputs_bitwise_equal_to_f16_ir": bitwise_equal(out32, ov_outputs),
        "max_abs_difference_from_f16_ir": max(
            float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            for a, b in zip(out32, ov_outputs, strict=True)
        ),
        "vs_reference_interpreter": [
            agreement(a.astype(np.float64), b.value, b.error, b.discrete)
            for a, b in zip(out32, bounded, strict=True)
        ],
    }
    # ADR 0034: the f16 IR through the driver's compiler, on the device,
    # with its own cache bypassed (a real compile) and as it comes (cached).
    plugin_blob = manifest["blob"]["sha256"]
    driver_record: dict[str, Any] = {}
    for label, extra in (
        ("bypass_cache", {"NPU_BYPASS_UMD_CACHING": "YES"}),
        ("default", {}),
    ):
        driver = compile_blob(
            core,
            out / f"{name}.xml",
            offline=False,
            compiler_type="DRIVER",
            repeats=1,
            extra_config=extra,
        )
        driver_outputs = run_openvino(core, driver.data, feed)
        driver_record[label] = {
            "blob_sha256": driver.sha256,
            "blob_bytes": len(driver.data),
            "cold_ms": driver.cold_ms,
            "warm_ms": driver.warm_ms,
            "deterministic": driver.deterministic,
            "blob_equals_plugin_blob": driver.sha256 == plugin_blob,
            "outputs_bitwise_equal_to_plugin": bitwise_equal(
                driver_outputs, ov_outputs
            ),
        }
    return {"f32_ir_on_npu": f32_ir, "driver_compiler": driver_record}


# =============================================================================
# Law 2: the evidence of the four P4 layers, from what the suite run did.
# =============================================================================

#: Per layer: the check that shows it (empty: the member passed every check)
#: and the text of each op's evidence line.
EVIDENCE: dict[str, tuple[str, str]] = {
    "lowering": ("lowered", "lowered to ovir by npu-opt --npu-o0 (npu-compile) in"),
    "serialization": (
        "serialized_and_read",
        "serialized to OpenVINO IR by npu-translate and read by OpenVINO's "
        "read_model (npu-compile) in",
    ),
    "compiler": (
        "compiled",
        "compiled for NPU 5010 by the pinned PLUGIN compiler, offline and on "
        "the device (npu-compile) in",
    ),
    "execution": (
        "",
        "executed on the NPU by npu-run, bitwise equal to OpenVINO and within "
        "the derived FP16 tolerance of both references "
        "(scripts/npu_agreement.py --suite) in",
    ),
}


def write_evidence(results: list[dict[str, Any]], sha: str, dirty: bool) -> None:
    for layer, (stage, text) in EVIDENCE.items():
        reached: dict[str, list[str]] = {}
        for result in results:
            done = result["passed"] if not stage else result["checks"][stage]
            if not done:
                continue
            for op in result["npu_ops"]:
                reached.setdefault(op, []).append(result["name"])
        document = {
            "schema": EVIDENCE_SCHEMA,
            "layer": layer,
            "written_by": "scripts/npu_agreement.py --suite",
            "git_sha": sha[:7] + ("-dirty" if dirty else ""),
            "ops": {
                op: f"{text}: {', '.join(members)}"
                for op, members in sorted(reached.items())
            },
        }
        path = EVIDENCE_DIR / f"{layer}.json"
        path.write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--suite",
        action="store_true",
        help="every member of models/suite.json; writes suite_o0.json and the "
        "law 2 evidence of the four P4 layers",
    )
    parser.add_argument("--members", help="a comma separated subset")
    parser.add_argument(
        "--inject",
        choices=("flip", "offset"),
        help="prove the checks can fail: flip a byte of npu-run's output, or "
        "offset the NPU's output by 1 (nothing is written)",
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--work", type=Path, help="keep the files here (default: a temporary directory)"
    )
    args = parser.parse_args(argv)

    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    try:
        for tool in ("npu-run", "npu-opt", "npu-translate"):
            find_tool(tool)
    except Exception as exc:  # noqa: BLE001
        print(exc, file=sys.stderr)
        return EXIT_ENVIRONMENT

    every = list(suite_members()) if args.suite else list(PART_A)
    names = args.members.split(",") if args.members else every
    default = "suite_o0.json" if args.suite else "part-a.json"
    target = args.json or REPO / "experiments" / "p4" / default
    full_suite = args.suite and names == every

    with tempfile.TemporaryDirectory(prefix="npu-agreement-") as temporary:
        work = args.work or Path(temporary)
        results = []
        for name in names:
            start = time.perf_counter()
            try:
                result = run_member(
                    name,
                    core,
                    work,
                    inject=args.inject,
                    adr_measurements=not args.suite,
                )
            except DeviceTimeout as exc:
                print(
                    f"{name}: the NPU did not answer: {exc}. Stopping; nothing is "
                    "done to the device.",
                    file=sys.stderr,
                )
                return EXIT_TIMEOUT
            result["wall_s"] = round(time.perf_counter() - start, 1)
            results.append(result)
            failed = [k for k, v in result["checks"].items() if not v]
            worst = max(
                max(
                    o["vs_reference_interpreter"]["ratio"], o["vs_onnxruntime"]["ratio"]
                )
                for o in result["outputs"]
            )
            verdict = "pass" if result["passed"] else "FAIL " + ", ".join(failed)
            print(
                f"{name}: {verdict} (worst ratio {worst:.3g}, {result['wall_s']} s)",
                flush=True,
            )

    sha = git("rev-parse", "HEAD") or "unknown"
    # The run's own outputs are under experiments/; they do not make the
    # tree that produced them dirty.
    dirty = bool(
        git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!experiments")
    )
    report = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": sha,
        "git_dirty": dirty,
        "tolerance": {
            "status": "derived (ADRs 0036 and 0037)",
            "vs_reference_interpreter": "CONFIDENCE * sigma_npu + discrete",
            "vs_onnxruntime": (
                "CONFIDENCE * sqrt(sigma_npu^2 + sigma_onnxruntime^2) + discrete"
            ),
            "sigma_npu": "refexec.execute(arithmetic=tolerances.NPU_O0)",
            "sigma_onnxruntime": "refexec.execute() (tolerances.ONNXRUNTIME)",
            "confidence": tolerances.CONFIDENCE,
            "contraction_accumulator": tolerances.CONTRACTION_ACCUMULATOR,
            "npu_elementary_error": tolerances.NPU_ELEMENTARY_ERROR,
            "npu_softmax_error": tolerances.NPU_SOFTMAX_ERROR,
            "npu_softmax_floor": tolerances.NPU_SOFTMAX_FLOOR,
        },
        "pins": {
            "compiler_type": pins.COMPILER_TYPE,
            "platform": pins.PLATFORM,
            "inference_precision_hint": pins.INFERENCE_PRECISION,
            "performance_hint": pins.PERFORMANCE_HINT,
        },
        "npu_run": {"warmup": 1, "timed_runs": ITERATIONS},
        "members": results,
        "passed": all(r["passed"] for r in results),
    }
    if args.inject:
        return EXIT_OK if report["passed"] else EXIT_FAILED
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    if full_suite:
        write_evidence(results, sha, dirty)
    return EXIT_OK if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
