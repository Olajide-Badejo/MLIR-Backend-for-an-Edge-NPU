#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P4 part A: models compiled by npu-compile, run on the NPU, checked twice.

For each member (the four P1 reference shapes, then ``lenet``,
``conv_bn_relu_stack`` and ``mb_conv_c64_h56_k3_f32``):

1. ``python -m npu_compile --mode both`` in a fresh process, so the first
   compile is cold; its manifest says whether the offline blob equals the
   on-device one.
2. The blob through **npu-run** (this project's Level Zero runtime) and
   through **OpenVINO** (``import_model`` of the same bytes). The two must
   agree **bitwise** (ADR 0021).
3. The NPU's output against **onnxruntime f32** and the **reference
   interpreter** (ADR 0029), with the tolerance computed as if every value
   were f16 (``refexec.execute(precision="f16")``). That tolerance is
   **provisional**: its constants are the f32 ones of ADR 0029, not yet
   measured on the NPU's own f16 kernels, which part B does.

Two measurements for ADRs 0033 and 0034 ride along: the same model lowered
with ``compute-precision=f32`` and compiled for the NPU (is the IR's
precision decision moot?), and the f16 IR compiled with the DRIVER compiler
(how does it differ from the pinned PLUGIN one?).

Every device wait has a timeout: npu-run's own (``--timeout-ms``,
``--setup-timeout-ms``) under a process timeout, and OpenVINO's
``wait_for``. A timeout stops the run and is reported; nothing is done to the
device.

    python scripts/npu_agreement.py [--members conv,lenet] [--json PATH]
        [--work DIR] [--inject flip|offset]

Exit status: 0 every check passed; 1 a check failed; 2 no NPU or no tools;
3 the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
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
from npu_compile.pipeline import build_ir, compile_blob  # noqa: E402
from npu_compile.references import REFERENCES  # noqa: E402
from npu_compile.references import inputs as reference_inputs  # noqa: E402
from npu_frontend import import_model, refexec, tolerances  # noqa: E402
from npu_frontend.agreement import run_onnxruntime  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import find_tool  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-agreement/1"
MEMBERS = (
    "conv",
    "matmul",
    "eltwise",
    "cnn",
    "lenet",
    "conv_bn_relu_stack",
    "mb_conv_c64_h56_k3_f32",
)
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3
NPU_RUN_TIMEOUT_MS = 10_000
NPU_RUN_SETUP_TIMEOUT_MS = 120_000
PROCESS_TIMEOUT_S = 300
OPENVINO_WAIT_MS = 10_000


class DeviceTimeout(RuntimeError):
    """The NPU did not answer within a timeout."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_member(
    name: str, work: Path
) -> tuple[onnx.ModelProto, Path, dict[str, np.ndarray]]:
    if name in REFERENCES:
        model = REFERENCES[name]()
        path = work / f"{name}.onnx"
        path.write_bytes(model.SerializeToString())
        return model, path, reference_inputs(name)
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    member = members[name]
    model = suite.load_verified(member, suite.cache_root())
    return model, member.onnx_path(suite.cache_root()), seeded_inputs(model)


def npu_compile(path: Path, out: Path, name: str) -> dict[str, Any]:
    """npu-compile in a fresh process, so its first compile is cold."""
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
        timeout=PROCESS_TIMEOUT_S,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"npu-compile failed for {name}:\n{completed.stderr}")
    manifest: dict[str, Any] = json.loads(
        (out / f"{name}.manifest.json").read_text(encoding="utf-8")
    )
    return manifest


def run_npu_run(
    blob: Path, feed: dict[str, Path], out: Path
) -> tuple[list[np.ndarray], dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "npu_run.json"
    command = [str(find_tool("npu-run")), str(blob)]
    for key, path in feed.items():
        command += ["--input", f"{key}={path}"]
    command += [
        "--output-dir", str(out), "--warmup", "1", "--iterations", "5", "--hash-outputs",
        "--timeout-ms", str(NPU_RUN_TIMEOUT_MS), "--setup-timeout-ms", str(NPU_RUN_SETUP_TIMEOUT_MS),
        "--json", str(report_path), "--quiet",
    ]  # fmt: skip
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
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    outputs = [np.load(p) for p in sorted(out.glob("output*_*.npy"))]
    return outputs, report


def run_openvino(core: Any, blob: bytes, feed: list[np.ndarray]) -> list[np.ndarray]:
    import openvino as ov

    compiled = core.import_model(io.BytesIO(blob), "NPU")
    request = compiled.create_infer_request()
    for index, array in enumerate(feed):
        request.set_input_tensor(index, ov.Tensor(np.ascontiguousarray(array)))
    request.start_async()
    if not request.wait_for(OPENVINO_WAIT_MS):
        raise DeviceTimeout(
            f"OpenVINO inference did not finish within {OPENVINO_WAIT_MS} ms"
        )
    outputs = [
        np.ascontiguousarray(request.get_output_tensor(i).data).copy()
        for i in range(len(compiled.outputs))
    ]
    del request, compiled
    return outputs


def agreement(
    actual: np.ndarray, reference: np.ndarray, sigma: np.ndarray
) -> dict[str, Any]:
    measured = tolerances.compare(actual, reference, sigma)
    return {
        key: (bool(v) if isinstance(v, bool | np.bool_) else float(v))
        for key, v in measured.items()
    }


def run_member(
    name: str, core: Any, work: Path, inject: str | None = None
) -> dict[str, Any]:
    out = work / name
    out.mkdir(parents=True, exist_ok=True)
    model, path, inputs = load_member(name, work)
    manifest = npu_compile(path, out, name)
    blob_path = out / f"{name}.blob"
    blob = blob_path.read_bytes()

    feed_paths = {}
    for key, array in inputs.items():
        feed_paths[key] = out / f"input_{key}.npy"
        np.save(feed_paths[key], array)
    npu_outputs, npu_report = run_npu_run(blob_path, feed_paths, out / "npu_run")
    ov_outputs = run_openvino(core, blob, list(inputs.values()))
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
    bitwise = len(npu_outputs) == len(ov_outputs) and all(
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        for a, b in zip(npu_outputs, ov_outputs, strict=True)
    )
    per_run = npu_report.get("output_hashes_per_run", [])
    distinct_runs = {tuple(run) for run in per_run}

    imported = import_model(model)
    function = read_function(imported.generic)
    arguments = [inputs[n] for n in imported.argument_names]
    bounded = refexec.execute(function, arguments, precision="f16")
    ort = run_onnxruntime(model, inputs)
    outputs = []
    for index, result_name in enumerate(imported.result_names):
        npu = ov_outputs[index].astype(np.float64)
        sigma = bounded[index].error
        outputs.append(
            {
                "name": result_name,
                "shape": list(npu.shape),
                "vs_onnxruntime_f32": agreement(
                    npu, ort[result_name].astype(np.float64), sigma
                ),
                "vs_reference_interpreter": agreement(npu, bounded[index].value, sigma),
                "onnxruntime_vs_reference_f32_ratio": agreement(
                    ort[result_name],
                    bounded[index].value,
                    refexec.execute(function, arguments)[index].error,
                )["ratio"],
            }
        )

    # ADR 0033: the same model lowered at f32, compiled for the NPU.
    ir32 = build_ir(model, out / "f32", name, compute_precision="f32")
    blob32 = compile_blob(core, ir32.xml, offline=True, repeats=0)
    out32 = run_openvino(core, blob32.data, list(inputs.values()))
    f32_ir = {
        "xml_sha256": sha256(ir32.xml.read_bytes()),
        "blob_sha256": blob32.sha256,
        "blob_equals_f16_ir_blob": blob32.sha256 == manifest["blob"]["sha256"],
        "outputs_bitwise_equal_to_f16_ir": all(
            a.tobytes() == b.tobytes() for a, b in zip(out32, ov_outputs, strict=True)
        ),
        "max_abs_difference_from_f16_ir": max(
            float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            for a, b in zip(out32, ov_outputs, strict=True)
        ),
        "vs_reference_interpreter": [
            agreement(a.astype(np.float64), b.value, b.error)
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
        driver_outputs = run_openvino(core, driver.data, list(inputs.values()))
        driver_record[label] = {
            "blob_sha256": driver.sha256,
            "blob_bytes": len(driver.data),
            "cold_ms": driver.cold_ms,
            "warm_ms": driver.warm_ms,
            "deterministic": driver.deterministic,
            "blob_equals_plugin_blob": driver.sha256 == plugin_blob,
            "outputs_bitwise_equal_to_plugin": all(
                a.tobytes() == b.tobytes()
                for a, b in zip(driver_outputs, ov_outputs, strict=True)
            ),
        }

    checks = {
        "npu_run_equals_openvino_bitwise": bitwise,
        "npu_run_deterministic": len(per_run) > 0 and len(distinct_runs) == 1,
        "within_provisional_tolerance_vs_onnxruntime": all(
            o["vs_onnxruntime_f32"]["passed"] for o in outputs
        ),
        "within_provisional_tolerance_vs_reference": all(
            o["vs_reference_interpreter"]["passed"] for o in outputs
        ),
        "offline_equals_device": bool(manifest["offline_equals_device"]),
        "compile_deterministic": all(
            c["deterministic"] for c in manifest["compiles"].values()
        ),
    }
    return {
        "name": name,
        "model_sha256": manifest["model"]["sha256"],
        "manifest": manifest,
        "npu_run": {
            "device_us_median": npu_report.get("timing", {})
            .get("device_us", {})
            .get("median"),
            "host_latency_us_median": npu_report.get("timing", {})
            .get("host_latency_us", {})
            .get("median"),
            "timed_runs": len(per_run),
            "distinct_output_hash_sets": len(distinct_runs),
        },
        "outputs": outputs,
        "f32_ir_on_npu": f32_ir,
        "driver_compiler": driver_record,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", default=",".join(MEMBERS))
    parser.add_argument(
        "--inject",
        choices=("flip", "offset"),
        help="prove the checks can fail: flip a byte of npu-run's output, or "
        "offset the NPU's output by 1 (the result is not written)",
    )
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p4" / "part-a.json"
    )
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
        find_tool("npu-run")
        find_tool("npu-opt")
        find_tool("npu-translate")
    except Exception as exc:  # noqa: BLE001
        print(exc, file=sys.stderr)
        return EXIT_ENVIRONMENT

    with tempfile.TemporaryDirectory(prefix="npu-agreement-") as temporary:
        work = args.work or Path(temporary)
        results = []
        for name in args.members.split(","):
            start = time.perf_counter()
            try:
                result = run_member(name, core, work, args.inject)
            except DeviceTimeout as exc:
                print(
                    f"{name}: the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                    file=sys.stderr,
                )
                return EXIT_TIMEOUT
            result["wall_s"] = round(time.perf_counter() - start, 1)
            results.append(result)
            failed = [k for k, v in result["checks"].items() if not v]
            print(
                f"{name}: {'pass' if result['passed'] else 'FAIL ' + ', '.join(failed)}"
            )

    report = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "tolerance": {
            "status": "provisional",
            "definition": "CONFIDENCE * sigma, sigma from refexec.execute(precision='f16')",
            "confidence": tolerances.CONFIDENCE,
            "unit_roundoff_f16": tolerances.UNIT_ROUNDOFF["f16"],
        },
        "pins": {
            "compiler_type": pins.COMPILER_TYPE,
            "platform": pins.PLATFORM,
            "inference_precision_hint": pins.INFERENCE_PRECISION,
            "performance_hint": pins.PERFORMANCE_HINT,
        },
        "members": results,
        "passed": all(r["passed"] for r in results),
    }
    if args.inject:
        return EXIT_OK if report["passed"] else EXIT_FAILED
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return EXIT_OK if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
