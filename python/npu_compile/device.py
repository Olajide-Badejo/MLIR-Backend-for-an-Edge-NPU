# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Running a blob on the NPU, twice, with every device wait under a timeout.

A blob runs through **npu-run** (this project's Level Zero runtime) and
through **OpenVINO** (``import_model`` of the same bytes), and the two must
agree bitwise (ADR 0021). Shared by `scripts/npu_agreement.py` and the P4
studies (`scripts/accumulation_study.py`, `scripts/npu_kernel_error.py`), so
every NPU number of P4 comes through the same two paths.

Every wait has a timeout: npu-run's own (``--timeout-ms``,
``--setup-timeout-ms``) under a process timeout, and OpenVINO's
``wait_for``. A timeout raises `DeviceTimeout`; the caller stops and
nothing is done to the device.
"""

from __future__ import annotations

import io
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from npu_frontend.verify import find_tool
from onnx import ModelProto

from .pipeline import build_ir, compile_blob

NPU_RUN_TIMEOUT_MS: Final[int] = 10_000
NPU_RUN_SETUP_TIMEOUT_MS: Final[int] = 120_000
PROCESS_TIMEOUT_S: Final[int] = 300
OPENVINO_WAIT_MS: Final[int] = 10_000


class DeviceTimeout(RuntimeError):
    """The NPU did not answer within a timeout."""


def npu_run_command(
    blob: Path,
    feed: Mapping[str, Path],
    out: Path,
    *,
    warmup: int = 1,
    iterations: int = 5,
    profile: bool = False,
) -> list[str]:
    """The npu-run command `run_npu_run` runs, with both of its timeouts.

    Building it touches nothing: a dry run can print exactly what a real run
    would start."""
    report_path = out / "npu_run.json"
    command = [str(find_tool("npu-run")), str(blob)]
    for key, path in feed.items():
        command += ["--input", f"{key}={path}"]
    command += [
        "--output-dir", str(out), "--warmup", str(warmup),
        "--iterations", str(iterations), "--hash-outputs",
        "--timeout-ms", str(NPU_RUN_TIMEOUT_MS),
        "--setup-timeout-ms", str(NPU_RUN_SETUP_TIMEOUT_MS),
        "--json", str(report_path), "--quiet",
    ]  # fmt: skip
    if profile:
        command.append("--profile")
    return command


def run_npu_run(
    blob: Path,
    feed: Mapping[str, Path],
    out: Path,
    *,
    warmup: int = 1,
    iterations: int = 5,
    profile: bool = False,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """The blob through npu-run; its outputs (in order) and its JSON report."""
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "npu_run.json"
    command = npu_run_command(
        blob, feed, out, warmup=warmup, iterations=iterations, profile=profile
    )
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


def run_openvino(
    core: Any, blob: bytes, feed: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """The blob through OpenVINO's ``import_model`` on the NPU."""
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


def bitwise_equal(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> bool:
    return len(a) == len(b) and all(
        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        for x, y in zip(a, b, strict=True)
    )


@dataclass
class DeviceRun:
    """One model through the whole pipeline and both runtimes."""

    outputs: list[np.ndarray]
    """npu-run's outputs."""
    bitwise: bool
    """npu-run and OpenVINO agree bitwise."""
    xml_sha256: str
    blob_sha256: str
    blob_bytes: int


def run_model(
    core: Any,
    model: ModelProto,
    inputs: Mapping[str, np.ndarray],
    work: Path,
    name: str,
) -> DeviceRun:
    """Import, -O0, serialize, compile offline with the pins (npu-compile's
    stages, without the manifest), then npu-run and OpenVINO on the NPU."""
    from .pipeline import sha256_bytes, sha256_file

    out = work / name
    ir = build_ir(model, out, name)
    blob = compile_blob(core, ir.xml, offline=True, repeats=0)
    blob_path = out / f"{name}.blob"
    blob_path.write_bytes(blob.data)
    feed = {}
    for key, array in inputs.items():
        feed[key] = out / f"input_{key}.npy"
        np.save(feed[key], array)
    npu_outputs, _ = run_npu_run(blob_path, feed, out / "npu_run", iterations=1)
    ov_outputs = run_openvino(core, blob.data, list(inputs.values()))
    return DeviceRun(
        npu_outputs,
        bitwise_equal(npu_outputs, ov_outputs),
        sha256_file(ir.xml),
        sha256_bytes(blob.data),
        len(blob.data),
    )
