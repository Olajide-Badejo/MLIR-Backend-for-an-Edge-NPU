# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The P1 oracle: the same blob through OpenVINO and through npu-run.

For each reference model this script builds the model with the OpenVINO
Python API, compiles it for the NPU with the plugin compiler, exports the
blob and writes seeded inputs. It then runs the blob through two paths:

- OpenVINO: ``core.import_model`` of the exported bytes, then ``infer``;
- npu-run: this project's Level Zero runtime, as a separate process.

Each path runs ``--sessions`` times (a fresh ``import_model``, or a fresh
npu-run process) with ``--runs`` inferences each, so the default 5 x 10 gives
50 runs per path. Every output of every run is hashed. The script then says,
per model, whether each path is deterministic run to run (one distinct hash
within a session) and session to session (one distinct hash overall), and
whether the two paths agree bitwise.

If they disagree, the script does not loosen anything: it records the size
of the disagreement (max absolute difference, max ulps, count of differing
elements) and the comparison fails. A tolerance can only replace equality
through an ADR and a DEFECT_LOG entry (spec Section 9).

``--inject-flip`` flips one byte of npu-run's output before the comparison.
It exists to prove that the gate can go red: with it the script must report
a mismatch and exit 1.

Usage::

    python scripts/oracle_run.py [--json experiments/p1/oracle.json]
        [--npu-run build/bin/npu-run.exe] [--models conv,matmul,...]
        [--sessions 5] [--runs 10] [--work DIR] [--inject-flip]

Exit status: 0 every model agrees bitwise and is deterministic; 1 a check
failed; 2 the environment cannot run it (no NPU, no npu-run).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

SCHEMA = "npu-oracle/1"
REPO = Path(__file__).resolve().parents[1]
DEFAULT_NPU_RUN = REPO / "build" / "bin" / "npu-run.exe"

# The plugin compiler (the one in the openvino wheel), pinned by name so the
# blob does not depend on which compiler PREFER_PLUGIN falls back to. ADR
# 0016: on this laptop its blob is byte identical to the offline one.
COMPILE_CONFIG = {"NPU_COMPILER_TYPE": "PLUGIN"}

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_ENVIRONMENT = 2

NPU_PROPERTIES = (
    "FULL_DEVICE_NAME",
    "DEVICE_ARCHITECTURE",
    "NPU_DRIVER_VERSION",
    "NPU_COMPILER_VERSION",
    "NPU_COMPILER_TYPE",
)


class OracleEnvironmentError(RuntimeError):
    """The oracle cannot run here; not a failed check."""


# ---------------------------------------------------------------------------
# The reference models. Each builder returns (model, inputs) with inputs
# seeded from the model's own seed, so a model's blob and inputs do not
# depend on which other models ran.
# ---------------------------------------------------------------------------

Inputs = list[npt.NDArray[Any]]


@dataclass(frozen=True)
class ReferenceModel:
    name: str
    description: str
    build: Callable[[], tuple[Any, Inputs]]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def build_conv() -> tuple[Any, Inputs]:
    """The P0 probe's convolution: 3x3, 8 to 16 channels, bias, ReLU."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import probe_npu

    x, w, b = probe_npu.make_inputs()
    return probe_npu.build_model(w, b), [x]


def build_matmul() -> tuple[Any, Inputs]:
    """A fully connected layer: [16, 64] x [64, 32] plus bias."""
    import openvino as ov
    from openvino import opset13 as ops

    rng = _rng(20261223)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    w = (rng.standard_normal((64, 32)) * 0.125).astype(np.float32)
    b = (rng.standard_normal((1, 32)) * 0.1).astype(np.float32)
    p = ops.parameter([16, 64], np.float32, name="x")
    y = ops.add(ops.matmul(p, ops.constant(w), False, False), ops.constant(b))
    return ov.Model([y], [p], "ref_matmul"), [x]


def build_eltwise() -> tuple[Any, Inputs]:
    """An elementwise chain: tanh(x * a + b) * x - c, then sigmoid."""
    import openvino as ov
    from openvino import opset13 as ops

    rng = _rng(20261224)
    shape = (1, 16, 16, 16)
    x = rng.standard_normal(shape).astype(np.float32)
    a = (rng.standard_normal((1, 16, 1, 1)) * 0.5).astype(np.float32)
    b = (rng.standard_normal((1, 16, 1, 1)) * 0.5).astype(np.float32)
    c = np.float32(0.25)
    p = ops.parameter(list(shape), np.float32, name="x")
    t = ops.tanh(ops.add(ops.multiply(p, ops.constant(a)), ops.constant(b)))
    y = ops.sigmoid(
        ops.subtract(ops.multiply(t, p), ops.constant(np.array(c, np.float32)))
    )
    return ov.Model([y], [p], "ref_eltwise"), [x]


def build_cnn() -> tuple[Any, Inputs]:
    """A small network: conv, ReLU, max pool, conv, ReLU, max pool, fully
    connected, softmax. Input 1x3x32x32, ten classes."""
    import openvino as ov
    from openvino import opset13 as ops

    rng = _rng(20261225)
    x = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
    w1 = (rng.standard_normal((8, 3, 3, 3)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal((1, 8, 1, 1)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((16, 8, 3, 3)) * 0.1).astype(np.float32)
    b2 = (rng.standard_normal((1, 16, 1, 1)) * 0.1).astype(np.float32)
    wf = (rng.standard_normal((16 * 8 * 8, 10)) * 0.02).astype(np.float32)
    bf = (rng.standard_normal((1, 10)) * 0.1).astype(np.float32)

    def conv_relu_pool(inp: Any, w: Any, b: Any) -> Any:
        c = ops.convolution(inp, ops.constant(w), [1, 1], [1, 1], [1, 1], [1, 1])
        r = ops.relu(ops.add(c, ops.constant(b)))
        return ops.max_pool(r, [2, 2], [1, 1], [0, 0], [0, 0], [2, 2]).output(0)

    p = ops.parameter([1, 3, 32, 32], np.float32, name="x")
    h = conv_relu_pool(p, w1, b1)
    h = conv_relu_pool(h, w2, b2)
    flat = ops.reshape(h, ops.constant(np.array([1, -1], np.int64)), False)
    logits = ops.add(ops.matmul(flat, ops.constant(wf), False, False), ops.constant(bf))
    y = ops.softmax(logits, 1)
    return ov.Model([y], [p], "ref_cnn"), [x]


MODELS: dict[str, ReferenceModel] = {
    m.name: m
    for m in (
        ReferenceModel(
            "conv", "probe convolution 1x8x32x32, 16 3x3 filters", build_conv
        ),
        ReferenceModel("matmul", "matmul [16,64]x[64,32] plus bias", build_matmul),
        ReferenceModel(
            "eltwise", "sigmoid(tanh(x*a+b)*x-c) on 1x16x16x16", build_eltwise
        ),
        ReferenceModel("cnn", "conv-relu-pool x2, fc, softmax on 1x3x32x32", build_cnn),
    )
}


# ---------------------------------------------------------------------------
# Comparison.
# ---------------------------------------------------------------------------


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compare_arrays(
    ov_out: npt.NDArray[Any], npu_out: npt.NDArray[Any]
) -> dict[str, Any]:
    """Bitwise comparison and, when it fails, the size of the difference."""
    result: dict[str, Any] = {
        "dtype": str(ov_out.dtype),
        "shape": list(ov_out.shape),
        "same_dtype_and_shape": ov_out.dtype == npu_out.dtype
        and ov_out.shape == npu_out.shape,
    }
    if not result["same_dtype_and_shape"]:
        result["bitwise_equal"] = False
        result["npu_run_dtype"] = str(npu_out.dtype)
        result["npu_run_shape"] = list(npu_out.shape)
        return result
    a = np.ascontiguousarray(ov_out)
    b = np.ascontiguousarray(npu_out)
    equal = a.tobytes() == b.tobytes()
    result["bitwise_equal"] = equal
    if not equal:
        raw_a = a.view(np.uint8).reshape(-1)
        raw_b = b.view(np.uint8).reshape(-1)
        result["differing_bytes"] = int(np.count_nonzero(raw_a != raw_b))
        if np.issubdtype(a.dtype, np.floating):
            fa, fb = a.astype(np.float64), b.astype(np.float64)
            diff = np.abs(fa - fb)
            result["differing_elements"] = int(np.count_nonzero(a != b))
            result["max_abs_diff"] = float(np.nanmax(diff))
            # Distance in units in the last place of the output's own type.
            ia = a.view(np.int32 if a.dtype == np.float32 else np.int16).astype(
                np.int64
            )
            ib = b.view(np.int32 if b.dtype == np.float32 else np.int16).astype(
                np.int64
            )
            result["max_ulps"] = int(np.max(np.abs(ia - ib)))
        else:
            result["differing_elements"] = int(np.count_nonzero(a != b))
    return result


# ---------------------------------------------------------------------------
# The two paths.
# ---------------------------------------------------------------------------


def run_openvino(
    core: Any, blob: bytes, inputs: Inputs, sessions: int, runs: int
) -> dict[str, Any]:
    """`sessions` fresh imports of the blob, `runs` inferences each."""
    hashes: list[list[list[str]]] = []
    first: list[npt.NDArray[Any]] | None = None
    names: list[str] = []
    for _ in range(sessions):
        compiled = core.import_model(io.BytesIO(blob), "NPU")
        request = compiled.create_infer_request()
        feed = {i: x for i, x in enumerate(inputs)}
        session_hashes: list[list[str]] = []
        for _ in range(runs):
            request.infer(feed)
            outs = [
                np.ascontiguousarray(request.get_output_tensor(i).data).copy()
                for i in range(len(compiled.outputs))
            ]
            session_hashes.append([sha256(o.tobytes()) for o in outs])
            if first is None:
                first = outs
                names = [compiled.outputs[i].get_any_name() for i in range(len(outs))]
        hashes.append(session_hashes)
        del request, compiled
    assert first is not None
    return {"hashes": hashes, "outputs": first, "output_names": names}


def run_npu_run(
    npu_run: Path,
    blob_path: Path,
    input_paths: list[Path],
    work: Path,
    sessions: int,
    runs: int,
    timeout_s: float,
) -> dict[str, Any]:
    """`sessions` npu-run processes, `runs` timed iterations each, no
    warmup, so every run is one that is hashed."""
    hashes: list[list[list[str]]] = []
    reports: list[dict[str, Any]] = []
    out_dir = work / "npu_run_out"
    for s in range(sessions):
        report_path = work / f"npu_run_{s}.json"
        cmd = [
            str(npu_run),
            str(blob_path),
            "--warmup",
            "0",
            "--iterations",
            str(runs),
            "--hash-outputs",
            "--quiet",
            "--json",
            str(report_path),
        ]
        cmd += [f"--input={i}={p}" for i, p in enumerate(input_paths)]
        if s == sessions - 1:
            cmd += ["--output-dir", str(out_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(
                f"npu-run exited {proc.returncode}: {proc.stderr.strip()}"
            )
        report = json.loads(report_path.read_text("utf-8"))
        hashes.append(report["output_hashes_per_run"])
        reports.append(report)
    outputs = []
    for rec in reports[-1]["outputs"]:
        outputs.append(np.load(out_dir / rec["file"]))
    return {"hashes": hashes, "outputs": outputs, "reports": reports}


def determinism(hashes: list[list[list[str]]]) -> dict[str, Any]:
    """Distinct output hash tuples within each session and overall."""
    per_session = [len({tuple(r) for r in session}) for session in hashes]
    overall = {tuple(r) for session in hashes for r in session}
    return {
        "sessions": len(hashes),
        "runs": sum(len(s) for s in hashes),
        "distinct_per_session": per_session,
        "distinct_overall": len(overall),
        "run_to_run_identical": all(n == 1 for n in per_session),
        "session_to_session_identical": len(overall) == 1,
    }


# ---------------------------------------------------------------------------
# Manifest.
# ---------------------------------------------------------------------------


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.stdout.strip())


def jsonable(value: Any) -> Any:
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [jsonable(v) for v in value]
    if hasattr(value, "name"):
        return str(value.name)
    return str(value)


def base_manifest(core: Any) -> dict[str, Any]:
    import openvino as ov

    props: dict[str, Any] = {}
    for key in NPU_PROPERTIES:
        try:
            props[key] = jsonable(core.get_property("NPU", key))
        except Exception as exc:  # noqa: BLE001 - recorded, never hidden
            props[key] = {"error": f"{type(exc).__name__}: {exc}"}
    info: dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "openvino_version": ov.__version__,
        "numpy_version": np.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "npu_properties": props,
        "compile_config": COMPILE_CONFIG,
    }
    if sys.platform == "win32":
        info["windows_build"] = sys.getwindowsversion().build
    return info


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------


def run_model(
    core: Any,
    model: ReferenceModel,
    args: argparse.Namespace,
    work: Path,
) -> dict[str, Any]:
    ov_model, inputs = model.build()
    start = time.perf_counter()
    compiled = core.compile_model(ov_model, "NPU", COMPILE_CONFIG)
    compile_ms = (time.perf_counter() - start) * 1e3
    stream = io.BytesIO()
    compiled.export_model(stream)
    blob = stream.getvalue()
    # A second compile of the same model, to record whether compilation is
    # itself deterministic; the oracle runs the first blob either way.
    again = io.BytesIO()
    core.compile_model(ov_model, "NPU", COMPILE_CONFIG).export_model(again)
    del compiled

    mdir = work / model.name
    mdir.mkdir(parents=True, exist_ok=True)
    blob_path = mdir / f"{model.name}.blob"
    blob_path.write_bytes(blob)
    input_paths = []
    for i, x in enumerate(inputs):
        path = mdir / f"input{i}.npy"
        np.save(path, x)
        input_paths.append(path)

    ov_result = run_openvino(core, blob, inputs, args.sessions, args.runs)
    npu_result = run_npu_run(
        args.npu_run,
        blob_path,
        input_paths,
        mdir,
        args.sessions,
        args.runs,
        args.timeout,
    )

    npu_outputs = npu_result["outputs"]
    if args.inject_flip:
        flipped = np.ascontiguousarray(npu_outputs[0]).copy()
        raw = flipped.view(np.uint8).reshape(-1)
        raw[raw.size // 2] ^= 0x01
        npu_outputs = [flipped, *npu_outputs[1:]]

    comparisons = [
        compare_arrays(a, b)
        for a, b in zip(ov_result["outputs"], npu_outputs, strict=True)
    ]
    ov_det = determinism(ov_result["hashes"])
    npu_det = determinism(npu_result["hashes"])
    # Across the paths: the one hash tuple of each, when each has one.
    ov_set = {tuple(r) for s in ov_result["hashes"] for r in s}
    npu_set = {tuple(r) for s in npu_result["hashes"] for r in s}
    across = ov_set == npu_set and len(ov_set) == 1
    if args.inject_flip:
        across = across and all(c["bitwise_equal"] for c in comparisons)

    last = npu_result["reports"][-1]
    timing = last.get("timing", {})
    record = {
        "description": model.description,
        "compile_ms": round(compile_ms, 1),
        "blob": {
            "bytes": len(blob),
            "sha256": sha256(blob),
            "second_compile_sha256": sha256(again.getvalue()),
            "compile_deterministic": blob == again.getvalue(),
        },
        "inputs": [
            {
                "shape": list(x.shape),
                "dtype": str(x.dtype),
                "sha256": sha256(x.tobytes()),
            }
            for x in inputs
        ],
        "outputs": [
            {"name": n, **c}
            for n, c in zip(ov_result["output_names"], comparisons, strict=True)
        ],
        "openvino": {"determinism": ov_det},
        "npu_run": {
            "determinism": npu_det,
            "graph_arguments": last["graph"]["arguments"],
            "device_us_median_last_session": (timing.get("device_us") or {}).get(
                "median"
            ),
            "host_latency_us_median_last_session": (
                timing.get("host_latency_us") or {}
            ).get("median"),
        },
        "bitwise_equal_across_paths": across
        and all(c["bitwise_equal"] for c in comparisons),
        "output_sha256_openvino": sorted({h for t in ov_set for h in t}),
        "output_sha256_npu_run": sorted({h for t in npu_set for h in t}),
        "npu_run_manifest": last["manifest"],
    }
    record["pass"] = bool(
        record["bitwise_equal_across_paths"]
        and ov_det["run_to_run_identical"]
        and ov_det["session_to_session_identical"]
        and npu_det["run_to_run_identical"]
        and npu_det["session_to_session_identical"]
    )
    return record


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"{'model':<8} {'bitwise':<8} {'ov det':<8} {'npu-run det':<12} "
        f"{'compile det':<12} runs"
    )
    for name, m in report["models"].items():
        if "error" in m:
            print(f"{name:<8} error: {m['error']}")
            continue
        ov_d = m["openvino"]["determinism"]
        np_d = m["npu_run"]["determinism"]
        print(
            f"{name:<8} {str(m['bitwise_equal_across_paths']):<8} "
            f"{str(ov_d['session_to_session_identical']):<8} "
            f"{str(np_d['session_to_session_identical']):<12} "
            f"{str(m['blob']['compile_deterministic']):<12} "
            f"{ov_d['runs']}+{np_d['runs']}"
        )
        for out in m["outputs"]:
            if not out["bitwise_equal"]:
                detail = {k: v for k, v in out.items() if k not in ("name",)}
                print(f"  MISMATCH {out['name']}: {detail}")
    print(f"result: {report['result']}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="oracle_run", description=__doc__.split("\n")[0])
    ap.add_argument("--json", metavar="PATH", help="write the results as JSON")
    ap.add_argument(
        "--npu-run", type=Path, default=DEFAULT_NPU_RUN, help="the npu-run binary"
    )
    ap.add_argument(
        "--models",
        default=",".join(MODELS),
        help=f"comma separated subset of {','.join(MODELS)}",
    )
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument(
        "--timeout", type=float, default=300.0, help="seconds per npu-run process"
    )
    ap.add_argument("--work", type=Path, help="keep blobs and outputs here")
    ap.add_argument(
        "--inject-flip",
        action="store_true",
        help="flip one byte of npu-run's first output; the run must then fail",
    )
    args = ap.parse_args(argv)

    names = [n for n in args.models.split(",") if n]
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        ap.error(f"unknown model(s) {unknown}; known: {list(MODELS)}")

    report: dict[str, Any] = {"schema": SCHEMA, "models": {}}
    status = EXIT_OK
    try:
        import openvino as ov

        core = ov.Core()
        if "NPU" not in core.available_devices:
            raise OracleEnvironmentError(
                f"no NPU visible to OpenVINO ({core.available_devices})"
            )
        if not args.npu_run.is_file():
            raise OracleEnvironmentError(f"npu-run not found at {args.npu_run}")
        report["manifest"] = base_manifest(core)
        report["config"] = {
            "sessions": args.sessions,
            "runs_per_session": args.runs,
            "inject_flip": args.inject_flip,
            "models": names,
        }
        with tempfile.TemporaryDirectory(prefix="npu-oracle-") as tmp:
            work = args.work or Path(tmp)
            for name in names:
                try:
                    report["models"][name] = run_model(core, MODELS[name], args, work)
                except Exception as exc:  # noqa: BLE001 - recorded and failed
                    report["models"][name] = {"error": f"{type(exc).__name__}: {exc}"}
        ok = all(m.get("pass") for m in report["models"].values())
        report["result"] = "pass" if ok else "fail"
        status = EXIT_OK if ok else EXIT_CHECK_FAILED
    except OracleEnvironmentError as exc:
        report["result"] = "environment"
        report["error"] = str(exc)
        status = EXIT_ENVIRONMENT

    if report.get("models"):
        print_summary(report)
    else:
        print(f"result: {report['result']} {report.get('error', '')}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(report, indent=2) + "\n", "utf-8", newline="\n"
        )
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
