#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P4: the per layer profile of the INT8 QDQ microbenchmarks on the NPU.

Each of the four QDQ members of the suite, and its f16 counterpart with
the same shapes and the quantizers removed, is compiled by this project's
pipeline with npu-compile's pins plus ``PERF_COUNT=YES`` (the compiler then
builds profiling into the blob), imported by OpenVINO on the NPU, and run
once per fresh infer request (a request's profile repeats its first
inference, D-0076). The report lists every layer the device ran: its name,
type, execution unit and time, and the f16 counterpart's for comparison.

What the profile can say about precision is limited, and the report says
so: OpenVINO's ``exec_type`` on the NPU names the unit (DPU, SHAVE, DMA),
not the arithmetic, so whether the DPU multiplies int8 is not observable
here. That question is P7's (TO VERIFY); this script records what is
observable.

    python scripts/qdq_profile.py [--json experiments/p4/qdq_profile.json]

Exit status: 0 profiled; 2 no NPU or no tools; 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_compile import pins  # noqa: E402
from npu_compile.device import OPENVINO_WAIT_MS, DeviceTimeout  # noqa: E402
from npu_compile.pipeline import build_ir, compile_blob, environment  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-qdq-profile/1"
SAMPLES = 10
EXIT_OK, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 2, 3

NOTES = [
    "exec_type names the NPU unit a layer ran on (DPU, SHAVE, DMA); it does "
    "not name the arithmetic. Whether the DPU computes int8 products is not "
    "observable from this profile and is not claimed (P7, TO VERIFY).",
    "Layer names are the compiler's, after its own fusion; a QDQ member "
    "whose quantizers were folded into the convolution or matmul shows no "
    "separate FakeQuantize or weight Convert layer.",
    "Times are medians over fresh infer requests, in whole microseconds as "
    "OpenVINO reports them; they are observations, not gated.",
]


def git(*args: str) -> str | None:
    completed = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def strip_quantizers(model: onnx.ModelProto) -> onnx.ModelProto:
    """The member with every QuantizeLinear and DequantizeLinear removed and
    its weights dequantized: the same shapes, computed in float."""
    graph = model.graph
    initializers = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}
    rename: dict[str, str] = {}
    folded: dict[str, np.ndarray] = {}
    kept = []
    for node in graph.node:
        if node.op_type == "DequantizeLinear" and node.input[0] in initializers:
            q = initializers[node.input[0]].astype(np.float64)
            s = initializers[node.input[1]].astype(np.float64)
            z = (
                initializers[node.input[2]].astype(np.float64)
                if len(node.input) > 2 and node.input[2]
                else np.zeros_like(s)
            )
            axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
            if s.ndim == 1 and q.ndim > 1:
                shape = [1] * q.ndim
                shape[axis] = s.size
                s, z = s.reshape(shape), z.reshape(shape)
            folded[node.output[0]] = ((q - z) * s).astype(np.float32)
            continue
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            rename[node.output[0]] = rename.get(node.input[0], node.input[0])
            continue
        kept.append(node)
    for node in kept:
        for i, name in enumerate(node.input):
            node.input[i] = rename.get(name, name)
    for output in graph.output:
        output.name = rename.get(output.name, output.name)
    used = {name for node in kept for name in node.input}
    new_inits = [
        onnx.numpy_helper.from_array(folded[n], n) for n in folded if n in used
    ] + [i for i in graph.initializer if i.name in used and i.name not in folded]
    stripped = onnx.helper.make_graph(
        kept, graph.name + "_f32", list(graph.input), list(graph.output), new_inits
    )
    result = onnx.helper.make_model(stripped, opset_imports=list(model.opset_import))
    result.ir_version = model.ir_version
    onnx.checker.check_model(result, full_check=True)
    return result


def profile(core: Any, model: onnx.ModelProto, work: Path, name: str) -> dict[str, Any]:
    ir = build_ir(model, work, name)
    blob = compile_blob(
        core, ir.xml, offline=True, repeats=0, extra_config={"PERF_COUNT": "YES"}
    )
    compiled = core.import_model(io.BytesIO(blob.data), "NPU", {"PERF_COUNT": "YES"})
    inputs = seeded_inputs(model)
    feed = [inputs[n] for n in ir.argument_names]
    samples: list[list[Any]] = []
    for _ in range(SAMPLES):
        request = compiled.create_infer_request()
        request.start_async(feed)
        if not request.wait_for(OPENVINO_WAIT_MS):
            raise DeviceTimeout(f"{name}: no answer within {OPENVINO_WAIT_MS} ms")
        samples.append(list(request.get_profiling_info()))
    layers = []
    for index, info in enumerate(samples[0]):
        times = [s[index].real_time.total_seconds() * 1e6 for s in samples]
        layers.append(
            {
                "name": info.node_name,
                "type": info.node_type,
                "exec_type": info.exec_type,
                "real_time_us_median": statistics.median(times),
            }
        )
    return {
        "blob_bytes": len(blob.data),
        "blob_sha256": blob.sha256,
        "ovir_ops": sorted(
            {
                line.split("=", 1)[1].split()[0]
                for line in ir.ovir.read_text(encoding="utf-8").splitlines()
                if " = ovir." in line
            }
        ),
        "layers": layers,
        "units": sorted({lyr["exec_type"] for lyr in layers}),
        "total_us_median": sum(lyr["real_time_us_median"] for lyr in layers),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p4" / "qdq_profile.json"
    )
    args = parser.parse_args(argv)

    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    names = [n for n in members if n.startswith("mb_qdq_")]
    report: dict[str, Any] = {"members": {}}
    with tempfile.TemporaryDirectory(prefix="npu-qdq-profile-") as temporary:
        work = Path(temporary)
        try:
            for name in names:
                model = suite.load_verified(members[name], suite.cache_root())
                quantized = profile(core, model, work, name)
                plain = profile(core, strip_quantizers(model), work, name + "_float")
                report["members"][name] = {"qdq": quantized, "float": plain}
                print(
                    f"{name}: units {quantized['units']} ({len(quantized['layers'])} "
                    f"layers, {quantized['total_us_median']:.0f} us); float "
                    f"{plain['units']} ({len(plain['layers'])} layers, "
                    f"{plain['total_us_median']:.0f} us)",
                    flush=True,
                )
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
    full = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "environment": environment(core, pins.COMPILER_TYPE),
        "samples": SAMPLES,
        "notes": NOTES,
        **report,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(full, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
