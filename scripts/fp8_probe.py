# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Does the NPU 5010 stack take FP8? A probe for ADR 0053.

    python scripts/fp8_probe.py [--out experiments/p7/fp8_probe.json]

Eight OpenVINO graphs of one 3x3 convolution (16 to 16 channels, 32 x 32),
each compiled with both compiler types and, where it compiles, run on the
NPU against OpenVINO's CPU plugin in f32 on the same graph:

* `fake_convert_<type>`: a FakeConvert (opset 13) of the activation to
  `f8e4m3` or `f8e5m2` (scale 1, shift 0) before the convolution;
* `weights_<type>`: the weights stored as an `f8e4m3` or `f8e5m2` constant,
  Converted to f32 before the convolution;
* `both_<type>`: the two together, the FP8 counterpart of a QDQ int8
  convolution;
* `baseline`: the same convolution in f32, and `fake_quantize`, an int8
  FakeQuantize in the FakeConvert's place with the weights left in f32 (the
  D-0080 shape: a quantizer that is not part of an int8 convolution), so
  that "applied" has a comparison.

Whether the FP8 rounding was applied is read from the numbers: the NPU's
output is compared with the CPU's output of the graph with the FP8 op
(`to_fp8`) and of the graph without it (`to_float`), on an input whose
values FP8 cannot hold exactly. Applied: `to_fp8` much smaller than
`to_float`. Every wait has a timeout; a timeout stops the probe.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_bench.results import git_state  # noqa: E402
from npu_compile import pins  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_quant import device  # noqa: E402

SHAPE = (1, 16, 32, 32)
WAIT_MS = 10_000


def graph(kind: str, weights: np.ndarray) -> Any:
    import openvino as ov
    import openvino.opset13 as op  # type: ignore[import-untyped]

    x = op.parameter(SHAPE, ov.Type.f32, name="x")
    activation: Any = x
    if kind.startswith(("fake_convert_", "both_")):
        f8 = kind.split("_")[-1]
        activation = op.fake_convert(
            x,
            op.constant(np.float32(1.0)),
            op.constant(np.float32(0.0)),
            destination_type=f8,
        )
    elif kind == "fake_quantize":
        lo, hi = op.constant(np.float32(-4.0)), op.constant(np.float32(4.0))
        activation = op.fake_quantize(x, lo, hi, lo, hi, 256)
    if kind.startswith(("weights_", "both_")):
        f8 = getattr(ov.Type, kind.split("_")[-1])
        # An f8 constant (OpenVINO rounds the f32 values to it) and a Convert
        # to f32: how a model stored in FP8 arrives.
        w: Any = op.convert(op.constant(weights, dtype=f8), ov.Type.f32)
    else:
        w = op.constant(weights)
    y = op.convolution(activation, w, [1, 1], [1, 1], [1, 1], [1, 1])
    return ov.Model([y], [x], kind)


def cpu(core: Any, model: Any, feed: np.ndarray) -> np.ndarray:
    compiled = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    return np.asarray(compiled(feed)[0], dtype=np.float64)


def npu(core: Any, model: Any, compiler: str, feed: np.ndarray) -> dict[str, Any]:
    config = {
        "NPU_COMPILER_TYPE": compiler,
        "INFERENCE_PRECISION_HINT": pins.INFERENCE_PRECISION,
        "PERFORMANCE_HINT": pins.PERFORMANCE_HINT,
    }
    if compiler == "PLUGIN":
        config["NPU_PLATFORM"] = pins.PLATFORM
    try:
        compiled = core.compile_model(model, "NPU", config)
    except Exception as exc:  # noqa: BLE001 - the probe's answer
        return {"compiled": False, "error": str(exc).strip().splitlines()[-1][:400]}
    stream = io.BytesIO()
    compiled.export_model(stream)
    blob = stream.getvalue()
    imported = core.import_model(io.BytesIO(blob), "NPU", {})
    request = imported.create_infer_request()
    request.start_async([feed])
    if not request.wait_for(WAIT_MS):
        raise DeviceTimeout(f"no answer from the NPU within {WAIT_MS} ms")
    out = np.array(request.get_output_tensor(0).data, dtype=np.float64, copy=True)
    return {"compiled": True, "blob_bytes": len(blob), "output": out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "p7" / "fp8_probe.json"
    )
    args = parser.parse_args(argv)
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    rng = np.random.default_rng(53)
    weights = rng.normal(scale=0.2, size=(16, 16, 3, 3)).astype(np.float32)
    # Values FP8 cannot hold: uniform in [-3, 3], mostly between grid points.
    feed = rng.uniform(-3.0, 3.0, size=SHAPE).astype(np.float32)
    kinds = [
        "baseline",
        "fake_quantize",
        "fake_convert_f8e4m3",
        "fake_convert_f8e5m2",
        "weights_f8e4m3",
        "weights_f8e5m2",
        "both_f8e4m3",
        "both_f8e5m2",
    ]
    floating = cpu(core, graph("baseline", weights), feed)
    rows: dict[str, Any] = {}
    try:
        for kind in kinds:
            reference = cpu(core, graph(kind, weights), feed)
            row: dict[str, Any] = {
                "cpu_change_from_float_rms": float(
                    np.sqrt(np.mean((reference - floating) ** 2))
                )
            }
            for compiler in device.COMPILER_TYPES:
                result = npu(core, graph(kind, weights), compiler, feed)
                if result["compiled"]:
                    out = result.pop("output")
                    result["rms_to_fp8_graph_on_cpu"] = float(
                        np.sqrt(np.mean((out - reference) ** 2))
                    )
                    result["rms_to_float_graph_on_cpu"] = float(
                        np.sqrt(np.mean((out - floating) ** 2))
                    )
                    if kind.startswith("both_"):
                        # Was only the activation's FakeConvert dropped?
                        weights_only = cpu(
                            core, graph(f"weights_{kind.split('_')[-1]}", weights), feed
                        )
                        result["rms_to_weights_only_graph_on_cpu"] = float(
                            np.sqrt(np.mean((out - weights_only) ** 2))
                        )
                row[compiler] = result
            rows[kind] = row
            print(kind, json.dumps(row), flush=True)
    except DeviceTimeout as exc:
        print(f"the NPU did not answer: {exc}. Stopping.", file=sys.stderr)
        return 3
    sha, dirty = git_state()
    document = {
        "schema": "npu-fp8-probe/1",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": sha,
        "git_dirty": dirty,
        "environment": device.environment(core, "PLUGIN"),
        "graph": "one 3x3 convolution, 16 to 16 channels, 32 x 32, f32 interface",
        "input": "uniform in [-3, 3], seed 53",
        "cpu_reference": "OpenVINO CPU plugin, INFERENCE_PRECISION_HINT f32",
        "probes": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
