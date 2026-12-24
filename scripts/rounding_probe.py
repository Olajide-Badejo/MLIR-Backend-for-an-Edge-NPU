# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""How the NPU rounds a tie in an activation quantizer (ADR 0024's TO VERIFY).

    python scripts/rounding_probe.py [--out experiments/p7/rounding_probe.json]

ONNX's QuantizeLinear rounds half to even; OpenVINO's FakeQuantize
specification does not say how a tie rounds. The graph is the -O0
lowering of one quantized 1x1 convolution (ADR 0038): an activation
FakeQuantize with scale 1 and zero point 0 (limits -128 and 127, 256
levels), then a convolution whose weight is the int8 constant 1 (Convert,
Multiply by 1), so that the output is the quantized integer itself, which
f16 holds exactly. The weights are int8 so that the quantizer is part of an
int8 convolution and is applied (D-0080). The inputs are the ties -3.5 to
3.5 and, as controls, values a quarter away from them. Both compiler types.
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

WAIT_MS = 10_000
TIES = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
CONTROLS = [t + d for t in TIES for d in (-0.25, 0.25)]


def model(values: int) -> Any:
    import openvino as ov
    import openvino.opset13 as op  # type: ignore[import-untyped]

    x = op.parameter([1, 1, 1, values], ov.Type.f32, name="x")
    xh = op.convert(x, ov.Type.f16)
    lo = op.constant(np.float16(-128.0))
    hi = op.constant(np.float16(127.0))
    q = op.fake_quantize(xh, lo, hi, lo, hi, 256)
    w = op.constant(np.ones((1, 1, 1, 1), np.int8))
    wf = op.multiply(op.convert(w, ov.Type.f16), op.constant(np.float16(1.0)))
    y = op.convolution(q, wf, [1, 1], [0, 0], [0, 0], [1, 1])
    return ov.Model([op.convert(y, ov.Type.f32)], [x], "tie")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "p7" / "rounding_probe.json"
    )
    args = parser.parse_args(argv)
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    values = np.array(TIES + CONTROLS, np.float32)
    feed = values.reshape(1, 1, 1, -1)
    results: dict[str, Any] = {}
    for compiler in device.COMPILER_TYPES:
        config = {
            "NPU_COMPILER_TYPE": compiler,
            "INFERENCE_PRECISION_HINT": pins.INFERENCE_PRECISION,
            "PERFORMANCE_HINT": pins.PERFORMANCE_HINT,
        }
        if compiler == "PLUGIN":
            config["NPU_PLATFORM"] = pins.PLATFORM
        compiled = core.compile_model(model(len(values)), "NPU", config)
        stream = io.BytesIO()
        compiled.export_model(stream)
        imported = core.import_model(io.BytesIO(stream.getvalue()), "NPU", {})
        request = imported.create_infer_request()
        request.start_async([feed])
        if not request.wait_for(WAIT_MS):
            raise DeviceTimeout(f"no answer from the NPU within {WAIT_MS} ms")
        out = np.array(request.get_output_tensor(0).data, dtype=np.float64).ravel()
        ties = out[: len(TIES)]
        even = np.round(np.array(TIES))  # numpy rounds half to even
        away = np.sign(TIES) * np.floor(np.abs(TIES) + 0.5)
        up = np.floor(np.array(TIES) + 0.5)
        results[compiler] = {
            "ties_in": TIES,
            "ties_out": ties.tolist(),
            "controls_in": CONTROLS,
            "controls_out": out[len(TIES) :].tolist(),
            "controls_round_to_nearest": bool(
                np.array_equal(out[len(TIES) :], np.round(np.array(CONTROLS)))
            ),
            "half_to_even": bool(np.array_equal(ties, even)),
            "half_away_from_zero": bool(np.array_equal(ties, away)),
            "half_up": bool(np.array_equal(ties, up)),
        }
        print(compiler, json.dumps(results[compiler]), flush=True)
    sha, dirty = git_state()
    document = {
        "schema": "npu-rounding-probe/1",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": sha,
        "git_dirty": dirty,
        "environment": device.environment(core, "PLUGIN"),
        "graph": "f16 FakeQuantize (limits -128, 127, 256 levels), 1x1 conv with "
        "int8 weight 1; output = the quantized integer",
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
