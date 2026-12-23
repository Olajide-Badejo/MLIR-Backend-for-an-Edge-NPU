#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P4: the NPU's own f16 kernels, measured for the FP16 tolerance (ADR 0037).

Runs the probes of `npu_compile.kernel_error` through the whole pipeline
(import, -O0, serialize, compile offline with npu-compile's pins, then
npu-run and OpenVINO on the NPU, which must agree bitwise) and records:

- the worst error of each elementwise transcendental kernel, in units of
  `u * max(|x|, 1)`, which sets `tolerances.NPU_ELEMENTARY_ERROR`;
- the worst relative error of the softmax inside attention, in units of
  `u * p`, which sets `tolerances.NPU_SOFTMAX_ERROR`;
- what happens below f16's normal range, from f32 and from f16 inputs,
  which sets `tolerances.NPU_ENTRY_FLUSH`;
- the layer norm (MVN) against the reference interpreter's NPU tolerance;
- the FakeQuantize grid the NPU quantizes on, against ONNX's and the f16
  limit grid's (ADR 0037), and D-0080's standalone reproducer.

    python scripts/npu_kernel_error.py [--json PATH] [--work DIR] [--check]

With ``--check`` nothing is written: the measurement is compared with the
constants in `tolerances.py` (what `test_tolerance_constants.py` runs on a machine with the NPU).

Exit status: 0 measured, and every measurement is within its constant; 1 a
constant is exceeded; 2 no NPU or no tools; 3 the NPU did not answer within
a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_compile import kernel_error, pins  # noqa: E402
from npu_compile.device import DeviceTimeout, run_model  # noqa: E402
from npu_compile.pipeline import environment  # noqa: E402
from npu_frontend import import_model, refexec, tolerances  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import find_tool  # noqa: E402

SCHEMA = "npu-kernel-error/1"
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3


def git(*args: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def derived_constant(measured: float) -> float:
    """The rule of ADR 0029: the maximum, doubled, rounded up to a power of 2."""
    return float(2.0 ** np.ceil(np.log2(2.0 * measured))) if measured > 0 else 0.0


def measure(core: Any, work: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"bitwise": {}}

    def run(model: Any, inputs: dict[str, np.ndarray], name: str) -> np.ndarray:
        result = run_model(core, model, inputs, work, name)
        out["bitwise"][name] = result.bitwise
        return result.outputs[0].astype(np.float64)

    x = kernel_error.elementary_inputs()
    elementary = {}
    for op in kernel_error.ELEMENTARY:
        model = kernel_error.elementary_model(op, x.size)
        y = run(model, {"x": x.astype(np.float32).reshape(1, -1)}, f"elementary_{op}")
        elementary[op] = kernel_error.elementary_error(op, x, y)
    worst = max(e["max_units"] for e in elementary.values())
    out["elementary"] = {
        "ops": elementary,
        "max_units": worst,
        "derived_constant": derived_constant(worst),
        "constant": tolerances.NPU_ELEMENTARY_ERROR,
    }

    probe = kernel_error.softmax_probe()
    y = run(probe.model, probe.inputs, "softmax")
    softmax = kernel_error.softmax_error(probe, y)
    softmax["derived_constant"] = derived_constant(softmax["max_units_normal"])
    softmax["constant"] = tolerances.NPU_SOFTMAX_ERROR
    softmax["floor_constant"] = tolerances.NPU_SOFTMAX_FLOOR
    out["softmax"] = softmax

    flushes: dict[str, Any] = {}
    for element in ("f32", "f16"):
        model, inputs = kernel_error.underflow_probe(element)
        y = run(model, inputs, f"underflow_{element}")
        flushes[element] = kernel_error.underflow(inputs, y)
    flushes["entry_flush_constant"] = tolerances.NPU_ENTRY_FLUSH
    out["underflow"] = flushes

    model, inputs = kernel_error.layer_norm_probe()
    y = run(model, inputs, "layer_norm")
    imported = import_model(model)
    (bounded,) = refexec.execute(
        read_function(imported.generic), [inputs["x"]], arithmetic=tolerances.NPU_O0
    )
    measured = tolerances.compare(
        y.reshape(bounded.value.shape), bounded.value, bounded.error
    )
    error = np.abs(y.reshape(bounded.value.shape) - bounded.value)
    rows = error.reshape(-1, error.shape[-1]).max(axis=-1)
    out["layer_norm"] = {
        "offsets": list(kernel_error.LAYER_NORM_OFFSETS),
        "max_abs_error_per_row": [float(r) for r in rows],
        "vs_npu_tolerance": {
            k: (v if isinstance(v, bool) else float(v)) for k, v in measured.items()
        },
    }

    quantizers = {}
    for case in kernel_error.QUANTIZERS:
        model, inputs = kernel_error.quantizer_probe(case)
        y = run(model, inputs, f"fake_quantize_{case.name}")
        quantizers[case.name] = kernel_error.quantizer_levels(case, y)
    out["fake_quantize"] = quantizers

    model, x_alone = kernel_error.standalone_quantizer_model()
    y = run(model, {"x": x_alone}, "fake_quantize_alone")
    s = np.float32(4.0 / 127.0)
    onnx_value = np.clip(np.rint(x_alone.astype(np.float64) / s), -128, 127) * s
    out["fake_quantize_alone"] = {
        "defect": "D-0080",
        "inputs": [float(v) for v in x_alone.reshape(-1)],
        "measured": [float(v) for v in y.reshape(-1)],
        "onnx": [float(v) for v in onnx_value.reshape(-1)],
        "measured_equals_input": bool(np.all(y.reshape(-1) == x_alone.reshape(-1))),
    }
    return out


def within_constants(result: dict[str, Any]) -> list[str]:
    failures = []
    if result["elementary"]["max_units"] > tolerances.NPU_ELEMENTARY_ERROR:
        failures.append("elementary")
    if result["softmax"]["max_units_normal"] > tolerances.NPU_SOFTMAX_ERROR:
        failures.append("softmax")
    if result["softmax"]["max_abs_error_below_normal"] > tolerances.NPU_SOFTMAX_FLOOR:
        failures.append("softmax floor")
    # The entry Convert may flush below the constant and loses no more; f16
    # arithmetic keeps gradual underflow, as refexec's UNDERFLOW assumes.
    underflow = result["underflow"]
    if underflow["f32"]["max_abs_input_lost"] > tolerances.NPU_ENTRY_FLUSH:
        failures.append("entry flush")
    if (
        underflow["f16"]["subnormal_inputs_flushed"]
        or underflow["f16"]["max_abs_product_error"] > tolerances.UNDERFLOW["f16"]
        or underflow["f32"]["max_abs_product_error"] > tolerances.UNDERFLOW["f16"]
    ):
        failures.append("gradual underflow")
    if not result["layer_norm"]["vs_npu_tolerance"]["passed"]:
        failures.append("layer_norm")
    for name, case in result["fake_quantize"].items():
        for channel in case["channels"]:
            if channel["measured_differs_from_f16_grid_inside_except_ties"]:
                failures.append(f"fake_quantize {name}")
                break
    if not all(result["bitwise"].values()):
        failures.append("bitwise")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p4" / "kernel_error.json"
    )
    parser.add_argument("--work", type=Path)
    parser.add_argument("--check", action="store_true")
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

    with tempfile.TemporaryDirectory(prefix="npu-kernel-error-") as temporary:
        try:
            result = measure(core, args.work or Path(temporary))
        except DeviceTimeout as exc:
            print(
                f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
    failures = within_constants(result)
    print(
        f"elementary {result['elementary']['max_units']:.3f} "
        f"(constant {tolerances.NPU_ELEMENTARY_ERROR}); softmax "
        f"{result['softmax']['max_units_normal']:.3f} (constant "
        f"{tolerances.NPU_SOFTMAX_ERROR}); layer norm ratio "
        f"{result['layer_norm']['vs_npu_tolerance']['ratio']:.3f}; "
        f"{'within every constant' if not failures else 'EXCEEDED: ' + ', '.join(failures)}"
    )
    if not args.check:
        report = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "environment": environment(core, pins.COMPILER_TYPE),
            **result,
            "within_constants": not failures,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    return EXIT_OK if not failures else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
