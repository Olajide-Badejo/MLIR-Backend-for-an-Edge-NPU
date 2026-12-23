#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P4: how the NPU accumulates an f16 contraction (ADR 0036).

Runs every probe of `npu_compile.accumulation` through the whole pipeline
(import, -O0, serialize, compile offline with npu-compile's pins, then
npu-run and OpenVINO on the NPU, which must agree bitwise), and records per
probe which hypotheses about the summation the device's bits match.

    python scripts/accumulation_study.py [--json PATH] [--work DIR]

Exit status: 0 the study ran and every f16 accumulation hypothesis is
refuted by some pattern of every contraction probe; 1 it ran and one is not
refuted (the dialect's semantics would need revisiting); 2 no NPU or no
tools; 3 the NPU did not answer within a timeout.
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

from npu_compile import accumulation, pins  # noqa: E402
from npu_compile.device import DeviceTimeout, run_model  # noqa: E402
from npu_compile.pipeline import environment  # noqa: E402
from npu_frontend.verify import find_tool  # noqa: E402

SCHEMA = "npu-accumulation-study/1"
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3

#: The probes whose op is a contraction: the dialect semantics ADR 0036 fixes.
CONTRACTIONS = (
    "MatMul",
    "Convolution",
    "GroupConvolution",
    "ScaledDotProductAttention",
)


def git(*args: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def verdict(probe: accumulation.Probe, result: dict[str, Any]) -> dict[str, Any]:
    hypotheses = result["hypotheses"]
    patterns = {p["name"]: p for p in result["patterns"]}
    consistent = [h for h, r in hypotheses.items() if r["matches"] == r["of"]]
    refuted_f16 = {
        h: hypotheses[h]["mismatched_patterns"] for h in accumulation.F16_ACCUMULATION
    }

    def exact_where(name: str) -> bool | None:
        pattern = patterns.get(name)
        return None if pattern is None else pattern["measured"] == pattern["exact"]

    rounding = [p for n, p in patterns.items() if n.startswith("round_")]
    finite = [
        p
        for p in result["patterns"]
        if np.isfinite(p["measured"]) and p["name"] != "wide"
    ]
    return {
        # How far from the exact sum, in units of an accumulation's error
        # scale `u * sum |terms|`: a few f32 units is an f32 accumulator; an
        # f16 one would be thousands of f32 units.
        "max_error_units_f32": max(p["error_units_f32"] for p in finite),
        "max_error_units_f16": max(p["error_units_f16"] for p in finite),
        "consistent_hypotheses": consistent,
        "f16_accumulation_refuted": all(bool(v) for v in refuted_f16.values()),
        "f16_refuted_by": refuted_f16,
        "products_exact": exact_where("exact_products"),
        "wide_sum_exact": exact_where("wide"),
        "subnormal_results_kept": (
            all(
                patterns[n]["measured"] == patterns[n]["exact"]
                for n in ("subnormal_sum", "subnormal_weight")
            )
            if "subnormal_sum" in patterns
            else None
        ),
        "result_rounded_to_f16_nearest_even": (
            all(p["measured"] == p["predicted"]["exact_then_f16"] for p in rounding)
            if rounding
            else None
        ),
        "result_written_in_f32": (
            all(p["measured"] == p["exact"] for p in rounding) if rounding else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--json", type=Path, default=REPO / "experiments" / "p4" / "accumulation.json"
    )
    parser.add_argument("--work", type=Path)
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

    results = []
    with tempfile.TemporaryDirectory(prefix="npu-accumulation-") as temporary:
        work = args.work or Path(temporary)
        for probe in accumulation.probes():
            try:
                run = run_model(core, probe.model, probe.inputs, work, probe.name)
            except DeviceTimeout as exc:
                print(
                    f"{probe.name}: the NPU did not answer: {exc}. Stopping; "
                    "nothing is done to the device.",
                    file=sys.stderr,
                )
                return EXIT_TIMEOUT
            measured = probe.read(run.outputs[0].astype(np.float64))
            result = accumulation.classify(probe, measured)
            entry = {
                "name": probe.name,
                "op": probe.op,
                "patterns_count": len(probe.patterns),
                "npu_run_equals_openvino_bitwise": run.bitwise,
                "xml_sha256": run.xml_sha256,
                "blob_sha256": run.blob_sha256,
                "verdict": verdict(probe, result),
                **result,
            }
            results.append(entry)
            v = entry["verdict"]
            print(
                f"{probe.name}: f16 accumulation refuted: {v['f16_accumulation_refuted']}; "
                f"consistent: {', '.join(v['consistent_hypotheses']) or 'none'}"
            )

    contractions = [r for r in results if r["op"] in CONTRACTIONS]
    report = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "environment": environment(core, pins.COMPILER_TYPE),
        "pins": {
            "compiler_type": pins.COMPILER_TYPE,
            "platform": pins.PLATFORM,
            "inference_precision_hint": pins.INFERENCE_PRECISION,
            "performance_hint": pins.PERFORMANCE_HINT,
        },
        "hypotheses": list(accumulation.HYPOTHESES),
        "probes": results,
        "bitwise_everywhere": all(
            r["npu_run_equals_openvino_bitwise"] for r in results
        ),
        "f16_accumulation_refuted_for_every_contraction": all(
            r["verdict"]["f16_accumulation_refuted"] for r in contractions
        ),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    ok = (
        report["bitwise_everywhere"]
        and report["f16_accumulation_refuted_for_every_contraction"]
    )
    return EXIT_OK if ok else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
