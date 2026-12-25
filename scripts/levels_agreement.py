#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Every suite member at -O0, -O1 and -O2 on the NPU, checked twice (P8).

    python scripts/levels_agreement.py run --work DIR [--members a,b]
        [--levels O0,O1,O2]
    python scripts/levels_agreement.py summary [--check]

The definition of done, item 1 (spec Section 21): every member runs on the
NPU at all three levels and is checked against both references within its
precision's tolerance. For each member and level (``npu_compile.levels``,
with the member's compiler type at every level):

1. npu-compile at that level, offline for PLUGIN, on the device for DRIVER.
   A build the level quantizes is refused unless its D-0080 guard report
   (``experiments/p8/guard/<member>-O2-<compiler>.json``) passed for the
   same module and blob (ADR 0050): no number exists for an INT8 model
   whose quantizers were not shown applied.
2. The blob through npu-run and through OpenVINO, which must agree bitwise
   (ADR 0021), on the member's seeded input.
3. The NPU's output against the **reference interpreter** on the level's
   npu module (after the level's own passes, before its lowering: the
   imported module at -O0 and -O1, the rewritten and quantized one at
   -O2), and against **onnxruntime** on the member's ONNX file, or for a
   quantized build on the QDQ model equal to the quantized module
   (``npu_quant.qdq_export``), each under the derived tolerance of ADR
   0037, INT8 aware where quantized (ADR 0038), as ``npu_agreement.py``
   checks -O0.

Writes ``experiments/p8/levels/<member>.json``; ``summary`` builds
``experiments/p8/levels/summary.json`` (the 38 by 3 table) from those files
alone, and ``--check`` recomputes it (CI does too). A member that fails at a
level is a defect, never a skip. Every device wait has a timeout; a timeout
stops the run (exit 3) and nothing is done to the device.

Exit status: 0 every check passed; 1 a check failed or a build was refused;
2 no NPU or no tools; 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench.results import git_state  # noqa: E402
from npu_compile import levels  # noqa: E402
from npu_compile.device import (  # noqa: E402
    DeviceTimeout,
    bitwise_equal,
    run_npu_run,
    run_openvino,
)
from npu_compile.pipeline import LEVELS, compile_onnx, sha256_file  # noqa: E402
from npu_frontend import refexec, tolerances  # noqa: E402
from npu_frontend.agreement import run_onnxruntime  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant.qdq_export import qdq_model  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-levels-agreement/1"
SUMMARY_SCHEMA = "npu-levels-agreement-summary/1"
OUT = REPO / "experiments" / "p8" / "levels"
GUARD = REPO / "experiments" / "p8" / "guard"
#: Timed npu-run runs per build, after one warmup: enough to show the output
#: is the same every run; timing is the ablation's (P5 protocol).
ITERATIONS = 5
EXIT_OK, EXIT_FAILED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3


class Refused(RuntimeError):
    pass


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


def check_level(
    core: Any, member: suite.Member, level: str, work: Path
) -> dict[str, Any]:
    name = member.name
    out = work / name / level
    out.mkdir(parents=True, exist_ok=True)
    compiler = levels.compiler_type(name)
    optimization = levels.optimization(name, level)
    model = suite.load_verified(member, suite.cache_root())
    manifest = compile_onnx(
        member.onnx_path(suite.cache_root()),
        out,
        name=name,
        mode="offline" if compiler == "PLUGIN" else "device",
        compiler_type=compiler,
        repeats=0,
        optimization=optimization,
    )
    guard_record = None
    if optimization.quantization is not None:
        path = GUARD / f"{name}-{level}-{compiler}.json"
        if not path.is_file():
            raise Refused(f"{name} at {level}: no D-0080 guard report {path.name}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report["passed"]:
            raise Refused(f"{name} at {level}: {path.name} did not pass")
        if report["blob"]["sha256"] != manifest["blob"]["sha256"]:
            raise Refused(f"{name} at {level}: the blob is not the one guarded")
        guard_record = {
            "report": f"experiments/p8/guard/{path.name}",
            "blob_sha256": report["blob"]["sha256"],
        }

    inputs = seeded_inputs(model)
    npu_text = (out / f"{name}.npu.mlir").read_text(encoding="utf-8")
    function = read_function(verify(npu_text).generic)
    argument_names = manifest["interface"]["inputs"]
    result_names = manifest["interface"]["outputs"]
    feed_paths = {}
    for key, array in inputs.items():
        feed_paths[key] = out / f"input_{key}.npy"
        np.save(feed_paths[key], array)
    blob_path = out / f"{name}.blob"
    npu_outputs, npu_report = run_npu_run(
        blob_path, feed_paths, out / "npu_run", iterations=ITERATIONS
    )
    feed = [inputs[n] for n in argument_names]
    ov_outputs = run_openvino(core, blob_path.read_bytes(), feed)
    per_run = npu_report.get("output_hashes_per_run", [])

    start = time.perf_counter()
    on_npu = refexec.execute(function, feed, arithmetic=tolerances.NPU_O0)
    by_onnxruntime = refexec.execute(function, feed)
    reference_s = time.perf_counter() - start
    ort_model = (
        model if optimization.quantization is None else qdq_model(model, function)
    )
    ort = run_onnxruntime(ort_model, inputs)
    outputs = []
    for index, result_name in enumerate(result_names):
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
            }
        )
    checks = {
        "npu_run_equals_openvino_bitwise": bitwise_equal(npu_outputs, ov_outputs),
        "npu_run_deterministic": len(per_run) > 0
        and len({tuple(r) for r in per_run}) == 1,
        "within_tolerance_vs_reference": all(
            o["vs_reference_interpreter"]["passed"] for o in outputs
        ),
        "within_tolerance_vs_onnxruntime": all(
            o["vs_onnxruntime"]["passed"] for o in outputs
        ),
    }
    return {
        "level": level,
        "variant": levels.variant(level),
        "optimization": optimization.record(),
        "precision": levels.precision(name, optimization, npu_text),
        "compiler_type": compiler,
        "onnxruntime_model": (
            "the member's ONNX file"
            if optimization.quantization is None
            else "the QDQ model equal to the quantized module (npu_quant.qdq_export)"
        ),
        "guard": guard_record,
        "ir": manifest["ir"],
        "blob": manifest["blob"],
        "environment": manifest["environment"],
        "npu_ops": sorted({op.name for op in function.operations}),
        "npu_op_count": len(function.operations),
        "outputs": outputs,
        "reference_interpreter_s": round(reference_s, 1),
        "checks": checks,
        "passed": all(checks.values()),
    }


def run(args: argparse.Namespace) -> int:
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    every = {m.name: m for m in suite.members(suite.load_manifest())}
    names = args.members.split(",") if args.members else list(every)
    status = EXIT_OK
    for name in names:
        member = every[name]
        target = OUT / f"{name}.json"
        document: dict[str, Any] = (
            json.loads(target.read_text(encoding="utf-8"))
            if target.is_file()
            else {"schema": SCHEMA, "member": name, "group": member.group, "levels": {}}
        )
        for level in args.levels.split(","):
            start = time.perf_counter()
            try:
                record = check_level(core, member, level, args.work)
            except Refused as exc:
                print(f"refused: {exc}", file=sys.stderr)
                return EXIT_FAILED
            except DeviceTimeout as exc:
                print(
                    f"the NPU did not answer: {exc}. Stopping; nothing is done "
                    "to the device.",
                    file=sys.stderr,
                )
                return EXIT_TIMEOUT
            sha, dirty = git_state()
            record["manifest"] = {
                "git_sha": sha,
                "git_dirty": dirty,
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                    timespec="seconds"
                ),
            }
            document["model_sha256"] = suite.sha256_file(
                member.onnx_path(suite.cache_root())
            )
            document["levels"][level] = record
            ratios = [
                max(
                    o["vs_reference_interpreter"]["ratio"], o["vs_onnxruntime"]["ratio"]
                )
                for o in record["outputs"]
            ]
            print(
                f"{name} {level} {record['precision']} {record['compiler_type']}: "
                f"passed {record['passed']} (worst ratio {max(ratios):.3g}, "
                f"{record['npu_op_count']} npu ops, "
                f"{time.perf_counter() - start:.0f} s)",
                flush=True,
            )
            if not record["passed"]:
                status = EXIT_FAILED
        OUT.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(document, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return status


def summary_document() -> dict[str, Any]:
    """The 38 by 3 table from the per member files alone."""
    rows = {}
    for path in sorted(OUT.glob("*.json")):
        if path.name == "summary.json":
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        row = {}
        for level, record in sorted(document["levels"].items()):
            ratio_ref = max(
                o["vs_reference_interpreter"]["ratio"] for o in record["outputs"]
            )
            ratio_ort = max(o["vs_onnxruntime"]["ratio"] for o in record["outputs"])
            row[level] = {
                "precision": record["precision"],
                "compiler_type": record["compiler_type"],
                "passed": record["passed"],
                "worst_ratio_vs_reference": round(ratio_ref, 4),
                "worst_ratio_vs_onnxruntime": round(ratio_ort, 4),
                "npu_op_count": record["npu_op_count"],
                "blob_sha256": record["blob"]["sha256"],
                "guarded": record["guard"] is not None,
            }
        rows[document["member"]] = {"group": document["group"], "levels": row}
    every = [row["levels"].get(level) for row in rows.values() for level in LEVELS]
    return {
        "schema": SUMMARY_SCHEMA,
        "members": rows,
        "cells": sum(1 for cell in every if cell is not None),
        "cells_passed": sum(1 for cell in every if cell is not None and cell["passed"]),
        "file_sha256": {
            p.name: sha256_file(p)
            for p in sorted(OUT.glob("*.json"))
            if p.name != "summary.json"
        },
    }


def summary(args: argparse.Namespace) -> int:
    target = OUT / "summary.json"
    text = json.dumps(summary_document(), indent=1, sort_keys=True) + "\n"
    if args.check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print("summary: identical" if same else "summary: DIFFERS")
        return EXIT_OK if same else EXIT_FAILED
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(REPO).as_posix()}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--work", type=Path, required=True)
    one.add_argument("--members")
    one.add_argument("--levels", default="O0,O1,O2")
    total = commands.add_parser("summary")
    total.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else summary(args)


if __name__ == "__main__":
    sys.exit(main())
