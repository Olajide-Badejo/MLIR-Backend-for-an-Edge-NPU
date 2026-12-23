#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Import every suite member and check the reference against onnxruntime.

For each member of `models/suite.json`, from the hash checked cache that
`scripts/fetch_suite.py` fills: import it (which verifies it through
`npu-opt`), count its `npu` ops, run the reference interpreter and
onnxruntime (every graph optimisation off) on one seeded input, and compare
each output against the derived tolerance (ADR 0029).

Writes, with a manifest (law 3):

- `experiments/p3/agreement.json`, one row per member;
- `experiments/reachability/model.json`, the `model` layer's evidence: every
  `npu` op some suite member imports to, with the members that do.

Needs onnx and onnxruntime and a built `npu-opt`, not torch:

    python -I scripts/suite_agreement.py
    python -I scripts/suite_agreement.py --only resnet18 --no-write
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_frontend import agreement, import_model, refexec, tolerances  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.verify import find_tool  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

AGREEMENT = REPO / "experiments" / "p3" / "agreement.json"
MODEL_EVIDENCE = REPO / "experiments" / "reachability" / "model.json"
SCHEMA = "npu-p3-agreement/1"
EVIDENCE_SCHEMA = "npu-reachability-evidence/1"
INPUT_SEED = 20261223


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def _versions() -> dict[str, str]:
    found = {}
    for name in ("onnx", "onnxruntime", "numpy", "ml_dtypes", "protobuf"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def _npu_opt_version() -> str:
    tool = find_tool("npu-opt")
    result = subprocess.run(
        [str(tool), "--version"], capture_output=True, text=True, check=False
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return "; ".join(lines[:3])


def run_member(member: suite.Member, cache: Path) -> dict[str, Any]:
    model = suite.load_verified(member, cache)
    started = time.perf_counter()
    imported = import_model(model)
    imported_at = time.perf_counter()
    inputs = seeded_inputs(model, INPUT_SEED)
    outputs = agreement.compare(model, imported, inputs)
    finished = time.perf_counter()
    counts = imported.op_counts()
    return {
        "group": member.group,
        "export_sha256": member.export_sha256,
        "import": "verified by npu-opt",
        "npu_op_count": sum(counts.values()),
        "npu_ops": dict(sorted(counts.items())),
        "module_bytes": len(imported.text.encode()),
        "import_seconds": round(imported_at - started, 3),
        "reference_and_onnxruntime_seconds": round(finished - imported_at, 3),
        "outputs": [
            {
                "name": out.name,
                "max_abs_error": out.max_abs_error,
                "tolerance_max": out.max_bound,
                "tolerance_median": out.median_bound,
                "max_abs_reference": out.max_abs_reference,
                "worst_error_to_tolerance": out.ratio,
                "passed": out.passed,
            }
            for out in outputs
        ],
        "passed": all(out.passed for out in outputs),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, help="the suite cache")
    parser.add_argument("--only", action="append", help="only these members")
    parser.add_argument(
        "--no-write", action="store_true", help="print the rows, write nothing"
    )
    args = parser.parse_args(argv)
    if args.only and not args.no_write:
        parser.error("--only writes a partial result; add --no-write")

    cache = args.cache or suite.cache_root()
    data = suite.load_manifest()
    rows: dict[str, dict[str, Any]] = {}
    for member in suite.members(data):
        if args.only and member.name not in args.only:
            continue
        row = run_member(member, cache)
        rows[member.name] = row
        worst = max(out["worst_error_to_tolerance"] for out in row["outputs"])
        print(
            f"{member.name:42s} ops {row['npu_op_count']:4d}  import "
            f"{row['import_seconds']:6.2f} s  reference {row['reference_and_onnxruntime_seconds']:6.2f} s"
            f"  worst error/tolerance {worst:.3g}  {'pass' if row['passed'] else 'FAIL'}",
            flush=True,
        )
    failed = [name for name, row in rows.items() if not row["passed"]]
    if args.no_write:
        return 1 if failed else 0

    sha = _git("rev-parse", "--short", "HEAD")
    # The outputs of this script are under experiments/ and are rewritten
    # by it, so they do not make the tree that produced them dirty.
    dirty = bool(_git("status", "--porcelain", "--", ".", ":!experiments"))
    run_manifest = {
        "git_sha": sha + ("-dirty" if dirty else ""),
        "written": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "command": "python -I scripts/suite_agreement.py",
        "suite_manifest": "models/suite.json",
        "suite_manifest_sha256": suite.sha256_file(suite.MANIFEST_PATH),
        "input": f"one standard normal input per graph input, numpy seed {INPUT_SEED}",
        "reference": (
            f"npu_frontend.refexec, float64, {refexec.SAMPLES} Monte Carlo "
            f"samples, seed {refexec.DEFAULT_SEED}"
        ),
        "tolerance": f"{tolerances.CONFIDENCE} x the samples' RMS spread (ADR 0029)",
        "onnxruntime": "CPUExecutionProvider, ORT_DISABLE_ALL",
        "npu_opt": _npu_opt_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": _versions(),
        "device": "not applicable: P3 runs no NPU, driver, compiler or OpenVINO",
    }
    AGREEMENT.parent.mkdir(parents=True, exist_ok=True)
    AGREEMENT.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "manifest": run_manifest,
                "members": rows,
                "summary": {
                    "members": len(rows),
                    "passed": len(rows) - len(failed),
                    "failed": failed,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    exercised: dict[str, list[str]] = {}
    for name, row in rows.items():
        for op in row["npu_ops"]:
            exercised.setdefault(op, []).append(name)
    MODEL_EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_EVIDENCE.write_text(
        json.dumps(
            {
                "schema": EVIDENCE_SCHEMA,
                "layer": "model",
                "written_by": "scripts/suite_agreement.py",
                "git_sha": run_manifest["git_sha"],
                "ops": {
                    op: "imported, verified and checked against onnxruntime in: "
                    + ", ".join(names)
                    for op, names in sorted(exercised.items())
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(rows) - len(failed)} of {len(rows)} members agree; wrote {AGREEMENT}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
