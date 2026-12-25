#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The mixed precision policy of -O2: which ops stay float (ADR 0057).

    python scripts/mixed_precision.py sensitivity --members a,b --work DIR [--jobs N]
    python scripts/mixed_precision.py candidates [--check]
    python scripts/mixed_precision.py policy [--check]

The rule, fixed before any ImageNetV2 run of a changed model (ADR 0057):

1. **Sensitivity** (`sensitivity`, no device). For every activation
   quantizer of the member's -O2 build without the policy
   (``O2-no-mixed-precision``: the hard sigmoid fold, then the headline
   configuration), the output SQNR in dB against the same build in float
   (``O2-no-quantize``), with only that quantizer applied and every weight
   float, in the reference interpreter (float64, exact), on the 16 SQNR
   inputs of ``scripts/sqnr.py``: selection split positions 0, 32, ..., 480
   for a trained member, seeded inputs 8000 to 8015 for a synthetic one.
   The ranges themselves are the P7 calibration's, from the calibration
   split. Writes ``experiments/p8/mixed_precision/<member>.json``.
2. **Candidates** (`candidates`). The quantizers whose SQNR alone is below
   ``THRESHOLD_DB`` (20 dB, ADR 0055's culprit threshold), lowest first.
   Each is removed by keeping every contraction that reads it in float
   (its weights too), while the kept contractions number at most
   ``BUDGET`` (10 percent) of the member's quantized contractions, rounded
   down, and at least one. Writes ``policy.json`` with the candidates.
3. **Acceptance** (`policy`). A trained member keeps its candidates only if
   its guarded -O2 build with them gets more of the 500 selection images
   right (top-1, on the NPU) than its guarded build without them (the
   runs are kept under ``experiments/p8/mixed_precision/acceptance/``). Where the -O2 build without
   them fails its guard, so that no number of it exists, the guarded build
   without them is P7's headline build (byte identical to -O2 without the
   fold and the policy, D-0099); this case was added after the rule,
   when it happened, and ADR 0057 says so. A synthetic member, which has
   no labels, keeps them only if the computed output SQNR rises. Otherwise
   its policy is empty. Rewrites ``policy.json``, final.

No step reads an ImageNetV2 image or result. ``--check`` recomputes the
file and compares; CI does the same.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

import sqnr as sqnr_script  # noqa: E402
from npu_bench.results import git_state  # noqa: E402
from npu_compile import levels  # noqa: E402
from npu_compile.pipeline import build_ir, sha256_file  # noqa: E402
from npu_frontend import refexec  # noqa: E402
from npu_frontend.mlir_reader import Function, read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import accuracy, audit  # noqa: E402

OUT: Final[Path] = REPO / "experiments" / "p8" / "mixed_precision"
POLICY: Final[Path] = OUT / "policy.json"
#: The selection runs step 3 compared, copied from
#: ``experiments/p8/accuracy/selection/`` when the policy was decided: a
#: rejected member's -O2 changes with the decision, and its later -O2 runs
#: replace the file there. Guard reports that were replaced the same way are
#: kept under ``acceptance/guard/``.
SELECTION: Final[Path] = REPO / "experiments" / "p8" / "mixed_precision" / "acceptance"
GUARD: Final[Path] = REPO / "experiments" / "p8" / "guard"
P7_SELECTION: Final[Path] = REPO / "experiments" / "p7" / "accuracy" / "selection"
SENSITIVITY_SCHEMA: Final[str] = "npu-mixed-precision-sensitivity/1"
POLICY_SCHEMA: Final[str] = "npu-mixed-precision-policy/1"
#: A quantizer whose output SQNR alone is below this is a candidate (ADR 0055).
THRESHOLD_DB: Final[float] = 20.0
#: At most this share of a member's quantized contractions is kept float.
BUDGET: Final[float] = 0.10
TRAINED: Final[tuple[str, ...]] = sqnr_script.TRAINED
SYNTHETIC: Final[tuple[str, ...]] = sqnr_script.SYNTHETIC
RULE: Final[str] = (
    "sensitivity: output SQNR with one activation quantizer alone, weights "
    "float, against the float -O2 build, reference interpreter, the 16 SQNR "
    "inputs; candidates: below 20 dB, lowest first, every contraction reading "
    "one kept float, at most 10 percent of the quantized contractions "
    "(at least 1); acceptance: more top-1 correct on the 500 selection "
    "images on the NPU than without (trained), or a higher computed output "
    "SQNR (synthetic); otherwise empty"
)


def write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def build(member: str, work: Path, without: tuple[str, ...]) -> tuple[Path, Function]:
    """The member's -O2 module with the pieces in ``without`` off, and its
    function for the reference interpreter."""
    name = levels.variant("O2", without)
    ir = build_ir(
        sqnr_script.model_of(member),
        work / member / name,
        member,
        optimization=levels.optimization(member, "O2", without),
    )
    return ir.npu, read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)


def output(function: Function, feeds: list[list[np.ndarray]]) -> np.ndarray:
    return np.concatenate(
        [
            np.concatenate(
                [np.ravel(r.value) for r in refexec.execute(function, f, samples=0)]
            )
            for f in feeds
        ]
    )


def consumers(function: Function, pair: audit.Pair) -> list[str]:
    """The ONNX names of the contractions that read a pair's dequantize."""
    return sorted(
        op.location
        for op in function.operations
        if op.name in audit.CONTRACTIONS and pair.dequantize.result in op.operands
    )


#: A worker's modules, inputs and reference, built once per member.
_CACHE: dict[tuple[str, str], tuple[Function, Function, Any, np.ndarray]] = {}


def alone_job(task: tuple[str, str, str]) -> tuple[str, float | None]:
    """One quantizer's SQNR alone (a worker)."""
    member, work_text, name = task
    key = (member, work_text)
    if key not in _CACHE:
        work = Path(work_text) / f"worker-{os.getpid()}"
        _, float_fn = build(member, work, ("quantize",))
        _, quantized = build(member, work, ("mixed_precision",))
        feeds = sqnr_script.inputs_of(member)
        _CACHE[key] = (float_fn, quantized, feeds, output(float_fn, feeds))
    float_fn, quantized, feeds, reference = _CACHE[key]
    one = audit.variant(quantized, float_fn, activations={name}, float_weights=[])
    return name, sqnr_script.sqnr_db(reference, output(one, feeds))


def sensitivity(args: argparse.Namespace) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for member in args.members.split(","):
        float_path, float_fn = build(member, args.work, ("quantize",))
        quantized_path, quantized = build(member, args.work, ("mixed_precision",))
        feeds = sqnr_script.inputs_of(member)
        reference = output(float_fn, feeds)
        pairs = audit.activation_pairs(quantized)
        whole = sqnr_script.sqnr_db(reference, output(quantized, feeds))
        tasks = [(member, str(args.work), p.name) for p in pairs]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            alone = dict(pool.map(alone_job, tasks))
        contractions = [
            op.location for op in quantized.operations if op.name in audit.CONTRACTIONS
        ]
        quantized_contractions = sorted(
            {c for p in pairs for c in consumers(quantized, p)}
        )
        sha, dirty = git_state()
        document = {
            "schema": SENSITIVITY_SCHEMA,
            "member": member,
            "config": levels.headline()[member],
            "compiler_type": levels.compiler_type(member),
            "float_module_sha256": sha256_file(float_path),
            "quantized_module_sha256": sha256_file(quantized_path),
            "calibration_sha256": sha256_file(levels.CALIBRATION / f"{member}.json"),
            "inputs": (
                f"selection split positions {list(sqnr_script.IMAGES)}"
                if member in TRAINED
                else f"seeded inputs {list(sqnr_script.SEEDS)}"
            ),
            "reference": "the float -O2 module, reference interpreter, float64",
            "output_db": whole,
            "contractions": len(contractions),
            "quantized_contractions": quantized_contractions,
            "quantizers": [
                {
                    "name": p.name,
                    "consumers": consumers(quantized, p),
                    "alone_db": alone[p.name],
                }
                for p in pairs
            ],
            "manifest": {
                "git_sha": sha,
                "git_dirty": dirty,
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                    timespec="seconds"
                ),
            },
        }
        write(OUT / f"{member}.json", document)
        low = sorted(
            (q for q in document["quantizers"] if q["alone_db"] is not None),
            key=lambda q: q["alone_db"],
        )[:5]
        print(
            f"{member}: whole {whole} dB; lowest "
            + ", ".join(f"{q['name']} {q['alone_db']}" for q in low),
            flush=True,
        )
    return 0


def candidates_of(document: dict[str, Any]) -> dict[str, Any]:
    """Step 2 of the rule on one sensitivity file."""
    quantized = document["quantized_contractions"]
    budget = max(1, math.floor(BUDGET * len(quantized)))
    ranked = sorted(
        (
            q
            for q in document["quantizers"]
            if q["alone_db"] is not None and q["alone_db"] < THRESHOLD_DB
        ),
        key=lambda q: (q["alone_db"], q["name"]),
    )
    kept: list[str] = []
    removed: list[str] = []
    for q in ranked:
        extra = [c for c in q["consumers"] if c not in kept]
        if len(kept) + len(extra) > budget:
            continue
        kept += extra
        removed.append(q["name"])
    return {
        "budget": budget,
        "below_threshold": [q["name"] for q in ranked],
        "quantizers_removed": removed,
        "keep_float": sorted(kept),
    }


def members_with_sensitivity() -> list[str]:
    return sorted(p.stem for p in OUT.glob("*.json") if p.name != POLICY.name)


def candidates_document() -> dict[str, Any]:
    members = {}
    for member in members_with_sensitivity():
        document = read(OUT / f"{member}.json")
        members[member] = {
            "config": document["config"],
            "sensitivity_sha256": sha256_file(OUT / f"{member}.json"),
            **candidates_of(document),
            "status": "candidate",
        }
    return {
        "schema": POLICY_SCHEMA,
        "rule": RULE,
        "threshold_db": THRESHOLD_DB,
        "budget_share": BUDGET,
        "stage": "candidates",
        "members": members,
    }


def selection_correct(member: str, variant: str) -> int | None:
    """Top-1 correct of the member's guarded -O2 variant on the selection
    split, or None if it was not measured."""
    compiler = levels.compiler_type(member)
    name = variant if compiler == "PLUGIN" else f"{variant}-{compiler}"
    path = SELECTION / f"{member}-{name}.json"
    if not path.is_file():
        return None
    ranks = read(path)["ranks"]
    return int(accuracy.accuracy(ranks, 1)["correct"])


def guard_passed(member: str, variant: str) -> bool | None:
    """Whether the member's guard report of ``variant`` passed; None if
    there is none."""
    path = GUARD / f"{member}-{variant}-{levels.compiler_type(member)}.json"
    if not path.is_file():
        return None
    return bool(read(path)["passed"])


def p7_headline_correct(member: str) -> int | None:
    """Top-1 correct of the member's P7 headline INT8 build (guarded, ADR
    0052) on the selection split."""
    compiler = levels.compiler_type(member)
    name = f"int8-{levels.headline()[member]}"
    name = name if compiler == "PLUGIN" else f"{name}-{compiler}"
    path = P7_SELECTION / f"{member}-{name}.json"
    if not path.is_file():
        return None
    return int(accuracy.accuracy(read(path)["ranks"], 1)["correct"])


def policy_document(candidates: dict[str, Any]) -> dict[str, Any]:
    """Step 3 of the rule: the final policy from the candidates."""
    members = {}
    for member, entry in candidates["members"].items():
        final = dict(entry)
        if not entry["keep_float"]:
            final.update(status="empty: no candidate", keep_float=[])
        elif member in TRAINED:
            with_policy = selection_correct(member, "O2")
            if guard_passed(member, "O2-no-mixed-precision") is False:
                # The build without the policy is not INT8 on the device
                # (its guard failed, D-0099), so no number of it exists. The
                # comparison falls back to the guarded build without the
                # policy that does exist: the P7 headline build, whose blob
                # is byte identical to -O2 without the fold and the policy.
                without = p7_headline_correct(member)
                final["without_is"] = (
                    "the P7 headline build: the -O2 build without the policy "
                    "failed its guard"
                )
            else:
                without = selection_correct(member, "O2-no-mixed-precision")
            final["selection_correct"] = {"with": with_policy, "without": without}
            if with_policy is None or without is None:
                raise SystemExit(
                    f"{member}: measure O2 and O2-no-mixed-precision on the "
                    "selection split first (scripts/evaluate.py)"
                )
            if with_policy > without:
                final["status"] = "accepted: more top-1 correct on the selection split"
            else:
                final.update(
                    status="rejected: no more top-1 correct on the selection split",
                    keep_float=[],
                )
        else:
            raise SystemExit(
                f"{member}: a synthetic member with candidates needs its computed "
                "SQNR with and without them; extend the rule's tooling first"
            )
        members[member] = final
    return {**candidates, "stage": "final", "members": members}


def emit(path: Path, document: dict[str, Any], check: bool) -> int:
    text = json.dumps(document, indent=1, sort_keys=True) + "\n"
    if check:
        same = path.is_file() and path.read_text(encoding="utf-8") == text
        print(f"{path.name}: identical" if same else f"{path.name}: DIFFERS")
        return 0 if same else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(REPO).as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("sensitivity")
    one.add_argument("--members", default=",".join(TRAINED + SYNTHETIC))
    one.add_argument("--work", type=Path, required=True)
    one.add_argument("--jobs", type=int, default=4)
    two = commands.add_parser("candidates")
    two.add_argument("--check", action="store_true")
    three = commands.add_parser("policy")
    three.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "sensitivity":
        return sensitivity(args)
    if args.command == "candidates":
        return emit(POLICY, candidates_document(), args.check)
    return emit(POLICY, policy_document(candidates_document()), args.check)


if __name__ == "__main__":
    sys.exit(main())
