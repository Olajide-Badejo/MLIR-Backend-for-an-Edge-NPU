# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The headline INT8 configuration of every CNN, by the rule of ADR 0052.

    python scripts/headline.py [--check]

**The compiler type** of a member's INT8 results (ADR 0054): PLUGIN, as
for FP16, unless the guard's differential found a quantizer of the member
inert on the device at the guard's inputs in some PLUGIN configuration,
and then DRIVER, the other compiler type, for all eight configurations of
that member. P7 wrote that condition as "PLUGIN dropped a quantizer", and
`RULE` keeps P7's words because `headline.json` records them; D-0100
showed those quantizers are in their blobs, so the reason the rule gives
for DRIVER does not hold, and DRIVER stays for 3.0.0 because the measured
blobs are DRIVER blobs (ADR 0054).

Only a configuration whose D-0080 guard report passed with that compiler
type can be the headline. Among those:

* a trained member: the most top-1 correct on the Imagenette selection
  split (500 images from Imagenette's `val` folder, seed 20261225, disjoint
  from the 300 calibration images; by file name 482 of the 500 are ImageNet
  training images and 18 ImageNet val images, so selection top-1 ranks
  configurations and is not an accuracy estimate;
  `experiments/p7/accuracy/selection/`), then the higher computed output
  SQNR (`experiments/p7/sqnr/`), then the order of
  `npu_quant.methods.CONFIGS`;
* a synthetic member, which has no labels: the higher computed output SQNR,
  then the order of `CONFIGS`.

No ImageNetV2 number enters the rule (law 4). Writes
`experiments/p7/headline.json`, which `--check` and CI recompute; the
prediction `p7-int8-accuracy` names its result for the trained members
before any INT8 ImageNetV2 run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_quant import accuracy, methods  # noqa: E402
from npu_quant.guard import device_inert  # noqa: E402

P7 = REPO / "experiments" / "p7"
TRAINED = ("resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0")
SYNTHETIC = (
    "lenet",
    "lenet_batched",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
)
# P7's wording, recorded in headline.json; "dropped" is read as "inert on
# the device at the guard's inputs" since D-0100 (module docstring).
RULE = (
    "compiler type: PLUGIN unless PLUGIN dropped a quantizer of the member in "
    "some configuration, then DRIVER; eligible: the guard report of that "
    "compiler type passed; trained: most top-1 correct on "
    "the Imagenette selection split, then higher computed output SQNR, then "
    "CONFIGS order; synthetic: higher computed output SQNR, then CONFIGS order"
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def compiler_type(member: str) -> str:
    for config in methods.CONFIGS:
        report = load(P7 / "guard" / f"{member}-{config}-PLUGIN.json")
        if report is not None and device_inert(report["differential"]):
            return "DRIVER"
    return "PLUGIN"


def candidates(member: str, compiler: str) -> list[dict[str, Any]]:
    sqnr = load(P7 / "sqnr" / f"{member}.json")
    rows = []
    for order, config in enumerate(methods.CONFIGS):
        guard = load(P7 / "guard" / f"{member}-{config}-{compiler}.json")
        row: dict[str, Any] = {
            "config": config,
            "order": order,
            "guard_passed": bool(guard and guard["passed"]),
            "output_sqnr_db": (
                sqnr["computed"][config]["output_db"] if sqnr is not None else None
            ),
        }
        if member in TRAINED:
            suffix = "" if compiler == "PLUGIN" else f"-{compiler}"
            run = load(
                P7 / "accuracy" / "selection" / f"{member}-int8-{config}{suffix}.json"
            )
            if run is not None and run["manifest"]["compiler_type"] != compiler:
                run = None
            row["selection_top1_correct"] = (
                accuracy.accuracy(run["ranks"], 1)["correct"] if run else None
            )
        rows.append(row)
    return rows


def key(row: dict[str, Any]) -> tuple[float, float, int]:
    db = row["output_sqnr_db"]
    return (
        -float(row.get("selection_top1_correct") or 0),
        -(float("inf") if db is None else float(db)),
        row["order"],
    )


def document() -> dict[str, Any]:
    headline: dict[str, str | None] = {}
    compilers: dict[str, str] = {}
    table: dict[str, Any] = {}
    for member in TRAINED + SYNTHETIC:
        compilers[member] = compiler_type(member)
        rows = candidates(member, compilers[member])
        eligible = [r for r in rows if r["guard_passed"]]
        if member in TRAINED:
            eligible = [r for r in eligible if r["selection_top1_correct"] is not None]
        headline[member] = min(eligible, key=key)["config"] if eligible else None
        table[member] = rows
    return {
        "schema": "npu-int8-headline/1",
        "rule": RULE,
        "headline": headline,
        "compiler_type": compilers,
        "candidates": table,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    target = P7 / "headline.json"
    if args.check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print("headline: identical" if same else "headline: DIFFERS")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    for member, config in json.loads(text)["headline"].items():
        print(f"{member}: {config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
