#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Write the activation statistics file of each CNN member (ADR 0048).

    python scripts/calibrate.py [--members a,b] [--out experiments/p7/calibration]
        [--check]

- **Trained members** read the 300 Imagenette train images of
  `models/datasets/imagenette-calibration.tsv` (never an evaluation
  image), each through the member's own evaluation transform.
- **Synthetic members** have random weights and no data: they are
  calibrated on their own input generator, `seeded_inputs` with the seeds
  `SYNTHETIC_SEEDS`, which no other P7 measurement uses.

The float module is the one npu-compile imports; the reference interpreter
runs it and `npu_quant.calibration` keeps the statistics. Nothing but the
statistics file is written: no tensor. With `--check` the files are
recomputed and compared byte for byte with the committed ones (exit 1 on a
difference), which is the determinism check on real data.

Needs Pillow for the trained members (the suite venv) and npu-opt.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_frontend import import_model  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.mlir_reader import read_function  # noqa: E402
from npu_quant import calibration  # noqa: E402
from npu_suite import dataset  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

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
CNN_MEMBERS = TRAINED + SYNTHETIC
#: The synthetic members' calibration inputs. P4's agreement and P5's
#: latency inputs use the default seed 20261223; the guard uses 1 to 4.
SYNTHETIC_SEEDS = tuple(range(7000, 7064))


def trained_inputs(
    member: str, cache: Path
) -> tuple[list[list[np.ndarray]], dict[str, Any]]:
    samples = dataset.CALIBRATION.samples(cache)
    transform = dataset.PREPROCESSING[member]
    feeds = [[dataset.preprocess(s.path, transform)] for s in samples]
    source = {
        "kind": "images",
        "dataset": dataset.CALIBRATION.name,
        "listing": "models/datasets/" + dataset.CALIBRATION.listing.name,
        "listing_sha256": dataset.listing_sha256(dataset.CALIBRATION.listing),
        "count": len(samples),
        "preprocessing": transform.source,
    }
    return feeds, source


def synthetic_inputs(model: Any) -> tuple[list[list[np.ndarray]], dict[str, Any]]:
    feeds = [list(seeded_inputs(model, seed).values()) for seed in SYNTHETIC_SEEDS]
    source = {
        "kind": "generator",
        "generator": "npu_frontend.mapping_cases.seeded_inputs (standard normal)",
        "seeds": [SYNTHETIC_SEEDS[0], SYNTHETIC_SEEDS[-1]],
        "count": len(SYNTHETIC_SEEDS),
    }
    return feeds, source


def calibrate(member: str, cache: Path) -> str:
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    model = suite.load_verified(members[member], cache)
    imported = import_model(model)
    function = read_function(imported.generic)
    if member in TRAINED:
        feeds, source = trained_inputs(member, cache)
    else:
        feeds, source = synthetic_inputs(model)

    def inputs() -> Iterator[list[np.ndarray]]:
        return iter(feeds)

    stats = calibration.collect(
        function, inputs, progress=lambda m: print(f"{member}: {m}", flush=True)
    )
    source["model_sha256"] = members[member].export_sha256
    doc = calibration.document(member, function, imported.generic, stats, source)
    return calibration.dumps(doc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", default=",".join(CNN_MEMBERS))
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "p7" / "calibration"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    cache = suite.cache_root()
    status = 0
    for member in args.members.split(","):
        start = time.perf_counter()
        text = calibrate(member, cache)
        path = args.out / f"{member}.json"
        if args.check:
            same = path.read_text(encoding="utf-8") == text
            print(f"{member}: {'identical' if same else 'DIFFERENT'} to {path.name}")
            status |= 0 if same else 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"{member}: {path.name} ({time.perf_counter() - start:.0f} s)")
    return status


if __name__ == "__main__":
    sys.exit(main())
