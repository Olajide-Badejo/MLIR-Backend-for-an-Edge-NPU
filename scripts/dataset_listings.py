#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Write (or check) the committed dataset listings of P7 (ADR 0048, 0051).

    python scripts/dataset_listings.py --cache DIR [--check]

- `models/datasets/imagenetv2-matched-frequency.tsv`: every file of the
  ImageNetV2 matched frequency tree, unpacked from the pinned archive, with
  its sha256 and its folder's class index.
- `models/datasets/imagenette-calibration.tsv`: 30 images per class from
  Imagenette's train split, seed `CALIBRATION_SEED`.
- `models/datasets/imagenette-selection.tsv`: 50 images per class from
  Imagenette's validation split, seed `SELECTION_SEED`; a different split,
  so disjoint from the calibration images by construction (checked too).

With `--check` nothing is written and the exit status is 1 if any listing
differs from what the trees give. The images themselves are never
committed. Exit status: 0 written or matching; 1 a mismatch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_suite import dataset  # noqa: E402
from npu_suite.manifest import sha256_file  # noqa: E402

CALIBRATION_SEED = 20261224
CALIBRATION_PER_CLASS = 30
SELECTION_SEED = 20261225
SELECTION_PER_CLASS = 50


def imagenetv2_rows(tree: Path) -> list[dataset.ListedFile]:
    rows = []
    for path in sorted(
        (p for p in tree.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(tree).as_posix(),
    ):
        relative = path.relative_to(tree).as_posix()
        rows.append(
            dataset.ListedFile(
                relative, sha256_file(path), dataset.imagenetv2_label(relative)
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    v2 = dataset.ImageNetV2()
    tree = v2.fetch(args.cache)
    nette = dataset.Imagenette().fetch(args.cache)
    calibration = dataset.select_imagenette(
        nette, "train", CALIBRATION_PER_CLASS, CALIBRATION_SEED
    )
    selection = dataset.select_imagenette(
        nette, "val", SELECTION_PER_CLASS, SELECTION_SEED
    )
    if {r.sha256 for r in calibration} & {r.sha256 for r in selection}:
        print("the calibration and selection splits share an image", file=sys.stderr)
        return 1
    listings = {
        v2.listing: (
            imagenetv2_rows(tree),
            [
                "ImageNetV2 matched frequency: every file of the tree unpacked from",
                f"{v2.url.rsplit('/', 1)[-1]} ({v2.size} bytes, sha256",
                f"{v2.sha256}).",
                "The label is the class folder's name, the ImageNet-1K index (ADR 0051).",
                "Written by scripts/dataset_listings.py; the images are never committed.",
            ],
        ),
        dataset.CALIBRATION.listing: (
            calibration,
            [
                "The calibration images (ADR 0048): Imagenette (imagenette2-320.tgz,",
                f"sha256 {dataset.Imagenette().sha256}),",
                f"train split, {CALIBRATION_PER_CLASS} per class, seed {CALIBRATION_SEED}.",
                "Written by scripts/dataset_listings.py; the images are never committed.",
            ],
        ),
        dataset.SELECTION.listing: (
            selection,
            [
                "The selection split (ADR 0052): Imagenette validation split,",
                f"{SELECTION_PER_CLASS} per class, seed {SELECTION_SEED}; disjoint from the",
                "calibration images. The only data that chooses a quantization setting.",
                "Written by scripts/dataset_listings.py; the images are never committed.",
            ],
        ),
    }
    status = 0
    for path, (rows, header) in listings.items():
        if args.check:
            if dataset.read_listing(path) != rows:
                print(f"{path.name} differs from its tree", file=sys.stderr)
                status = 1
            else:
                print(f"{path.name}: {len(rows)} files match")
        else:
            dataset.write_listing(path, rows, header)
            print(f"{path.name}: {len(rows)} files")
    return status


if __name__ == "__main__":
    sys.exit(main())
