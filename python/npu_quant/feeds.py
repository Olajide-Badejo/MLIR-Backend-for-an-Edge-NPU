# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The inputs of P7's runs: the guard's fixed inputs and the preprocessed
image tensors of a dataset.

Image tensors are computed once per dataset and evaluation transform and
kept in a float32 memory map under the scratch directory the caller names,
never in the repository. A map is reused only if its sidecar names the
same listing sha256 and the same transform.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
from npu_frontend.mapping_cases import seeded_inputs
from npu_suite import dataset

#: The guard's regular inputs for a trained member: one image from each of
#: the first four classes of the selection split (positions in its listing).
GUARD_IMAGES: Final[tuple[int, ...]] = (0, 50, 100, 150)
#: The guard's seeds for a synthetic member (calibration uses 7000 to 7063).
GUARD_SEEDS: Final[tuple[int, ...]] = (1, 2, 3, 4)


def guard_feeds(
    member: str, model: Any, trained: bool, cache: Path
) -> list[list[np.ndarray]]:
    if trained:
        samples = dataset.SELECTION.samples(cache)
        transform = dataset.PREPROCESSING[member]
        return [[dataset.preprocess(samples[i].path, transform)] for i in GUARD_IMAGES]
    return [list(seeded_inputs(model, seed).values()) for seed in GUARD_SEEDS]


def stressed(
    feeds: Sequence[Sequence[np.ndarray]], gain: float
) -> list[list[np.ndarray]]:
    return [[(x * np.float32(gain)).astype(x.dtype) for x in feed] for feed in feeds]


def _one(args: tuple[str, dataset.Preprocessing]) -> np.ndarray:
    path, transform = args
    return dataset.preprocess(Path(path), transform)[0]


def image_tensors(
    samples: Sequence[dataset.Sample],
    transform: dataset.Preprocessing,
    listing: Path,
    scratch: Path,
    name: str,
    workers: int = 12,
) -> np.ndarray:
    """`(N, 3, crop, crop)` float32 tensors of `samples`, cached in `scratch`."""
    scratch.mkdir(parents=True, exist_ok=True)
    data = scratch / f"{name}.f32"
    sidecar = scratch / f"{name}.json"
    shape = (len(samples), 3, transform.crop, transform.crop)
    # The key is the transform's parameters, not its name: models whose
    # transforms are the same share one cache (D-0093).
    key = {
        "listing_sha256": dataset.listing_sha256(listing),
        "resize": transform.resize,
        "crop": transform.crop,
        "interpolation": transform.interpolation,
        "mean": list(transform.mean),
        "std": list(transform.std),
        "shape": list(shape),
    }
    if data.is_file() and sidecar.is_file():
        if json.loads(sidecar.read_text(encoding="utf-8")) == key:
            return np.memmap(data, dtype=np.float32, mode="r", shape=shape)
    out = np.memmap(data, dtype=np.float32, mode="w+", shape=shape)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((str(s.path), transform) for s in samples)
        for index, tensor in enumerate(pool.map(_one, jobs, chunksize=32)):
            out[index] = tensor
    out.flush()
    del out
    sidecar.write_text(json.dumps(key), encoding="utf-8")
    return np.memmap(data, dtype=np.float32, mode="r", shape=shape)
