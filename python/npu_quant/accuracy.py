# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Top-1 and top-5 accuracy with 95 percent intervals and paired deltas.

A run keeps, for every image in listing order, the rank of its true label
among the model's 1000 logits (`ranks`, one character per image: `0` to
`4`, or `5` for rank 5 or worse) and its top-1 class. Everything else is
computed from those, here, by the summary and by the test that recomputes
it, so no accuracy number exists that the per image file cannot reproduce.

The rank of a label is its position when the classes are ordered by logit,
largest first, ties broken by the smaller class index (a stable order, so
FP16 ties have one answer). Intervals:

* one accuracy: Wilson's score interval at 95 percent;
* a paired delta (variant minus reference on the same images): the Wald
  interval of the mean of per image differences, whose variance comes from
  the two discordant counts (`b`, `c`): `se = sqrt(b + c - (b - c)^2 / n) / n`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np

Z95: Final[float] = 1.959963984540054
TOP_K: Final[int] = 5


def ranks_of(logits: np.ndarray, labels: Sequence[int]) -> str:
    """The rank string of `(N, classes)` logits against their labels."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] != len(labels):
        raise ValueError(f"logits {logits.shape} do not match {len(labels)} labels")
    out = []
    for row, label in zip(logits, labels, strict=True):
        target = row[label]
        above = int(np.count_nonzero(row > target))
        tied_before = int(np.count_nonzero(row[:label] == target))
        out.append(str(min(above + tied_before, TOP_K)))
    return "".join(out)


def top1_of(logits: np.ndarray) -> list[int]:
    """The top-1 class of each row (`argmax`, which takes the first of ties)."""
    return [int(i) for i in np.argmax(np.asarray(logits), axis=1)]


def hits(ranks: str, k: int) -> np.ndarray:
    """1 where the label is in the top `k`, per image."""
    if not 1 <= k <= TOP_K:
        raise ValueError(f"top-{k} is not kept; 1 to {TOP_K}")
    return np.frombuffer(ranks.encode("ascii"), dtype=np.uint8) - ord("0") < k


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        raise ValueError("no images")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def accuracy(ranks: str, k: int) -> dict[str, Any]:
    h = hits(ranks, k)
    n, s = len(h), int(h.sum())
    lo, hi = wilson(s, n)
    return {"correct": s, "n": n, "value": s / n, "ci95": [lo, hi]}


def paired_delta(variant: str, reference: str, k: int) -> dict[str, Any]:
    """Variant minus reference, top-`k`, on the same images in the same order."""
    if len(variant) != len(reference):
        raise ValueError("a paired delta needs the same images")
    a, b_ = hits(variant, k), hits(reference, k)
    n = len(a)
    gained = int(np.count_nonzero(a & ~b_))
    lost = int(np.count_nonzero(~a & b_))
    delta = (gained - lost) / n
    se = math.sqrt(max(gained + lost - (gained - lost) ** 2 / n, 0.0)) / n
    return {
        "delta": delta,
        "ci95": [delta - Z95 * se, delta + Z95 * se],
        "gained": gained,
        "lost": lost,
        "n": n,
    }


def summary(runs: dict[str, str], references: dict[str, str]) -> dict[str, Any]:
    """Top-1 and top-5 of each run, and its paired delta against every run
    named in `references` (name -> reference run)."""
    out: dict[str, Any] = {}
    for name in sorted(runs):
        row: dict[str, Any] = {
            "top1": accuracy(runs[name], 1),
            "top5": accuracy(runs[name], 5),
        }
        for label, reference in sorted(references.items()):
            if reference == name or reference not in runs:
                continue
            row[f"delta_vs_{label}"] = {
                "reference": reference,
                "top1": paired_delta(runs[name], runs[reference], 1),
                "top5": paired_delta(runs[name], runs[reference], 5),
            }
        out[name] = row
    return out
