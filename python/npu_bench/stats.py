# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Distributions, never points (law 4).

Every timed number this project reports is a `summary`: the sample count,
the median, the quartiles and their range, and a 95 percent bootstrap
interval of the median. The bootstrap is a percentile bootstrap with a fixed
seed, so the same samples always give the same interval, and its resample
count is recorded beside it.

Percentiles are NumPy's ``linear`` method, the one npu-run uses (ADR 0019),
so a quartile computed here and one in an npu-run report agree.

`bimodality` splits a sample in two where the within group variance is
smallest (Otsu's threshold in one dimension) and reports how far apart the
two groups are (Ashman's D). It is what the variance study uses to say
whether a layer's or a model's times have two modes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

#: Bootstrap resamples of the median's interval, and the generator's seed.
BOOTSTRAP_RESAMPLES: Final[int] = 2000
BOOTSTRAP_SEED: Final[int] = 20261223

#: Ashman's D above which two groups count as separate modes. Two normal
#: components of equal weight are visibly separate from D = 2.
BIMODAL_D: Final[float] = 2.0

#: The smaller group must hold at least this share of the samples to be a
#: mode rather than a handful of outliers.
BIMODAL_MINOR_SHARE: Final[float] = 0.05


def percentile(samples: Sequence[float] | np.ndarray, q: float) -> float:
    return float(np.percentile(np.asarray(samples, dtype=np.float64), q))


def bootstrap_median_interval(
    samples: Sequence[float] | np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of the medians of resamples."""
    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0:
        raise ValueError("no samples")
    if data.size == 1:
        return float(data[0]), float(data[0])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, data.size, size=(resamples, data.size))
    medians = np.median(data[picks], axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def summary(
    samples: Sequence[float] | np.ndarray, *, scale: float = 1.0
) -> dict[str, Any]:
    """The distribution of ``samples`` times ``scale`` (for example ns to us)."""
    data = np.asarray(samples, dtype=np.float64) * scale
    if data.size == 0:
        raise ValueError("a summary needs at least one sample")
    low, high = bootstrap_median_interval(data)
    p25, p75 = percentile(data, 25), percentile(data, 75)
    return {
        "n": int(data.size),
        "median": float(np.median(data)),
        "p25": p25,
        "p75": p75,
        "iqr": p75 - p25,
        "ci95_low": low,
        "ci95_high": high,
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "ci95_method": (
            f"percentile bootstrap of the median, {BOOTSTRAP_RESAMPLES} "
            f"resamples, seed {BOOTSTRAP_SEED}"
        ),
    }


SUMMARY_KEYS: Final[tuple[str, ...]] = (
    "n",
    "median",
    "p25",
    "p75",
    "iqr",
    "ci95_low",
    "ci95_high",
    "min",
    "max",
    "mean",
    "ci95_method",
)


def is_summary(value: Any) -> bool:
    return isinstance(value, dict) and all(k in value for k in SUMMARY_KEYS)


def otsu_split(data: np.ndarray) -> int:
    """The index ``k`` of sorted ``data`` that splits it into ``[:k]`` and
    ``[k:]`` with the least summed within group squared deviation."""
    ordered = np.sort(data)
    n = ordered.size
    prefix = np.cumsum(ordered)
    prefix_sq = np.cumsum(ordered * ordered)
    best_k, best_cost = 1, np.inf
    for k in range(1, n):
        left_n, right_n = k, n - k
        left_sum, right_sum = prefix[k - 1], prefix[-1] - prefix[k - 1]
        left_sq, right_sq = prefix_sq[k - 1], prefix_sq[-1] - prefix_sq[k - 1]
        cost = (left_sq - left_sum**2 / left_n) + (right_sq - right_sum**2 / right_n)
        if cost < best_cost:
            best_k, best_cost = k, cost
    return best_k


def bimodality(samples: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Whether ``samples`` have two modes, and where they are.

    Splits at Otsu's threshold, then Ashman's D of the two groups,
    ``sqrt(2) * |m1 - m2| / sqrt(s1^2 + s2^2)``. Bimodal means D above
    `BIMODAL_D` and the smaller group holding at least `BIMODAL_MINOR_SHARE`
    of the samples; a D that high with a smaller group is reported as
    outliers. Each group's median is reported, which is what a reader needs
    to see the two modes.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.size < 4:
        return {
            "n": int(data.size),
            "bimodal": False,
            "verdict": "too few samples",
            "ashman_d": None,
            "threshold": None,
            "low_median": None,
            "high_median": None,
            "high_share": None,
        }
    ordered = np.sort(data)
    k = otsu_split(ordered)
    low, high = ordered[:k], ordered[k:]
    spread = float(np.sqrt(low.var() + high.var()))
    gap = float(high.mean() - low.mean())
    d = (
        float("inf")
        if spread == 0.0 and gap > 0
        else (0.0 if spread == 0.0 else float(np.sqrt(2.0) * gap / spread))
    )
    minor = min(low.size, high.size) / data.size
    if d > BIMODAL_D and minor >= BIMODAL_MINOR_SHARE:
        verdict = "bimodal"
    elif d > BIMODAL_D:
        verdict = "unimodal with outliers"
    else:
        verdict = "unimodal"
    return {
        "n": int(data.size),
        "bimodal": verdict == "bimodal",
        "verdict": verdict,
        "ashman_d": None if np.isinf(d) else d,
        "threshold": float((low[-1] + high[0]) / 2.0),
        "low_median": float(np.median(low)),
        "high_median": float(np.median(high)),
        "high_share": float(high.size / data.size),
    }
