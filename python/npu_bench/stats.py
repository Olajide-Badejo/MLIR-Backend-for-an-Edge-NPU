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
smallest (Otsu's threshold in one dimension) and asks whether the two
groups are far apart compared with their own spread: the distance of their
medians over the larger of their robust standard deviations (1.4826 times
the median absolute deviation). A hard split of one normal sample puts that
ratio near 2.7, whatever its size, so modes need more than 4. It is what the
variance study uses to say whether a layer's or a model's times have two
modes. Ashman's D is reported beside it, but not used to decide, because on
a hard split of one normal sample it is about 2.7 too.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

#: Bootstrap resamples of the median's interval, and the generator's seed.
BOOTSTRAP_RESAMPLES: Final[int] = 2000
BOOTSTRAP_SEED: Final[int] = 20261223

#: The robust separation above which two groups count as separate modes.
BIMODAL_SEPARATION: Final[float] = 4.0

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


def robust_sd(data: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(data - np.median(data))))


def bimodality(samples: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Whether ``samples`` have two modes, and where they are.

    Splits at Otsu's threshold; the robust separation is the distance of the
    two groups' medians over the larger of their robust standard deviations.
    Bimodal means a separation above `BIMODAL_SEPARATION` and the smaller
    group holding at least `BIMODAL_MINOR_SHARE` of the samples; a
    separation that high with a smaller group is reported as outliers.
    """
    data = np.asarray(samples, dtype=np.float64)
    empty: dict[str, Any] = {
        "n": int(data.size),
        "bimodal": False,
        "verdict": "too few samples",
        "separation": None,
        "ashman_d": None,
        "threshold": None,
        "low_median": None,
        "high_median": None,
        "high_share": None,
    }
    if data.size < 4 or float(data.max()) == float(data.min()):
        if data.size >= 4:
            empty["verdict"] = "unimodal"
        return empty
    ordered = np.sort(data)
    k = otsu_split(ordered)
    low, high = ordered[:k], ordered[k:]
    gap = float(np.median(high) - np.median(low))
    scale = max(robust_sd(low), robust_sd(high))
    separation = gap / scale if scale > 0 else float("inf")
    spread = float(np.sqrt(low.var() + high.var()))
    ashman = (
        float(np.sqrt(2.0) * (high.mean() - low.mean()) / spread) if spread else None
    )
    minor = min(low.size, high.size) / data.size
    if separation > BIMODAL_SEPARATION and minor >= BIMODAL_MINOR_SHARE:
        verdict = "bimodal"
    elif separation > BIMODAL_SEPARATION:
        verdict = "unimodal with outliers"
    else:
        verdict = "unimodal"
    return {
        "n": int(data.size),
        "bimodal": verdict == "bimodal",
        "verdict": verdict,
        "separation": None if np.isinf(separation) else float(separation),
        "ashman_d": ashman,
        "threshold": float((low[-1] + high[0]) / 2.0),
        "low_median": float(np.median(low)),
        "high_median": float(np.median(high)),
        "high_share": float(high.size / data.size),
    }
