# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The calibration methods: a clipping range from a histogram, then a scale
and a zero point (spec Section 14, ADR 0048).

Every method reads one of two histograms of a tensor's values over the
calibration inputs, both with `BINS` equal bins:

- the **signed** histogram over `[min, max]`, for asymmetric quantization;
- the **absolute** histogram of `|x|` over `[0, max |x|]`, for symmetric.

A bin stands for its centre (`Histogram.centres`). The methods:

- **min-max**: the observed range, `[min, max]`, or `max |x|`.
- **percentile** (`PERCENTILE`, 99.99): the `PERCENTILE` quantile of `|x|`;
  asymmetric, the `100 - PERCENTILE` and `PERCENTILE` quantiles of `x`.
  Quantiles interpolate linearly inside a bin.
- **MSE**: the range, from a fixed candidate grid, that minimises the
  expected squared error of quantizing the histogram: the clipping error of
  every bin centre outside the range, plus `step^2 / 12` for every value
  inside it (rounding error of a value uniform within one step).
- **entropy (KL)**: TensorRT's threshold search (Migacz, "8-bit Inference
  with TensorRT", GTC 2017): for each candidate window of whole bins, the
  reference distribution `P` is the window with the clipped mass added to
  its end bins, `Q` is `P`'s bins merged into the quantizer's levels and
  spread back evenly over the bins that were not empty, and the window with
  the smallest `KL(P || Q)` wins. Asymmetric, the window has two free ends.

The scale and zero point follow the method's range (`parameters`):

- **symmetric**: zero point 0. A tensor never negative on the calibration
  inputs (a ReLU's output) is stored unsigned, `ui8`, `s = a / 255`; any
  other is stored signed, `i8`, `s = a / 127`.
- **asymmetric**: the range is widened to contain 0, `s = (hi - lo) / 255`,
  `z = round(-lo / s)` clamped to `[0, 255]`, stored `ui8`.

A range narrower than `MIN_RANGE` is widened to it, so a tensor that is
(nearly) constant still has a scale whose FakeQuantize limits are normal
f16 numbers.

Everything is float64 numpy with no randomness; ties in a search go to the
first candidate in the documented order, so the same histogram gives the
same parameters on every machine.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

BINS: Final[int] = 2048
PERCENTILE: Final[float] = 99.99
#: Candidates per free end of the MSE search.
MSE_STEPS: Final[int] = 256
#: Candidate positions per free end of the asymmetric KL window search.
KL_ASYMMETRIC_STEPS: Final[int] = 64
#: The smallest clipping range kept, `2^-8`: with it the smallest nonzero
#: FakeQuantize limit is above f16's smallest normal number, `2^-14`.
MIN_RANGE: Final[float] = 2.0**-8

METHODS: Final[tuple[str, ...]] = ("minmax", "percentile", "mse", "entropy")
SYMMETRIES: Final[tuple[str, ...]] = ("symmetric", "asymmetric")
CONFIGS: Final[tuple[str, ...]] = tuple(f"{m}-{s}" for m in METHODS for s in SYMMETRIES)


class CalibrationError(ValueError):
    """A histogram or a range a method cannot work from."""


@dataclass(frozen=True)
class Histogram:
    """`counts[i]` values fell in `[lo + i w, lo + (i + 1) w)`, `w = (hi - lo) / bins`;
    the last bin also holds `hi`."""

    lo: float
    hi: float
    counts: np.ndarray

    def __post_init__(self) -> None:
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)) or self.hi < self.lo:
            raise CalibrationError(f"histogram range [{self.lo}, {self.hi}]")
        if self.counts.ndim != 1 or len(self.counts) == 0:
            raise CalibrationError("histogram counts must be a nonempty vector")
        if np.any(self.counts < 0):
            raise CalibrationError("histogram counts must not be negative")

    @property
    def bins(self) -> int:
        return len(self.counts)

    @property
    def width(self) -> float:
        return (self.hi - self.lo) / self.bins

    @property
    def edges(self) -> np.ndarray:
        return self.lo + self.width * np.arange(self.bins + 1, dtype=np.float64)

    @property
    def centres(self) -> np.ndarray:
        return self.lo + self.width * (np.arange(self.bins, dtype=np.float64) + 0.5)

    @property
    def total(self) -> float:
        return float(np.sum(self.counts, dtype=np.float64))


def histogram(values: np.ndarray, lo: float, hi: float, bins: int = BINS) -> np.ndarray:
    """The counts of `values` in `bins` equal bins over `[lo, hi]`.

    Values outside the range are an error, never dropped: the range comes
    from the same values' first pass. A zero width range puts everything in
    the first bin.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size and (flat.min() < lo or flat.max() > hi):
        raise CalibrationError(
            f"values in [{flat.min()}, {flat.max()}] outside the histogram "
            f"range [{lo}, {hi}]"
        )
    if hi == lo:
        counts = np.zeros(bins, dtype=np.int64)
        counts[0] = flat.size
        return counts
    index = np.floor((flat - lo) / ((hi - lo) / bins)).astype(np.int64)
    np.clip(index, 0, bins - 1, out=index)
    return np.bincount(index, minlength=bins).astype(np.int64)


# =============================================================================
# Quantiles.
# =============================================================================


def quantile(h: Histogram, fraction: float) -> float:
    """The value below which `fraction` of the histogram lies, linear inside
    the bin it falls in."""
    if not 0.0 <= fraction <= 1.0:
        raise CalibrationError(f"quantile fraction {fraction}")
    total = h.total
    if total == 0:
        raise CalibrationError("quantile of an empty histogram")
    target = fraction * total
    cumulative = np.cumsum(h.counts, dtype=np.float64)
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(index, h.bins - 1)
    before = cumulative[index - 1] if index > 0 else 0.0
    inside = h.counts[index]
    part = 0.0 if inside == 0 else (target - before) / float(inside)
    return float(h.lo + h.width * (index + min(max(part, 0.0), 1.0)))


# =============================================================================
# MSE.
# =============================================================================


def _expected_error(
    h: Histogram, lo: np.ndarray, hi: np.ndarray, levels: int
) -> np.ndarray:
    """The expected squared error of quantizing `h` to `levels` levels over
    each `[lo[k], hi[k]]`: clipping of the bin centres outside, `step^2 / 12`
    for the mass inside.

    Computed from prefix sums of `c`, `c m` and `c m^2` over the bins, so a
    candidate costs O(1): the clipping error below `lo` is
    `sum c (m - lo)^2 = S2 - 2 lo S1 + lo^2 S0` over the bins whose centre is
    below `lo`, and likewise above `hi`.
    """
    m = h.centres
    c = h.counts.astype(np.float64)
    s0 = np.concatenate([[0.0], np.cumsum(c)])
    s1 = np.concatenate([[0.0], np.cumsum(c * m)])
    s2 = np.concatenate([[0.0], np.cumsum(c * m * m)])
    below = np.searchsorted(m, lo, side="left")
    above = np.searchsorted(m, hi, side="right")
    left = s2[below] - 2.0 * lo * s1[below] + lo * lo * s0[below]
    right = (
        (s2[-1] - s2[above])
        - 2.0 * hi * (s1[-1] - s1[above])
        + hi * hi * (s0[-1] - s0[above])
    )
    inside = s0[above] - s0[below]
    step = (hi - lo) / (levels - 1)
    return np.asarray(
        np.maximum(left, 0.0) + np.maximum(right, 0.0) + (step**2 / 12.0) * inside
    )


def mse_symmetric(h: Histogram, levels: int, steps: int = MSE_STEPS) -> float:
    """`a` in `{max k / steps : k = 1..steps}` minimising the expected error of
    `|x|` quantized to `levels` levels over `[0, a]`; the smallest such `a`."""
    if h.lo != 0.0:
        raise CalibrationError("the symmetric search reads the |x| histogram")
    candidates = h.hi * np.arange(1, steps + 1, dtype=np.float64) / steps
    errors = _expected_error(h, np.zeros_like(candidates), candidates, levels)
    return float(candidates[int(np.argmin(errors))])


def mse_asymmetric(
    h: Histogram, levels: int = 256, steps: int = MSE_STEPS
) -> tuple[float, float]:
    """`[lo, hi]` minimising the expected error over the grid
    `lo = min(min, 0) j / steps`, `hi = max(max, 0) k / steps`, `j = 0..steps`,
    `k = 1..steps` (or `k = 0` with `j >= 1` when `max <= 0`); the first in
    `(j, k)` order."""
    low_end, high_end = min(h.lo, 0.0), max(h.hi, 0.0)
    fractions = np.arange(0, steps + 1, dtype=np.float64) / steps
    grid_lo, grid_hi = np.meshgrid(
        low_end * fractions, high_end * fractions, indexing="ij"
    )
    lo, hi = grid_lo.ravel(), grid_hi.ravel()
    keep = hi > lo
    if not np.any(keep):
        raise CalibrationError("no candidate range for the asymmetric MSE search")
    errors = np.where(
        keep, _expected_error(h, lo, np.where(keep, hi, lo + 1.0), levels), np.inf
    )
    k = int(np.argmin(errors))
    best = (float(errors[k]), float(lo[k]), float(hi[k]))
    return best[1], best[2]


# =============================================================================
# Entropy (KL divergence).
# =============================================================================


def _kl(window: np.ndarray, left: float, right: float, levels: int) -> float:
    """`KL(P || Q)` for one window of bin counts, with the mass clipped on
    each side added to the end bin (`P`), and `Q` the window merged into
    `levels` chunks spread evenly over each chunk's nonempty bins."""
    n = len(window)
    if n < levels:
        raise CalibrationError(f"a window of {n} bins cannot hold {levels} levels")
    counts = window.astype(np.float64)
    p = counts.copy()
    p[0] += left
    p[-1] += right
    # With n >= levels every chunk holds at least one bin.
    bounds = (np.arange(levels + 1, dtype=np.int64) * n) // levels
    nonzero = counts != 0
    mass = np.add.reduceat(counts, bounds[:-1])
    used = np.add.reduceat(nonzero.astype(np.float64), bounds[:-1])
    per_bin = np.divide(mass, used, out=np.zeros_like(mass), where=used > 0)
    chunk = np.repeat(np.arange(levels), np.diff(bounds))
    q = np.where(nonzero, per_bin[chunk], 0.0)
    p_total, q_total = float(np.sum(p)), float(np.sum(q))
    if p_total == 0.0:
        return 0.0
    p /= p_total
    if q_total == 0.0:
        return float("inf")
    q /= q_total
    present = p > 0
    # A bin P has and Q does not (clipped mass landing in an empty end bin)
    # costs as if Q held a tiny mass there, so the divergence stays finite.
    q_safe = np.where(q > 0, q, 1e-12)
    return float(np.sum(p[present] * np.log(p[present] / q_safe[present])))


def entropy_symmetric(h: Histogram, levels: int) -> float:
    """`a = i w` for the window of the first `i` bins of the `|x|` histogram,
    `i = levels..bins`, with the smallest `KL`; the smallest such `i`."""
    if h.lo != 0.0:
        raise CalibrationError("the symmetric search reads the |x| histogram")
    if h.bins < levels:
        raise CalibrationError(f"{h.bins} bins cannot hold {levels} levels")
    counts = h.counts.astype(np.float64)
    tail = np.concatenate([np.cumsum(counts[::-1])[::-1], [0.0]])
    best_i, best = levels, float("inf")
    for i in range(levels, h.bins + 1):
        divergence = _kl(counts[:i], 0.0, float(tail[i]), levels)
        if divergence < best:
            best_i, best = i, divergence
    return float(best_i * h.width)


def entropy_asymmetric(
    h: Histogram, levels: int = 256, steps: int = KL_ASYMMETRIC_STEPS
) -> tuple[float, float]:
    """The window `[j, k)` of the signed histogram with the smallest `KL`,
    over `j` in `steps + 1` positions from the first bin to the bin holding 0
    and `k` in `steps + 1` positions from just past that bin to the end,
    keeping windows of at least `levels` bins. Of windows with the same `KL`
    the narrowest wins (empty bins at a window's edge leave `KL` unchanged,
    and a narrower window has a finer step), then the first in `j`.
    Returns the window's edges."""
    if h.bins < levels:
        raise CalibrationError(f"{h.bins} bins cannot hold {levels} levels")
    counts = h.counts.astype(np.float64)
    zero = 0 if h.lo >= 0 else h.bins if h.hi <= 0 else int((0.0 - h.lo) / h.width)
    zero = min(max(zero, 0), h.bins)
    starts = sorted({(t * zero) // steps for t in range(steps + 1)})
    first_stop = min(zero + 1, h.bins)
    stops = sorted(
        {first_stop + (t * (h.bins - first_stop)) // steps for t in range(steps + 1)}
    )
    prefix = np.concatenate([[0.0], np.cumsum(counts)])
    best: tuple[float, int, int, int] | None = None
    for j in starts:
        for k in stops:
            if k - j < levels:
                continue
            left = float(prefix[j])
            right = float(prefix[-1] - prefix[k])
            candidate = (_kl(counts[j:k], left, right, levels), k - j, j, k)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        # Every window shorter than the levels: the whole range.
        return h.lo, h.hi
    edges = h.edges
    return float(edges[best[2]]), float(edges[best[3]])


# =============================================================================
# Ranges and parameters.
# =============================================================================


@dataclass(frozen=True)
class Parameters:
    """One per tensor quantizer: `q = saturate(round(x / scale) + zero_point)`."""

    scale: float
    zero_point: int
    storage: str
    lo: float
    hi: float

    def as_json(self) -> dict[str, object]:
        return {
            "scale": self.scale,
            "zero_point": self.zero_point,
            "storage": self.storage,
            "range": [self.lo, self.hi],
        }


def _f32(value: float) -> float:
    return float(np.float32(value))


def _round_half_even(value: float) -> int:
    return int(np.rint(value))


def symmetric_levels(nonnegative: bool) -> int:
    """The levels on the positive side of a symmetric quantizer: 256 for an
    unsigned tensor (0 to 255), 128 for a signed one (0 to 127)."""
    return 256 if nonnegative else 128


def parameters(lo: float, hi: float, symmetric: bool, nonnegative: bool) -> Parameters:
    """The scale and zero point of a clipping range (module docstring)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise CalibrationError(f"range [{lo}, {hi}] is not finite")
    if symmetric:
        a = max(abs(lo), abs(hi), MIN_RANGE)
        if nonnegative:
            scale = _f32(a / 255.0)
            return Parameters(scale, 0, "ui8", 0.0, a)
        scale = _f32(a / 127.0)
        return Parameters(scale, 0, "i8", -a, a)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi - lo < MIN_RANGE:
        hi = lo + MIN_RANGE
    scale = _f32((hi - lo) / 255.0)
    zero = min(max(_round_half_even(-lo / scale), 0), 255)
    return Parameters(scale, zero, "ui8", lo, hi)


@dataclass(frozen=True)
class Statistics:
    """What calibration keeps of one tensor: its range and both histograms."""

    minimum: float
    maximum: float
    signed: Histogram
    absolute: Histogram

    @property
    def nonnegative(self) -> bool:
        return self.minimum >= 0.0


def clipping_range(
    stats: Statistics, method: str, symmetric: bool
) -> tuple[float, float]:
    """The range `method` chooses; symmetric ranges are `(-a, a)` or `(0, a)`."""
    if method not in METHODS:
        raise CalibrationError(f"unknown method {method!r}; expected one of {METHODS}")
    if stats.maximum == stats.minimum:
        # A tensor that took one value on every calibration input (a branch
        # that is always zero): every method's range is that point, which
        # `parameters` widens to `MIN_RANGE`.
        if symmetric:
            a = abs(stats.maximum)
            return (0.0, a) if stats.nonnegative else (-a, a)
        return stats.minimum, stats.maximum
    if symmetric:
        levels = symmetric_levels(stats.nonnegative)
        h = stats.absolute
        if method == "minmax":
            a = h.hi
        elif method == "percentile":
            a = quantile(h, PERCENTILE / 100.0)
        elif method == "mse":
            a = mse_symmetric(h, levels)
        else:
            a = entropy_symmetric(h, levels)
        return (0.0, a) if stats.nonnegative else (-a, a)
    h = stats.signed
    if method == "minmax":
        return h.lo, h.hi
    if method == "percentile":
        return (
            quantile(h, 1.0 - PERCENTILE / 100.0),
            quantile(h, PERCENTILE / 100.0),
        )
    if method == "mse":
        return mse_asymmetric(h)
    return entropy_asymmetric(h)


def configure(stats: Statistics, config: str) -> Parameters:
    """The quantizer of one configuration, `<method>-<symmetry>`."""
    if config not in CONFIGS:
        raise CalibrationError(f"unknown configuration {config!r}; expected {CONFIGS}")
    method, symmetry = config.split("-")
    symmetric = symmetry == "symmetric"
    lo, hi = clipping_range(stats, method, symmetric)
    return parameters(lo, hi, symmetric, stats.nonnegative)


def statistics_from(
    minimum: float,
    maximum: float,
    signed: Sequence[int] | np.ndarray,
    absolute: Sequence[int] | np.ndarray,
) -> Statistics:
    """`Statistics` from the numbers a statistics file holds."""
    return Statistics(
        minimum,
        maximum,
        Histogram(minimum, maximum, np.asarray(signed, dtype=np.int64)),
        Histogram(
            0.0,
            max(abs(minimum), abs(maximum)),
            np.asarray(absolute, dtype=np.int64),
        ),
    )
