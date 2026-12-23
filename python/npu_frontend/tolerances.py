# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The tolerance of law 1, derived from the computation rather than chosen.

v2's `tolerances.py` (e1a94d3) set two global bands at ten and six times the
worst distance it had measured, and its reasoning carries over (ADR 0029):
a tolerance bounds the distance between this project's answer and a
reference's, it is never loosened to make a cell pass, and a widened bound is
a finding with its measurement. What changes is where the number comes from.
One global band cannot serve both a 6 element synthetic model and
EfficientNet-B0's 81 convolutions, and a band read off a measurement only
says what happened on the machine it was measured on.

**So the bound is computed per output element, from the computation.** The
reference interpreter (`refexec.py`) evaluates the verified module in float64
and, beside every output, returns an error scale `sigma`: how far a float32
(or float16) evaluation of the same op graph, by any correctly implemented
runtime, can plausibly be from it. The tolerance is `CONFIDENCE * sigma`.

Where `sigma` comes from: Monte Carlo arithmetic. The interpreter runs the
exact evaluation and `refexec.SAMPLES` perturbed ones side by side; after
every op each perturbed sample's result moves by a uniform random fraction
of that op's own rounding scale, and `sigma` is the root mean square spread
of the samples at the outputs. The rounding scale of one op is set here:

- **One rounding** follows the standard model, `fl(a op b) = (a op b)(1 + d)
  + e` with `|d| <= u` and `|e| <= eta`, so it is `u |y| + eta`.
- **A sum of `K` terms** (a dot product, a pool, a mean) is
  `sqrt(K) u sum |terms|`, the scale of the probabilistic bound of Higham and
  Mary ("A New Approach to Probabilistic Rounding Error Analysis", SIAM J.
  Sci. Comput. 41(5), 2019). The deterministic worst case, `K u / (1 - K u)`,
  assumes every rounding errs the same way, which in a blocked GEMM is not
  what happens.
- **An approximated function** (sigmoid, GELU, the softmax exponential) uses
  the measured constants below.

The perturbations then travel through the graph's real derivatives, so an
error that a later layer cancels is cancelled, and one it amplifies is
amplified. Why not an analytic bound: propagating `|W| |error|` grows by a
layer's weight 1-norm per layer, and on ResNet-18 that bound passed 10^22
for outputs of magnitude 23; a first order propagation of a standard
deviation with independent and shared terms still reached 309 on ResNet-18
and overflowed on ViT-Tiny, whose LayerNorms amplify an upstream bound about
tenfold each (ADR 0029). A bound that can never fail is not a check. The
constants below are the only inputs not derived from the IEEE formats, and
each says where it comes from.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

#: The unit roundoff of each element type: half the gap between 1 and the
#: next number, 2^-24 for binary32 and 2^-11 for binary16.
UNIT_ROUNDOFF: Final[dict[str, float]] = {"f32": 2.0**-24, "f16": 2.0**-11}

#: The absolute error of one rounding in the subnormal range: half the
#: smallest subnormal, 2^-150 for binary32 and 2^-25 for binary16. It is the
#: `e` of the standard model, and what keeps a bound honest where a value
#: underflows (a softmax weight, a sigmoid of a large negative input).
UNDERFLOW: Final[dict[str, float]] = {"f32": 2.0**-150, "f16": 2.0**-25}

#: The reference's own rounding: float64. It is added to every unit
#: roundoff, so the bound covers the distance between two inexact
#: evaluations rather than between one and the exact value.
REFERENCE_ROUNDOFF: Final[float] = 2.0**-53

#: The tolerance is this many error scales. With independent rounding
#: errors the output error is close to normal with scale `sigma`, and 8
#: standard deviations leave room for the error of estimating `sigma` from
#: 16 samples: the estimate falls below half the true scale with
#: probability about 1.1e-3 (a chi-squared variable with 16 degrees of
#: freedom below 4), and even then the bound is 4 true standard deviations.
#: The measured ratios sit far below 1 (experiments/p3/README.md).
CONFIDENCE: Final[float] = 8.0

#: Error of onnxruntime's elementwise transcendental kernels (Sigmoid, Gelu,
#: HardSigmoid, HardSwish), in units of `u * max(|x|, 1)`.
#:
#: **An assumption, measured, with a test that keeps it true.** onnxruntime
#: computes these with polynomial or rational approximations (MLAS), not
#: correctly rounded functions, and publishes no error bound for them. On
#: 2026-12-23, onnxruntime 1.32.0 on this laptop, a sweep of 600,000 inputs
#: in [-40, 40] measured at most 1.85 (Gelu) in f32 and 0.93 (Gelu) in f16.
#: The constant is that maximum, doubled and rounded up to a power of two.
#: `test_reference_interpreter.py::test_elementary_function_constants`
#: re-measures it on every run that has onnxruntime.
ELEMENTARY_ERROR: Final[float] = 4.0

#: Relative error of onnxruntime's softmax inside `Attention`, in units of
#: `u * p` for a probability `p`: the exponential is an approximation. The
#: same sweep (softmax over 197 logits at scales 1, 5 and 20) measured at
#: most 35.9 in f32; doubled and rounded up, 64. Re-measured by the same
#: test.
SOFTMAX_ERROR: Final[float] = 64.0


def unit_roundoff(element_type: str) -> float:
    return UNIT_ROUNDOFF[element_type] + REFERENCE_ROUNDOFF


def accumulation(terms: int, element_type: str) -> float:
    """The error scale of a `terms` long sum, relative to the sum of |terms|."""
    return math.sqrt(terms) * unit_roundoff(element_type)


def compare(
    actual: np.ndarray, reference: np.ndarray, sigma: np.ndarray
) -> dict[str, float | bool]:
    """How far `actual` is from `reference`, against `CONFIDENCE * sigma`.

    `ratio` is the worst `|actual - reference| / bound` over the elements; it
    passes at 1 or below. An element with a zero bound must agree exactly.
    """
    bound = CONFIDENCE * sigma
    difference = np.abs(np.asarray(actual, dtype=np.float64) - reference)
    finite = bool(np.all(np.isfinite(difference)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            bound > 0, difference / bound, np.where(difference > 0, np.inf, 0.0)
        )
    ratio = float(np.max(ratios)) if ratios.size else 0.0
    return {
        "max_abs_error": float(np.max(difference)) if difference.size else 0.0,
        "max_bound": float(np.max(bound)) if bound.size else 0.0,
        "median_bound": float(np.median(bound)) if bound.size else 0.0,
        "max_abs_reference": (
            float(np.max(np.abs(reference))) if reference.size else 0.0
        ),
        "ratio": ratio,
        "passed": finite and ratio <= 1.0,
    }
