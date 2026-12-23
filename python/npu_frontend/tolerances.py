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

**An NPU run (P4, ADRs 0036 and 0037)** uses the same machinery with the
arithmetic the device was measured to have (`NPU_O0`): every float value
held in f16 (the -O0 lowering rounds arguments and weights once), every op
rounding once in f16 to nearest even, contractions summed in f32
(`CONTRACTION_ACCUMULATOR`, the dialect's semantics), the NPU's own
transcendental and softmax kernels (`NPU_ELEMENTARY_ERROR`,
`NPU_SOFTMAX_ERROR`, `NPU_SOFTMAX_FLOOR`, measured), and for a quantizer a
deterministic bound on the levels the device may choose differently. The
NPU's answer is compared with the reference interpreter under that bound,
and with onnxruntime under the bound of both inexact evaluations
(`combined`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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


#: Error of the NPU's own elementwise transcendental kernels (Sigmoid, Gelu,
#: HSigmoid, HSwish) in f16, in units of `u * max(|x|, 1)` with the f16 `u`.
#:
#: **Measured, on the NPU, with a test that keeps it true.** Intel publishes
#: no error bound for the NPU's SHAVE kernels. On 2026-12-23, NPU 5010,
#: driver 32.0.100.4841, the plugin compiler of OpenVINO 2026.5.1, a sweep of
#: 300,001 f16 inputs in [-40, 40] through the whole pipeline
#: (`scripts/npu_kernel_error.py`, `experiments/p4/kernel_error.json`)
#: measured at most 2.21 (Gelu). The constant is that maximum, doubled and
#: rounded up to a power of two, as for `ELEMENTARY_ERROR`.
#: `test_tolerance_constants.py` checks it against the committed
#: measurement everywhere, and re-measures it on a machine with the NPU.
NPU_ELEMENTARY_ERROR: Final[float] = 8.0

#: Relative error of the NPU's softmax inside ScaledDotProductAttention, in
#: units of `u * p` (f16 `u`) for a probability `p`. **Measured** by the same
#: script, on exactly representable scores at three scales over 256 keys:
#: at most 11.35 over the weights in f16's normal range; doubled and rounded
#: up to a power of two. Re-measured by the same tests.
NPU_SOFTMAX_ERROR: Final[float] = 32.0

#: The absolute error of the NPU's softmax weights below f16's normal range.
#: **Measured** by the same probe: weights below 2^-14 came back up to
#: 5.96e-5 from exact, which is a flush to zero of every subnormal weight, so
#: the floor is 2^-14, f16's smallest normal number, where `UNDERFLOW` (half
#: the smallest subnormal) assumes gradual underflow.
NPU_SOFTMAX_FLOOR: Final[float] = 2.0**-14

#: The magnitude below which the NPU's conversion of an f32 argument to f16
#: gives 0. **Measured** (`underflow` in the same file): every f16 subnormal
#: given as an f32 input to the -O0 lowering became 0, losing up to 6.1e-5,
#: while the same values given as f16 inputs were kept, and products in the
#: subnormal range were rounded with gradual underflow. So the flush is the
#: entry Convert's, and an argument smaller than f16's smallest normal
#: number, 2^-14, may lose all of itself. Found by the suite run of
#: mb_elementwise_mul_c112_h14_channel_f32 (ENGINEERING_LOG, ADR 0037).
NPU_ENTRY_FLUSH: Final[float] = 2.0**-14

#: The type a contraction (`npu.conv2d`, `npu.matmul`, both products of
#: `npu.scaled_dot_product_attention`) accumulates in, whatever its operand
#: type: the dialect's semantics, fixed by ADR 0036 from the accumulation
#: study (`experiments/p4/accumulation.json`). The NPU's f16 convolutions and
#: matmuls form every product exactly and sum in f32, and so does
#: onnxruntime's f16 CPU kernel; an f16 total is refuted by every long
#: pattern of the study.
CONTRACTION_ACCUMULATOR: Final[str] = "f32"

#: How far the f16 grid's positions may lie from the exact ones because of a
#: FakeQuantize's own arithmetic, in units of `u_f32 * (|p| + levels)`: four
#: f32 roundings (the subtraction, the scale, the product, the rounding to
#: an integer). The NPU measured none (its levels equal the f16 limit grid's
#: computed exactly, `experiments/p4/kernel_error.json`); the term is there
#: for an implementation that computes the position in f32.
QUANTIZER_ARITHMETIC: Final[float] = 4.0


@dataclass(frozen=True)
class Arithmetic:
    """How the implementation under test computes, as the error model sees it.

    The reference interpreter's error scales (`refexec.execute`) describe a
    low precision evaluation of the module by some implementation: which
    type it holds float values in, which kernels compute its transcendental
    functions, and how it handles a quantizer's discrete error.
    """

    name: str
    precision: str | None
    """Every float value is held in this type (`"f16"`: the -O0 lowering,
    ADR 0033); `None` keeps the module's own types."""
    elementary_error: float
    softmax_error: float
    quantization: str = "stochastic"
    """`"stochastic"`: a quantizer's input is perturbed and the samples round
    either way near a tie (P3, ADR 0029). `"discrete"`: every element that
    the implementation may put on another level is found, and its step is
    bounded deterministically and propagated (ADR 0037)."""
    softmax_floor: float | None = None
    """The absolute error of a softmax weight near zero; `None` is the
    compute type's `UNDERFLOW` (gradual underflow)."""
    entry_flush: float | None = None
    """An argument converted to `precision` that is smaller in magnitude
    than this becomes 0; `None` is gradual underflow."""


#: onnxruntime on the CPU, the module's own types (P3).
ONNXRUNTIME: Final[Arithmetic] = Arithmetic(
    "onnxruntime", None, ELEMENTARY_ERROR, SOFTMAX_ERROR
)

#: The NPU at -O0: every float value f16 (ADR 0033), the NPU's measured
#: kernels, and the INT8-aware bound for quantizers (ADR 0037).
NPU_O0: Final[Arithmetic] = Arithmetic(
    "npu -O0",
    "f16",
    NPU_ELEMENTARY_ERROR,
    NPU_SOFTMAX_ERROR,
    "discrete",
    NPU_SOFTMAX_FLOOR,
    NPU_ENTRY_FLUSH,
)


def unit_roundoff(element_type: str) -> float:
    return UNIT_ROUNDOFF[element_type] + REFERENCE_ROUNDOFF


def accumulation(terms: int, element_type: str) -> float:
    """The error scale of a `terms` long sum, relative to the sum of |terms|."""
    return math.sqrt(terms) * unit_roundoff(element_type)


def combined(*sigmas: np.ndarray) -> np.ndarray:
    """The error scale of the distance between two inexact evaluations whose
    errors are independent: the root sum of squares of their scales."""
    return np.sqrt(sum(np.square(np.asarray(s, dtype=np.float64)) for s in sigmas))


def compare(
    actual: np.ndarray,
    reference: np.ndarray,
    sigma: np.ndarray,
    discrete: np.ndarray | None = None,
) -> dict[str, float | bool]:
    """How far `actual` is from `reference`, against `CONFIDENCE * sigma`
    plus the deterministic quantization bound `discrete` (ADR 0037).

    `ratio` is the worst `|actual - reference| / bound` over the elements; it
    passes at 1 or below. An element with a zero bound must agree exactly.
    """
    bound = CONFIDENCE * np.asarray(sigma, dtype=np.float64)
    if discrete is not None:
        bound = bound + discrete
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
        "max_discrete": (
            float(np.max(discrete)) if discrete is not None and bound.size else 0.0
        ),
        "median_bound": float(np.median(bound)) if bound.size else 0.0,
        "max_abs_reference": (
            float(np.max(np.abs(reference))) if reference.size else 0.0
        ),
        "ratio": ratio,
        "passed": finite and ratio <= 1.0,
    }
