# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The accumulation study: does the NPU sum an f16 contraction in f16 or f32?

The `npu` dialect left the accumulator of an f16 contraction open (P3), and
OpenVINO IR cannot state one (ADR 0033): Intel's compiler chooses. This
module builds the microbenchmarks that tell the possibilities apart, and the
arithmetic of each possibility, so that `scripts/accumulation_study.py` can
run them through the whole pipeline (import, -O0, serialize, compile, the
NPU) and see which one the device's bits match.

**Every probe is exact in f16 on the way in.** Each input and weight is an
f16 value, so the Convert at the entry and the rounding of the weights
(ADR 0033) change nothing, and what the device returns differs between the
hypotheses only through how it sums. Each output element of a probe is one
**pattern**: a list of terms `x_i * w_i` whose exact sum is known, chosen so
that the hypotheses give different f16 results:

- ``ones``: 4092 terms of 1. A running f16 total stops at 2048, because
  2048 + 1 rounds back to 2048 (ties to even); an f32 total reaches 4092.
- ``absorb``: 2048, then 1s. The same loss behind a large first term,
  which a pairwise f16 sum would not have.
- ``absorb_quarter``: 2048, then 0.25s: below half an f16 ulp of 2048, so
  even pairwise f16 sums lose part of them.
- ``random_positive_*`` and ``random_signed_*``: f16 values from fixed
  seeds. An f16 total of thousands of terms is many ulps from the exact sum
  in any order; an f32 total almost always rounds to the same f16 as the
  exact sum.
- ``overflow``: 60000, 60000, -60000, -60000. The exact sum is 0; any f16
  running total passes 65504 and becomes infinite (or NaN).
- ``exact_products``: 64.0625 * 64.0625 - 64 * 64.125 = 2^-8. Zero if each
  product is rounded to f16 before it is summed.
- ``wide``: 2^24 + 1 - 2^24 = 1, with 2^24 as 4096 * 4096. A sequential f32
  total loses the 1 (2^24 + 1 is not an f32), a wider accumulator or another
  order keeps it.
- ``round_*``: 1 plus a fraction of the f16 ulp of 1 (2^-10), including the
  ties: which way the single final rounding goes (nearest even, or toward
  zero).
- ``subnormal_*``: a result in f16's subnormal range: kept, or flushed to 0.

The hypotheses (`HYPOTHESES`) are computed from the same terms in the
order the probe lists them. A device can sum in another order; the patterns
are built so that the f16 hypotheses fail in every order (``ones``,
``overflow``, the random sums), and the order only matters to ``wide``.

Needs numpy and onnx only: the probes and the hypotheses are testable
without OpenVINO or a device (`test_accumulation.py`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

OPSET: Final[int] = 23
_IR_VERSION: Final[int] = 10
F32 = TensorProto.FLOAT

#: The terms of each long pattern: 4096, twice the f16 integer limit 2048.
TERMS: Final[int] = 4096

#: The seed of the random patterns.
SEED: Final[int] = 20261223

#: f16's ulp of 1.
ULP1: Final[float] = 2.0**-10

#: Half the gap between 1 and the next number (as `tolerances.UNIT_ROUNDOFF`;
#: repeated so that this module needs numpy and onnx only).
UNIT_ROUNDOFF: Final[dict[str, float]] = {"f32": 2.0**-24, "f16": 2.0**-11}


def f16(values: np.ndarray | float | Sequence[float]) -> np.ndarray:
    """`values` rounded to f16 (nearest, ties to even), as float64."""
    return np.asarray(values, np.float64).astype(np.float16).astype(np.float64)


def f16_toward_zero(value: float) -> float:
    """`value` rounded to f16 toward zero."""
    nearest = float(f16(value))
    if abs(nearest) <= abs(value) or not np.isfinite(nearest):
        return nearest
    return float(np.nextafter(np.float16(nearest), np.float16(0.0)))


def is_f16(values: np.ndarray) -> bool:
    return bool(np.all(f16(values) == np.asarray(values, np.float64)))


# =============================================================================
# Patterns and the hypotheses about how they are summed.
# =============================================================================


@dataclass(frozen=True)
class Pattern:
    """One output element: the sum of `x[i] * w[i]` (or of `x[i]`, for a pool)."""

    name: str
    x: np.ndarray
    w: np.ndarray

    @property
    def terms(self) -> np.ndarray:
        return self.x * self.w

    @property
    def exact(self) -> float:
        """The exact sum: every term is a product of two f16 values, exact in
        float64, and the sums here stay far inside float64's exact range."""
        return float(np.sum(self.terms))


def _sequential(terms: np.ndarray, dtype: type) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        total = dtype(0)
        for term in terms:
            total = dtype(np.float64(total) + np.float64(dtype(term)))
    return float(total)


def _pairwise(terms: np.ndarray, dtype: type) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        level = [dtype(t) for t in terms]
        while len(level) > 1:
            paired = [
                dtype(np.float64(level[i]) + np.float64(level[i + 1]))
                for i in range(0, len(level) - 1, 2)
            ]
            if len(level) % 2:
                paired.append(level[-1])
            level = paired
    return float(level[0])


def _with_rounded_products(terms: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        return float(f16(np.sum(f16(terms))))


#: Each hypothesis maps a pattern's terms to the result it predicts. A
#: contraction's result is f16 in the IR, but where the result leaves the
#: model, Intel's compiler may fuse the Convert to f32 at the exit into the
#: contraction and write the f32 accumulator directly; the `_f32` forms are
#: that case, the `_then_f16` forms a result rounded to f16.
HYPOTHESES: Final[dict[str, Callable[[np.ndarray], float]]] = {
    # The exact sum, rounded once: what an accumulator wider than f32 gives.
    "exact_then_f16": lambda t: float(f16(np.sum(t))),
    "exact_then_f32": lambda t: float(np.float32(np.sum(t))),
    "f32_sequential_then_f16": lambda t: float(f16(_sequential(t, np.float32))),
    "f32_sequential": lambda t: _sequential(t, np.float32),
    "f32_pairwise_then_f16": lambda t: float(f16(_pairwise(t, np.float32))),
    "f32_pairwise": lambda t: _pairwise(t, np.float32),
    "f16_products_exact_sum": _with_rounded_products,
    "f16_sequential": lambda t: _sequential(t, np.float16),
    "f16_pairwise": lambda t: _pairwise(t, np.float16),
    "exact_then_f16_toward_zero": lambda t: f16_toward_zero(float(np.sum(t))),
}

#: The hypotheses that sum in f16; the study refutes each one by a pattern
#: where it is wrong.
F16_ACCUMULATION: Final[tuple[str, ...]] = ("f16_sequential", "f16_pairwise")


def _padded(values: Sequence[float], length: int) -> np.ndarray:
    out = np.zeros(length)
    out[: len(values)] = values
    return out


def long_patterns(length: int = TERMS) -> list[Pattern]:
    """The patterns of a `length` term contraction (MatMul, Convolution)."""
    rng = np.random.default_rng(SEED)
    ones = np.ones(length)
    patterns = [
        Pattern("ones", ones, _padded([1.0] * (length - 4), length)),
        Pattern("absorb", ones, _padded([2048.0] + [1.0] * (length - 5), length)),
        Pattern(
            "absorb_quarter", ones, _padded([2048.0] + [0.25] * (length - 5), length)
        ),
    ]
    for index in range(8):
        patterns.append(
            Pattern(
                f"random_positive_{index}", ones, f16(rng.uniform(0.5, 1.0, length))
            )
        )
    for index in range(8):
        patterns.append(
            Pattern(f"random_signed_{index}", ones, f16(rng.standard_normal(length)))
        )
    patterns += [
        Pattern(
            "overflow", ones, _padded([60000.0, 60000.0, -60000.0, -60000.0], length)
        ),
        Pattern(
            "overflow_spread",
            ones,
            _spread({0: 60000.0, length // 2: 60000.0, length // 2 + 1: -60000.0,
                     length - 1: -60000.0}, length),  # fmt: skip
        ),
    ]
    patterns += short_patterns(length)
    return patterns


def _spread(values: dict[int, float], length: int) -> np.ndarray:
    out = np.zeros(length)
    for index, value in values.items():
        out[index] = value
    return out


def short_patterns(length: int) -> list[Pattern]:
    """The patterns that need only a few terms (`length` at least 9)."""
    patterns = [
        Pattern(
            "exact_products",
            _padded([64.0625, 64.0], length),
            _padded([64.0625, -64.125], length),
        ),
        Pattern(
            "wide",
            _spread({0: 4096.0, 1: 1.0, length - 1: 4096.0}, length),
            _spread({0: 4096.0, 1: 1.0, length - 1: -4096.0}, length),
        ),
        Pattern(
            "absorb_short",
            np.ones(length),
            _padded([2048.0] + [1.0] * min(8, length - 1), length),
        ),
    ]
    for sign, label in ((1.0, "pos"), (-1.0, "neg")):
        for fraction in (0.25, 0.5, 0.75, 1.5, 2.5):
            tag = str(fraction).replace(".", "p")
            patterns.append(
                Pattern(
                    f"round_{label}_{tag}",
                    np.ones(length),
                    _padded([sign, sign * fraction * ULP1], length),
                )
            )
    patterns += [
        # 1.5 * 2^-14 - 2^-14 = 2^-15: two normal f16 terms, a subnormal sum.
        Pattern(
            "subnormal_sum",
            np.ones(length),
            _padded([1.5 * 2.0**-14, -(2.0**-14)], length),
        ),
        # A subnormal weight times 1.
        Pattern("subnormal_weight", np.ones(length), _padded([2.0**-20], length)),
    ]
    return patterns


def pool_patterns(length: int) -> list[Pattern]:
    """The patterns of a `length` element average pool: the terms are the
    inputs, and the pool divides their sum by `length`, a power of two."""
    rng = np.random.default_rng(SEED + 1)
    ones = np.ones(length)
    patterns = [
        Pattern("ones", ones, ones),
        Pattern("absorb", _padded([2048.0] + [1.0] * (length - 1), length), ones),
        Pattern("absorb_quarter", _padded([2048.0] + [0.25] * (length - 1), length),
                ones),  # fmt: skip
        Pattern("overflow", _padded([60000.0, 60000.0, -60000.0, -60000.0], length),
                ones),  # fmt: skip
    ]
    for index in range(4):
        patterns.append(
            Pattern(
                f"random_positive_{index}", f16(rng.uniform(0.5, 1.0, length)), ones
            )
        )
        patterns.append(
            Pattern(f"random_signed_{index}", f16(rng.standard_normal(length)), ones)
        )
    return patterns


# =============================================================================
# The probes: ONNX models whose outputs are the patterns' sums.
# =============================================================================


@dataclass
class Probe:
    """One microbenchmark: a model, its input, and the pattern behind each of
    the outputs it is read at."""

    name: str
    op: str
    """The ovir op whose accumulation it measures."""
    model: ModelProto
    inputs: dict[str, np.ndarray]
    patterns: list[Pattern]
    read: Callable[[np.ndarray], np.ndarray]
    """The pattern results, in order, from the model's (only) output."""
    divisor: float = 1.0
    """What the op divides the sum by (an average pool), a power of two."""
    notes: list[str] = field(default_factory=list)


def _model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: dict[str, tuple[int, ...]],
    output: tuple[str, tuple[int, ...]],
    initializers: dict[str, np.ndarray],
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, F32, list(s)) for n, s in inputs.items()],
        [helper.make_tensor_value_info(output[0], F32, list(output[1]))],
        initializer=[
            numpy_helper.from_array(a.astype(np.float32), n)
            for n, a in initializers.items()
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="npu-mlir accumulation study",
    )
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def matmul_probe(length: int = TERMS) -> Probe:
    """x [P, K] times w [K, P]: pattern p is the diagonal element (p, p)."""
    patterns = long_patterns(length)
    count = len(patterns)
    x = np.stack([p.x for p in patterns])
    w = np.stack([p.w for p in patterns], axis=1)
    model = _model(
        "accumulation_matmul",
        [helper.make_node("MatMul", ["x", "w"], ["y"], name="matmul")],
        {"x": (count, length)},
        ("y", (count, count)),
        {"w": w},
    )
    return Probe(
        f"matmul_k{length}",
        "MatMul",
        model,
        {"x": x.astype(np.float32)},
        patterns,
        lambda y: np.diagonal(y.reshape(count, count)).copy(),
    )


def conv1x1_probe(length: int = TERMS) -> Probe:
    """A 1x1 convolution over `length` channels: pattern p is output channel
    p at spatial position p of a 1 x P row."""
    patterns = long_patterns(length)
    count = len(patterns)
    x = np.stack([p.x for p in patterns], axis=1).reshape(1, length, 1, count)
    w = np.stack([p.w for p in patterns]).reshape(count, length, 1, 1)
    model = _model(
        "accumulation_conv1x1",
        [helper.make_node("Conv", ["x", "w"], ["y"], name="conv")],
        {"x": (1, length, 1, count)},
        ("y", (1, count, 1, count)),
        {"w": w},
    )
    return Probe(
        f"conv1x1_k{length}",
        "Convolution",
        model,
        {"x": x.astype(np.float32)},
        patterns,
        lambda y: np.array([y.reshape(count, count)[p, p] for p in range(count)]),
    )


def conv3x3_probe(channels: int = 512) -> Probe:
    """A 3x3 convolution, stride 3, over `channels` channels (9 * channels
    terms): pattern p is output channel p at the window of output column p.
    A pattern's term i is channel i // 9, kernel row (i % 9) // 3, column
    i % 3."""
    length = 9 * channels
    patterns = long_patterns(length)
    count = len(patterns)
    x = np.zeros((1, channels, 3, 3 * count))
    for p, pattern in enumerate(patterns):
        x[0, :, :, 3 * p : 3 * p + 3] = pattern.x.reshape(channels, 3, 3)
    w = np.stack([p.w.reshape(channels, 3, 3) for p in patterns])
    model = _model(
        "accumulation_conv3x3",
        [
            helper.make_node(
                "Conv",
                ["x", "w"],
                ["y"],
                name="conv",
                kernel_shape=[3, 3],
                strides=[3, 3],
            )
        ],
        {"x": (1, channels, 3, 3 * count)},
        ("y", (1, count, 1, count)),
        {"w": w},
    )
    return Probe(
        f"conv3x3_c{channels}",
        "Convolution",
        model,
        {"x": x.astype(np.float32)},
        patterns,
        lambda y: np.array([y.reshape(count, count)[p, p] for p in range(count)]),
    )


def depthwise_probe() -> Probe:
    """A 3x3 depthwise convolution (GroupConvolution, 9 terms per output):
    pattern p is channel p of a 3x3 input."""
    patterns = short_patterns(9)
    rng = np.random.default_rng(SEED + 2)
    for index in range(8):
        patterns.append(
            Pattern(
                f"random_signed_{index}",
                f16(rng.standard_normal(9) * 8.0),
                f16(rng.standard_normal(9)),
            )
        )
    count = len(patterns)
    x = np.stack([p.x.reshape(3, 3) for p in patterns])[None]
    w = np.stack([p.w.reshape(1, 3, 3) for p in patterns])
    model = _model(
        "accumulation_depthwise",
        [
            helper.make_node(
                "Conv", ["x", "w"], ["y"], name="depthwise", kernel_shape=[3, 3],
                group=count,
            )
        ],  # fmt: skip
        {"x": (1, count, 3, 3)},
        ("y", (1, count, 1, 1)),
        {"w": w},
    )
    return Probe(
        "depthwise_k9",
        "GroupConvolution",
        model,
        {"x": x.astype(np.float32)},
        patterns,
        lambda y: y.reshape(-1).copy(),
    )


def avgpool_probe(side: int = 32) -> Probe:
    """A global average pool over `side` x `side` (a power of two): pattern p
    is channel p."""
    length = side * side
    patterns = pool_patterns(length)
    count = len(patterns)
    x = np.stack([p.x.reshape(side, side) for p in patterns])[None]
    model = _model(
        "accumulation_avgpool",
        [helper.make_node("GlobalAveragePool", ["x"], ["y"], name="pool")],
        {"x": (1, count, side, side)},
        ("y", (1, count, 1, 1)),
        {},
    )
    return Probe(
        f"avgpool_k{length}",
        "AvgPool",
        model,
        {"x": x.astype(np.float32)},
        patterns,
        lambda y: y.reshape(-1).copy(),
        divisor=float(length),
    )


def attention_probe(keys: int = TERMS) -> Probe:
    """Attention with q = k = 0, so every score is 0 and every weight is
    exactly 1 / keys (a power of two): the output is the mean of each value
    column, and pattern p is column p. This sums twice, the softmax's
    denominator (keys exponentials of 0, each 1) and the weighted values."""
    patterns = pool_patterns(keys)
    count = len(patterns)
    depth = 64
    v = np.stack([p.x for p in patterns], axis=1).reshape(1, 1, keys, count)
    # The value columns must be as wide as the head size for Attention's
    # shapes (q, k and v share the last axis here), so the patterns are
    # padded with zero columns to `depth`.
    width = max(depth, count)
    v_full = np.zeros((1, 1, keys, width))
    v_full[..., :count] = v
    model = _model(
        "accumulation_attention",
        [helper.make_node("Attention", ["q", "k", "v"], ["y"], name="attention")],
        {"q": (1, 1, 1, width), "k": (1, 1, keys, width), "v": (1, 1, keys, width)},
        ("y", (1, 1, 1, width)),
        {},
    )
    return Probe(
        f"attention_keys{keys}",
        "ScaledDotProductAttention",
        model,
        {
            "q": np.zeros((1, 1, 1, width), np.float32),
            "k": np.zeros((1, 1, keys, width), np.float32),
            "v": v_full.astype(np.float32),
        },
        patterns,
        lambda y: y.reshape(-1)[:count].copy(),
        divisor=float(keys),
    )


def probes() -> list[Probe]:
    """Every probe of the study."""
    return [
        matmul_probe(),
        conv1x1_probe(),
        conv3x3_probe(),
        depthwise_probe(),
        avgpool_probe(),
        attention_probe(),
    ]


def predictions(probe: Probe) -> dict[str, np.ndarray]:
    """What each hypothesis predicts for each of the probe's patterns."""
    out = {}
    for name, hypothesis in HYPOTHESES.items():
        values = []
        for pattern in probe.patterns:
            # A pool divides by a power of two, which is exact unless the
            # result is subnormal; the hypothesis is about the sum.
            values.append(hypothesis(pattern.terms / probe.divisor))
        out[name] = np.asarray(values)
    return out


def same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise bitwise agreement as f32 (the models' outputs are f32, and
    every hypothesis value is an f32 or an f16); NaN equals NaN."""
    a32 = np.asarray(a, np.float64).astype(np.float32)
    b32 = np.asarray(b, np.float64).astype(np.float32)
    return np.asarray(
        (a32.view(np.uint32) == b32.view(np.uint32)) | (np.isnan(a32) & np.isnan(b32))
    )


def classify(probe: Probe, measured: np.ndarray) -> dict[str, Any]:
    """Which hypotheses the measured results match, pattern by pattern."""
    predicted = predictions(probe)
    names = [p.name for p in probe.patterns]
    per_hypothesis = {}
    for hypothesis, values in predicted.items():
        agree = same(measured, values)
        per_hypothesis[hypothesis] = {
            "matches": int(np.sum(agree)),
            "of": len(names),
            "mismatched_patterns": [
                n for n, a in zip(names, agree, strict=True) if not a
            ],
        }
    patterns = []
    for i, (pattern, value) in enumerate(zip(probe.patterns, measured, strict=True)):
        exact = pattern.exact / probe.divisor
        scale = float(np.sum(np.abs(pattern.terms))) / probe.divisor
        error = abs(float(value) - exact)
        patterns.append(
            {
                "name": pattern.name,
                "terms": int(np.count_nonzero(pattern.terms)),
                "exact": exact,
                "measured": float(value),
                "predicted": {h: float(v[i]) for h, v in predicted.items()},
                # The error against the scale of an accumulation's error,
                # `u * sum |terms|`, in f32's u and in f16's.
                "error_units_f32": (
                    error / (UNIT_ROUNDOFF["f32"] * scale) if scale else 0.0
                ),
                "error_units_f16": (
                    error / (UNIT_ROUNDOFF["f16"] * scale) if scale else 0.0
                ),
            }
        )
    return {"patterns": patterns, "hypotheses": per_hypothesis}
