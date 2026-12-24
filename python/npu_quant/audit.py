# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Localizing the error of an INT8 model (P7-B, ADR 0055).

Two tools for `scripts/quant_audit.py`:

- **Variants of a quantized `npu` function** for the reference interpreter:
  the same module with chosen activation quantizers switched off, with
  chosen layers' weights and biases back in float, or with one per tensor
  activation quantizer replaced by a per channel one. A switched off pair is
  removed and its readers read the float value; a float weight is the
  float module's constant, found by the consumer's ONNX name. Nothing here
  changes what `npu-quantize` builds: the variants exist to ask which
  quantizer loses the signal.
- **TensorRT's entropy threshold search as published**, for comparison with
  `methods.entropy_symmetric`: the pseudo code of Migacz ("8-bit Inference
  with TensorRT", GTC 2017) with MXNet's smoothing of empty bins
  (`trt_entropy`), and NVIDIA's pytorch-quantization `_compute_amax_entropy`
  (`nvidia_entropy`), which copies the second bin's count into the first
  before the search.
"""

from __future__ import annotations

import copy
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from npu_frontend.mlir_reader import Function, Operation

CONTRACTIONS = ("conv2d", "matmul")


@dataclass(frozen=True)
class Pair:
    """One activation quantizer: an `npu.quantize` and the `npu.dequantize`
    that reads it."""

    quantize: Operation
    dequantize: Operation

    @property
    def name(self) -> str:
        """The producer's ONNX name (`<name>/quantize`, ADR 0049)."""
        return self.quantize.location.removesuffix("/quantize")


def activation_pairs(function: Function) -> list[Pair]:
    """Every quantize and dequantize pair of a function, in program order."""
    by_result = {op.result: op for op in function.operations}
    pairs = []
    for op in function.operations:
        if op.name != "dequantize" or not op.operands:
            continue
        source = by_result.get(op.operands[0])
        if source is not None and source.name == "quantize":
            pairs.append(Pair(source, op))
    return pairs


def _float_constants(float_function: Function) -> dict[str, list[Operation | None]]:
    """The operand producers of every contraction of the float module, by
    the contraction's ONNX name."""
    by_result = {op.result: op for op in float_function.operations}
    out: dict[str, list[Operation | None]] = {}
    for op in float_function.operations:
        if op.name in CONTRACTIONS:
            if op.location in out:
                raise ValueError(f"two contractions are named {op.location}")
            out[op.location] = [by_result.get(x) for x in op.operands]
    return out


def variant(
    quantized: Function,
    float_function: Function,
    *,
    activations: Collection[str] | None,
    float_weights: Collection[str] | None,
) -> Function:
    """`quantized` with only the activation pairs named in `activations`
    (by `Pair.name`; `None` keeps them all) and with the weights and bias of
    the contractions named in `float_weights` (by ONNX name; `None` names
    every contraction) taken from `float_function`."""
    by_result = {op.result: op for op in quantized.operations}
    rename: dict[str, str] = {}
    dropped: set[str] = set()
    for pair in activation_pairs(quantized):
        if activations is not None and pair.name not in activations:
            dropped |= {pair.quantize.result, pair.dequantize.result}
            rename[pair.dequantize.result] = pair.quantize.operands[0]
    constants = _float_constants(float_function)
    replace: dict[str, Operation] = {}
    for op in quantized.operations:
        if op.name not in CONTRACTIONS:
            continue
        if float_weights is not None and op.location not in float_weights:
            continue
        originals = constants[op.location]
        for index, operand in enumerate(op.operands[1:], start=1):
            source = by_result.get(operand)
            original = originals[index] if index < len(originals) else None
            if (
                source is not None
                and source.name == "dequantize"
                and original is not None
                and original.name == "constant"
            ):
                replace[operand] = original
    operations: list[Operation] = []
    for op in quantized.operations:
        if op.result in dropped:
            continue
        if op.result in replace:
            original = replace[op.result]
            operations.append(
                Operation(
                    op.result,
                    "constant",
                    [],
                    original.attributes,
                    original.result_type,
                    op.location,
                )
            )
            continue
        changed = copy.copy(op)
        changed.operands = [rename.get(x, x) for x in op.operands]
        operations.append(changed)
    out = copy.copy(quantized)
    out.operations = operations
    out.results = [rename.get(x, x) for x in quantized.results]
    return out


def per_channel(
    quantized: Function, name: str, scales: np.ndarray, zero_points: np.ndarray
) -> Function:
    """`quantized` with the activation pair `name` quantized per channel
    (axis 1, NCHW) with the given scales and zero points, in the pair's own
    storage type, whose range every zero point must fit (D-0098)."""
    pairs = {p.name: p for p in activation_pairs(quantized)}
    pair = pairs[name]
    channels = pair.quantize.result_type.shape[1]
    if len(scales) != channels or len(zero_points) != channels:
        raise ValueError(f"{name} has {channels} channels")
    storage = pair.quantize.result_type.element_type
    lo, hi = STORAGE_RANGE[storage]
    if np.any(np.asarray(zero_points) < lo) or np.any(np.asarray(zero_points) > hi):
        raise ValueError(
            f"{name} is stored {storage}: zero points must be {lo} to {hi}"
        )
    attributes = {
        "scales": [float(s) for s in scales],
        "zero_points": [int(z) for z in zero_points],
        "axis": 1,
    }
    operations = []
    for op in quantized.operations:
        if op.result in (pair.quantize.result, pair.dequantize.result):
            op = copy.copy(op)
            op.attributes = {**op.attributes, **attributes}
        operations.append(op)
    out = copy.copy(quantized)
    out.operations = operations
    return out


def retune(quantized: Function, name: str, scale: float, zero_point: int) -> Function:
    """`quantized` with the per tensor activation pair `name` given another
    scale and zero point (its storage type unchanged)."""
    pair = {p.name: p for p in activation_pairs(quantized)}[name]
    operations = []
    for op in quantized.operations:
        if op.result in (pair.quantize.result, pair.dequantize.result):
            op = copy.copy(op)
            op.attributes = {
                **op.attributes,
                "scales": [float(scale)],
                "zero_points": [int(zero_point)],
            }
        operations.append(op)
    out = copy.copy(quantized)
    out.operations = operations
    return out


def producer_in(float_function: Function, quantized: Function, pair: Pair) -> Operation:
    """The float module's op that produces the value `pair` quantizes: the
    op of the same name and type as the producer in the quantized module.
    Of ops sharing a name (a matmul and the add of its bias), the last."""
    by_result = {op.result: op for op in quantized.operations}
    source = by_result.get(pair.quantize.operands[0])
    if source is None:
        raise ValueError(f"{pair.name} quantizes a function argument")
    candidates = [
        op
        for op in float_function.operations
        if op.location == source.location
        and op.name == source.name
        and op.result_type == source.result_type
    ]
    if not candidates:
        raise ValueError(
            f"the float module has no {source.name} named {source.location}"
        )
    return candidates[-1]


def float_counterpart(float_function: Function, op: Operation) -> Operation:
    """The float module's op that `op` of the quantized module stands for:
    the same name and the same type of op. A name alone is not enough,
    because a Gemm imports as a matmul and the add of its bias under one
    name (D-0097)."""
    candidates = [
        o
        for o in float_function.operations
        if o.location == op.location and o.name == op.name
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"the float module has {len(candidates)} {op.name} ops named {op.location}"
        )
    return candidates[0]


#: The integers each activation storage type holds.
STORAGE_RANGE: dict[str, tuple[int, int]] = {"ui8": (0, 255), "i8": (-128, 127)}


def per_channel_minmax(
    low: np.ndarray, high: np.ndarray, storage: str = "ui8"
) -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric 256 level scales and zero points of per channel ranges, as
    `methods.parameters` computes one per tensor quantizer. For a pair stored
    `i8` the zero points move down by 128: the same grid, in that type."""
    scales, zeros = [], []
    for lo, hi in zip(low, high, strict=True):
        p = _parameters(float(lo), float(hi))
        scales.append(p[0])
        zeros.append(p[1])
    shift = STORAGE_RANGE[storage][0]
    return np.asarray(scales), np.asarray(zeros) + shift


def _parameters(lo: float, hi: float) -> tuple[float, int]:
    from . import methods

    p = methods.parameters(lo, hi, symmetric=False, nonnegative=lo >= 0.0)
    return p.scale, p.zero_point


# =============================================================================
# TensorRT's entropy search as published.
# =============================================================================


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """`KL(P || Q)` of two unnormalised histograms; infinite where `Q` is 0
    and `P` is not (scipy.stats.entropy's convention)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p, q = p / p.sum(), q / q.sum()
    present = p > 0
    if np.any(q[present] == 0):
        return float("inf")
    return float(np.sum(p[present] * np.log(p[present] / q[present])))


def smooth(p: np.ndarray, eps: float = 0.0001) -> np.ndarray | None:
    """MXNet's `_smooth_distribution`: move `eps` of mass into every empty
    bin, taken evenly from the others; `None` when that is not possible."""
    zeros = (p == 0).astype(np.float64)
    nonzeros = 1.0 - zeros
    n_zeros = float(zeros.sum())
    n_nonzeros = float(p.size) - n_zeros
    if n_nonzeros == 0:
        return None
    eps1 = eps * n_zeros / n_nonzeros
    if eps1 >= 1.0:
        return None
    out = p.astype(np.float64) / float(p.sum())
    out = out + eps * zeros - eps1 * nonzeros
    if np.any(out <= 0):
        return None
    return np.asarray(out)


def trt_entropy(counts: np.ndarray, levels: int = 128) -> int:
    """The number of bins of the `|x|` histogram TensorRT's search keeps:
    for `i` from `levels` to every bin, `P` is the first `i` bins with the
    rest added to the last, `Q` the first `i` bins merged into `levels`
    chunks of `i // levels` bins (the remainder in the last) and spread
    evenly over each chunk's nonempty bins; the smallest `KL` after
    smoothing wins, the first of ties."""
    counts = np.asarray(counts, dtype=np.float64)
    best: tuple[float, int] | None = None
    for i in range(levels, len(counts) + 1):
        window = counts[:i]
        p = window.copy()
        p[-1] += counts[i:].sum()
        chunk = np.minimum(np.arange(i) // (i // levels), levels - 1)
        nonempty = window != 0
        mass = np.bincount(chunk, weights=window, minlength=levels)
        used = np.bincount(chunk, weights=nonempty.astype(np.float64), minlength=levels)
        spread = np.divide(mass, used, out=np.zeros(levels), where=used > 0)
        q = np.where(nonempty, spread[chunk], 0.0)
        ps, qs = smooth(p), smooth(q)
        if ps is None or qs is None:
            continue
        divergence = kl(ps, qs)
        if best is None or divergence < best[0]:
            best = (divergence, i)
    if best is None:
        return len(counts)
    return best[1]


def nvidia_entropy(counts: np.ndarray, unsigned: bool, start: int = 128) -> int:
    """pytorch-quantization's `_compute_amax_entropy` at stride 1: the bin
    count whose window has the smallest `KL`, the last of ties. It sets
    `bins[0] = bins[1]` first, and uses 256 levels for an unsigned tensor,
    128 for a signed one."""
    bins = np.asarray(counts, dtype=np.float64).copy()
    bins[0] = bins[1]
    levels = 1 << (7 + int(unsigned))
    divergences = []
    for i in range(start, len(bins) + 1):
        space = np.linspace(0, i, num=levels + 1)
        digitized = np.digitize(np.arange(i), space) - 1
        nonempty = bins[:i] != 0
        density = np.bincount(
            digitized[nonempty], weights=bins[:i][nonempty], minlength=levels
        )
        counted = np.bincount(digitized[nonempty], minlength=levels)
        spread = np.divide(density, counted, out=np.zeros(levels), where=counted > 0)
        new = np.where(nonempty, spread[digitized], 0.0)
        reference = bins[:i].copy()
        reference[-1] += bins[i:].sum()
        divergences.append(kl(reference, new) if new.sum() > 0 else float("inf"))
    values = np.asarray(divergences)
    last = len(values) - 1 - int(np.argmin(values[::-1]))
    return last + start
