# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The numpy reference interpreter of the `npu` dialect, with derived tolerances.

Law 1 asks for two references from P4 on: onnxruntime, and this. It executes
the **verified `npu` module** (ADR 0029), read from the generic form
`npu-opt` printed (`mlir_reader.py`), and not the ONNX graph, for two
reasons. Interpreting ONNX would be a second onnxruntime and would check
nothing onnxruntime does not; interpreting the module checks the importer
too, because the module is what the importer made. And from P4 on, every
later stage of the compiler is checked against the module it was given.

**Written from the op descriptions in `NPUOps.td`, not from onnxruntime.**
Ported from v2's `refexec.py` and `refgraph.py` at e1a94d3 (ADR 0027) in
structure: one function per op, every op listed so an op added to the
dialect and not here raises by name, the convolution as whole tensor
contractions over sliding windows, and the pooling with an explicit count
of contributing elements. The op set and the arithmetic are 3.0.0's.

**Float64, and a tolerance from the computation itself.** Each value is
computed in float64, so the reference's own rounding is negligible. Beside
the exact evaluation (sample 0) the interpreter runs `SAMPLES` perturbed
ones in the same pass, stacked on a leading axis: after every op, each
perturbed sample's result moves by a uniform random fraction of that op's
own rounding scale, the error a float32 (or float16) implementation of the
op may make (`tolerances.py`). The spread of the samples at the outputs is
then how far a low precision evaluation of this graph, with these weights
and this input, can plausibly land, propagated through the graph's real
derivatives rather than bounded through absolute values. This is Monte
Carlo arithmetic (Parker, Pierce and Eggert, "Monte Carlo Arithmetic", IEEE
Computing in Science and Engineering 2(4), 2000) on the standard rounding
model; ADR 0029 records why the analytic bounds were not usable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import tolerances
from .mlir_reader import Function, Operation, TensorType

Array = np.ndarray

#: Perturbed evaluations per run, beside the exact one.
SAMPLES: Final[int] = 16

#: The seed of the perturbations, so a tolerance reproduces exactly.
DEFAULT_SEED: Final[int] = 20261223


class ExecutionError(Exception):
    """The module holds something this interpreter cannot execute."""


@dataclass
class Bounded:
    """An output: its exact value and the error scale of a low precision run."""

    value: Array
    error: Array

    @property
    def tolerance(self) -> Array:
        return tolerances.CONFIDENCE * self.error


@dataclass
class _Op:
    """One op being executed. Every array has the sample axis in front."""

    operation: Operation
    inputs: list[Array]
    input_type: str
    """The element type of the first operand (the float side of a quantize)."""
    rng: np.random.Generator
    precision: str | None = None
    """The element type every float op computes in, when it is not the
    module's own: a compiler that lowers an f32 module to f16 (ADR 0033)."""

    @property
    def attributes(self) -> dict[str, Any]:
        return self.operation.attributes

    @property
    def result_type(self) -> TensorType:
        return self.operation.result_type

    def computed(self, element_type: str) -> str:
        """The type a value of `element_type` is computed in."""
        if self.precision and element_type in tolerances.UNIT_ROUNDOFF:
            return self.precision
        return element_type

    def u(self, element_type: str | None = None) -> float:
        return tolerances.unit_roundoff(
            self.computed(element_type or self.result_type.element_type)
        )

    def eta(self) -> float:
        return tolerances.UNDERFLOW[self.computed(self.result_type.element_type)]

    def accumulation(self, terms: int) -> float:
        return tolerances.accumulation(
            terms, self.computed(self.result_type.element_type)
        )

    def rounding(self, value: Array) -> Array:
        """The scale of one rounding of `value` to the result type."""
        return self.u() * np.abs(value) + self.eta()

    def perturb(self, value: Array, scale: Array | float) -> Array:
        """`value` with every sample but the exact one moved within `scale`."""
        scale = np.broadcast_to(scale, value.shape[1:])
        noise = self.rng.uniform(-1.0, 1.0, size=(value.shape[0] - 1, *value.shape[1:]))
        moved = value.copy()
        moved[1:] += noise * scale
        return moved


def _exact(array: Array) -> Array:
    """Sample 0, the exact evaluation."""
    return array[0]


# =============================================================================
# Windowed arithmetic, shared by the convolution and the pools.
# =============================================================================


def _windows(
    x: Array,
    kernel: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    dilations: Sequence[int],
    fill: float = 0.0,
) -> Array:
    """`[N, C, outH, outW, kH, kW]` windows of `x`, padded with `fill`.

    The output extent is the floor of `(in + pads - effectiveKernel) / stride
    + 1`, which slicing the full set of windows with the stride gives exactly.
    """
    top, left, bottom, right = pads
    padded = np.pad(
        x, ((0, 0), (0, 0), (top, bottom), (left, right)), constant_values=fill
    )
    dh, dw = dilations
    eh = dh * (kernel[0] - 1) + 1
    ew = dw * (kernel[1] - 1) + 1
    view = sliding_window_view(padded, (eh, ew), axis=(2, 3))
    return view[:, :, :: strides[0], :: strides[1], ::dh, ::dw]


def _conv(x: Array, w: Array, attributes: dict[str, Any]) -> Array:
    """A grouped convolution of an NCHW batch with one OIHW filter."""
    group = int(attributes.get("group", 1))
    out_channels, group_channels, kh, kw = w.shape
    windows = _windows(
        x, (kh, kw), attributes["strides"], attributes["pads"], attributes["dilations"]
    )
    if group == 1:
        out = np.tensordot(windows, w, axes=([1, 4, 5], [1, 2, 3]))
        return np.ascontiguousarray(out.transpose(0, 3, 1, 2))
    per_group = out_channels // group
    if group_channels == 1 and per_group == 1:
        return np.einsum("nchwij,cij->nchw", windows, w[:, 0])
    parts = []
    for g in range(group):
        part = windows[:, g * group_channels : (g + 1) * group_channels]
        weights = w[g * per_group : (g + 1) * per_group]
        parts.append(np.tensordot(part, weights, axes=([1, 4, 5], [1, 2, 3])))
    return np.ascontiguousarray(np.concatenate(parts, axis=3).transpose(0, 3, 1, 2))


def _batched(apply: Callable[[Array], Array], x: Array) -> Array:
    """Applies an NCHW function to `[samples, N, C, H, W]` by folding the axes."""
    samples, batch = x.shape[:2]
    out = apply(x.reshape(samples * batch, *x.shape[2:]))
    return out.reshape(samples, batch, *out.shape[1:])


# =============================================================================
# The ops. Each returns the stacked result and that op's own rounding scale.
# =============================================================================

Result = tuple[Array, Array | float]


def _constant(op: _Op) -> Result:
    value = np.asarray(op.attributes["value"]).astype(np.float64)
    element_type = op.result_type.element_type
    if op.computed(element_type) != element_type:
        # A weight rounded once to the compute type, as the lowering does.
        return value[None], op.rounding(value)
    return value[None], 0.0


def _aligned(op: _Op) -> list[Array]:
    """The operands with equal rank behind the sample axis.

    Numpy aligns shapes from the right, which is ONNX's broadcasting too, but
    the sample axis in front would then line up with a real axis of a lower
    rank operand. Unit axes are inserted after the sample axis instead.
    """
    rank = max(x.ndim for x in op.inputs)
    return [
        x.reshape(x.shape[0], *([1] * (rank - x.ndim)), *x.shape[1:]) for x in op.inputs
    ]


def _add(op: _Op) -> Result:
    a, b = _aligned(op)
    value = a + b
    return value, op.rounding(_exact(value))


def _mul(op: _Op) -> Result:
    a, b = _aligned(op)
    value = a * b
    return value, op.rounding(_exact(value))


def _relu(op: _Op) -> Result:
    (x,) = op.inputs
    return np.maximum(x, 0.0), 0.0


def _clamp(op: _Op) -> Result:
    (x,) = op.inputs
    return np.clip(x, op.attributes["min"], op.attributes["max"]), 0.0


def _elementary(op: _Op, value: Array, x: Array) -> Result:
    approximation = (
        tolerances.ELEMENTARY_ERROR * op.u() * np.maximum(np.abs(_exact(x)), 1.0)
    )
    return value, approximation + op.eta()


def _sigmoid(op: _Op) -> Result:
    (x,) = op.inputs
    with np.errstate(over="ignore"):
        value = 1.0 / (1.0 + np.exp(-x))
    return _elementary(op, value, x)


def _hard_sigmoid(op: _Op) -> Result:
    (x,) = op.inputs
    value = np.clip(op.attributes["alpha"] * x + op.attributes["beta"], 0.0, 1.0)
    return _elementary(op, value, x)


def _hard_swish(op: _Op) -> Result:
    (x,) = op.inputs
    return _elementary(op, x * np.clip(x / 6.0 + 0.5, 0.0, 1.0), x)


_ERF: Final = np.frompyfunc(math.erf, 1, 1)


def _gelu(op: _Op) -> Result:
    (x,) = op.inputs
    erf = _ERF(x / math.sqrt(2.0)).astype(np.float64)
    return _elementary(op, 0.5 * x * (1.0 + erf), x)


def _conv2d(op: _Op) -> Result:
    x, w = op.inputs[0], op.inputs[1]
    attributes = op.attributes

    def conv(batch: Array, filters: Array) -> Array:
        return _batched(lambda folded: _conv(folded, filters, attributes), batch)

    if w.shape[0] == 1:
        value = conv(x, w[0])
    else:
        # A filter that is itself computed (a dequantized weight) has its own
        # samples, so each sample convolves with its own filter.
        value = np.concatenate(
            [conv(x[s : s + 1], w[s]) for s in range(x.shape[0])], axis=0
        )
    magnitude = _conv(np.abs(_exact(x)), np.abs(_exact(w)), attributes)
    terms = int(np.prod(w.shape[2:]))
    if len(op.inputs) == 3:
        bias = op.inputs[2]
        value = value + bias[:, None, :, None, None]
        magnitude = magnitude + np.abs(_exact(bias))[None, :, None, None]
        terms += 1
    return value, op.accumulation(terms) * magnitude + op.rounding(_exact(value))


def _pool(op: _Op, x: Array, fill: float) -> Array:
    attributes = op.attributes
    return _windows(
        x, attributes["kernel"], attributes["strides"], attributes["pads"], (1, 1), fill
    )


def _max_pool2d(op: _Op) -> Result:
    (x,) = op.inputs
    return _batched(lambda folded: _pool(op, folded, -np.inf).max(axis=(4, 5)), x), 0.0


def _avg_pool2d(op: _Op) -> Result:
    (x,) = op.inputs
    ones = np.ones((1, 1, *x.shape[3:]))
    count = _pool(op, ones, 0.0).sum(axis=(4, 5))
    value = _batched(lambda folded: _pool(op, folded, 0.0).sum(axis=(4, 5)) / count, x)
    magnitude = _pool(op, np.abs(_exact(x)), 0.0).sum(axis=(4, 5)) / count
    kernel = int(np.prod(op.attributes["kernel"]))
    return value, op.accumulation(kernel) * magnitude + op.rounding(_exact(value))


def _matmul(op: _Op) -> Result:
    a, b = _aligned(op)
    value = np.matmul(a, b)
    magnitude = np.matmul(np.abs(_exact(a)), np.abs(_exact(b)))
    return value, op.accumulation(a.shape[-1]) * magnitude + op.rounding(_exact(value))


def _batch_norm(op: _Op) -> Result:
    x, gamma, beta, mean, variance = op.inputs
    scale = gamma / np.sqrt(variance + op.attributes["epsilon"])

    def channel(array: Array) -> Array:
        return array[:, None, :, None, None]

    value = (x - channel(mean)) * channel(scale) + channel(beta)
    # A runtime may fold the parameters into one scale and shift first, or
    # not; six roundings on the largest intermediate covers either order
    # (the square root, the division, the subtraction or the folded shift,
    # the product and the sum).
    magnitude = (
        np.abs(_exact(x) * _exact(channel(scale)))
        + np.abs(_exact(channel(mean * scale)))
        + np.abs(_exact(channel(beta)))
        + np.abs(_exact(value))
    )
    return value, 6 * op.u() * magnitude + op.eta()


def _layer_norm(op: _Op) -> Result:
    x, scale, bias = op.inputs
    # The scale and the bias have a sample axis too, of 1 or of every sample
    # (a weight rounded to f16 is perturbed per sample); behind it they line
    # up with the last axis of x.
    ones = [1] * (x.ndim - 2)
    scale = scale.reshape(scale.shape[0], *ones, scale.shape[-1])
    bias = bias.reshape(bias.shape[0], *ones, bias.shape[-1])
    epsilon = op.attributes["epsilon"]
    u = op.u()
    mean = x.mean(axis=-1, keepdims=True)
    centred = x - mean
    variance = (centred * centred).mean(axis=-1, keepdims=True)
    # The statistics are computed in f32 (stash_type 1). Their rounding is
    # injected where it happens, into the mean and the variance, which is
    # what lets the normalisation's own sensitivity carry it to the output.
    # The variance is perturbed for the one pass E[x^2] - mean^2 form, which
    # onnxruntime's CPU kernel uses and which loses more than the two pass
    # form: the mean square, not the centred square, sets its scale.
    sums = op.accumulation(x.shape[-1])
    exact_x = _exact(x)
    mean = op.perturb(
        mean,
        sums * np.abs(exact_x).mean(axis=-1, keepdims=True) + u * np.abs(_exact(mean)),
    )
    mean_square = (exact_x * exact_x).mean(axis=-1, keepdims=True)
    variance = op.perturb(variance, 2 * sums * mean_square + 3 * u * mean_square)
    centred = x - mean
    normalised = centred / np.sqrt(np.maximum(variance, 0.0) + epsilon)
    value = normalised * scale + bias
    return (
        value,
        3 * u * (np.abs(_exact(normalised * scale)) + np.abs(_exact(value))) + op.eta(),
    )


def _scaled_dot_product_attention(op: _Op) -> Result:
    q, k, v = op.inputs
    depth = q.shape[-1]
    keys = k.shape[-2]
    u = op.u()
    k_t = np.swapaxes(k, -1, -2)
    scores = np.matmul(q, k_t) / math.sqrt(depth)
    exact_scores = _exact(scores)
    scores = op.perturb(
        scores,
        op.accumulation(depth)
        * np.matmul(np.abs(_exact(q)), np.abs(_exact(k_t)))
        / math.sqrt(depth)
        + 2 * u * np.abs(exact_scores)
        + op.eta(),
    )
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    weights = exponentials / exponentials.sum(axis=-1, keepdims=True)
    # The softmax's own error: the exponential's approximation, the shift,
    # the sum of `keys` terms and the division, relative to each weight.
    exact_shift = _exact(shifted)
    weights = op.perturb(
        weights,
        _exact(weights)
        * (
            tolerances.SOFTMAX_ERROR * u
            + u * np.abs(exact_shift)
            + op.accumulation(keys)
            + 2 * u
        )
        + op.eta(),
    )
    value = np.matmul(weights, v)
    magnitude = np.matmul(np.abs(_exact(weights)), np.abs(_exact(v)))
    return value, op.accumulation(keys) * magnitude + op.rounding(_exact(value))


def _reshape(op: _Op) -> Result:
    (x,) = op.inputs
    return x.reshape(x.shape[0], *op.result_type.shape), 0.0


def _transpose(op: _Op) -> Result:
    (x,) = op.inputs
    return x.transpose(0, *(axis + 1 for axis in op.attributes["permutation"])), 0.0


def _concat(op: _Op) -> Result:
    samples = max(x.shape[0] for x in op.inputs)
    parts = [np.broadcast_to(x, (samples, *x.shape[1:])) for x in op.inputs]
    return np.concatenate(parts, axis=op.attributes["axis"] + 1), 0.0


def _slice(op: _Op) -> Result:
    (x,) = op.inputs
    index = tuple(
        slice(offset, offset + size)
        for offset, size in zip(
            op.attributes["offsets"], op.attributes["sizes"], strict=True
        )
    )
    return x[(slice(None), *index)], 0.0


def _quantization_parameters(op: _Op, rank: int) -> tuple[Array, Array]:
    """Scales and zero points shaped to broadcast against `[samples, *shape]`."""
    scales = np.asarray(op.attributes["scales"], dtype=np.float64)
    zero_points = np.asarray(op.attributes["zero_points"], dtype=np.float64)
    axis = op.attributes.get("axis")
    if axis is None:
        return scales.reshape(()), zero_points.reshape(())
    shape = [1] * (rank + 1)
    shape[axis + 1] = scales.size
    return scales.reshape(shape), zero_points.reshape(shape)


_STORAGE_RANGE: Final[dict[str, tuple[int, int]]] = {
    "i8": (-128, 127),
    "ui8": (0, 255),
    "i32": (-(2**31), 2**31 - 1),
}


def _quantize(op: _Op) -> Result:
    """`saturate(round_half_to_even(x / s) + z)`.

    The division (or a multiplication by a rounded reciprocal) rounds, so in
    the perturbed samples `x / s` moves by up to `2u |x / s|` before it is
    rounded to an integer: an input next to a half integer rounds either way
    across the samples, which is exactly the discrete error a low precision
    evaluation can make there.
    """
    (x,) = op.inputs
    scales, zero_points = _quantization_parameters(op, x.ndim - 1)
    low, high = _STORAGE_RANGE[op.result_type.element_type]
    quotient = x / scales
    quotient = op.perturb(quotient, 2 * op.u(op.input_type) * np.abs(_exact(quotient)))
    return np.clip(np.rint(quotient) + zero_points, low, high), 0.0


def _dequantize(op: _Op) -> Result:
    (q,) = op.inputs
    scales, zero_points = _quantization_parameters(op, q.ndim - 1)
    value = (q - zero_points) * scales
    return value, op.rounding(_exact(value))


#: Every op of the dialect. An op added to NPUOps.td and not here raises by
#: name in `execute`; `test_reference_interpreter.py` checks the two lists.
OPS: Final[dict[str, Callable[[_Op], Result]]] = {
    "constant": _constant,
    "add": _add,
    "mul": _mul,
    "relu": _relu,
    "clamp": _clamp,
    "sigmoid": _sigmoid,
    "hard_sigmoid": _hard_sigmoid,
    "hard_swish": _hard_swish,
    "gelu": _gelu,
    "conv2d": _conv2d,
    "max_pool2d": _max_pool2d,
    "avg_pool2d": _avg_pool2d,
    "matmul": _matmul,
    "batch_norm": _batch_norm,
    "layer_norm": _layer_norm,
    "scaled_dot_product_attention": _scaled_dot_product_attention,
    "reshape": _reshape,
    "transpose": _transpose,
    "concat": _concat,
    "slice": _slice,
    "quantize": _quantize,
    "dequantize": _dequantize,
}


def execute(
    function: Function,
    inputs: Sequence[Array],
    *,
    samples: int = SAMPLES,
    seed: int = DEFAULT_SEED,
    precision: str | None = None,
) -> list[Bounded]:
    """Run the function on `inputs` (one array per argument, in order).

    Returns, per result, the exact value and the root mean square distance
    of the perturbed samples from it, the error scale the tolerance is a
    multiple of. With `samples = 0` only the exact value is computed.

    `precision` (`"f16"`) computes the error scales as if every float value
    were held in that type: each float argument and constant is rounded to
    it once and every op rounds in it, which is what the -O0 lowering does
    to an f32 module (ADR 0033). The exact value is unchanged.
    """
    if precision is not None and precision not in tolerances.UNIT_ROUNDOFF:
        raise ExecutionError(f"precision {precision!r} is not one of f32, f16")
    if len(inputs) != len(function.arguments):
        raise ExecutionError(
            f"the function takes {len(function.arguments)} arguments and "
            f"{len(inputs)} were given"
        )
    rng = np.random.default_rng(seed)
    values: dict[str, Array] = {}
    types: dict[str, TensorType] = {}
    for (name, tensor_type), array in zip(function.arguments, inputs, strict=True):
        if tuple(array.shape) != tensor_type.shape:
            raise ExecutionError(
                f"argument {name} is {tensor_type} and the input has shape "
                f"{array.shape}"
            )
        # An argument is exact in its own type: the same bits go to the
        # reference and to the runtime under test, so every sample starts
        # from it unchanged.
        exact = np.asarray(array, dtype=tensor_type.dtype).astype(np.float64)
        values[name] = np.repeat(exact[None], samples + 1, axis=0)
        types[name] = tensor_type
        element_type = tensor_type.element_type
        if (
            precision
            and samples
            and element_type in tolerances.UNIT_ROUNDOFF
            and element_type != precision
        ):
            # The Convert at the entry rounds the argument once.
            entry = (
                tolerances.unit_roundoff(precision) * np.abs(exact)
                + tolerances.UNDERFLOW[precision]
            )
            noise = rng.uniform(-1.0, 1.0, size=(samples, *exact.shape))
            values[name][1:] += noise * entry
    for operation in function.operations:
        implementation = OPS.get(operation.name)
        if implementation is None:
            raise ExecutionError(
                f"npu.{operation.name} ({operation.location}) has no reference "
                "implementation"
            )
        op = _Op(
            operation,
            [values[name] for name in operation.operands],
            types[operation.operands[0]].element_type if operation.operands else "",
            rng,
            precision,
        )
        value, scale = implementation(op)
        if value.shape[1:] != operation.result_type.shape:
            raise ExecutionError(
                f"npu.{operation.name} ({operation.location}) computed shape "
                f"{value.shape[1:]} for a declared {operation.result_type}"
            )
        if np.any(scale) and samples:
            if value.shape[0] == 1:
                value = np.repeat(value, samples + 1, axis=0)
            value = op.perturb(value, scale)
        values[operation.result] = value
        types[operation.result] = operation.result_type
    results = []
    for name in function.results:
        stacked = values[name]
        exact = stacked[0]
        if stacked.shape[0] > 1:
            spread = np.sqrt(np.mean((stacked[1:] - exact) ** 2, axis=0))
        else:
            spread = np.zeros(exact.shape)
        results.append(Bounded(exact, spread))
    return results
