# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Probes of the NPU's own f16 kernels, for the constants of the FP16 model.

The FP16 tolerance (ADR 0037) is derived from the computation, except for
what no format defines: how accurate a vendor's transcendental kernels are,
and what grid a FakeQuantize really quantizes on. Those are measured here,
through the whole pipeline, on inputs that are exact in f16, so what the
device returns differs from the exact function only by the kernel:

- **elementary**: Sigmoid, HSwish, HSigmoid and Gelu on every f16 value of a
  grid over [-40, 40] plus normal samples (the sweep of ADR 0029, rounded to
  f16), in units of `u * max(|x|, 1)` with the f16 `u`;
- **softmax**: ScaledDotProductAttention with scores that are exact f16
  values (a query and a key that are each zero but in one column, and power
  of two scales) and the identity as values, so the output is the softmax
  itself, in units of `u * p`;
- **underflow**: a Mul of f16 subnormals by 1.5, and of small normal values
  into the subnormal range, from f32 inputs (the -O0 lowering's Convert)
  and from f16 inputs, for what the device does below f16's normal range;
- **layer_norm**: MVN with its scale and bias, on rows with an offset (the
  hard case for one pass statistics), against the reference interpreter's
  NPU tolerance;
- **fake_quantize**: an activation QuantizeLinear and DequantizeLinear into
  a 1x1 convolution whose int8 weights are the identity at scale 1, so the
  output is the FakeQuantize's level: per tensor at the suite's scale and
  per channel at the mapping case's, against the exact ONNX grid and the f16
  limit grid.

Needs numpy and onnx; the measurement itself is
`scripts/npu_kernel_error.py`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

OPSET: Final[int] = 23
_IR_VERSION: Final[int] = 10
F32 = TensorProto.FLOAT
SEED: Final[int] = 20261223
U16: Final[float] = 2.0**-11


def f16(values: Any) -> np.ndarray:
    return np.asarray(values, np.float64).astype(np.float16).astype(np.float64)


def _model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: dict[str, tuple[int, ...]],
    output: tuple[str, tuple[int, ...]],
    initializers: dict[str, np.ndarray] | None = None,
    element: int = F32,
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, element, list(s)) for n, s in inputs.items()],
        [helper.make_tensor_value_info(output[0], element, list(output[1]))],
        initializer=[
            numpy_helper.from_array(a, n) for n, a in (initializers or {}).items()
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="npu-mlir kernel error",
    )
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


# =============================================================================
# Elementary functions.
# =============================================================================

_ERF = np.frompyfunc(math.erf, 1, 1)


def _gelu(x: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)).astype(np.float64)))


#: The exact function and the ONNX attributes of each probed op.
ELEMENTARY: Final[
    dict[str, tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]]
] = {
    "Sigmoid": (lambda x: 1.0 / (1.0 + np.exp(-x)), {}),
    "HardSwish": (lambda x: x * np.clip(x / 6.0 + 0.5, 0.0, 1.0), {}),
    "HardSigmoid": (
        lambda x: np.clip(x / 6.0 + 0.5, 0.0, 1.0),
        {"alpha": 1.0 / 6.0, "beta": 0.5},
    ),
    "Gelu": (_gelu, {}),
}


def elementary_inputs() -> np.ndarray:
    """ADR 0029's sweep (a grid over [-40, 40] and normal samples at scale 3),
    rounded to f16: 300,001 values."""
    rng = np.random.default_rng(SEED)
    grid = np.linspace(-40.0, 40.0, 200001)
    return f16(np.concatenate([grid, rng.standard_normal(100000) * 3.0]))


def elementary_model(op: str, size: int) -> ModelProto:
    _, attributes = ELEMENTARY[op]
    return _model(
        f"kernel_{op.lower()}",
        [helper.make_node(op, ["x"], ["y"], name=op.lower(), **attributes)],
        {"x": (1, size)},
        ("y", (1, size)),
    )


def elementary_error(op: str, x: np.ndarray, measured: np.ndarray) -> dict[str, Any]:
    """The worst error in units of `u * max(|x|, 1)`, where it is, and
    whether every output is an f16 value."""
    exact = ELEMENTARY[op][0](x)
    y = np.asarray(measured, np.float64).reshape(-1)
    units = np.abs(y - exact) / (U16 * np.maximum(np.abs(x), 1.0))
    worst = int(np.argmax(units))
    return {
        "inputs": int(x.size),
        "max_units": float(units[worst]),
        "at_x": float(x[worst]),
        "measured_there": float(y[worst]),
        "exact_there": float(exact[worst]),
        "p99_units": float(np.quantile(units, 0.99)),
        "outputs_are_f16": bool(np.all(f16(y) == y)),
    }


# =============================================================================
# Softmax, through attention.
# =============================================================================

#: The query's single nonzero entry per row: with the head size 256 the
#: attention scale is 1/16, so the scores are 1, 4 and 16 times the key's
#: entries, exact in f16.
SOFTMAX_KEYS: Final[int] = 256
SOFTMAX_QUERY: Final[tuple[float, ...]] = (16.0, 64.0, 256.0)


@dataclass
class SoftmaxProbe:
    model: ModelProto
    inputs: dict[str, np.ndarray]
    scores: np.ndarray
    """[rows, keys], exact."""


def softmax_probe() -> SoftmaxProbe:
    keys = SOFTMAX_KEYS
    rows = len(SOFTMAX_QUERY)
    rng = np.random.default_rng(SEED + 3)
    key_column = f16(rng.standard_normal(keys))
    q = np.zeros((1, 1, rows, keys), np.float32)
    q[0, 0, :, 0] = SOFTMAX_QUERY
    k = np.zeros((1, 1, keys, keys), np.float32)
    k[0, 0, :, 0] = key_column
    v = np.eye(keys, dtype=np.float32)[None, None]
    model = _model(
        "kernel_softmax",
        [helper.make_node("Attention", ["q", "k", "v"], ["y"], name="attention")],
        {"q": q.shape, "k": k.shape, "v": v.shape},
        ("y", (1, 1, rows, keys)),
    )
    scale = 1.0 / math.sqrt(keys)
    scores = np.outer(np.asarray(SOFTMAX_QUERY), key_column) * scale
    return SoftmaxProbe(model, {"q": q, "k": k, "v": v}, scores)


def softmax_error(probe: SoftmaxProbe, measured: np.ndarray) -> dict[str, Any]:
    """The worst relative error in units of `u * p` over the weights in f16's
    normal range, and the worst absolute error below it."""
    s = probe.scores
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    y = np.asarray(measured, np.float64).reshape(p.shape)
    normal = p >= 2.0**-14
    relative = np.abs(y - p)[normal] / (U16 * p[normal])
    tiny = np.abs(y - p)[~normal]
    return {
        "weights": int(p.size),
        "max_units_normal": float(relative.max()),
        "weights_below_normal": int((~normal).sum()),
        "max_abs_error_below_normal": float(tiny.max()) if tiny.size else 0.0,
        "smallest_weight": float(p.min()),
        "outputs_are_f16": bool(np.all(f16(y) == y)),
    }


# =============================================================================
# Underflow: f16 values below the normal range.
# =============================================================================

#: The factor of the second half of the underflow probe: it takes products
#: of normal f16 inputs into f16's subnormal range.
UNDERFLOW_SCALE: Final[float] = 2.0**-4


def underflow_probe(
    element: str = "f32",
) -> tuple[ModelProto, dict[str, np.ndarray]]:
    """A Mul of two inputs. The first half: every f16 subnormal, both signs,
    times 1.5, whose product is exact in f32. The second half: normal f16
    values in [2^-14, 2^-12] times 2^-4, whose products lie in f16's
    subnormal range. With ``element`` "f32" the model is the -O0 lowering's
    (each input converted to f16 on the device); with "f16" the inputs
    reach the Multiply as they are."""
    subnormal = np.arange(1, 1024, dtype=np.float64) * 2.0**-24
    normal = f16(np.linspace(2.0**-14, 2.0**-12, 1023))
    x = np.concatenate([subnormal, -subnormal, normal, -normal])
    s = np.concatenate(
        [np.full(2 * subnormal.size, 1.5), np.full(2 * normal.size, UNDERFLOW_SCALE)]
    )
    dtype = np.float32 if element == "f32" else np.float16
    onnx_type = F32 if element == "f32" else TensorProto.FLOAT16
    model = _model(
        f"kernel_underflow_{element}",
        [helper.make_node("Mul", ["x", "s"], ["y"], name="mul")],
        {"x": (1, x.size), "s": (1, x.size)},
        ("y", (1, x.size)),
        element=onnx_type,
    )
    return model, {
        "x": x.astype(dtype).reshape(1, -1),
        "s": s.astype(dtype).reshape(1, -1),
    }


def underflow(inputs: dict[str, np.ndarray], measured: np.ndarray) -> dict[str, Any]:
    """What the device did with the subnormal inputs and products."""
    x = inputs["x"].astype(np.float64).reshape(-1)
    s = inputs["s"].astype(np.float64).reshape(-1)
    y = np.asarray(measured, np.float64).reshape(-1)
    half = x.size // 2
    sub, products = slice(0, half), slice(half, None)
    exact = x * s
    lost = np.abs(y[sub] / s[sub] - x[sub])
    return {
        "subnormal_inputs": int(half),
        "subnormal_inputs_flushed": int(np.sum(y[sub] == 0)),
        "max_abs_input_lost": float(lost.max()),
        "subnormal_products": int(x.size - half),
        "subnormal_products_exact": int(np.sum(y[products] == exact[products])),
        "subnormal_products_flushed": int(np.sum(y[products] == 0)),
        "max_abs_product_error": float(np.abs(y[products] - exact[products]).max()),
    }


# =============================================================================
# Layer norm.
# =============================================================================

LAYER_NORM_OFFSETS: Final[tuple[float, ...]] = (0.0, 10.0, 100.0)


def layer_norm_probe(
    width: int = 192, rows_per_offset: int = 4
) -> tuple[ModelProto, dict[str, np.ndarray]]:
    """Rows of `c + N(0, 1)` for each offset `c`, normalised over `width`
    (ViT-Tiny's embedding), scale 1 and bias 0."""
    rng = np.random.default_rng(SEED + 4)
    rows = [
        c + rng.standard_normal(width)
        for c in LAYER_NORM_OFFSETS
        for _ in range(rows_per_offset)
    ]
    x = f16(np.asarray(rows)).astype(np.float32)[None]
    model = _model(
        "kernel_layer_norm",
        [
            helper.make_node(
                "LayerNormalization",
                ["x", "scale", "bias"],
                ["y"],
                name="layer_norm",
                axis=-1,
                epsilon=1e-5,
            )
        ],
        {"x": x.shape},
        ("y", x.shape),
        {
            "scale": np.ones(width, np.float32),
            "bias": np.zeros(width, np.float32),
        },
    )
    return model, {"x": x}


# =============================================================================
# FakeQuantize.
# =============================================================================


@dataclass(frozen=True)
class QuantizerCase:
    name: str
    scales: tuple[float, ...]
    zero_points: tuple[int, ...]
    per_channel: bool
    extent: float
    """Every f16 value in [-extent, extent] is an input."""


#: The suite's activation quantizer (`npu_suite.microbenchmarks`: 4/127, zero
#: point 0), and the mapping case `quantize_per_axis`'s per channel one.
QUANTIZERS: Final[tuple[QuantizerCase, ...]] = (
    QuantizerCase("per_tensor_suite", (4.0 / 127.0,), (0,), False, 4.5),
    QuantizerCase(
        "per_channel_mapping_case", (0.02, 0.03, 0.05, 0.04), (-3, 0, 5, 1), True, 8.0
    ),
)

#: int8 storage, as the suite's quantizers have.
QMIN, QMAX = -128, 127


def f16_values(extent: float) -> np.ndarray:
    """Every finite f16 value with magnitude at most `extent`, sorted."""
    every = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    finite = every[np.isfinite(every)]
    return np.unique(finite[np.abs(finite) <= extent])


def quantizer_probe(case: QuantizerCase) -> tuple[ModelProto, dict[str, np.ndarray]]:
    """QuantizeLinear, DequantizeLinear, then a 1x1 convolution by the int8
    identity at scale 1: the output is the dequantized input."""
    channels = len(case.scales) if case.per_channel else 4
    xs = f16_values(case.extent)
    x = np.tile(xs, (channels, 1)).reshape(1, channels, 1, xs.size).astype(np.float32)
    axis: dict[str, Any] = {"axis": 1} if case.per_channel else {}
    scale = np.asarray(case.scales if case.per_channel else case.scales[0], np.float32)
    zero = np.asarray(
        case.zero_points if case.per_channel else case.zero_points[0], np.int8
    )
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], name="quantize", **axis),
        helper.make_node("DequantizeLinear", ["q", "s", "z"], ["xq"], name="dequantize", **axis),
        helper.make_node("DequantizeLinear", ["wi", "ws"], ["w"], name="dequantize_w"),
        helper.make_node("Conv", ["xq", "w"], ["y"], name="identity"),
    ]  # fmt: skip
    model = _model(
        f"kernel_fake_quantize_{case.name}",
        nodes,
        {"x": x.shape},
        ("y", x.shape),
        {
            "s": scale,
            "z": zero,
            "wi": np.eye(channels, dtype=np.int8).reshape(channels, channels, 1, 1),
            "ws": np.asarray(1.0, np.float32),
        },
    )
    return model, {"x": x}


def quantizer_levels(case: QuantizerCase, measured: np.ndarray) -> dict[str, Any]:
    """Per channel: how the measured levels compare with ONNX's exact grid and
    with the f16 limit grid that -O0 writes (ADR 0033), where they differ,
    and whether out of range inputs were clamped."""
    channels = len(case.scales) if case.per_channel else 4
    xs = f16_values(case.extent)
    y = np.asarray(measured, np.float64).reshape(channels, xs.size)
    count = QMAX - QMIN
    out = []
    for c in range(channels):
        s = float(np.float32(case.scales[c] if case.per_channel else case.scales[0]))
        z = float(case.zero_points[c] if case.per_channel else case.zero_points[0])
        onnx_level = np.clip(np.rint(xs / s) + z, QMIN, QMAX) - QMIN
        onnx_value = (onnx_level + QMIN - z) * s
        il, ih = float(f16(s * (QMIN - z))), float(f16(s * (QMAX - z)))
        step = (ih - il) / count
        position = (xs - il) / step
        grid_level = np.clip(np.rint(position), 0, count)
        grid_value = il + grid_level * step
        inside = (xs >= il) & (xs <= ih)
        level = np.rint((y[c] - il) / step)
        ties = np.abs(position - np.floor(position) - 0.5) == 0.0
        out.append(
            {
                "scale": s,
                "zero_point": z,
                "limits_f16": [il, ih],
                "inputs": int(xs.size),
                "inputs_out_of_range": int((~inside).sum()),
                "f16_grid_levels_differing_from_onnx": int(
                    np.sum(grid_level[inside] != onnx_level[inside])
                ),
                "measured_differs_from_onnx_inside": int(
                    np.sum(level[inside] != onnx_level[inside])
                ),
                "measured_differs_from_f16_grid_inside": int(
                    np.sum(level[inside] != grid_level[inside])
                ),
                "measured_differs_from_f16_grid_inside_except_ties": int(
                    np.sum((level != grid_level)[inside & ~ties])
                ),
                "position_ties_inside": int(np.sum(ties & inside)),
                "ties_rounded_up": int(
                    np.sum((level == np.ceil(position))[ties & inside])
                ),
                "clamped_out_of_range": (
                    bool(
                        np.all(
                            np.abs(y[c][~inside] - f16(grid_value[~inside])) <= U16 * 8
                        )
                    )
                    if (~inside).any()
                    else None
                ),
                "max_abs_error_vs_onnx_inside": float(
                    np.max(np.abs(y[c] - onnx_value)[inside])
                ),
                "max_abs_error_vs_onnx_out_of_range": (
                    float(np.max(np.abs(y[c] - onnx_value)[~inside]))
                    if (~inside).any()
                    else 0.0
                ),
            }
        )
    return {"channels": out}


def standalone_quantizer_model(size: int = 13) -> tuple[ModelProto, np.ndarray]:
    """D-0080's reproducer: QuantizeLinear then DequantizeLinear and nothing
    else, on values inside and outside the int8 range of scale 4/127."""
    x = np.array(
        [-10, -5, -4.2, -4.0315, -4, -1, 0, 1, 3.99, 4, 4.1, 5, 10][:size], np.float32
    ).reshape(1, -1)
    model = _model(
        "fake_quantize_alone",
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], name="quantize"),
            helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], name="dequantize"),
        ],  # fmt: skip
        {"x": x.shape},
        ("y", x.shape),
        {"s": np.asarray(4.0 / 127.0, np.float32), "z": np.asarray(0, np.int8)},
    )
    return model, x
