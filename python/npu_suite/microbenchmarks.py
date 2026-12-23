# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The microbenchmark generator, its default sweep, and the INT8 QDQ set.

Spec Section 12 asks for "conv, matmul, depthwise, elementwise, pooling
sweeps over shapes and precisions". Each member here is one ONNX node (two
or three for the quantized ones), built with the ONNX construction API at
the pinned opset from a seed derived from the member's name, so a member's
bytes depend on nothing but this file and the onnx version: the manifest
pins each one's sha256, and `test_suite_manifest.py` regenerates them.

**The kinds are the census's** (`scripts/op_census.py`, `MICROBENCHMARKS`):
no kind adds an op type the models do not already need. **The shapes are
taken from the trained models**, so a microbenchmark measures a layer the
suite really has: ResNet-18's 3x3 convolutions at 56 and 14, MobileNetV2's
pointwise and depthwise layers, ViT-Tiny's projections at 197 tokens.

**The INT8 QDQ set** is what P4 runs on the NPU (the orchestrator's
decision; EXEMPTIONS.md keeps those layers at P4): a quantized activation
(QuantizeLinear then DequantizeLinear) into a convolution or a matmul whose
weights are int8 constants behind DequantizeLinear, per tensor and per
channel. The convolution's bias is int32 at the scale `s_x * s_w`, the
standard QDQ form (onnxruntime's quantization tool writes the same).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

#: The opset of the whole suite (ADR 0026). Duplicated from
#: `npu_frontend.onnx_importer.PINNED_OPSET` rather than imported so this
#: module needs onnx alone; `test_suite_manifest.py` checks the two agree.
OPSET: Final[int] = 23

#: Bumped whenever a change here changes any member's bytes.
GENERATOR_VERSION: Final[str] = "1.0.0"

SEED: Final[int] = 20261223

_IR_VERSION: Final[int] = 10

_ELEMENT = {"f32": TensorProto.FLOAT, "f16": TensorProto.FLOAT16}
_NUMPY = {"f32": np.float32, "f16": np.float16}


@dataclass(frozen=True)
class Microbenchmark:
    name: str
    kind: str
    precision: str
    build: Callable[[], ModelProto]


def _rng(name: str) -> np.random.Generator:
    # crc32 rather than hash(): Python's string hash is salted per process.
    return np.random.default_rng([SEED, zlib.crc32(name.encode())])


def _model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: list[tuple[str, int, tuple[int, ...]]],
    outputs: list[tuple[str, int, tuple[int, ...]]],
    initializers: list[tuple[str, np.ndarray]],
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, t, list(s)) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, list(s)) for n, t, s in outputs],
        initializer=[numpy_helper.from_array(a, n) for n, a in initializers],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="npu-mlir microbenchmarks",
        producer_version=GENERATOR_VERSION,
    )
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def _extent(size: int, kernel: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - kernel) // stride + 1


def _conv(
    name: str,
    precision: str,
    channels: int,
    size: int,
    out_channels: int,
    kernel: int,
    stride: int,
    group: int = 1,
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        dtype = _NUMPY[precision]
        pad = kernel // 2
        out = _extent(size, kernel, stride, pad)
        fan_in = channels // group * kernel * kernel
        # He scaled weights, so activations keep unit scale through the
        # layer, as in a trained network; the bias is small, as there.
        weight = rng.standard_normal(
            (out_channels, channels // group, kernel, kernel)
        ) * np.sqrt(2.0 / fan_in)
        bias = rng.standard_normal(out_channels) * 0.1
        element = _ELEMENT[precision]
        return _model(
            name,
            [
                helper.make_node(
                    "Conv",
                    ["input", "weight", "bias"],
                    ["output"],
                    name="conv",
                    kernel_shape=[kernel, kernel],
                    strides=[stride, stride],
                    pads=[pad] * 4,
                    group=group,
                )
            ],
            [("input", element, (1, channels, size, size))],
            [("output", element, (1, out_channels, out, out))],
            [("weight", weight.astype(dtype)), ("bias", bias.astype(dtype))],
        )

    return build


def _matmul(
    name: str, precision: str, rows: int, inner: int, columns: int
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        weight = rng.standard_normal((inner, columns)) / np.sqrt(inner)
        element = _ELEMENT[precision]
        return _model(
            name,
            [
                helper.make_node(
                    "MatMul", ["input", "weight"], ["output"], name="matmul"
                )
            ],
            [("input", element, (1, rows, inner))],
            [("output", element, (1, rows, columns))],
            [("weight", weight.astype(_NUMPY[precision]))],
        )

    return build


def _elementwise(
    name: str, precision: str, op: str, shape: tuple[int, ...], other: tuple[int, ...]
) -> Callable[[], ModelProto]:
    """`op` of an activation with a second activation of shape `other`.

    Both operands are graph inputs, so the op runs on data and is not folded
    into a constant by any optimizer; `other` is either the full shape or the
    per channel shape a residual scale has.
    """

    def build() -> ModelProto:
        element = _ELEMENT[precision]
        return _model(
            name,
            [helper.make_node(op, ["input", "other"], ["output"], name=op.lower())],
            [("input", element, shape), ("other", element, other)],
            [("output", element, shape)],
            [],
        )

    return build


def _pool(
    name: str,
    precision: str,
    op: str,
    channels: int,
    size: int,
    kernel: int,
    stride: int,
    pad: int,
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        element = _ELEMENT[precision]
        out = _extent(size, kernel, stride, pad)
        return _model(
            name,
            [
                helper.make_node(
                    op,
                    ["input"],
                    ["output"],
                    name=op.lower(),
                    kernel_shape=[kernel, kernel],
                    strides=[stride, stride],
                    pads=[pad] * 4,
                )
            ],
            [("input", element, (1, channels, size, size))],
            [("output", element, (1, channels, out, out))],
            [],
        )

    return build


def _activation_scale() -> tuple[np.ndarray, np.ndarray]:
    # Unit normal activations (the seeded inputs) quantized over about
    # [-4, 4]: 4 / 127 per step, zero point 0 (symmetric int8).
    return np.array(4.0 / 127.0, np.float32), np.array(0, np.int8)


def _weight_scales(
    weight: np.ndarray, axis: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 scales of `weight`, per tensor or per `axis`, and the
    quantized weight."""
    if axis is None:
        scale = np.array(np.abs(weight).max() / 127.0, np.float32)
        quantized = np.round(weight / scale)
    else:
        others = tuple(i for i in range(weight.ndim) if i != axis)
        scale = (np.abs(weight).max(axis=others) / 127.0).astype(np.float32)
        shape = [1] * weight.ndim
        shape[axis] = -1
        quantized = np.round(weight / scale.reshape(shape))
    return scale, np.clip(quantized, -127, 127).astype(np.int8)


def _qdq_activation(nodes: list[onnx.NodeProto]) -> list[tuple[str, np.ndarray]]:
    nodes.append(
        helper.make_node(
            "QuantizeLinear", ["input", "x_scale", "x_zero"], ["x_q"], name="quantize_x"
        )
    )
    nodes.append(
        helper.make_node(
            "DequantizeLinear",
            ["x_q", "x_scale", "x_zero"],
            ["x_dq"],
            name="dequantize_x",
        )
    )
    scale, zero = _activation_scale()
    return [("x_scale", scale), ("x_zero", zero)]


def _qdq_conv(name: str, per_channel: bool) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        channels, size, out_channels, kernel = 32, 28, 64, 3
        weight = rng.standard_normal((out_channels, channels, kernel, kernel))
        weight *= np.sqrt(2.0 / (channels * kernel * kernel))
        w_scale, w_int8 = _weight_scales(weight, 0 if per_channel else None)
        x_scale, _ = _activation_scale()
        bias = rng.standard_normal(out_channels) * 0.1
        b_scale = (x_scale * w_scale).astype(np.float32)
        b_int32 = np.round(bias / b_scale).astype(np.int32)
        axis: dict[str, Any] = {"axis": 0} if per_channel else {}
        nodes: list[onnx.NodeProto] = []
        initializers = _qdq_activation(nodes)
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                ["w_int8", "w_scale"],
                ["w"],
                name="dequantize_w",
                **axis,
            )
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                ["b_int32", "b_scale"],
                ["b"],
                name="dequantize_b",
                **axis,
            )
        )
        nodes.append(
            helper.make_node(
                "Conv",
                ["x_dq", "w", "b"],
                ["output"],
                name="conv",
                kernel_shape=[kernel, kernel],
                pads=[1, 1, 1, 1],
            )
        )
        if not per_channel:
            b_scale = np.asarray(b_scale.reshape(()), np.float32)
        initializers += [
            ("w_int8", w_int8),
            ("w_scale", w_scale),
            ("b_int32", b_int32),
            ("b_scale", b_scale),
        ]
        return _model(
            name,
            nodes,
            [("input", TensorProto.FLOAT, (1, channels, size, size))],
            [("output", TensorProto.FLOAT, (1, out_channels, size, size))],
            initializers,
        )

    return build


def _qdq_matmul(name: str, per_channel: bool) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        rows, inner, columns = 197, 192, 768
        weight = rng.standard_normal((inner, columns)) / np.sqrt(inner)
        # Per output column: the axis of a [K, N] weight that a column owns.
        w_scale, w_int8 = _weight_scales(weight, 1 if per_channel else None)
        axis: dict[str, Any] = {"axis": 1} if per_channel else {}
        nodes: list[onnx.NodeProto] = []
        initializers = _qdq_activation(nodes)
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                ["w_int8", "w_scale"],
                ["w"],
                name="dequantize_w",
                **axis,
            )
        )
        nodes.append(
            helper.make_node("MatMul", ["x_dq", "w"], ["output"], name="matmul")
        )
        initializers += [("w_int8", w_int8), ("w_scale", w_scale)]
        return _model(
            name,
            nodes,
            [("input", TensorProto.FLOAT, (1, rows, inner))],
            [("output", TensorProto.FLOAT, (1, rows, columns))],
            initializers,
        )

    return build


#: The default sweep: (kind, shape stem, generator, its arguments after the
#: name and the precision). Each row is built at f32 and at f16.
_SWEEP: Final[
    list[tuple[str, str, Callable[..., Callable[[], ModelProto]], tuple[Any, ...]]]
] = [
    # ResNet-18 layer1 and layer3 3x3 convolutions; MobileNetV2's expansion 1x1.
    ("conv", "c64_h56_k3", _conv, (64, 56, 64, 3, 1)),
    ("conv", "c256_h14_k3", _conv, (256, 14, 256, 3, 1)),
    ("conv", "c24_h56_k1", _conv, (24, 56, 144, 1, 1)),
    # MobileNetV2's depthwise layers, stride 1 and stride 2.
    ("depthwise", "c144_h56_s1", _conv, (144, 56, 144, 3, 1, 144)),
    ("depthwise", "c144_h56_s2", _conv, (144, 56, 144, 3, 2, 144)),
    # ViT-Tiny's QKV and MLP projections at 197 tokens.
    ("matmul", "m197_k192_n576", _matmul, (197, 192, 576)),
    ("matmul", "m197_k768_n192", _matmul, (197, 768, 192)),
    # A residual add, and a per channel scale (EfficientNet's squeeze and
    # excitation multiply).
    (
        "elementwise",
        "add_c64_h56",
        _elementwise,
        ("Add", (1, 64, 56, 56), (1, 64, 56, 56)),
    ),
    (
        "elementwise",
        "mul_c112_h14_channel",
        _elementwise,
        ("Mul", (1, 112, 14, 14), (1, 112, 1, 1)),
    ),
    # ResNet-18's stem pool, and a 2x2 average pool.
    ("pooling", "max_c64_h112_k3s2", _pool, ("MaxPool", 64, 112, 3, 2, 1)),
    ("pooling", "avg_c64_h56_k2s2", _pool, ("AveragePool", 64, 56, 2, 2, 0)),
]


def _sweep() -> list[Microbenchmark]:
    members: list[Microbenchmark] = []
    for precision in ("f32", "f16"):
        for kind, stem, generator, arguments in _SWEEP:
            name = f"mb_{kind}_{stem}_{precision}"
            build = generator(name, precision, *arguments)
            members.append(Microbenchmark(name, kind, precision, build))
    for per_channel, granularity in ((False, "per_tensor"), (True, "per_channel")):
        conv = f"mb_qdq_conv_{granularity}_i8"
        matmul = f"mb_qdq_matmul_{granularity}_i8"
        members.append(
            Microbenchmark(conv, "qdq_conv", "i8", _qdq_conv(conv, per_channel))
        )
        members.append(
            Microbenchmark(matmul, "qdq_matmul", "i8", _qdq_matmul(matmul, per_channel))
        )
    return members


#: The default sweep, then the INT8 QDQ set.
MICROBENCHMARKS: Final[dict[str, Microbenchmark]] = {m.name: m for m in _sweep()}
