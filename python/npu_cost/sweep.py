# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model's microbenchmark sweep: deterministic single op models.

Each sweep model is one ONNX op (three or four nodes for the INT8 QDQ
ones), built at the suite's pinned opset from its parameters alone, with
weights drawn from a seed derived from its name. Its name spells its
parameters, and its identity is the sha256 of its serialized bytes, which
its result file records (`SweepModel.sha256`). The sweep models are not
suite members and never enter ``models/suite.json``: they exist to fit
the constants of `npu_cost.model`, and only to fit them (ADR 0045).

**The ops are the suite's** (every one is already reachable, law 2):
convolution, depthwise convolution, MatMul, elementwise Add and Mul,
average, max and global average pooling, the data movement layers the
inventory finds (the f16 Converts of f32 inputs, Transpose), and the
SHAVE layers it finds (HardSigmoid, LayerNormalization's MVN, Attention).

**The shapes cross the regimes the model has to capture** (ADR 0045):
compute bound and memory bound layers (3x3 convolutions with many
channels against elementwise ops and pools), working sets on both sides
of the presumed 4.5 MB scratchpad (input plus output plus weights from a
few kilobytes to about 19 MB), small layers that a split over three tiles
cannot help and large ones it should, and channel counts that are and are
not multiples of 16.

Precisions: FP16 (the inputs, weights and outputs are f16, so no Convert
layer is added), INT8 through QDQ for convolution, depthwise convolution
and MatMul (an f32 input quantized and dequantized, int8 weights behind a
DequantizeLinear, the suite's form), and f32 inputs for the Convert
layers.
"""

from __future__ import annotations

import hashlib
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

#: The opset of the whole suite (ADR 0026); `test_cost_sweep.py` checks it
#: against the importer's.
OPSET: Final[int] = 23

#: Bumped whenever a change here changes any sweep model's bytes.
GENERATOR_VERSION: Final[str] = "1.0.0"

#: The generator's name as a result file records it.
GENERATOR: Final[str] = "npu_cost.sweep"

SEED: Final[int] = 20261224

_IR_VERSION: Final[int] = 10

#: The precisions of a sweep model, as its name and its result's cell say.
PRECISIONS: Final[tuple[str, ...]] = ("fp16", "int8-qdq", "fp16-f32io")


@dataclass(frozen=True)
class SweepModel:
    """One single op model of the sweep, named and hashed by its parameters."""

    op: str
    precision: str
    params: tuple[tuple[str, int], ...]
    build: Callable[[], ModelProto] = field(compare=False, repr=False)

    @property
    def name(self) -> str:
        stem = "_".join(f"{key}{value}" for key, value in self.params)
        suffix = {"fp16": "f16", "int8-qdq": "i8", "fp16-f32io": "f32io"}
        return f"sw_{self.op}_{stem}_{suffix[self.precision]}"

    @property
    def parameters(self) -> dict[str, int]:
        return dict(self.params)

    def model(self) -> ModelProto:
        return self.build()

    def serialized(self) -> bytes:
        return self.build().SerializeToString()

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.serialized()).hexdigest()

    def record(self) -> dict[str, Any]:
        """What a result file records about the model (``manifest.sweep_model``)."""
        return {
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "name": self.name,
            "op": self.op,
            "precision": self.precision,
            "params": self.parameters,
            "model_sha256": self.sha256,
        }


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
        producer_name="npu-mlir cost sweep",
        producer_version=GENERATOR_VERSION,
    )
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def extent(size: int, kernel: int, stride: int, pad: int) -> int:
    """The output extent of a window op along one axis."""
    return (size + 2 * pad - kernel) // stride + 1


F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


# =============================================================================
# The builders. Each returns a closure, so a SweepModel is cheap to list and
# builds its bytes only when asked.
# =============================================================================


def _conv(
    name: str, cin: int, cout: int, h: int, k: int, s: int, group: int = 1
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        pad = k // 2
        out = extent(h, k, s, pad)
        fan_in = cin // group * k * k
        # He scaled weights keep unit scale activations; the bias is small.
        weight = rng.standard_normal((cout, cin // group, k, k)) * np.sqrt(2.0 / fan_in)
        bias = rng.standard_normal(cout) * 0.1
        return _model(
            name,
            [
                helper.make_node(
                    "Conv",
                    ["input", "weight", "bias"],
                    ["output"],
                    name="conv",
                    kernel_shape=[k, k],
                    strides=[s, s],
                    pads=[pad] * 4,
                    group=group,
                )
            ],
            [("input", F16, (1, cin, h, h))],
            [("output", F16, (1, cout, out, out))],
            [
                ("weight", weight.astype(np.float16)),
                ("bias", bias.astype(np.float16)),
            ],
        )

    return build


def _matmul(name: str, m: int, k: int, n: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        weight = _rng(name).standard_normal((k, n)) / np.sqrt(k)
        return _model(
            name,
            [
                helper.make_node(
                    "MatMul", ["input", "weight"], ["output"], name="matmul"
                )
            ],
            [("input", F16, (1, m, k))],
            [("output", F16, (1, m, n))],
            [("weight", weight.astype(np.float16))],
        )

    return build


def _binary(
    name: str,
    op: str,
    shape: tuple[int, ...],
    other: tuple[int, ...],
    element: int = F16,
) -> Callable[[], ModelProto]:
    """`op` of two graph inputs, so nothing folds it into a constant."""

    def build() -> ModelProto:
        return _model(
            name,
            [helper.make_node(op, ["input", "other"], ["output"], name=op.lower())],
            [("input", element, shape), ("other", element, other)],
            [("output", element, shape)],
            [],
        )

    return build


def _pool(
    name: str, op: str, c: int, h: int, k: int, s: int, pad: int
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        out = extent(h, k, s, pad)
        return _model(
            name,
            [
                helper.make_node(
                    op,
                    ["input"],
                    ["output"],
                    name=op.lower(),
                    kernel_shape=[k, k],
                    strides=[s, s],
                    pads=[pad] * 4,
                )
            ],
            [("input", F16, (1, c, h, h))],
            [("output", F16, (1, c, out, out))],
            [],
        )

    return build


def _global_pool(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        return _model(
            name,
            [
                helper.make_node(
                    "GlobalAveragePool", ["input"], ["output"], name="global_pool"
                )
            ],
            [("input", F16, (1, c, h, h))],
            [("output", F16, (1, c, 1, 1))],
            [],
        )

    return build


def _transpose(
    name: str, shape: tuple[int, ...], perm: tuple[int, ...]
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        out = tuple(shape[p] for p in perm)
        return _model(
            name,
            [
                helper.make_node(
                    "Transpose",
                    ["input"],
                    ["output"],
                    name="transpose",
                    perm=list(perm),
                )
            ],
            [("input", F16, shape)],
            [("output", F16, out)],
            [],
        )

    return build


def _hard_sigmoid(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        # MobileNetV3's form: alpha 1/6, beta 1/2.
        return _model(
            name,
            [
                helper.make_node(
                    "HardSigmoid",
                    ["input"],
                    ["output"],
                    name="hard_sigmoid",
                    alpha=1.0 / 6.0,
                    beta=0.5,
                )
            ],
            [("input", F16, (1, c, h, h))],
            [("output", F16, (1, c, h, h))],
            [],
        )

    return build


def _layer_norm(name: str, s: int, d: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        scale = 1.0 + 0.1 * rng.standard_normal(d)
        bias = 0.1 * rng.standard_normal(d)
        return _model(
            name,
            [
                helper.make_node(
                    "LayerNormalization",
                    ["input", "scale", "bias"],
                    ["output"],
                    name="layer_norm",
                    axis=-1,
                    epsilon=1e-6,
                )
            ],
            [("input", F16, (1, s, d))],
            [("output", F16, (1, s, d))],
            [
                ("scale", scale.astype(np.float16)),
                ("bias", bias.astype(np.float16)),
            ],
        )

    return build


def _attention(name: str, heads: int, s: int, d: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        shape = (1, heads, s, d)
        return _model(
            name,
            [
                helper.make_node(
                    "Attention", ["query", "key", "value"], ["output"], name="attention"
                )
            ],
            [("query", F16, shape), ("key", F16, shape), ("value", F16, shape)],
            [("output", F16, shape)],
            [],
        )

    return build


def _weight_scales(weight: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 scales of `weight` per `axis`, and the quantized weight."""
    others = tuple(i for i in range(weight.ndim) if i != axis)
    scale = (np.abs(weight).max(axis=others) / 127.0).astype(np.float32)
    shape = [1] * weight.ndim
    shape[axis] = -1
    quantized = np.round(weight / scale.reshape(shape))
    return scale, np.clip(quantized, -127, 127).astype(np.int8)


def _qdq_activation(nodes: list[onnx.NodeProto]) -> list[tuple[str, np.ndarray]]:
    """Quantize and dequantize the input over about [-4, 4], zero point 0:
    the suite's activation quantizer (`npu_suite.microbenchmarks`)."""
    nodes += [
        helper.make_node(
            "QuantizeLinear", ["input", "x_scale", "x_zero"], ["x_q"], name="quantize_x"
        ),
        helper.make_node(
            "DequantizeLinear",
            ["x_q", "x_scale", "x_zero"],
            ["x_dq"],
            name="dequantize_x",
        ),
    ]
    return [
        ("x_scale", np.array(4.0 / 127.0, np.float32)),
        ("x_zero", np.array(0, np.int8)),
    ]


def _qdq_conv(
    name: str, cin: int, cout: int, h: int, k: int, s: int, group: int = 1
) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(name)
        pad = k // 2
        out = extent(h, k, s, pad)
        weight = rng.standard_normal((cout, cin // group, k, k))
        weight *= np.sqrt(2.0 / (cin // group * k * k))
        w_scale, w_int8 = _weight_scales(weight, 0)
        bias = rng.standard_normal(cout) * 0.1
        b_scale = (np.float32(4.0 / 127.0) * w_scale).astype(np.float32)
        b_int32 = np.round(bias / b_scale).astype(np.int32)
        nodes: list[onnx.NodeProto] = []
        initializers = _qdq_activation(nodes)
        nodes += [
            helper.make_node(
                "DequantizeLinear",
                ["w_int8", "w_scale"],
                ["w"],
                name="dequantize_w",
                axis=0,
            ),
            helper.make_node(
                "DequantizeLinear",
                ["b_int32", "b_scale"],
                ["b"],
                name="dequantize_b",
                axis=0,
            ),
            helper.make_node(
                "Conv",
                ["x_dq", "w", "b"],
                ["output"],
                name="conv",
                kernel_shape=[k, k],
                strides=[s, s],
                pads=[pad] * 4,
                group=group,
            ),
        ]
        initializers += [
            ("w_int8", w_int8),
            ("w_scale", w_scale),
            ("b_int32", b_int32),
            ("b_scale", b_scale),
        ]
        return _model(
            name,
            nodes,
            [("input", F32, (1, cin, h, h))],
            [("output", F32, (1, cout, out, out))],
            initializers,
        )

    return build


def _qdq_matmul(name: str, m: int, k: int, n: int) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        weight = _rng(name).standard_normal((k, n)) / np.sqrt(k)
        w_scale, w_int8 = _weight_scales(weight, 1)
        nodes: list[onnx.NodeProto] = []
        initializers = _qdq_activation(nodes)
        nodes += [
            helper.make_node(
                "DequantizeLinear",
                ["w_int8", "w_scale"],
                ["w"],
                name="dequantize_w",
                axis=1,
            ),
            helper.make_node("MatMul", ["x_dq", "w"], ["output"], name="matmul"),
        ]
        initializers += [("w_int8", w_int8), ("w_scale", w_scale)]
        return _model(
            name,
            nodes,
            [("input", F32, (1, m, k))],
            [("output", F32, (1, m, n))],
            initializers,
        )

    return build


# =============================================================================
# The sweep.
# =============================================================================


def _spec(
    op: str, precision: str, builder: Callable[..., Callable[[], ModelProto]], **p: int
) -> SweepModel:
    params = tuple(p.items())
    probe = SweepModel(op, precision, params, lambda: ModelProto())
    return SweepModel(op, precision, params, builder(probe.name, *p.values()))


def _conv_specs() -> list[SweepModel]:
    specs: list[SweepModel] = []
    shapes1: list[tuple[int, int, int, int]] = []  # cin, cout, h, s
    shapes1 += [(c, c, 28, 1) for c in (16, 32, 64, 128, 256, 512, 1024)]
    shapes1 += [(64, 64, h, 1) for h in (7, 14, 56, 112, 160)]
    shapes1 += [(256, 256, h, 1) for h in (7, 14, 56)]
    shapes1 += [(128, 128, 112, 1)]
    shapes1 += [(c, c, 28, 1) for c in (24, 40, 48, 80, 96, 120)]
    shapes1 += [
        (24, 144, 56, 1),
        (144, 24, 56, 1),
        (32, 192, 28, 1),
        (96, 576, 14, 1),
        (320, 1280, 7, 1),
        (960, 160, 7, 1),
        (16, 96, 112, 1),
    ]
    shapes1 += [(64, 128, 56, 2), (256, 512, 14, 2)]
    for cin, cout, h, s in shapes1:
        specs.append(_spec("conv", "fp16", _conv, ci=cin, co=cout, h=h, k=1, s=s))
    shapes3: list[tuple[int, int, int, int, int]] = []  # cin, cout, h, k, s
    shapes3 += [(c, c, 28, 3, 1) for c in (16, 32, 64, 128, 256, 512)]
    shapes3 += [(64, 64, h, 3, 1) for h in (7, 14, 56, 112)]
    shapes3 += [(128, 128, h, 3, 1) for h in (56, 112)]
    shapes3 += [(c, c, 28, 3, 1) for c in (24, 40, 96)]
    shapes3 += [(64, 128, 56, 3, 2), (128, 256, 28, 3, 2), (256, 512, 14, 3, 2)]
    shapes3 += [(3, 32, 224, 3, 2), (3, 64, 224, 3, 2), (3, 64, 224, 7, 2)]
    for cin, cout, h, k, s in shapes3:
        specs.append(_spec("conv", "fp16", _conv, ci=cin, co=cout, h=h, k=k, s=s))
    return specs


def _depthwise_build(
    name: str, c: int, h: int, k: int, s: int
) -> Callable[[], ModelProto]:
    return _conv(name, c, c, h, k, s, group=c)


def _depthwise_specs() -> list[SweepModel]:
    shapes = [
        (32, 112, 3, 1),
        (96, 112, 3, 2),
        (144, 56, 3, 1),
        (144, 56, 3, 2),
        (144, 28, 3, 1),
        (192, 28, 3, 1),
        (384, 14, 3, 1),
        (576, 14, 3, 1),
        (960, 7, 3, 1),
        (144, 112, 3, 1),
        (16, 56, 3, 1),
        (64, 56, 3, 1),
        (240, 28, 5, 1),
        (672, 14, 5, 1),
        (144, 56, 5, 2),
    ]
    return [
        _spec("depthwise", "fp16", _depthwise_build, c=c, h=h, k=k, s=s)
        for c, h, k, s in shapes
    ]


def _matmul_specs() -> list[SweepModel]:
    shapes: list[tuple[int, int, int]] = []
    shapes += [(197, d, d) for d in (64, 192, 384, 768, 1536)]
    shapes += [(m, 768, 768) for m in (1, 8, 32, 128, 512, 1024)]
    shapes += [(197, 192, 576), (197, 192, 768), (197, 768, 192)]
    shapes += [(1, 2048, 2048), (1, 4096, 1024), (64, 1024, 4096), (197, 768, 3072)]
    shapes += [(1, 512, 1000), (1, 1280, 1000)]
    return [_spec("matmul", "fp16", _matmul, m=m, k=k, n=n) for m, k, n in shapes]


def _add_build(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    return _binary(name, "Add", (1, c, h, h), (1, c, h, h))


def _mul_build(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    return _binary(name, "Mul", (1, c, h, h), (1, c, h, h))


def _mul_channel_build(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    return _binary(name, "Mul", (1, c, h, h), (1, c, 1, 1))


def _add_f32_build(name: str, c: int, h: int) -> Callable[[], ModelProto]:
    return _binary(name, "Add", (1, c, h, h), (1, c, h, h), element=F32)


def _elementwise_specs() -> list[SweepModel]:
    specs: list[SweepModel] = []
    for c, h in ((16, 16), (32, 28), (64, 56), (128, 56), (64, 112), (128, 112),
                 (256, 112)):  # fmt: skip
        specs.append(_spec("add", "fp16", _add_build, c=c, h=h))
    for c, h in ((16, 16), (64, 56), (128, 112)):
        specs.append(_spec("mul", "fp16", _mul_build, c=c, h=h))
    for c, h in ((112, 14), (480, 14), (96, 56), (1152, 7), (32, 112)):
        specs.append(_spec("mulch", "fp16", _mul_channel_build, c=c, h=h))
    for c, h in ((16, 16), (64, 28), (64, 56), (128, 56), (64, 112)):
        specs.append(_spec("add", "fp16-f32io", _add_f32_build, c=c, h=h))
    return specs


def _maxpool_build(
    name: str, c: int, h: int, k: int, s: int, p: int
) -> Callable[[], ModelProto]:
    return _pool(name, "MaxPool", c, h, k, s, p)


def _avgpool_build(
    name: str, c: int, h: int, k: int, s: int, p: int
) -> Callable[[], ModelProto]:
    return _pool(name, "AveragePool", c, h, k, s, p)


def _pool_specs() -> list[SweepModel]:
    specs: list[SweepModel] = []
    for c, h, k, s, p in ((64, 112, 3, 2, 1), (32, 56, 3, 2, 1), (128, 56, 3, 2, 1),
                          (64, 56, 2, 2, 0), (256, 28, 2, 2, 0)):  # fmt: skip
        specs.append(_spec("maxpool", "fp16", _maxpool_build, c=c, h=h, k=k, s=s, p=p))
    for c, h, k, s, p in ((64, 56, 2, 2, 0), (256, 28, 2, 2, 0), (128, 112, 2, 2, 0),
                          (64, 28, 3, 1, 1)):  # fmt: skip
        specs.append(_spec("avgpool", "fp16", _avgpool_build, c=c, h=h, k=k, s=s, p=p))
    for c, h in ((512, 7), (1280, 7), (96, 56), (240, 28)):
        specs.append(_spec("gap", "fp16", _global_pool, c=c, h=h))
    return specs


def _transpose_0213(name: str, a: int, b: int, c: int) -> Callable[[], ModelProto]:
    return _transpose(name, (1, a, b, c), (0, 2, 1, 3))


def _transpose_0231(name: str, a: int, b: int, c: int) -> Callable[[], ModelProto]:
    return _transpose(name, (1, a, b, c), (0, 2, 3, 1))


def _transpose_0312(name: str, a: int, b: int, c: int) -> Callable[[], ModelProto]:
    return _transpose(name, (1, a, b, c), (0, 3, 1, 2))


def _data_movement_specs() -> list[SweepModel]:
    return [
        _spec("tr0213", "fp16", _transpose_0213, a=197, b=3, c=64),
        _spec("tr0213", "fp16", _transpose_0213, a=197, b=12, c=64),
        _spec("tr0213", "fp16", _transpose_0213, a=1024, b=12, c=64),
        _spec("tr0231", "fp16", _transpose_0231, a=64, b=56, c=56),
        _spec("tr0312", "fp16", _transpose_0312, a=56, b=56, c=64),
    ]


def _shave_specs() -> list[SweepModel]:
    specs: list[SweepModel] = []
    for c, h in ((16, 56), (96, 14), (576, 7), (240, 28), (64, 112)):
        specs.append(_spec("hsigmoid", "fp16", _hard_sigmoid, c=c, h=h))
    for s, d in ((197, 192), (50, 192), (197, 384), (197, 768), (1024, 768)):
        specs.append(_spec("layernorm", "fp16", _layer_norm, s=s, d=d))
    for heads, s, d in ((3, 197, 64), (3, 50, 64), (6, 197, 64), (12, 197, 64),
                        (3, 577, 64)):  # fmt: skip
        specs.append(_spec("attention", "fp16", _attention, nh=heads, s=s, d=d))
    return specs


def _qdq_depthwise_build(
    name: str, c: int, h: int, k: int, s: int
) -> Callable[[], ModelProto]:
    return _qdq_conv(name, c, c, h, k, s, group=c)


def _int8_specs() -> list[SweepModel]:
    specs: list[SweepModel] = []
    for cin, cout, h, k in ((64, 64, 28, 1), (256, 256, 28, 1), (1024, 1024, 28, 1),
                            (64, 64, 112, 1), (64, 64, 28, 3), (256, 256, 28, 3),
                            (64, 64, 56, 3)):  # fmt: skip
        specs.append(
            _spec("conv", "int8-qdq", _qdq_conv, ci=cin, co=cout, h=h, k=k, s=1)
        )
    specs.append(
        _spec("depthwise", "int8-qdq", _qdq_depthwise_build, c=144, h=56, k=3, s=1)
    )
    for m, k, n in ((197, 768, 768), (197, 192, 576), (1, 2048, 2048), (512, 768, 768)):
        specs.append(_spec("matmul", "int8-qdq", _qdq_matmul, m=m, k=k, n=n))
    return specs


def sweep() -> list[SweepModel]:
    """Every sweep model, in a fixed order."""
    return (
        _conv_specs()
        + _depthwise_specs()
        + _matmul_specs()
        + _elementwise_specs()
        + _pool_specs()
        + _data_movement_specs()
        + _shave_specs()
        + _int8_specs()
    )


#: The sweep by name.
SWEEP: Final[dict[str, SweepModel]] = {m.name: m for m in sweep()}
