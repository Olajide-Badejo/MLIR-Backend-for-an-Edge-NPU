# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""One minimal ONNX model per mapping of `op_mapping.py`, and what it must import to.

Each case is the smallest graph that exercises one row of the mapping table
(docs/FRONTEND.md), built with the ONNX construction API at the pinned opset
from a fixed seed, with the exact multiset of `npu` ops it must import to.
`test_frontend_mapping.py` imports every case, checks the ops, and checks the
reference interpreter against onnxruntime on it. `scripts/write_import_evidence.py`
imports the same cases to write `experiments/reachability/import.json`, so
the import layer's evidence is what the importer did on these graphs.

Needs onnx only; no torch, no model download.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

from .onnx_importer import PINNED_OPSET

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16


@dataclass(frozen=True)
class MappingCase:
    name: str
    onnx_op: str
    """The ONNX op type whose converter this case exercises."""
    build: Callable[[], ModelProto]
    expected_ops: dict[str, int]
    """The exact `npu` op counts of the imported module."""


def model(
    nodes: Sequence[onnx.NodeProto],
    inputs: Sequence[tuple[str, int, Sequence[int]]],
    outputs: Sequence[tuple[str, int, Sequence[int]]],
    initializers: Sequence[tuple[str, np.ndarray]] = (),
    opset: int = PINNED_OPSET,
) -> ModelProto:
    """A checked model at `opset` from nodes, typed inputs and outputs."""
    graph = helper.make_graph(
        list(nodes),
        "case",
        [helper.make_tensor_value_info(n, t, list(s)) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, list(s)) for n, t, s in outputs],
        initializer=[numpy_helper.from_array(a, n) for n, a in initializers],
    )
    built = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        producer_name="npu-mlir mapping_cases",
    )
    built.ir_version = 10
    return built


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(sum(name.encode()))


def _f32(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _node(
    op: str, inputs: list[str], outputs: list[str], **attributes: Any
) -> onnx.NodeProto:
    return helper.make_node(
        op, inputs, outputs, name=f"{op.lower()}_node", **attributes
    )


def _unary(
    op: str, shape: Sequence[int] = (1, 4, 5, 6), **attributes: Any
) -> Callable[[], ModelProto]:
    return lambda: model(
        [_node(op, ["x"], ["y"], **attributes)],
        [("x", F32, shape)],
        [("y", F32, shape)],
    )


def _conv(dtype: int = F32) -> ModelProto:
    rng = _rng("conv")
    numpy_type = np.float32 if dtype == F32 else np.float16
    return model(
        [
            _node(
                "Conv",
                ["x", "w", "b"],
                ["y"],
                pads=[1, 2, 2, 1],
                strides=[1, 2],
                dilations=[2, 1],
                kernel_shape=[3, 3],
            )
        ],
        [("x", dtype, (1, 3, 9, 10))],
        [("y", dtype, (1, 4, 8, 6))],
        [
            ("w", _f32(rng, 4, 3, 3, 3, scale=0.3).astype(numpy_type)),
            ("b", _f32(rng, 4, scale=0.1).astype(numpy_type)),
        ],
    )


def _depthwise() -> ModelProto:
    rng = _rng("depthwise")
    return model(
        [_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1], group=6)],
        [("x", F32, (1, 6, 7, 7))],
        [("y", F32, (1, 6, 7, 7))],
        [("w", _f32(rng, 6, 1, 3, 3, scale=0.3)), ("b", _f32(rng, 6, scale=0.1))],
    )


def _gemm() -> ModelProto:
    rng = _rng("gemm")
    return model(
        [_node("Gemm", ["x", "w", "b"], ["y"], transB=1)],
        [("x", F32, (2, 12))],
        [("y", F32, (2, 5))],
        [("w", _f32(rng, 5, 12, scale=0.3)), ("b", _f32(rng, 5, scale=0.1))],
    )


def _batch_norm() -> ModelProto:
    rng = _rng("batch_norm")
    return model(
        [_node("BatchNormalization", ["x", "g", "b", "m", "v"], ["y"], epsilon=1e-5)],
        [("x", F32, (1, 4, 5, 5))],
        [("y", F32, (1, 4, 5, 5))],
        [
            ("g", (rng.random(4) + 0.5).astype(np.float32)),
            ("b", _f32(rng, 4, scale=0.1)),
            ("m", _f32(rng, 4, scale=0.1)),
            ("v", (rng.random(4) + 0.25).astype(np.float32)),
        ],
    )


def _layer_norm() -> ModelProto:
    rng = _rng("layer_norm")
    return model(
        [_node("LayerNormalization", ["x", "g", "b"], ["y"], axis=-1, epsilon=1e-6)],
        [("x", F32, (1, 7, 16))],
        [("y", F32, (1, 7, 16))],
        [
            ("g", (1 + 0.1 * rng.standard_normal(16)).astype(np.float32)),
            ("b", _f32(rng, 16, scale=0.1)),
        ],
    )


def _attention() -> ModelProto:
    shape = (1, 3, 9, 8)
    return model(
        [_node("Attention", ["q", "k", "v"], ["y"])],
        [("q", F32, shape), ("k", F32, shape), ("v", F32, shape)],
        [("y", F32, shape)],
    )


def _clip(high: float | None) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        inits = [("lo", np.array(0.0, dtype=np.float32))]
        names = ["x", "lo"]
        if high is not None:
            inits.append(("hi", np.array(high, dtype=np.float32)))
            names.append("hi")
        return model(
            [_node("Clip", names, ["y"])],
            [("x", F32, (1, 4, 5, 6))],
            [("y", F32, (1, 4, 5, 6))],
            inits,
        )

    return build


def _reshape() -> ModelProto:
    return model(
        [_node("Reshape", ["x", "s"], ["y"], allowzero=1)],
        [("x", F32, (2, 3, 4, 5))],
        [("y", F32, (2, 60))],
        [("s", np.array([2, -1], dtype=np.int64))],
    )


def _gather() -> ModelProto:
    return model(
        [_node("Gather", ["x", "i"], ["y"], axis=1)],
        [("x", F32, (1, 5, 8))],
        [("y", F32, (1, 8))],
        [("i", np.array(0, dtype=np.int64))],
    )


def _slice() -> ModelProto:
    return model(
        [_node("Slice", ["x", "s", "e", "a"], ["y"])],
        [("x", F32, (3, 1, 3, 5, 4))],
        [("y", F32, (1, 1, 3, 5, 4))],
        [
            ("s", np.array([1], dtype=np.int64)),
            ("e", np.array([2], dtype=np.int64)),
            ("a", np.array([0], dtype=np.int64)),
        ],
    )


def _squeeze(with_axes: bool) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        inputs = ["x", "a"] if with_axes else ["x"]
        inits = [("a", np.array([0], dtype=np.int64))] if with_axes else []
        out = (3, 1, 5) if with_axes else (3, 5)
        return model(
            [_node("Squeeze", inputs, ["y"])],
            [("x", F32, (1, 3, 1, 5))],
            [("y", F32, out)],
            inits,
        )

    return build


def _reduce_mean() -> ModelProto:
    return model(
        [_node("ReduceMean", ["x", "a"], ["y"], keepdims=1)],
        [("x", F32, (1, 6, 5, 7))],
        [("y", F32, (1, 6, 1, 1))],
        [("a", np.array([-1, -2], dtype=np.int64))],
    )


def _quantize_pair(per_axis: bool) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        if per_axis:
            scale = np.array([0.02, 0.03, 0.05, 0.04], dtype=np.float32)
            zero = np.array([-3, 0, 5, 1], dtype=np.int8)
            attributes: dict[str, Any] = {"axis": 1}
        else:
            scale = np.array(0.025, dtype=np.float32)
            zero = np.array(-3, dtype=np.int8)
            attributes = {}
        return model(
            [
                helper.make_node(
                    "QuantizeLinear",
                    ["x", "s", "z"],
                    ["q"],
                    name="quantize_node",
                    **attributes,
                ),
                helper.make_node(
                    "DequantizeLinear",
                    ["q", "s", "z"],
                    ["y"],
                    name="dequantize_node",
                    **attributes,
                ),
            ],
            [("x", F32, (1, 4, 5, 6))],
            [("y", F32, (1, 4, 5, 6))],
            [("s", scale), ("z", zero)],
        )

    return build


def _dequantized_conv() -> ModelProto:
    """A convolution on a per channel int8 weight and an int32 bias."""
    rng = _rng("dequantized_conv")
    weights = rng.integers(-127, 128, size=(4, 3, 3, 3)).astype(np.int8)
    scales = np.array([0.004, 0.003, 0.005, 0.002], dtype=np.float32)
    bias = rng.integers(-500, 500, size=4).astype(np.int32)
    return model(
        [
            helper.make_node(
                "DequantizeLinear", ["wq", "ws", "wz"], ["w"], name="dq_weight", axis=0
            ),
            helper.make_node(
                "DequantizeLinear", ["bq", "bs"], ["b"], name="dq_bias", axis=0
            ),
            helper.make_node(
                "Conv", ["x", "w", "b"], ["y"], name="conv_node", pads=[1, 1, 1, 1]
            ),
        ],
        [("x", F32, (1, 3, 6, 6))],
        [("y", F32, (1, 4, 6, 6))],
        [
            ("wq", weights),
            ("ws", scales),
            ("wz", np.zeros(4, dtype=np.int8)),
            ("bq", bias),
            ("bs", (scales * 0.01).astype(np.float32)),
        ],
    )


def _binary(op: str) -> Callable[[], ModelProto]:
    def build() -> ModelProto:
        rng = _rng(op)
        return model(
            [_node(op, ["x", "c"], ["y"])],
            [("x", F32, (1, 7, 16))],
            [("y", F32, (1, 7, 16))],
            [("c", _f32(rng, 16))],
        )

    return build


def _binary_inputs(op: str) -> Callable[[], ModelProto]:
    return lambda: model(
        [_node(op, ["a", "b"], ["y"])],
        [("a", F32, (1, 4, 1, 1)), ("b", F32, (1, 4, 5, 6))],
        [("y", F32, (1, 4, 5, 6))],
    )


CASES: tuple[MappingCase, ...] = (
    MappingCase("add_inputs", "Add", _binary_inputs("Add"), {"add": 1}),
    MappingCase("add_constant", "Add", _binary("Add"), {"add": 1, "constant": 1}),
    MappingCase(
        "attention", "Attention", _attention, {"scaled_dot_product_attention": 1}
    ),
    MappingCase(
        "average_pool",
        "AveragePool",
        lambda: model(
            [
                _node(
                    "AveragePool",
                    ["x"],
                    ["y"],
                    kernel_shape=[2, 3],
                    strides=[2, 1],
                    count_include_pad=1,
                )
            ],
            [("x", F32, (1, 3, 6, 7))],
            [("y", F32, (1, 3, 3, 5))],
        ),
        {"avg_pool2d": 1},
    ),
    MappingCase(
        "batch_norm",
        "BatchNormalization",
        _batch_norm,
        {"batch_norm": 1, "constant": 4},
    ),
    MappingCase("clip_relu", "Clip", _clip(None), {"relu": 1}),
    MappingCase("clip_clamp", "Clip", _clip(6.0), {"clamp": 1}),
    MappingCase(
        "concat",
        "Concat",
        lambda: model(
            [_node("Concat", ["a", "b"], ["y"], axis=-1)],
            [("a", F32, (1, 3, 4)), ("b", F32, (1, 3, 2))],
            [("y", F32, (1, 3, 6))],
        ),
        {"concat": 1},
    ),
    MappingCase("conv", "Conv", _conv, {"conv2d": 1, "constant": 2}),
    MappingCase("conv_f16", "Conv", lambda: _conv(F16), {"conv2d": 1, "constant": 2}),
    MappingCase("conv_depthwise", "Conv", _depthwise, {"conv2d": 1, "constant": 2}),
    MappingCase(
        "dequantized_conv",
        "DequantizeLinear",
        _dequantized_conv,
        {"dequantize": 2, "conv2d": 1, "constant": 2},
    ),
    MappingCase(
        "flatten",
        "Flatten",
        lambda: model(
            [_node("Flatten", ["x"], ["y"], axis=1)],
            [("x", F32, (2, 3, 4, 5))],
            [("y", F32, (2, 60))],
        ),
        {"reshape": 1},
    ),
    MappingCase("gather", "Gather", _gather, {"slice": 1, "reshape": 1}),
    MappingCase("gelu", "Gelu", _unary("Gelu", (1, 7, 16)), {"gelu": 1}),
    MappingCase("gemm", "Gemm", _gemm, {"matmul": 1, "add": 1, "constant": 2}),
    MappingCase(
        "global_average_pool",
        "GlobalAveragePool",
        lambda: model(
            [_node("GlobalAveragePool", ["x"], ["y"])],
            [("x", F32, (1, 3, 5, 6))],
            [("y", F32, (1, 3, 1, 1))],
        ),
        {"avg_pool2d": 1},
    ),
    MappingCase(
        "hard_sigmoid",
        "HardSigmoid",
        _unary("HardSigmoid", alpha=1 / 6, beta=0.5),
        {"hard_sigmoid": 1},
    ),
    MappingCase("hard_swish", "HardSwish", _unary("HardSwish"), {"hard_swish": 1}),
    MappingCase(
        "identity",
        "Identity",
        lambda: model(
            [
                _node("Identity", ["x"], ["i"]),
                helper.make_node("Relu", ["i"], ["y"], name="after"),
            ],
            [("x", F32, (1, 4))],
            [("y", F32, (1, 4))],
        ),
        {"relu": 1},
    ),
    MappingCase(
        "layer_norm",
        "LayerNormalization",
        _layer_norm,
        {"layer_norm": 1, "constant": 2},
    ),
    MappingCase(
        "matmul",
        "MatMul",
        lambda: model(
            [_node("MatMul", ["x", "w"], ["y"])],
            [("x", F32, (1, 7, 16))],
            [("y", F32, (1, 7, 5))],
            [("w", _f32(_rng("matmul"), 16, 5, scale=0.3))],
        ),
        {"matmul": 1, "constant": 1},
    ),
    MappingCase(
        "max_pool",
        "MaxPool",
        lambda: model(
            [
                _node(
                    "MaxPool",
                    ["x"],
                    ["y"],
                    kernel_shape=[3, 3],
                    strides=[2, 2],
                    pads=[1, 1, 1, 1],
                )
            ],
            [("x", F32, (1, 3, 8, 7))],
            [("y", F32, (1, 3, 4, 4))],
        ),
        {"max_pool2d": 1},
    ),
    MappingCase("mul", "Mul", _binary_inputs("Mul"), {"mul": 1}),
    MappingCase(
        "quantize_per_tensor",
        "QuantizeLinear",
        _quantize_pair(False),
        {"quantize": 1, "dequantize": 1},
    ),
    MappingCase(
        "quantize_per_axis",
        "QuantizeLinear",
        _quantize_pair(True),
        {"quantize": 1, "dequantize": 1},
    ),
    MappingCase("reduce_mean", "ReduceMean", _reduce_mean, {"avg_pool2d": 1}),
    MappingCase("relu", "Relu", _unary("Relu"), {"relu": 1}),
    MappingCase("reshape", "Reshape", _reshape, {"reshape": 1}),
    MappingCase("sigmoid", "Sigmoid", _unary("Sigmoid"), {"sigmoid": 1}),
    MappingCase("slice", "Slice", _slice, {"slice": 1}),
    MappingCase("squeeze_axes", "Squeeze", _squeeze(True), {"reshape": 1}),
    MappingCase("squeeze_all", "Squeeze", _squeeze(False), {"reshape": 1}),
    MappingCase(
        "transpose",
        "Transpose",
        lambda: model(
            [_node("Transpose", ["x"], ["y"], perm=[0, 2, 3, 1])],
            [("x", F32, (1, 3, 4, 5))],
            [("y", F32, (1, 4, 5, 3))],
        ),
        {"transpose": 1},
    ),
)


def seeded_inputs(
    model_proto: ModelProto, seed: int = 20261223
) -> dict[str, np.ndarray]:
    """One standard normal input per graph input, typed as the graph says."""
    rng = np.random.default_rng(seed)
    initializers = {init.name for init in model_proto.graph.initializer}
    inputs: dict[str, np.ndarray] = {}
    for info in model_proto.graph.input:
        if info.name in initializers:
            continue
        tensor = info.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        dtype = helper.tensor_dtype_to_np_dtype(tensor.elem_type)
        inputs[info.name] = rng.standard_normal(shape).astype(dtype)
    return inputs
