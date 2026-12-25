# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""An ONNX QDQ model equal to a quantized ``npu`` module, for onnxruntime.

Law 1 checks every build against two references. For a model ``npu-quantize``
built (P7, and -O2 in P8), the reference interpreter runs the quantized
module itself; onnxruntime needs an ONNX model with the same quantizers.
`qdq_model` writes one from the member's ONNX file and the quantized module:

- every contraction the module quantizes (found by its ONNX node name, the
  op's location) gets a ``QuantizeLinear`` and ``DequantizeLinear`` pair on
  its input with the module's scale, zero point and storage type;
- its weights become an int8 initializer and a per axis
  ``DequantizeLinear`` with the module's values and scales (a ``Gemm``
  with ``transB = 1`` stores them transposed, as the importer read them);
- a convolution's bias becomes an int32 initializer and a
  ``DequantizeLinear``;
- a contraction the module leaves float keeps float weights, but takes the
  module's values, so a rewrite that changed them (the hard sigmoid fold,
  ADR 0058) is in the ONNX model too, and a ``HardSigmoid`` the module
  turned into a clamp becomes ``Clip(0, 1)``.

The values come from the module and nowhere else, so the two references
check the same model. Nothing here is part of the compiler.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import onnx
from npu_frontend.mlir_reader import Function, Operation
from onnx import ModelProto, TensorProto, helper, numpy_helper

CONTRACTIONS = ("conv2d", "matmul")


class ExportError(RuntimeError):
    """The module and the ONNX model do not line up."""


def _attribute(node: onnx.NodeProto, name: str, default: Any) -> Any:
    for attribute in node.attribute:
        if attribute.name == name:
            return helper.get_attribute_value(attribute)
    return default


def qdq_model(model: ModelProto, quantized: Function) -> ModelProto:
    """The QDQ ONNX model equal to ``quantized`` (see the module docstring)."""
    out = ModelProto()
    out.CopyFrom(model)
    graph = out.graph
    nodes = {node.name: node for node in graph.node}
    by_result = {op.result: op for op in quantized.operations}
    initializers: list[TensorProto] = []
    inserted: dict[str, list[onnx.NodeProto]] = {}

    def producer(value: str) -> Operation | None:
        return by_result.get(value)

    def constant(name: str, array: np.ndarray) -> str:
        initializers.append(numpy_helper.from_array(array, name))
        return name

    for op in quantized.operations:
        if op.name == "clamp":
            node = nodes.get(op.location)
            if node is not None and node.op_type == "HardSigmoid":
                lo = constant(f"{node.name}/clip_min", np.array(0.0, np.float32))
                hi = constant(f"{node.name}/clip_max", np.array(1.0, np.float32))
                node.op_type = "Clip"
                del node.attribute[:]
                node.input.extend([lo, hi])
        if op.name not in CONTRACTIONS:
            continue
        node = nodes.get(op.location)
        if node is None or node.op_type not in ("Conv", "Gemm", "MatMul"):
            raise ExportError(f"no Conv, Gemm or MatMul node named {op.location}")
        transposed = node.op_type == "Gemm" and _attribute(node, "transB", 0) == 1
        new: list[onnx.NodeProto] = []
        tag = node.name

        source = producer(op.operands[0])
        if source is not None and source.name == "dequantize":
            q = producer(source.operands[0])
            if q is None or q.name != "quantize":
                raise ExportError(f"{tag}: the input's dequantize reads no quantize")
            storage = np.uint8 if q.result_type.element_type == "ui8" else np.int8
            scale = constant(
                f"{tag}/x_scale", np.array(q.attributes["scales"][0], np.float32)
            )
            zero = constant(
                f"{tag}/x_zero", np.array(q.attributes["zero_points"][0], storage)
            )
            x = node.input[0]
            new.append(
                helper.make_node(
                    "QuantizeLinear", [x, scale, zero], [f"{tag}/x_q"], name=f"{tag}/q"
                )
            )
            new.append(
                helper.make_node(
                    "DequantizeLinear",
                    [f"{tag}/x_q", scale, zero],
                    [f"{tag}/x_dq"],
                    name=f"{tag}/dq",
                )
            )
            node.input[0] = f"{tag}/x_dq"

        for index, role in ((1, "w"), (2, "b")):
            if index >= len(op.operands) or index >= len(node.input):
                continue
            if node.op_type == "Gemm" and index == 2:
                # A Gemm's bias is the npu.add after the matmul, never quantized.
                continue
            source = producer(op.operands[index])
            if source is None:
                raise ExportError(f"{tag}: operand {index} is not an op result")
            if source.name == "constant":
                values = np.asarray(source.attributes["value"], np.float32)
                if transposed and index == 1:
                    values = values.T
                node.input[index] = constant(f"{tag}/{role}_float", values)
                continue
            if source.name != "dequantize":
                raise ExportError(f"{tag}: operand {index} is neither float nor INT8")
            stored = producer(source.operands[0])
            if stored is None or stored.name != "constant":
                raise ExportError(f"{tag}: a dequantized operand reads no constant")
            levels = np.asarray(stored.attributes["value"])
            axis = int(source.attributes["axis"])
            if transposed and index == 1:
                levels = levels.T
                axis = levels.ndim - 1 - axis
            dtype = np.int32 if stored.result_type.element_type == "i32" else np.int8
            q_name = constant(f"{tag}/{role}_q", levels.astype(dtype))
            scale = constant(
                f"{tag}/{role}_scale",
                np.asarray(source.attributes["scales"], np.float32),
            )
            zero = constant(
                f"{tag}/{role}_zero",
                np.asarray(source.attributes["zero_points"], dtype),
            )
            new.append(
                helper.make_node(
                    "DequantizeLinear",
                    [q_name, scale, zero],
                    [f"{tag}/{role}_dq"],
                    name=f"{tag}/{role}_dq",
                    axis=axis,
                )
            )
            node.input[index] = f"{tag}/{role}_dq"
        if new:
            inserted[node.name] = new

    ordered: list[onnx.NodeProto] = []
    for node in graph.node:
        ordered.extend(inserted.get(node.name, []))
        ordered.append(node)
    del graph.node[:]
    graph.node.extend(ordered)
    graph.initializer.extend(initializers)
    onnx.checker.check_model(out)
    return out
