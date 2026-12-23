# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The exceptions this package raises, and the shape of their messages.

Ported from v2 at e1a94d3 (ADR 0027). Law 1 of the specification is that there
are no silent wrong answers, and the frontend is where that law is mostly
enforced by refusing things. Section 11 says the same: an unsupported ONNX op
is refused with a specific reason.

A refusal is only useful if it says which node it is about. An importer that
reports "unsupported attribute" against a model with forty convolutions has
told the reader nothing they can act on, so every raise in this package goes
through one of the constructors below and every message therefore names the
node, its ONNX operator type, and the construct that was refused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover - typing only
    from onnx import NodeProto


class ONNXImportError(Exception):
    """An ONNX graph this importer refuses, or cannot represent.

    New in 3.0.0: every refusal carries a `rule`, a stable identifier such as
    `window.auto_pad`, so that `docs/FRONTEND.md` can list the reasons and a
    test can check that each one is exercised (`test_frontend_refusals.py`).

    Raised for everything the frontend rejects: an unsupported operator, an
    attribute value outside what this project implements, a broadcast that is
    not one of the permitted shapes, a dtype the dialect has no type for. It is
    deliberately one class rather than a hierarchy, because every one of them
    has the same remedy from a caller's point of view, which is to look at the
    named node.

    It is **not** raised for arithmetic the `npu` dialect verifies itself. An
    impossible convolution extent is diagnosed by the dialect verifier through
    `npu-opt`, in the one place that arithmetic lives (`NPUShapeUtils.cpp`),
    and arrives here as a `VerificationError`.
    """

    def __init__(self, message: str, rule: str) -> None:
        if rule not in RULES:
            # A rule outside the catalogue is a refusal no document lists and
            # no test is required to cover; fail where it is raised.
            raise ValueError(f"refusal rule {rule!r} is not in diagnostics.RULES")
        super().__init__(message)
        self.rule = rule


class VerificationError(Exception):
    """`npu-opt` rejected the module the importer built, or could not be run.

    Separate from `ONNXImportError` because it means something different. An
    `ONNXImportError` is a model this project does not accept and is usually the
    model's problem. A `VerificationError` is IR this package emitted that the
    dialect refused, which is this package's problem: either the converter built
    the wrong thing, or the shape arithmetic it copied out of ONNX's inference
    disagrees with the arithmetic the dialect computes for itself.

    The disagreement case is the valuable one and is why the round trip is not
    optional. ONNX shape inference and `NPUShapeUtils.cpp` are two independent
    implementations of the same shape formulas, and a model where they differ
    is a model where one of them is wrong.
    """


def node_error(node: NodeProto, message: str, *, rule: str) -> ONNXImportError:
    """An `ONNXImportError` naming a node, for a converter to raise.

    The name comes first because that is what a reader greps the ONNX graph for.
    An unnamed node still gets an identifier: `import_model` names every node
    before conversion starts, so the empty string never reaches here.
    """
    return ONNXImportError(f"{node.op_type} node {node.name!r}: {message}", rule)


def graph_error(message: str, *, rule: str) -> ONNXImportError:
    """An `ONNXImportError` about the graph rather than about one node.

    The opset, an input with a dynamic dimension, an element type the dialect
    has no type for. There is no node to name, so these say what they
    are about in the message instead.
    """
    return ONNXImportError(message, rule)


#: Every refusal rule, with the one line `docs/FRONTEND.md` gives for it.
#: `ONNXImportError` refuses a rule that is not here, and
#: `test_frontend_refusals.py` checks that every rule here has a test and
#: that every rule named in this package's source is here.
RULES: Final[dict[str, str]] = {
    # The graph as a whole.
    "graph.checker": "the ONNX checker (full check) rejects the model",
    "graph.domain": "an opset import or a node is outside the default ONNX domain",
    "graph.opset": "the default domain's opset is not the pinned opset 23",
    "graph.functions": "the model defines local functions",
    "graph.inference": "strict ONNX shape inference fails",
    "graph.signature": "a graph input or output is not f32 or f16",
    "graph.dynamic_shape": "a graph input or output has a dynamic or symbolic dimension",
    "graph.order": "a node reads a name nothing has produced yet (not topologically sorted)",
    "graph.outputs": "the graph has no outputs, or an output no node produces",
    "op.unsupported": "the op type has no converter (outside the census)",
    "value.element_type": "a tensor has no static shape or no dialect element type",
    "shape.disagreement": "the importer's own shape arithmetic disagrees with ONNX inference",
    # Attributes.
    "attributes.type": "an attribute has the wrong ONNX attribute type",
    "attributes.required": "a required attribute is missing",
    "attributes.unknown": "the node sets an attribute the converter does not read",
    # Windows: convolutions and pools.
    "window.auto_pad": "auto_pad is not NOTSET",
    "window.arity": "strides, pads or dilations do not have the 2D entry count",
    "conv.rank": "a Conv input or filter is not rank 4",
    "conv.kernel_shape": "kernel_shape disagrees with the filter's spatial extents",
    "pool.rank": "a pool input is not rank 4",
    "pool.dilations": "a pool is dilated",
    "pool.ceil_mode": "a pool rounds its output extent up (ceil_mode 1)",
    "maxpool.indices": "MaxPool's Indices output (or storage_order) is requested",
    "avgpool.count_include_pad": "AveragePool counts padding in the divisor over padded windows",
    "reducemean.axes": "ReduceMean is not over the two spatial axes of a rank 4 input",
    "reducemean.keepdims": "ReduceMean drops the reduced axes (keepdims 0)",
    # Contractions and normalisations.
    "matmul.rank": "a MatMul operand has rank below 2",
    "gemm.alpha_beta": "Gemm's alpha or beta is not 1",
    "gemm.trans_a": "Gemm transposes its activation (transA 1)",
    "gemm.trans_b": "Gemm transposes a weight computed at run time",
    "batchnorm.rank": "a BatchNormalization input is not rank 4",
    "batchnorm.training": "BatchNormalization is in training form",
    "layernorm.axis": "LayerNormalization does not normalise over the last axis only",
    "layernorm.outputs": "LayerNormalization's Mean or InvStdDev output is requested",
    "layernorm.stash_type": "LayerNormalization computes its statistics in the input type",
    "layernorm.bias": "LayerNormalization has no bias",
    "attention.rank": "an Attention input is not rank 4",
    "attention.mask": "Attention has a mask",
    "attention.cache": "Attention has a past key or value",
    "attention.outputs": "Attention's present key, present value or QK output is requested",
    "attention.causal": "Attention is causal",
    "attention.scale": "Attention sets an explicit scale",
    "attention.softcap": "Attention sets a softcap",
    "attention.heads": "Attention has unequal query and key head counts",
    # Data movement.
    "reshape.runtime_shape": "Reshape's target shape is computed at run time",
    "reshape.target": "Reshape's target shape is not a shape for the input",
    "flatten.axis": "Flatten's axis is out of range",
    "squeeze.axes": "Squeeze names an axis out of range or of extent other than 1",
    "transpose.perm": "Transpose's perm is not a permutation of the axes",
    "concat.axis": "Concat's axis is out of range",
    "slice.runtime_bounds": "a Slice bound is missing or computed at run time",
    "slice.steps": "a Slice step is not 1",
    "slice.axes": "a Slice axis is out of range",
    "slice.empty": "a Slice selects nothing on some axis",
    "gather.axis": "Gather's axis is out of range",
    "gather.indices": "Gather's indices are not one constant in range",
    # Activations.
    "gelu.approximate": "Gelu uses the tanh approximation",
    "clip.runtime_bound": "a Clip bound is computed at run time",
    "clip.bounds": "Clip's bounds are not scalars, or are neither [0, none) nor finite lo <= hi",
    # Quantization (ADR 0024).
    "quantize.block": "QuantizeLinear is blocked",
    "quantize.runtime_parameters": "QuantizeLinear's scale or zero point is computed at run time",
    "quantize.axis": "QuantizeLinear's scale is neither per tensor nor per axis of the right extent",
    "quantize.storage_type": "QuantizeLinear stores a type other than i8 or ui8",
    "dequantize.block": "DequantizeLinear is blocked",
    "dequantize.runtime_parameters": "DequantizeLinear's scale or zero point is computed at run time",
    "dequantize.axis": "DequantizeLinear's scale is neither per tensor nor per axis of the right extent",
    "dequantize.storage_type": "DequantizeLinear reads a type other than i8, ui8 or i32, or yields a non float",
}
