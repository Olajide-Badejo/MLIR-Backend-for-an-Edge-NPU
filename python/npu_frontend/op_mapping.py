# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The converter registry: every ONNX op type of the suite census to `npu` ops.

The op types are exactly the 28 of `experiments/p2/op_census.json`, mapped as
ADR 0022 planned. The list below is the contract; `test_frontend_mapping.py`
asserts it agrees with `CONVERTERS` in both directions, and with the census.

- ``Add`` to ``npu.add``, with numpy broadcasting left to the op.
- ``Attention`` to ``npu.scaled_dot_product_attention``, rank 4, no mask.
- ``AveragePool`` to ``npu.avg_pool2d``.
- ``BatchNormalization`` to ``npu.batch_norm``, inference form only.
- ``Clip`` to ``npu.relu`` for the bounds (0, none) and ``npu.clamp`` for two finite bounds.
- ``Concat`` to ``npu.concat``, with the axis made non negative.
- ``Conv`` to ``npu.conv2d``, rank 4, grouped, with an optional bias.
- ``DequantizeLinear`` to ``npu.dequantize``, per tensor or per axis.
- ``Flatten`` to ``npu.reshape``.
- ``Gather`` to ``npu.slice`` then ``npu.reshape``, for one constant index.
- ``Gelu`` to ``npu.gelu``, the exact form.
- ``Gemm`` to ``npu.matmul`` then ``npu.add``, the weight transposed as a constant.
- ``GlobalAveragePool`` to ``npu.avg_pool2d`` with a whole extent kernel.
- ``HardSigmoid`` to ``npu.hard_sigmoid``.
- ``HardSwish`` to ``npu.hard_swish``.
- ``Identity`` to no operation; its output name is bound to its input.
- ``LayerNormalization`` to ``npu.layer_norm``, last axis, scale and bias.
- ``MatMul`` to ``npu.matmul``, rank 2 or more on both sides.
- ``MaxPool`` to ``npu.max_pool2d``.
- ``Mul`` to ``npu.mul``, with numpy broadcasting left to the op.
- ``QuantizeLinear`` to ``npu.quantize``, per tensor or per axis.
- ``ReduceMean`` to ``npu.avg_pool2d``, over the two spatial axes.
- ``Relu`` to ``npu.relu``.
- ``Reshape`` to ``npu.reshape``, the target resolved to a static shape.
- ``Sigmoid`` to ``npu.sigmoid``.
- ``Slice`` to ``npu.slice``, constant bounds, unit steps.
- ``Squeeze`` to ``npu.reshape``.
- ``Transpose`` to ``npu.transpose``.

Everything else is refused by name. Every refusal carries a rule identifier
(`docs/FRONTEND.md` lists them), and every rule has a test.

**Ported from v2 at e1a94d3 (ADR 0027):** the registry and its documented
contract, the `auto_pad`, `count_include_pad`, `Clip`, `allowzero`,
`Identity`, `BatchNormalization` training form and `MaxPool` indices rules,
and the Gemm weight transposed once as a constant. **Not ported:** v2's
broadcast policy, which expanded constants because its dialect had one
broadcast and the `npu` dialect has numpy broadcasting (ADR 0022); v2's
"batch preserving flatten" refusal, because a Reshape's target shape fully
specifies it and the reference interpreter's agreement with onnxruntime
checks the arithmetic; destination operands, which the dialect does not have.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Final

import numpy as np
from onnx import NodeProto

from .attributes import (
    check_known_attributes,
    get_float,
    get_int,
    get_ints,
    get_string,
    require_int,
    require_ints,
)
from .context import ConversionContext
from .diagnostics import node_error
from .emitter import FLOAT_TYPES, Value, f32_array, f32_attr, i64_array, i64_attr

Converter = Callable[[ConversionContext, NodeProto], None]


# =============================================================================
# Shared helpers.
# =============================================================================


def _known(node: NodeProto, *names: str) -> None:
    check_known_attributes(node, frozenset(names))


def _input(node: NodeProto, index: int) -> str | None:
    """The name of an optional input, or None when it is absent or empty."""
    if len(node.input) > index and node.input[index]:
        return node.input[index]
    return None


def _output_count(node: NodeProto) -> int:
    return sum(1 for name in node.output if name)


def _result(ctx: ConversionContext, node: NodeProto) -> tuple[tuple[int, ...], str]:
    name = node.output[0]
    return ctx.shape(node, name), ctx.element_type(node, name)


def _emit(
    ctx: ConversionContext,
    node: NodeProto,
    mnemonic: str,
    operands: list[Value],
    attributes: dict[str, str] | None = None,
) -> None:
    """One op whose result is the node's first output, typed as ONNX inferred."""
    shape, element_type = _result(ctx, node)
    ctx.bind(
        node.output[0],
        ctx.writer.op(mnemonic, operands, shape, element_type, node.name, attributes),
    )


def _require_rank(
    ctx: ConversionContext, node: NodeProto, name: str, rank: int, rule: str, what: str
) -> tuple[int, ...]:
    shape = ctx.shape(node, name)
    if len(shape) != rank:
        raise node_error(
            node,
            f"{what} has rank {len(shape)}, and this op is implemented for rank "
            f"{rank} only, which is every instance in the suite census.",
            rule=rule,
        )
    return shape


def _reject_auto_pad(node: NodeProto) -> None:
    """`auto_pad` is NOTSET or the node is refused.

    SAME_UPPER, SAME_LOWER and VALID are all expressible as explicit pads, and
    an importer that resolved them would be a second implementation of a
    padding rule the exporter already resolved for every suite model. A wrong
    resolution is a shape that verifies and computes the wrong thing.
    """
    auto_pad = get_string(node, "auto_pad", "NOTSET")
    if auto_pad != "NOTSET":
        raise node_error(
            node,
            f"auto_pad is {auto_pad!r} and this importer implements NOTSET only. "
            "Re-export with explicit pads.",
            rule="window.auto_pad",
        )


def _spatial(node: NodeProto, name: str, values: list[int], expected: int) -> list[int]:
    if len(values) != expected:
        raise node_error(
            node,
            f"attribute {name!r} must have {expected} entries for a two "
            f"dimensional window, but it has {len(values)}: {values}.",
            rule="window.arity",
        )
    return values


def _window(node: NodeProto) -> tuple[list[int], list[int], list[int]]:
    """`strides`, `pads` and `dilations`, in ONNX order throughout.

    `pads` is `[top, left, bottom, right]`, the order the `npu` ops declare
    and `NPUShapeUtils.cpp` reads, so the asymmetric case cannot be right on
    one side and transposed on the other.
    """
    _reject_auto_pad(node)
    strides = _spatial(node, "strides", get_ints(node, "strides", [1, 1]), 2)
    pads = _spatial(node, "pads", get_ints(node, "pads", [0, 0, 0, 0]), 4)
    dilations = _spatial(node, "dilations", get_ints(node, "dilations", [1, 1]), 2)
    return strides, pads, dilations


def _normalise_axis(node: NodeProto, axis: int, rank: int, rule: str) -> int:
    """A possibly negative ONNX axis as a non negative one, or a refusal.

    Normalised here, because the `npu` ops take non negative axes only: a
    convention every consumer has to normalise again is one that one of them
    eventually forgets.
    """
    normalised = axis + rank if axis < 0 else axis
    if not 0 <= normalised < rank:
        raise node_error(
            node, f"axis {axis} is out of range for a rank {rank} tensor", rule=rule
        )
    return normalised


def _constant_ints(
    ctx: ConversionContext, node: NodeProto, name: str, role: str, rule: str
) -> list[int]:
    array = ctx.initializer(name)
    if array is None:
        raise node_error(
            node,
            f"the {role} {name!r} is computed at run time. Every shape in the "
            "dialect is static, so this input has to be a constant initializer.",
            rule=rule,
        )
    return [int(item) for item in np.asarray(array).reshape(-1)]


# =============================================================================
# Elementwise.
# =============================================================================


def convert_add(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node)
    _emit(ctx, node, "add", [ctx.value(node, n) for n in node.input])


def convert_mul(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node)
    _emit(ctx, node, "mul", [ctx.value(node, n) for n in node.input])


def _unary(mnemonic: str) -> Converter:
    def convert(ctx: ConversionContext, node: NodeProto) -> None:
        _known(node)
        _emit(ctx, node, mnemonic, [ctx.value(node, node.input[0])])

    return convert


convert_relu = _unary("relu")
convert_sigmoid = _unary("sigmoid")
convert_hard_swish = _unary("hard_swish")


def convert_hard_sigmoid(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "alpha", "beta")
    # ONNX's defaults, 0.2 and 0.5, which differ from MobileNetV3's 1/6 and
    # 0.5; the exporter writes both explicitly, and the defaults are read
    # here rather than assumed.
    alpha = get_float(node, "alpha", 0.2)
    beta = get_float(node, "beta", 0.5)
    _emit(
        ctx,
        node,
        "hard_sigmoid",
        [ctx.value(node, node.input[0])],
        {"alpha": f32_attr(alpha), "beta": f32_attr(beta)},
    )


def convert_gelu(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "approximate")
    approximate = get_string(node, "approximate", "none")
    if approximate != "none":
        raise node_error(
            node,
            f"approximate is {approximate!r}. npu.gelu is the exact erf form, "
            "the only one in the census; the tanh approximation is a different "
            "function and is refused rather than computed as the other.",
            rule="gelu.approximate",
        )
    _emit(ctx, node, "gelu", [ctx.value(node, node.input[0])])


def convert_clip(ctx: ConversionContext, node: NodeProto) -> None:
    """`Clip` is `npu.relu` for (0, none) and `npu.clamp` for two finite bounds.

    Since opset 11 the bounds are optional inputs rather than attributes, so
    they are read from the initializers, and an empty input name means the
    bound was omitted. An infinite upper bound is the same as an absent one.
    Anything without a lower bound, or with a lower bound but no upper bound
    other than 0, has no op in the dialect and is refused quoting the bounds.
    """
    _known(node)

    def bound(index: int, role: str) -> float | None:
        name = _input(node, index)
        if name is None:
            return None
        array = ctx.initializer(name)
        if array is None:
            raise node_error(
                node,
                f"the {role} bound {name!r} is computed at run time. npu.clamp "
                "holds its bounds as attributes, because every Clip in the "
                "census has constant bounds.",
                rule="clip.runtime_bound",
            )
        if array.size != 1:
            raise node_error(
                node,
                f"the {role} bound has {array.size} elements; Clip's bounds are "
                "scalars.",
                rule="clip.bounds",
            )
        return float(array.reshape(-1)[0])

    low = bound(1, "lower")
    high = bound(2, "upper")
    if high is not None and math.isinf(high) and high > 0:
        high = None
    operand = [ctx.value(node, node.input[0])]
    if low == 0.0 and high is None:
        _emit(ctx, node, "relu", operand)
        return
    if (
        low is not None
        and high is not None
        and math.isfinite(low)
        and math.isfinite(high)
        and low <= high
    ):
        _emit(
            ctx, node, "clamp", operand, {"min": f32_attr(low), "max": f32_attr(high)}
        )
        return
    raise node_error(
        node,
        f"the bounds are lower {low} and upper {high}. This importer imports "
        "a lower bound of 0 with no upper bound as npu.relu and two finite "
        "bounds with lower <= upper as npu.clamp, and has no op for any other "
        "pair.",
        rule="clip.bounds",
    )


# =============================================================================
# Windowed: convolution and pooling.
# =============================================================================


def convert_conv(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "auto_pad", "dilations", "group", "kernel_shape", "pads", "strides")
    _require_rank(ctx, node, node.input[0], 4, "conv.rank", "the input")
    filter_shape = _require_rank(ctx, node, node.input[1], 4, "conv.rank", "the filter")
    kernel_shape = get_ints(node, "kernel_shape", list(filter_shape[2:]))
    if list(kernel_shape) != list(filter_shape[2:]):
        raise node_error(
            node,
            f"kernel_shape is {list(kernel_shape)} but the filter's spatial "
            f"extents are {list(filter_shape[2:])}. Guessing which one is right "
            "is how a convolution reads the wrong window.",
            rule="conv.kernel_shape",
        )
    strides, pads, dilations = _window(node)
    operands = [ctx.value(node, node.input[0]), ctx.value(node, node.input[1])]
    bias = _input(node, 2)
    if bias is not None:
        operands.append(ctx.value(node, bias))
    _emit(
        ctx,
        node,
        "conv2d",
        operands,
        {
            "dilations": i64_array(dilations),
            "group": i64_attr(get_int(node, "group", 1)),
            "pads": i64_array(pads),
            "strides": i64_array(strides),
        },
    )


def _pool_common(ctx: ConversionContext, node: NodeProto) -> tuple[list[int], ...]:
    _require_rank(ctx, node, node.input[0], 4, "pool.rank", "the input")
    kernel = _spatial(node, "kernel_shape", require_ints(node, "kernel_shape"), 2)
    strides, pads, dilations = _window(node)
    if dilations != [1, 1]:
        raise node_error(
            node,
            f"dilations is {dilations}. No pool in the census is dilated, so the "
            "npu pools have no dilation (ADR 0022), and ignoring it would "
            "change both the window and the output shape.",
            rule="pool.dilations",
        )
    ceil_mode = get_int(node, "ceil_mode", 0)
    if ceil_mode != 0:
        raise node_error(
            node,
            "ceil_mode is 1. Every pool in the census rounds the output extent "
            "down, so the npu pools implement floor rounding only (ADR 0022).",
            rule="pool.ceil_mode",
        )
    return kernel, strides, pads


def convert_max_pool(ctx: ConversionContext, node: NodeProto) -> None:
    _known(
        node,
        "auto_pad",
        "ceil_mode",
        "dilations",
        "kernel_shape",
        "pads",
        "storage_order",
        "strides",
    )
    if _output_count(node) > 1:
        raise node_error(
            node,
            "the second output, Indices, is requested. npu.max_pool2d produces "
            "values only, and dropping an output would change what the graph "
            "computes.",
            rule="maxpool.indices",
        )
    if get_int(node, "storage_order", 0) != 0:
        raise node_error(
            node,
            "storage_order is 1. It only describes the Indices output, which is "
            "refused anyway, so it is refused rather than ignored.",
            rule="maxpool.indices",
        )
    kernel, strides, pads = _pool_common(ctx, node)
    _emit(
        ctx,
        node,
        "max_pool2d",
        [ctx.value(node, node.input[0])],
        {
            "kernel": i64_array(kernel),
            "pads": i64_array(pads),
            "strides": i64_array(strides),
        },
    )


def convert_average_pool(ctx: ConversionContext, node: NodeProto) -> None:
    """`AveragePool`. `count_include_pad = 1` is refused only with a nonzero pad.

    npu.avg_pool2d divides by the number of input elements in the window,
    the `count_include_pad = 0` rule, so the two settings disagree exactly
    when a window overlaps padding. With every pad zero no window does, and
    the dynamo exporter writes `count_include_pad = 1` on every AveragePool,
    so an unconditional refusal would refuse every exported average pool
    while proving nothing.
    """
    _known(
        node,
        "auto_pad",
        "ceil_mode",
        "count_include_pad",
        "dilations",
        "kernel_shape",
        "pads",
        "strides",
    )
    kernel, strides, pads = _pool_common(ctx, node)
    if get_int(node, "count_include_pad", 0) != 0 and any(pads):
        raise node_error(
            node,
            f"count_include_pad is 1 with pads {pads}. npu.avg_pool2d excludes "
            "padding from the divisor, and the two rules disagree exactly when "
            "a window overlaps the padding.",
            rule="avgpool.count_include_pad",
        )
    _emit(
        ctx,
        node,
        "avg_pool2d",
        [ctx.value(node, node.input[0])],
        {
            "kernel": i64_array(kernel),
            "pads": i64_array(pads),
            "strides": i64_array(strides),
        },
    )


def _whole_extent_pool(ctx: ConversionContext, node: NodeProto) -> None:
    shape = ctx.shape(node, node.input[0])
    _emit(
        ctx,
        node,
        "avg_pool2d",
        [ctx.value(node, node.input[0])],
        {
            "kernel": i64_array(shape[2:]),
            "pads": i64_array([0, 0, 0, 0]),
            "strides": i64_array([1, 1]),
        },
    )


def convert_global_average_pool(ctx: ConversionContext, node: NodeProto) -> None:
    """A pool whose kernel is the input's spatial extent computes exactly this."""
    _known(node)
    _require_rank(ctx, node, node.input[0], 4, "pool.rank", "the input")
    _whole_extent_pool(ctx, node)


def convert_reduce_mean(ctx: ConversionContext, node: NodeProto) -> None:
    """`ReduceMean` over axes {2, 3} with `keepdims = 1`: a whole extent pool.

    That is every ReduceMean in the census (ADR 0022): the global average
    pool of every trained CNN and every squeeze and excitation block. Any
    other reduction has no op in the dialect.
    """
    _known(node, "keepdims", "noop_with_empty_axes")
    shape = _require_rank(ctx, node, node.input[0], 4, "reducemean.axes", "the input")
    axes_name = _input(node, 1)
    if axes_name is None:
        raise node_error(
            node,
            "has no axes input, which reduces over every axis (or none, with "
            "noop_with_empty_axes). Only the mean over the two spatial axes "
            "has an op in the dialect.",
            rule="reducemean.axes",
        )
    axes = _constant_ints(ctx, node, axes_name, "axes", "reducemean.axes")
    normalised = sorted(_normalise_axis(node, a, 4, "reducemean.axes") for a in axes)
    if normalised != [2, 3]:
        raise node_error(
            node,
            f"reduces over the axes {axes}. Only the mean over the two spatial "
            "axes, [2, 3] or [-1, -2], is an average pool.",
            rule="reducemean.axes",
        )
    if get_int(node, "keepdims", 1) != 1:
        raise node_error(
            node,
            "keepdims is 0. The census has keepdims = 1 everywhere, which is "
            "the pool's own result shape; dropping the axes would need a "
            "reshape no suite model asks for.",
            rule="reducemean.keepdims",
        )
    del shape
    _whole_extent_pool(ctx, node)


# =============================================================================
# Contractions and normalizations.
# =============================================================================


def convert_matmul(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node)
    for name in node.input:
        if len(ctx.shape(node, name)) < 2:
            raise node_error(
                node,
                f"operand {name!r} has rank {len(ctx.shape(node, name))}. ONNX "
                "promotes a rank 1 operand to a matrix and drops the axis "
                "afterwards; npu.matmul has no such promotion and none is in "
                "the census.",
                rule="matmul.rank",
            )
    _emit(ctx, node, "matmul", [ctx.value(node, n) for n in node.input])


def convert_gemm(ctx: ConversionContext, node: NodeProto) -> None:
    """`Gemm` as `npu.matmul` on the transposed constant weight, then `npu.add`.

    Every Gemm in the census is a fully connected layer with alpha 1, beta 1,
    transA 0, transB 1 and a constant weight (ADR 0022), so the transpose
    happens once, here, on the constant, and no op needs Gemm's flags.
    """
    _known(node, "alpha", "beta", "transA", "transB")
    alpha = get_float(node, "alpha", 1.0)
    beta = get_float(node, "beta", 1.0)
    if alpha != 1.0 or beta != 1.0:
        raise node_error(
            node,
            f"alpha is {alpha} and beta is {beta}. Only 1 and 1 import: folding "
            "a scale into the weights would change constants for a reason "
            "invisible in the model.",
            rule="gemm.alpha_beta",
        )
    if get_int(node, "transA", 0) != 0:
        raise node_error(
            node,
            "transA is 1, which would need a transpose of the activation, a "
            "real op this importer will not insert silently.",
            rule="gemm.trans_a",
        )
    lhs = ctx.value(node, node.input[0])
    weight_name = node.input[1]
    if get_int(node, "transB", 0) != 0:
        weights = ctx.initializer(weight_name)
        if weights is None:
            raise node_error(
                node,
                f"transB is 1 and the weight {weight_name!r} is computed at run "
                "time, so it cannot be transposed once at import. Every Gemm in "
                "the census has a constant weight.",
                rule="gemm.trans_b",
            )
        rhs = ctx.writer.constant(np.ascontiguousarray(weights.T), weight_name)
    else:
        rhs = ctx.value(node, weight_name)
    bias = _input(node, 2)
    shape, element_type = _result(ctx, node)
    product = ctx.writer.op("matmul", [lhs, rhs], shape, element_type, node.name)
    if bias is None:
        ctx.bind(node.output[0], product)
        return
    ctx.bind(
        node.output[0],
        ctx.writer.op(
            "add", [product, ctx.value(node, bias)], shape, element_type, node.name
        ),
    )


def convert_batch_normalization(ctx: ConversionContext, node: NodeProto) -> None:
    """Inference batch normalization; the training form is refused."""
    _known(node, "epsilon", "momentum", "training_mode")
    if _output_count(node) > 1 or get_int(node, "training_mode", 0) != 0:
        raise node_error(
            node,
            "is the training form (training_mode 1, or the running statistics "
            "requested as outputs). This project compiles inference graphs.",
            rule="batchnorm.training",
        )
    _require_rank(ctx, node, node.input[0], 4, "batchnorm.rank", "the input")
    _emit(
        ctx,
        node,
        "batch_norm",
        [ctx.value(node, n) for n in node.input[:5]],
        {"epsilon": f32_attr(get_float(node, "epsilon", 1e-5))},
    )


def convert_layer_normalization(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "axis", "epsilon", "stash_type")
    rank = len(ctx.shape(node, node.input[0]))
    axis = _normalise_axis(node, get_int(node, "axis", -1), rank, "layernorm.axis")
    if axis != rank - 1:
        raise node_error(
            node,
            f"normalizes from axis {axis} of a rank {rank} input. npu.layer_norm "
            "normalizes over the last axis only, every instance in the census.",
            rule="layernorm.axis",
        )
    if _output_count(node) > 1:
        raise node_error(
            node,
            "requests the Mean or InvStdDev output, which npu.layer_norm does "
            "not produce.",
            rule="layernorm.outputs",
        )
    if get_int(node, "stash_type", 1) != 1:
        raise node_error(
            node,
            "stash_type is not 1, so the statistics would be computed in the "
            "input type. npu.layer_norm computes them in f32, as every census "
            "instance asks.",
            rule="layernorm.stash_type",
        )
    if _input(node, 2) is None:
        raise node_error(
            node,
            "has no bias input. npu.layer_norm requires one, as every instance "
            "in the census has.",
            rule="layernorm.bias",
        )
    _emit(
        ctx,
        node,
        "layer_norm",
        [ctx.value(node, n) for n in node.input[:3]],
        {"epsilon": f32_attr(get_float(node, "epsilon", 1e-5))},
    )


def convert_attention(ctx: ConversionContext, node: NodeProto) -> None:
    """Opset 23 `Attention`: three rank 4 inputs, no mask, the default scale.

    That is every one of ViT-Tiny's twelve (ADR 0022). `q_num_heads`,
    `kv_num_heads` and `softmax_precision` are not read, so a node carrying
    them is refused by the unknown attribute rule.
    """
    _known(node, "is_causal", "qk_matmul_output_mode", "scale", "softcap")
    for index, role in ((0, "query"), (1, "key"), (2, "value")):
        _require_rank(ctx, node, node.input[index], 4, "attention.rank", f"the {role}")
    if _input(node, 3) is not None:
        raise node_error(
            node,
            "has an attention mask. npu.scaled_dot_product_attention has none; "
            "no census instance is masked.",
            rule="attention.mask",
        )
    if _input(node, 4) is not None or _input(node, 5) is not None:
        raise node_error(
            node,
            "has a past key or value (a cache), which this static, single pass "
            "importer does not represent.",
            rule="attention.cache",
        )
    if _output_count(node) > 1:
        raise node_error(
            node,
            "requests the present key, present value or QK output, which the op "
            "does not produce.",
            rule="attention.outputs",
        )
    if get_int(node, "is_causal", 0) != 0:
        raise node_error(
            node,
            "is causal. The op has no causal mask; no census instance is.",
            rule="attention.causal",
        )
    if any(attribute.name == "scale" for attribute in node.attribute):
        raise node_error(
            node,
            "sets an explicit scale. The op's scale is 1 / sqrt(head size), the "
            "default every census instance uses.",
            rule="attention.scale",
        )
    if get_float(node, "softcap", 0.0) != 0.0:
        raise node_error(
            node,
            "sets a softcap, which the op does not apply.",
            rule="attention.softcap",
        )
    query = ctx.shape(node, node.input[0])
    key = ctx.shape(node, node.input[1])
    if query[1] != key[1]:
        raise node_error(
            node,
            f"has {query[1]} query heads and {key[1]} key heads (grouped query "
            "attention). The op requires equal head counts.",
            rule="attention.heads",
        )
    _emit(
        ctx,
        node,
        "scaled_dot_product_attention",
        [ctx.value(node, n) for n in node.input[:3]],
    )


# =============================================================================
# Data movement.
# =============================================================================


def _reshape_to(
    ctx: ConversionContext, node: NodeProto, shape: tuple[int, ...]
) -> None:
    ctx.expect_shape(node, node.output[0], shape)
    _emit(ctx, node, "reshape", [ctx.value(node, node.input[0])])


def convert_reshape(ctx: ConversionContext, node: NodeProto) -> None:
    """`Reshape`, with `allowzero` handled rather than assumed.

    With `allowzero = 0` a zero copies the input extent; with 1 it is a
    literal zero, an empty tensor the dialect cannot hold. The dynamo
    exporter writes `allowzero = 1` everywhere, and without a zero in the
    target the two are identical, so the refusal needs an actual zero.
    """
    _known(node, "allowzero")
    input_shape = ctx.shape(node, node.input[0])
    requested = _constant_ints(
        ctx, node, node.input[1], "shape", "reshape.runtime_shape"
    )
    allowzero = get_int(node, "allowzero", 0)
    if allowzero != 0 and 0 in requested:
        raise node_error(
            node,
            f"the target shape {requested} has a zero with allowzero set, a "
            "literal empty extent the dialect cannot represent.",
            rule="reshape.target",
        )
    resolved: list[int] = []
    for axis, extent in enumerate(requested):
        if extent == 0:
            if axis >= len(input_shape):
                raise node_error(
                    node,
                    f"the target shape {requested} copies axis {axis}, which a "
                    f"rank {len(input_shape)} input does not have.",
                    rule="reshape.target",
                )
            resolved.append(input_shape[axis])
        else:
            resolved.append(extent)
    unknown = [axis for axis, extent in enumerate(resolved) if extent == -1]
    if len(unknown) > 1 or any(extent < -1 for extent in resolved):
        raise node_error(
            node,
            f"the target shape {requested} is not a shape: more than one -1, or "
            "a negative extent.",
            rule="reshape.target",
        )
    if unknown:
        known = math.prod(extent for extent in resolved if extent != -1)
        total = math.prod(input_shape)
        if known == 0 or total % known != 0:
            raise node_error(
                node,
                f"the target shape {requested} cannot be completed for an input "
                f"of {math.prod(input_shape)} elements.",
                rule="reshape.target",
            )
        resolved[unknown[0]] = total // known
    _reshape_to(ctx, node, tuple(resolved))


def convert_flatten(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "axis")
    shape = ctx.shape(node, node.input[0])
    axis = get_int(node, "axis", 1)
    # Flatten accepts axis == rank (everything in the first dimension), one
    # more than a normal axis range, so it is normalised by hand.
    normalised = axis + len(shape) if axis < 0 else axis
    if not 0 <= normalised <= len(shape):
        raise node_error(
            node,
            f"axis {axis} is out of range for a rank {len(shape)} input",
            rule="flatten.axis",
        )
    _reshape_to(
        ctx,
        node,
        (math.prod(shape[:normalised]), math.prod(shape[normalised:])),
    )


def convert_squeeze(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node)
    shape = ctx.shape(node, node.input[0])
    axes_name = _input(node, 1)
    if axes_name is None:
        drop = {axis for axis, extent in enumerate(shape) if extent == 1}
    else:
        axes = _constant_ints(ctx, node, axes_name, "axes", "squeeze.axes")
        drop = {_normalise_axis(node, a, len(shape), "squeeze.axes") for a in axes}
        for axis in sorted(drop):
            if shape[axis] != 1:
                raise node_error(
                    node,
                    f"squeezes axis {axis}, whose extent is {shape[axis]}, not 1.",
                    rule="squeeze.axes",
                )
    _reshape_to(
        ctx,
        node,
        tuple(extent for axis, extent in enumerate(shape) if axis not in drop),
    )


def convert_transpose(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "perm")
    rank = len(ctx.shape(node, node.input[0]))
    permutation = get_ints(node, "perm", list(reversed(range(rank))))
    if sorted(permutation) != list(range(rank)):
        raise node_error(
            node,
            f"perm is {permutation}, which is not a permutation of the {rank} axes",
            rule="transpose.perm",
        )
    _emit(
        ctx,
        node,
        "transpose",
        [ctx.value(node, node.input[0])],
        {"permutation": i64_array(permutation)},
    )


def convert_concat(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "axis")
    rank = len(ctx.shape(node, node.input[0]))
    axis = _normalise_axis(node, require_int(node, "axis"), rank, "concat.axis")
    _emit(
        ctx,
        node,
        "concat",
        [ctx.value(node, name) for name in node.input],
        {"axis": i64_attr(axis)},
    )


def _slice(
    ctx: ConversionContext,
    node: NodeProto,
    offsets: list[int],
    sizes: list[int],
    name_suffix: str = "",
) -> Value:
    source = ctx.value(node, node.input[0])
    return ctx.writer.op(
        "slice",
        [source],
        sizes,
        source.element_type,
        node.name + name_suffix,
        {"offsets": i64_array(offsets), "sizes": i64_array(sizes)},
    )


def convert_slice(ctx: ConversionContext, node: NodeProto) -> None:
    """`Slice` with constant bounds and unit steps, resolved per ONNX's rules.

    Starts and ends are clamped to `[0, extent]` after adding the extent to a
    negative one, which is how ONNX writes "to the end" as a huge end. A
    resulting empty slice has no representation, since every dialect tensor
    has extents of at least one.
    """
    _known(node)
    shape = ctx.shape(node, node.input[0])
    rank = len(shape)
    names = [_input(node, index) for index in range(1, 5)]
    if names[0] is None or names[1] is None:
        raise node_error(
            node, "has no starts or ends input", rule="slice.runtime_bounds"
        )
    starts = _constant_ints(ctx, node, names[0], "starts", "slice.runtime_bounds")
    ends = _constant_ints(ctx, node, names[1], "ends", "slice.runtime_bounds")
    axes = (
        _constant_ints(ctx, node, names[2], "axes", "slice.runtime_bounds")
        if names[2] is not None
        else list(range(len(starts)))
    )
    steps = (
        _constant_ints(ctx, node, names[3], "steps", "slice.runtime_bounds")
        if names[3] is not None
        else [1] * len(starts)
    )
    if any(step != 1 for step in steps):
        raise node_error(
            node,
            f"steps are {steps}. npu.slice has unit strides only, every census "
            "instance's.",
            rule="slice.steps",
        )
    offsets = [0] * rank
    sizes = list(shape)
    for start, end, axis in zip(starts, ends, axes, strict=True):
        axis = _normalise_axis(node, axis, rank, "slice.axes")
        extent = shape[axis]
        begin = min(max(start + extent if start < 0 else start, 0), extent)
        stop = min(max(end + extent if end < 0 else end, 0), extent)
        if stop <= begin:
            raise node_error(
                node,
                f"selects nothing on axis {axis} (start {start}, end {end}, "
                f"extent {extent}); an empty tensor has no representation.",
                rule="slice.empty",
            )
        offsets[axis] = begin
        sizes[axis] = stop - begin
    ctx.expect_shape(node, node.output[0], tuple(sizes))
    ctx.bind(node.output[0], _slice(ctx, node, offsets, sizes))


def convert_gather(ctx: ConversionContext, node: NodeProto) -> None:
    """`Gather` of one constant index: a slice, then a reshape that drops the axis.

    ViT-Tiny's class token read, `x[:, 0]`, is the census's only Gather. A
    gather of several or of run time indices is a real data dependent op
    the dialect does not have.
    """
    _known(node, "axis")
    shape = ctx.shape(node, node.input[0])
    axis = _normalise_axis(node, get_int(node, "axis", 0), len(shape), "gather.axis")
    indices = ctx.initializer(node.input[1])
    if indices is None:
        raise node_error(
            node,
            "the indices are computed at run time; only a constant index is a "
            "static slice.",
            rule="gather.indices",
        )
    if indices.size != 1:
        raise node_error(
            node,
            f"gathers {indices.size} indices; only one constant index is a " "slice.",
            rule="gather.indices",
        )
    index = int(indices.reshape(-1)[0])
    resolved = index + shape[axis] if index < 0 else index
    if not 0 <= resolved < shape[axis]:
        raise node_error(
            node,
            f"index {index} is out of range for an extent of {shape[axis]}",
            rule="gather.indices",
        )
    offsets = [0] * len(shape)
    sizes = list(shape)
    offsets[axis] = resolved
    sizes[axis] = 1
    sliced = _slice(ctx, node, offsets, sizes, name_suffix="")
    result_shape = (*shape[:axis], *indices.shape, *shape[axis + 1 :])
    ctx.expect_shape(node, node.output[0], tuple(result_shape))
    if tuple(sizes) == tuple(result_shape):
        ctx.bind(node.output[0], sliced)
        return
    ctx.bind(
        node.output[0],
        ctx.writer.op(
            "reshape", [sliced], result_shape, sliced.element_type, node.name
        ),
    )


def convert_identity(ctx: ConversionContext, node: NodeProto) -> None:
    """`Identity` emits nothing: its output name is bound to its input's value."""
    _known(node)
    ctx.bind(node.output[0], ctx.value(node, node.input[0]))


# =============================================================================
# Quantization (ADR 0024).
# =============================================================================


def _quantization_parameters(
    ctx: ConversionContext, node: NodeProto, prefix: str, data_name: str
) -> dict[str, str]:
    """`scales`, `zero_points` and, per axis, `axis`, read from constants."""
    if get_int(node, "block_size", 0) != 0:
        raise node_error(
            node,
            "is blocked (block_size is not 0). The dialect has per tensor and "
            "per axis parameters only (ADR 0024).",
            rule=f"{prefix}.block",
        )
    scale_name = node.input[1]
    scale = ctx.initializer(scale_name)
    zero_point_name = _input(node, 2)
    zero_point = None if zero_point_name is None else ctx.initializer(zero_point_name)
    if scale is None or (zero_point_name is not None and zero_point is None):
        raise node_error(
            node,
            "the scale or zero point is computed at run time. The dialect holds "
            "them as attributes (ADR 0024), so they must be constants.",
            rule=f"{prefix}.runtime_parameters",
        )
    rank = len(ctx.shape(node, data_name))
    attributes: dict[str, str] = {}
    if scale.ndim == 0:
        count = 1
    elif scale.ndim == 1:
        axis = _normalise_axis(node, get_int(node, "axis", 1), rank, f"{prefix}.axis")
        count = ctx.shape(node, data_name)[axis]
        if scale.size != count:
            raise node_error(
                node,
                f"has {scale.size} scales for an extent of {count} on axis {axis}",
                rule=f"{prefix}.axis",
            )
        attributes["axis"] = i64_attr(axis)
    else:
        raise node_error(
            node,
            f"the scale has rank {scale.ndim}; per tensor is rank 0 and per axis "
            "is rank 1.",
            rule=f"{prefix}.axis",
        )
    zeros = (
        np.zeros(count, dtype=np.int64)
        if zero_point is None
        else np.asarray(zero_point, dtype=np.int64).reshape(-1)
    )
    attributes["scales"] = f32_array([float(item) for item in scale.reshape(-1)])
    attributes["zero_points"] = i64_array([int(item) for item in zeros])
    return attributes


def convert_quantize_linear(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "axis", "block_size", "output_dtype", "saturate")
    shape, storage = _result(ctx, node)
    del shape
    if storage not in ("i8", "ui8"):
        raise node_error(
            node,
            f"quantizes to {storage}. npu.quantize stores i8 or ui8 (ADR 0024).",
            rule="quantize.storage_type",
        )
    attributes = _quantization_parameters(ctx, node, "quantize", node.input[0])
    _emit(ctx, node, "quantize", [ctx.value(node, node.input[0])], attributes)


def convert_dequantize_linear(ctx: ConversionContext, node: NodeProto) -> None:
    _known(node, "axis", "block_size", "output_dtype")
    storage = ctx.element_type(node, node.input[0])
    if storage not in ("i8", "ui8", "i32"):
        raise node_error(
            node,
            f"dequantizes {storage}. npu.dequantize reads i8, ui8 or i32 (ADR 0024).",
            rule="dequantize.storage_type",
        )
    if ctx.element_type(node, node.output[0]) not in FLOAT_TYPES:
        raise node_error(
            node,
            "dequantizes to a type that is not f32 or f16.",
            rule="dequantize.storage_type",
        )
    attributes = _quantization_parameters(ctx, node, "dequantize", node.input[0])
    _emit(ctx, node, "dequantize", [ctx.value(node, node.input[0])], attributes)


CONVERTERS: Final[dict[str, Converter]] = {
    "Add": convert_add,
    "Attention": convert_attention,
    "AveragePool": convert_average_pool,
    "BatchNormalization": convert_batch_normalization,
    "Clip": convert_clip,
    "Concat": convert_concat,
    "Conv": convert_conv,
    "DequantizeLinear": convert_dequantize_linear,
    "Flatten": convert_flatten,
    "Gather": convert_gather,
    "Gelu": convert_gelu,
    "Gemm": convert_gemm,
    "GlobalAveragePool": convert_global_average_pool,
    "HardSigmoid": convert_hard_sigmoid,
    "HardSwish": convert_hard_swish,
    "Identity": convert_identity,
    "LayerNormalization": convert_layer_normalization,
    "MatMul": convert_matmul,
    "MaxPool": convert_max_pool,
    "Mul": convert_mul,
    "QuantizeLinear": convert_quantize_linear,
    "ReduceMean": convert_reduce_mean,
    "Relu": convert_relu,
    "Reshape": convert_reshape,
    "Sigmoid": convert_sigmoid,
    "Slice": convert_slice,
    "Squeeze": convert_squeeze,
    "Transpose": convert_transpose,
}


def documented_converters() -> list[str]:
    """The op types this module's docstring lists, read out of the docstring."""
    assert __doc__ is not None
    return re.findall(r"^- ``(\w+)`` to ", __doc__, re.MULTILINE)
