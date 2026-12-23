# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Every refusal of the ONNX importer, one test per rule.

Each case triggers exactly one rule of `npu_frontend.diagnostics.RULES` and
checks the error's `rule`, that its message names the node and its op type
(Section 11: a specific reason), and a fragment of the reason itself. The
graph level rules go through `import_model`; a converter's rules call the
converter on a hand built context, so a model the ONNX checker would reject
first can still reach the converter's own check (the importer must not rely
on the checker for what it refuses).

`test_every_rule_has_a_case` and `test_the_source_names_only_catalogued_rules`
keep the catalogue, the code and these tests in step. None of these tests
needs `npu-opt`: every refusal happens before the module is verified.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from npu_frontend import ONNXImportError, import_model, onnx_importer
from npu_frontend.context import ConversionContext
from npu_frontend.diagnostics import RULES
from npu_frontend.emitter import ModuleWriter
from npu_frontend.mapping_cases import F16, F32, model
from npu_frontend.op_mapping import CONVERTERS
from onnx import TensorProto, helper

PACKAGE = Path(__file__).resolve().parents[2] / "python" / "npu_frontend"

Types = Mapping[str, tuple[tuple[int, ...], str]]


def node(
    op: str, inputs: Sequence[str], outputs: Sequence[str], **attributes: Any
) -> onnx.NodeProto:
    return helper.make_node(
        op, list(inputs), list(outputs), name="the_node", **attributes
    )


def convert(
    onnx_node: onnx.NodeProto,
    types: Types,
    initializers: Mapping[str, Any] | None = None,
    *,
    unbound: Sequence[str] = (),
) -> ONNXImportError:
    """Run one converter on a context holding `types`, and return its refusal.

    Every typed input that is not an initializer is bound as a function
    argument, except the names in `unbound`.
    """
    constants = {
        name: np.asarray(array) for name, array in (initializers or {}).items()
    }
    writer = ModuleWriter("main")
    ctx = ConversionContext(writer, dict(types), constants)
    for name in onnx_node.input:
        if name and name not in constants and name in types and name not in unbound:
            ctx.bind(name, writer.argument(*types[name]))
    with pytest.raises(ONNXImportError) as caught:
        CONVERTERS[onnx_node.op_type](ctx, onnx_node)
    error = caught.value
    assert f"{onnx_node.op_type} node 'the_node'" in str(error)
    return error


def refused(built: onnx.ModelProto) -> ONNXImportError:
    with pytest.raises(ONNXImportError) as caught:
        import_model(built)
    return caught.value


def f32(*shape: int) -> tuple[tuple[int, ...], str]:
    return (tuple(shape), "f32")


def i64(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


X4 = {"x": f32(1, 3, 8, 8), "y": f32(1, 3, 8, 8)}


# -- The graph ---------------------------------------------------------------


def _graph_checker() -> ONNXImportError:
    # Relu with two inputs: the checker's schema check refuses it.
    built = model(
        [node("Relu", ["x", "x"], ["y"])], [("x", F32, (2,))], [("y", F32, (2,))]
    )
    return refused(built)


def _graph_domain() -> ONNXImportError:
    built = model([node("Relu", ["x"], ["y"])], [("x", F32, (2,))], [("y", F32, (2,))])
    built.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return refused(built)


def _graph_opset() -> ONNXImportError:
    built = model(
        [node("Relu", ["x"], ["y"])], [("x", F32, (2,))], [("y", F32, (2,))], opset=21
    )
    return refused(built)


def _graph_functions() -> ONNXImportError:
    built = model([node("Relu", ["x"], ["y"])], [("x", F32, (2,))], [("y", F32, (2,))])
    built.opset_import.append(helper.make_opsetid("local", 1))
    built.functions.append(
        helper.make_function(
            "local",
            "F",
            ["a"],
            ["b"],
            [helper.make_node("Relu", ["a"], ["b"])],
            [helper.make_opsetid("", 23)],
        )
    )
    return refused(built)


def _graph_inference() -> ONNXImportError:
    # The checker's full check runs strict inference too, so on a real model
    # it refuses first and this rule is the second line: the importer's own
    # inference (with data propagation) must refuse even if the checker did
    # not. Shapes 2 and 3 do not broadcast.
    built = model(
        [node("Add", ["a", "b"], ["y"])],
        [("a", F32, (2,)), ("b", F32, (3,))],
        [("y", F32, (3,))],
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(onnx_importer, "_check_model", lambda model: None)
        return refused(built)


def _graph_signature() -> ONNXImportError:
    built = model(
        [node("Relu", ["x"], ["y"])],
        [("x", TensorProto.INT32, (2,))],
        [("y", TensorProto.INT32, (2,))],
    )
    return refused(built)


def _graph_dynamic_shape() -> ONNXImportError:
    built = model([node("Relu", ["x"], ["y"])], [("x", F32, ("n",))], [("y", F32, ("n",))])  # type: ignore[list-item]
    return refused(built)


def _graph_order() -> ONNXImportError:
    # The checker refuses an unsorted graph first; the converter's own check
    # is what stands behind it.
    return convert(
        node("Relu", ["nowhere"], ["y"]),
        {"nowhere": f32(2), "y": f32(2)},
        unbound=["nowhere"],
    )


def _graph_outputs() -> ONNXImportError:
    # The output is the initializer itself: no node produces it.
    built = model(
        [node("Relu", ["x"], ["y"])],
        [("x", F32, (2,))],
        [("c", F32, (2,))],
        [("c", np.ones(2, np.float32))],
    )
    return refused(built)


def _op_unsupported() -> ONNXImportError:
    built = model([node("Tanh", ["x"], ["y"])], [("x", F32, (2,))], [("y", F32, (2,))])
    error = refused(built)
    assert "Tanh node 'the_node'" in str(error)
    return error


def _value_element_type() -> ONNXImportError:
    # An int64 initializer used as a tensor operand.
    return convert(
        node("Add", ["x", "c"], ["y"]),
        {"x": f32(2), "y": f32(2), "c": ((2,), "i64")},
        {"c": i64(1, 2)},
    )


def _shape_disagreement() -> ONNXImportError:
    return convert(
        node("Reshape", ["x", "s"], ["y"]),
        {"x": f32(2, 6), "y": f32(4, 4)},
        {"s": i64(3, 4)},
    )


# -- Attributes --------------------------------------------------------------


def _attributes_type() -> ONNXImportError:
    return convert(
        node("Concat", ["x", "y"], ["z"], axis=1.5), {**X4, "z": f32(1, 6, 8, 8)}
    )


def _attributes_required() -> ONNXImportError:
    return convert(node("Concat", ["x", "y"], ["z"]), {**X4, "z": f32(1, 6, 8, 8)})


def _attributes_unknown() -> ONNXImportError:
    return convert(node("Relu", ["x"], ["y"], colour=3), X4)


# -- Windows -------------------------------------------------------------------

CONV = {"x": f32(1, 3, 8, 8), "w": f32(4, 3, 3, 3), "y": f32(1, 4, 6, 6)}
CONV_W = {"w": np.zeros((4, 3, 3, 3), np.float32)}
POOL = {"x": f32(1, 3, 8, 8), "y": f32(1, 3, 4, 4)}


def _window_auto_pad() -> ONNXImportError:
    return convert(node("Conv", ["x", "w"], ["y"], auto_pad="SAME_UPPER"), CONV, CONV_W)


def _window_arity() -> ONNXImportError:
    return convert(node("Conv", ["x", "w"], ["y"], strides=[1, 1, 1]), CONV, CONV_W)


def _conv_rank() -> ONNXImportError:
    return convert(
        node("Conv", ["x", "w"], ["y"]),
        {"x": f32(1, 3, 8), "w": f32(4, 3, 3), "y": f32(1, 4, 6)},
        {"w": np.zeros((4, 3, 3), np.float32)},
    )


def _conv_kernel_shape() -> ONNXImportError:
    return convert(node("Conv", ["x", "w"], ["y"], kernel_shape=[5, 5]), CONV, CONV_W)


def _pool_rank() -> ONNXImportError:
    return convert(
        node("MaxPool", ["x"], ["y"], kernel_shape=[2]),
        {"x": f32(1, 3, 8), "y": f32(1, 3, 4)},
    )


def _pool_dilations() -> ONNXImportError:
    return convert(
        node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], dilations=[2, 2]), POOL
    )


def _pool_ceil_mode() -> ONNXImportError:
    return convert(
        node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], ceil_mode=1), POOL
    )


def _maxpool_indices() -> ONNXImportError:
    return convert(
        node("MaxPool", ["x"], ["y", "i"], kernel_shape=[2, 2], strides=[2, 2]),
        {**POOL, "i": ((1, 3, 4, 4), "i64")},
    )


def _avgpool_count_include_pad() -> ONNXImportError:
    return convert(
        node(
            "AveragePool",
            ["x"],
            ["y"],
            kernel_shape=[2, 2],
            pads=[1, 1, 1, 1],
            count_include_pad=1,
        ),
        {"x": f32(1, 3, 8, 8), "y": f32(1, 3, 9, 9)},
    )


def _reducemean_axes() -> ONNXImportError:
    return convert(
        node("ReduceMean", ["x", "a"], ["y"]),
        {"x": f32(1, 3, 8, 8), "y": f32(1, 1, 8, 8)},
        {"a": i64(1)},
    )


def _reducemean_keepdims() -> ONNXImportError:
    return convert(
        node("ReduceMean", ["x", "a"], ["y"], keepdims=0),
        {"x": f32(1, 3, 8, 8), "y": f32(1, 3)},
        {"a": i64(2, 3)},
    )


# -- Contractions and normalisations -----------------------------------------


def _matmul_rank() -> ONNXImportError:
    return convert(
        node("MatMul", ["a", "b"], ["y"]), {"a": f32(3), "b": f32(3, 4), "y": f32(4)}
    )


GEMM = {"a": f32(2, 3), "b": f32(4, 3), "y": f32(2, 4)}


def _gemm_alpha_beta() -> ONNXImportError:
    return convert(node("Gemm", ["a", "b"], ["y"], alpha=2.0, transB=1), GEMM)


def _gemm_trans_a() -> ONNXImportError:
    return convert(
        node("Gemm", ["a", "b"], ["y"], transA=1),
        {"a": f32(3, 2), "b": f32(3, 4), "y": f32(2, 4)},
    )


def _gemm_trans_b() -> ONNXImportError:
    # b is an argument, not an initializer.
    return convert(node("Gemm", ["a", "b"], ["y"], transB=1), GEMM)


BN_INPUTS = ["x", "s", "b", "m", "v"]
BN_CONSTANTS = {name: np.ones(3, np.float32) for name in BN_INPUTS[1:]}


def _batchnorm_rank() -> ONNXImportError:
    return convert(
        node("BatchNormalization", BN_INPUTS, ["y"]),
        {"x": f32(1, 3, 8), "y": f32(1, 3, 8)},
        BN_CONSTANTS,
    )


def _batchnorm_training() -> ONNXImportError:
    return convert(
        node("BatchNormalization", BN_INPUTS, ["y"], training_mode=1), X4, BN_CONSTANTS
    )


LN = {"x": f32(2, 5, 8), "y": f32(2, 5, 8)}
LN_CONSTANTS = {"s": np.ones(8, np.float32), "b": np.zeros(8, np.float32)}


def _layernorm_axis() -> ONNXImportError:
    return convert(
        node("LayerNormalization", ["x", "s", "b"], ["y"], axis=1),
        LN,
        {"s": np.ones((5, 8), np.float32), "b": np.zeros((5, 8), np.float32)},
    )


def _layernorm_outputs() -> ONNXImportError:
    return convert(
        node("LayerNormalization", ["x", "s", "b"], ["y", "mean"]),
        {**LN, "mean": f32(2, 5, 1)},
        LN_CONSTANTS,
    )


def _layernorm_stash_type() -> ONNXImportError:
    return convert(
        node("LayerNormalization", ["x", "s", "b"], ["y"], stash_type=10),
        LN,
        LN_CONSTANTS,
    )


def _layernorm_bias() -> ONNXImportError:
    return convert(node("LayerNormalization", ["x", "s"], ["y"]), LN, LN_CONSTANTS)


QKV = {
    "q": f32(1, 2, 5, 4),
    "k": f32(1, 2, 5, 4),
    "v": f32(1, 2, 5, 4),
    "y": f32(1, 2, 5, 4),
}


def _attention(
    inputs: Sequence[str] = ("q", "k", "v"),
    outputs: Sequence[str] = ("y",),
    types: Types = QKV,
    **attributes: Any,
) -> ONNXImportError:
    return convert(node("Attention", inputs, outputs, **attributes), types)


def _attention_rank() -> ONNXImportError:
    return _attention(
        types={
            "q": f32(1, 5, 8),
            "k": f32(1, 5, 8),
            "v": f32(1, 5, 8),
            "y": f32(1, 5, 8),
        }
    )


def _attention_mask() -> ONNXImportError:
    return _attention(("q", "k", "v", "m"), types={**QKV, "m": f32(5, 5)})


def _attention_cache() -> ONNXImportError:
    return _attention(("q", "k", "v", "", "pk"), types={**QKV, "pk": f32(1, 2, 3, 4)})


def _attention_outputs() -> ONNXImportError:
    return _attention(
        outputs=("y", "present_key"), types={**QKV, "present_key": f32(1, 2, 5, 4)}
    )


def _attention_causal() -> ONNXImportError:
    return _attention(is_causal=1)


def _attention_scale() -> ONNXImportError:
    return _attention(scale=0.5)


def _attention_softcap() -> ONNXImportError:
    return _attention(softcap=30.0)


def _attention_heads() -> ONNXImportError:
    return _attention(types={**QKV, "k": f32(1, 1, 5, 4), "v": f32(1, 1, 5, 4)})


# -- Data movement -----------------------------------------------------------


def _reshape_runtime_shape() -> ONNXImportError:
    return convert(
        node("Reshape", ["x", "s"], ["y"]),
        {"x": f32(2, 6), "s": ((2,), "i64"), "y": f32(3, 4)},
    )


def _reshape_target() -> ONNXImportError:
    return convert(
        node("Reshape", ["x", "s"], ["y"]),
        {"x": f32(2, 6), "y": f32(3, 4)},
        {"s": i64(-1, -1)},
    )


def _flatten_axis() -> ONNXImportError:
    return convert(
        node("Flatten", ["x"], ["y"], axis=5), {"x": f32(2, 6), "y": f32(12, 1)}
    )


def _squeeze_axes() -> ONNXImportError:
    return convert(
        node("Squeeze", ["x", "a"], ["y"]), {"x": f32(2, 6), "y": f32(6)}, {"a": i64(0)}
    )


def _transpose_perm() -> ONNXImportError:
    return convert(
        node("Transpose", ["x"], ["y"], perm=[0, 0]), {"x": f32(2, 6), "y": f32(2, 2)}
    )


def _concat_axis() -> ONNXImportError:
    return convert(
        node("Concat", ["x", "y"], ["z"], axis=4), {**X4, "z": f32(1, 6, 8, 8)}
    )


SLICE = {"x": f32(4, 6), "y": f32(2, 6)}


def _slice(
    starts: Sequence[int],
    ends: Sequence[int],
    axes: Sequence[int] = (0,),
    steps: Sequence[int] = (1,),
) -> ONNXImportError:
    return convert(
        node("Slice", ["x", "s", "e", "a", "t"], ["y"]),
        SLICE,
        {"s": i64(*starts), "e": i64(*ends), "a": i64(*axes), "t": i64(*steps)},
    )


def _slice_runtime_bounds() -> ONNXImportError:
    return convert(
        node("Slice", ["x", "s", "e"], ["y"]),
        {**SLICE, "s": ((1,), "i64")},
        {"e": i64(2)},
    )


def _gather_axis() -> ONNXImportError:
    return convert(
        node("Gather", ["x", "i"], ["y"], axis=2),
        {"x": f32(4, 6), "y": f32(6)},
        {"i": i64(0)},
    )


def _gather_indices() -> ONNXImportError:
    return convert(
        node("Gather", ["x", "i"], ["y"]), {"x": f32(4, 6), "y": f32(6)}, {"i": i64(9)}
    )


# -- Activations -------------------------------------------------------------


def _clip(
    inputs: Sequence[str], types: Types, constants: Mapping[str, Any]
) -> ONNXImportError:
    return convert(
        node("Clip", inputs, ["y"]), {"x": f32(2), "y": f32(2), **types}, constants
    )


# -- Quantization ------------------------------------------------------------

Q = {"x": f32(4, 3), "y": ((4, 3), "i8")}
Q_SCALE = {"s": np.float32(0.1), "z": np.int8(0)}


DQ = {"x": ((4, 3), "i8"), "y": f32(4, 3)}


def _quantize(
    prefix: str,
    types: Types | None = None,
    constants: Mapping[str, Any] = Q_SCALE,
    inputs: Sequence[str] = ("x", "s", "z"),
    **attributes: Any,
) -> ONNXImportError:
    """A QuantizeLinear (`prefix` quantize) or DequantizeLinear refusal."""
    op = "QuantizeLinear" if prefix == "quantize" else "DequantizeLinear"
    default = Q if prefix == "quantize" else DQ
    return convert(node(op, inputs, ["y"], **attributes), types or default, constants)


CASES: dict[str, Callable[[], ONNXImportError]] = {
    "graph.checker": _graph_checker,
    "graph.domain": _graph_domain,
    "graph.opset": _graph_opset,
    "graph.functions": _graph_functions,
    "graph.inference": _graph_inference,
    "graph.signature": _graph_signature,
    "graph.dynamic_shape": _graph_dynamic_shape,
    "graph.order": _graph_order,
    "graph.outputs": _graph_outputs,
    "op.unsupported": _op_unsupported,
    "value.element_type": _value_element_type,
    "shape.disagreement": _shape_disagreement,
    "attributes.type": _attributes_type,
    "attributes.required": _attributes_required,
    "attributes.unknown": _attributes_unknown,
    "window.auto_pad": _window_auto_pad,
    "window.arity": _window_arity,
    "conv.rank": _conv_rank,
    "conv.kernel_shape": _conv_kernel_shape,
    "pool.rank": _pool_rank,
    "pool.dilations": _pool_dilations,
    "pool.ceil_mode": _pool_ceil_mode,
    "maxpool.indices": _maxpool_indices,
    "avgpool.count_include_pad": _avgpool_count_include_pad,
    "reducemean.axes": _reducemean_axes,
    "reducemean.keepdims": _reducemean_keepdims,
    "matmul.rank": _matmul_rank,
    "gemm.alpha_beta": _gemm_alpha_beta,
    "gemm.trans_a": _gemm_trans_a,
    "gemm.trans_b": _gemm_trans_b,
    "batchnorm.rank": _batchnorm_rank,
    "batchnorm.training": _batchnorm_training,
    "layernorm.axis": _layernorm_axis,
    "layernorm.outputs": _layernorm_outputs,
    "layernorm.stash_type": _layernorm_stash_type,
    "layernorm.bias": _layernorm_bias,
    "attention.rank": _attention_rank,
    "attention.mask": _attention_mask,
    "attention.cache": _attention_cache,
    "attention.outputs": _attention_outputs,
    "attention.causal": _attention_causal,
    "attention.scale": _attention_scale,
    "attention.softcap": _attention_softcap,
    "attention.heads": _attention_heads,
    "reshape.runtime_shape": _reshape_runtime_shape,
    "reshape.target": _reshape_target,
    "flatten.axis": _flatten_axis,
    "squeeze.axes": _squeeze_axes,
    "transpose.perm": _transpose_perm,
    "concat.axis": _concat_axis,
    "slice.runtime_bounds": _slice_runtime_bounds,
    "slice.steps": lambda: _slice([0], [4], steps=[2]),
    "slice.axes": lambda: _slice([0], [2], axes=[3]),
    "slice.empty": lambda: _slice([3], [1]),
    "gather.axis": _gather_axis,
    "gather.indices": _gather_indices,
    "gelu.approximate": lambda: convert(
        node("Gelu", ["x"], ["y"], approximate="tanh"), X4
    ),
    "clip.runtime_bound": lambda: _clip(["x", "lo"], {"lo": ((), "f32")}, {}),
    "clip.bounds": lambda: _clip(["x", "lo"], {}, {"lo": np.float32(1.0)}),
    "quantize.block": lambda: _quantize("quantize", block_size=2),
    "quantize.runtime_parameters": lambda: _quantize(
        "quantize", {**Q, "s": ((), "f32")}, {"z": np.int8(0)}
    ),
    "quantize.axis": lambda: _quantize(
        "quantize", constants={"s": np.ones(5, np.float32), "z": np.zeros(5, np.int8)}
    ),
    "quantize.storage_type": lambda: _quantize(
        "quantize",
        {"x": f32(4, 3), "y": ((4, 3), "i32")},
        {"s": np.float32(0.1), "z": np.int32(0)},
    ),
    "dequantize.block": lambda: _quantize("dequantize", block_size=2),
    "dequantize.runtime_parameters": lambda: _quantize(
        "dequantize", {**DQ, "s": ((), "f32")}, {"z": np.int8(0)}
    ),
    "dequantize.axis": lambda: _quantize(
        "dequantize", constants={"s": np.ones(5, np.float32), "z": np.zeros(5, np.int8)}
    ),
    "dequantize.storage_type": lambda: _quantize(
        "dequantize",
        {"x": f32(4, 3), "y": f32(4, 3)},
        {"s": np.float32(0.1)},
        inputs=("x", "s"),
    ),
}

#: A fragment of each refusal's reason, so a case that trips a different
#: check under the same rule id is caught too.
REASONS: dict[str, str] = {
    "graph.checker": "checker",
    "graph.opset": "23",
    "graph.inference": "inference",
    "graph.dynamic_shape": "dynamic",
    "graph.order": "topological",
    "graph.outputs": "not produced",
    "op.unsupported": "no converter",
    "value.element_type": "int64",
    "shape.disagreement": "disagree",
    "attributes.unknown": "colour",
    "window.auto_pad": "SAME_UPPER",
    "conv.kernel_shape": "kernel_shape",
    "gemm.trans_b": "run time",
    "attention.heads": "head",
    "slice.steps": "steps",
    "slice.empty": "selects nothing",
    "gather.indices": "out of range",
    "clip.bounds": "lower 1.0",
    "dequantize.storage_type": "dequantizes f32",
}


def test_every_rule_has_a_case() -> None:
    assert set(CASES) == set(RULES)


def test_the_source_names_only_catalogued_rules() -> None:
    """Every rule id written in the package's source is in the catalogue.

    `ONNXImportError` also refuses an uncatalogued rule when raised, but only
    on a path some test reaches; this reads the source, so a rule on a path
    nothing reaches is still caught.
    """
    named: set[str] = set()
    for source in PACKAGE.glob("*.py"):
        text = source.read_text(encoding="utf-8")
        named |= set(re.findall(r'"((?:[a-z]+)\.[a-z_]+)"', text))
        for suffix in re.findall(r'f"\{prefix\}\.([a-z_]+)"', text):
            named |= {f"quantize.{suffix}", f"dequantize.{suffix}"}
    named = {name for name in named if not name.startswith(("npu.", "ai."))}
    assert named == set(RULES)


def test_an_uncatalogued_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="not in diagnostics.RULES"):
        ONNXImportError("message", "made.up")


@pytest.mark.parametrize("rule", sorted(CASES))
def test_refusal(rule: str) -> None:
    error = CASES[rule]()
    assert error.rule == rule, str(error)
    fragment = REASONS.get(rule)
    if fragment is not None:
        assert fragment in str(error), str(error)


def test_f16_signature_is_accepted_by_the_signature_rule() -> None:
    built = model([node("Tanh", ["x"], ["y"])], [("x", F16, (2,))], [("y", F16, (2,))])
    assert refused(built).rule == "op.unsupported"


def test_frontend_md_lists_every_rule() -> None:
    text = (PACKAGE.parents[1] / "docs" / "FRONTEND.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `([a-z_]+\.[a-z_]+)` \|", text, re.M))
    assert listed == set(RULES)
