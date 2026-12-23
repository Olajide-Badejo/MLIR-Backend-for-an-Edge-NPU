# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""ONNX at the pinned opset to verified `npu` dialect IR.

The driver, ported from v2 at e1a94d3 (ADR 0027). It checks the model, refuses
a graph that is not at the pinned opset, runs shape inference, and walks the
nodes handing each to the converter `op_mapping.py` registered for its op
type. What it returns is what `npu-opt` printed after running the real `npu`
verifiers (`verify.py`), so nothing leaves here unverified.

The order of the first three steps is not interchangeable. `onnx.checker`
runs first because a malformed graph makes everything after it meaningless;
the opset check runs before shape inference because inference resolves an
op's shape rule at the opset the model declares, and inferring at an opset
this project does not implement gives shapes for a semantics the converters
do not have.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import onnx
from onnx import GraphProto, ModelProto, numpy_helper

from .context import ConversionContext
from .diagnostics import graph_error, node_error
from .emitter import FLOAT_TYPES, ModuleWriter
from .op_mapping import CONVERTERS
from .verify import VerifiedModule, verify

# ADR 0026: opset 23, the opset of the P2 census, where ViT's attention is one
# `Attention` node (ADR 0022). A model at any other opset is refused, because
# op semantics move between opsets and a converter written against one
# revision of an op cannot be correct about another.
PINNED_OPSET: Final[int] = 23

_DEFAULT_DOMAINS: Final[frozenset[str]] = frozenset({"", "ai.onnx"})

# ONNX's element types that the dialect has (ADR 0022 and ADR 0024).
_ELEMENT_TYPES: Final[dict[int, str]] = {
    onnx.TensorProto.FLOAT: "f32",
    onnx.TensorProto.FLOAT16: "f16",
    onnx.TensorProto.INT8: "i8",
    onnx.TensorProto.UINT8: "ui8",
    onnx.TensorProto.INT32: "i32",
}

_ONNX_REFUSALS: Final[tuple[type[Exception], ...]] = (
    onnx.checker.ValidationError,
    onnx.shape_inference.InferenceError,
)


def _check_model(model: ModelProto) -> None:
    try:
        onnx.checker.check_model(model, full_check=True)
    except _ONNX_REFUSALS as exc:
        raise graph_error(
            f"onnx.checker refused this model before import: {exc}",
            rule="graph.checker",
        ) from exc


def _check_opset(model: ModelProto) -> None:
    # Local functions first: a function brings its own operator domain, and
    # "has local functions" is the reason a reader can act on.
    if len(model.functions) != 0:
        raise graph_error(
            f"the model has {len(model.functions)} local functions, which this "
            "importer does not inline.",
            rule="graph.functions",
        )
    versions = [e.version for e in model.opset_import if e.domain in _DEFAULT_DOMAINS]
    others = sorted(
        {e.domain for e in model.opset_import if e.domain not in _DEFAULT_DOMAINS}
    )
    if others:
        raise graph_error(
            f"the model imports the operator domains {others}. This project "
            "implements the default ONNX domain only.",
            rule="graph.domain",
        )
    if len(versions) != 1 or versions[0] != PINNED_OPSET:
        raise graph_error(
            f"the model is at opset {versions}, and this project is pinned at "
            f"{PINNED_OPSET} (ADR 0026). Reading one revision of an op's "
            "semantics with a converter written against another is refused.",
            rule="graph.opset",
        )


def _infer_shapes(model: ModelProto) -> ModelProto:
    try:
        return onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True, data_prop=True
        )
    except _ONNX_REFUSALS as exc:
        raise graph_error(
            f"onnx shape inference refused this model: {exc}",
            rule="graph.inference",
        ) from exc


def _static_type(
    name: str, type_proto: onnx.TypeProto, role: str, strict: bool
) -> tuple[tuple[int, ...], str] | None:
    """The static shape and dialect element type of one value info.

    `strict` is True at the graph boundary, where the type is part of the
    function signature and must be a float tensor with a static shape. For an
    intermediate value an unusable type is recorded as unknown, and the
    converter that reads it says what is wrong with it in its own terms.
    """
    tensor = type_proto.tensor_type if type_proto.HasField("tensor_type") else None
    element_type = None if tensor is None else _ELEMENT_TYPES.get(tensor.elem_type)
    if strict and (element_type is None or element_type not in FLOAT_TYPES):
        raise graph_error(
            f"the {role} {name!r} is not an f32 or f16 tensor. The function "
            "signature of an imported model is floating point (ADR 0022).",
            rule="graph.signature",
        )
    if tensor is None or element_type is None:
        return None
    extents: list[int] = []
    for axis, dimension in enumerate(tensor.shape.dim):
        if not dimension.HasField("dim_value"):
            if strict:
                raise graph_error(
                    f"the {role} {name!r} has a dynamic extent on axis {axis}. "
                    "The dialect has static shapes only (ADR 0022).",
                    rule="graph.dynamic_shape",
                )
            return None
        extents.append(int(dimension.dim_value))
    return tuple(extents), element_type


def _collect_types(graph: GraphProto) -> dict[str, tuple[tuple[int, ...], str]]:
    types: dict[str, tuple[tuple[int, ...], str]] = {}
    for initializer in graph.initializer:
        element_type = _ELEMENT_TYPES.get(initializer.data_type)
        if element_type is not None:
            types[initializer.name] = (
                tuple(int(d) for d in initializer.dims),
                element_type,
            )
    initializer_names = {initializer.name for initializer in graph.initializer}
    entries = [
        *(
            (info, "graph input", info.name not in initializer_names)
            for info in graph.input
        ),
        *((info, "graph output", True) for info in graph.output),
        *((info, "intermediate value", False) for info in graph.value_info),
    ]
    for info, role, strict in entries:
        if info.name in types and not strict:
            continue
        found = _static_type(info.name, info.type, role, strict)
        if found is not None:
            types[info.name] = found
    return types


@dataclass(frozen=True)
class ImportedModule(VerifiedModule):
    """A verified module, and the ONNX names of its arguments and results."""

    argument_names: tuple[str, ...] = ()
    result_names: tuple[str, ...] = ()


def import_model(model: ModelProto, *, function_name: str = "main") -> ImportedModule:
    """Import one ONNX model and return the module `npu-opt` verified.

    The model is not mutated: shape inference returns a copy, and the node
    names this importer synthesises are written into that copy only.
    """
    _check_model(model)
    _check_opset(model)
    inferred = _infer_shapes(model)
    graph = inferred.graph
    for index, node in enumerate(graph.node):
        # Every node gets a name, so every diagnostic and every location has
        # one; a synthesised name is deterministic, so two imports agree.
        if not node.name:
            node.name = f"{node.op_type}_{index}"

    initializers: dict[str, np.ndarray] = {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in graph.initializer
    }
    types = _collect_types(graph)
    argument_names = [
        info.name for info in graph.input if info.name not in initializers
    ]
    result_names = [info.name for info in graph.output]
    if not result_names:
        raise graph_error("the graph has no outputs", rule="graph.outputs")

    writer = ModuleWriter(function_name)
    ctx = ConversionContext(writer, types, initializers)
    for name in argument_names:
        shape, element_type = types[name]
        ctx.bind(name, writer.argument(shape, element_type))

    for node in graph.node:
        if node.domain not in _DEFAULT_DOMAINS:
            raise node_error(
                node,
                f"is in the domain {node.domain!r}; only the default ONNX domain "
                "is implemented.",
                rule="graph.domain",
            )
        converter = CONVERTERS.get(node.op_type)
        if converter is None:
            raise node_error(
                node,
                "this op type has no converter. The importer implements the op "
                "types of the suite census (ADR 0022): "
                + ", ".join(sorted(CONVERTERS))
                + ".",
                rule="op.unsupported",
            )
        converter(ctx, node)

    results = []
    for name in result_names:
        if not ctx.is_bound(name) or name in initializers:
            raise graph_error(
                f"the graph output {name!r} is not produced by any node; a "
                "constant output is not something this project compiles.",
                rule="graph.outputs",
            )
        results.append(ctx.value(graph.node[-1], name))
    verified = verify(writer.finish(results))
    return ImportedModule(
        text=verified.text,
        generic=verified.generic,
        argument_names=tuple(argument_names),
        result_names=tuple(result_names),
    )


def import_model_file(
    path: str | os.PathLike[str], *, function_name: str = "main"
) -> ImportedModule:
    """Import an ONNX model from a file."""
    return import_model(onnx.load(str(Path(path))), function_name=function_name)
