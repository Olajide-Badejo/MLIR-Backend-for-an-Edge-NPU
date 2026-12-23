# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The state one graph's conversion carries: names, types and initializers.

Ported from v2 at e1a94d3 (ADR 0027). It holds three maps and no policy:

- which SSA value an ONNX tensor name currently resolves to,
- which static shape and element type ONNX inferred for each name,
- which constant data each initializer holds, as numpy.

The one piece of behaviour is that an initializer becomes an `npu.constant`
the first time something asks for it as a value, and never twice: eagerly
would emit a constant for every initializer whether or not the graph uses it
(the shape and axes initializers become attributes, never values), and twice
would give one weight two SSA values.

**Changed from v2:** element types. v2 was f32 only; here a value carries the
dialect element type ONNX inferred for it (f32, f16, and the quantized storage
types of ADR 0024), and an initializer of a type the dialect has no name for
is refused when something asks for it as a value.
"""

from __future__ import annotations

import numpy as np
from onnx import NodeProto

from .diagnostics import node_error
from .emitter import ModuleWriter, Value, element_type_of


class ConversionContext:
    """Everything a converter needs to look up, and nothing it needs to decide."""

    def __init__(
        self,
        writer: ModuleWriter,
        types: dict[str, tuple[tuple[int, ...], str]],
        initializers: dict[str, np.ndarray],
    ) -> None:
        self.writer = writer
        self._types = types
        self._initializers = initializers
        self._values: dict[str, Value] = {}
        self._materialised: dict[str, Value] = {}

    # -- Names and values ----------------------------------------------------

    def bind(self, name: str, value: Value) -> None:
        """Record that the ONNX tensor `name` is now this SSA value."""
        self._values[name] = value

    def is_bound(self, name: str) -> bool:
        return name in self._values or name in self._materialised

    def value(self, node: NodeProto, name: str) -> Value:
        """The SSA value for an ONNX tensor name, materialising a constant."""
        existing = self._values.get(name) or self._materialised.get(name)
        if existing is not None:
            return existing
        array = self._initializers.get(name)
        if array is None:
            raise node_error(
                node,
                f"input {name!r} is neither a graph input, nor an initializer, "
                "nor the output of an earlier node. A graph whose nodes are not "
                "in topological order is refused rather than reordered.",
                rule="graph.order",
            )
        if element_type_of(array.dtype) is None:
            raise node_error(
                node,
                f"initializer {name!r} has dtype {array.dtype} and is used as a "
                "tensor operand. The dialect's element types are f32, f16, i8, "
                "ui8 and i32 (ADR 0022); an int64 initializer is only ever read "
                "as an attribute (a shape, axes or indices).",
                rule="value.element_type",
            )
        constant = self.writer.constant(array, name)
        self._materialised[name] = constant
        return constant

    # -- Types and constants -------------------------------------------------

    def shape(self, node: NodeProto, name: str) -> tuple[int, ...]:
        return self._type(node, name)[0]

    def element_type(self, node: NodeProto, name: str) -> str:
        return self._type(node, name)[1]

    def _type(self, node: NodeProto, name: str) -> tuple[tuple[int, ...], str]:
        found = self._types.get(name)
        if found is None:
            raise node_error(
                node,
                f"no static shape with a dialect element type was inferred for "
                f"{name!r}. Every tensor of the dialect has a static shape and "
                "one of the types f32, f16, i8, ui8 and i32.",
                rule="value.element_type",
            )
        return found

    def expect_shape(
        self, node: NodeProto, name: str, computed: tuple[int, ...]
    ) -> None:
        """Cross check a shape this importer computed against ONNX's inference.

        Used by the converters that do their own shape arithmetic (reshape,
        slice, the gather and the squeeze). The two are independent
        implementations of the same rule, so a disagreement means one of them
        is wrong, and the useful thing is to say so here.
        """
        inferred = self.shape(node, name)
        if inferred != computed:
            raise node_error(
                node,
                f"this importer computes the shape of {name!r} as "
                f"{list(computed)} and ONNX shape inference says "
                f"{list(inferred)}. Two implementations of the same rule "
                "disagree, so one of them is wrong.",
                rule="shape.disagreement",
            )

    def initializer(self, name: str) -> np.ndarray | None:
        """The constant data behind a name, or None when it is not constant."""
        return self._initializers.get(name)
