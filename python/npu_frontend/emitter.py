# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Writing `npu` dialect IR as MLIR text, in the generic operation form.

ADR 0028 chose textual emission. v2 built its module through the MLIR Python
bindings with unregistered operations; that buys nothing here, because an
unregistered operation is checked by nothing until `npu-opt` parses it, and it
ties the importer to the one LLVM build whose bindings match the interpreter.
So this module writes the text directly, and `verify.py` hands it to `npu-opt`,
whose registered dialect runs the real verifiers. Nothing this module writes is
trusted until that has happened.

**The generic form, with every attribute in the plain attribute dictionary.**
One printer serves every operation, so no operation's custom assembly is
re-implemented here. And an inherent attribute written in the plain dictionary
is moved into the operation's properties by the parser, while a misspelled one
stays behind as a discardable attribute, which `verify.py` refuses. Writing the
properties form `<{...}>` instead would let the parser drop an unknown name
without a trace.

**Weights are hexadecimal dense attributes**, `dense<"0x...">`, the raw little
endian bytes of the array. The bytes go in and come out exactly, with no
decimal round trip, and the cost is small: ADR 0028 has the measurement for the
22 MB ViT-Tiny module.

Every operation carries a `NameLoc` with its ONNX node name (or the initializer
name for a constant), so a verifier diagnostic, and every later stage's, names
the node it is about.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# The element types of the dialect (ADR 0022) and the numpy dtype that holds
# each. The quantized types appear only as constants and as the storage side
# of npu.quantize and npu.dequantize (ADR 0024).
NUMPY_DTYPE: dict[str, np.dtype] = {
    "f32": np.dtype(np.float32),
    "f16": np.dtype(np.float16),
    "i8": np.dtype(np.int8),
    "ui8": np.dtype(np.uint8),
    "i32": np.dtype(np.int32),
}
FLOAT_TYPES: frozenset[str] = frozenset({"f32", "f16"})


@dataclass(frozen=True)
class Value:
    """An SSA value of the module being written: its name and its type."""

    name: str
    shape: tuple[int, ...]
    element_type: str

    @property
    def type(self) -> str:
        return tensor_type(self.shape, self.element_type)


def tensor_type(shape: Sequence[int], element_type: str) -> str:
    """`tensor<1x3x224x224xf32>`, or `tensor<f32>` for rank 0."""
    if element_type not in NUMPY_DTYPE:
        raise ValueError(f"{element_type!r} is not an element type of the dialect")
    dims = "".join(f"{int(extent)}x" for extent in shape)
    return f"tensor<{dims}{element_type}>"


def element_type_of(dtype: np.dtype) -> str | None:
    """The dialect's name for a numpy dtype, or None when it has none."""
    for name, candidate in NUMPY_DTYPE.items():
        if candidate == dtype:
            return name
    return None


def _string_literal(text: str) -> str:
    """An MLIR string literal: quotes, backslashes and non printable bytes escaped.

    MLIR's lexer reads `\\XX` as one byte in hexadecimal, so every byte outside
    printable ASCII is written that way, which keeps a node name with any
    character in it from ending the literal early.
    """
    out = []
    for byte in text.encode("utf-8"):
        character = chr(byte)
        if character in ('"', "\\") or not 0x20 <= byte < 0x7F:
            out.append(f"\\{byte:02X}")
        else:
            out.append(character)
    return '"' + "".join(out) + '"'


def _float_literal(value: float) -> str:
    """A float attribute value that parses back to the same f32.

    `repr` of the double that holds the f32 is the shortest decimal that
    round trips to that double, and the double is exactly the f32, so the
    parser's correctly rounded conversion to f32 recovers it bit for bit.
    """
    single = float(np.float32(value))
    if not np.isfinite(single):
        raise ValueError(f"{value!r} is not a finite f32")
    text = repr(single)
    return text if ("e" in text or "." in text) else text + ".0"


def i64_attr(value: int) -> str:
    return f"{int(value)} : i64"


def f32_attr(value: float) -> str:
    return f"{_float_literal(value)} : f32"


def i64_array(values: Sequence[int]) -> str:
    return (
        "array<i64"
        + "".join(
            (": " if index == 0 else ", ") + str(int(item))
            for index, item in enumerate(values)
        )
        + ">"
    )


def f32_array(values: Sequence[float]) -> str:
    return (
        "array<f32"
        + "".join(
            (": " if index == 0 else ", ") + _float_literal(item)
            for index, item in enumerate(values)
        )
        + ">"
    )


def dense_hex(array: np.ndarray, element_type: str) -> str:
    """`dense<"0x...">` holding the array's bytes exactly, little endian."""
    dtype = NUMPY_DTYPE[element_type]
    # Not np.ascontiguousarray, which returns at least one dimension and so
    # wrote a rank 0 initializer as tensor<1x...> (D-0078).
    contiguous = np.asarray(array, dtype=dtype.newbyteorder("<")).copy(order="C")
    return (
        f'dense<"0x{contiguous.tobytes().hex().upper()}"> : '
        f"{tensor_type(contiguous.shape, element_type)}"
    )


class ModuleWriter:
    """One function, `func.func @<name>`, written operation by operation."""

    def __init__(self, function_name: str = "main") -> None:
        self._function_name = function_name
        self._arguments: list[Value] = []
        self._lines: list[str] = []
        self._counter = 0

    def argument(self, shape: Sequence[int], element_type: str) -> Value:
        value = Value(f"%arg{len(self._arguments)}", tuple(shape), element_type)
        self._arguments.append(value)
        return value

    def _fresh(self, shape: Sequence[int], element_type: str) -> Value:
        value = Value(f"%{self._counter}", tuple(int(e) for e in shape), element_type)
        self._counter += 1
        return value

    def constant(self, array: np.ndarray, name: str) -> Value:
        """An `npu.constant` holding `array` in its own element type."""
        element_type = element_type_of(array.dtype)
        if element_type is None:
            raise ValueError(f"{array.dtype} has no element type in the dialect")
        result = self._fresh(array.shape, element_type)
        self._lines.append(
            f'    {result.name} = "npu.constant"() '
            f"{{value = {dense_hex(array, element_type)}}} : () -> {result.type} "
            f"loc({_string_literal(name)})"
        )
        return result

    def op(
        self,
        mnemonic: str,
        operands: Sequence[Value],
        result_shape: Sequence[int],
        result_type: str,
        name: str,
        attributes: Mapping[str, str] | None = None,
    ) -> Value:
        """One `npu` operation in generic form. Attribute values are MLIR text.

        `mnemonic` is the bare name, `"conv2d"` rather than `"npu.conv2d"`, so
        the dialect prefix lives in one place and the converters read as a
        list of the dialect's own operation names.
        """
        result = self._fresh(result_shape, result_type)
        attribute_text = ""
        if attributes:
            attribute_text = (
                " {"
                + ", ".join(f"{key} = {value}" for key, value in attributes.items())
                + "}"
            )
        operand_names = ", ".join(value.name for value in operands)
        operand_types = ", ".join(value.type for value in operands)
        self._lines.append(
            f'    {result.name} = "npu.{mnemonic}"({operand_names}){attribute_text}'
            f" : ({operand_types}) -> {result.type} loc({_string_literal(name)})"
        )
        return result

    def finish(self, results: Sequence[Value]) -> str:
        """The whole module as text, with `results` returned."""
        arguments = ", ".join(
            f"{value.name}: {value.type}" for value in self._arguments
        )
        result_types = ", ".join(value.type for value in results)
        header = f"func.func @{self._function_name}({arguments}) -> ({result_types}) {{"
        footer = [
            f"    return {', '.join(value.name for value in results)} : "
            f"{result_types}",
            "}",
        ]
        return "\n".join([header, *self._lines, *footer]) + "\n"
