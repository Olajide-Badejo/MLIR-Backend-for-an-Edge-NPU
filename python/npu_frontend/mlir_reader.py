# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Reads the generic form `npu-opt` prints into operations the interpreter runs.

The reference interpreter (ADR 0029) executes the verified module, so it reads
what `npu-opt` printed after verification, not what the importer wrote. v2
parsed that text with the MLIR Python bindings and an unregistered dialect;
3.0.0 does not depend on the bindings (ADR 0028), and the generic form of this
dialect is regular enough to read exactly with a small, strict reader.

**Strict, on purpose.** The reader knows the shapes the printer produces for
this dialect's attributes (`array<i64: ...>`, `array<f32: ...>`, `N : i64`,
`X : f32`, and `dense<...>` elements, which `verify.py` asks to be printed in
hexadecimal) and raises on anything else, naming the line. An attribute it
misread would be an interpreter that executes a different model from the one
that was verified, which is the one outcome a reference cannot have.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .emitter import NUMPY_DTYPE


class ReadError(Exception):
    """The text is not generic `npu` IR in the form `npu-opt` prints."""


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int, ...]
    element_type: str

    @property
    def dtype(self) -> np.dtype:
        return NUMPY_DTYPE[self.element_type]


@dataclass
class Operation:
    result: str
    name: str
    """The mnemonic without the dialect prefix, `conv2d` for `npu.conv2d`."""
    operands: list[str]
    attributes: dict[str, Any]
    result_type: TensorType
    location: str


@dataclass
class Function:
    arguments: list[tuple[str, TensorType]] = field(default_factory=list)
    operations: list[Operation] = field(default_factory=list)
    results: list[str] = field(default_factory=list)


_TENSOR = re.compile(r"^tensor<((?:\d+x)*)(f32|f16|i8|ui8|i32)>$")
_OP = re.compile(
    r'^\s*(%\w+) = "npu\.(\w+)"\(([^)]*)\)\s*(<\{.*\}>)?\s*(\{.*\})?\s*:\s*'
    r"\(([^)]*)\) -> (tensor<[^>]*>) loc\((.*)\)\s*$"
)
_BLOCK = re.compile(r"^\s*\^bb0\((.*)\):\s*$")
_RETURN = re.compile(r'^\s*"func\.return"\(([^)]*)\)')
_LOC_ALIAS = re.compile(r"^(#loc\d*) = loc\((.*)\)\s*$")
_ARGUMENT = re.compile(r"(%arg\d+): (tensor<[^>]*>)")


def parse_type(text: str) -> TensorType:
    match = _TENSOR.match(text.strip())
    if match is None:
        raise ReadError(f"{text!r} is not a static tensor type of the dialect")
    dims = tuple(int(extent) for extent in match.group(1).split("x") if extent)
    return TensorType(dims, match.group(2))


def _split_top_level(text: str) -> list[str]:
    """Splits on commas that are outside <>, (), [] and string literals."""
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(text):
        character = text[index]
        if character == '"':
            # Jump over the literal with str.find: a weight is megabytes of
            # hexadecimal, and walking it a character at a time is slow.
            index = text.find('"', index + 1)
            while index != -1 and text[index - 1] == "\\":
                index = text.find('"', index + 1)
            if index == -1:
                raise ReadError("an unterminated string literal")
        elif character in "<([":
            depth += 1
        elif character in ">)]":
            # `->` inside a type is not a closing bracket.
            if not (character == ">" and index > 0 and text[index - 1] == "-"):
                depth -= 1
        elif character == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
        index += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _float_scalar(text: str, element_type: str) -> float:
    """A float as the printer writes it: decimal, or a hexadecimal bit pattern."""
    if text.startswith("0x"):
        bits = int(text, 16)
        if element_type == "f32":
            return float(struct.unpack("<f", struct.pack("<I", bits))[0])
        if element_type == "f16":
            return float(np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0])
        raise ReadError(f"a hexadecimal float {text!r} of type {element_type}")
    return float(text)


def _dense(value_text: str, tensor: TensorType) -> np.ndarray:
    body = value_text.strip()
    if body.startswith('"0x') and body.endswith('"'):
        raw = bytes.fromhex(body[3:-1])
        dtype = tensor.dtype.newbyteorder("<")
        count = int(np.prod(tensor.shape)) if tensor.shape else 1
        if len(raw) == dtype.itemsize and count != 1:
            # One element's bytes for a larger tensor is MLIR's splat rule.
            return np.full(tensor.shape, np.frombuffer(raw, dtype=dtype)[0])
        if len(raw) != dtype.itemsize * count:
            raise ReadError(
                f"{len(raw)} bytes of data for {tensor}, which needs "
                f"{dtype.itemsize * count}"
            )
        return np.frombuffer(raw, dtype=dtype).reshape(tensor.shape).copy()
    if "[" in body or '"' in body:
        raise ReadError(
            f"an elements attribute printed as a list ({body[:40]!r}); the "
            "reader expects hexadecimal or a splat"
        )
    if tensor.element_type in ("f32", "f16"):
        scalar: float = _float_scalar(body, tensor.element_type)
        return np.full(tensor.shape, scalar, dtype=tensor.dtype)
    return np.full(tensor.shape, int(body), dtype=tensor.dtype)


def parse_attribute(text: str) -> Any:
    """One attribute value: an i64 or f32 array, an i64, an f32, or elements."""
    text = text.strip()
    match = re.fullmatch(r"array<(i64|f32)(?::\s*(.*))?>", text)
    if match:
        items = [
            item.strip() for item in (match.group(2) or "").split(",") if item.strip()
        ]
        if match.group(1) == "i64":
            return [int(item) for item in items]
        return [_float_scalar(item, "f32") for item in items]
    match = re.fullmatch(r"(-?\d+) : i64", text)
    if match:
        return int(match.group(1))
    match = re.fullmatch(r"(\S+) : f32", text)
    if match:
        return _float_scalar(match.group(1), "f32")
    match = re.fullmatch(r"dense<(.*)> : (tensor<[^>]*>)", text, re.DOTALL)
    if match:
        tensor = parse_type(match.group(2))
        return _dense(match.group(1), tensor)
    raise ReadError(f"an attribute the reader does not know: {text[:80]!r}")


def _properties(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    attributes: dict[str, Any] = {}
    for part in _split_top_level(text[2:-2]):
        key, _, value = part.partition(" = ")
        attributes[key.strip()] = parse_attribute(value)
    return attributes


def read_function(generic: str) -> Function:
    """The single function of a generic form module, as operations."""
    function = Function()
    aliases: dict[str, str] = {}
    for line in generic.splitlines():
        alias = _LOC_ALIAS.match(line)
        if alias:
            aliases[alias.group(1)] = alias.group(2)
    saw_block = False
    for number, line in enumerate(generic.splitlines(), start=1):
        if '"npu.' in line:
            match = _OP.match(line)
            if match is None:
                raise ReadError(
                    f"line {number} is not a generic npu op: {line[:120]!r}"
                )
            if match.group(5):
                raise ReadError(
                    f"line {number} carries discardable attributes {match.group(5)!r}"
                )
            location = match.group(8)
            location = aliases.get(location, location)
            if location.startswith('"') and location.endswith('"'):
                location = location[1:-1]
            function.operations.append(
                Operation(
                    result=match.group(1),
                    name=match.group(2),
                    operands=[
                        o.strip() for o in match.group(3).split(",") if o.strip()
                    ],
                    attributes=_properties(match.group(4)),
                    result_type=parse_type(match.group(7)),
                    location=location,
                )
            )
            continue
        block = _BLOCK.match(line)
        if block:
            if saw_block:
                raise ReadError("more than one block: the module is not one function")
            saw_block = True
            function.arguments = [
                (name, parse_type(type_text))
                for name, type_text in _ARGUMENT.findall(block.group(1))
            ]
            continue
        returned = _RETURN.match(line)
        if returned:
            function.results = [
                o.strip() for o in returned.group(1).split(",") if o.strip()
            ]
    if not function.results:
        raise ReadError("the module has no func.return")
    return function
