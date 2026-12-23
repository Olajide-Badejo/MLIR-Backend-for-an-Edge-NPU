# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Random ovir modules for the serializer fuzz test (spec Section 7).

``generate(seed)`` writes one module, fixed by the seed. Most modules are
built to be valid: a function whose arguments are random port tensors, a
random chain of ovir ops over them with attributes and result types derived
as the verifiers derive them, and some of the values returned under random
tensor names. A share of the modules is then broken on purpose, in one
place: a result shape or element type, an attribute value, a missing
attribute, a wrong operand, an index operand that is not a constant, a
function argument or result that is not a port, a module that does not
hold exactly one function, an op that is not ovir, or a random edit of the
text. The generator does not try to predict which breakages the verifier
refuses; the fuzz test's criterion holds either way.

``run(case, ...)`` gives the outcome of one module: serialized (npu-translate
exit 0, and OpenVINO's ``read_model`` reads the IR with the ports the
function declares), refused (exit 1 with a diagnostic, and no files
written), or a failure, which names what went wrong: a crash, a hang,
another exit code, an error without a reason, IR that OpenVINO refuses or
reads with other ports.
"""

from __future__ import annotations

import math
import random
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

FLOATS: Final = ("f32", "f16")
PORTS: Final = ("f32", "f16", "i8", "ui8", "i32", "i64")
INTEGER_RANGES: Final = {
    "i8": (-128, 127),
    "ui8": (0, 255),
    "i32": (-(2**31), 2**31 - 1),
    "i64": (-(2**63), 2**63 - 1),
}

#: The ovir ops the generator emits: every op of the dialect.
OPS: Final = (
    "Constant",
    "Convert",
    "Add",
    "Multiply",
    "Subtract",
    "Relu",
    "Sigmoid",
    "HSwish",
    "HSigmoid",
    "Gelu",
    "Clamp",
    "Convolution",
    "GroupConvolution",
    "MaxPool",
    "AvgPool",
    "MatMul",
    "BatchNormInference",
    "MVN",
    "ScaledDotProductAttention",
    "Reshape",
    "Transpose",
    "Concat",
    "Slice",
    "FakeQuantize",
)

#: Breakages of one op.
OP_MUTATIONS: Final = (
    "result_dim",
    "result_rank",
    "result_element_type",
    "attribute_value",
    "attribute_missing",
    "operand",
    "index_values",
    "index_source",
)
#: Breakages of the module around the ops.
MODULE_MUTATIONS: Final = (
    "argument_not_a_port",
    "result_not_a_port",
    "no_function",
    "two_functions",
    "op_beside_the_function",
    "foreign_op",
    "text_edit",
)

# Tensor names, some of them hard to write in XML.
NAMES: Final = (
    "data",
    "prob",
    "x.1",
    "a<b",
    "q&a",
    'say "hi"',
    "it's",
    "t\u00e9",
    "with space",
    "dup",
    "dup",
    "/model/conv/Conv_output_0",
)

# Attribute values for the attribute_value breakage, by attribute kind.
BAD_ARRAYS: Final = (
    "array<i64: 0, 1>",
    "array<i64: 1, 0>",
    "array<i64: -1, 1>",
    "array<i64: 1>",
    "array<i64: 1, 1, 1>",
    "array<i64>",
    "array<i64: 9223372036854775807, 1>",
    "array<i64: 1000, 1000>",
)
BAD_STRINGS: Final = (
    '"same_upper"',
    '"valid"',
    '"ceil"',
    '"pdpd"',
    '"bogus"',
    '""',
    '"TANH"',
    '"outside_sqrt"',
    '"none"',
    '"numpy"',
)
BAD_FLOATS: Final = (
    "-1.0 : f64",
    "0.0 : f64",
    "0x7FF8000000000000 : f64",
    "0x7FF0000000000000 : f64",
    "0xFFF0000000000000 : f64",
    "1.0e+300 : f64",
    "-0.0 : f64",
)
BAD_F32: Final = (
    "-1.0 : f32",
    "0.0 : f32",
    "0x7FC00000 : f32",
    "0x7F800000 : f32",
    "1.0e-45 : f32",
)
BAD_INTEGERS: Final = (
    "0 : i64",
    "1 : i64",
    "-1 : i64",
    "-7 : i64",
    "7 : i64",
    "9223372036854775807 : i64",
    "-9223372036854775808 : i64",
)


@dataclass(frozen=True)
class Value:
    name: str
    shape: tuple[int, ...]
    etype: str
    constant: bool = False

    @property
    def type(self) -> str:
        return tensor_type(self.shape, self.etype)

    @property
    def count(self) -> int:
        return math.prod(self.shape)


def tensor_type(shape: Sequence[int], etype: str) -> str:
    return "tensor<" + "".join(f"{d}x" for d in shape) + etype + ">"


@dataclass
class Case:
    seed: int
    text: str
    #: What was broken on purpose ("<kind>" or "<kind> of <op>"), or None.
    mutation: str | None
    #: The ovir ops in the module, in order.
    ops: list[str]
    #: The function's argument and result types, for the port check.
    arguments: list[Value] = field(default_factory=list)
    results: list[Value] = field(default_factory=list)


class _Rejected(Exception):
    """A builder found nothing to build on; the caller tries another op."""


def broadcast(lhs: Sequence[int], rhs: Sequence[int]) -> tuple[int, ...] | None:
    out: list[int] = []
    for i in range(1, max(len(lhs), len(rhs)) + 1):
        a = lhs[-i] if i <= len(lhs) else 1
        b = rhs[-i] if i <= len(rhs) else 1
        if a != b and a != 1 and b != 1:
            return None
        out.append(b if a == 1 else a)
    return tuple(reversed(out))


def slice_length(n: int, start: int, stop: int, step: int) -> int:
    """One axis of OpenVINO's Slice-8, which is ONNX Slice's (not Python's
    for a negative step with a start before the first element)."""
    if start < 0:
        start += n
    if stop < 0:
        stop += n
    if step > 0:
        start, stop = min(max(start, 0), n), min(max(stop, 0), n)
        return max(0, (stop - start + step - 1) // step)
    start, stop = min(max(start, 0), n - 1), min(max(stop, -1), n - 1)
    return max(0, (start - stop - step - 1) // -step)


def window_extent(
    size: int, kernel: int, stride: int, dilation: int, begin: int, end: int
) -> int:
    return (size + begin + end - (dilation * (kernel - 1) + 1)) // stride + 1


def _float_literal(value: float, etype: str = "f32") -> str:
    """A literal MLIR parses as ``etype``: NaN and infinities as hexadecimal
    bit patterns of that width."""
    if math.isnan(value):
        return "0x7E00" if etype == "f16" else "0x7FC00000"
    if math.isinf(value):
        if etype == "f16":
            return "0x7C00" if value > 0 else "0xFC00"
        return "0x7F800000" if value > 0 else "0xFF800000"
    return f"{value:.6e}"


class _Module:
    def __init__(self, rng: random.Random, mutate_op: int | None, kind: str | None):
        self.rng = rng
        self.mutate_op = mutate_op
        self.kind = kind
        self.mutated: str | None = None
        self.lines: list[str] = []
        self.arguments: list[Value] = []
        self.pool: list[Value] = []
        self.ops: list[str] = []
        self.counter = 0
        self.op_index = -1
        self.mutating = False

    # Values.

    def fresh(self) -> str:
        self.counter += 1
        return f"%v{self.counter}"

    def random_shape(self, rank: int, low: int = 1, high: int = 6) -> tuple[int, ...]:
        dims = [1, 1, 2, 3, 4, 5, 6, 8]
        return tuple(
            self.rng.choice([d for d in dims if low <= d <= high] or [low])
            for _ in range(rank)
        )

    def argument(self, shape: Sequence[int], etype: str) -> Value:
        value = Value(f"%a{len(self.arguments)}", tuple(shape), etype)
        self.arguments.append(value)
        self.pool.append(value)
        return value

    def elements(self, shape: Sequence[int], etype: str) -> str:
        count = math.prod(shape)
        if etype in INTEGER_RANGES:
            low, high = INTEGER_RANGES[etype]
            low, high = max(low, -300), min(high, 300)

            def one() -> str:
                return str(self.rng.randint(low, high))

        else:
            specials = [0.0, 1.0, -1.0, 0.5, 1e-3, -2.5, 65504.0, 6.1e-5, 1e-7]
            if self.rng.random() < 0.05:
                specials += [math.nan, math.inf, -math.inf]

            def one() -> str:
                if self.rng.random() < 0.3:
                    return _float_literal(self.rng.choice(specials), etype)
                return _float_literal(self.rng.uniform(-4, 4), etype)

        if count == 0 or count > 48 or self.rng.random() < 0.3:
            return f"dense<{one()}>"

        def nest(dims: Sequence[int]) -> str:
            if not dims:
                return one()
            return "[" + ", ".join(nest(dims[1:]) for _ in range(dims[0])) + "]"

        return f"dense<{nest(shape)}>"

    def constant(
        self, shape: Sequence[int], etype: str, body: str | None = None
    ) -> Value:
        value = Value(self.fresh(), tuple(shape), etype, constant=True)
        text = body if body is not None else self.elements(shape, etype)
        self.lines.append(
            f"  {value.name} = ovir.Constant {text} : {tensor_type(shape, etype)}"
        )
        self.pool.append(value)
        if "Constant" not in self.ops:
            self.ops.append("Constant")
        return value

    def indices(self, values: Sequence[int]) -> Value:
        """An i64 index operand, a constant unless this op is being broken."""
        values = list(values)
        if self.mutating and self.kind == "index_values":
            self.mutated = "index_values"
            choice = self.rng.randrange(4)
            if choice == 0 and values:
                values[self.rng.randrange(len(values))] = self.rng.choice(
                    [-9, -2, -1, 0, 1, 9, 1000, -(2**63)]
                )
            elif choice == 1:
                values.append(self.rng.choice([0, 1, -1]))
            elif choice == 2 and values:
                values.pop()
            else:
                values = values * 2
        if self.mutating and self.kind == "index_source":
            self.mutated = "index_source"
            return self.argument((len(values),), "i64")
        if not values:
            return self.constant((0,), "i64", "dense<>")
        body = "dense<[" + ", ".join(str(v) for v in values) + "]>"
        return self.constant((len(values),), "i64", body)

    def pick(self, accept: Callable[[Value], bool]) -> Value | None:
        candidates = [v for v in self.pool if accept(v)]
        return self.rng.choice(candidates) if candidates else None

    def float_input(
        self,
        rank_low: int = 0,
        rank_high: int = 4,
        accept: Callable[[Value], bool] = lambda v: True,
        make: Callable[[], tuple[int, ...]] | None = None,
    ) -> Value:
        found = self.pick(
            lambda v: v.etype in FLOATS
            and rank_low <= len(v.shape) <= rank_high
            and v.count > 0
            and accept(v)
        )
        if found is not None and self.rng.random() < 0.8:
            return found
        shape = (
            make() if make else self.random_shape(self.rng.randint(rank_low, rank_high))
        )
        return self.argument(shape, self.rng.choice(FLOATS))

    def operand_like(self, shape: Sequence[int], etype: str) -> Value:
        """A value of this type: an existing one, a constant or an argument."""
        found = self.pick(lambda v: v.shape == tuple(shape) and v.etype == etype)
        roll = self.rng.random()
        if found is not None and roll < 0.4:
            return found
        if roll < 0.8:
            return self.constant(shape, etype)
        return self.argument(shape, etype)

    # Emission.

    def emit(
        self,
        op: str,
        operands: list[Value],
        attributes: dict[str, str],
        shape: Sequence[int],
        etype: str,
    ) -> Value:
        shape = list(shape)
        if self.mutating and self.mutated is None:
            kind = self.kind
            before = (list(shape), etype, dict(attributes), list(operands))
            if kind == "result_dim" and shape:
                axis = self.rng.randrange(len(shape))
                shape[axis] = max(0, shape[axis] + self.rng.choice([-1, 1, 2]))
            elif kind == "result_rank":
                if shape and self.rng.random() < 0.5:
                    shape.pop(self.rng.randrange(len(shape)))
                else:
                    shape.insert(0, 1)
            elif kind == "result_element_type":
                etype = self.rng.choice([t for t in PORTS if t != etype])
            elif kind == "attribute_value" and attributes:
                key = self.rng.choice(sorted(attributes))
                old = attributes[key]
                if old.startswith("array<"):
                    attributes[key] = self.rng.choice(BAD_ARRAYS)
                elif old.startswith('"'):
                    attributes[key] = self.rng.choice(BAD_STRINGS)
                elif old in ("true", "false"):
                    attributes[key] = "true" if old == "false" else "false"
                elif old.endswith(": f64"):
                    attributes[key] = self.rng.choice(BAD_FLOATS)
                elif old.endswith(": f32"):
                    attributes[key] = self.rng.choice(BAD_F32)
                elif old.endswith(": i64"):
                    attributes[key] = self.rng.choice(BAD_INTEGERS)
                else:
                    attributes[key] = self.rng.choice(PORTS)
                kind = f"attribute_value {key}={attributes[key]}"
            elif kind == "attribute_missing" and attributes:
                key = self.rng.choice(sorted(attributes))
                del attributes[key]
                kind = f"attribute_missing {key}"
            elif kind == "operand" and operands:
                index = self.rng.randrange(len(operands))
                others = [v for v in self.pool if v != operands[index]]
                if others:
                    operands[index] = self.rng.choice(others)
            if (list(shape), etype, dict(attributes), list(operands)) != before:
                self.mutated = kind
        result = Value(self.fresh(), tuple(shape), etype)
        attrs = ""
        if attributes:
            attrs = " {" + ", ".join(f"{k} = {v}" for k, v in attributes.items()) + "}"
        names = ", ".join(v.name for v in operands)
        types = ", ".join(v.type for v in operands)
        self.lines.append(
            f"  {result.name} = ovir.{op} {names}{attrs} : ({types}) -> {result.type}"
        )
        self.pool.append(result)
        self.ops.append(op)
        return result

    # The op builders. Each derives its attributes and result type as the
    # verifier does, so that an unbroken module is valid.

    def convert(self) -> Value:
        source = self.pick(lambda v: True) or self.argument(
            self.random_shape(2), self.rng.choice(PORTS)
        )
        destination = self.rng.choice(PORTS)
        return self.emit(
            "Convert",
            [source],
            {"destination_type": destination},
            source.shape,
            destination,
        )

    def binary(self) -> Value:
        op = self.rng.choice(["Add", "Multiply", "Subtract"])
        lhs = self.float_input()
        if self.rng.random() < 0.25:
            rhs = self.operand_like(lhs.shape, lhs.etype)
            attributes = {"auto_broadcast": '"none"'}
            return self.emit(op, [lhs, rhs], attributes, lhs.shape, lhs.etype)
        found = self.pick(
            lambda v: v.etype == lhs.etype
            and broadcast(lhs.shape, v.shape) is not None
            and v is not lhs
        )
        if found is not None and self.rng.random() < 0.5:
            rhs = found
        else:
            rank = self.rng.randint(0, len(lhs.shape))
            tail = lhs.shape[len(lhs.shape) - rank :]
            shape = tuple(d if self.rng.random() < 0.6 else 1 for d in tail)
            if self.rng.random() < 0.2:
                shape = (1,) + shape
            rhs = self.operand_like(shape, lhs.etype)
        if self.rng.random() < 0.5:
            lhs, rhs = rhs, lhs
        result = broadcast(lhs.shape, rhs.shape)
        assert result is not None
        attributes = {"auto_broadcast": '"numpy"'} if self.rng.random() < 0.5 else {}
        return self.emit(op, [lhs, rhs], attributes, result, lhs.etype)

    def unary(self) -> Value:
        x = self.float_input()
        op = self.rng.choice(["Relu", "Sigmoid", "HSwish", "HSigmoid", "Gelu", "Clamp"])
        attributes: dict[str, str] = {}
        if op == "Gelu" and self.rng.random() < 0.7:
            attributes["approximation_mode"] = self.rng.choice(['"ERF"', '"TANH"'])
        if op == "Clamp":
            low = self.rng.choice([0.0, -1.0, -6.0, 0.5, -1e30])
            high = low + self.rng.choice([0.0, 1.0, 6.0, 1e30])
            attributes["min"] = f"{low:.6e} : f64"
            attributes["max"] = f"{high:.6e} : f64"
        return self.emit(op, [x], attributes, x.shape, x.etype)

    def _window(
        self, size: tuple[int, int], dilated: bool
    ) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
        for _ in range(20):
            kernel = [self.rng.randint(1, 4) for _ in range(2)]
            strides = [self.rng.randint(1, 3) for _ in range(2)]
            dilations = [self.rng.randint(1, 2) if dilated else 1 for _ in range(2)]
            begin = [self.rng.randint(0, 3) for _ in range(2)]
            end = [self.rng.randint(0, 3) for _ in range(2)]
            extents = [
                window_extent(
                    size[a], kernel[a], strides[a], dilations[a], begin[a], end[a]
                )
                for a in range(2)
            ]
            if min(extents) >= 1:
                return kernel, strides, dilations, begin, end, extents
        raise _Rejected

    @staticmethod
    def _array(values: Sequence[int]) -> str:
        return "array<i64: " + ", ".join(str(v) for v in values) + ">"

    def _spatial(self) -> tuple[int, ...]:
        return (
            self.rng.choice([1, 2]),
            self.rng.randint(1, 8),
            self.rng.randint(3, 12),
            self.rng.randint(3, 12),
        )

    def convolution(self) -> Value:
        x = self.float_input(4, 4, make=self._spatial)
        group = self.rng.random() < 0.4
        kernel, strides, dilations, begin, end, extents = self._window(
            (x.shape[2], x.shape[3]), dilated=True
        )
        channels = x.shape[1]
        if group:
            groups = self.rng.choice(
                [g for g in range(1, channels + 1) if channels % g == 0]
            )
            per_group = self.rng.randint(1, 3)
            filter_shape: tuple[int, ...] = (
                groups,
                per_group,
                channels // groups,
                *kernel,
            )
            out_channels = groups * per_group
        else:
            out_channels = self.rng.randint(1, 8)
            filter_shape = (out_channels, channels, *kernel)
        weights = self.operand_like(filter_shape, x.etype)
        attributes = {
            "strides": self._array(strides),
            "pads_begin": self._array(begin),
            "pads_end": self._array(end),
            "dilations": self._array(dilations),
        }
        if self.rng.random() < 0.3:
            attributes["auto_pad"] = '"explicit"'
        return self.emit(
            "GroupConvolution" if group else "Convolution",
            [x, weights],
            attributes,
            (x.shape[0], out_channels, *extents),
            x.etype,
        )

    def pooling(self) -> Value:
        x = self.float_input(4, 4, make=self._spatial)
        kernel, strides, _, begin, end, extents = self._window(
            (x.shape[2], x.shape[3]), dilated=False
        )
        attributes = {
            "kernel": self._array(kernel),
            "strides": self._array(strides),
            "pads_begin": self._array(begin),
            "pads_end": self._array(end),
        }
        op = self.rng.choice(["MaxPool", "AvgPool"])
        if op == "AvgPool":
            # OpenVINO refuses exclude_pad with a pad as large as the kernel;
            # mostly keep to that, sometimes not, so the rule is exercised.
            fits = all(kernel[a] > max(begin[a], end[a]) for a in range(2))
            exclude = fits or self.rng.random() < 0.2
            attributes["exclude_pad"] = (
                self.rng.choice(["true", "false"]) if exclude else "false"
            )
        if self.rng.random() < 0.3:
            attributes["rounding_type"] = '"floor"'
        return self.emit(op, [x], attributes, (*x.shape[:2], *extents), x.etype)

    def matmul(self) -> Value:
        lhs = self.float_input(2, 4)
        ta = self.rng.random() < 0.3
        tb = self.rng.random() < 0.3
        logical = list(lhs.shape)
        if ta:
            logical[-1], logical[-2] = logical[-2], logical[-1]
        k = logical[-1]
        n = self.rng.choice([1, 2, 3, 5, 8])
        batch_rank = self.rng.randint(0, len(logical) - 2)
        lhs_batch = logical[:-2]
        batch = tuple(
            d if self.rng.random() < 0.7 else 1
            for d in lhs_batch[len(lhs_batch) - batch_rank :]
        )
        rhs_logical = [*batch, k, n]
        stored = list(rhs_logical)
        if tb:
            stored[-1], stored[-2] = stored[-2], stored[-1]
        rhs = self.operand_like(stored, lhs.etype)
        out_batch = broadcast(lhs_batch, batch)
        assert out_batch is not None
        attributes: dict[str, str] = {}
        if ta or self.rng.random() < 0.3:
            attributes["transpose_a"] = "true" if ta else "false"
        if tb or self.rng.random() < 0.3:
            attributes["transpose_b"] = "true" if tb else "false"
        operands = [lhs, rhs]
        return self.emit(
            "MatMul", operands, attributes, (*out_batch, logical[-2], n), lhs.etype
        )

    def batch_norm(self) -> Value:
        x = self.float_input(2, 4)
        channels = x.shape[1]
        parameters = [self.operand_like((channels,), x.etype) for _ in range(4)]
        epsilon = self.rng.choice([0.0, 1e-5, 1e-3, 0.1])
        return self.emit(
            "BatchNormInference",
            [x, *parameters],
            {"epsilon": f"{epsilon:.6e} : f64"},
            x.shape,
            x.etype,
        )

    def mvn(self) -> Value:
        x = self.float_input(1, 4)
        rank = len(x.shape)
        count = self.rng.randint(1, rank)
        axes = self.rng.sample(range(rank), count)
        axes = [a - rank if self.rng.random() < 0.4 else a for a in axes]
        axes_value = self.indices(axes)
        attributes = {
            "eps": f"{self.rng.choice([1e-9, 1e-6, 1e-5, 0.01]):.6e} : f32",
            "eps_mode": self.rng.choice(['"inside_sqrt"', '"outside_sqrt"']),
            "normalize_variance": self.rng.choice(["true", "false"]),
        }
        return self.emit("MVN", [x, axes_value], attributes, x.shape, x.etype)

    def attention(self) -> Value:
        q = self.float_input(3, 4)
        leading = q.shape[:-2]
        s = self.rng.choice([1, 2, 3, 7])
        ev = self.rng.choice([1, 2, 4, 6])
        k = self.operand_like((*leading, s, q.shape[-1]), q.etype)
        v = self.operand_like((*leading, s, ev), q.etype)
        return self.emit(
            "ScaledDotProductAttention",
            [q, k, v],
            {"causal": self.rng.choice(["true", "false"])},
            (*q.shape[:-1], ev),
            q.etype,
        )

    def _any_input(self, rank_low: int = 1) -> Value:
        found = self.pick(lambda v: len(v.shape) >= rank_low)
        if found is not None and self.rng.random() < 0.8:
            return found
        return self.argument(
            self.random_shape(self.rng.randint(rank_low, 4)), self.rng.choice(PORTS)
        )

    def reshape(self) -> Value:
        x = self._any_input(0)
        count = x.count
        if count == 0:
            raise _Rejected
        factors: list[int] = []
        rest = count
        p = 2
        while rest > 1:
            while rest % p == 0:
                factors.append(p)
                rest //= p
            p += 1
        rank = self.rng.randint(1, 4)
        target = [1] * rank
        for f in factors:
            target[self.rng.randrange(rank)] *= f
        shape = list(target)
        special_zero = self.rng.random() < 0.5
        entries = list(target)
        if special_zero:
            for i in range(min(rank, len(x.shape))):
                if entries[i] == x.shape[i] and self.rng.random() < 0.5:
                    entries[i] = 0
        if self.rng.random() < 0.4:
            entries[self.rng.randrange(rank)] = -1
        return self.emit(
            "Reshape",
            [x, self.indices(entries)],
            {"special_zero": "true" if special_zero else "false"},
            shape,
            x.etype,
        )

    def transpose(self) -> Value:
        x = self._any_input(0)
        rank = len(x.shape)
        if self.rng.random() < 0.2:
            order: list[int] = []
            permuted = tuple(reversed(x.shape))
        else:
            order = list(range(rank))
            self.rng.shuffle(order)
            permuted = tuple(x.shape[a] for a in order)
        return self.emit("Transpose", [x, self.indices(order)], {}, permuted, x.etype)

    def concat(self) -> Value:
        first = self._any_input(1)
        rank = len(first.shape)
        axis = self.rng.randrange(rank)
        inputs = [first]
        for _ in range(self.rng.randint(0, 2)):
            shape = list(first.shape)
            shape[axis] = self.rng.randint(1, 4)
            inputs.append(self.operand_like(shape, first.etype))
        self.rng.shuffle(inputs)
        total = sum(v.shape[axis] for v in inputs)
        shape = list(inputs[0].shape)
        shape[axis] = total
        given = axis - rank if self.rng.random() < 0.3 else axis
        return self.emit(
            "Concat", inputs, {"axis": f"{given} : i64"}, shape, first.etype
        )

    def slice(self) -> Value:
        x = self._any_input(1)
        rank = len(x.shape)
        length = self.rng.randint(1, rank)
        start, stop, step = [], [], []
        shape = list(x.shape)
        for axis in range(length):
            n = x.shape[axis]
            a = self.rng.randint(-n - 2, n + 2)
            b = self.rng.randint(-n - 2, n + 2)
            if self.rng.random() < 0.1:
                b = self.rng.choice([2**63 - 1, -(2**63)])
            c = self.rng.choice([-3, -2, -1, 1, 1, 1, 2, 3])
            start.append(a)
            stop.append(b)
            step.append(c)
            shape[axis] = slice_length(n, a, b, c)
        return self.emit(
            "Slice",
            [x, self.indices(start), self.indices(stop), self.indices(step)],
            {},
            shape,
            x.etype,
        )

    def fake_quantize(self) -> Value:
        x = self.float_input(0, 4)
        limits = []
        for _ in range(4):
            rank = self.rng.randint(0, len(x.shape))
            tail = x.shape[len(x.shape) - rank :]
            shape = tuple(d if self.rng.random() < 0.3 else 1 for d in tail)
            limits.append(self.operand_like(shape, x.etype))
        levels = self.rng.choice([2, 3, 16, 255, 256, 65536])
        attributes = {"levels": f"{levels} : i64"}
        if self.rng.random() < 0.3:
            attributes["auto_broadcast"] = '"numpy"'
        return self.emit("FakeQuantize", [x, *limits], attributes, x.shape, x.etype)

    def build(self, steps: int) -> None:
        builders = [
            self.convert,
            self.binary,
            self.unary,
            self.convolution,
            self.pooling,
            self.matmul,
            self.batch_norm,
            self.mvn,
            self.attention,
            self.reshape,
            self.transpose,
            self.concat,
            self.slice,
            self.fake_quantize,
        ]
        for _ in range(self.rng.randint(1, 3)):
            self.argument(
                self.random_shape(self.rng.randint(0, 4)),
                self.rng.choice(FLOATS * 3 + PORTS),
            )
        for _ in range(steps):
            self.op_index += 1
            self.mutating = self.op_index == self.mutate_op
            for _attempt in range(5):
                saved = (len(self.lines), len(self.pool), len(self.arguments))
                saved_ops = len(self.ops)
                try:
                    self.rng.choice(builders)()
                    break
                except _Rejected:
                    del self.lines[saved[0] :]
                    del self.pool[saved[1] :]
                    del self.arguments[saved[2] :]
                    del self.ops[saved_ops:]
            self.mutating = False


def _result_attributes(rng: random.Random) -> str:
    if rng.random() < 0.4:
        return ""
    name = rng.choice(NAMES)
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f' {{ovir.name = "{escaped}"}}'


def generate(seed: int) -> Case:
    """One module, fixed by ``seed``."""
    rng = random.Random(seed)
    steps = rng.randint(1, 8)
    roll = rng.random()
    op_kind = module_kind = None
    mutate_op = None
    if roll < 0.35:
        op_kind = rng.choice(OP_MUTATIONS)
        mutate_op = rng.randrange(steps)
    elif roll < 0.5:
        module_kind = rng.choice(MODULE_MUTATIONS)
    module = _Module(rng, mutate_op, op_kind)
    module.build(steps)
    mutation = (
        f"{module.mutated} of op {mutate_op}" if module.mutated is not None else None
    )

    # The results: the last value and maybe a few others.
    results = [module.pool[-1]]
    for _ in range(rng.randint(0, 2)):
        results.append(rng.choice(module.pool))
    arguments = list(module.arguments)
    extra_lines: list[str] = []
    before: list[str] = []
    after: list[str] = []
    bad_types = [
        "tensor<?x4xf32>",
        "tensor<*xf32>",
        "tensor<4xbf16>",
        "tensor<4xf64>",
        "tensor<4xi1>",
        "tensor<4xi16>",
        "tensor<4xui32>",
        "memref<4xf32>",
        "f32",
        "index",
    ]
    argument_texts = [f"{a.name}: {a.type}{_result_attributes(rng)}" for a in arguments]
    result_types = [f"{r.type}{_result_attributes(rng)}" for r in results]
    returned = [r.name for r in results]
    returned_types = [r.type for r in results]
    name = rng.choice(["model", "m", '"a<b&c"', "torch_jit"])
    if module_kind == "argument_not_a_port":
        bad = rng.choice(bad_types)
        argument_texts.append(f"%bad: {bad}")
        mutation = f"argument_not_a_port {bad}"
    elif module_kind == "result_not_a_port":
        bad = rng.choice(bad_types)
        argument_texts.append(f"%bad: {bad}")
        result_types.append(bad)
        returned.append("%bad")
        returned_types.append(bad)
        mutation = f"result_not_a_port {bad}"
    elif module_kind == "op_beside_the_function":
        after.append("ovir.Constant dense<1.0> : tensor<f32>")
        mutation = module_kind
    elif module_kind == "foreign_op":
        callee = results[0]
        before.append(
            f"func.func private @external(%x: {callee.type}) -> {callee.type}"
        )
        extra_lines.append(
            f"  %call = func.call @external({callee.name}) : ({callee.type}) "
            f"-> {callee.type}"
        )
        mutation = module_kind
    body = "\n".join(module.lines + extra_lines)
    function = (
        f"func.func @{name}({', '.join(argument_texts)}) -> "
        f"({', '.join(result_types)}) {{\n{body}\n"
        f"  return {', '.join(returned)} : {', '.join(returned_types)}\n}}"
    )
    if module_kind == "no_function":
        functions = ["func.func private @declared(%x: tensor<2xf32>)"]
        mutation = module_kind
    elif module_kind == "two_functions":
        functions = [
            function,
            function.replace(f"func.func @{name}", "func.func @other", 1),
        ]
        mutation = module_kind
    else:
        functions = [function]
    text = "module {\n" + "\n".join(before + functions + after) + "\n}\n"
    if module_kind == "text_edit":
        text, what = _edit(rng, text)
        mutation = f"text_edit {what}"
    if rng.random() < 0.5:
        # The bare form, without the module.
        stripped = "\n".join(before + functions + after) + "\n"
        if module_kind != "text_edit":
            text = stripped
    return Case(
        seed=seed,
        text=text,
        mutation=mutation,
        ops=list(module.ops),
        arguments=arguments if module_kind not in ("argument_not_a_port",) else [],
        results=results,
    )


def _edit(rng: random.Random, text: str) -> tuple[str, str]:
    """A small random edit: a deletion, a duplication or a swapped token."""
    tokens = re.findall(r"\s+|[A-Za-z_][\w.]*|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|.", text)
    if not tokens:
        return text, "none"
    at = rng.randrange(len(tokens))
    kind = rng.randrange(3)
    if kind == 0:
        what = f"delete token {at} {tokens[at]!r}"
        del tokens[at]
    elif kind == 1:
        what = f"duplicate token {at} {tokens[at]!r}"
        tokens.insert(at, tokens[at])
    else:
        other = rng.randrange(len(tokens))
        what = f"swap tokens {at} and {other}"
        tokens[at], tokens[other] = tokens[other], tokens[at]
    return "".join(tokens), what


# ---------------------------------------------------------------------------
# Running one case.
# ---------------------------------------------------------------------------

# A diagnostic as MLIR prints it: `<location>: error: <message>`.
DIAGNOSTIC: Final = re.compile(r"^(?:[^\n]*?): error: (?P<message>\S[^\n]*)$", re.M)
# What a crash or an internal error prints. A refusal prints none of it.
CRASH_MARKERS: Final = (
    "PLEASE submit a bug report",
    "Stack dump",
    "LLVM ERROR",
    "Assertion failed",
    "UNREACHABLE",
    "Exception Code:",
)


@dataclass
class Outcome:
    #: "serialized", "refused" or "failed".
    kind: str
    #: For a refusal, the diagnostic with numbers and types removed; for a
    #: failure, what failed.
    detail: str
    stderr: str = ""


def _category(message: str) -> str:
    """The rule a diagnostic states, with its values removed."""
    message = re.sub(r"tensor<[^>]*>|array<[^>]*>|memref<[^>]*>", "T", message)
    message = re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", "N", message)
    return " ".join(message.split()[:10])


def _element_name(etype: str) -> str:
    return {"ui8": "u8"}.get(etype, etype)


def run(
    case: Case,
    translate: Path,
    work: Path,
    read_model: Callable[[Path, Path], Any],
    timeout: float = 60.0,
) -> Outcome:
    """Serialize ``case`` and read the IR back, or explain the refusal."""
    source = work / "case.mlir"
    xml = work / "case.xml"
    weights = work / "case.bin"
    for path in (xml, weights):
        path.unlink(missing_ok=True)
    source.write_text(case.text, encoding="utf-8")
    try:
        proc = subprocess.run(
            [str(translate), str(source), "--ovir-to-ir", f"--ir-weights={weights}"],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Outcome("failed", f"npu-translate hung for {timeout} s")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    for marker in CRASH_MARKERS:
        if marker in stderr:
            return Outcome("failed", f"crash: {marker}", stderr)
    if proc.returncode == 0:
        xml.write_bytes(proc.stdout)
        if not weights.exists():
            return Outcome("failed", "exit 0 but no weights file", stderr)
        try:
            model = read_model(xml, weights)
        except Exception as error:  # noqa: BLE001 - any refusal is the finding
            first = str(error).strip().splitlines()
            return Outcome(
                "failed",
                "OpenVINO refused the IR: "
                + (first[-1] if first else type(error).__name__),
                str(error),
            )
        problem = _ports(case, model)
        if problem:
            return Outcome("failed", problem, stderr)
        return Outcome("serialized", "", stderr)
    if proc.returncode != 1:
        return Outcome("failed", f"exit {proc.returncode:#x}, not 0 or 1", stderr)
    match = DIAGNOSTIC.search(stderr)
    if not match:
        return Outcome("failed", "exit 1 without a diagnostic", stderr)
    if proc.stdout.strip():
        return Outcome("failed", "exit 1 but XML written", stderr)
    if weights.exists():
        return Outcome("failed", "exit 1 but the weights file written", stderr)
    return Outcome("refused", _category(match.group("message")), stderr)


def _ports(case: Case, model: Any) -> str | None:
    """Whether OpenVINO reads the function's ports, or what differs."""
    inputs = list(model.inputs)
    outputs = list(model.outputs)
    if case.arguments and len(inputs) != len(case.arguments):
        return f"OpenVINO reads {len(inputs)} inputs, the function has {len(case.arguments)}"
    if len(outputs) != len(case.results):
        return f"OpenVINO reads {len(outputs)} outputs, the function has {len(case.results)}"
    pairs = list(zip(inputs, case.arguments, strict=False)) + list(
        zip(outputs, case.results, strict=True)
    )
    for port, value in pairs:
        shape = port.get_partial_shape()
        if not shape.is_static or tuple(shape.to_shape()) != value.shape:
            return f"OpenVINO infers {shape} for {value.name}, the function says {value.type}"
        element = port.get_element_type().get_type_name()
        if element != _element_name(value.etype):
            return (
                f"OpenVINO reads element type {element} for {value.name}, "
                f"the function says {value.etype}"
            )
    return None
