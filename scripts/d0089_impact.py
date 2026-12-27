# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Does the legacy branch of Intel's SplitFakeQuant touch a reported result? (D-0089)

    python scripts/d0089_impact.py --work C:/dev/n0/work/d0089-impact \\
        --nncf C:/dev/n0/work/d0089-impact/nncf

The upstream trace of 2026-12-27 found that Intel's NPU compiler (public
npu_compiler 2504676) replaces a weight FakeQuantize with its unquantized
constant when the constant is stored as a float and the limits are not one
value ("Legacy model", ``split_fake_quant.cpp`` lines 431 to 457). The pass
gives the constant a location ending in ``const_no_rescale`` (input and
output ranges equal) or ``const_rescaled`` (one common ratio). This study
asks which results this project reports went through that branch, in three
groups:

- ``nncf_resnet18``: NNCF's ``resnet18``, the IR behind README's NNCF top-1
  and device time (``experiments/p7/nncf/resnet18-PLUGIN.json``);
- ``project_int8``: every IR of this project's own behind a committed INT8
  result: P7 and P8 accuracy (ImageNetV2 and the selection split), P7 and
  P8 latency, P7 throughput and the P8 levels records, each rebuilt with
  ``build_ir`` and matched to the shas the records hold;
- ``nncf_reduced_limits``: NNCF's ``mobilenet_v2``, ``mobilenet_v3_small``
  and ``efficientnet_b0`` with the depthwise weight limits reduced to one
  per output channel (``nncf_attribution.weights_per_channel``, the D-0089
  probe), with the same three models as NNCF built them as the control
  (``nncf_as_built``).

Beside them, not part of the prediction, ``minimal_graphs``: four of the
minimal graphs of ``nncf_attribution.repro`` whose results D-0089 quoted,
built the same way.

For each IR, compile only and with the NPU hidden:

1. **OpenVINO's view** (``read_model``, no device): every FakeQuantize,
   whether its data input is a constant (``nncf_ptq.is_weight_quantizer``)
   and how that constant is stored, and what each contraction's weights
   come from.
2. **The self-built compiler** (N0's ``vpux-translate --import-IE`` and
   ``vpux-opt``, the route of N1 and of the upstream trace): the module
   before and after ``split-fake-quant`` and after
   ``convert-IE-to-VPU-NCE``, printed with locations and elided constants.
   Every weight FakeQuantize before the pass is followed by its name to
   what the pass made of it; every DPU contraction's weight element type
   is read after the conversion. A second, clean run exports the ELF.
3. **The installed compiler**, where the reported blob came from PLUGIN:
   the blob is compiled again offline (``npu_quant.device.compile_ir``)
   and compared with the sha the record holds. The self-built compiler DLL
   compiles it too, under the installed plugin (N0's copy of the package
   with only the DLL replaced, ``n0_reproduce.run_child``), and its blob
   is compared with the installed one byte for byte (N1's rule: equal
   apart from ``info.compiler.hash``). The ELF of the text route is
   compared as well, where ``--export-ELF`` reads its module back. The
   DRIVER compiler is inside the NPU driver and cannot run with the NPU
   hidden; for results reported with DRIVER only the IR and the self-built
   compiler's view are shown.

Writes ``experiments/p7/nncf/d0089-impact.json``. IR, dumps and blobs stay
in ``--work``; none is committed. Nothing runs on the NPU.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

SCHEMA: Final[str] = "npu-d0089-impact/1"
PREDICTION_ID: Final[str] = "d0089-impact"
OUT: Final[Path] = REPO / "experiments" / "p7" / "nncf" / "d0089-impact.json"
NNCF_REPORTS: Final[Path] = REPO / "experiments" / "p7" / "nncf"

N0_BIN: Final[Path] = Path(
    os.environ.get("N0_BIN", "C:/dev/n0/src/openvino/bin/intel64/Release")
)
TBB_BIN: Final[Path] = Path(
    os.environ.get("N0_TBB_BIN", "C:/dev/n0/src/openvino/temp/Windows_AMD64/tbb/bin")
)
NO_DRIVER: Final[str] = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
PLATFORM: Final[str] = "NPU5010"
COMPILER_COMMIT: Final[str] = "2504676f126743605ce9551f23d108775e32e262"
HASH_SECTION: Final[str] = "info.compiler.hash"
ELF_OPTIONS: Final[str] = (
    "workload-management-mode=FWLM_V1_PAGES "
    "workload-management-barrier-programming-mode=ALL_BARRIER_DMAS_SCHEDULED"
)
SPLIT: Final[str] = "split-fake-quant"
TO_NCE: Final[str] = "convert-IE-to-VPU-NCE"
TOOL_TIMEOUT_S: Final[int] = 1800

#: The locations SplitFakeQuant (npu_compiler 2504676,
#: ``src/vpux_compiler/src/dialect/IE/transforms/passes/split_fake_quant.cpp``)
#: gives what it makes of a FakeQuantize on a constant: the legacy branch
#: (lines 457 and 464), a constant dequantized into float (563), a
#: quantized constant and its dequantize (610, 704).
LEGACY_SUFFIXES: Final[tuple[str, ...]] = ("const_no_rescale", "const_rescaled")
OUTCOME_OF_SUFFIX: Final[dict[str, str]] = {
    "const_no_rescale": "legacy_dropped",
    "const_rescaled": "legacy_rescaled",
    "const_dequantized": "folded_dequantized_float",
    "const_quantized": "quantized_constant",
}
#: Intel's DPU contraction ops in the VPU dialect, and the weights operand.
NCE_CONTRACTIONS: Final[tuple[str, ...]] = (
    "VPU.NCE.Convolution",
    "VPU.NCE.DepthConvolution",
    "VPU.NCE.CompressConvolution",
    "VPU.NCE.MatMul",
)
OV_CONTRACTIONS: Final[tuple[str, ...]] = ("Convolution", "GroupConvolution", "MatMul")
#: Ops between a weight constant and its contraction or quantizer.
OV_WEIGHT_PATH: Final[tuple[str, ...]] = (
    "Convert",
    "Reshape",
    "Unsqueeze",
    "Squeeze",
    "Transpose",
    "Multiply",
    "Subtract",
)
#: Of those, the ops whose second input is a shape or an order, not data.
OV_DATA_ONLY: Final[tuple[str, ...]] = (
    "Convert",
    "Reshape",
    "Unsqueeze",
    "Squeeze",
    "Transpose",
)
FLOAT_ELEMENTS: Final[tuple[str, ...]] = ("f16", "f32", "f64", "bf16")

#: The committed records whose numbers are reported, by kind.
ACCURACY_DIRS: Final[tuple[str, ...]] = (
    "experiments/p7/accuracy/imagenetv2",
    "experiments/p7/accuracy/selection",
    "experiments/p8/accuracy/imagenetv2",
    "experiments/p8/accuracy/selection",
)
BENCH_DIRS: Final[tuple[str, ...]] = (
    "experiments/p7/latency",
    "experiments/p7/throughput",
    "experiments/p8/latency",
)
LEVELS_DIR: Final[str] = "experiments/p8/levels"

NNCF_DEPTHWISE: Final[tuple[str, ...]] = (
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
)
#: The attribution probe's variants (experiments/p7/nncf/attribution.json).
ATTRIBUTION_VARIANT: Final[dict[str, str]] = {
    "reduced": "depthwise_weight_limits_per_output_channel",
    "as_built": "as_nncf_built_it",
}


# =============================================================================
# Pure helpers: the dump parser (no tools; pytest runs them on CI).
# =============================================================================


_HEADER = re.compile(
    r"^// -----// IR Dump (Before|After) (\S+) \(([^)]+)\).*//----- //\s*$", re.M
)
_LOC_DEF = re.compile(r"^(#loc\d*) = loc\((.*)\)\s*$", re.M)
_ALIAS_DEF = re.compile(r"^(![\w.]+) = (.+?)\s*$", re.M)
_OP_LINE = re.compile(
    r"^\s*(?P<results>%[^=]*?) = (?P<op>[A-Za-z_][\w.]*)(?P<rest>.*)$"
)
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
_FUSED_NAME = re.compile(r'name = "((?:[^"\\]|\\.)*)"')
_LOC_REF = re.compile(r"#loc\d*\b")


@dataclass(frozen=True)
class Dump:
    """One module printed by ``--mlir-print-ir-before`` or ``-after``."""

    when: str
    pass_name: str
    pass_argument: str
    text: str


def split_dumps(text: str) -> list[Dump]:
    """The modules of a vpux-opt stderr, in order."""
    marks = list(_HEADER.finditer(text))
    out = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        out.append(
            Dump(mark.group(1), mark.group(2), mark.group(3), text[mark.end() : end])
        )
    return out


def find_dump(dumps: list[Dump], when: str, argument: str, last: bool = False) -> Dump:
    hits = [d for d in dumps if d.when == when and d.pass_argument == argument]
    if not hits:
        raise ValueError(f"no dump {when} {argument}")
    return hits[-1] if last else hits[0]


def bracketed(text: str, start: int, opening: str = "<", closing: str = ">") -> int:
    """The index just past the bracket that closes the one at ``start``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == opening:
            depth += 1
        elif text[index] == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError(f"unbalanced {opening}{closing} at {start}")


def tensor_types(text: str) -> list[str]:
    """Every ``tensor<...>`` in ``text``, in order, nesting respected."""
    out = []
    at = text.find("tensor<")
    while at >= 0:
        end = bracketed(text, at + len("tensor"))
        out.append(text[at:end])
        at = text.find("tensor<", end)
    return out


def element_type(tensor: str) -> str:
    """The element type of ``tensor<AxBx...xT, {encoding}>``."""
    inner = tensor[len("tensor<") : -1]
    depth = 0
    for index, char in enumerate(inner):
        if char in "<{[(":
            depth += 1
        elif char in ">}])":
            depth -= 1
        elif char == "," and depth == 0:
            inner = inner[:index]
            break
    match = re.match(r"(?:(?:\d+|\?)x)*(.+)$", inner.strip())
    return match.group(1) if match else inner.strip()


def shape_of(tensor: str) -> list[int]:
    inner = tensor[len("tensor<") : -1]
    return [int(d) for d in re.findall(r"(\d+)x", inner.split(",")[0])]


def is_float_element(element: str) -> bool:
    return element in FLOAT_ELEMENTS


def is_integer_element(element: str) -> bool:
    return re.fullmatch(r"[su]?i\d+|u\d+", element) is not None


def quantized_storage(element: str, aliases: dict[str, str]) -> str | None:
    """The storage type of a quantized element type (``i8``, ``u8``), or None."""
    resolved = aliases.get(element, element)
    match = re.match(r"!quant\.(?:uniform|quantile)<(\w+)", resolved)
    return match.group(1) if match else None


def operands(rest: str) -> list[str]:
    """The SSA operands of an op whose custom form starts with ``(%a, %b)``."""
    start = rest.find("(")
    if start < 0:
        return []
    end = bracketed(rest, start, "(", ")")
    return re.findall(r"%[\w#:]+", rest[start:end])


def split_loc(line: str) -> tuple[str, str]:
    """The line without its trailing ``loc(...)``, and that location."""
    at = line.rfind(" loc(")
    if at < 0 or not line.rstrip().endswith(")"):
        return line, ""
    return line[:at], line[at + len(" loc(") : line.rstrip().rfind(")")]


@dataclass
class Locations:
    """The location aliases of a printed module, resolved."""

    table: dict[str, str]
    _cache: dict[str, tuple[frozenset[str], tuple[str, ...]]] = field(
        default_factory=dict
    )

    @classmethod
    def of(cls, text: str) -> Locations:
        return cls({m.group(1): m.group(2) for m in _LOC_DEF.finditer(text)})

    def resolve(self, expression: str) -> tuple[frozenset[str], tuple[str, ...]]:
        """The string leaves and the fused names (outermost first) of a
        location expression, through its aliases."""
        leaves = set(_STRING.findall(_FUSED_NAME.sub("", expression)))
        names = list(_FUSED_NAME.findall(expression))
        for ref in _LOC_REF.findall(expression):
            if ref not in self.table:
                continue
            if ref not in self._cache:
                self._cache[ref] = (frozenset(), ())
                self._cache[ref] = self.resolve(self.table[ref])
            sub_leaves, sub_names = self._cache[ref]
            leaves |= sub_leaves
            names.extend(sub_names)
        return frozenset(leaves), tuple(names)


@dataclass(frozen=True)
class Op:
    results: str
    name: str
    rest: str
    leaves: frozenset[str]
    loc_names: tuple[str, ...]

    @property
    def layer(self) -> str | None:
        return self.loc_names[0] if self.loc_names else None


@dataclass
class Module:
    """The ops of one printed module that this study reads."""

    ops: list[Op]
    defs: dict[str, Op]
    aliases: dict[str, str]

    @classmethod
    def parse(cls, text: str, wanted: Iterable[str] | None = None) -> Module:
        locations = Locations.of(text)
        aliases = {m.group(1): m.group(2) for m in _ALIAS_DEF.finditer(text)}
        keep = set(wanted) if wanted is not None else None
        ops, defs = [], {}
        for line in text.splitlines():
            if " = " not in line or not line.lstrip().startswith("%"):
                continue
            body, loc = split_loc(line)
            match = _OP_LINE.match(body)
            if match is None:
                continue
            if keep is not None and match.group("op") not in keep:
                continue
            leaves, names = locations.resolve(loc)
            op = Op(
                match.group("results"),
                match.group("op"),
                match.group("rest"),
                leaves,
                names,
            )
            ops.append(op)
            for result in re.findall(r"%[\w#]+", op.results):
                defs[result] = op
        return cls(ops, defs, aliases)

    def by_name(self, name: str) -> list[Op]:
        return [op for op in self.ops if op.name == name]


def _declare_split(rest: str) -> tuple[str, str] | None:
    """A ``const.Declare``'s declared type and the text after it (its
    content); the type's encoding may itself hold `` = ``."""
    at = rest.find("tensor<")
    if at < 0:
        return None
    end = bracketed(rest, at + len("tensor"))
    return rest[at:end], rest[end:]


def declared_type(op: Op) -> str | None:
    """A ``const.Declare``'s declared type, or another op's (last) result type."""
    if op.name == "const.Declare":
        split = _declare_split(op.rest)
        return split[0] if split else None
    arrow = op.rest.rfind("->")
    types = tensor_types(op.rest[arrow:] if arrow >= 0 else op.rest)
    return types[-1] if types else None


def base_type(op: Op) -> str | None:
    """A ``const.Declare``'s stored type: the type after its content."""
    split = _declare_split(op.rest) if op.name == "const.Declare" else None
    if split is None:
        return None
    content = split[1]
    at = content.find(" : tensor<")
    if at < 0:
        return None
    types = tensor_types(content[at:])
    return types[0] if types else None


def fake_quantizes(module: Module) -> list[dict[str, Any]]:
    """Every IE.FakeQuantize: its name, whether its data input is a constant,
    how that constant is stored and the shape of its limits."""
    rows = []
    for op in module.by_name("IE.FakeQuantize"):
        args = operands(op.rest)
        source = module.defs.get(args[0]) if args else None
        stored = base_type(source) if source is not None else None
        low = module.defs.get(args[1]) if len(args) > 1 else None
        low_type = declared_type(low) if low is not None else None
        stored_element = element_type(stored) if stored else None
        rows.append(
            {
                "name": op.layer,
                "on_constant": source is not None and source.name == "const.Declare",
                "stored_element": stored_element,
                "on_float_constant": source is not None
                and source.name == "const.Declare"
                and stored_element is not None
                and is_float_element(stored_element),
                "limits_shape": shape_of(low_type) if low_type else None,
            }
        )
    return rows


def outcome_of(name: str, after: Module) -> str:
    """What ``split-fake-quant`` made of the weight FakeQuantize ``name``."""
    kept = [op for op in after.by_name("IE.FakeQuantize") if op.layer == name]
    if kept:
        return "kept_fakequantize"
    found = set()
    for op in after.ops:
        if name not in op.loc_names:
            continue
        for suffix, outcome in OUTCOME_OF_SUFFIX.items():
            if suffix in op.leaves:
                found.add(outcome)
    if not found:
        return "not_found"
    for outcome in ("legacy_dropped", "legacy_rescaled", "folded_dequantized_float"):
        if outcome in found:
            return outcome
    return sorted(found)[0]


def legacy_constants(after: Module) -> list[str]:
    """The FakeQuantize names whose replacement constant carries a legacy
    branch location, one per constant."""
    return [
        op.layer or "?"
        for op in after.by_name("const.Declare")
        if any(suffix in op.leaves for suffix in LEGACY_SUFFIXES)
    ]


def dpu_weights(module: Module) -> list[dict[str, Any]]:
    """Every DPU contraction after ``convert-IE-to-VPU-NCE``: its layer, op
    and weight element type, quantized or not."""
    rows = []
    for op in module.ops:
        if op.name not in NCE_CONTRACTIONS:
            continue
        args = operands(op.rest)
        weights = module.defs.get(args[1]) if len(args) > 1 else None
        wtype = declared_type(weights) if weights is not None else None
        element = element_type(wtype) if wtype else None
        rows.append(
            {
                "layer": op.layer,
                "op": op.name,
                "weights_from": weights.name if weights is not None else None,
                "weight_element": element,
                "quantized_storage": (
                    quantized_storage(element, module.aliases) if element else None
                ),
            }
        )
    return rows


def compiler_view(dump_text: str, import_text: str | None = None) -> dict[str, Any]:
    """The study's reading of one vpux-opt dump (and the imported module)."""
    dumps = split_dumps(dump_text)
    wanted = ("IE.FakeQuantize", "const.Declare", "IE.Quantize", "IE.Dequantize")
    before = Module.parse(find_dump(dumps, "Before", SPLIT).text, wanted)
    after = Module.parse(find_dump(dumps, "After", SPLIT, last=True).text, wanted)
    nce = Module.parse(find_dump(dumps, "After", TO_NCE, last=True).text)
    fq_before = fake_quantizes(before)
    weight_fq = [row for row in fq_before if row["on_constant"]]
    outcomes: Counter[str] = Counter()
    fired: list[str] = []
    detail = []
    for row in weight_fq:
        outcome = outcome_of(row["name"], after)
        outcomes[outcome] += 1
        if outcome.startswith("legacy"):
            fired.append(row["name"])
        detail.append({**row, "outcome": outcome})
    dpu = dpu_weights(nce)
    view: dict[str, Any] = {
        "dumps": [f"{d.when} {d.pass_argument}" for d in dumps],
        "before_split": {
            "fake_quantize": len(fq_before),
            "on_constant": len(weight_fq),
            "on_float_constant": sum(r["on_float_constant"] for r in weight_fq),
            "on_integer_constant": sum(
                1
                for r in weight_fq
                if r["stored_element"] and is_integer_element(r["stored_element"])
            ),
            "stored_elements": dict(
                Counter(str(r["stored_element"]) for r in weight_fq)
            ),
        },
        "after_split": {
            "fake_quantize": len(after.by_name("IE.FakeQuantize")),
            "fake_quantize_on_constant": sum(
                r["on_constant"] for r in fake_quantizes(after)
            ),
            "quantize": len(after.by_name("IE.Quantize")),
            "dequantize": len(after.by_name("IE.Dequantize")),
            "legacy_constants": len(legacy_constants(after)),
        },
        "weight_fq_outcomes": dict(outcomes),
        "legacy_branch_fired_names": fired,
        "weight_fq": detail,
        "dpu": {
            "contractions": len(dpu),
            "quantized_weights": sum(1 for r in dpu if r["quantized_storage"]),
            "float_weights": sum(
                1
                for r in dpu
                if r["weight_element"] and is_float_element(r["weight_element"])
            ),
            "storage": dict(Counter(str(r["quantized_storage"]) for r in dpu)),
            "by_op": dict(Counter(r["op"] for r in dpu)),
            "rows": dpu,
        },
    }
    if import_text is not None:
        imported = fake_quantizes(Module.parse(import_text, wanted))
        view["at_import"] = {
            "fake_quantize": len(imported),
            "on_constant": sum(r["on_constant"] for r in imported),
            "on_float_constant": sum(r["on_float_constant"] for r in imported),
        }
    return view


# =============================================================================
# Pure helpers: OpenVINO's view of an IR (an ov.Model; no device).
# =============================================================================


def _type_name(node: Any) -> str:
    return str(node.get_type_name())


def constant_sources(node: Any) -> tuple[list[Any], list[Any], bool]:
    """The constants and FakeQuantize ops behind ``node`` through the ops of
    `OV_WEIGHT_PATH`, and whether anything else (an activation) is."""
    constants: list[Any] = []
    quantizers: list[Any] = []
    activation = False
    stack, seen = [node], set()
    while stack:
        current = stack.pop()
        key = id(current)
        if key in seen:
            continue
        seen.add(key)
        kind = _type_name(current)
        if kind == "Constant":
            constants.append(current)
        elif kind == "FakeQuantize":
            quantizers.append(current)
            stack.append(current.input_value(0).get_node())
        elif kind in OV_DATA_ONLY:
            # The shape or order input may be a subgraph (NNCF's Reshape
            # takes ShapeOf, VariadicSplit, Concat): only the data counts.
            stack.append(current.input_value(0).get_node())
        elif kind in OV_WEIGHT_PATH:
            stack.extend(v.get_node() for v in current.input_values())
        else:
            activation = True
    return constants, quantizers, activation


def element_name(node: Any) -> str:
    return str(node.get_output_element_type(0).get_type_name())


def weight_class(contraction: Any) -> str:
    """Where a contraction's second input comes from: ``fq_on_float_constant``,
    ``fq_on_integer_constant``, ``integer_constant`` (an i8/u8 constant
    converted and scaled), ``float_constant`` or ``activation``."""
    constants, quantizers, activation = constant_sources(
        contraction.input_value(1).get_node()
    )
    if activation and not constants:
        return "activation"
    if quantizers:
        data, _, _ = constant_sources(quantizers[0].input_value(0).get_node())
        stored = {element_name(c) for c in data}
        return (
            "fq_on_integer_constant"
            if stored and all(not is_float_element(s) for s in stored)
            else "fq_on_float_constant"
        )
    stored = {element_name(c) for c in constants}
    if any(s in ("i8", "u8", "i4", "u4") for s in stored):
        return "integer_constant"
    return "activation" if activation else "float_constant"


def ov_view(model: Any) -> dict[str, Any]:
    """Every FakeQuantize and contraction of an OpenVINO model."""
    import numpy as np

    weight_fq = []
    activation_fq = 0
    for op in model.get_ordered_ops():
        if _type_name(op) != "FakeQuantize":
            continue
        data, _, activation = constant_sources(op.input_value(0).get_node())
        if activation or not data:
            activation_fq += 1
            continue
        limits = [op.input_value(i).get_node() for i in range(1, 5)]
        values = [
            np.asarray(n.get_data()) if _type_name(n) == "Constant" else None
            for n in limits
        ]
        present = [v for v in values if v is not None]
        equal = (
            len(present) == 4
            and np.array_equal(present[0], present[2])
            and np.array_equal(present[1], present[3])
        )
        weight_fq.append(
            {
                "name": op.get_friendly_name(),
                "stored_element": sorted({element_name(c) for c in data}),
                "on_float_constant": all(
                    is_float_element(element_name(c)) for c in data
                ),
                "limits_shape": (
                    list(values[0].shape) if values[0] is not None else None
                ),
                "limits_one_value": bool(
                    all(v is not None and np.unique(v).size == 1 for v in values)
                ),
                "input_and_output_ranges_equal": bool(equal),
                "levels": int(op.get_levels()),
            }
        )
    contractions = {}
    for op in model.get_ordered_ops():
        if _type_name(op) in OV_CONTRACTIONS:
            contractions[op.get_friendly_name()] = {
                "type": _type_name(op),
                "weights": weight_class(op),
            }
    classes = Counter(c["weights"] for c in contractions.values())
    return {
        "fake_quantize": activation_fq + len(weight_fq),
        "activation_fake_quantize": activation_fq,
        "weight_fake_quantize": len(weight_fq),
        "weight_fq_on_float_constant": sum(r["on_float_constant"] for r in weight_fq),
        "weight_fq_on_float_constant_not_one_value": sum(
            r["on_float_constant"] and not r["limits_one_value"] for r in weight_fq
        ),
        "contractions": len(contractions),
        "contraction_weights": dict(classes),
        "weight_fq": weight_fq,
        "contraction_rows": contractions,
    }


QUANTIZED_WEIGHT_CLASSES: Final[tuple[str, ...]] = (
    "integer_constant",
    "fq_on_integer_constant",
    "fq_on_float_constant",
)


def dpu_check(ov: dict[str, Any], view: dict[str, Any]) -> dict[str, Any]:
    """Each contraction OpenVINO's IR quantizes, against the DPU ops of the
    same layer: quantized weights, float weights, or no DPU op found."""
    rows = view["dpu"]["rows"]
    by_layer: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_layer.setdefault(str(row["layer"]), []).append(row)
    quantized = [
        name
        for name, c in ov["contraction_rows"].items()
        if c["weights"] in QUANTIZED_WEIGHT_CLASSES
    ]
    with_quantized, with_float, not_found = [], [], []
    for name in quantized:
        hits = by_layer.get(name, [])
        if not hits:
            not_found.append(name)
        elif all(h["quantized_storage"] for h in hits):
            with_quantized.append(name)
        else:
            with_float.append(name)
    names = set(ov["contraction_rows"])
    other_quantized = [
        str(r["layer"])
        for r in rows
        if r["quantized_storage"] and r["layer"] not in names
    ]
    other_float = [
        str(r["layer"])
        for r in rows
        if not r["quantized_storage"] and r["layer"] not in names
    ]
    return {
        "quantized_in_ir": len(quantized),
        "reach_dpu_quantized": len(with_quantized),
        "reach_dpu_with_float_weights": with_float,
        "no_dpu_op_of_that_name": not_found,
        # A layer the compiler renamed (a fused Multiply's name, say): the
        # quantized DPU ops of no contraction's name, which must cover the
        # names not found.
        "quantized_dpu_ops_of_other_names": other_quantized,
        "not_found_covered_by_other_quantized": len(other_quantized) >= len(not_found),
        # DPU ops with float weights that are not a contraction of the IR
        # (an elementwise Multiply or a bias add lowered to the DPU).
        "float_dpu_ops_of_other_names": other_float,
    }


# =============================================================================
# Pure helpers: the blob comparison (N1's rule).
# =============================================================================


def elf_sections(data: bytes) -> list[tuple[str, int, int, int]]:
    """(name, type, offset, size) of every section of an ELF64 file."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    headers = []
    for index in range(shnum):
        name, kind = struct.unpack_from("<II", data, shoff + index * shentsize)
        offset, size = struct.unpack_from("<QQ", data, shoff + index * shentsize + 0x18)
        headers.append((name, kind, offset, size))
    strings = headers[shstrndx][2]
    out = []
    for name, kind, offset, size in headers:
        end = data.index(b"\0", strings + name)
        out.append((data[strings + name : end].decode("ascii"), kind, offset, size))
    return out


def compare_blobs(
    installed: bytes, elf: bytes, packaged: bool = False
) -> dict[str, Any]:
    """The self-built ELF against the installed blob: the installed blob is
    the ELF followed by the plugin's container (zeros, then a record ending
    in ``OVNPU``), so the comparison runs over the ELF's length; every
    differing byte must lie in ``info.compiler.hash``. With ``packaged``,
    ``elf`` is a whole blob from the plugin too, and the files must have
    the same length. Where they differ, the sections that differ are named
    (paired by index)."""
    import numpy as np

    ours = elf_sections(installed)
    theirs = elf_sections(elf)
    hash_ranges = [
        (offset, offset + size)
        for name, kind, offset, size in ours
        if name == HASH_SECTION and kind != 8
    ]
    n = len(elf)
    a = np.frombuffer(installed[:n].ljust(n, b"\0"), dtype=np.uint8)
    b = np.frombuffer(elf, dtype=np.uint8)
    differing = np.flatnonzero(a != b)
    if len(installed) < n:
        differing = np.union1d(differing, np.arange(len(installed), n))
    inside = np.zeros(differing.shape, dtype=bool)
    for start, end in hash_ranges:
        inside |= (differing >= start) & (differing < end)
    outside = differing[~inside]
    trailer = installed[n:]
    first = next((i for i, c in enumerate(trailer) if c), None)
    record = trailer[first:] if first is not None else b""
    if packaged:
        record = (
            elf if len(elf) == len(installed) and installed.endswith(b"OVNPU") else b""
        )
    sections: list[dict[str, Any]] = []
    for index in range(max(len(ours), len(theirs))):
        x = ours[index] if index < len(ours) else None
        y = theirs[index] if index < len(theirs) else None
        if x is None or y is None:
            sections.append(
                {"index": index, "only_in": "self-built" if x is None else "installed"}
            )
            continue
        if x[:2] != y[:2] or x[3] != y[3]:
            sections.append(
                {"index": index, "installed": list(x), "self_built": list(y)}
            )
            continue
        if x[1] == 8:
            continue
        if installed[x[2] : x[2] + x[3]] != elf[y[2] : y[2] + y[3]]:
            sections.append(
                {"index": index, "name": x[0], "content_differs": True, "bytes": x[3]}
            )
    result = {
        "elf_bytes": n,
        "installed_bytes": len(installed),
        "section_count": [len(ours), len(theirs)],
        "differing_bytes": int(differing.size),
        "differing_outside_compiler_hash": int(outside.size),
        "first_outside": [int(i) for i in outside[:5]],
        "trailer_bytes": len(trailer),
        "trailer_ends_ovnpu": record.endswith(b"OVNPU"),
        "differing_sections": sections[:40],
        "differing_section_count": len(sections),
    }
    result["equal_apart_from_compiler_hash"] = bool(
        outside.size == 0 and result["trailer_ends_ovnpu"] and differing.size <= 40
    )
    return result


# =============================================================================
# Pure helpers: the reported builds, from the committed records.
# =============================================================================


@dataclass(frozen=True)
class Build:
    """One IR this project built for a reported result."""

    member: str
    kind: str  # "O0-int8" (P7 config), "variant" (O2 and its leave one outs), "qdq"
    spec: str

    @property
    def key(self) -> str:
        return f"{self.member}/{self.kind}/{self.spec}"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(root: Path, folders: Iterable[str]) -> Iterator[Path]:
    for folder in folders:
        yield from sorted((root / folder).rglob("*.json"))


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def accuracy_build(document: dict[str, Any]) -> Build | str | None:
    """The build behind an accuracy record: a `Build`, ``"nncf"``, or None
    when the record is not INT8."""
    variant = str(document.get("variant", ""))
    member = str(document.get("member", ""))
    if variant == "nncf":
        return "nncf"
    if variant.startswith("int8-"):
        return Build(member, "O0-int8", variant.removeprefix("int8-"))
    if variant.startswith("O2") and "no-quantize" not in variant:
        return Build(member, "variant", variant)
    return None


def bench_build(document: dict[str, Any], folder: str) -> Build | str | None:
    """The build behind a latency or throughput record."""
    cell = document.get("cell") or {}
    precision = str(cell.get("precision", ""))
    member, level = str(cell.get("member", "")), str(cell.get("opt_level", ""))
    if precision == "int8-nncf":
        return "nncf"
    if precision == "int8-qdq":
        return Build(member, "qdq", level)
    if not precision.startswith("int8-"):
        return None
    if level == "O0":
        return Build(member, "O0-int8", precision.removeprefix("int8-"))
    variant = (document.get("manifest", {}).get("optimization") or {}).get("variant")
    return Build(member, "variant", str(variant or folder))


def collect(root: Path = REPO) -> dict[str, Any]:
    """Every INT8 build behind a committed reported record, with the shas
    the records hold for it."""
    builds: dict[str, dict[str, Any]] = {}

    def note(
        build: Build | str,
        record: str,
        compiler: str | None,
        shas: dict[str, str | None],
    ) -> None:
        key = build if isinstance(build, str) else build.key
        entry = builds.setdefault(
            key,
            {
                "build": None if isinstance(build, str) else build,
                "records": [],
                "compiler_types": set(),
                "expected": {
                    "xml": set(),
                    "bin": set(),
                    "npu_mlir": set(),
                    "blob": set(),
                },
            },
        )
        entry["records"].append(record)
        if compiler:
            entry["compiler_types"].add(compiler)
        for name, value in shas.items():
            if value:
                entry["expected"][name].add(value)

    for path in _records(root, ACCURACY_DIRS):
        document = _json(path)
        if not isinstance(document, dict):
            continue
        build = accuracy_build(document)
        if build is None:
            continue
        manifest = document.get("manifest", {})
        shas: dict[str, str | None] = {
            "xml": manifest.get("xml_sha256"),
            "blob": (manifest.get("blob") or {}).get("sha256"),
        }
        guard = manifest.get("guard") or {}
        if guard.get("report") and (root / guard["report"]).is_file():
            ir = _json(root / guard["report"]).get("ir", {})
            shas.update(
                {
                    "bin": ir.get("bin_sha256"),
                    "npu_mlir": ir.get("npu_mlir_sha256"),
                    "xml": ir.get("xml_sha256") or shas["xml"],
                }
            )
        note(build, _relative(path, root), manifest.get("compiler_type"), shas)
    for path in _records(root, BENCH_DIRS):
        document = _json(path)
        if not isinstance(document, dict) or "cell" not in document:
            continue
        build = bench_build(document, path.parent.name)
        if build is None:
            continue
        manifest = document.get("manifest", {})
        blob = manifest.get("blob") or {}
        compiler = (manifest.get("pins") or {}).get("compiler_type") or manifest.get(
            "compiler_type"
        )
        note(
            build,
            _relative(path, root),
            compiler,
            {
                "xml": blob.get("xml_sha256"),
                "bin": blob.get("bin_sha256"),
                "blob": blob.get("sha256"),
            },
        )
    for path in sorted((root / LEVELS_DIR).glob("*.json")):
        document = _json(path)
        member = str(document.get("member", path.stem))
        for level, entry in (document.get("levels") or {}).items():
            optimization = entry.get("optimization") or {}
            ir = entry.get("ir") or {}
            if optimization.get("quantization"):
                level_build = Build(member, "variant", level)
            elif member.startswith("mb_qdq_"):
                level_build = Build(member, "qdq", level)
            else:
                continue
            note(
                level_build,
                f"{_relative(path, root)}#{level}",
                entry.get("compiler_type"),
                {
                    "xml": ir.get("xml_sha256"),
                    "bin": ir.get("bin_sha256"),
                    "npu_mlir": ir.get("npu_mlir_sha256"),
                    "blob": (entry.get("blob") or {}).get("sha256"),
                },
            )
    out = {}
    for key, entry in sorted(builds.items()):
        out[key] = {
            "build": entry["build"],
            "records": sorted(entry["records"]),
            "compiler_types": sorted(entry["compiler_types"]),
            "expected": {k: sorted(v) for k, v in entry["expected"].items()},
        }
    return out


def depthwise_layers(ov: dict[str, Any]) -> int:
    return sum(
        1 for c in ov["contraction_rows"].values() if c["type"] == "GroupConvolution"
    )


# =============================================================================
# Pure helpers: the verdicts.
# =============================================================================


def ir_numbers(entry: dict[str, Any]) -> dict[str, Any]:
    """The prediction's per IR fields, from an entry's views."""
    view = entry.get("compiler") or {}
    ov = entry.get("openvino") or {}
    return {
        "legacy_branch_fired": (
            len(view.get("legacy_branch_fired_names", [])) if view else None
        ),
        "weight_fq_on_float": (
            (view.get("before_split") or {}).get("on_float_constant") if view else None
        ),
        "weight_fq_on_float_in_ir": ov.get("weight_fq_on_float_constant"),
        "dpu_weights": (
            {
                "contractions": view["dpu"]["contractions"],
                "quantized": view["dpu"]["quantized_weights"],
                "float": view["dpu"]["float_weights"],
            }
            if view
            else None
        ),
    }


def ir_matched(found: dict[str, Any]) -> bool:
    """Whether every sha a record holds for the IR equals the rebuilt one's."""
    values = [v for k, v in found.items() if k != "all"]
    return bool(values) and all(values)


def not_affected(entry: dict[str, Any]) -> bool:
    """No weight quantizer of the IR dropped, none on a float constant, and
    every quantized contraction on the DPU with quantized weights."""
    numbers = entry["numbers"]
    check = entry.get("dpu_check") or {}
    return bool(
        numbers["legacy_branch_fired"] == 0
        and numbers["weight_fq_on_float"] == 0
        and not check.get("reach_dpu_with_float_weights")
        and check.get("not_found_covered_by_other_quantized", True)
    )


def reduced_as_predicted(entry: dict[str, Any], expected: int) -> bool:
    numbers = entry["numbers"]
    return bool(
        numbers["legacy_branch_fired"] == expected
        and (entry.get("compiler") or {})
        .get("weight_fq_outcomes", {})
        .get("legacy_dropped", 0)
        + (entry.get("compiler") or {})
        .get("weight_fq_outcomes", {})
        .get("legacy_rescaled", 0)
        == expected
    )


# =============================================================================
# The tools (need C:/dev/n0 and the project's build).
# =============================================================================


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def scrub(text: str) -> str:
    home = str(Path.home())
    return text.replace(home, "%USERPROFILE%").replace(
        home.replace("\\", "/"), "%USERPROFILE%"
    )


def hidden_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(TBB_BIN), str(N0_BIN), env.get("PATH", "")])
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    return env


def check_hidden() -> None:
    if os.environ.get("ZE_ENABLE_ALT_DRIVERS") != NO_DRIVER:
        raise SystemExit(
            f"set ZE_ENABLE_ALT_DRIVERS={NO_DRIVER}: the NPU must be hidden"
        )
    if Path(NO_DRIVER).exists():
        raise SystemExit(
            f"{NO_DRIVER} must not exist: it is the path that hides the NPU"
        )


def run_tool(command: list[str], stderr_to: Path) -> dict[str, Any]:
    started = datetime.datetime.now(datetime.UTC)
    with open(stderr_to, "wb") as err:
        done = subprocess.run(
            command,
            env=hidden_env(),
            stdout=subprocess.DEVNULL,
            stderr=err,
            timeout=TOOL_TIMEOUT_S,
            check=False,
        )
    seconds = (datetime.datetime.now(datetime.UTC) - started).total_seconds()
    record: dict[str, Any] = {
        "command": [Path(command[0]).name, *(scrub(c) for c in command[1:])],
        "returncode": done.returncode,
        "seconds": round(seconds, 2),
    }
    if done.returncode != 0:
        text = stderr_to.read_text("utf-8", errors="replace")
        errors = [ln for ln in text.splitlines() if "error" in ln.lower()]
        record["first_error"] = scrub((errors or text.splitlines() or [""])[0])[:400]
    return record


def vpux_opt(source: Path, out: Path, *dump_flags: str) -> list[str]:
    return [
        str(N0_BIN / "vpux-opt.exe"),
        f"--platform={PLATFORM}",
        "--default-hw-mode",
        f"--lower-VPUIP-to-ELF={ELF_OPTIONS}",
        *dump_flags,
        str(source),
        "-o",
        str(out),
    ]


DUMP_FLAGS: Final[tuple[str, ...]] = (
    f"--mlir-print-ir-before={SPLIT}",
    f"--mlir-print-ir-after={SPLIT},{TO_NCE}",
    "--mlir-print-ir-module-scope",
    "--mlir-disable-threading",
    "--mlir-print-debuginfo",
    "--mlir-elide-elementsattrs-if-larger=16",
    "--mlir-elide-resource-strings-if-larger=16",
)


def route(xml: Path, work: Path) -> dict[str, Any]:
    """The self-built compiler on ``xml``: the import, a dump run and a clean
    run to the ELF. Writes into ``work``."""
    work.mkdir(parents=True, exist_ok=True)
    ie, dump, elf_mlir, blob = (
        work / "ie.mlir",
        work / "dump.log",
        work / "elf.mlir",
        work / "vpux.blob",
    )
    for path in (ie, dump, elf_mlir, blob):
        path.unlink(missing_ok=True)
    steps = [
        run_tool(
            [
                str(N0_BIN / "vpux-translate.exe"),
                f"--platform={PLATFORM}",
                "--import-IE",
                str(xml),
                "--mlir-print-debuginfo",
                "-o",
                str(ie),
            ],
            work / "import.log",
        )
    ]
    record: dict[str, Any] = {"steps": steps}
    if steps[-1]["returncode"] != 0:
        return record
    steps.append(run_tool(vpux_opt(ie, work / "dump.elf.mlir", *DUMP_FLAGS), dump))
    (work / "dump.elf.mlir").unlink(missing_ok=True)
    steps.append(run_tool(vpux_opt(ie, elf_mlir), work / "opt.log"))
    if steps[-1]["returncode"] == 0:
        steps.append(
            run_tool(
                [
                    str(N0_BIN / "vpux-translate.exe"),
                    f"--platform={PLATFORM}",
                    "--export-ELF",
                    str(elf_mlir),
                    "-o",
                    str(blob),
                ],
                work / "export.log",
            )
        )
    if steps[1]["returncode"] == 0:
        record["view"] = compiler_view(
            dump.read_text("utf-8", errors="replace"),
            ie.read_text("utf-8", errors="replace"),
        )
    if blob.exists() and steps[-1]["returncode"] == 0:
        record["elf_sha256"] = sha256_file(blob)
        record["elf_bytes"] = blob.stat().st_size
    return record


@dataclass
class Context:
    core: Any
    work: Path
    nncf: Path
    copy: Path | None = None
    installed: dict[str, bytes] = field(default_factory=dict)


def installed_blob(ctx: Context, xml: Path, key: str) -> dict[str, Any]:
    """The installed PLUGIN compiler's blob of ``xml``, offline, NPU hidden."""
    from npu_quant import device

    blob = device.compile_ir(ctx.core, xml, "PLUGIN")
    path = ctx.work / "installed" / f"{key.replace('/', '__')}.blob"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob.data)
    ctx.installed[key] = blob.data
    return {"sha256": blob.sha256, "bytes": len(blob.data), "config": blob.config}


def self_built_blob(ctx: Context, xml: Path, key: str) -> dict[str, Any]:
    """The self-built compiler DLL under the installed plugin (N0's copy of
    the installed package with only the compiler replaced), in a fresh
    process with the NPU hidden, three compiles; its blob against the
    installed one. Where they differ, the installed compile is repeated."""
    import n0_reproduce

    if ctx.copy is None:
        return {"skipped": "no copy of the installed package with the self-built DLL"}
    out = ctx.work / "selfbuilt" / f"{key.replace('/', '__')}.blob"
    out.parent.mkdir(parents=True, exist_ok=True)
    child = n0_reproduce.run_child(xml, out, ctx.copy, hidden=True)
    if not child.get("ok"):
        return {"failed": child.get("error", "")[:400]}
    modules = child["modules"]
    record: dict[str, Any] = {
        "blob_sha256": child["blob_sha256"],
        "deterministic_over_3_compiles": child["deterministic"],
        "compiler_dll_sha256": (modules.get("compiler") or {}).get("sha256"),
        "npu_driver_modules_loaded": modules.get("npu_driver"),
        "ze_enable_alt_drivers": child.get("ze_enable_alt_drivers"),
    }
    record.update(compare_blobs(ctx.installed[key], out.read_bytes(), packaged=True))
    if not record["equal_apart_from_compiler_hash"]:
        record["installed_again_identical"] = installed_blob(ctx, xml, key + "-again")[
            "sha256"
        ] == sha256_bytes(ctx.installed[key])
    return record


def examine(
    ctx: Context,
    key: str,
    xml: Path,
    *,
    plugin: bool,
    reported_blobs: Iterable[str] = (),
) -> dict[str, Any]:
    """Every view of one IR."""
    entry: dict[str, Any] = {
        "xml_sha256": sha256_file(xml),
        "bin_sha256": sha256_file(xml.with_suffix(".bin")),
    }
    entry["openvino"] = ov_view(ctx.core.read_model(str(xml)))
    routed = route(xml, ctx.work / "route" / key.replace("/", "__"))
    entry["route_steps"] = routed["steps"]
    entry["compiler"] = routed.get("view")
    if entry["compiler"] is not None:
        entry["dpu_check"] = dpu_check(entry["openvino"], entry["compiler"])
    reported = sorted(set(reported_blobs))
    if plugin:
        entry["installed"] = installed_blob(ctx, xml, key)
        entry["installed"]["reported_blob_sha256"] = reported
        entry["installed"]["equals_reported_blob"] = (
            entry["installed"]["sha256"] in reported if reported else None
        )
        if "elf_sha256" in routed:
            elf = (
                ctx.work / "route" / key.replace("/", "__") / "vpux.blob"
            ).read_bytes()
            entry["route_elf_against_installed"] = compare_blobs(
                ctx.installed[key], elf
            )
        entry["self_built_against_installed"] = self_built_blob(ctx, xml, key)
    else:
        entry["installed"] = {
            "skipped": "the result was compiled by DRIVER, the compiler inside the "
            "NPU driver, which cannot run with the NPU hidden",
            "reported_blob_sha256": reported,
        }
    entry["numbers"] = ir_numbers(entry)
    return entry


def build_project_ir(build: Build, out: Path) -> Any:
    import int8_guard
    from npu_compile import levels
    from npu_compile.pipeline import Optimization, Quantization, build_ir

    if build.kind == "O0-int8":
        optimization = Optimization(
            "O0",
            Quantization(
                int8_guard.CALIBRATION / f"{build.member}.json", build.spec, True
            ),
        )
    elif build.kind == "variant":
        level, without = levels.parse_variant(build.spec)
        optimization = levels.optimization(build.member, level, without)
    elif build.kind == "qdq":
        optimization = levels.optimization(build.member, build.spec)
    else:
        raise ValueError(build.kind)
    return build_ir(
        int8_guard.model_of(build.member), out, build.member, optimization=optimization
    )


def matches(expected: dict[str, list[str]], built: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("xml", "bin", "npu_mlir"):
        if expected.get(name):
            out[name] = built.get(name) in expected[name]
    out["all"] = all(out.values()) and bool(out)
    return out


def project_group(
    ctx: Context, builds: dict[str, Any], only: set[str] | None
) -> dict[str, Any]:
    irs = {}
    for key, info in builds.items():
        build = info["build"]
        if build is None or (only and build.member not in only):
            continue
        print(f"project {key}", flush=True)
        ir = build_project_ir(build, ctx.work / "project" / key.replace("/", "__"))
        built = {
            "xml": sha256_file(ir.xml),
            "bin": sha256_file(ir.bin),
            "npu_mlir": sha256_file(ir.npu),
        }
        plugin = info["compiler_types"] == ["PLUGIN"]
        entry = examine(
            ctx, key, ir.xml, plugin=plugin, reported_blobs=info["expected"]["blob"]
        )
        entry.update(
            {
                "member": build.member,
                "build": {"kind": build.kind, "spec": build.spec},
                "records": info["records"],
                "compiler_types": info["compiler_types"],
                "expected": info["expected"],
                "ir_matches_records": matches(info["expected"], built),
                "depthwise_layers": depthwise_layers(entry["openvino"]),
            }
        )
        entry["not_affected"] = not_affected(entry)
        irs[key] = entry
    return irs


def nncf_resnet18(ctx: Context, builds: dict[str, Any]) -> dict[str, Any]:
    report = _json(NNCF_REPORTS / "resnet18-PLUGIN.json")
    xml = ctx.nncf / "resnet18" / "model.xml"
    info = builds.get("nncf", {"records": [], "expected": {"blob": []}})
    print("nncf resnet18", flush=True)
    entry = examine(
        ctx,
        "nncf/resnet18",
        xml,
        plugin=True,
        reported_blobs=[report["blob"]["sha256"], *info["expected"]["blob"]],
    )
    entry["records"] = info["records"]
    entry["ir_matches_records"] = {
        "xml": entry["xml_sha256"] == report["ir"]["xml_sha256"],
        "bin": entry["bin_sha256"] == report["ir"]["bin_sha256"],
    }
    entry["not_affected"] = not_affected(entry)
    return {"nncf/resnet18": entry}


def nncf_variants(ctx: Context) -> tuple[dict[str, Any], dict[str, Any]]:
    import nncf_attribution
    import openvino as ov

    attribution = _json(NNCF_REPORTS / "attribution.json")
    reduced, as_built = {}, {}
    for member in NNCF_DEPTHWISE:
        report = _json(NNCF_REPORTS / f"{member}-PLUGIN.json")
        source = ctx.nncf / member / "model.xml"
        if sha256_file(source) != report["ir"]["xml_sha256"]:
            raise SystemExit(f"{source} is not the IR its NNCF report checked")
        folder = ctx.work / "nncf_variants"
        folder.mkdir(parents=True, exist_ok=True)
        model, changed = nncf_attribution.weights_per_channel(ctx.core, source)
        targets = {
            "reduced": (model, changed),
            "as_built": (ctx.core.read_model(str(source)), 0),
        }
        for kind, (ov_model, count) in targets.items():
            xml = folder / f"{member}-{kind}.xml"
            ov.save_model(ov_model, str(xml), compress_to_fp16=False)
            probe = attribution["members"][member][ATTRIBUTION_VARIANT[kind]]
            print(f"nncf {member} {kind}", flush=True)
            entry = examine(
                ctx,
                f"nncf_{kind}/{member}",
                xml,
                plugin=True,
                reported_blobs=[probe["blob_sha256"]],
            )
            entry["fake_quantizes_changed"] = count
            entry["attribution_probe"] = {
                "variant": ATTRIBUTION_VARIANT[kind],
                "fake_quantizes_changed": probe["fake_quantizes_changed"],
                "blob_sha256": probe["blob_sha256"],
            }
            if kind == "reduced":
                entry["fired_as_predicted"] = reduced_as_predicted(
                    entry, probe["fake_quantizes_changed"]
                )
                reduced[f"nncf_reduced/{member}"] = entry
            else:
                entry["fired_as_predicted"] = (
                    entry["numbers"]["legacy_branch_fired"] == 0
                )
                as_built[f"nncf_as_built/{member}"] = entry
    return reduced, as_built


#: The minimal graphs of ``nncf_attribution.repro`` whose rows D-0089
#: quoted: label there, and this study's key.
MINIMAL_CASES: Final[dict[str, tuple[str, str, str]]] = {
    "none-int8-depthwise": ("none", "int8", "depthwise"),
    "none-int8-per-column-depthwise": ("none", "int8 per column", "depthwise"),
    "per_channel-int8-depthwise": ("per_channel", "int8", "depthwise"),
    "per_channel-int8-dense": ("per_channel", "int8", "dense"),
}


def minimal_graph(activation: str, weights: str, kind: str) -> Any:
    """One minimal graph of ``nncf_attribution.repro``, built the same way
    (the same seed and draws, the same ops); its auto generated op names
    differ, so the blob is not claimed to be the probe's byte for byte."""
    import numpy as np
    import openvino as ov
    import openvino.opset13 as ops

    rng = np.random.default_rng(20261224)
    channels = 16
    spread = np.geomspace(0.02, 2.0, channels).astype(np.float32)
    mixing = (np.eye(channels) * spread[:, None]).astype(np.float32)
    mixing += 0.01 * rng.standard_normal((channels, channels)).astype(np.float32)
    high_c = np.minimum(6.0, 3.0 * spread).astype(np.float32)
    depthwise = rng.standard_normal((channels, 1, 1, 3, 3)).astype(np.float32)
    dense = rng.standard_normal((channels, channels, 3, 3)).astype(np.float32) / 12.0

    def constant(array: Any) -> Any:
        return ops.constant(np.asarray(array, np.float32))

    def weight_node(w: Any) -> Any:
        node: Any = ops.convert(ops.constant(w.astype(np.float16)), "f32")
        if weights == "int8 per column":
            flat = w.reshape(w.shape[0], 1, w.shape[3], w.shape[4])
            node = ops.convert(ops.constant(flat.astype(np.float16)), "f32")
            node = ops.reshape(node, ops.constant(np.array(w.shape)), False)
            limit = np.abs(w).max(axis=(1, 2, 3), keepdims=True)
        else:
            shape = [w.shape[0]] + [1] * (w.ndim - 1)
            limit = np.abs(w).reshape(w.shape[0], -1).max(axis=1).reshape(shape)
        lo, hi = constant(-limit), constant(limit)
        return ops.fake_quantize(node, lo, hi, lo, hi, 255)

    x = ops.parameter([1, channels, 28, 28], np.float32, name="x")
    stem = ops.convolution(
        x,
        constant(mixing.reshape(channels, channels, 1, 1)),
        [1, 1],
        [0, 0],
        [0, 0],
        [1, 1],
    )
    node: Any = ops.clamp(stem, 0.0, 6.0)
    if activation != "none":
        lo_c = constant(np.zeros((1, channels, 1, 1)))
        hi_c = constant(np.reshape(high_c, (1, channels, 1, 1)))
        node = ops.fake_quantize(node, lo_c, hi_c, lo_c, hi_c, 256)
    if kind == "depthwise":
        y = ops.group_convolution(
            node, weight_node(depthwise), [1, 1], [1, 1], [1, 1], [1, 1]
        )
    else:
        y = ops.convolution(node, weight_node(dense), [1, 1], [1, 1], [1, 1], [1, 1])
    return ov.Model([y], [x], "minimal")


def minimal_group(ctx: Context) -> dict[str, Any]:
    import openvino as ov

    attribution = _json(NNCF_REPORTS / "attribution.json")["repro"]["cases"]
    folder = ctx.work / "minimal"
    folder.mkdir(parents=True, exist_ok=True)
    irs = {}
    for key, (activation, weights, kind) in MINIMAL_CASES.items():
        xml = folder / f"{key}.xml"
        ov.save_model(
            minimal_graph(activation, weights, kind), str(xml), compress_to_fp16=False
        )
        label = (
            f"{activation} activation FakeQuantize, {weights} weights, "
            f"{kind} convolution"
        )
        print(f"minimal {key}", flush=True)
        entry = examine(ctx, f"minimal/{key}", xml, plugin=True)
        entry["attribution_case"] = {
            "label": label,
            "relative_rms_on_the_npu": attribution[label]["relative_rms"],
        }
        irs[f"minimal/{key}"] = entry
    return irs


def group_verdict(name: str, irs: dict[str, Any]) -> dict[str, Any]:
    entries = list(irs.values())
    fired = sum((e["numbers"]["legacy_branch_fired"] or 0) for e in entries)
    verdict: dict[str, Any] = {
        "irs": len(entries),
        "legacy_branch_fired_total": fired,
        "weight_fq_on_float_total": sum(
            (e["numbers"]["weight_fq_on_float"] or 0) for e in entries
        ),
        "compiled_by_self_built": sum(1 for e in entries if e.get("compiler")),
        "installed_blob_equals_reported": sum(
            1 for e in entries if (e.get("installed") or {}).get("equals_reported_blob")
        ),
        "installed_compiled": sum(
            1 for e in entries if "sha256" in (e.get("installed") or {})
        ),
        "self_built_equal_apart_from_hash": sum(
            1
            for e in entries
            if (e.get("self_built_against_installed") or {}).get(
                "equal_apart_from_compiler_hash"
            )
        ),
        "route_elf_equal_apart_from_hash": sum(
            1
            for e in entries
            if (e.get("route_elf_against_installed") or {}).get(
                "equal_apart_from_compiler_hash"
            )
        ),
        "route_export_failed": sorted(
            k
            for k, e in irs.items()
            if e.get("route_steps")
            and e["route_steps"][-1]["command"][0] == "vpux-translate.exe"
            and "--export-ELF" in e["route_steps"][-1]["command"]
            and e["route_steps"][-1]["returncode"] != 0
        ),
    }
    if name == "minimal_graphs":
        verdict["per_graph"] = {
            k: {
                "fired": e["numbers"]["legacy_branch_fired"],
                "outcomes": (e.get("compiler") or {}).get("weight_fq_outcomes"),
                "relative_rms_on_the_npu": e["attribution_case"][
                    "relative_rms_on_the_npu"
                ],
            }
            for k, e in irs.items()
        }
        return verdict
    if name in ("nncf_resnet18", "project_int8"):
        verdict["affected_irs"] = [k for k, e in irs.items() if not e["not_affected"]]
        verdict["ir_not_matching_records"] = [
            k for k, e in irs.items() if not ir_matched(e["ir_matches_records"])
        ]
        verdict["held"] = (
            not verdict["affected_irs"]
            and not verdict["ir_not_matching_records"]
            and verdict["compiled_by_self_built"] == len(entries)
        )
    else:
        verdict["per_member"] = {
            k: {
                "fired": e["numbers"]["legacy_branch_fired"],
                "changed": e["fake_quantizes_changed"],
                "as_predicted": e["fired_as_predicted"],
            }
            for k, e in irs.items()
        }
        verdict["held"] = all(e["fired_as_predicted"] for e in entries)
    return verdict


def tools_record() -> dict[str, Any]:
    return {
        "compiler_source": f"openvinotoolkit/npu_compiler {COMPILER_COMMIT} (N0)",
        "vpux-opt.exe": sha256_file(N0_BIN / "vpux-opt.exe"),
        "vpux-translate.exe": sha256_file(N0_BIN / "vpux-translate.exe"),
        "platform": PLATFORM,
        "elf_options": ELF_OPTIONS,
        "dump_flags": list(DUMP_FLAGS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--nncf", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--groups", default="nncf_resnet18,project_int8,nncf_reduced,minimal"
    )
    parser.add_argument("--members", default="", help="restrict project_int8")
    args = parser.parse_args(argv)
    check_hidden()
    import openvino as ov
    from npu_bench import predictions
    from npu_bench.results import git_state

    core = ov.Core()
    devices = list(core.available_devices)
    if "NPU" in devices:
        raise SystemExit(f"the NPU is visible ({devices}); refusing to run")
    sha, dirty = git_state()
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    import n0_reproduce

    copy = n0_reproduce.prepare_copy(
        n0_reproduce.installed_package(),
        args.work / "ovcopy",
        "selfbuilt",
        N0_BIN / n0_reproduce.COMPILER,
    )
    if not copy["identical_to_installed_except_compiler"]:
        raise SystemExit("the copy of the installed package differs beyond the DLL")
    ctx = Context(core, args.work, args.nncf, Path(copy["root"]))
    builds = collect()
    groups = set(args.groups.split(","))
    only = set(args.members.split(",")) if args.members else None
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "prediction_id": PREDICTION_ID,
        "prediction_sha": predictions.landing_sha(PREDICTION_ID),
        "measured_at": {"git_sha": sha, "git_dirty": dirty, "started_utc": started},
        "npu_hidden": {
            "ZE_ENABLE_ALT_DRIVERS": NO_DRIVER,
            "openvino_devices": devices,
        },
        "openvino_version": ov.get_version(),
        "self_built": {
            **tools_record(),
            "copy_identical_to_installed_except_compiler": copy[
                "identical_to_installed_except_compiler"
            ],
            "copy_compiler_sha256": copy["compiler_sha256"],
        },
        "records_read": {
            "accuracy": list(ACCURACY_DIRS),
            "bench": list(BENCH_DIRS),
            "levels": LEVELS_DIR,
            "int8_builds": len(builds),
        },
        "irs": {},
        "groups": {},
    }
    if "nncf_resnet18" in groups:
        irs = nncf_resnet18(ctx, builds)
        document["irs"].update(irs)
        document["groups"]["nncf_resnet18"] = group_verdict("nncf_resnet18", irs)
    if "project_int8" in groups:
        irs = project_group(ctx, builds, only)
        document["irs"].update(irs)
        document["groups"]["project_int8"] = group_verdict("project_int8", irs)
    if "nncf_reduced" in groups:
        reduced, as_built = nncf_variants(ctx)
        document["irs"].update(reduced)
        document["irs"].update(as_built)
        document["groups"]["nncf_reduced_limits"] = group_verdict(
            "nncf_reduced_limits", reduced
        )
        document["groups"]["nncf_as_built"] = group_verdict("nncf_as_built", as_built)
    if "minimal" in groups:
        irs = minimal_group(ctx)
        document["irs"].update(irs)
        document["groups"]["minimal_graphs"] = group_verdict("minimal_graphs", irs)
    document["measured_at"]["finished_utc"] = datetime.datetime.now(
        datetime.UTC
    ).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=1, sort_keys=True, default=_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {args.out}")
    for name, verdict in document["groups"].items():
        print(name, json.dumps({k: v for k, v in verdict.items() if k != "per_member"}))
    return 0


def _default(value: Any) -> Any:
    if isinstance(value, Build):
        return {"member": value.member, "kind": value.kind, "spec": value.spec}
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    sys.exit(main())
