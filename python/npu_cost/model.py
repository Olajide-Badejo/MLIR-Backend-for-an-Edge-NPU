# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The analytic per layer cost model of the NPU 5010 (ADR 0045).

It predicts what the profiles measure, at the settled clock (ADR 0041):

- per layer, its **busy time on each engine**, summed over its tasks as the
  driver's layer profile reports it: ``dpu`` (all tiles together),
  ``sw`` (all SHAVEs together) and ``dma`` (all DMA engines together);
- per layer, its **wall time** in the blob without profiling: the larger
  of its compute busy time over the parallel units it can use and its DMA
  busy time over the parallel DMA engines, plus a fixed cost per layer;
- per model, its **device time**: a fixed cost per inference plus the
  layers' wall times, as if they ran one after another.

The compute busy time is a roofline inside the engine: the largest of the
multiply accumulates over the engine's peak for the precision times an
efficiency, the output elements over an output rate, and the input
elements over an input rate, joined by a smooth maximum, plus a fixed cost
per layer. The memory side is the layer's DMA busy time: the bytes moved
over a bandwidth plus a cost per row moved (a row is the innermost
contiguous run of a tensor in the layout it is moved in). Every constant
is in ``constants_5010.json`` with its status: an assumption with its
source, or calibrated from the sweeps with the fit that produced it.

Everything it describes is the work of Intel's compiler on this project's
IR at ``-O0``; nothing here is credited to this project's passes (law 4).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

CONSTANTS_PATH: Final[Path] = Path(__file__).with_name("constants_5010.json")
CONSTANTS_SCHEMA: Final[str] = "npu-cost-constants/1"

#: The statuses a constant may have (law 4): an assumption until it is
#: calibrated, and a hardware property inferred from a sweep is neither.
STATUSES: Final[tuple[str, ...]] = ("assumption", "calibrated", "inferred")

#: Where an assumption comes from.
ASSUMPTION_SOURCES: Final[tuple[str, ...]] = (
    "driver property",
    "press report",
    "guess",
)

#: The keys every constant has, and the keys its status adds.
CONSTANT_KEYS: Final[tuple[str, ...]] = ("value", "unit", "status", "description")
STATUS_KEYS: Final[dict[str, tuple[str, ...]]] = {
    "assumption": ("source", "source_detail"),
    "calibrated": ("fit",),
    "inferred": ("evidence",),
}
FIT_KEYS: Final[tuple[str, ...]] = ("result_files", "method", "n", "kind")

#: The engine of each execution unit's busy time.
UNITS: Final[tuple[str, ...]] = ("DPU", "Shave", "DMA")


class ConstantsError(ValueError):
    """A constants file breaks the labelling rules of law 4."""


# =============================================================================
# The constants.
# =============================================================================


@dataclass(frozen=True)
class Constants:
    document: dict[str, Any]

    @property
    def table(self) -> dict[str, dict[str, Any]]:
        table: dict[str, dict[str, Any]] = self.document["constants"]
        return table

    def __getitem__(self, name: str) -> float:
        return float(self.table[name]["value"])

    def get(self, name: str, default: float) -> float:
        entry = self.table.get(name)
        return float(entry["value"]) if entry is not None else default

    def has(self, name: str) -> bool:
        return name in self.table


def validate_constants(document: Mapping[str, Any]) -> None:
    """Every constant labelled (law 4): a value, a unit, a status, and for an
    assumption its source, for a calibrated constant the fit and the result
    files, for an inferred property its evidence."""
    if document.get("schema") != CONSTANTS_SCHEMA:
        raise ConstantsError(f"schema is not {CONSTANTS_SCHEMA}")
    table = document.get("constants")
    if not isinstance(table, dict) or not table:
        raise ConstantsError("no constants")
    for name, entry in table.items():
        missing = [k for k in CONSTANT_KEYS if k not in entry]
        if missing:
            raise ConstantsError(f"{name}: missing {missing}")
        if not isinstance(entry["value"], int | float) or isinstance(
            entry["value"], bool
        ):
            raise ConstantsError(f"{name}: the value is not a number")
        if not math.isfinite(float(entry["value"])):
            raise ConstantsError(f"{name}: the value is not finite")
        status = entry["status"]
        if status not in STATUSES:
            raise ConstantsError(f"{name}: status {status!r} is not one of {STATUSES}")
        missing = [k for k in STATUS_KEYS[status] if not entry.get(k)]
        if missing:
            raise ConstantsError(f"{name}: a {status} constant needs {missing}")
        if status == "assumption" and entry["source"] not in ASSUMPTION_SOURCES:
            raise ConstantsError(
                f"{name}: an assumption's source is one of {ASSUMPTION_SOURCES}"
            )
        if status == "calibrated":
            fit = entry["fit"]
            missing = [k for k in FIT_KEYS if k not in fit]
            if missing:
                raise ConstantsError(f"{name}: its fit is missing {missing}")
            if not fit["result_files"]:
                raise ConstantsError(f"{name}: a calibrated constant names no results")


def load_constants(path: Path = CONSTANTS_PATH) -> Constants:
    document = json.loads(path.read_text(encoding="utf-8"))
    validate_constants(document)
    return Constants(document)


# =============================================================================
# The classes of layers.
# =============================================================================

#: The model's layer classes. A class shares one form and one set of
#: calibrated constants (``<class>.<parameter>`` in the constants file).
DPU_CLASSES: Final[tuple[str, ...]] = (
    "conv",
    "conv_int8",
    "depthwise",
    "matmul",
    "matmul_int8",
    "eltwise",
    "eltwise_const",
    "eltwise_broadcast",
    "pool",
    "fakequantize",
    "dpu_other",
)
SHAVE_CLASSES: Final[tuple[str, ...]] = ("mvn", "attention", "shave_other")
DMA_CLASSES: Final[tuple[str, ...]] = ("convert", "dma_other")

#: The DMA constants each class shares: layers that move their data the
#: same way (a layout change for spatial DPU ops, none for elementwise ops
#: and the SHAVE's).
DMA_GROUP: Final[dict[str, str]] = {
    "conv": "spatial",
    "conv_int8": "spatial",
    "depthwise": "spatial",
    "eltwise_broadcast": "spatial",
    "pool": "spatial",
    "fakequantize": "elementwise",
    "matmul": "matmul",
    "matmul_int8": "matmul",
    "eltwise": "elementwise",
    "eltwise_const": "elementwise",
    "dpu_other": "elementwise",
    "mvn": "shave",
    "attention": "attention",
    "shave_other": "shave",
    "convert": "convert",
    "dma_other": "dma_other",
}
DMA_GROUPS: Final[tuple[str, ...]] = tuple(dict.fromkeys(DMA_GROUP.values()))


def layer_class(layer_type: str, exec_type: str, features: Mapping[str, Any]) -> str:
    """The class of a layer from its compiler type, its unit and its features."""
    int8 = features.get("precision") == "int8"
    if exec_type == "DMA":
        return "convert" if layer_type == "Convert" else "dma_other"
    if exec_type == "Shave":
        if layer_type == "MVN":
            return "mvn"
        if layer_type == "ScaledDotProductAttention":
            return "attention"
        return "shave_other"
    if layer_type == "Convolution" and features.get("kind") == "Convolution":
        return "conv_int8" if int8 else "conv"
    if layer_type == "GroupConvolution" or features.get("depthwise"):
        return "depthwise"
    if layer_type == "Convolution":
        return "conv_int8" if int8 else "conv"
    if layer_type == "MatMul":
        return "matmul_int8" if int8 else "matmul"
    if layer_type in ("Add", "Multiply"):
        if "broadcast" not in features:
            # One activation and a constant: a scale or shift (a layer norm's
            # affine step, a bias the compiler did not fuse).
            return "eltwise_const"
        return "eltwise_broadcast" if features["broadcast"] else "eltwise"
    if layer_type in ("AvgPool", "MaxPool"):
        return "pool"
    if layer_type == "FakeQuantize":
        return "fakequantize"
    return "dpu_other"


# =============================================================================
# The features the forms read.
# =============================================================================


def pad(value: int, grain: int) -> int:
    return -(-value // grain) * grain if grain > 1 else value


def padded_macs(features: Mapping[str, Any], grain: int) -> float:
    """Multiply accumulates with the channel axes the DPU works in rounded
    up to its grain (an assumption: ``dpu.channel_grain``)."""
    kind = features.get("kind")
    if kind in ("Convolution", "GroupConvolution") and not features.get("depthwise"):
        cin_g = features["cin"] // features["groups"]
        return float(
            pad(cin_g, grain)
            * pad(features["cout"], grain)
            * features["ho"]
            * features["wo"]
            * features["kh"]
            * features["kw"]
        )
    if kind == "GroupConvolution" or features.get("depthwise"):
        return float(
            pad(features["cout"], grain)
            * features["ho"]
            * features["wo"]
            * features["kh"]
            * features["kw"]
        )
    if kind == "MatMul":
        return float(
            pad(features["m"], grain)
            * pad(features["k"], grain)
            * pad(features["n"], grain)
        )
    return float(features.get("macs", 0))


def elements(features: Mapping[str, Any], role: str) -> float:
    """Elements of the layer's activations of ``role`` (``in`` or ``out``)."""
    return float(
        sum(
            math.prod(t["dims"]) if t["dims"] else 1
            for t in features.get("tensors", [])
            if t["role"] == role
        )
    )


def boundary_elements(features: Mapping[str, Any]) -> float:
    """Elements of the layer's 4D activations that are a graph input or
    output, which this project's IR holds in NCHW and the compiler's layers
    in a channel minor layout: work the layer does on top of its own."""
    return float(
        sum(
            math.prod(t["dims"])
            for t in features.get("tensors", [])
            if t["boundary"] and len(t["dims"]) == 4
        )
    )


def rows(tensor: Mapping[str, Any]) -> int:
    """The contiguous runs a tensor is moved in: a 4D graph input or output
    is in this project's layout (NCHW), so a run is one row of W elements;
    inside the graph the compiler's layout keeps channels innermost, so a
    run is one row of W times C elements (an assumption, ADR 0045)."""
    dims = tensor["dims"]
    if len(dims) == 4:
        return int(
            dims[0] * dims[1] * dims[2] if tensor["boundary"] else dims[0] * dims[2]
        )
    if len(dims) >= 2:
        return int(math.prod(dims[:-1]))
    return 1


def weight_rows(features: Mapping[str, Any]) -> int:
    """The runs a layer's weights are moved in: one per output channel of a
    convolution or MatMul (its weights and its entry of the weight table;
    an assumption, ADR 0045), none for a layer without weights."""
    if not features.get("weight_bytes"):
        return 0
    if features.get("kind") in ("Convolution", "GroupConvolution"):
        return int(features["cout"])
    if features.get("kind") == "MatMul":
        return int(features["n"])
    return 0


def dma_terms(features: Mapping[str, Any]) -> tuple[float, float, float]:
    """(activation bytes, rows, weight bytes) a layer's DMA moves; the rows
    count the activations' and the weights' runs."""
    tensors = features.get("tensors", [])
    return (
        float(sum(t["bytes"] for t in tensors)),
        float(sum(rows(t) for t in tensors) + weight_rows(features)),
        float(features.get("weight_bytes", 0)),
    )


def spill_bytes(features: Mapping[str, Any], capacity: float) -> float:
    """Activation bytes beyond the scratchpad: what a layer moves past the
    presumed capacity (``cmx_bytes``, a press figure), which the sweep shows
    costing more per byte for spatial layers (ADR 0045)."""
    act = float(sum(t["bytes"] for t in features.get("tensors", [])))
    return max(0.0, act - capacity)


# =============================================================================
# The forms.
# =============================================================================


def smooth_max(values: Iterable[float], power: float) -> float:
    terms = [v for v in values if v > 0]
    if not terms:
        return 0.0
    top = max(terms)
    return top * sum((v / top) ** power for v in terms) ** (1.0 / power)


def peak_macs_per_us_per_tile(c: Constants, precision: str) -> float:
    """Multiply accumulates per microsecond of one tile: ``DEVICE_GOPS`` for
    the precision, two operations per multiply accumulate, over the tiles."""
    gops = c["peak_gops_int8"] if precision == "int8" else c["peak_gops_fp16"]
    return gops * 1e9 / 2.0 / c["tiles"] / 1e6


#: The class whose constants a class without enough sweep layers of its own
#: uses (ADR 0045); recorded, never silent.
FALLBACK: Final[dict[str, str]] = {
    "conv_int8": "conv",
    "matmul_int8": "matmul",
    "eltwise_broadcast": "depthwise",
    "dpu_other": "eltwise",
    "fakequantize": "eltwise",
    "eltwise_const": "eltwise",
    "shave_other": "mvn",
    "attention": "mvn",
    "depthwise": "conv",
    "pool": "eltwise",
    "eltwise": "conv",
    "mvn": "conv",
}


def resolve(cls: str, c: Constants) -> str:
    """``cls``, or the class it falls back to when it has no constants."""
    seen = {cls}
    while not c.has(f"{cls}.t0_us") and cls in FALLBACK:
        cls = FALLBACK[cls]
        if cls in seen:
            break
        seen.add(cls)
    return cls


def compute_busy(cls: str, features: Mapping[str, Any], c: Constants) -> float:
    """The busy time of a layer's own engine (DPU or SHAVE), microseconds."""
    cls = resolve(cls, c)
    power = c["roofline.smooth_power"]
    t0 = c[f"{cls}.t0_us"]
    terms: list[float] = []
    if c.has(f"{cls}.efficiency"):
        macs = padded_macs(features, int(c["dpu.channel_grain"]))
        precision = "int8" if cls.endswith("_int8") else "fp16"
        terms.append(
            macs / (peak_macs_per_us_per_tile(c, precision) * c[f"{cls}.efficiency"])
        )
    if c.has(f"{cls}.weight_rate"):
        terms.append(float(features.get("weight_bytes", 0)) / c[f"{cls}.weight_rate"])
    if c.has(f"{cls}.work_rate"):
        terms.append(float(features.get("macs", 0)) / c[f"{cls}.work_rate"])
    if c.has(f"{cls}.out_rate"):
        terms.append(elements(features, "out") / c[f"{cls}.out_rate"])
    if c.has(f"{cls}.in_rate"):
        terms.append(elements(features, "in") / c[f"{cls}.in_rate"])
    if c.has(f"{cls}.boundary_rate"):
        terms.append(boundary_elements(features) / c[f"{cls}.boundary_rate"])
    return t0 + smooth_max(terms, power)


def dma_class(cls: str) -> str:
    """The class whose DMA constants a layer class uses."""
    return DMA_GROUP[cls]


def dma_busy(cls: str, features: Mapping[str, Any], c: Constants) -> float:
    """A layer's DMA busy time, microseconds: activation bytes over a
    bandwidth, a cost per row, weights over the weight bandwidth."""
    group = dma_class(cls)
    act, n_rows, weights = dma_terms(features)
    spill = c.get(f"dma.{group}.spill_us_per_byte", 0.0) * spill_bytes(
        features, c["cmx_bytes"]
    )
    return (
        c[f"dma.{group}.t0_us"]
        + act / c[f"dma.{group}.bytes_per_us"]
        + n_rows * c[f"dma.{group}.us_per_row"]
        + weights / c["dma.weight_bytes_per_us"]
        + spill
    )


@dataclass(frozen=True)
class LayerPrediction:
    name: str
    layer_type: str
    exec_type: str
    cls: str
    busy_us: float
    dma_us: float
    wall_us: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layer_type": self.layer_type,
            "exec_type": self.exec_type,
            "class": self.cls,
            "busy_us": self.busy_us,
            "dma_us": self.dma_us,
            "wall_us": self.wall_us,
        }


def predict_layer(
    name: str,
    layer_type: str,
    exec_type: str,
    features: Mapping[str, Any] | None,
    c: Constants,
) -> LayerPrediction:
    """Busy time on the layer's own engine, its DMA busy time and its wall
    time. A layer with no features (class ``compiler`` of the inventory)
    gets its class's fixed costs only."""
    feats: Mapping[str, Any] = features or {}
    cls = layer_class(layer_type, exec_type, feats)
    dma = dma_busy(cls, feats, c)
    if exec_type == "DMA":
        busy = dma
        wall = dma / c["wall.dma_parallel"]
    else:
        busy = compute_busy(cls, feats, c)
        parallel = (
            c["wall.dpu_parallel"] if exec_type == "DPU" else c["wall.shave_parallel"]
        )
        wall = max(busy / parallel, dma / c["wall.dma_parallel"])
    return LayerPrediction(
        name, layer_type, exec_type, cls, busy, dma, wall + c["wall.layer_us"]
    )


def predict_model(
    layers: Iterable[tuple[str, str, str, Mapping[str, Any] | None]], c: Constants
) -> tuple[float, list[LayerPrediction]]:
    """Device time of a model, microseconds: the fixed cost of an inference
    plus every layer's wall time."""
    predictions = [predict_layer(*layer, c) for layer in layers]
    return c["wall.inference_us"] + sum(p.wall_us for p in predictions), predictions
