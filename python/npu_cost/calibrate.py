# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The calibration of the cost model, on the sweeps and nothing else.

Fitted in three steps, each minimising the squared log ratio of predicted
to measured (so a 10 percent miss on a 5 us layer weighs what it does on a
500 us layer), every measured value the median of the session medians:

1. **Compute busy time**, per layer class, from each sweep layer's DPU or
   SHAVE busy time; the channel grain of the padded multiply accumulates
   and the power of the smooth maximum are chosen by a grid over the
   dense classes, the rest by a Nelder Mead search in log space.
2. **DMA busy time**, per DMA group, from each sweep layer's DMA busy
   time: linear in its terms, no negative coefficients, least squared log
   error (Gauss Newton from the relative least squares solution).
3. **Wall time**, from each sweep model's device time in its blob without
   profiling, given the layers' measured busy times: the fixed costs per
   inference and per layer and the parallelism of each unit.

The validation set (the suite's profiles) is never read here (law 4).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from . import model
from .data import MeasuredModel, records

#: The free parameters of each class's compute form (ADR 0045), chosen on
#: the sweeps: dense classes are a roofline of multiply accumulates and
#: output elements, the rest rates of elements in and out.
CLASS_PARAMETERS: Final[dict[str, tuple[str, ...]]] = {
    "conv": ("t0_us", "efficiency", "out_rate", "weight_rate"),
    "conv_int8": ("t0_us", "efficiency", "out_rate"),
    "matmul": ("t0_us", "efficiency", "weight_rate"),
    "matmul_int8": ("t0_us", "efficiency", "weight_rate"),
    "depthwise": ("t0_us", "out_rate", "in_rate"),
    "eltwise": ("t0_us", "in_rate"),
    "eltwise_const": ("t0_us", "in_rate"),
    "eltwise_broadcast": ("t0_us", "in_rate"),
    "pool": ("t0_us", "out_rate", "in_rate"),
    "fakequantize": ("t0_us", "in_rate", "boundary_rate"),
    "dpu_other": ("t0_us", "in_rate"),
    "mvn": ("t0_us", "in_rate"),
    "attention": ("t0_us", "work_rate"),
    "shave_other": ("t0_us", "in_rate"),
}

#: The units of each parameter, as the constants file records them.
PARAMETER_UNITS: Final[dict[str, str]] = {
    "t0_us": "us",
    "efficiency": "fraction of the tile's peak",
    "out_rate": "output elements per us of busy time",
    "in_rate": "input elements per us of busy time",
    "work_rate": "multiply accumulates per us of busy time",
    "weight_rate": "weight bytes per us of busy time",
    "boundary_rate": "elements of 4D graph inputs and outputs per us of busy time",
}

#: The classes whose fit chooses the channel grain and the smooth power.
DENSE: Final[tuple[str, ...]] = ("conv", "matmul")
GRAINS: Final[tuple[int, ...]] = (1, 4, 8, 16, 32)
POWERS: Final[tuple[float, ...]] = (1.0, 1.5, 2.0, 3.0, 4.0, 8.0)

#: The wall parameters, fitted together.
WALL_PARAMETERS: Final[tuple[str, ...]] = (
    "wall.inference_us",
    "wall.layer_us",
    "wall.dpu_parallel",
    "wall.shave_parallel",
    "wall.dma_parallel",
)

#: A class with fewer sweep layers than this keeps no fit of its own; its
#: layers are predicted by the class it falls back to (`model.FALLBACK`).
MIN_POINTS: Final[int] = 3


# =============================================================================
# A small Nelder Mead, so the fit needs NumPy alone.
# =============================================================================


def nelder_mead(
    loss: Callable[[np.ndarray], float],
    start: np.ndarray,
    *,
    step: float = 0.5,
    iterations: int = 4000,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Minimise ``loss`` from ``start``; deterministic."""
    n = len(start)
    simplex = [start.astype(float)]
    for i in range(n):
        point = start.astype(float).copy()
        point[i] += step
        simplex.append(point)
    values = [loss(p) for p in simplex]
    for _ in range(iterations):
        order = np.argsort(values)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if abs(values[-1] - values[0]) < tolerance:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        reflected = centroid + (centroid - worst)
        r = loss(reflected)
        if r < values[0]:
            expanded = centroid + 2.0 * (centroid - worst)
            e = loss(expanded)
            simplex[-1], values[-1] = (expanded, e) if e < r else (reflected, r)
        elif r < values[-2]:
            simplex[-1], values[-1] = reflected, r
        else:
            contracted = centroid + 0.5 * (worst - centroid)
            k = loss(contracted)
            if k < values[-1]:
                simplex[-1], values[-1] = contracted, k
            else:
                best = simplex[0]
                simplex = [best + 0.5 * (p - best) for p in simplex]
                values = [loss(p) for p in simplex]
    return simplex[int(np.argmin(values))]


# =============================================================================
# The sweep's layers.
# =============================================================================


@dataclass
class SweepLayer:
    model: str
    name: str
    layer_type: str
    exec_type: str
    cls: str
    features: dict[str, Any]
    busy: dict[str, float | None]


def sweep_layers(
    inventory: Mapping[str, Any], measured: Mapping[str, MeasuredModel]
) -> list[SweepLayer]:
    """Every profiled layer of every measured sweep model, joined to its
    inventory record by name (D-0086)."""
    out: list[SweepLayer] = []
    for name, m in sorted(measured.items()):
        entry = inventory["models"][name]
        for record in records(entry["layers"]):
            layer = m.layers.get(record.name)
            if layer is None:
                raise ValueError(f"{name}: {record.name} is not in its result")
            features = record.features or {}
            out.append(
                SweepLayer(
                    model=name,
                    name=record.name,
                    layer_type=record.layer_type,
                    exec_type=record.exec_type,
                    cls=model.layer_class(
                        record.layer_type, record.exec_type, features
                    ),
                    features=features,
                    busy=dict(layer.busy_us),
                )
            )
    return out


def _log_errors(predicted: np.ndarray, measured: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(predicted, 1e-9) / measured)


def ape(predicted: float, measured: float) -> float:
    """Absolute percent error."""
    return abs(predicted - measured) / measured * 100.0


def error_summary(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Count, median and 90th percentile absolute percent error, and the
    median signed percent error (the bias), over ``(predicted, measured)``."""
    if not pairs:
        return {"n": 0, "median_ape": None, "p90_ape": None, "bias_pct": None}
    errors = np.array([ape(p, m) for p, m in pairs])
    signed = np.array([(p - m) / m * 100.0 for p, m in pairs])
    return {
        "n": len(pairs),
        "median_ape": float(np.median(errors)),
        "p90_ape": float(np.quantile(errors, 0.9)),
        "bias_pct": float(np.median(signed)),
    }


# =============================================================================
# Step 1: compute busy time.
# =============================================================================


def _compute_target(layer: SweepLayer) -> float | None:
    unit = "DPU" if layer.exec_type == "DPU" else "Shave"
    value = layer.busy.get(unit)
    return value if value is not None and value > 0 else None


def _class_constants(
    base: dict[str, Any], cls: str, names: Sequence[str], logs: np.ndarray
) -> model.Constants:
    table = dict(base)
    for name, value in zip(names, logs, strict=True):
        table[f"{cls}.{name}"] = {"value": float(math.exp(value))}
    return model.Constants({"constants": table})


def fit_class(
    cls: str,
    layers: Sequence[SweepLayer],
    base: dict[str, Any],
) -> tuple[dict[str, float], float]:
    """The class's parameters and its loss (sum of squared log errors)."""
    names = CLASS_PARAMETERS[cls]
    targets = np.array([_compute_target(layer) or 0.0 for layer in layers])

    def loss(logs: np.ndarray) -> float:
        constants = _class_constants(base, cls, names, logs)
        predicted = np.array(
            [model.compute_busy(cls, layer.features, constants) for layer in layers]
        )
        return float(np.sum(_log_errors(predicted, targets) ** 2))

    start = {
        "t0_us": math.log(1.0),
        "efficiency": math.log(0.7),
        "out_rate": math.log(5000.0),
        "in_rate": math.log(15000.0),
        "work_rate": math.log(5e5),
        "weight_rate": math.log(2e5),
        "boundary_rate": math.log(15000.0),
    }
    best = nelder_mead(loss, np.array([start[n] for n in names]))
    # A restart from the optimum leaves a simplex collapsed on one axis less
    # likely to stop early.
    best = nelder_mead(loss, best, step=0.2)
    return {n: float(math.exp(v)) for n, v in zip(names, best, strict=True)}, loss(best)


def fit_compute(
    layers: Sequence[SweepLayer], base: dict[str, Any]
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Every class's compute parameters, the grain and the smooth power."""
    by_class: dict[str, list[SweepLayer]] = {}
    for layer in layers:
        if layer.exec_type != "DMA" and _compute_target(layer) is not None:
            by_class.setdefault(layer.cls, []).append(layer)
    grid: list[tuple[float, int, float]] = []
    for grain in GRAINS:
        for power in POWERS:
            trial = dict(base)
            trial["dpu.channel_grain"] = {"value": grain}
            trial["roofline.smooth_power"] = {"value": power}
            total = sum(
                fit_class(cls, by_class[cls], trial)[1]
                for cls in DENSE
                if cls in by_class
            )
            grid.append((total, grain, power))
    _, grain, power = min(grid)
    chosen = dict(base)
    chosen["dpu.channel_grain"] = {"value": grain}
    chosen["roofline.smooth_power"] = {"value": power}
    fitted: dict[str, dict[str, float]] = {}
    for cls in CLASS_PARAMETERS:
        group = by_class.get(cls, [])
        if len(group) < MIN_POINTS:
            continue
        fitted[cls], _ = fit_class(cls, group, chosen)
    choice = {
        "channel_grain": grain,
        "smooth_power": power,
        "grid": [{"loss": t, "grain": g, "power": p} for t, g, p in grid],
        "points": {cls: len(group) for cls, group in sorted(by_class.items())},
    }
    return fitted, choice


# =============================================================================
# Step 2: DMA busy time.
# =============================================================================


def _nonnegative_lstsq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least squares with every coefficient at least zero, by dropping the
    most negative column until none is (an active set; small problems)."""
    active = list(range(a.shape[1]))
    while True:
        coef = np.zeros(a.shape[1])
        if active:
            solution, *_ = np.linalg.lstsq(a[:, active], b, rcond=None)
            coef[active] = solution
        negative = [i for i in active if coef[i] < 0]
        if not negative:
            return coef
        active.remove(min(negative, key=lambda i: coef[i]))


#: The DMA groups whose layers pay more per byte past the scratchpad: the
#: spatial layers the sweep shows a knee for (ADR 0045).
SPILL_GROUPS: Final[tuple[str, ...]] = ("spatial",)


def _log_lstsq(a: np.ndarray, measured: np.ndarray, rounds: int = 50) -> np.ndarray:
    """Non negative coefficients ``c`` minimising the squared log ratio of
    ``a @ c`` to ``measured``: relative least squares to start, then Gauss
    Newton steps on the log, each a non negative least squares problem."""
    coef = _nonnegative_lstsq(a / measured[:, None], np.ones(len(measured)))
    for _ in range(rounds):
        predicted = np.maximum(a @ coef, 1e-9)
        target = 1.0 - np.log(predicted / measured)
        step = _nonnegative_lstsq(a / predicted[:, None], target)
        if np.allclose(step, coef, rtol=1e-9, atol=1e-15):
            break
        coef = step
    return coef


def fit_dma(layers: Sequence[SweepLayer]) -> tuple[dict[str, dict[str, float]], float]:
    """Per DMA group ``t0_us``, ``bytes_per_us`` and ``us_per_row``; and the
    weight bandwidth all groups share. Least squared log error."""
    usable = [
        layer
        for layer in layers
        if (layer.busy.get("DMA") or 0.0) > 0 and layer.features
    ]
    groups = list(model.DMA_GROUPS)
    columns = 3 * len(groups) + 2
    rows_a, rows_b = [], []
    capacity = float(ASSUMPTIONS["cmx_bytes"]["value"])
    for layer in usable:
        group = model.DMA_GROUP[layer.cls]
        act, n_rows, weights = model.dma_terms(layer.features)
        row = np.zeros(columns)
        g = groups.index(group)
        row[3 * g : 3 * g + 3] = [1.0, act, n_rows]
        row[-2] = weights
        if group in SPILL_GROUPS:
            row[-1] = model.spill_bytes(layer.features, capacity)
        rows_a.append(row)
        rows_b.append(float(layer.busy["DMA"] or 0.0))
    coef = _log_lstsq(np.array(rows_a), np.array(rows_b))
    fitted: dict[str, dict[str, float]] = {}
    for g, group in enumerate(groups):
        t0, per_byte, per_row = coef[3 * g : 3 * g + 3]
        if not any(model.DMA_GROUP[layer.cls] == group for layer in usable):
            continue
        fitted[group] = {
            "t0_us": float(t0),
            "bytes_per_us": float(1.0 / per_byte) if per_byte > 0 else 1e12,
            "us_per_row": float(per_row),
        }
        if group in SPILL_GROUPS:
            fitted[group]["spill_us_per_byte"] = float(coef[-1])
    weight_rate = float(1.0 / coef[-2]) if coef[-2] > 0 else 1e12
    return fitted, weight_rate


# =============================================================================
# Step 3: wall time.
# =============================================================================


def fit_wall(
    layers: Sequence[SweepLayer], measured: Mapping[str, MeasuredModel]
) -> dict[str, float]:
    """The wall parameters from the sweep models' device times, given their
    layers' measured busy times."""
    by_model: dict[str, list[SweepLayer]] = {}
    for layer in layers:
        by_model.setdefault(layer.model, []).append(layer)
    names = sorted(by_model)
    targets = np.array([measured[n].device_us for n in names])

    def device(values: np.ndarray, name: str) -> float:
        inference, per_layer, dpu, shave, dma = np.exp(values)
        total = inference
        for layer in by_model[name]:
            moved = (layer.busy.get("DMA") or 0.0) / dma
            if layer.exec_type == "DMA":
                own = moved
            else:
                unit = "DPU" if layer.exec_type == "DPU" else "Shave"
                parallel = dpu if unit == "DPU" else shave
                own = max((layer.busy.get(unit) or 0.0) / parallel, moved)
            total += own + per_layer
        return float(total)

    def loss(values: np.ndarray) -> float:
        predicted = np.array([device(values, n) for n in names])
        return float(np.sum(_log_errors(predicted, targets) ** 2))

    start = np.log(np.array([20.0, 1.0, 2.0, 3.0, 2.0]))
    best = nelder_mead(loss, start)
    best = nelder_mead(loss, best, step=0.2)
    return dict(zip(WALL_PARAMETERS, (float(v) for v in np.exp(best)), strict=True))


# =============================================================================
# Hardware properties the sweep shows.
# =============================================================================


def _main_layer(layers: Sequence[SweepLayer], kinds: tuple[str, ...]) -> SweepLayer:
    return next(layer for layer in layers if layer.features.get("kind") in kinds)


def infer_properties(
    layers: Sequence[SweepLayer], result_globs: list[str]
) -> dict[str, dict[str, Any]]:
    """Properties of the NPU (as Intel's compiler drives it) that the sweep
    shows directly, each computed here from the measured layers so that the
    constants file can be regenerated from the committed results (law 3).
    None is read by the form; each is evidence for one of its choices."""
    by_model: dict[str, list[SweepLayer]] = {}
    for layer in layers:
        by_model.setdefault(layer.model, []).append(layer)
    out: dict[str, dict[str, Any]] = {}

    # INT8 against FP16: the same shape quantized, DPU busy of the main layer.
    pairs: list[tuple[str, float]] = []
    for name in sorted(by_model):
        if not name.endswith("_i8"):
            continue
        twin = name[: -len("_i8")] + "_f16"
        if twin not in by_model:
            continue
        kinds = ("Convolution", "GroupConvolution", "MatMul")
        i8 = _main_layer(by_model[name], kinds).busy.get("DPU") or 0.0
        f16 = _main_layer(by_model[twin], kinds).busy.get("DPU") or 0.0
        if i8 > 0 and f16 > 0:
            pairs.append((name, f16 / i8))
    if pairs:
        ratios = [r for _, r in pairs]
        out["inferred.int8_dpu_speedup"] = {
            "value": round(float(np.median(ratios)), 3),
            "unit": "FP16 DPU busy time over INT8, same shape",
            "description": "How much less DPU time the quantized layer takes "
            "(DEVICE_GOPS says 2.0)",
            "evidence": {
                "result_files": result_globs,
                "observation": f"median over {len(pairs)} pairs of a sweep model "
                "and its INT8 twin; range "
                f"{min(ratios):.2f} to {max(ratios):.2f}",
                "pairs": {n: round(r, 3) for n, r in pairs},
            },
        }

    # The spatial DMA knee: DMA time per activation byte of the large spatial
    # layers (without weights to speak of) that fit the scratchpad, against
    # those that do not. Smaller layers are left out: their fixed and per
    # row costs, not their bytes, set their time per byte.
    capacity = float(ASSUMPTIONS["cmx_bytes"]["value"])
    below: list[float] = []
    above: list[float] = []
    largest_below, smallest_above = 0.0, math.inf
    for layer in layers:
        if model.DMA_GROUP[layer.cls] != "spatial" or not layer.features:
            continue
        moved = layer.busy.get("DMA") or 0.0
        act, _, weights = model.dma_terms(layer.features)
        if moved <= 0 or act <= 0 or weights > 0.1 * act:
            continue
        per_mb = moved / (act / 1e6)
        if act < capacity / 2:
            continue
        if act <= capacity:
            below.append(per_mb)
            largest_below = max(largest_below, act)
        else:
            above.append(per_mb)
            smallest_above = min(smallest_above, act)
    if below and above:
        out["inferred.spatial_dma_knee"] = {
            "value": round(float(np.median(above) / np.median(below)), 3),
            "unit": "ratio of DMA us per activation MB above and below cmx_bytes",
            "description": "Spatial layers whose activations exceed the presumed "
            "scratchpad move each byte more slowly: the spill the spatial DMA "
            "group's spill term models",
            "evidence": {
                "result_files": result_globs,
                "observation": f"median {np.median(below):.1f} us per MB over "
                f"{len(below)} spatial layers from half of {capacity:.0f} bytes to "
                f"all of it (largest {largest_below:.0f}), "
                f"{np.median(above):.1f} us per MB "
                f"over {len(above)} above it (smallest {smallest_above:.0f}); "
                "layers whose weights exceed a tenth of their activations left out",
            },
        }

    # Where a multiply of two same shape activations runs.
    placed: dict[str, str] = {}
    for name in sorted(by_model):
        for layer in by_model[name]:
            f = layer.features
            if f.get("kind") == "Multiply" and f.get("broadcast") is False:
                placed[name] = layer.exec_type
    if placed:
        shave = sum(1 for unit in placed.values() if unit == "Shave")
        out["inferred.multiply_on_shave"] = {
            "value": round(shave / len(placed), 3),
            "unit": "fraction of same shape Multiply layers on the SHAVE",
            "description": "Intel's compiler runs an elementwise Multiply of two "
            "activations on the SHAVE, where it runs the same Add on the DPU",
            "evidence": {
                "result_files": result_globs,
                "observation": f"{shave} of {len(placed)} sweep Multiply models",
                "units": placed,
            },
        }
    return out


# =============================================================================
# The constants file and the calibration report.
# =============================================================================

#: The assumptions, each with its source (law 4). ``DEVICE_GOPS`` is the
#: starting assumption for peak throughput, not a measured fact.
ASSUMPTIONS: Final[dict[str, dict[str, Any]]] = {
    "peak_gops_fp16": {
        "value": 25190.4,
        "unit": "GOPS (two operations per multiply accumulate)",
        "source": "driver property",
        "source_detail": "OpenVINO DEVICE_GOPS for f16 on this NPU (spec Section 3, "
        "read 2026-12-22); the peak each dense efficiency is relative to",
        "description": "Peak FP16 throughput of the whole NPU, all tiles",
    },
    "peak_gops_int8": {
        "value": 50380.8,
        "unit": "GOPS (two operations per multiply accumulate)",
        "source": "driver property",
        "source_detail": "OpenVINO DEVICE_GOPS for i8 on this NPU (spec Section 3, "
        "read 2026-12-22)",
        "description": "Peak INT8 throughput of the whole NPU, all tiles",
    },
    "tiles": {
        "value": 3,
        "unit": "tiles",
        "source": "driver property",
        "source_detail": "OpenVINO NPU_MAX_TILES (spec Section 3)",
        "description": "Tiles the peak is shared over; a tile's peak is the "
        "device's over this",
    },
    "cmx_bytes": {
        "value": 4718592,
        "unit": "bytes",
        "source": "press report",
        "source_detail": "4.5 MB scratchpad (spec Section 3); the spatial DMA "
        "group's spill term counts the activation bytes past it, and the sweep's "
        "working sets were chosen around it",
        "description": "Scratchpad (CMX) capacity as reported in the press",
    },
    "shave_count": {
        "value": 6,
        "unit": "SHAVE DSPs",
        "source": "press report",
        "source_detail": "6 SHAVE DSPs (spec Section 3); not read by the form, "
        "whose SHAVE parallelism is calibrated (wall.shave_parallel)",
        "description": "SHAVE DSPs as reported in the press",
    },
}

DESCRIPTIONS: Final[dict[str, str]] = {
    "dpu.channel_grain": "Channel grain the DPU's dense work is padded to",
    "roofline.smooth_power": "Power of the smooth maximum joining a roofline's terms",
    "dma.weight_bytes_per_us": "Bandwidth of a layer's weight transfers",
    "wall.inference_us": "Fixed device time of an inference, outside its layers",
    "wall.layer_us": "Fixed wall time per layer",
    "wall.dpu_parallel": "Effective DPU parallelism of a layer's busy time",
    "wall.shave_parallel": "Effective SHAVE parallelism of a layer's busy time",
    "wall.dma_parallel": "Effective DMA parallelism of a layer's DMA busy time",
}


def _calibrated(
    value: float, unit: str, description: str, files: list[str], method: str,
    n: int, kind: str,
) -> dict[str, Any]:  # fmt: skip
    return {
        "value": value,
        "unit": unit,
        "status": "calibrated",
        "description": description,
        "fit": {"result_files": files, "method": method, "n": n, "kind": kind},
    }


def build_constants(
    compute: Mapping[str, Mapping[str, float]],
    choice: Mapping[str, Any],
    dma: Mapping[str, Mapping[str, float]],
    weight_rate: float,
    wall: Mapping[str, float],
    *,
    result_globs: list[str],
    counts: Mapping[str, int],
    dma_counts: Mapping[str, int],
    models: int,
    inferred: Mapping[str, Mapping[str, Any]],
    device: Mapping[str, Any],
) -> dict[str, Any]:
    """The constants document: assumptions, calibrated constants with their
    fits, and hardware properties inferred from the sweep."""
    table: dict[str, Any] = {}
    for name, entry in ASSUMPTIONS.items():
        table[name] = {**entry, "status": "assumption"}
    dense = sum(counts.get(c, 0) for c in DENSE)
    table["dpu.channel_grain"] = _calibrated(
        float(choice["channel_grain"]), "channels", DESCRIPTIONS["dpu.channel_grain"],
        result_globs, f"grid over {list(GRAINS)}, least squared log error of the "
        "dense classes' DPU busy time", dense, "compute",
    )  # fmt: skip
    table["roofline.smooth_power"] = _calibrated(
        float(choice["smooth_power"]), "dimensionless",
        DESCRIPTIONS["roofline.smooth_power"], result_globs,
        f"grid over {list(POWERS)}, with the grain", dense, "compute",
    )  # fmt: skip
    for cls, parameters in compute.items():
        for parameter, value in parameters.items():
            table[f"{cls}.{parameter}"] = _calibrated(
                value, PARAMETER_UNITS[parameter],
                f"{parameter} of the {cls} class's compute busy time",
                result_globs, "Nelder Mead in log space, least squared log error of "
                "the class's busy time on its own unit", counts.get(cls, 0), "compute",
            )  # fmt: skip
    for group, parameters in dma.items():
        units = {
            "t0_us": "us",
            "bytes_per_us": "bytes per us",
            "us_per_row": "us",
            "spill_us_per_byte": "us per byte past cmx_bytes",
        }
        for parameter, value in parameters.items():
            table[f"dma.{group}.{parameter}"] = _calibrated(
                value, units[parameter],
                f"{parameter} of the {group} group's DMA busy time",
                result_globs, "linear form, no negative terms, least squared log "
                "error over every sweep layer's DMA busy time",
                dma_counts.get(group, 0), "dma",
            )  # fmt: skip
    table["dma.weight_bytes_per_us"] = _calibrated(
        weight_rate, "bytes per us", DESCRIPTIONS["dma.weight_bytes_per_us"],
        result_globs, "the DMA fit, shared by every group", sum(dma_counts.values()),
        "dma",
    )  # fmt: skip
    wall_units = {"wall.inference_us": "us", "wall.layer_us": "us"}
    for name, value in wall.items():
        table[name] = _calibrated(
            value, wall_units.get(name, "parallel units"), DESCRIPTIONS[name],
            result_globs, "Nelder Mead in log space, least squared log error of the "
            "sweep models' device time given their layers' measured busy times",
            models, "wall",
        )  # fmt: skip
    for name, found in inferred.items():
        table[name] = {**found, "status": "inferred"}
    return {
        "schema": model.CONSTANTS_SCHEMA,
        "device": device,
        "settled_clock": (
            "every constant describes the NPU after 20 warmup runs and 2000 ms of "
            "back to back work (ADR 0041); an inference on an idle NPU is slower"
        ),
        "scope": (
            "a model of the blob Intel's NPU compiler made from this project's IR "
            "at -O0; nothing here is credited to this project's passes (law 4)"
        ),
        "constants": table,
    }


def report(
    layers: Sequence[SweepLayer],
    measured: Mapping[str, MeasuredModel],
    inventory: Mapping[str, Any],
    constants: model.Constants,
    choice: Mapping[str, Any],
    result_globs: list[str],
) -> dict[str, Any]:
    """The calibration report: the fit's in sample error per class, per DMA
    group and per sweep model, and how far the sessions agree."""
    busy: dict[str, list[tuple[float, float]]] = {}
    dma: dict[str, list[tuple[float, float]]] = {}
    for layer in layers:
        p = model.predict_layer(
            layer.name, layer.layer_type, layer.exec_type, layer.features, constants
        )
        own = layer.busy.get(layer.exec_type)
        if own:
            busy.setdefault(p.cls, []).append((p.busy_us, own))
        moved = layer.busy.get("DMA")
        if moved:
            dma.setdefault(model.DMA_GROUP[p.cls], []).append((p.dma_us, moved))
    device: dict[str, Any] = {}
    pairs: list[tuple[float, float]] = []
    spread: list[float] = []
    for name, m in sorted(measured.items()):
        recs = records(inventory["models"][name]["layers"])
        total, _ = model.predict_model(
            [(r.name, r.layer_type, r.exec_type, r.features) for r in recs], constants
        )
        pairs.append((total, m.device_us))
        device[name] = {
            "predicted_us": round(total, 4),
            "measured_us": round(m.device_us, 4),
            "measured_us_sessions": [round(v, 4) for v in m.device_us_sessions],
        }
        if len(m.device_us_sessions) > 1:
            low, high = min(m.device_us_sessions), max(m.device_us_sessions)
            spread.append((high - low) / m.device_us * 100.0)
    return {
        "schema": "npu-cost-calibration/1",
        "result_files": result_globs,
        "fit_set": "the sweep only; no suite member is read (law 4)",
        "choice": dict(choice),
        "busy_by_class": {k: error_summary(v) for k, v in sorted(busy.items())},
        "dma_by_group": {k: error_summary(v) for k, v in sorted(dma.items())},
        "device": error_summary(pairs),
        "session_range_pct": (
            {
                "median": float(np.median(spread)),
                "max": float(np.max(spread)),
                "models": len(spread),
            }
            if spread
            else None
        ),
        "models": device,
    }
