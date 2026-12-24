# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The D-0080 guard: show on the device that a model's quantizers were
applied before any of its numbers is reported (ADR 0050).

D-0080 is the Intel compiler silently dropping a per tensor FakeQuantize
whose input and output ranges are equal, which is the form every activation
quantizer of this project takes (ADR 0038). A dropped quantizer gives a
model that is not INT8, and that may score better than the INT8 model
would. So no INT8 model is reported until four checks pass on it:

1. **The bound check** (ADR 0037): on `regular` inputs, every output element
   of the device is within the INT8 aware tolerance of the reference
   interpreter's run of the quantized module. Measured in P7: on a deep
   network the discrete part of that bound grows layer by layer until it is
   larger than the outputs themselves, so the check is honest and weak, and
   a model with every activation quantizer removed passes it too. It is
   kept, because a device that fails it is wrong, and it is not what makes
   the guard able to fail.

2. **The attribution check**, which is. On `stress` inputs (the regular
   ones times `STRESS_GAIN`, so that every quantizer clamps), the reference
   computes the quantized module's output `q`, and for each activation
   quantizer `i` the output `q_i` of the same module with only that
   quantizer removed; `u_i = q_i - q` is what dropping it would do to the
   output. The device's deviation `r = npu - q` is regressed on all the
   `u_i` at once (least squares), giving one coefficient `c_i` per
   quantizer with its standard error from the residual. A device that
   applied quantizer `i` has `c_i` near 0; one that dropped it has `c_i`
   near 1. The check passes when every `|c_i| < ATTRIBUTION_THRESHOLD`
   (0.5) and every standard error is below `OBSERVABLE_STD` (0.125, so that
   0 and 1 are each four standard errors from the threshold). A quantizer
   whose removal the outputs cannot show (`std >= OBSERVABLE_STD`) fails
   the check: it cannot be shown applied.

3. **The doctored model fails.** The same model built with
   `activations=false` (weights and biases quantized as before, every
   activation quantizer gone), compiled and run on the device, must fail
   check 2. This is the proof, on every model, that the guard can go red on
   it. Its coefficients are near 1 when the quantizers' effects add up
   linearly; where they do not (removing all of them is not the sum of
   removing each), the fit leaves a large residual and the standard errors
   grow, and the check fails on those instead. Either way the doctored
   output's distance to the all removed reference is reported beside its
   distance to the quantized one.

4. **The profile**: every op the pass quantized (by its ONNX node name) is a
   layer the device executed, on the DPU. The NPU's profile names each
   layer's type and unit and has no precision field (driver 32.0.100.4841,
   OpenVINO 2026.5.1), so whether the DPU multiplied int8 is not read from
   it; that the quantizers were applied is what checks 2 and 3 show.

This module is the arithmetic; `scripts/int8_guard.py` compiles and runs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from npu_frontend import refexec, tolerances
from npu_frontend.mlir_reader import Function, Operation

STRESS_GAIN: Final[float] = 4.0
ATTRIBUTION_THRESHOLD: Final[float] = 0.5
OBSERVABLE_STD: Final[float] = 0.125
#: The profile layer types an INT8 op of the pass may lower to.
QUANTIZED_LAYER_TYPES: Final[frozenset[str]] = frozenset(
    {"Convolution", "GroupConvolution", "MatMul"}
)


class GuardError(RuntimeError):
    """The guard cannot be computed (not: the guard failed)."""


@dataclass(frozen=True)
class Quantizer:
    """One activation quantizer pair of a quantized module."""

    quantize: str
    dequantize: str
    location: str


def activation_quantizers(function: Function) -> list[Quantizer]:
    """Every `npu.quantize` followed by an `npu.dequantize`, in program order."""
    producers = {op.result: op for op in function.operations}
    pairs = []
    for op in function.operations:
        if op.name != "dequantize":
            continue
        source = producers.get(op.operands[0])
        if source is not None and source.name == "quantize":
            pairs.append(Quantizer(source.result, op.result, op.location))
    return pairs


def quantized_ops(function: Function) -> list[Operation]:
    """The convolutions and matmuls whose weights the pass quantized: their
    second operand is an `npu.dequantize` of a constant."""
    producers = {op.result: op for op in function.operations}
    found = []
    for op in function.operations:
        if op.name not in ("conv2d", "matmul") or len(op.operands) < 2:
            continue
        weights = producers.get(op.operands[1])
        if weights is not None and weights.name == "dequantize":
            source = producers.get(weights.operands[0])
            if source is not None and source.name == "constant":
                found.append(op)
    return found


def without(function: Function, removed: Sequence[Quantizer]) -> Function:
    """`function` with the given activation quantizers removed: each
    dequantize's uses read the quantize's float input instead."""
    rename = {}
    dropped = set()
    producers = {op.result: op for op in function.operations}
    for pair in removed:
        rename[pair.dequantize] = producers[pair.quantize].operands[0]
        dropped |= {pair.quantize, pair.dequantize}
    operations = [
        dataclasses.replace(op, operands=[rename.get(o, o) for o in op.operands])
        for op in function.operations
        if op.result not in dropped
    ]
    return Function(
        list(function.arguments),
        operations,
        [rename.get(r, r) for r in function.results],
    )


def exact_outputs(
    function: Function, feeds: Sequence[Sequence[np.ndarray]]
) -> np.ndarray:
    """Every output of every feed, exact, flattened and concatenated."""
    parts = []
    for feed in feeds:
        for result in refexec.execute(function, list(feed), samples=0):
            parts.append(np.asarray(result.value, dtype=np.float64).ravel())
    return np.concatenate(parts)


def flatten(outputs: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(o, dtype=np.float64).ravel() for feed in outputs for o in feed]
    )


# =============================================================================
# Check 1: the bound.
# =============================================================================


def bound_check(
    function: Function,
    feeds: Sequence[Sequence[np.ndarray]],
    device: Sequence[Sequence[np.ndarray]],
) -> dict[str, Any]:
    """The largest ratio of the device's error to the INT8 aware tolerance
    (ADR 0037) per input; passes when no ratio exceeds 1."""
    ratios, widths = [], []
    for feed, outputs in zip(feeds, device, strict=True):
        references = refexec.execute(function, list(feed), arithmetic=tolerances.NPU_O0)
        worst = 0.0
        for reference, actual in zip(references, outputs, strict=True):
            error = np.abs(np.asarray(actual, np.float64) - reference.value)
            tolerance = np.maximum(reference.tolerance, np.finfo(np.float64).tiny)
            worst = max(worst, float(np.max(error / tolerance)))
            scale = float(np.max(np.abs(reference.value))) or 1.0
            widths.append(float(np.median(reference.tolerance)) / scale)
        ratios.append(worst)
    return {
        "max_ratio_per_input": ratios,
        "median_tolerance_over_max_output": float(np.median(widths)),
        "passed": bool(max(ratios) <= 1.0),
    }


# =============================================================================
# Check 2: attribution.
# =============================================================================


@dataclass
class Attribution:
    """What the stress references of one quantized module say."""

    quantizers: list[Quantizer]
    reference: np.ndarray
    directions: np.ndarray
    """`u_i` as columns."""
    all_removed: np.ndarray
    """The output with every activation quantizer removed."""


def attribution_references(
    function: Function, stress: Sequence[Sequence[np.ndarray]]
) -> Attribution:
    """The reference outputs check 2 needs; independent of the device."""
    pairs = activation_quantizers(function)
    if not pairs:
        raise GuardError("the module has no activation quantizer to attribute")
    reference = exact_outputs(function, stress)
    columns = [exact_outputs(without(function, [p]), stress) - reference for p in pairs]
    removed = exact_outputs(without(function, pairs), stress)
    return Attribution(pairs, reference, np.stack(columns, axis=1), removed)


def attribute(refs: Attribution, device: np.ndarray) -> dict[str, Any]:
    """Check 2 on one device output (module docstring)."""
    deviation = device - refs.reference
    u = refs.directions
    coefficients, _, rank, _ = np.linalg.lstsq(u, deviation, rcond=None)
    residual = deviation - u @ coefficients
    dof = max(len(deviation) - u.shape[1], 1)
    sigma2 = float(residual @ residual) / dof
    gram = u.T @ u
    try:
        covariance = sigma2 * np.linalg.inv(gram)
        std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except np.linalg.LinAlgError:
        std = np.full(u.shape[1], np.inf)
    if rank < u.shape[1]:
        std = np.full(u.shape[1], np.inf)
    rows: list[dict[str, Any]] = [
        {
            "quantizer": pair.location,
            "c": float(c),
            "std": float(s),
            "effect_norm": float(np.linalg.norm(u[:, i])),
        }
        for i, (pair, c, s) in enumerate(
            zip(refs.quantizers, coefficients, std, strict=True)
        )
    ]
    distance = float(np.linalg.norm(deviation))
    to_removed = float(np.linalg.norm(device - refs.all_removed))
    effect_all = float(np.linalg.norm(refs.all_removed - refs.reference))
    applied = all(abs(r["c"]) < ATTRIBUTION_THRESHOLD for r in rows)
    observable = all(r["std"] < OBSERVABLE_STD for r in rows)
    return {
        "quantizers": len(rows),
        "rank": int(rank),
        "residual_sigma": float(np.sqrt(sigma2)),
        "max_abs_c": float(max(abs(r["c"]) for r in rows)),
        "min_c": float(min(r["c"] for r in rows)),
        "max_std": float(max(r["std"] for r in rows)),
        "unobservable": [r["quantizer"] for r in rows if r["std"] >= OBSERVABLE_STD],
        "dropped": [
            r["quantizer"] for r in rows if abs(r["c"]) >= ATTRIBUTION_THRESHOLD
        ],
        "distance_to_quantized": distance,
        "distance_to_all_removed": to_removed,
        "effect_of_removing_all": effect_all,
        "rows": rows,
        "passed": bool(applied and observable),
    }


# =============================================================================
# Check 4: the profile.
# =============================================================================


def profile_check(
    function: Function, layers: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Every quantized op a DPU layer of a contraction type.

    A layer is found by the op's ONNX node name, which the serializer gives
    it. The compiler renames a layer it fuses with a following op (a
    convolution and the Multiply after it becomes `Multiply_<n>`, as the
    FP16 profile of `resnet_block` already shows), so an op whose name is
    not in the profile is matched, in order, to a contraction layer whose
    name is no quantized op's; `matched_by` says which.
    """
    by_name = {layer["name"]: layer for layer in layers}
    ops = quantized_ops(function)
    names = {op.location for op in ops}
    spare = [
        layer
        for layer in layers
        if layer["layer_type"] in QUANTIZED_LAYER_TYPES and layer["name"] not in names
    ]
    rows = []
    for op in ops:
        layer = by_name.get(op.location)
        matched_by = "name"
        if layer is None and spare:
            layer, matched_by = spare.pop(0), "a renamed contraction layer"
        rows.append(
            {
                "op": f"npu.{op.name}",
                "name": op.location,
                "layer": layer["name"] if layer else None,
                "matched_by": matched_by if layer else None,
                "layer_type": layer["layer_type"] if layer else None,
                "exec_type": layer["exec_type"] if layer else None,
                "precision": None,
                "precision_null_reason": (
                    "the NPU profile has no precision field: name, type, unit, "
                    "status and times only"
                ),
            }
        )
    missing = [r["name"] for r in rows if r["layer_type"] is None]
    off_dpu = [
        r["name"]
        for r in rows
        if r["layer_type"] is not None
        and (r["exec_type"] != "DPU" or r["layer_type"] not in QUANTIZED_LAYER_TYPES)
    ]
    quantizer_layers = [
        {"name": layer["name"], "exec_type": layer["exec_type"]}
        for layer in layers
        if layer["layer_type"] == "FakeQuantize"
    ]
    return {
        "quantized_ops": len(rows),
        "present_on_dpu": len(rows) - len(missing) - len(off_dpu),
        "missing": missing,
        "not_a_dpu_contraction": off_dpu,
        "fake_quantize_layers": quantizer_layers,
        "rows": rows,
        "passed": not missing and not off_dpu,
    }
