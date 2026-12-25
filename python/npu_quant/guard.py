# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The D-0080 guard: show on the device that a model's quantizers were
applied before any of its numbers is reported (ADR 0050).

D-0080 is the Intel compiler silently dropping a per tensor FakeQuantize
whose input and output ranges are equal, which is the form every activation
quantizer of this project takes (ADR 0038). A dropped quantizer gives a
model that is not INT8, and that may score better than the INT8 model
would. So no INT8 model is reported until these checks pass on it (guard
schema 2; the gate is checks 1, 2, 3 and 5):

1. **The bound check** (ADR 0037): on `regular` inputs, every output element
   of the device is within the INT8 aware tolerance of the reference
   interpreter's run of the quantized module. Measured in P7: on a deep
   network the discrete part of that bound grows layer by layer until it is
   larger than the outputs themselves, so the check is honest and weak, and
   a model with every activation quantizer removed passes it too. It is
   kept, because a device that fails it is wrong.

2. **The differential check**, the one that decides. On `stress` inputs
   (the regular ones times `STRESS_GAIN`, so that every quantizer clamps),
   for each activation quantizer `i` the module without that one quantizer
   is compiled and run on the device too. A quantizer the compiler applied
   adds its rounding and clamping to the device's computation, and removing
   it changes the device's output by about as much as it changes the
   reference's: `ratio_i = |npu_i - npu| / |q_i - q|` near 1. A quantizer
   the compiler dropped would be absent from both blobs, which would then
   compute the same thing: `ratio_i` 0. The check passes when every
   `ratio_i >= DIFFERENTIAL_RATIO` (0.5). **A ratio of 0 is not proof of a
   drop** (D-0100): a quantizer whose effect is sparse rounding reaches
   the outputs only where it tips a later quantizer, which may happen on
   none of the guard's few inputs on the device and on some of them in the
   reference. So a quantizer below the threshold is named **inert on the
   device at the guard's inputs** (`device_inert`), and the gate stays
   red on it: excluding such a build never produced a wrong number. Guard
   reports written before D-0100 call the same list `dropped`;
   `device_inert()` reads either. Whether the pair is in the blob at all
   is a separate question, answered by `presence_check` on many inputs. The direction of the two changes (`cos_i`) is
   reported and not gated on: in a deep network the rounding of a middle
   layer is noise whose realisation differs between the device's f16
   arithmetic and the reference's float64, so the device's change has the
   reference's size and only partly its direction (on `resnet18`, `cos_i`
   between -0.1 and 1 at ratios of 0.9 to 1.2). A quantizer whose removal
   leaves the reference's output on the stress inputs exactly unchanged
   (`|q_i - q| = 0`) may only be saturated there (a squeeze and excitation
   gate pinned at 0 or 1), so it is checked again on the regular inputs
   times 1, 0.5, 0.25 and 2, on the first where the reference sees it
   (`checked_on`); one whose removal changes nothing on any of them (a
   quantizer behind a ReLU that is 0 on every input) is **inert**: applied or not,
   the device computes the quantized model, and it is listed as such. P7
   found a quantizer (`efficientnet_b0`'s `node_mean_11`) that was inert in
   the reference on the stress inputs of one configuration, and one in
   `mobilenet_v3_small` (`node_relu_6`) that was inert on the stress inputs
   and seen on the regular ones, which is why the second look is needed.
   P7 read both as dropped by the compiler (D-0093); P9 showed both are in
   their blobs (D-0100).

3. **The red proof.** A quantize and dequantize pair planted on the first
   output, feeding no int8 op, is the shape the compiler drops (D-0080,
   ADR 0053's control). Compiled into the same model it must show `ratio <
   DIFFERENTIAL_RATIO`: the proof, on the device and on this model, that
   check 2 goes red on a quantizer the compiler drops. Where the compiler
   keeps the planted pair (it did on `inception_block`, whose output is a
   concatenation of convolutions it quantizes), the planted pair is no
   proof, and the doctored model's failing check 4 is the red proof
   instead; one of the two is required.

4. **The attribution check and the doctored model**, reported, not gated
   on. The device's deviation `npu - q` is regressed on all the `u_i = q_i
   - q` at once; a dropped quantizer has a coefficient near 1. The model
   built with `activations=false` (every activation quantizer gone) is run
   too and must fail it. P7 found this check unreliable for a quantizer
   whose effect is small next to the device's f16 arithmetic: on
   `resnet18` at `entropy-symmetric` it gave the classifier's input
   quantizer a coefficient of 0.62, while removing that quantizer changes
   the device's output by 0.95 of the reference's change (applied); and it
   is singular when a quantizer is inert. It is kept as evidence.

5. **The profile**: every op the pass quantized (by its ONNX node name) is a
   layer the device executed, on the DPU. The NPU's profile names each
   layer's type and unit and has no precision field (driver 32.0.100.4841,
   OpenVINO 2026.5.1), so whether the DPU multiplied int8 is not read from
   it; that the quantizers were applied is what checks 2 and 3 show.

This module is the arithmetic and the text edits; `scripts/int8_guard.py`
compiles and runs.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from npu_frontend import refexec, tolerances
from npu_frontend.mlir_reader import Function, Operation

STRESS_GAIN: Final[float] = 4.0
ATTRIBUTION_THRESHOLD: Final[float] = 0.5
OBSERVABLE_STD: Final[float] = 0.125
DIFFERENTIAL_RATIO: Final[float] = 0.5
#: The differential's verdict on one quantizer (D-0100).
VERDICT_APPLIED: Final[str] = "applied"
VERDICT_REFERENCE_INERT: Final[str] = "inert in the reference at the guard's inputs"
VERDICT_DEVICE_INERT: Final[str] = "inert on the device at the guard's inputs"
#: The presence check's verdict on a quantizer inert on the device.
VERDICT_IN_BLOB: Final[str] = "in the blob: the outputs differ on some input"
VERDICT_NOT_DISTINGUISHED: Final[str] = (
    "not distinguished from the blob without it on these inputs"
)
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


# =============================================================================
# Check 2: the differential, and check 3: the planted quantizer.
# =============================================================================


_LOC = re.compile(r'^(#loc\d+) = loc\("([^"]+)"\)$', re.M)


def _locations(text: str) -> dict[str, str]:
    """The `#locN` alias of every named location of a printed module."""
    return {name: alias for alias, name in _LOC.findall(text)}


def remove_pair(text: str, location: str) -> str:
    """The printed module `text` without the activation quantizer whose
    dequantize is named `location`: the dequantize's uses read the
    quantize's input. The text form of `without`, for compiling.

    This project's pass names a pair `<producer>/quantize` and
    `<producer>/dequantize`. A pair imported from a QDQ ONNX model carries
    its two nodes' own names (`quantize_x`, `dequantize_x`), and is found
    from the dequantize: its operand is the quantize."""
    if not location.endswith("/dequantize"):
        return _remove_imported_pair(text, location)
    aliases = _locations(text)
    base = location.removesuffix("/dequantize")
    try:
        qloc, dloc = aliases[f"{base}/quantize"], aliases[location]
    except KeyError as exc:
        raise GuardError(f"no quantizer named {base} in the module") from exc
    quantize = re.search(
        rf"^[ \t]*(%\w+) = npu\.quantize (%\w+) .* loc\({qloc}\)$", text, re.M
    )
    if quantize is None:
        raise GuardError(f"{base}/quantize is not an npu.quantize")
    dequantize = re.search(
        rf"^[ \t]*(%\w+) = npu\.dequantize {re.escape(quantize.group(1))} .* "
        rf"loc\({dloc}\)$",
        text,
        re.M,
    )
    if dequantize is None:
        raise GuardError(f"{location} does not dequantize {base}/quantize")
    return _splice(text, quantize, dequantize)


def _remove_imported_pair(text: str, location: str) -> str:
    """`remove_pair` for a pair named by its ONNX nodes."""
    dloc = _locations(text).get(location)
    if dloc is None:
        raise GuardError(f"no location {location} in the module")
    dequantize = re.search(
        rf"^[ \t]*(%\w+) = npu\.dequantize (%\w+) .* loc\({dloc}\)$", text, re.M
    )
    if dequantize is None:
        raise GuardError(f"{location} is not a dequantize")
    quantize = re.search(
        rf"^[ \t]*({re.escape(dequantize.group(2))}) = npu\.quantize (%\w+) .*$",
        text,
        re.M,
    )
    if quantize is None:
        raise GuardError(f"{location} does not dequantize an npu.quantize")
    return _splice(text, quantize, dequantize)


def _splice(text: str, quantize: re.Match[str], dequantize: re.Match[str]) -> str:
    use = re.compile(re.escape(dequantize.group(1)) + r"\b")
    removed = {quantize.group(0), dequantize.group(0)}
    kept = [
        use.sub(quantize.group(2), line)
        for line in text.splitlines()
        if line not in removed
    ]
    return "\n".join(kept) + "\n"


PLANTED = "planted"


def plant(text: str, scale: float) -> str:
    """`text` with a quantize and dequantize pair (`ui8`, zero point 128,
    `scale`) on the first value the function returns: a quantizer that
    feeds no int8 op, the shape the compiler drops (D-0080)."""
    ret = re.search(r"^([ \t]*)return (%\w+)(.*) : (tensor<[^>]+>)", text, re.M)
    if ret is None or "xf32>" not in ret.group(4):
        raise GuardError("the module's first result is not an f32 tensor")
    indent, value, rest, ttype = ret.groups()
    if rest.strip():
        raise GuardError("planting needs a function with one result")
    qtype = ttype.replace("xf32>", "xui8>")
    attrs = f"{{scales = array<f32: {scale!r}>, zero_points = array<i64: 128>}}"
    planted = (
        f"{indent}%planted_q = npu.quantize {value} {attrs} : {ttype} to {qtype} "
        f'loc("{PLANTED}/quantize")\n'
        f"{indent}%planted_d = npu.dequantize %planted_q {attrs} : {qtype} to {ttype} "
        f'loc("{PLANTED}/dequantize")\n'
        f"{indent}return %planted_d{rest} : {ttype}"
    )
    return text.replace(ret.group(0), planted, 1)


def _effect(reference: np.ndarray, device: np.ndarray) -> dict[str, Any]:
    """How the device's change compares with the reference's."""
    ref_norm = float(np.linalg.norm(reference))
    dev_norm = float(np.linalg.norm(device))
    if ref_norm == 0.0:
        return {
            "reference_effect": 0.0,
            "device_effect": dev_norm,
            "ratio": None,
            "cos": None,
            "inert": True,
        }
    cos = float(reference @ device) / (ref_norm * dev_norm) if dev_norm else 0.0
    return {
        "reference_effect": ref_norm,
        "device_effect": dev_norm,
        "ratio": dev_norm / ref_norm,
        "cos": cos,
        "inert": False,
    }


def differential_check(
    locations: Sequence[str],
    reference_changes: Sequence[np.ndarray],
    device_changes: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Check 2 (module docstring). `reference_changes[i]` is `q_i - q` and
    `device_changes[i]` is `npu_i - npu`, flattened over the stress inputs."""
    rows = []
    for location, reference, device in zip(
        locations, reference_changes, device_changes, strict=True
    ):
        row = {"quantizer": location, **_effect(reference, device)}
        row["applied"] = row["inert"] or bool(row["ratio"] >= DIFFERENTIAL_RATIO)
        row["verdict"] = (
            VERDICT_REFERENCE_INERT
            if row["inert"]
            else (VERDICT_APPLIED if row["applied"] else VERDICT_DEVICE_INERT)
        )
        rows.append(row)
    live = [r for r in rows if not r["inert"]]
    return {
        "quantizers": len(rows),
        "inert": [r["quantizer"] for r in rows if r["inert"]],
        "min_ratio": min((r["ratio"] for r in live), default=None),
        "max_ratio": max((r["ratio"] for r in live), default=None),
        "min_cos": min((r["cos"] for r in live), default=None),
        "device_inert": [r["quantizer"] for r in rows if not r["applied"]],
        "rows": rows,
        "passed": bool(live) and all(r["applied"] for r in rows),
    }


def device_inert(differential: dict[str, Any]) -> list[str]:
    """The quantizers a differential found inert on the device at the
    guard's inputs. Reports written before D-0100 name the list
    `dropped`, a name that claimed more than the check shows."""
    found = differential.get("device_inert", differential.get("dropped"))
    return list(found or [])


#: The inputs `presence_check` compares two blobs on: the guard's regular
#: inputs at these gains, then `PRESENCE_NOISE_SEEDS` seeded normal inputs
#: of standard deviation `PRESENCE_NOISE_STD` (D-0100, the multi input
#: recheck of `experiments/p9/d0093-recheck/`).
PRESENCE_GAINS: Final[tuple[float, ...]] = (0.25, 0.5, 1.0, 2.0, 4.0)
PRESENCE_NOISE_SEEDS: Final[int] = 8
PRESENCE_NOISE_STD: Final[float] = 1.5


def presence_inputs(
    regular: Sequence[Sequence[np.ndarray]],
) -> tuple[list[str], list[list[np.ndarray]]]:
    """The labelled inputs of the presence check, for a single input model."""
    labels, inputs = [], []
    for gain in PRESENCE_GAINS:
        for k, feed in enumerate(regular):
            labels.append(f"input {k} times {gain:g}")
            inputs.append([np.asarray(x * gain, dtype=np.float32) for x in feed])
    shape = regular[0][0].shape
    for seed in range(PRESENCE_NOISE_SEEDS):
        labels.append(f"noise seed {seed}")
        noise = np.random.default_rng(seed).normal(0.0, PRESENCE_NOISE_STD, shape)
        inputs.append([noise.astype(np.float32)])
    return labels, inputs


def presence_check(
    labels: Sequence[str],
    with_pair: Sequence[np.ndarray],
    without_pair: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Is a quantizer that is inert on the device at the guard's inputs in
    the blob at all? `with_pair[k]` and `without_pair[k]` are the device's
    outputs, on input `k`, of the blob compiled with the pair and of the
    blob compiled without it. A compiler that dropped the pair gives two
    blobs that compute the same thing: equal outputs on every input (the
    device is deterministic, ADR 0021). Outputs that differ on any input
    show the pair is in the blob, inert only at the inputs the differential
    used. Equal outputs on every input do not prove a drop either; they are
    reported as not distinguished."""
    rows = [
        {
            "input": label,
            "differ": bool(not np.array_equal(a, b)),
            "device_effect": float(
                np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64))
            ),
        }
        for label, a, b in zip(labels, with_pair, without_pair, strict=True)
    ]
    differ = sum(1 for r in rows if r["differ"])
    return {
        "inputs": len(rows),
        "differ_on": differ,
        "verdict": VERDICT_IN_BLOB if differ else VERDICT_NOT_DISTINGUISHED,
        "rows": rows,
    }


def planted_check(
    reference_change: np.ndarray, device_change: np.ndarray
) -> dict[str, Any]:
    """Check 3: the planted quantizer, which the compiler drops (D-0080),
    must fall below the differential's threshold."""
    row = _effect(reference_change, device_change)
    red = not row["inert"] and row["ratio"] < DIFFERENTIAL_RATIO
    return {**row, "failed_as_required": bool(red)}
