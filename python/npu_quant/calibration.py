# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Activation statistics of a float `npu` module, for the quantization pass.

**The route (ADR 0048).** The statistics are of the values the pass will
quantize, read where the pass reads them: in the verified `npu` module, run
by this project's numpy reference interpreter (`refexec.execute` with an
`observe` callback, float64, no perturbed samples). No other runtime sits
between the statistics and the IR, so there is no name mapping to get
wrong: a value is keyed by its position in the function.

**Keys.** `arg<N>` is the function's N-th argument; `op:<I>` is the result
of the I-th operation of the function body in program order, counting
every op, constants included. The pass walks the same body in the same
order and refuses a file whose op count, producer names or tensor types do
not match its module, so a statistics file cannot be applied to another
model, or to the same model imported differently.

**Which values.** The pass's INT8 policy (ADR 0049) quantizes the input of
every `npu.conv2d` (dense, grouped and depthwise) and the left operand of
every `npu.matmul` whose right operand is an `npu.constant`. `quantizable`
lists exactly those values; the pass refuses a module with one missing.

**Two passes over the inputs.** The first records each value's minimum and
maximum; the second fills the signed histogram over `[min, max]` and the
absolute one over `[0, max |x|]` (`methods.BINS` bins each). Every
configuration's parameters are then computed from the histograms and
written beside them, so the pass does no arithmetic of its own on
activations and the file says, in numbers, what each configuration chose.

**Determinism.** The same module, inputs and settings give the same file,
byte for byte: the interpreter is float64 numpy, the histograms are integer
counts, the searches break ties by a stated order, and the JSON is written
with sorted keys and Python's shortest round trip floats.
`test_quantization_calibration.py` runs it twice and compares the bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from npu_frontend import refexec
from npu_frontend.mlir_reader import Function, TensorType

from . import methods

SCHEMA: Final[str] = "npu-calibration/1"


class StatisticsFileError(ValueError):
    """A statistics file that does not say what this module needs."""


@dataclass
class Site:
    """One value the pass quantizes, and the ops that read it quantized."""

    key: str
    name: str
    producer: str
    tensor: TensorType
    consumers: list[str] = field(default_factory=list)


def _keys(function: Function) -> dict[str, tuple[str, str]]:
    """SSA name to (key, producer) for every argument and op result."""
    keys = {
        name: (f"arg{index}", "argument")
        for index, (name, _) in enumerate(function.arguments)
    }
    for index, operation in enumerate(function.operations):
        keys[operation.result] = (f"op:{index}", f"npu.{operation.name}")
    return keys


def quantizable(function: Function) -> dict[str, Site]:
    """The values the INT8 policy quantizes, by key, in first use order."""
    keys = _keys(function)
    producers = {op.result: op for op in function.operations}
    types = dict(function.arguments) | {
        op.result: op.result_type for op in function.operations
    }
    sites: dict[str, Site] = {}
    for index, operation in enumerate(function.operations):
        if operation.name == "conv2d":
            value = operation.operands[0]
        elif operation.name == "matmul":
            rhs = producers.get(operation.operands[1])
            if rhs is None or rhs.name != "constant":
                continue
            value = operation.operands[0]
        else:
            continue
        key, producer = keys[value]
        site = sites.setdefault(key, Site(key, value, producer, types[value]))
        site.consumers.append(f"op:{index} npu.{operation.name} {operation.location}")
    return sites


def collect(
    function: Function,
    inputs: Callable[[], Iterable[Sequence[np.ndarray]]],
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, methods.Statistics]:
    """The statistics of every quantizable value over `inputs()`, which is
    called twice and must give the same inputs both times."""
    sites = quantizable(function)
    by_name = {site.name: site.key for site in sites.values()}
    low: dict[str, float] = {}
    high: dict[str, float] = {}

    def extremes(name: str, value: np.ndarray) -> None:
        key = by_name.get(name)
        if key is None:
            return
        lo, hi = float(np.min(value)), float(np.max(value))
        low[key] = min(low.get(key, lo), lo)
        high[key] = max(high.get(key, hi), hi)

    count = 0
    for count, feed in enumerate(inputs(), start=1):
        refexec.execute(function, list(feed), samples=0, observe=extremes)
        if progress and count % 25 == 0:
            progress(f"range pass: {count} inputs")
    if count == 0:
        raise StatisticsFileError("calibration needs at least one input")
    missing = [key for key in sites if key not in low]
    if missing:
        raise StatisticsFileError(f"values never computed: {missing}")

    signed = {key: np.zeros(methods.BINS, dtype=np.int64) for key in sites}
    absolute = {key: np.zeros(methods.BINS, dtype=np.int64) for key in sites}

    def fill(name: str, value: np.ndarray) -> None:
        key = by_name.get(name)
        if key is None:
            return
        signed[key] += methods.histogram(value, low[key], high[key])
        top = max(abs(low[key]), abs(high[key]))
        absolute[key] += methods.histogram(np.abs(value), 0.0, top)

    second = 0
    for second, feed in enumerate(inputs(), start=1):
        refexec.execute(function, list(feed), samples=0, observe=fill)
        if progress and second % 25 == 0:
            progress(f"histogram pass: {second} inputs")
    if second != count:
        raise StatisticsFileError(
            f"the inputs gave {count} items, then {second}: not the same inputs"
        )
    return {
        key: methods.statistics_from(low[key], high[key], signed[key], absolute[key])
        for key in sites
    }


def document(
    model: str,
    function: Function,
    module_generic: str,
    statistics: dict[str, methods.Statistics],
    source: dict[str, Any],
) -> dict[str, Any]:
    """The statistics file: provenance, every value's statistics, and the
    parameters of every configuration."""
    sites = quantizable(function)
    values = []
    for key, site in sites.items():
        stats = statistics[key]
        values.append(
            {
                "key": key,
                "producer": site.producer,
                "shape": list(site.tensor.shape),
                "element_type": site.tensor.element_type,
                "consumers": site.consumers,
                "min": stats.minimum,
                "max": stats.maximum,
                "signed_histogram": [int(c) for c in stats.signed.counts],
                "absolute_histogram": [int(c) for c in stats.absolute.counts],
                "parameters": {
                    config: methods.configure(stats, config).as_json()
                    for config in methods.CONFIGS
                },
            }
        )
    return {
        "schema": SCHEMA,
        "model": model,
        "module": {
            "generic_sha256": hashlib.sha256(
                module_generic.encode("utf-8")
            ).hexdigest(),
            "operations": len(function.operations),
            "arguments": len(function.arguments),
        },
        "source": source,
        "settings": {
            "bins": methods.BINS,
            "percentile": methods.PERCENTILE,
            "mse_steps": methods.MSE_STEPS,
            "kl_asymmetric_steps": methods.KL_ASYMMETRIC_STEPS,
            "min_range": methods.MIN_RANGE,
            "configs": list(methods.CONFIGS),
            "weights": "per output channel, symmetric, int8, computed by the pass",
        },
        "values": values,
    }


def dumps(doc: dict[str, Any]) -> str:
    """The file's bytes: sorted keys, no spaces inside histograms, one value
    per line so a diff stays readable."""
    head = {k: v for k, v in doc.items() if k != "values"}
    lines = ["{"]
    for key in sorted(head):
        lines.append(f"  {json.dumps(key)}: {json.dumps(head[key], sort_keys=True)},")
    lines.append('  "values": [')
    entries = [
        "    " + json.dumps(v, sort_keys=True, separators=(",", ":"))
        for v in doc["values"]
    ]
    lines.append(",\n".join(entries))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(doc), encoding="utf-8", newline="\n")


def load(path: Path) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise StatisticsFileError(f"{path} is not {SCHEMA}")
    return doc


def recompute(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every value's parameters recomputed from its committed histograms: what
    a check compares with the parameters the file states."""
    out: dict[str, dict[str, Any]] = {}
    for value in doc["values"]:
        stats = methods.statistics_from(
            value["min"],
            value["max"],
            value["signed_histogram"],
            value["absolute_histogram"],
        )
        out[value["key"]] = {
            config: methods.configure(stats, config).as_json()
            for config in methods.CONFIGS
        }
    return out
