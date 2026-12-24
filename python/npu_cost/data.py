# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model's data: inventory files and measured layer tables.

An **inventory file** (``experiments/p6/inventory/<set>.json``, schema
``npu-cost-inventory/1``) holds, per model, the layers of its profile
mapped to the IR (`inventory.map_profile`) with their features, the layers
the fusion rules predict from the IR alone (`inventory.predict_layers`),
and how the two differ. It is built from IR files that are never
committed, so the features the model reads are committed instead; a test
that has the tools rebuilds it and checks it is unchanged.

A **layer table** joins measured result files (schema ``npu-result``,
kind ``latency``) with an inventory by layer name, never by position
(D-0086): per layer its measured span and busy times, per model its
device time, each the median over the result's runs, pooled over
sessions by the median of the session medians.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Final

from npu_bench import results

from . import inventory

INVENTORY_SCHEMA: Final[str] = "npu-cost-inventory/1"

#: The busy time of each execution unit, as the result's layer records it.
BUSY_FIELD: Final[dict[str, str]] = {"DPU": "dpu_us", "Shave": "sw_us", "DMA": "dma_us"}


def build_inventory(
    entries: Mapping[str, tuple[Path, Sequence[dict[str, Any]]]],
    *,
    set_name: str,
    source: dict[str, str],
) -> dict[str, Any]:
    """An inventory document from ``{model: (IR .xml, profiled layers)}``."""
    models: dict[str, Any] = {}
    for name in sorted(entries):
        xml, layers = entries[name]
        graph = inventory.parse_ir(xml)
        measured = inventory.map_profile(graph, layers)
        predicted = inventory.predict_layers(graph)
        models[name] = {
            "xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
            "layers": [r.as_dict() for r in measured],
            "predicted": [r.as_dict() for r in predicted],
            "comparison": inventory.compare(predicted, measured),
        }
    return {
        "schema": INVENTORY_SCHEMA,
        "set": set_name,
        "source": source,
        "models": models,
    }


def write_json(document: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")


def load_inventory(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != INVENTORY_SCHEMA:
        raise ValueError(f"{path} is not an {INVENTORY_SCHEMA} file")
    return document


def records(entries: Iterable[dict[str, Any]]) -> list[inventory.LayerRecord]:
    """Layer records back from an inventory file's dictionaries."""
    return [
        inventory.LayerRecord(
            e["name"],
            e["layer_type"],
            e["exec_type"],
            e["mapping"],
            e["node"],
            list(e["fused"]),
            e["features"],
        )
        for e in entries
    ]


# =============================================================================
# Measured tables.
# =============================================================================


@dataclass
class MeasuredLayer:
    name: str
    layer_type: str
    exec_type: str
    span_us: float | None
    busy_us: dict[str, float | None]


@dataclass
class MeasuredModel:
    name: str
    sessions: int
    device_us: float
    device_us_sessions: list[float]
    device_ci95: list[tuple[float, float]]
    layers: dict[str, MeasuredLayer] = field(default_factory=dict)
    result_files: list[str] = field(default_factory=list)


def _layer_medians(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profile = result["metrics"].get("profile")
    if not profile:
        return {}
    if profile.get("layers_aligned_by") != "name":
        raise ValueError(
            f"{result['cell']['name']}: layers not aligned by name (D-0086)"
        )
    return {layer["name"]: layer for layer in profile["layers"]}


def measured_models(paths: Iterable[Path], root: Path) -> dict[str, MeasuredModel]:
    """Latency results grouped by member, pooled over sessions: the median
    of the per session medians, for device time and every layer field."""
    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path in sorted(paths):
        result = results.load_result(path)
        if result["kind"] != "latency":
            continue
        grouped.setdefault(result["cell"]["member"], []).append((path, result))
    out: dict[str, MeasuredModel] = {}
    for member, group in grouped.items():
        device = [r["metrics"]["device_us"]["median"] for _, r in group]
        model = MeasuredModel(
            name=member,
            sessions=len(group),
            device_us=float(median(device)),
            device_us_sessions=[float(d) for d in device],
            device_ci95=[
                (
                    float(r["metrics"]["device_us"]["ci95_low"]),
                    float(r["metrics"]["device_us"]["ci95_high"]),
                )
                for _, r in group
            ],
            result_files=[p.relative_to(root).as_posix() for p, _ in group],
        )
        per_session = [_layer_medians(r) for _, r in group]
        names = list(per_session[-1])
        for name in names:
            present = [s[name] for s in per_session if name in s]
            first = present[0]

            def pooled(key: str, rows: list[dict[str, Any]] = present) -> float | None:
                values = [
                    row[key]["median"] for row in rows if row.get(key) is not None
                ]
                return float(median(values)) if values else None

            model.layers[name] = MeasuredLayer(
                name=name,
                layer_type=first["layer_type"],
                exec_type=first["exec_type"],
                span_us=pooled("duration_us"),
                busy_us={unit: pooled(key) for unit, key in BUSY_FIELD.items()},
            )
        out[member] = model
    return out
