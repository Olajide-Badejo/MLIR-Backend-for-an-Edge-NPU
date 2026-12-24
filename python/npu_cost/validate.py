# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The validation of the cost model on the suite's profiles (ADR 0045).

The validation set is the 38 suite members measured at the settled clock
(``experiments/p6/validation``), which no fit ever reads (law 4). Per
profiled layer, joined to the suite inventory by name (D-0086), the
model's busy time on the layer's own engine is compared with the measured
one, and its DMA busy time with the measured DMA busy time; per member,
the model's device time from the IR alone (the inventory's predicted
layers) is compared with the measured device time of the blob without
profiling. Every layer is reported, SHAVE and DMA layers included; a layer
the model cannot place is counted, never dropped.

The report is a pure function of the committed inventory, results and
constants, so CI recomputes it without a device and compares it with the
committed file (`test_cost_model.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from . import model
from .calibrate import ape, error_summary
from .data import BUSY_FIELD, MeasuredModel, records

REPORT_SCHEMA: Final[str] = "npu-cost-validation/1"

#: Rounding of every reported number, so the committed report and CI's
#: recomputation compare as text across platforms.
DIGITS: Final[int] = 6


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, DIGITS)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def validate(
    inventory: Mapping[str, Any],
    measured: Mapping[str, MeasuredModel],
    constants: model.Constants,
    *,
    prediction: str | None = None,
) -> dict[str, Any]:
    """The validation report: per layer type, per class, per member."""
    by_type: dict[str, list[tuple[float, float]]] = {}
    by_class: dict[str, list[tuple[float, float]]] = {}
    dma_by_type: dict[str, list[tuple[float, float]]] = {}
    by_mapping: dict[str, int] = {}
    zero_measured: dict[str, int] = {}
    members: dict[str, Any] = {}
    layers_out: dict[str, list[dict[str, Any]]] = {}
    for name in sorted(measured):
        m = measured[name]
        entry = inventory["models"].get(name)
        if entry is None:
            raise ValueError(f"{name} has no inventory entry")
        recs = {r.name: r for r in records(entry["layers"])}
        rows: list[dict[str, Any]] = []
        for layer_name, layer in m.layers.items():
            record = recs.get(layer_name)
            if record is None:
                raise ValueError(
                    f"{name}: profiled layer {layer_name} is not inventoried"
                )
            by_mapping[record.mapping] = by_mapping.get(record.mapping, 0) + 1
            p = model.predict_layer(
                layer.name,
                layer.layer_type,
                layer.exec_type,
                record.features,
                constants,
            )
            key = f"{layer.layer_type}/{layer.exec_type}"
            measured_busy = layer.busy_us.get(layer.exec_type)
            row = {
                "layer": layer.name,
                "type": key,
                "class": p.cls,
                "mapping": record.mapping,
                "predicted_busy_us": p.busy_us,
                "measured_busy_us": measured_busy,
                "predicted_dma_us": p.dma_us,
                "measured_dma_us": layer.busy_us.get("DMA"),
                "measured_span_us": layer.span_us,
            }
            if measured_busy is not None and measured_busy > 0:
                by_type.setdefault(key, []).append((p.busy_us, measured_busy))
                by_class.setdefault(p.cls, []).append((p.busy_us, measured_busy))
                row["ape"] = ape(p.busy_us, measured_busy)
            else:
                zero_measured[key] = zero_measured.get(key, 0) + 1
            dma = layer.busy_us.get("DMA")
            if dma is not None and dma > 0:
                dma_by_type.setdefault(key, []).append((p.dma_us, dma))
            rows.append(row)
        layers_out[name] = rows
        predicted_layers = records(entry["predicted"])
        from_ir, _ = model.predict_model(
            [(r.name, r.layer_type, r.exec_type, r.features) for r in predicted_layers],
            constants,
        )
        from_profile, _ = model.predict_model(
            [
                (r.name, r.layer_type, r.exec_type, r.features)
                for r in records(entry["layers"])
            ],
            constants,
        )
        members[name] = {
            "measured_device_us": m.device_us,
            "measured_device_us_sessions": m.device_us_sessions,
            "predicted_device_us": from_ir,
            "ape": ape(from_ir, m.device_us),
            "signed_pct": (from_ir - m.device_us) / m.device_us * 100.0,
            "predicted_device_us_from_profiled_layers": from_profile,
            "ape_from_profiled_layers": ape(from_profile, m.device_us),
            "layers_profiled": len(m.layers),
            "layers_predicted_from_ir": len(predicted_layers),
            "result_files": m.result_files,
        }
    report = {
        "schema": REPORT_SCHEMA,
        "prediction_id": prediction,
        "busy_by_layer_type": {k: error_summary(v) for k, v in sorted(by_type.items())},
        "busy_by_class": {k: error_summary(v) for k, v in sorted(by_class.items())},
        "dma_by_layer_type": {
            k: error_summary(v) for k, v in sorted(dma_by_type.items())
        },
        "busy_all_layers": error_summary([p for v in by_type.values() for p in v]),
        "dma_all_layers": error_summary([p for v in dma_by_type.values() for p in v]),
        "measured_zero_busy": dict(sorted(zero_measured.items())),
        "layers_by_mapping": dict(sorted(by_mapping.items())),
        "device": error_summary(
            [
                (v["predicted_device_us"], v["measured_device_us"])
                for v in members.values()
            ]
        ),
        "device_from_profiled_layers": error_summary(
            [
                (v["predicted_device_us_from_profiled_layers"], v["measured_device_us"])
                for v in members.values()
            ]
        ),
        "members": members,
        "layers": layers_out,
    }
    rounded: dict[str, Any] = _round(report)
    return rounded


#: The busy field of each unit, re-exported for the report's readers.
__all__ = ["BUSY_FIELD", "REPORT_SCHEMA", "validate"]
