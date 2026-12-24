#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cross-check against Intel's VPUNN cost model (ADR 0047).

    python scripts/intel_crosscheck.py --xcheck EXE --model FILE.vpunn
        --vpunn-commit SHA --work DIR [--out experiments/p6/intel_crosscheck.json]

For every DPU layer of the validation report
(`experiments/p6/validation_error.json`) that VPUNN's layer API can
describe (a convolution, a depthwise convolution, a MatMul as the 1x1
convolution the compiler makes of it, an elementwise Add or Multiply, a
pool), writes its geometry from the suite IR in ``--work`` (prepare's
directory: the IRs are not committed), asks the VPUNN tool
(`scripts/vpunn_xcheck`, built against Intel's repository outside this
tree) for its DPU cycles on ``VPUDevice::NPU_5_0`` with one tile and with
three, and writes, per layer, VPUNN's time, this project's predicted busy
time and the measured DPU busy time, with the median absolute percent
error of each per class. A layer VPUNN cannot describe is listed with the
reason, never dropped. VPUNN predicts the cycles of the DPU at its
default clock (``get_dpu_fclk``); the measured busy time is the
profiler's sum over the layer's tasks and tiles, so VPUNN's one tile time
is the like for like figure.

Exit status: 0 written; 1 a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import results  # noqa: E402
from npu_cost import calibrate, data, inventory  # noqa: E402

SCHEMA = "npu-cost-intel-crosscheck/1"
VPUNN_URL = "https://github.com/intel/npu-nn-cost-model"
TOOL_SOURCE = REPO / "scripts" / "vpunn_xcheck" / "xcheck.cpp"
TIMEOUT_S = 600
COMPARED = (
    "conv",
    "conv_int8",
    "depthwise",
    "matmul",
    "matmul_int8",
    "eltwise",
    "eltwise_const",
    "eltwise_broadcast",
    "pool",
)


def _ints(text: str | None) -> list[int]:
    return [int(v) for v in (text or "").replace(" ", "").split(",") if v]


def _hw(dims: list[int]) -> tuple[int, int, int]:
    """(width, height, channels) of an activation, NCHW or a row matrix."""
    if len(dims) == 4:
        return dims[3], dims[2], dims[1]
    if len(dims) == 3:
        return 1, dims[0] * dims[1], dims[2]
    if len(dims) == 2:
        return 1, dims[0], dims[1]
    raise ValueError(f"no geometry for {dims}")


def describe(
    graph: inventory.Graph, record: inventory.LayerRecord, cls: str
) -> tuple[str | None, str]:
    """VPUNN's input line for a layer, or None and the reason."""
    f = record.features or {}
    node = graph.by_name[record.node or ""]
    dtype = "int8" if f.get("precision") == "int8" else "fp16"
    tensors = f.get("tensors", [])
    outs = [t["dims"] for t in tensors if t["role"] == "out"]
    ins = [t["dims"] for t in tensors if t["role"] == "in"]
    if cls in ("conv", "conv_int8", "depthwise"):
        if any(d > 1 for d in _ints(node.data.get("dilations"))):
            return None, "a dilated convolution: VPUNN's layer has no dilation"
        if f["groups"] > 1 and not f["depthwise"]:
            return None, "a grouped convolution that is not depthwise"
        begin = _ints(node.data.get("pads_begin")) or [0, 0]
        end = _ints(node.data.get("pads_end")) or [0, 0]
        op = "dw" if f["depthwise"] else "conv"
        geometry = [f["w"], f["h"], f["cin"], f["wo"], f["ho"], f["cout"]]
        geometry += [f["kh"], f["kw"], f["stride"], f["stride"]]
        geometry += [begin[0], end[0], begin[1], end[1]]
    elif cls in ("matmul", "matmul_int8"):
        # The compiler makes a MatMul a 1x1 convolution over its rows.
        op = "conv"
        geometry = [1, f["m"], f["k"], 1, f["m"], f["n"], 1, 1, 1, 1, 0, 0, 0, 0]
    elif cls.startswith("eltwise"):
        op = "add" if f["kind"] == "Add" else "mul"
        w, h, c = _hw(outs[0])
        geometry = [w, h, c, w, h, c, 1, 1, 1, 1, 0, 0, 0, 0]
    elif cls == "pool":
        op = "maxpool" if record.layer_type == "MaxPool" else "avgpool"
        w, h, c = _hw(ins[0])
        wo, ho, co = _hw(outs[0])
        if f["kind"] == "ReduceMean":
            kernel, strides, begin, end = [h, w], [1, 1], [0, 0], [0, 0]
        else:
            kernel = _ints(node.data.get("kernel"))
            strides = _ints(node.data.get("strides")) or [1, 1]
            begin = _ints(node.data.get("pads_begin")) or [0, 0]
            end = _ints(node.data.get("pads_end")) or [0, 0]
        geometry = [w, h, c, wo, ho, co, kernel[0], kernel[1], strides[0]]
        geometry += [strides[1], begin[0], end[0], begin[1], end[1]]
    else:
        return None, f"class {cls} is not compared"
    return f"{op} {dtype} " + " ".join(str(int(v)) for v in geometry), ""


def _parse(text: str) -> tuple[float, dict[str, list[Any]]]:
    mhz = 0.0
    out: dict[str, list[Any]] = {}
    for line in text.splitlines():
        if line.startswith("# dpu_fclk_mhz"):
            mhz = float(line.split()[2])
            continue
        words = line.split()
        if not words or words[0] == "BAD":
            continue
        values: list[Any] = []
        rest = words[1:]
        while rest:
            if rest[0].startswith("ERR:"):
                values.append(rest[0][4:])
                rest = rest[1:]
            else:
                values.append(float(rest[1]))
                rest = rest[2:]
        out[words[0]] = values
    return mhz, out


def _summary(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    return calibrate.error_summary(pairs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--xcheck", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vpunn-commit", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--validation", type=Path, default=REPO / "experiments/p6/validation_error.json"
    )
    parser.add_argument(
        "--inventory", type=Path, default=REPO / "experiments/p6/inventory/suite.json"
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments/p6/intel_crosscheck.json"
    )
    args = parser.parse_args(argv)
    report = json.loads(args.validation.read_text(encoding="utf-8"))
    inv = data.load_inventory(args.inventory)
    lines: list[str] = []
    rows: list[dict[str, Any]] = []
    for member in sorted(report["layers"]):
        graph = inventory.parse_ir(args.work / member / f"{member}.xml")
        recs = {r.name: r for r in data.records(inv["models"][member]["layers"])}
        for row in report["layers"][member]:
            if not row["type"].endswith("/DPU"):
                continue
            record = recs[row["layer"]]
            entry = {
                "member": member,
                "layer": row["layer"],
                "class": row["class"],
                "measured_busy_us": row["measured_busy_us"],
                "predicted_busy_us": row["predicted_busy_us"],
            }
            if record.node is None or row["class"] not in COMPARED:
                entry["not_compared"] = f"class {row['class']} is not compared"
            else:
                line, reason = describe(graph, record, row["class"])
                if line is None:
                    entry["not_compared"] = reason
                else:
                    entry["id"] = f"L{len(lines)}"
                    entry["vpunn_input"] = line
                    lines.append(f"{entry['id']} {line}")
            rows.append(entry)
    run = subprocess.run(
        [str(args.xcheck), str(args.model)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )
    if run.returncode != 0:
        print(run.stderr, file=sys.stderr)
        return 1
    mhz, answers = _parse(run.stdout)
    by_class_vpunn: dict[str, list[tuple[float, float]]] = {}
    by_class_ours: dict[str, list[tuple[float, float]]] = {}
    by_class_vpunn3: dict[str, list[tuple[float, float]]] = {}
    for entry in rows:
        if "id" not in entry:
            continue
        one, three = answers.get(entry.pop("id"), ["no answer", "no answer"])
        entry["vpunn_us_1_tile"] = one if isinstance(one, float) else None
        entry["vpunn_us_3_tiles"] = three if isinstance(three, float) else None
        if not isinstance(one, float):
            entry["not_compared"] = f"VPUNN: {one}"
            continue
        measured = entry["measured_busy_us"]
        if not measured:
            entry["not_compared"] = "no measured DPU busy time"
            continue
        cls = entry["class"]
        by_class_vpunn.setdefault(cls, []).append((one, measured))
        by_class_ours.setdefault(cls, []).append((entry["predicted_busy_us"], measured))
        if isinstance(three, float):
            by_class_vpunn3.setdefault(cls, []).append((3.0 * three, measured))
    every = sorted(by_class_vpunn)
    sha, dirty = results.git_state(REPO)
    document = {
        "schema": SCHEMA,
        "manifest": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "vpunn_repository": VPUNN_URL,
            "vpunn_commit": args.vpunn_commit,
            "vpunn_licence": "Apache-2.0",
            "vpunn_device": "NPU_5_0",
            "vpunn_model_file": args.model.name,
            "vpunn_model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "vpunn_dpu_clock_mhz": mhz,
            "tool_source_sha256": hashlib.sha256(TOOL_SOURCE.read_bytes()).hexdigest(),
            "validation_report": args.validation.resolve().relative_to(REPO).as_posix(),
        },
        "comparison": (
            "per DPU layer of the validation: VPUNN's DPU time with one tile "
            "(cycles over its default DPU clock) and this project's predicted busy "
            "time, each against the measured DPU busy time (the profiler's sum over "
            "the layer's tasks and tiles); and VPUNN's three tile time times three"
        ),
        "by_class": {
            cls: {
                "vpunn_1_tile": _summary(by_class_vpunn[cls]),
                "vpunn_3_tiles_times_3": _summary(by_class_vpunn3.get(cls, [])),
                "this_model": _summary(by_class_ours[cls]),
            }
            for cls in every
        },
        "all_compared": {
            "vpunn_1_tile": _summary([p for c in every for p in by_class_vpunn[c]]),
            "vpunn_3_tiles_times_3": _summary(
                [p for c in every for p in by_class_vpunn3.get(c, [])]
            ),
            "this_model": _summary([p for c in every for p in by_class_ours[c]]),
        },
        "not_compared": len([r for r in rows if "not_compared" in r]),
        "layers": rows,
    }
    data.write_json(document, args.out)
    compared = sum(len(v) for v in by_class_vpunn.values())
    print(f"{compared} layers compared, {document['not_compared']} not")
    return 0


if __name__ == "__main__":
    sys.exit(main())
