# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The cost model's command line.

    python -m npu_cost predict (--ir MODEL.xml | --member NAME --work DIR)
        [--result RESULT.json] [--constants FILE] [--json OUT]
    python -m npu_cost inventory --work DIR --results DIR... --set NAME --out FILE
    python -m npu_cost calibrate --inventory FILE --results DIR... --constants OUT
        --report OUT
    python -m npu_cost validate --inventory FILE --results DIR... --out FILE
        [--constants FILE] [--prediction ID] [--check]

``predict`` prints the predicted busy, DMA and wall time of every layer and
the device time of the whole model, for an OpenVINO IR or a prepared suite
member (``run_benchmarks.py prepare``'s directory). The layers are those
the fusion rules predict from the IR (``npu_cost.inventory``), or with
``--result`` those a measured profile lists, mapped to the IR by name.

``inventory`` maps every model's profiled layers (from latency results, or
the last session of variance results) to its IR and writes the inventory
file. ``calibrate`` fits the constants on the sweep; ``validate`` writes, or
with ``--check`` compares, the validation report. Exit 0 done or equal, 1
a difference or a failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from npu_bench import results

from . import calibrate, data, inventory, model, validate

REPO = Path(__file__).resolve().parents[2]


def _result_paths(directories: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for directory in directories:
        found = directory.resolve().glob("*.json")
        paths += sorted(p for p in found if results.is_result(p))
    return paths


def _profiled_layers(document: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = document["metrics"]
    if document["kind"] == "variance":
        profile = metrics["sessions"][-1]["profile"]
    else:
        profile = metrics["profile"]
    return [
        {
            "name": layer["name"],
            "layer_type": layer["layer_type"],
            "exec_type": layer["exec_type"],
        }
        for layer in profile["layers"]
    ]


def cmd_inventory(args: argparse.Namespace) -> int:
    entries: dict[str, tuple[Path, list[dict[str, Any]]]] = {}
    for path in _result_paths(args.results):
        document = results.load_result(path)
        member = document["cell"]["member"]
        xml = args.work / member / f"{member}.xml"
        entries[member] = (xml, _profiled_layers(document))
    document = data.build_inventory(
        entries,
        set_name=args.set,
        source={
            "layers": ", ".join(
                p.resolve().relative_to(REPO).as_posix() for p in args.results
            ),
            "ir": "each model's OpenVINO IR as npu-compile wrote it (not committed)",
        },
    )
    data.write_json(document, args.out)
    exact = sum(m["comparison"]["exact"] for m in document["models"].values())
    print(f"{len(entries)} models; layer list predicted exactly for {exact}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    inv = data.load_inventory(args.inventory)
    paths = _result_paths(args.results)
    measured = data.measured_models(paths, REPO)
    layers = calibrate.sweep_layers(inv, measured)
    base = {k: {"value": v["value"]} for k, v in calibrate.ASSUMPTIONS.items()}
    compute, choice = calibrate.fit_compute(layers, base)
    dma, weight_rate = calibrate.fit_dma(layers)
    wall = calibrate.fit_wall(layers, measured)
    counts = dict(choice["points"])
    dma_counts: dict[str, int] = {}
    for layer in layers:
        if layer.busy.get("DMA"):
            group = model.DMA_GROUP[layer.cls]
            dma_counts[group] = dma_counts.get(group, 0) + 1
    globs = [p.resolve().relative_to(REPO).as_posix() + "/*.json" for p in args.results]
    first = results.load_result(paths[0])["manifest"]
    device = {
        "architecture": first["device_architecture"],
        "driver_version": first["driver_version"],
        "compiler_type": first["compiler_type"],
        "compiler_version": first["compiler_version"],
        "openvino_version": first["openvino_version"],
    }
    inferred = calibrate.infer_properties(layers, globs)
    document = calibrate.build_constants(
        compute, choice, dma, weight_rate, wall,
        result_globs=globs, counts=counts, dma_counts=dma_counts,
        models=len(measured), inferred=inferred, device=device,
    )  # fmt: skip
    model.validate_constants(document)
    data.write_json(document, args.constants)
    constants = model.Constants(document)
    report = calibrate.report(layers, measured, inv, constants, choice, globs)
    data.write_json(report, args.report)
    print(
        f"{len(measured)} models, {len(layers)} layers; in sample device time "
        f"median {report['device']['median_ape']:.1f} percent"
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    inv = data.load_inventory(args.inventory)
    measured = data.measured_models(_result_paths(args.results), REPO)
    constants = model.load_constants(args.constants)
    report = validate.validate(inv, measured, constants, prediction=args.prediction)
    text = results.dumps(report) + "\n"
    if args.check:
        committed = args.out.read_text(encoding="utf-8")
        if committed != text:
            print(f"{args.out} differs from its recomputation", file=sys.stderr)
            return 1
        print(f"{args.out} is reproduced from the committed data")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(
        f"{len(measured)} members; device time median "
        f"{report['device']['median_ape']:.1f} percent, every layer median "
        f"{report['busy_all_layers']['median_ape']:.1f} percent"
    )
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    if args.ir is not None:
        xml = args.ir
    elif args.member and args.work:
        xml = args.work / args.member / f"{args.member}.xml"
    else:
        print("give --ir, or --member and --work", file=sys.stderr)
        return 1
    graph = inventory.parse_ir(xml)
    if args.result is not None:
        layers = inventory.map_profile(
            graph, _profiled_layers(results.load_result(args.result))
        )
    else:
        layers = inventory.predict_layers(graph)
    constants = model.load_constants(args.constants)
    total, predictions = model.predict_model(
        [(r.name, r.layer_type, r.exec_type, r.features) for r in layers], constants
    )
    for p in predictions:
        print(
            f"{p.name[:48]:48s} {p.layer_type[:20]:20s} {p.exec_type:5s} "
            f"busy {p.busy_us:9.2f} dma {p.dma_us:9.2f} wall {p.wall_us:9.2f} us"
        )
    print(f"device time {total:.1f} us (settled clock, the blob without profiling)")
    if args.json is not None:
        data.write_json(
            {
                "ir": xml.name,
                "layers_from": "profile" if args.result else "fusion rules",
                "device_us": total,
                "layers": [p.as_dict() for p in predictions],
            },
            args.json,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m npu_cost")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict a model's layers and device time")
    p.add_argument("--ir", type=Path)
    p.add_argument("--member")
    p.add_argument("--work", type=Path)
    p.add_argument("--result", type=Path)
    p.add_argument("--constants", type=Path, default=model.CONSTANTS_PATH)
    p.add_argument("--json", type=Path)
    p = sub.add_parser("inventory", help="map profiles to the IR")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("calibrate", help="fit the constants on the sweep")
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--constants", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p = sub.add_parser("validate", help="the error on the suite's profiles")
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--constants", type=Path, default=model.CONSTANTS_PATH)
    p.add_argument("--prediction")
    p.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    handlers = {
        "predict": cmd_predict,
        "inventory": cmd_inventory,
        "calibrate": cmd_calibrate,
        "validate": cmd_validate,
    }
    return int(handlers[args.command](args))


if __name__ == "__main__":
    sys.exit(main())
