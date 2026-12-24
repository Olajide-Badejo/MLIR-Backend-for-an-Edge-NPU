# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Signal to quantization noise ratios of P7's INT8 models.

    python scripts/sqnr.py computed --work <dir> [--members a,b]
    python scripts/sqnr.py device --work <dir> --headline experiments/p7/headline.json \\
        [--nncf <dir>] [--members a,b]

`computed` (no device): the reference interpreter runs the float module
and each of the eight quantized modules exactly, in float64, on the SQNR
inputs, and writes per member the SQNR of the output for every
configuration and of every quantized op's output (by its ONNX node name)
for every configuration. `SQNR = 10 log10(sum x^2 / sum (x_q - x)^2)`, `x`
the float module's value. Writes `experiments/p7/sqnr/<member>.json`.

`device`: the NPU runs this project's FP16 build, the headline INT8 build
(refused without a passing guard report for its blob) and, for the trained
members, NNCF's model, on the same inputs; each output's SQNR against the
float module's exact output is added to the member's file under `device`.

The SQNR inputs are none the calibration saw: for a trained member, 16
images of the Imagenette selection split (positions 0, 32, ..., 480), for
a synthetic one, seeded inputs 8000 to 8015 (calibration uses 7000 to
7063, the guard 1 to 4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_bench.results import git_state  # noqa: E402
from npu_compile.pipeline import Quantization, build_ir, sha256_file  # noqa: E402
from npu_frontend import refexec  # noqa: E402
from npu_frontend.mapping_cases import seeded_inputs  # noqa: E402
from npu_frontend.mlir_reader import Function, read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import device, methods  # noqa: E402
from npu_suite import dataset  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

TRAINED = ("resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0")
SYNTHETIC = (
    "lenet",
    "lenet_batched",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
)
IMAGES: Final[tuple[int, ...]] = tuple(range(0, 500, 32))
SEEDS: Final[tuple[int, ...]] = tuple(range(8000, 8016))
OUT = REPO / "experiments" / "p7" / "sqnr"
CALIBRATION = REPO / "experiments" / "p7" / "calibration"
GUARD = REPO / "experiments" / "p7" / "guard"
NNCF = REPO / "experiments" / "p7" / "nncf"


def sqnr_db(reference: np.ndarray, value: np.ndarray) -> float | None:
    """`None` (written as null) when the two are equal: no noise to measure."""
    noise = float(np.sum((np.asarray(value, np.float64) - reference) ** 2))
    signal = float(np.sum(reference**2))
    if noise == 0.0:
        return None
    return round(10.0 * np.log10(signal / noise), 3) if signal > 0 else -np.inf


def model_of(member: str) -> Any:
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    return suite.load_verified(members[member], suite.cache_root())


def inputs_of(member: str) -> list[list[np.ndarray]]:
    model = model_of(member)
    if member in TRAINED:
        samples = dataset.SELECTION.samples(suite.cache_root())
        transform = dataset.PREPROCESSING[member]
        return [[dataset.preprocess(samples[i].path, transform)] for i in IMAGES]
    return [list(seeded_inputs(model, seed).values()) for seed in SEEDS]


def module(member: str, work: Path, config: str | None) -> tuple[Any, Function]:
    folder = work / member / (config or "float")
    q = Quantization(CALIBRATION / f"{member}.json", config, True) if config else None
    ir = build_ir(model_of(member), folder, member, quantization=q)
    return ir, read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)


def contraction_values(
    function: Function, feeds: list[list[np.ndarray]]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The output and each conv2d or matmul's output, per ONNX node name."""
    names = {
        op.result: op.location
        for op in function.operations
        if op.name in ("conv2d", "matmul")
    }
    per_op: dict[str, list[np.ndarray]] = {n: [] for n in names.values()}
    outputs = []
    for feed in feeds:

        def observe(name: str, value: np.ndarray) -> None:
            if name in names:
                per_op[names[name]].append(np.asarray(value, np.float64).ravel())

        results = refexec.execute(function, feed, samples=0, observe=observe)
        outputs.append(np.concatenate([np.ravel(r.value) for r in results]))
    return np.concatenate(outputs), {k: np.concatenate(v) for k, v in per_op.items()}


def path_of(member: str) -> Path:
    return OUT / f"{member}.json"


def write(member: str, document: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path_of(member).write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def computed(args: argparse.Namespace) -> int:
    for member in args.members.split(","):
        feeds = inputs_of(member)
        _, float_fn = module(member, args.work, None)
        reference, ref_ops = contraction_values(float_fn, feeds)
        configs: dict[str, Any] = {}
        for config in methods.CONFIGS:
            ir, fn = module(member, args.work, config)
            out, ops = contraction_values(fn, feeds)
            layers = {
                name: sqnr_db(ref_ops[name], ops[name])
                for name in ref_ops
                if name in ops
            }
            finite = [v for v in layers.values() if v is not None]
            configs[config] = {
                "npu_mlir_sha256": sha256_file(ir.npu),
                "output_db": sqnr_db(reference, out),
                "layers_db": layers,
                "layer_db_min": min(finite) if finite else None,
                "layer_db_median": float(np.median(finite)) if finite else None,
            }
        document = {
            "schema": "npu-sqnr/1",
            "member": member,
            "inputs": (
                f"selection split positions {list(IMAGES)}"
                if member in TRAINED
                else f"seeded_inputs seeds {SEEDS[0]} to {SEEDS[-1]}"
            ),
            "reference": "the float module, reference interpreter, float64, exact",
            "calibration_sha256": sha256_file(CALIBRATION / f"{member}.json"),
            "computed": configs,
            "computed_at": dict(
                zip(("git_sha", "git_dirty"), git_state(), strict=True)
            ),
        }
        if path_of(member).is_file():
            old = json.loads(path_of(member).read_text(encoding="utf-8"))
            if "device" in old:
                document["device"] = old["device"]
        write(member, document)
        best = max(configs, key=lambda c: configs[c]["output_db"] or float("inf"))
        print(
            f"{member}: output SQNR "
            + ", ".join(f"{c} {configs[c]['output_db']}" for c in methods.CONFIGS)
            + f"; best {best}",
            flush=True,
        )
    return 0


def device_cmd(args: argparse.Namespace) -> int:
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    chosen = json.loads(args.headline.read_text(encoding="utf-8"))
    headline = chosen["headline"]
    for member in args.members.split(","):
        compiler = chosen.get("compiler_type", {}).get(member, "PLUGIN")
        feeds = inputs_of(member)
        _, float_fn = module(member, args.work, None)
        reference = np.concatenate(
            [
                np.concatenate(
                    [np.ravel(r.value) for r in refexec.execute(float_fn, f, samples=0)]
                )
                for f in feeds
            ]
        )
        # (name, IR, compiler type): FP16 with PLUGIN, and with DRIVER as
        # well when the member's INT8 build uses DRIVER (ADR 0054).
        fp16 = module(member, args.work, None)[0].xml
        variants: list[tuple[str, Path, str]] = [("fp16", fp16, "PLUGIN")]
        if compiler != "PLUGIN":
            variants.append((f"fp16-{compiler}", fp16, compiler))
        config = headline.get(member)
        reports: dict[str, str] = {}
        if config is not None:
            report = GUARD / f"{member}-{config}-{compiler}.json"
            name = f"int8-{config}" + ("" if compiler == "PLUGIN" else f"-{compiler}")
            variants.append((name, module(member, args.work, config)[0].xml, compiler))
            reports[name] = str(report.relative_to(REPO).as_posix())
        skipped: dict[str, str] = {}
        if args.nncf is not None and member in TRAINED:
            nncf_report = f"experiments/p7/nncf/{member}-PLUGIN.json"
            if json.loads((REPO / nncf_report).read_text(encoding="utf-8"))["passed"]:
                xml = args.nncf / member / "model.xml"
                variants.append(("int8-nncf", xml, "PLUGIN"))
                reports["int8-nncf"] = nncf_report
            else:
                skipped["int8-nncf"] = f"not measured: {nncf_report} did not pass"
        results: dict[str, Any] = {}
        for name, xml, ctype in variants:
            blob = device.compile_ir(core, xml, ctype)
            if name in reports:
                checked = json.loads((REPO / reports[name]).read_text(encoding="utf-8"))
                if not checked["passed"] or checked["blob"]["sha256"] != blob.sha256:
                    print(f"refused: {reports[name]} did not pass for this blob")
                    return 1
            runner = device.Runner(core, blob.data)
            out = np.concatenate(
                [
                    np.concatenate([np.ravel(o) for o in runner.run(f)]).astype(
                        np.float64
                    )
                    for f in feeds
                ]
            )
            del runner
            results[name] = {
                "blob_sha256": blob.sha256,
                "output_db": sqnr_db(reference, out),
                "compiler_type": ctype,
                "guard_report": reports.get(name),
            }
        document = json.loads(path_of(member).read_text(encoding="utf-8"))
        document["device"] = {
            "measured_at": dict(
                zip(("git_sha", "git_dirty"), git_state(), strict=True)
            ),
            "environment": device.environment(core, compiler),
            "reference": "the float module, reference interpreter, float64, exact",
            "variants": results,
            "not_measured": skipped,
        }
        write(member, document)
        print(
            f"{member}: device SQNR "
            + ", ".join(f"{k} {v['output_db']}" for k, v in results.items()),
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("computed")
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--members", default=",".join(TRAINED + SYNTHETIC))
    d = commands.add_parser("device")
    d.add_argument("--work", type=Path, required=True)
    d.add_argument("--headline", type=Path, required=True)
    d.add_argument("--nncf", type=Path)
    d.add_argument("--members", default=",".join(TRAINED + SYNTHETIC))
    args = parser.parse_args(argv)
    return computed(args) if args.command == "computed" else device_cmd(args)


if __name__ == "__main__":
    sys.exit(main())
