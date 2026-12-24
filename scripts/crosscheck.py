# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The CPU cross-check of P7's INT8 results (P7-B, ADR 0055).

Is a collapse of this project's INT8 model a defect of this project, or what
per tensor post-training quantization does to that network? Two tools this
project did not write quantize the same FP32 ONNX file on the same 300
Imagenette calibration images, and every model is scored on the Imagenette
selection split (500 images) on the CPU. ImageNetV2 is never read here.

    python scripts/crosscheck.py ort --member M --work <dir>
    python scripts/crosscheck.py nncf-cpu --member M --xml <dir>/M/model.xml
    python scripts/crosscheck.py project-cpu --member M --work <dir>
    python scripts/crosscheck.py reference --member M --config C --work <dir>
    python scripts/crosscheck.py summary [--check]

* `ort`: onnxruntime's static quantization (`quantize_static`), QDQ format,
  weights per output channel, symmetric int8, activations per tensor (uint8
  asymmetric, or int8 with `ActivationSymmetric`), with its MinMax,
  Percentile (99.99) and Entropy calibrators. Only the inputs of Conv, Gemm
  and MatMul are quantized (`op_types_to_quantize` and
  `OpTypesToExcludeOutputQuantization`), which is this project's float
  policy (ADR 0049). Entropy is run twice: as `quantize_static` gives it
  (128 histogram bins, 128 quantized bins, which leaves one candidate window
  per histogram, the whole range) and with 2048 bins and 255 quantized bins
  (`entropy2048`), the resolution of this project's search and of
  TensorRT's 128 levels per side. The calibrator is driven directly, 50
  images at a time (ORT merges its histograms between chunks), its ranges are
  saved as ORT's own calibration cache, and `quantize_static` reads that
  cache. The QDQ model runs on ORT's CPU execution provider.
* `nncf-cpu`: NNCF's default PTQ model of P7-A (`scripts/nncf_ptq.py`, the
  IR its report names) on OpenVINO's CPU plugin, f32 inference precision.
* `project-cpu`: this project's eight INT8 builds (`npu-quantize`, -O0) on
  OpenVINO's CPU plugin, f32 inference precision.
* `reference`: one of this project's INT8 modules in the reference
  interpreter, float64, exact: the model the D-0080 guard checks the NPU
  against.
* `summary`: `experiments/p7/crosscheck/summary.json` from the committed
  per image files alone, with this project's NPU selection runs and FP32
  beside them; `--check` recomputes it and compares (CI does the same).

Each run writes `experiments/p7/crosscheck/<tool>/<member>-<variant>.json`
with the rank of the true label and the top-1 class per image
(`npu_quant.accuracy`), the versions and the settings.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_bench.results import git_state  # noqa: E402
from npu_quant import accuracy, methods  # noqa: E402
from npu_suite import dataset  # noqa: E402

SCHEMA: Final[str] = "npu-crosscheck/1"
TRAINED: Final[tuple[str, ...]] = (
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
)
OUT: Final[Path] = REPO / "experiments" / "p7" / "crosscheck"
SELECTION_RUNS: Final[Path] = REPO / "experiments" / "p7" / "accuracy" / "selection"
CALIBRATION: Final[Path] = REPO / "experiments" / "p7" / "calibration"
NNCF_REPORTS: Final[Path] = REPO / "experiments" / "p7" / "nncf"
#: onnxruntime's calibrators, as run here: (name, method, options).
ORT_CALIBRATORS: Final[tuple[tuple[str, str, dict[str, Any]], ...]] = (
    ("minmax", "MinMax", {}),
    ("percentile", "Percentile", {"num_bins": 2048, "percentile": 99.99}),
    ("entropy", "Entropy", {"num_bins": 128, "num_quantized_bins": 128}),
    ("entropy2048", "Entropy", {"num_bins": 2048, "num_quantized_bins": 255}),
)
ORT_OPS: Final[list[str]] = ["Conv", "Gemm", "MatMul"]
CHUNK: Final[int] = 50
#: Layers whose weight scales a run records in full: the convolutions the
#: localization names (`scripts/quant_audit.py`).
FOCUS: Final[dict[str, tuple[str, ...]]] = {
    "resnet18": (),
    "mobilenet_v2": (),
    "mobilenet_v3_small": ("node_Conv_507",),
    "efficientnet_b0": ("node_Conv_780",),
}


class Refused(RuntimeError):
    pass


def cache_root() -> Path:
    from npu_suite import manifest as suite

    return suite.cache_root()


def onnx_path(member: str) -> Path:
    from npu_suite import manifest as suite

    members = {m.name: m for m in suite.members(suite.load_manifest())}
    return members[member].onnx_path(cache_root())


def tensors_of(split: str, member: str, scratch: Path) -> np.ndarray:
    """The preprocessed `(N, 3, 224, 224)` images of a split, cached in scratch."""
    from npu_quant import feeds

    chosen = {"calibration": dataset.CALIBRATION, "selection": dataset.SELECTION}[split]
    transform = dataset.PREPROCESSING[member]
    return np.asarray(
        feeds.image_tensors(
            chosen.samples(cache_root()),
            transform,
            chosen.listing,
            scratch / "tensors",
            f"{split}-{transform.resize}-{transform.crop}-{transform.interpolation}",
        )
    )


def labels() -> list[int]:
    return [s.label for s in dataset.SELECTION.samples(cache_root())]


def record(
    member: str,
    tool: str,
    variant: str,
    logits: np.ndarray,
    settings: dict[str, Any],
    elapsed: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    ranks = accuracy.ranks_of(logits, labels())
    sha, dirty = git_state()
    document = {
        "schema": SCHEMA,
        "member": member,
        "tool": tool,
        "variant": variant,
        "dataset": "selection",
        "listing": {
            "file": dataset.SELECTION.listing.relative_to(REPO).as_posix(),
            "sha256": dataset.listing_sha256(dataset.SELECTION.listing),
            "images": len(ranks),
        },
        "transform": dataset.PREPROCESSING[member].source,
        "settings": settings,
        "manifest": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "elapsed_s": round(elapsed, 1),
        "top1": accuracy.accuracy(ranks, 1),
        "top5": accuracy.accuracy(ranks, 5),
        "ranks": ranks,
        "top1_class": " ".join(str(c) for c in accuracy.top1_of(logits)),
        **(extra or {}),
    }
    target = OUT / tool / f"{member}-{variant}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"{member} {tool} {variant}: top-1 {document['top1']['value']:.3f} "
        f"top-5 {document['top5']['value']:.3f} ({elapsed:.0f} s)",
        flush=True,
    )
    return target


def run_rows(run: Callable[[np.ndarray], np.ndarray], images: np.ndarray) -> np.ndarray:
    return np.stack([run(images[i : i + 1]) for i in range(len(images))])


def session_runner(session: Any, name: str) -> Callable[[np.ndarray], np.ndarray]:
    """One image's logits from an onnxruntime session."""

    def run(x: np.ndarray) -> np.ndarray:
        return np.asarray(session.run(None, {name: x})[0][0])

    return run


# =============================================================================
# onnxruntime.
# =============================================================================


def qdq_parameters(path: Path, focus: tuple[str, ...]) -> dict[str, Any]:
    """The activation scale and zero point ORT gave the input of every Conv,
    Gemm and MatMul, by node name; the weight scales of the focus layers."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    producer = {out: node for node in graph.node for out in node.output}
    out: dict[str, Any] = {}
    for node in graph.node:
        if node.op_type not in ORT_OPS:
            continue
        entry: dict[str, Any] = {}
        source = producer.get(node.input[0])
        if source is not None and source.op_type == "DequantizeLinear":
            entry["activation_scale"] = float(init[source.input[1]])
            entry["activation_zero_point"] = int(init[source.input[2]])
            entry["activation_type"] = str(init[source.input[2]].dtype)
        weight = producer.get(node.input[1])
        if node.name in focus and weight is not None:
            scales = np.ravel(init[weight.input[1]])
            entry["weight_scales"] = [float(s) for s in scales]
            axis = [a.i for a in weight.attribute if a.name == "axis"]
            entry["weight_axis"] = axis[0] if axis else 1
        out[node.name] = entry
    return out


def ort(args: argparse.Namespace) -> int:
    import onnx
    import onnxruntime as rt
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.calibrate import (
        create_calibrator,
        save_tensors_data,
    )

    member = args.member
    source = onnx_path(member)
    calibration = tensors_of("calibration", member, args.work)
    selection = tensors_of("selection", member, args.work)
    name = onnx.load(str(source)).graph.input[0].name

    class Chunk(CalibrationDataReader):
        def __init__(self, start: int, stop: int) -> None:
            self.position, self.stop = start, stop

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self.position >= self.stop:
                return None
            feed = {name: np.array(calibration[self.position : self.position + 1])}
            self.position += 1
            return feed

    options = rt.SessionOptions()
    options.intra_op_num_threads = 8
    folder = args.work / "ort" / member
    folder.mkdir(parents=True, exist_ok=True)
    chosen = args.calibrators.split(",") if args.calibrators else None
    for calibrator_name, method_name, calibrator_options in ORT_CALIBRATORS:
        if chosen and calibrator_name not in chosen:
            continue
        method = getattr(CalibrationMethod, method_name)
        for symmetry in methods.SYMMETRIES:
            symmetric = symmetry == "symmetric"
            variant = f"{calibrator_name}-{symmetry}"
            start = time.perf_counter()
            calibrator = create_calibrator(
                source,
                ORT_OPS,
                augmented_model_path=str(folder / f"{variant}.augmented.onnx"),
                calibrate_method=method,
                extra_options={"symmetric": symmetric, **calibrator_options},
            )
            for first in range(0, len(calibration), CHUNK):
                calibrator.collect_data(Chunk(first, first + CHUNK))
            ranges = calibrator.compute_data()
            del calibrator
            cache = folder / f"{variant}.calibration.json"
            save_tensors_data(ranges, cache)
            quantized = folder / f"{variant}.onnx"
            extra = {
                "ActivationSymmetric": symmetric,
                "WeightSymmetric": True,
                "OpTypesToExcludeOutputQuantization": ORT_OPS,
            }
            quantize_static(
                source,
                quantized,
                None,
                quant_format=QuantFormat.QDQ,
                op_types_to_quantize=ORT_OPS,
                per_channel=True,
                reduce_range=False,
                activation_type=QuantType.QInt8 if symmetric else QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=method,
                extra_options=extra,
                calibration_cache_path=cache,
            )
            quantize_s = time.perf_counter() - start
            session = rt.InferenceSession(
                str(quantized), options, providers=["CPUExecutionProvider"]
            )
            start = time.perf_counter()
            logits = run_rows(session_runner(session, name), selection)
            settings = {
                "tool": "onnxruntime.quantization.quantize_static",
                "onnxruntime_version": rt.__version__,
                "onnx_version": onnx.__version__,
                "quant_format": "QDQ",
                "op_types_to_quantize": ORT_OPS,
                "per_channel": True,
                "reduce_range": False,
                "weight_type": "QInt8",
                "activation_type": "QInt8" if symmetric else "QUInt8",
                "extra_options": extra,
                "calibrate_method": method_name,
                "calibrator_options": {"symmetric": symmetric, **calibrator_options},
                "calibration_images": len(calibration),
                "calibration_listing_sha256": dataset.listing_sha256(
                    dataset.CALIBRATION.listing
                ),
                "calibration_chunk": CHUNK,
                "preprocessing": "none (quant_pre_process not run; BN is folded)",
                "execution": "CPUExecutionProvider, graph optimization default",
                "quantize_s": round(quantize_s, 1),
            }
            record(
                member,
                "ort",
                variant,
                logits,
                settings,
                time.perf_counter() - start,
                {"quantizers": qdq_parameters(quantized, FOCUS[member])},
            )
    return 0


# =============================================================================
# OpenVINO on the CPU.
# =============================================================================


def openvino_cpu(xml: Path, images: np.ndarray) -> tuple[np.ndarray, str]:
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(str(xml), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    request = compiled.create_infer_request()
    logits = run_rows(lambda x: np.ravel(request.infer({0: x})[0]), images)
    return logits, str(ov.get_version())


def nncf_cpu(args: argparse.Namespace) -> int:
    from npu_compile.pipeline import sha256_file

    member = args.member
    report = json.loads(
        (NNCF_REPORTS / f"{member}-PLUGIN.json").read_text(encoding="utf-8")
    )
    xml_sha = sha256_file(args.xml)
    if xml_sha != report["ir"]["xml_sha256"]:
        raise Refused(
            f"{args.xml} is not the IR experiments/p7/nncf/{member}-PLUGIN.json "
            "checked"
        )
    selection = tensors_of("selection", member, args.work)
    start = time.perf_counter()
    logits, version = openvino_cpu(args.xml, selection)
    nncf_record = json.loads(
        (args.xml.parent / "nncf.json").read_text(encoding="utf-8")
    )
    settings = {
        "tool": "NNCF default post training quantization (scripts/nncf_ptq.py)",
        "nncf_version": nncf_record["nncf_version"],
        "defaults": nncf_record["defaults"],
        "openvino_version": version,
        "device": "CPU",
        "inference_precision_hint": "f32",
        "xml_sha256": xml_sha,
        "nncf_report": f"experiments/p7/nncf/{member}-PLUGIN.json",
        "nncf_report_passed": report["passed"],
    }
    record(member, "nncf-cpu", "nncf", logits, settings, time.perf_counter() - start)
    return 0


def project_cpu(args: argparse.Namespace) -> int:
    from npu_compile.pipeline import Quantization, build_ir, sha256_file
    from npu_suite import manifest as suite

    member = args.member
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    model = suite.load_verified(members[member], cache_root())
    selection = tensors_of("selection", member, args.work)
    configs = args.configs.split(",") if args.configs else list(methods.CONFIGS)
    for config in configs:
        ir = build_ir(
            model,
            args.work / "project" / member / config,
            member,
            quantization=Quantization(CALIBRATION / f"{member}.json", config, True),
        )
        start = time.perf_counter()
        logits, version = openvino_cpu(ir.xml, selection)
        settings = {
            "tool": f"this project, npu-quantize {config}, -O0 IR",
            "openvino_version": version,
            "device": "CPU",
            "inference_precision_hint": "f32",
            "npu_mlir_sha256": sha256_file(ir.npu),
            "xml_sha256": sha256_file(ir.xml),
            "calibration_sha256": sha256_file(CALIBRATION / f"{member}.json"),
        }
        record(
            member,
            "project-cpu",
            config,
            logits,
            settings,
            time.perf_counter() - start,
        )
    return 0


def reference(args: argparse.Namespace) -> int:
    from npu_compile.pipeline import Quantization, build_ir, sha256_file
    from npu_frontend import refexec
    from npu_frontend.mlir_reader import read_function
    from npu_frontend.verify import verify
    from npu_suite import manifest as suite

    member, config = args.member, args.config
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    model = suite.load_verified(members[member], cache_root())
    ir = build_ir(
        model,
        args.work / "reference" / member / config,
        member,
        quantization=Quantization(CALIBRATION / f"{member}.json", config, True),
    )
    function = read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)
    selection = tensors_of("selection", member, args.work)
    start = time.perf_counter()
    logits = run_rows(
        lambda x: np.ravel(
            refexec.execute(function, [np.asarray(x)], samples=0)[0].value
        ),
        selection,
    )
    settings = {
        "tool": f"this project, npu-quantize {config}, reference interpreter",
        "arithmetic": "float64, exact (samples=0)",
        "npu_mlir_sha256": sha256_file(ir.npu),
        "calibration_sha256": sha256_file(CALIBRATION / f"{member}.json"),
    }
    record(member, "reference", config, logits, settings, time.perf_counter() - start)
    return 0


# =============================================================================
# The summary.
# =============================================================================


def _row(ranks: str, fp32: str | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "top1": accuracy.accuracy(ranks, 1),
        "top5": accuracy.accuracy(ranks, 5),
    }
    if fp32 is not None:
        row["top1_minus_fp32"] = accuracy.paired_delta(ranks, fp32, 1)
    return row


def summary_document() -> dict[str, Any]:
    """Every committed cross-check run and this project's selection runs on
    the NPU, per member, with top-1 against FP32 paired on the same images."""
    members: dict[str, Any] = {}
    for member in TRAINED:
        fp32_path = SELECTION_RUNS / f"{member}-fp32.json"
        if not fp32_path.is_file():
            continue
        fp32 = json.loads(fp32_path.read_text(encoding="utf-8"))["ranks"]
        rows: dict[str, Any] = {"fp32": _row(fp32, None)}
        for path in sorted(SELECTION_RUNS.glob(f"{member}-int8-*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            config = document["variant"].removeprefix("int8-")
            compiler = document["manifest"].get("compiler_type", "PLUGIN")
            rows[f"project-npu {config}"] = {
                **_row(document["ranks"], fp32),
                "compiler_type": compiler,
            }
        for path in sorted(OUT.glob(f"*/{member}-*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            if document.get("schema") != SCHEMA or document["member"] != member:
                continue
            rows[f"{document['tool']} {document['variant']}"] = _row(
                document["ranks"], fp32
            )
        members[member] = rows
    return {
        "schema": "npu-crosscheck-summary/1",
        "dataset": "imagenette selection split (500 images)",
        "listing_sha256": dataset.listing_sha256(dataset.SELECTION.listing),
        "members": members,
    }


def summary(args: argparse.Namespace) -> int:
    target = OUT / "summary.json"
    text = json.dumps(summary_document(), indent=1, sort_keys=True) + "\n"
    if args.check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print(
            "crosscheck summary: identical" if same else "crosscheck summary: DIFFERS"
        )
        return 0 if same else 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(REPO).as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    o = commands.add_parser("ort")
    o.add_argument("--member", required=True, choices=TRAINED)
    o.add_argument("--work", type=Path, required=True)
    o.add_argument("--calibrators", help="a comma list of the calibrators to run")
    n = commands.add_parser("nncf-cpu")
    n.add_argument("--member", required=True, choices=TRAINED)
    n.add_argument("--xml", type=Path, required=True)
    n.add_argument("--work", type=Path, required=True)
    p = commands.add_parser("project-cpu")
    p.add_argument("--member", required=True, choices=TRAINED)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--configs", help="a comma list; all eight by default")
    r = commands.add_parser("reference")
    r.add_argument("--member", required=True, choices=TRAINED)
    r.add_argument("--config", required=True, choices=methods.CONFIGS)
    r.add_argument("--work", type=Path, required=True)
    s = commands.add_parser("summary")
    s.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    commands_by_name: dict[str, Callable[[argparse.Namespace], int]] = {
        "ort": ort,
        "nncf-cpu": nncf_cpu,
        "project-cpu": project_cpu,
        "reference": reference,
        "summary": summary,
    }
    try:
        return commands_by_name[args.command](args)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
