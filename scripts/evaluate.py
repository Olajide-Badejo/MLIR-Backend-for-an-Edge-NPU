# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Accuracy of a trained member on a listed dataset, per image (P7).

    python scripts/evaluate.py run --member resnet18 --variant fp32 \\
        --dataset imagenetv2 --scratch <dir>
    python scripts/evaluate.py summary [--check]

Variants:

* `fp32`: the member's ONNX file in onnxruntime on the CPU (the reference);
* `fp16`: this project's -O0 build on the NPU;
* `int8-<config>`: the same build after `npu-quantize` with `<config>`.
  Refused unless the D-0080 guard report of that model, compiler type and
  config passed and names the same IR and the same blob sha256 (ADR 0050):
  no INT8 number exists for a model whose quantizers were not shown applied;
* `nncf`: an NNCF quantized OpenVINO IR (`--xml`), refused unless its
  report under `experiments/p7/nncf/` passed (profile and agreement) for the same
  blob;
* `O2` and its leave one out variants (`O2-no-mixed-precision`, ...): the
  member's -O2 build (P8, ADR 0059, `npu_compile.levels`), with the
  member's compiler type; a quantized one is refused unless its guard report
  under `experiments/p8/guard/` passed for the same module and blob. These
  write under `experiments/p8/accuracy/`.

Each run writes `experiments/p7/accuracy/<dataset>/<member>-<variant>.json`
with its manifest, the rank of the true label per image and the top-1 class
per image (`npu_quant.accuracy`). `summary` writes
`experiments/p7/accuracy/summary.json` from those files alone, and
`experiments/p8/accuracy/summary.json` (each -O2 variant against FP32, the
P7 headline build and -O2 without mixed precision, paired on the same
images); `--check` recomputes both and compares (CI does the same,
`test_quantization_accuracy.py`).

A run that names a prediction (`--prediction`) records the commit that
added it; the INT8 ImageNetV2 runs name `p7-int8-accuracy`, which must
have landed before them (law 4, `test_predictions.py`).

Exit codes: 0 done, 1 refused, 2 environment, 3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_bench import predictions as prediction_log  # noqa: E402
from npu_bench.results import git_state  # noqa: E402
from npu_compile import levels  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_compile.pipeline import Quantization, build_ir, sha256_file  # noqa: E402
from npu_quant import accuracy, device, feeds, methods  # noqa: E402
from npu_suite import dataset  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

SCHEMA = "npu-accuracy/1"
TRAINED = ("resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0")
DATASETS = {
    "imagenetv2": dataset.DATASETS["imagenetv2"],
    "selection": dataset.SELECTION,
}
LISTINGS = {
    "imagenetv2": dataset.ImageNetV2().listing,
    "selection": dataset.SELECTION.listing,
}
OUT = REPO / "experiments" / "p7" / "accuracy"
OUT_P8 = REPO / "experiments" / "p8" / "accuracy"
GUARD = REPO / "experiments" / "p7" / "guard"
GUARD_P8 = REPO / "experiments" / "p8" / "guard"
NNCF = REPO / "experiments" / "p7" / "nncf"
CALIBRATION = REPO / "experiments" / "p7" / "calibration"
EXIT_OK, EXIT_REFUSED, EXIT_ENVIRONMENT, EXIT_TIMEOUT = 0, 1, 2, 3
O2_VARIANTS = ("O2", *(levels.variant("O2", [p]) for p in levels.O2_PIECES))
VARIANTS = (
    "fp32",
    "fp16",
    *(f"int8-{c}" for c in methods.CONFIGS),
    "nncf",
    *O2_VARIANTS,
)


class Refused(RuntimeError):
    pass


def member_of(name: str) -> Any:
    return {m.name: m for m in suite.members(suite.load_manifest())}[name]


def run_name(variant: str, compiler: str) -> str:
    """The run's name in file names and the summary: the variant, with the
    compiler type when it is not the default PLUGIN (ADR 0054)."""
    return (
        variant
        if compiler == "PLUGIN" or variant == "fp32"
        else f"{variant}-{compiler}"
    )


def result_path(data: str, member: str, variant: str, compiler: str = "PLUGIN") -> Path:
    root = OUT_P8 if variant.startswith("O2") else OUT
    return root / data / f"{member}-{run_name(variant, compiler)}.json"


# =============================================================================
# The variants.
# =============================================================================


def run_fp32(member: str, tensors: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    path = member_of(member).onnx_path(suite.cache_root())
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    logits = np.stack(
        [
            session.run(None, {name: tensors[i : i + 1]})[0][0]
            for i in range(len(tensors))
        ]
    )
    return logits, {
        "runtime": "onnxruntime",
        "onnxruntime_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "precision": "fp32",
    }


def guard_report(member: str, config: str, compiler: str) -> dict[str, Any]:
    path = GUARD / f"{member}-{config}-{compiler}.json"
    if not path.is_file():
        raise Refused(f"no D-0080 guard report {path.name}; run scripts/int8_guard.py")
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not report["passed"]:
        raise Refused(f"{path.name} did not pass: this model is not shown to be INT8")
    return report


def run_npu(
    core: Any,
    member: str,
    variant: str,
    tensors: np.ndarray,
    work: Path,
    compiler: str,
    xml: Path | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = suite.load_verified(member_of(member), suite.cache_root())
    record: dict[str, Any] = {
        "runtime": "OpenVINO NPU plugin",
        "compiler_type": compiler,
    }
    if variant == "fp16":
        ir_xml = build_ir(model, work / member / "fp16", member).xml
        record["precision"] = "fp16 (this project, -O0)"
    elif variant.startswith("int8-"):
        config = variant.removeprefix("int8-")
        report = guard_report(member, config, compiler)
        ir = build_ir(
            model,
            work / member / config / "int8",
            member,
            quantization=Quantization(CALIBRATION / f"{member}.json", config, True),
        )
        if sha256_file(ir.npu) != report["ir"]["npu_mlir_sha256"]:
            raise Refused("the quantized module differs from the one the guard checked")
        ir_xml = ir.xml
        record["precision"] = f"int8 (this project, npu-quantize {config}, -O0)"
        record["guard"] = {
            "report": f"experiments/p7/guard/{member}-{config}-{compiler}.json",
            "blob_sha256": report["blob"]["sha256"],
        }
    elif variant.startswith("O2"):
        level, without = levels.parse_variant(variant)
        optimization = levels.optimization(member, level, without)
        if compiler != levels.compiler_type(member):
            raise Refused(
                f"{member}'s -O2 builds use {levels.compiler_type(member)} (ADR 0054)"
            )
        ir = build_ir(model, work / member / variant, member, optimization=optimization)
        ir_xml = ir.xml
        record["precision"] = f"this project, {variant}"
        record["optimization"] = optimization.record()
        if optimization.quantization is not None:
            path = GUARD_P8 / f"{member}-{variant}-{compiler}.json"
            if not path.is_file():
                raise Refused(f"no D-0080 guard report {path.name}")
            report = json.loads(path.read_text(encoding="utf-8"))
            if not report["passed"]:
                raise Refused(f"{path.name} did not pass")
            if sha256_file(ir.npu) != report["ir"]["npu_mlir_sha256"]:
                raise Refused("the module differs from the one the guard checked")
            record["guard"] = {
                "report": f"experiments/p8/guard/{path.name}",
                "blob_sha256": report["blob"]["sha256"],
            }
    elif variant == "nncf":
        if xml is None:
            raise Refused("the nncf variant needs --xml")
        report_path = NNCF / f"{member}-{compiler}.json"
        if not report_path.is_file():
            raise Refused(f"no NNCF report {report_path.name}; run scripts/nncf_ptq.py")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report["passed"]:
            raise Refused(f"{report_path.name}: the NNCF check did not pass")
        if sha256_file(xml) != report["ir"]["xml_sha256"]:
            raise Refused("the NNCF IR differs from the one its report checked")
        ir_xml = xml
        record["precision"] = "int8 (NNCF default post training quantization)"
        record["guard"] = {
            "report": f"experiments/p7/nncf/{member}-{compiler}.json",
            "blob_sha256": report["blob"]["sha256"],
        }
    else:
        raise Refused(f"unknown variant {variant}")
    blob = device.compile_ir(core, ir_xml, compiler)
    if "guard" in record and blob.sha256 != record["guard"]["blob_sha256"]:
        raise Refused(
            f"the blob compiled now ({blob.sha256[:12]}) is not the one its "
            f"report checked ({record['guard']['blob_sha256'][:12]})"
        )
    record["blob"] = {
        "sha256": blob.sha256,
        "bytes": len(blob.data),
        "config": blob.config,
    }
    record["xml_sha256"] = sha256_file(ir_xml)
    runner = device.Runner(core, blob.data)
    start = time.perf_counter()
    logits = np.stack(
        [
            out[0].reshape(-1)
            for out in runner.run_all(
                ([tensors[i : i + 1]] for i in range(len(tensors))), in_flight=4
            )
        ]
    )
    record["wall_s"] = round(time.perf_counter() - start, 1)
    record["environment"] = device.environment(core, compiler)
    return logits, record


# =============================================================================
# Commands.
# =============================================================================


def run(args: argparse.Namespace) -> int:
    member, variant, data = args.member, args.variant, args.dataset
    if member not in TRAINED:
        raise Refused(f"{member} is not a trained member")
    target = result_path(data, member, variant, args.compiler_type)
    prediction = None
    if args.prediction:
        if args.prediction not in prediction_log.load_predictions():
            raise Refused(f"no committed prediction {args.prediction}")
        landed = prediction_log.landing_sha(args.prediction)
        if landed is None:
            raise Refused(f"prediction {args.prediction} is not committed")
        prediction = {"id": args.prediction, "sha": landed}
    sha, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise Refused("tracked files outside experiments/ differ from HEAD")
    if prediction is not None and (
        sha is None or not prediction_log.is_ancestor(prediction["sha"], sha)
    ):
        raise Refused("HEAD does not descend from the prediction's commit")

    cache = suite.cache_root()
    samples = DATASETS[data].samples(cache)
    labels = [s.label for s in samples]
    transform = dataset.PREPROCESSING[member]
    tensors = feeds.image_tensors(
        samples,
        transform,
        LISTINGS[data],
        args.scratch / "tensors",
        f"{data}-{transform.resize}-{transform.crop}-{transform.interpolation}",
    )
    start = time.perf_counter()
    if variant == "fp32":
        logits, record = run_fp32(member, np.asarray(tensors))
    else:
        import openvino as ov

        core = ov.Core()
        if "NPU" not in core.available_devices:
            print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
            return EXIT_ENVIRONMENT
        logits, record = run_npu(
            core,
            member,
            variant,
            tensors,
            args.scratch / "work",
            args.compiler_type,
            args.xml,
        )
    elapsed = time.perf_counter() - start
    ranks = accuracy.ranks_of(logits, labels)
    document = {
        "schema": SCHEMA,
        "member": member,
        "variant": variant,
        "dataset": data,
        "listing": {
            "file": LISTINGS[data].relative_to(REPO).as_posix(),
            "sha256": dataset.listing_sha256(LISTINGS[data]),
            "images": len(samples),
        },
        "transform": transform.source,
        "model_sha256": suite.sha256_file(member_of(member).onnx_path(cache)),
        "calibration": (
            {
                "file": f"experiments/p7/calibration/{member}.json",
                "sha256": sha256_file(CALIBRATION / f"{member}.json"),
            }
            if variant.startswith(("int8-", "O2"))
            else None
        ),
        "prediction_id": prediction["id"] if prediction else None,
        "prediction_sha": prediction["sha"] if prediction else None,
        "manifest": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            **record,
        },
        "elapsed_s": round(elapsed, 1),
        "top1": accuracy.accuracy(ranks, 1),
        "top5": accuracy.accuracy(ranks, 5),
        "ranks": ranks,
        "top1_class": " ".join(str(c) for c in accuracy.top1_of(logits)),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(document), encoding="utf-8", newline="\n")
    print(
        f"{member} {variant} {data}: top-1 {document['top1']['value']:.4f} "
        f"top-5 {document['top5']['value']:.4f} ({elapsed:.0f} s) -> "
        f"{target.relative_to(REPO).as_posix()}"
    )
    return EXIT_OK


def dumps(document: dict[str, Any]) -> str:
    """Sorted JSON; the per image fields are strings, one line each."""
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def summary_document() -> dict[str, Any]:
    """Every committed accuracy file's top-1, top-5 and paired deltas: INT8
    and NNCF against FP32 and against FP16, FP16 against FP32."""
    out: dict[str, Any] = {"schema": "npu-accuracy-summary/1", "datasets": {}}
    for folder in sorted(p for p in OUT.iterdir() if p.is_dir()):
        members: dict[str, Any] = {}
        for member in TRAINED:
            runs = {}
            for path in sorted(folder.glob(f"{member}-*.json")):
                document = json.loads(path.read_text(encoding="utf-8"))
                compiler = document["manifest"].get("compiler_type", "PLUGIN")
                runs[run_name(document["variant"], compiler)] = document["ranks"]
            if runs:
                members[member] = accuracy.summary(
                    runs, {"fp32": "fp32", "fp16": "fp16", "fp16_driver": "fp16-DRIVER"}
                )
        out["datasets"][folder.name] = members
    out["label_mapping"] = label_mapping()
    return out


def label_mapping() -> dict[str, Any]:
    """ADR 0051's check: per ImageNetV2 class folder, the FP32 model's most
    frequent top-1 class over its images, against the folder's index (and the
    next index, which an off by one mapping would give)."""
    rows = dataset.read_listing(LISTINGS["imagenetv2"])
    out: dict[str, Any] = {}
    for member in TRAINED:
        path = OUT / "imagenetv2" / f"{member}-fp32.json"
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        top1 = [int(c) for c in document["top1_class"].split()]
        by_class: dict[int, list[int]] = {}
        for row, predicted in zip(rows, top1, strict=True):
            by_class.setdefault(row.label, []).append(predicted)
        modal = {
            label: max(sorted(set(p)), key=p.count) for label, p in by_class.items()
        }
        out[member] = {
            "classes": len(modal),
            "modal_is_folder": sum(1 for k, v in modal.items() if v == k),
            "modal_is_next_folder": sum(
                1 for k, v in modal.items() if v == (k + 1) % 1000
            ),
        }
    return out


def headline_run(member: str) -> str:
    """The run name of the member's P7 headline INT8 build (ADR 0052)."""
    return run_name(f"int8-{levels.headline()[member]}", levels.compiler_type(member))


def percent_of(row: dict[str, Any]) -> dict[str, Any]:
    """A summary row's top-1 figures in percent, rounded to three places,
    as the README quotes them."""
    out: dict[str, Any] = {
        "top1": round(100 * row["top1"]["value"], 3),
        "top1_ci95": [round(100 * v, 3) for v in row["top1"]["ci95"]],
    }
    for key, value in row.items():
        if key.startswith("delta_vs_"):
            d = value["top1"]
            out[key] = {
                "top1": {
                    "delta": round(100 * d["delta"], 3),
                    "ci95": [round(100 * v, 3) for v in d["ci95"]],
                }
            }
    return out


def p8_summary_document() -> dict[str, Any]:
    """P8's accuracy files beside P7's FP32 and headline runs on the same
    images: top-1, top-5 and the paired deltas of every -O2 variant against
    FP32, against the P7 headline INT8 build and against -O2 without the
    mixed precision policy."""
    out: dict[str, Any] = {"schema": "npu-accuracy-p8-summary/1", "datasets": {}}
    if not OUT_P8.is_dir():
        return out
    for folder in sorted(p for p in OUT_P8.iterdir() if p.is_dir()):
        members: dict[str, Any] = {}
        for member in TRAINED:
            runs = {}
            for path in sorted(folder.glob(f"{member}-*.json")):
                document = json.loads(path.read_text(encoding="utf-8"))
                compiler = document["manifest"].get("compiler_type", "PLUGIN")
                runs[run_name(document["variant"], compiler)] = document["ranks"]
            if not runs:
                continue
            headline = headline_run(member)
            for name in ("fp32", headline):
                path = OUT / folder.name / f"{member}-{name}.json"
                if path.is_file():
                    runs[name] = json.loads(path.read_text(encoding="utf-8"))["ranks"]
            compiler = levels.compiler_type(member)
            references = {
                "fp32": "fp32",
                "p7_headline": headline,
                "no_mixed_precision": run_name("O2-no-mixed-precision", compiler),
            }
            members[member] = {
                "headline_run": headline,
                "runs": {
                    name: {**row, "percent": percent_of(row)}
                    for name, row in accuracy.summary(runs, references).items()
                },
            }
        out["datasets"][folder.name] = members
    return out


def emit(target: Path, document: dict[str, Any], check: bool) -> bool:
    """Write ``document`` to ``target``, or with ``check`` compare; whether
    the file is (now) identical."""
    text = json.dumps(document, indent=1, sort_keys=True) + "\n"
    name = target.relative_to(REPO).as_posix()
    if check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print(f"{name}: identical" if same else f"{name}: DIFFERS")
        return same
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {name}")
    return True


def summary(args: argparse.Namespace) -> int:
    same = emit(OUT / "summary.json", summary_document(), args.check)
    if OUT_P8.is_dir():
        same = emit(OUT_P8 / "summary.json", p8_summary_document(), args.check) and same
    return EXIT_OK if same else EXIT_REFUSED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--member", required=True, choices=TRAINED)
    one.add_argument("--variant", required=True, choices=VARIANTS)
    one.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    one.add_argument("--scratch", type=Path, required=True)
    one.add_argument("--compiler-type", choices=device.COMPILER_TYPES, default="PLUGIN")
    one.add_argument("--xml", type=Path)
    one.add_argument("--prediction")
    one.add_argument("--allow-dirty", action="store_true")
    total = commands.add_parser("summary")
    total.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run(args) if args.command == "run" else summary(args)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except DeviceTimeout as exc:
        print(
            f"the NPU did not answer: {exc}. Stopping; nothing is done to the device.",
            file=sys.stderr,
        )
        return EXIT_TIMEOUT


if __name__ == "__main__":
    sys.exit(main())
