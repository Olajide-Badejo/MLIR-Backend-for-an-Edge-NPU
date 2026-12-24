# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""NNCF post training quantization, the comparator of P7 (ADR 0052).

Three steps, because NNCF lives in its own environment and never in the
project's:

    # the project's environment: the calibration tensors, to scratch
    python scripts/nncf_ptq.py tensors --member resnet18 --scratch <dir>
    # NNCF's environment (OpenVINO pinned to the project's version)
    python scripts/nncf_ptq.py quantize --member-onnx <onnx> --tensors <f32> \\
        --out <dir>/resnet18
    # the project's environment: compile, profile and the CPU agreement
    python scripts/nncf_ptq.py check --member resnet18 --xml <dir>/resnet18/model.xml

NNCF runs at its defaults (`nncf.quantize(model, dataset)`: no mode or
preset given, so NNCF's default for the model, target device ANY, subset
size 300, fast bias correction) on
OpenVINO's own import of the member's ONNX file, with the same 300 image
Imagenette calibration split and preprocessing this project's calibration
uses. Its IR stays in scratch; only `experiments/p7/nncf/<member>-<compiler>.json`
is committed.

`check` is the part of the D-0080 guard that applies to a model this
project did not build (no reference interpreter runs OpenVINO IR):

1. **The profile**: every Convolution, GroupConvolution and MatMul of the
   NNCF model whose activation input comes from a FakeQuantize is a DPU
   contraction layer of the profile (by name, or a renamed fused layer in
   order, as `npu_quant.guard.profile_check`).
2. **The CPU agreement**, collective, not per quantizer: on the guard's
   stress inputs, the NPU's output is compared with OpenVINO's CPU plugin
   running the same model in f32 (`q`) and the same model with every
   activation FakeQuantize bypassed (`r`). It passes when
   `|npu - q| < 0.5 |q - r|`; the bypassed model compiled for the NPU must
   fail it, which is the proof it can. On the regular inputs the NPU must
   also be nearer `q` than the whole effect, `|npu - q| < |q - r|`
   (D-0095): at the stress scale everything clamps, and NNCF's
   `efficientnet_b0` agreed there while computing nothing like the CPU on
   real images.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "experiments" / "p7" / "nncf"
SCHEMA = "npu-nncf/1"
CONTRACTIONS = ("Convolution", "GroupConvolution", "MatMul")
AGREEMENT = 0.5
#: At the regular scale a quantizer's rounding is the same size as the
#: NPU's f16 error, so half the effect cannot be asked; a device further
#: from the quantized model than the whole effect of quantization computes
#: something else. NNCF's resnet18 is at 0.52 (top-1 4 of 4 with the CPU),
#: the three wrong models at 4.06 to 16.7 (top-1 0 of 4). Set after
#: resnet18 measured 0.52 at the first try of 0.5 (D-0095).
REGULAR_AGREEMENT = 1.0


# =============================================================================
# NNCF's environment.
# =============================================================================


def quantize(args: argparse.Namespace) -> int:
    import nncf  # type: ignore[import-not-found]
    import openvino as ov

    sidecar = json.loads(args.tensors.with_suffix(".json").read_text(encoding="utf-8"))
    shape = tuple(sidecar["shape"])
    tensors = np.memmap(args.tensors, dtype=np.float32, mode="r", shape=shape)
    core = ov.Core()
    model = core.read_model(str(args.member_onnx))
    name = model.inputs[0].get_any_name()
    dataset = nncf.Dataset(
        range(shape[0]), lambda i: {name: np.array(tensors[i : i + 1])}
    )
    start = time.perf_counter()
    quantized = nncf.quantize(model, dataset)
    elapsed = time.perf_counter() - start
    args.out.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized, str(args.out / "model.xml"))
    record = {
        "nncf_version": nncf.__version__,
        "nncf_licence": "Apache-2.0 (the package's License-Expression)",
        "openvino_version": ov.get_version(),
        "call": "nncf.quantize(model, nncf.Dataset(300 calibration tensors))",
        "defaults": {
            "mode": None,
            "preset": None,
            "target_device": "ANY",
            "subset_size": 300,
            "fast_bias_correction": True,
            "model_type": None,
        },
        "calibration_images": shape[0],
        "calibration_listing_sha256": sidecar["listing_sha256"],
        "transform_parameters": {
            k: sidecar[k] for k in ("resize", "crop", "interpolation", "mean", "std")
        },
        "source": "openvino.Core.read_model of the member's ONNX file",
        "quantize_s": round(elapsed, 1),
    }
    (args.out / "nncf.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{args.out / 'model.xml'}: quantized in {elapsed:.0f} s")
    return 0


# =============================================================================
# The project's environment.
# =============================================================================


def tensors(args: argparse.Namespace) -> int:
    sys.path[:0] = [str(REPO / "python")]
    from npu_quant import feeds
    from npu_suite import dataset
    from npu_suite import manifest as suite

    transform = dataset.PREPROCESSING[args.member]
    name = f"calibration-{transform.resize}-{transform.crop}-{transform.interpolation}"
    feeds.image_tensors(
        dataset.CALIBRATION.samples(suite.cache_root()),
        transform,
        dataset.CALIBRATION.listing,
        args.scratch / "tensors",
        name,
    )
    print((args.scratch / "tensors" / f"{name}.f32").as_posix())
    return 0


def source_type(node: Any) -> str:
    """The type of the op an input comes from, through Converts."""
    while node.get_type_name() == "Convert":
        node = node.input_value(0).get_node()
    return str(node.get_type_name())


def quantized_contractions(model: Any) -> list[str]:
    return [
        op.get_friendly_name()
        for op in model.get_ordered_ops()
        if op.get_type_name() in CONTRACTIONS
        and source_type(op.input_value(0).get_node()) == "FakeQuantize"
    ]


#: Ops that only convert or reshape a constant on its way to a weight
#: quantizer: NNCF writes a depthwise convolution's weights as Constant,
#: Convert, Reshape, FakeQuantize (D-0096).
WEIGHT_PATH = ("Convert", "Reshape", "Unsqueeze", "Squeeze", "Transpose")


def is_weight_quantizer(op: Any) -> bool:
    """Whether a FakeQuantize's data input is a constant, through the ops of
    `WEIGHT_PATH`."""
    node = op.input_value(0).get_node()
    while node.get_type_name() in WEIGHT_PATH:
        node = node.input_value(0).get_node()
    return bool(node.get_type_name() == "Constant")


def bypassed(core: Any, xml: Path) -> Any:
    """The model with every activation FakeQuantize replaced by its input."""
    model = core.read_model(str(xml))
    removed = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() != "FakeQuantize":
            continue
        if is_weight_quantizer(op):
            continue  # a weight quantizer stays
        op.output(0).replace(op.input_value(0))
        removed += 1
    model.validate_nodes_and_infer_types()
    return model, removed


def profile_rows(names: list[str], layers: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {layer["name"]: layer for layer in layers}
    wanted = set(names)
    spare = [
        layer
        for layer in layers
        if layer["layer_type"] in CONTRACTIONS and layer["name"] not in wanted
    ]
    rows = []
    for name in names:
        layer, how = by_name.get(name), "name"
        if layer is None and spare:
            layer, how = spare.pop(0), "a renamed contraction layer"
        rows.append(
            {
                "name": name,
                "layer": layer["name"] if layer else None,
                "matched_by": how if layer else None,
                "layer_type": layer["layer_type"] if layer else None,
                "exec_type": layer["exec_type"] if layer else None,
            }
        )
    missing = [r["name"] for r in rows if r["layer"] is None]
    off = [
        r["name"]
        for r in rows
        if r["layer"] is not None
        and (r["exec_type"] != "DPU" or r["layer_type"] not in CONTRACTIONS)
    ]
    return {
        "quantized_ops": len(rows),
        "present_on_dpu": len(rows) - len(missing) - len(off),
        "missing": missing,
        "not_a_dpu_contraction": off,
        "fake_quantize_layers": [
            {"name": layer["name"], "exec_type": layer["exec_type"]}
            for layer in layers
            if layer["layer_type"] == "FakeQuantize"
        ],
        "rows": rows,
        "passed": bool(rows) and not missing and not off,
    }


def check(args: argparse.Namespace) -> int:
    sys.path[:0] = [str(REPO / "python")]
    import openvino as ov
    from npu_bench.results import git_state
    from npu_compile.device import DeviceTimeout
    from npu_compile.pipeline import sha256_bytes, sha256_file
    from npu_quant import device, feeds, guard
    from npu_suite import dataset
    from npu_suite import manifest as suite

    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    member = args.member
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    cache = suite.cache_root()
    model = suite.load_verified(members[member], cache)
    regular = feeds.guard_feeds(member, model, True, cache)
    stress = feeds.stressed(regular, guard.STRESS_GAIN)
    nncf_record = json.loads(
        (args.xml.parent / "nncf.json").read_text(encoding="utf-8")
    )
    # The tensors' cache names no model (D-0093): the member's own transform,
    # which must have the parameters the tensors were made with.
    transform = dataset.PREPROCESSING[member]
    expected = {
        "resize": transform.resize,
        "crop": transform.crop,
        "interpolation": transform.interpolation,
        "mean": list(transform.mean),
        "std": list(transform.std),
    }
    if nncf_record["transform_parameters"] != expected:
        print(f"{args.xml}: calibrated with another transform than {member}'s")
        return 1
    nncf_record["transform"] = transform.source

    def cpu_outputs(ov_model: Any, inputs: list[Any]) -> np.ndarray:
        compiled = core.compile_model(
            ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
        )
        return np.concatenate(
            [np.asarray(compiled(feed)[0], np.float64).ravel() for feed in inputs]
        )

    try:
        blob = device.compile_ir(core, args.xml, args.compiler_type)
        runner = device.Runner(core, blob.data)
        npu = np.concatenate(
            [np.asarray(runner.run(f)[0], np.float64).ravel() for f in stress]
        )
        npu_regular = np.concatenate(
            [np.asarray(runner.run(f)[0], np.float64).ravel() for f in regular]
        )
        del runner
        q = cpu_outputs(core.read_model(str(args.xml)), stress)
        q_regular = cpu_outputs(core.read_model(str(args.xml)), regular)
        removed_model, removed_count = bypassed(core, args.xml)
        r = cpu_outputs(removed_model, stress)
        r_regular = cpu_outputs(removed_model, regular)
        doctored_xml = args.xml.parent / "bypassed.xml"
        ov.save_model(removed_model, str(doctored_xml), compress_to_fp16=False)
        doctored_blob = device.compile_ir(core, doctored_xml, args.compiler_type)
        doctored_runner = device.Runner(core, doctored_blob.data)
        doctored = np.concatenate(
            [np.asarray(doctored_runner.run(f)[0], np.float64).ravel() for f in stress]
        )
        del doctored_runner
        profiling_blob = device.compile_ir(
            core, args.xml, args.compiler_type, profiling=True
        )
        profiler = device.Runner(core, profiling_blob.data, profiling=True)
        layers = profiler.profile(regular[0], runs=3)
        del profiler
    except DeviceTimeout as exc:
        print(f"the NPU did not answer: {exc}. Stopping.", file=sys.stderr)
        return 3
    effect = float(np.linalg.norm(q - r))

    def agreement(
        output: np.ndarray,
        quantized: np.ndarray,
        bypass: np.ndarray,
        threshold: float = AGREEMENT,
    ) -> dict[str, Any]:
        size = float(np.linalg.norm(quantized - bypass))
        distance = float(np.linalg.norm(output - quantized))
        ratio = distance / size if size else float("inf")
        return {
            "distance_to_quantized": distance,
            "distance_to_bypassed": float(np.linalg.norm(output - bypass)),
            "effect_of_bypassing_all": size,
            "ratio": ratio,
            "threshold": threshold,
            "passed": ratio < threshold,
        }

    applied = agreement(npu, q, r)
    # The regular scale too (D-0095): a model can agree at the stress scale,
    # where everything clamps, and be wrong on real images.
    applied_regular = agreement(npu_regular, q_regular, r_regular, REGULAR_AGREEMENT)
    classes = q_regular.size // len(regular)
    applied_regular["top1_agrees_with_cpu"] = int(
        np.sum(
            np.argmax(npu_regular.reshape(len(regular), classes), axis=1)
            == np.argmax(q_regular.reshape(len(regular), classes), axis=1)
        )
    )
    doctored_check = agreement(doctored, q, r)
    profile = profile_rows(
        quantized_contractions(core.read_model(str(args.xml))), layers
    )
    sha, dirty = git_state()
    report = {
        "schema": SCHEMA,
        "member": member,
        "compiler_type": args.compiler_type,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": sha,
        "git_dirty": dirty,
        "environment": device.environment(core, args.compiler_type),
        "nncf": nncf_record,
        "model_sha256": suite.sha256_file(members[member].onnx_path(cache)),
        "ir": {
            "xml_sha256": sha256_file(args.xml),
            "bin_sha256": sha256_file(args.xml.with_suffix(".bin")),
            "committed": False,
        },
        "blob": {"sha256": blob.sha256, "bytes": len(blob.data), "config": blob.config},
        "doctored_blob": {
            "sha256": sha256_bytes(doctored_blob.data),
            "bytes": len(doctored_blob.data),
            "activation_fake_quantizes_bypassed": removed_count,
        },
        "inputs": {
            "stress_gain": guard.STRESS_GAIN,
            "regular": list(feeds.GUARD_IMAGES),
        },
        "cpu_reference": "OpenVINO CPU plugin, INFERENCE_PRECISION_HINT f32",
        "effect_of_bypassing_all": effect,
        "agreement": applied,
        "agreement_regular": applied_regular,
        "doctored": {
            **doctored_check,
            "failed_as_required": not doctored_check["passed"],
        },
        "profile": profile,
        "profile_layers": layers,
        "passed": bool(
            profile["passed"]
            and applied["passed"]
            and applied_regular["passed"]
            and not doctored_check["passed"]
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{member}-{args.compiler_type}.json"
    target.write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{member} nncf {args.compiler_type}: passed {report['passed']}; agreement "
        f"{applied['ratio']:.3f}, regular {applied_regular['ratio']:.3f} (top-1 "
        f"{applied_regular['top1_agrees_with_cpu']}/{len(regular)}), doctored "
        f"{doctored_check['ratio']:.3f}; profile "
        f"{profile['present_on_dpu']}/{profile['quantized_ops']}"
    )
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("tensors")
    t.add_argument("--member", required=True)
    t.add_argument("--scratch", type=Path, required=True)
    q = commands.add_parser("quantize")
    q.add_argument("--member-onnx", type=Path, required=True)
    q.add_argument("--tensors", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    c = commands.add_parser("check")
    c.add_argument("--member", required=True)
    c.add_argument("--xml", type=Path, required=True)
    c.add_argument("--compiler-type", default="PLUGIN", choices=("PLUGIN", "DRIVER"))
    args = parser.parse_args(argv)
    return {"tensors": tensors, "quantize": quantize, "check": check}[args.command](
        args
    )


if __name__ == "__main__":
    sys.exit(main())
