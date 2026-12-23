# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The suite op census: what the `npu` dialect has to represent, read off graphs.

Law 2 of the spec says the `npu` dialect holds what the suite needs and
nothing more, and Section 6 leaves the exact list "[TO VERIFY P3]". This
script makes that list evidence instead of a guess. It exports every model
of the suite to ONNX and records, per model, every op type with its count
and the attribute values a lowering depends on.

What it exports:

- **trained models**, with random weights, because op types do not depend
  on weights: ResNet-18, MobileNetV2, MobileNetV3-Small and EfficientNet-B0
  from torchvision, and the transformer, ViT-Tiny
  (``timm`` ``vit_tiny_patch16_224``, ADR 0023);
- **the seeded synthetic models** of v2, built by v2's own generator, read
  from commit e1a94d3 with ``git show`` into a temporary package. Nothing of
  it is copied into this tree; P3 ports it;

and it records two lists that are not graphs: the microbenchmark kinds of
spec Section 12 and the quantization operations of spec Section 14, each
with the ONNX op types it needs and the reason.

Every export is in eval mode through ``torch.onnx.export(dynamo=True)`` with
the exporter's default graph optimization, which is its constant folding.
Each exported graph is shape inferred, checked with ``onnx.checker`` and run
once in onnxruntime against PyTorch, so a census of a graph that does not
compute the model is impossible.

This script needs torch, torchvision, timm, onnx, onnxscript and
onnxruntime, which are not in the project lock until P3. Run it from a
separate venv; the tests read the committed JSON and need none of them.

Usage::

    python scripts/op_census.py --json experiments/p2/op_census.json
        [--opset 23] [--v2-commit e1a94d3] [--work DIR]

Exit status: 0 the census was written; 1 an export or a check failed.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

SCHEMA = "npu-op-census/1"
REPO = Path(__file__).resolve().parents[1]

# The ONNX opset of v2's importer (v2 ADR 0002, PINNED_OPSET in v2's
# onnx_importer.py). P3 pins the 3.0.0 importer's opset in its own ADR; the
# census uses v2's pin so the two can be compared, and records it.
DEFAULT_OPSET = 23
DEFAULT_V2_COMMIT = "e1a94d3"
SEED = 20261223

# Constant inputs up to this many elements are recorded by value. Larger ones
# are weights and are recorded by shape only.
SMALL_CONSTANT = 16

TRAINED = ("resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0")
TRANSFORMER = "vit_tiny_patch16_224"

# Spec Section 12, "Microbenchmarks (conv, matmul, depthwise, elementwise,
# pooling sweeps over shapes and precisions)". P6 builds them; until then
# each kind is recorded with the ONNX op types it is made of, so the census
# says whether a kind would need anything the models do not.
MICROBENCHMARKS: dict[str, dict[str, Any]] = {
    "conv": {
        "onnx_ops": ["Conv"],
        "note": "dense Conv, group 1, swept over shapes and precisions",
    },
    "depthwise": {
        "onnx_ops": ["Conv"],
        "note": "Conv with group equal to the input channel count",
    },
    "matmul": {
        "onnx_ops": ["MatMul"],
        "note": "MatMul swept over shapes and precisions",
    },
    "elementwise": {
        "onnx_ops": ["Add", "Mul"],
        "note": (
            "the binary elementwise ops of the models; the spec names the "
            "kind, not the ops, so P6 picks from the ops the models already "
            "need and adds none"
        ),
    },
    "pooling": {
        "onnx_ops": ["MaxPool", "AveragePool"],
        "note": "the two window pools of the models",
    },
}

# Spec Section 14: weights per channel, activations per tensor, INT8,
# encoded as FakeQuantize in OpenVINO IR. No FP32 suite model contains a
# quantization op; the quantization pass of P7 creates them, and ONNX
# QuantizeLinear and DequantizeLinear are the importable spelling of the
# same computation. ADR 0024 decides how the dialect represents them.
QUANTIZATION: dict[str, Any] = {
    "onnx_ops": ["QuantizeLinear", "DequantizeLinear"],
    "source": "spec Section 14 (INT8 at P7), docs/adr/0024",
    "note": (
        "not in any FP32 export; created by the P7 quantization pass and "
        "lowered to FakeQuantize, Convert and Multiply at P4"
    ),
}


# ---------------------------------------------------------------------------
# Export.
# ---------------------------------------------------------------------------


def _versions() -> dict[str, str]:
    names = (
        "torch",
        "torchvision",
        "timm",
        "onnx",
        "onnxscript",
        "onnx-ir",
        "onnxruntime",
        "numpy",
    )
    found: dict[str, str] = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = result.stdout.strip() or "unknown"
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def _export(module: Any, shape: tuple[int, ...], path: Path, opset: int) -> None:
    import torch

    module = module.eval()
    example = torch.randn(*shape, generator=torch.Generator().manual_seed(SEED))
    with torch.no_grad():
        torch.onnx.export(
            module,
            (example,),
            str(path),
            dynamo=True,
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            external_data=False,
        )


def _perturb_constant_tensors(module: Any) -> int:
    """Gives every constant valued parameter and buffer random values.

    Op *types* do not depend on weights, but the exporter's optimizer does
    look at values: a first export with freshly initialised models had no
    bias input on any Conv or on two Gemms, because a freshly initialised
    BatchNorm folds into a zero bias and a zero bias is dropped. A trained
    model never has those zeros, so the census would have recorded
    biasless convolutions the real suite does not have. Every tensor whose
    elements are all equal (zeros, ones, a constant fill) is therefore
    replaced, seeded, by values of the same sign and scale a trained one
    would have; running variances stay positive. Returns the count.
    """
    import torch

    generator = torch.Generator().manual_seed(SEED + 2)
    replaced = 0
    tensors = list(module.named_parameters()) + list(module.named_buffers())
    with torch.no_grad():
        for name, tensor in tensors:
            if not tensor.is_floating_point() or tensor.numel() == 0:
                continue
            flat = tensor.reshape(-1)
            if not bool(torch.all(flat == flat[0])):
                continue
            noise = torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype)
            if name.endswith("running_var"):
                tensor.copy_(noise.abs() * 0.5 + 0.5)
            elif float(flat[0]) == 1.0:
                tensor.copy_(1.0 + 0.1 * noise)
            else:
                tensor.copy_(0.1 * noise)
            replaced += 1
    return replaced


def _trained_factories() -> dict[str, Callable[[], Any]]:
    import timm
    import torchvision

    def torchvision_model(name: str) -> Callable[[], Any]:
        return lambda: getattr(torchvision.models, name)(weights=None)

    factories: dict[str, Callable[[], Any]] = {
        name: torchvision_model(name) for name in TRAINED
    }
    factories[TRANSFORMER] = lambda: timm.create_model(TRANSFORMER, pretrained=False)
    return factories


def _check_against_torch(module: Any, shape: tuple[int, ...], path: Path) -> float:
    """Runs the ONNX file in onnxruntime and returns max |onnx - torch|."""
    import numpy as np
    import onnxruntime as ort
    import torch

    example = torch.randn(*shape, generator=torch.Generator().manual_seed(SEED + 1))
    with torch.no_grad():
        expected = module.eval()(example).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, {session.get_inputs()[0].name: example.numpy()})
    return float(np.max(np.abs(actual - expected)))


def _load_v2_generator(work: Path, commit: str, opset: int) -> Any:
    """v2's model generator at `commit`, importable, without touching the tree.

    The generator imports PINNED_OPSET from v2's importer; a one line shim
    supplies it, so nothing else of v2 comes along.
    """
    package = work / "v2pkg" / "npu_frontend"
    package.mkdir(parents=True, exist_ok=True)
    source = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "show",
            f"{commit}:python/npu_frontend/model_generator.py",
        ],
        capture_output=True,
        check=True,
    ).stdout
    (package / "model_generator.py").write_bytes(source)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "onnx_importer.py").write_text(
        f"PINNED_OPSET = {opset}\n", encoding="utf-8"
    )
    sys.path.insert(0, str(package.parent))
    return importlib.import_module("npu_frontend.model_generator")


# ---------------------------------------------------------------------------
# The census of one graph.
# ---------------------------------------------------------------------------


def _attribute_value(attribute: Any) -> Any:
    from onnx import helper

    value = helper.get_attribute_value(attribute)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [v.decode() if isinstance(v, bytes) else v for v in value]
    if hasattr(value, "dims"):
        return {"tensor_shape": list(value.dims)}
    return value


def _constants(model: Any) -> dict[str, Any]:
    """Every initializer and Constant node output, as numpy arrays."""
    from onnx import numpy_helper

    found: dict[str, Any] = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    found[node.output[0]] = numpy_helper.to_array(attribute.t)
    return found


def _shapes(model: Any) -> dict[str, list[int | str]]:
    shapes: dict[str, list[int | str]] = {}
    for info in (
        list(model.graph.value_info)
        + list(model.graph.input)
        + list(model.graph.output)
    ):
        dims = info.type.tensor_type.shape.dim
        shapes[info.name] = [
            d.dim_value if d.HasField("dim_value") else "?" for d in dims
        ]
    return shapes


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def _variant(
    node: Any, constants: dict[str, Any], shapes: dict[str, list[int | str]]
) -> dict[str, Any]:
    """The lowering relevant description of one node.

    All attributes; every input as either a small constant by value, a large
    constant by shape, or an activation by rank; plus a few derived facts
    named in the brief (depthwise conv, broadcast side of a binary op).
    """
    attributes = {a.name: _round(_attribute_value(a)) for a in node.attribute}
    inputs: list[Any] = []
    for name in node.input:
        if name == "":
            inputs.append("absent")
        elif name in constants:
            array = constants[name]
            if array.size <= SMALL_CONSTANT:
                inputs.append({"const": _round(array.reshape(-1).tolist())})
            else:
                inputs.append({"const_shape": list(array.shape)})
        else:
            inputs.append({"rank": len(shapes.get(name, []))})
    variant: dict[str, Any] = {"attributes": attributes, "inputs": inputs}

    if node.op_type == "Conv":
        group = int(attributes.get("group", 1))
        input_shape = shapes.get(node.input[0], [])
        channels = input_shape[1] if len(input_shape) > 1 else "?"
        variant["depthwise"] = group > 1 and group == channels
        variant["has_bias"] = len(node.input) > 2 and node.input[2] != ""

    if node.op_type in ("Add", "Sub", "Mul", "Div", "Pow"):
        lhs = shapes.get(node.input[0]) or list(
            getattr(constants.get(node.input[0]), "shape", [])
        )
        rhs = shapes.get(node.input[1]) or list(
            getattr(constants.get(node.input[1]), "shape", [])
        )
        out = shapes.get(node.output[0], [])
        variant["broadcast"] = {
            "lhs_is_result_shape": list(lhs) == list(out),
            "rhs_is_result_shape": list(rhs) == list(out),
        }
    return variant


def census_model(model: Any) -> dict[str, Any]:
    """Op types, counts and distinct lowering relevant variants of one graph."""
    import onnx

    if len(model.functions) != 0:
        raise RuntimeError(
            f"{model.graph.name} has {len(model.functions)} local functions; "
            "the census counts the main graph only and would undercount"
        )
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred, full_check=True)
    constants = _constants(inferred)
    shapes = _shapes(inferred)

    counts: Counter[str] = Counter(node.op_type for node in inferred.graph.node)
    variants: dict[str, Counter[str]] = {}
    for node in inferred.graph.node:
        if node.op_type == "Constant":
            continue
        key = json.dumps(_variant(node, constants, shapes), sort_keys=True)
        variants.setdefault(node.op_type, Counter())[key] += 1

    return {
        "opset_imports": {
            (entry.domain or "ai.onnx"): entry.version
            for entry in inferred.opset_import
        },
        "ir_version": inferred.ir_version,
        "producer": f"{inferred.producer_name} {inferred.producer_version}".strip(),
        "node_count": len(inferred.graph.node),
        "initializer_count": len(inferred.graph.initializer),
        "op_counts": dict(sorted(counts.items())),
        "batch_normalization_survives": counts.get("BatchNormalization", 0) > 0,
        "variants": {
            op: [
                {"count": count, **json.loads(key)}
                for key, count in sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))
            ]
            for op, table in sorted(variants.items())
        },
    }


# ---------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------


def _summary(
    models: dict[str, dict[str, Any]], extra: Iterable[tuple[str, list[str]]]
) -> dict[str, list[str]]:
    needed: dict[str, set[str]] = {}
    for name, entry in models.items():
        for op in entry["op_counts"]:
            needed.setdefault(op, set()).add(name)
    for source, ops in extra:
        for op in ops:
            needed.setdefault(op, set()).add(source)
    return {op: sorted(sources) for op, sources in sorted(needed.items())}


def run(opset: int, v2_commit: str, work: Path) -> dict[str, Any]:
    import onnx
    import torch

    torch.manual_seed(SEED)
    trained: dict[str, dict[str, Any]] = {}
    for name, factory in _trained_factories().items():
        torch.manual_seed(SEED)
        module = factory()
        perturbed = _perturb_constant_tensors(module)
        path = work / f"{name}.onnx"
        print(f"exporting {name}", flush=True)
        _export(module, (1, 3, 224, 224), path, opset)
        entry = census_model(onnx.load(str(path)))
        entry["input_shape"] = [1, 3, 224, 224]
        entry["source"] = "timm" if name == TRANSFORMER else "torchvision"
        entry["constant_tensors_perturbed"] = perturbed
        entry["onnxruntime_max_abs_diff_vs_torch"] = _check_against_torch(
            module, (1, 3, 224, 224), path
        )
        trained[name] = entry

    generator = _load_v2_generator(work, v2_commit, opset)
    synthetic: dict[str, dict[str, Any]] = {}
    for name, spec in generator.MODELS.items():
        print(f"generating v2 synthetic {name}", flush=True)
        path = generator.generate_model(name, work / "synthetic")
        entry = census_model(onnx.load(str(path)))
        entry["input_shape"] = list(spec.input_shape)
        entry["source"] = f"v2 model_generator.py at {v2_commit}"
        entry["matches_v2_expected_nodes"] = entry["op_counts"] == {
            k: v for k, v in spec.expected_nodes.items()
        }
        synthetic[name] = entry

    all_models = {**trained, **synthetic}
    extra = [
        (f"microbenchmark:{kind}", info["onnx_ops"])
        for kind, info in MICROBENCHMARKS.items()
    ] + [("spec:quantization", QUANTIZATION["onnx_ops"])]

    return {
        "schema": SCHEMA,
        "manifest": {
            "git_sha": _git_sha(),
            "written": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "command": (
                f"python scripts/op_census.py --json experiments/p2/op_census.json "
                f"--opset {opset} --v2-commit {v2_commit}"
            ),
            "exporter": "torch.onnx.export(dynamo=True), default optimize",
            "opset": opset,
            "seed": SEED,
            "weights": "random (weights=None, pretrained=False): op types do "
            "not depend on weights",
            "mode": "eval, torch.no_grad",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": _versions(),
            "device": "not applicable: the census runs no NPU, driver, "
            "compiler or OpenVINO",
        },
        "trained": trained,
        "synthetic": synthetic,
        "microbenchmarks": MICROBENCHMARKS,
        "quantization": QUANTIZATION,
        "summary": _summary(all_models, extra),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--v2-commit", default=DEFAULT_V2_COMMIT)
    parser.add_argument("--work", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="op-census-") as temporary:
        work = args.work or Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        try:
            result = run(args.opset, args.v2_commit, work)
        except Exception as exc:  # reported with its type, then exit 1
            print(f"op_census: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(result, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for group in ("trained", "synthetic"):
        for name, entry in result[group].items():
            ops = ", ".join(f"{op} {n}" for op, n in entry["op_counts"].items())
            print(f"{name}: {ops}")
    print(f"op_census: wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
