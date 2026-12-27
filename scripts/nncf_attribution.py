# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Who is wrong when NNCF's model fails on the NPU (P7-B, D-0089, D-0095).

    python scripts/nncf_attribution.py --nncf <dir> --work <dir> [--members a,b]

NNCF's models fail the comparator's check on the NPU for `mobilenet_v2`,
`mobilenet_v3_small` and `efficientnet_b0`, and pass for `resnet18`. On
the CPU, `scripts/crosscheck.py nncf-cpu` scores the same IR near FP32 on
the selection split for the first two. This probe asks what the NPU does
differently, with NNCF's IR left as NNCF wrote it apart from one change:

1. **NNCF's IR, and two variants of it**, each changing one thing: every
   per channel activation FakeQuantize made per tensor (the channels'
   lowest input and output limits and their highest, the same levels);
   and every weight FakeQuantize whose limits vary along more than the
   output channel axis given one limit per output channel. NNCF gives the
   input of every depthwise convolution a per channel activation
   quantizer, and its reshaped weights limits per output channel and per
   kernel column; this project's models have neither, and pass. Each
   variant runs on the CPU (f32) and on the NPU (PLUGIN, the project's
   pins) on the guard's four regular images; the distance between the two
   is set against the effect of bypassing every activation FakeQuantize on
   the CPU, as in `scripts/nncf_ptq.py check`, and the top-1 classes are
   compared.
2. **A minimal graph**: an input, a 1x1 convolution and a clamp (a
   ReLU6 whose channels have very different ranges), an activation
   FakeQuantize per channel, per tensor or none, then a 3x3 depthwise
   (GroupConvolution) or dense convolution with f32 weights or int8 weights
   written as NNCF writes them. Each case runs on the CPU and the NPU on
   four seeded inputs; the NPU's error is the RMS of its difference to the
   CPU over the RMS of the CPU's output.

Corrected on 2026-12-27 (D-0089): the second variant does not measure a
per output channel weight quantizer on the NPU. Intel's SplitFakeQuant
drops a weight FakeQuantize on a float constant whose limits are not one
value, so with it the depthwise weights run unquantized; the same holds
for the minimal graph's int8 weight cases with one range per output
channel. `scripts/d0089_impact.py` measures this
(`experiments/p7/nncf/d0089-impact.json`).

Writes `experiments/p7/nncf/attribution.json`. Every device wait has a
timeout (`npu_quant.device`); the NPU is only compiled for and run.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

from nncf_ptq import is_weight_quantizer  # noqa: E402
from npu_bench.results import git_state  # noqa: E402
from npu_compile.device import DeviceTimeout  # noqa: E402
from npu_compile.pipeline import sha256_file  # noqa: E402
from npu_quant import device, feeds  # noqa: E402

TRAINED: Final[tuple[str, ...]] = (
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
)
OUT: Final[Path] = REPO / "experiments" / "p7" / "nncf" / "attribution.json"
REPRO_SEEDS: Final[tuple[int, ...]] = (11, 12, 13, 14)
REPRO_SHAPE: Final[tuple[int, int, int, int]] = (1, 16, 28, 28)


def per_tensor(core: Any, xml: Path) -> tuple[Any, int]:
    """NNCF's model with every per channel activation FakeQuantize per tensor."""
    import openvino.opset13 as ops

    model = core.read_model(str(xml))
    changed = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() != "FakeQuantize":
            continue
        if is_weight_quantizer(op):
            continue
        limits = [op.input_value(i).get_node() for i in range(1, 5)]
        if all(np.size(limit.get_data()) == 1 for limit in limits):
            continue
        for index, limit in enumerate(limits, start=1):
            data = limit.get_data()
            value = data.min() if index in (1, 3) else data.max()
            constant = ops.constant(np.array(value, dtype=data.dtype).reshape([1] * 4))
            op.input(index).replace_source_output(constant.output(0))
        changed += 1
    model.validate_nodes_and_infer_types()
    return model, changed


def weights_per_channel(core: Any, xml: Path) -> tuple[Any, int]:
    """NNCF's model with every weight FakeQuantize whose limits vary along
    more than the output channel axis given one limit per output channel:
    the lowest low and the highest high of the channel. NNCF 3.5.0 gives a
    depthwise convolution's reshaped weights, `(G, 1, 1, kh, kw)`, limits
    of shape `(G, 1, 1, 1, kw)`: per channel and per kernel column."""
    import openvino.opset13 as ops

    model = core.read_model(str(xml))
    changed = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() != "FakeQuantize" or not is_weight_quantizer(op):
            continue
        limits = [op.input_value(i).get_node() for i in range(1, 5)]
        data = [limit.get_data() for limit in limits]
        if all(np.prod(d.shape[1:]) == 1 for d in data):
            continue
        for index, values in enumerate(data, start=1):
            axes = tuple(range(1, values.ndim))
            reduced = (
                values.min(axis=axes, keepdims=True)
                if index in (1, 3)
                else values.max(axis=axes, keepdims=True)
            )
            op.input(index).replace_source_output(ops.constant(reduced).output(0))
        changed += 1
    model.validate_nodes_and_infer_types()
    return model, changed


def bypassed(core: Any, model: Any) -> Any:
    clone = model.clone()
    for op in clone.get_ordered_ops():
        if op.get_type_name() != "FakeQuantize" or is_weight_quantizer(op):
            continue
        op.output(0).replace(op.input_value(0))
    clone.validate_nodes_and_infer_types()
    return clone


def cpu(core: Any, model: Any, inputs: list[list[np.ndarray]]) -> np.ndarray:
    compiled = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    return np.stack([np.asarray(compiled(f)[0], np.float64).ravel() for f in inputs])


def npu(
    core: Any,
    model: Any,
    path: Path,
    inputs: list[list[np.ndarray]],
    compiler_type: str = "PLUGIN",
) -> tuple[np.ndarray, str]:
    import openvino as ov

    ov.save_model(model, str(path), compress_to_fp16=False)
    blob = device.compile_ir(core, path, compiler_type)
    runner = device.Runner(core, blob.data)
    out = np.stack([np.asarray(runner.run(f)[0], np.float64).ravel() for f in inputs])
    del runner
    return out, blob.sha256


def compare(
    on_npu: np.ndarray, on_cpu: np.ndarray, bypass: np.ndarray | None = None
) -> dict[str, Any]:
    distance = float(np.linalg.norm(on_npu - on_cpu))
    row: dict[str, Any] = {
        "distance_npu_to_cpu": distance,
        "relative_rms": distance / float(np.linalg.norm(on_cpu)),
        "top1_agrees_with_cpu": int(
            np.sum(np.argmax(on_npu, axis=1) == np.argmax(on_cpu, axis=1))
        ),
        "images": int(len(on_cpu)),
    }
    if bypass is not None:
        effect = float(np.linalg.norm(on_cpu - bypass))
        row["effect_of_bypassing_all_on_cpu"] = effect
        row["ratio"] = distance / effect if effect else None
    return row


def member_probe(core: Any, member: str, nncf: Path, work: Path) -> dict[str, Any]:
    from npu_suite import manifest as suite

    xml = nncf / member / "model.xml"
    report = json.loads(
        (REPO / "experiments" / "p7" / "nncf" / f"{member}-PLUGIN.json").read_text(
            encoding="utf-8"
        )
    )
    if sha256_file(xml) != report["ir"]["xml_sha256"]:
        raise RuntimeError(f"{xml} is not the IR its NNCF report checked")
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    model = suite.load_verified(members[member], suite.cache_root())
    inputs = feeds.guard_feeds(member, model, True, suite.cache_root())
    out: dict[str, Any] = {"xml_sha256": report["ir"]["xml_sha256"]}
    original = core.read_model(str(xml))
    variants = {"as_nncf_built_it": (original, 0)}
    variants["per_channel_activations_made_per_tensor"] = per_tensor(core, xml)
    variants["depthwise_weight_limits_per_output_channel"] = weights_per_channel(
        core, xml
    )
    for name, (ov_model, changed) in variants.items():
        on_cpu = cpu(core, ov_model, inputs)
        bypass = cpu(core, bypassed(core, ov_model), inputs)
        on_npu, blob = npu(core, ov_model, work / f"{member}-{name}.xml", inputs)
        out[name] = {
            "fake_quantizes_changed": changed,
            "blob_sha256": blob,
            **compare(on_npu, on_cpu, bypass),
        }
        print(f"{member} {name}: {out[name]}", flush=True)
    return out


def repro(core: Any, work: Path) -> dict[str, Any]:
    """The minimal graph of the module docstring, in every combination."""
    import openvino as ov
    import openvino.opset13 as ops

    rng = np.random.default_rng(20261224)
    channels = REPRO_SHAPE[1]
    # Channels of very different ranges after the clamp, as NNCF found in
    # mobilenet_v2 (upper limits 0.06 to 6).
    spread = np.geomspace(0.02, 2.0, channels).astype(np.float32)
    inputs = [
        [np.random.default_rng(seed).standard_normal(REPRO_SHAPE).astype(np.float32)]
        for seed in REPRO_SEEDS
    ]
    mixing = (np.eye(channels) * spread[:, None]).astype(np.float32)
    mixing += 0.01 * rng.standard_normal((channels, channels)).astype(np.float32)
    high_c = np.minimum(6.0, 3.0 * spread).astype(np.float32)
    depthwise = rng.standard_normal((channels, 1, 1, 3, 3)).astype(np.float32)
    dense = rng.standard_normal((channels, channels, 3, 3)).astype(np.float32) / 12.0

    def constant(array: np.ndarray) -> Any:
        return ops.constant(np.asarray(array, np.float32))

    def column_weights(w: np.ndarray) -> Any:
        """Depthwise weights as NNCF 3.5.0 writes them: a 4D f16 constant,
        Convert, Reshape to 5D, FakeQuantize with limits per output channel
        and per kernel column, `(G, 1, 1, 1, kw)`."""
        flat = w.reshape(w.shape[0], 1, w.shape[3], w.shape[4])
        node: Any = ops.convert(ops.constant(flat.astype(np.float16)), "f32")
        node = ops.reshape(node, ops.constant(np.array(w.shape)), False)
        limit = np.abs(w).max(axis=(1, 2, 3), keepdims=True)
        lo, hi = constant(-limit), constant(limit)
        return ops.fake_quantize(node, lo, hi, lo, hi, 255)

    def weight_node(w: np.ndarray, quantized: bool) -> Any:
        if not quantized:
            return constant(w)
        # As NNCF writes it: f16 constant, Convert, then for a group
        # convolution a Reshape, then a per output channel FakeQuantize.
        node: Any = ops.convert(ops.constant(w.astype(np.float16)), "f32")
        shape = [w.shape[0]] + [1] * (w.ndim - 1)
        limit = np.abs(w).reshape(w.shape[0], -1).max(axis=1).reshape(shape)
        lo, hi = constant(-limit), constant(limit)
        return ops.fake_quantize(node, lo, hi, lo, hi, 255)

    results: dict[str, Any] = {}
    for activation in ("per_channel", "per_tensor", "none"):
        for weights in ("int8 per column", "int8", "f32"):
            for kind in ("depthwise", "dense"):
                if activation == "none" and weights == "int8" and kind == "dense":
                    continue
                if weights == "int8 per column" and kind == "dense":
                    continue
                x = ops.parameter(list(REPRO_SHAPE), np.float32, name="x")
                stem = ops.convolution(
                    x,
                    constant(mixing.reshape(channels, channels, 1, 1)),
                    [1, 1],
                    [0, 0],
                    [0, 0],
                    [1, 1],
                )
                node: Any = ops.clamp(stem, 0.0, 6.0)
                if activation != "none":
                    hi = high_c if activation == "per_channel" else high_c.max()
                    shape = (1, channels, 1, 1) if np.size(hi) > 1 else (1, 1, 1, 1)
                    lo_c = constant(np.zeros(shape))
                    hi_c = constant(np.reshape(hi, shape))
                    node = ops.fake_quantize(node, lo_c, hi_c, lo_c, hi_c, 256)
                quantized = weights == "int8"
                if kind == "depthwise":
                    y = ops.group_convolution(
                        node,
                        (
                            column_weights(depthwise)
                            if weights == "int8 per column"
                            else weight_node(depthwise, quantized)
                        ),
                        [1, 1],
                        [1, 1],
                        [1, 1],
                        [1, 1],
                    )
                else:
                    y = ops.convolution(
                        node,
                        weight_node(dense, quantized),
                        [1, 1],
                        [1, 1],
                        [1, 1],
                        [1, 1],
                    )
                name = f"{activation}-{weights.replace(' ', '-')}-{kind}"
                model = ov.Model([y], [x], f"repro_{name}")
                on_cpu = cpu(core, model, inputs)
                on_npu, blob = npu(core, model, work / f"repro-{name}.xml", inputs)
                row = compare(on_npu, on_cpu)
                row.pop("top1_agrees_with_cpu")
                row["blob_sha256"] = blob
                if activation == "none" and kind == "depthwise" and weights != "f32":
                    # The trigger with the other compiler type too.
                    driver, driver_blob = npu(
                        core, model, work / f"repro-{name}-d.xml", inputs, "DRIVER"
                    )
                    row["driver"] = {
                        **compare(driver, on_cpu),
                        "blob_sha256": driver_blob,
                    }
                    row["driver"].pop("top1_agrees_with_cpu")
                label = (
                    f"{activation} activation FakeQuantize, {weights} weights, "
                    f"{kind} convolution"
                )
                results[label] = row
                print(label, row, flush=True)
    return {
        "graph": "input (1x16x28x28) -> 1x1 convolution giving the channels "
        "spreads geomspaced 0.02 to 2 -> clamp 0 to 6 -> activation "
        "FakeQuantize (256 levels, [0, min(6, 3 spread)] per channel, or "
        "[0, the largest] per tensor, or none) -> 3x3 convolution, pads 1 "
        "(GroupConvolution of 16 groups, or dense) whose weights are f32, or "
        "int8 (f16 Constant, Convert, per output channel FakeQuantize of 255 "
        "levels), or int8 as NNCF 3.5.0 writes a depthwise convolution's "
        "(4D f16 Constant, Convert, Reshape to 5D, FakeQuantize with limits "
        "of shape (G, 1, 1, 1, kw)) -> output",
        "inputs": f"standard normal, seeds {list(REPRO_SEEDS)}",
        "error": "RMS of NPU minus CPU over RMS of CPU, CPU f32",
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    import openvino as ov

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nncf", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--members", default=",".join(TRAINED))
    args = parser.parse_args(argv)
    core = ov.Core()
    if "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    args.work.mkdir(parents=True, exist_ok=True)
    sha, dirty = git_state()
    document: dict[str, Any] = {
        "schema": "npu-nncf-attribution/1",
        "measured_at": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
        },
        "environment": device.environment(core, "PLUGIN"),
        "inputs": f"the guard's regular images, selection positions "
        f"{list(feeds.GUARD_IMAGES)}",
        "cpu": "OpenVINO CPU plugin, INFERENCE_PRECISION_HINT f32",
        "members": {},
    }
    try:
        for member in args.members.split(","):
            document["members"][member] = member_probe(
                core, member, args.nncf, args.work
            )
        document["repro"] = repro(core, args.work)
    except DeviceTimeout as exc:
        print(f"the NPU did not answer: {exc}. Stopping.", file=sys.stderr)
        return 3
    OUT.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {OUT.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
