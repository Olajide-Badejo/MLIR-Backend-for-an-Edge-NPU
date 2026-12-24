# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The P7-B audit of the INT8 collapses: which quantizer loses the signal.

    python scripts/quant_audit.py localize --member M --config C --work <dir>
    python scripts/quant_audit.py entropy --member M
    python scripts/quant_audit.py high-sqnr --member M --config C --work <dir>

Everything runs in the reference interpreter (float64, exact), on images no
calibration saw, and never on ImageNetV2 (ADR 0055).

`localize` builds the member's float module, its quantized module at
`config` and the weights only module (`npu-quantize activations=false`),
and measures the output SQNR against the float module on the SQNR images
of `scripts/sqnr.py` (16 selection images) for:

- the whole INT8 model, the weights alone, the activations alone;
- each activation quantizer alone (every other one off, weights float);
- each layer's weights and bias alone (every other layer float, no
  activation quantizer), unless `--skip-weights`.

An activation quantizer whose output SQNR alone is below `CULPRIT_DB`, or
the lowest one, is a culprit. For each culprit it records the calibration
statistics and the chosen range, scale, zero point and f16 limits; the
tensor's distribution per channel on 50 selection images and how many
quantization levels each channel spans; and the consumer's weight scales
per channel, the axis they are applied on and the weight layout. Then the
counterfactuals, each scored by SQNR and by top-1 on the whole selection
split (500 images): the INT8 model as built, the INT8 model with the
culprits off, and with the culprits quantized per channel (each channel's
min-max range over the 300 calibration images, uint8 asymmetric).
Writes `experiments/p7/audit/<member>-<config>.json`.

`entropy` compares, for every quantized tensor of the member, this
project's KL threshold (`methods.entropy_symmetric`) with TensorRT's search
as published (Migacz 2017, 128 levels; and with this project's levels, 256
for an unsigned tensor), NVIDIA's pytorch-quantization search, this
project's search with the first bin's count replaced by the second's, and
onnxruntime's Entropy calibrator on the same calibration images (the
cross-check's files). All on the committed histograms; writes
`experiments/p7/audit/<member>-entropy.json`. With `--selection`, the
entropy-symmetric model with every range from the pytorch-quantization
search is also scored on the selection split.

`high-sqnr` explains every quantized layer whose computed SQNR in
`experiments/p7/sqnr/<member>.json` is above 100 dB: whether its input is
quantized, how many of its input values are nonzero on the SQNR images, and
the SQNR its output would have if it were its bias alone, with only the
i32 bias rounding as error.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, Final

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

import sqnr as sqnr_script  # noqa: E402
from npu_bench.results import git_state  # noqa: E402
from npu_compile.pipeline import Quantization, build_ir, sha256_file  # noqa: E402
from npu_frontend import refexec  # noqa: E402
from npu_frontend.mlir_reader import Function, read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import accuracy, audit, methods  # noqa: E402
from npu_suite import dataset  # noqa: E402

OUT: Final[Path] = REPO / "experiments" / "p7" / "audit"
CALIBRATION: Final[Path] = REPO / "experiments" / "p7" / "calibration"
CROSSCHECK: Final[Path] = REPO / "experiments" / "p7" / "crosscheck"
#: An activation quantizer that alone takes the output below this is a culprit.
CULPRIT_DB: Final[float] = 20.0
#: The selection images whose per channel distribution is recorded.
DISTRIBUTION_IMAGES: Final[tuple[int, ...]] = tuple(range(0, 500, 10))
#: A channel spanning fewer levels than this on the selection images is starved.
STARVED_LEVELS: Final[int] = 16


def write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def manifest() -> dict[str, Any]:
    sha, dirty = git_state()
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
    }


def build(
    member: str, work: Path, config: str | None, activations: bool = True
) -> tuple[Path, Function]:
    folder = (
        work
        / member
        / ("float" if config is None else f"{config}-{'all' if activations else 'w'}")
    )
    q = (
        Quantization(CALIBRATION / f"{member}.json", config, activations)
        if config
        else None
    )
    ir = build_ir(sqnr_script.model_of(member), folder, member, quantization=q)
    return ir.npu, read_function(verify(ir.npu.read_text(encoding="utf-8")).generic)


def output(function: Function, feeds: list[list[np.ndarray]]) -> np.ndarray:
    return np.concatenate(
        [
            np.concatenate(
                [np.ravel(r.value) for r in refexec.execute(function, f, samples=0)]
            )
            for f in feeds
        ]
    )


def selection_tensors(member: str, work: Path) -> np.ndarray:
    from npu_quant import feeds
    from npu_suite import manifest as suite

    transform = dataset.PREPROCESSING[member]
    return np.asarray(
        feeds.image_tensors(
            dataset.SELECTION.samples(suite.cache_root()),
            transform,
            dataset.SELECTION.listing,
            work / "tensors",
            f"selection-{transform.resize}-{transform.crop}-{transform.interpolation}",
        )
    )


def selection_score(function: Function, images: np.ndarray) -> dict[str, Any]:
    from npu_suite import manifest as suite

    labels = [s.label for s in dataset.SELECTION.samples(suite.cache_root())]
    logits = np.stack(
        [
            np.ravel(
                refexec.execute(function, [np.asarray(images[i : i + 1])], samples=0)[
                    0
                ].value
            )
            for i in range(len(images))
        ]
    )
    ranks = accuracy.ranks_of(logits, labels)
    return {
        "top1": accuracy.accuracy(ranks, 1),
        "top5": accuracy.accuracy(ranks, 5),
        "ranks": ranks,
    }


def values_of(
    function: Function,
    names: Collection[str],
    feeds: list[list[np.ndarray]],
) -> dict[str, np.ndarray]:
    """The exact values of the named SSA results over the feeds, stacked."""
    got: dict[str, list[np.ndarray]] = {n: [] for n in names}

    def observe(name: str, value: np.ndarray) -> None:
        if name in got:
            got[name].append(np.asarray(value, dtype=np.float64))

    for feed in feeds:
        refexec.execute(function, feed, samples=0, observe=observe)
    return {n: np.concatenate(v, axis=0) for n, v in got.items()}


def f16_limits(scale: float, zero: int, storage: str) -> list[float]:
    """The FakeQuantize limits -O0 writes, `s (qmin - z)` and `s (qmax - z)`
    rounded to f16 (ADR 0038)."""
    low, high = (0, 255) if storage == "ui8" else (-128, 127)
    return [
        float(np.float16(scale * (low - zero))),
        float(np.float16(scale * (high - zero))),
    ]


# =============================================================================
# localize
# =============================================================================


def culprit_record(
    member: str,
    config: str,
    pair: audit.Pair,
    float_fn: Function,
    quantized: Function,
    calibration: dict[str, Any],
    images: np.ndarray,
) -> dict[str, Any]:
    """What the brief asks of a culprit: its calibration statistics and
    chosen range, its distribution on selection images, its consumers'
    weight scales and layout, the zero point and f16 limits, and outliers."""
    producer = audit.producer_in(float_fn, quantized, pair)
    index = float_fn.operations.index(producer)
    key = f"op:{index}"
    value = calibration[key]
    chosen = value["parameters"][config]
    feeds = [[np.asarray(images[i : i + 1])] for i in DISTRIBUTION_IMAGES]
    tensor = values_of(float_fn, [producer.result], feeds)[producer.result]
    axes = (0, 2, 3) if tensor.ndim == 4 else (0,)
    lo = tensor.min(axis=axes)
    hi = tensor.max(axis=axes)
    flat = np.moveaxis(tensor, 1, 0).reshape(tensor.shape[1], -1)
    p9999 = np.percentile(np.abs(flat), 99.99, axis=1)
    rms = np.sqrt(np.mean(flat**2, axis=1))
    scale = float(chosen["scale"])
    clip_lo, clip_hi = chosen["range"]
    levels = (np.minimum(hi, clip_hi) - np.maximum(lo, clip_lo)) / scale
    channels = [
        {
            "channel": c,
            "min": round(float(lo[c]), 6),
            "max": round(float(hi[c]), 6),
            "abs_p99_99": round(float(p9999[c]), 6),
            "rms": round(float(rms[c]), 6),
            "levels_spanned": round(float(levels[c]), 2),
            "clipped": bool(hi[c] > clip_hi or lo[c] < clip_lo),
        }
        for c in range(len(lo))
    ]
    by_result = {op.result: op for op in quantized.operations}
    float_by_result = {op.result: op for op in float_fn.operations}
    consumers = []
    for op in quantized.operations:
        if (
            op.name not in audit.CONTRACTIONS
            or op.operands[0] != pair.dequantize.result
        ):
            continue
        weights = by_result[op.operands[1]]
        float_op = audit.float_counterpart(float_fn, op)
        float_weights = np.asarray(
            float_by_result[float_op.operands[1]].attributes["value"]
        )
        axis = int(weights.attributes.get("axis", 0))
        moved = np.moveaxis(float_weights, axis, 0)
        consumers.append(
            {
                "name": op.location,
                "op": f"npu.{op.name}",
                "group": int(op.attributes.get("group", 1)),
                "weight_shape": list(float_weights.shape),
                "weight_axis": axis,
                "output_channels_on_axis": int(float_weights.shape[axis]),
                "weight_scales": [float(s) for s in weights.attributes["scales"]],
                "weight_abs_max": [
                    round(float(m), 6)
                    for m in np.abs(moved.reshape(moved.shape[0], -1)).max(axis=1)
                ],
            }
        )
    median_rms = float(np.median(rms))
    return {
        "name": pair.name,
        "key": key,
        "producer": f"npu.{producer.name}",
        "shape": list(producer.result_type.shape),
        "calibration": {
            "min": value["min"],
            "max": value["max"],
            "range": chosen["range"],
            "scale": scale,
            "zero_point": chosen["zero_point"],
            "storage": chosen["storage"],
            "f16_limits": f16_limits(
                scale, int(chosen["zero_point"]), chosen["storage"]
            ),
        },
        "selection": {
            "images": f"positions {DISTRIBUTION_IMAGES[0]} to "
            f"{DISTRIBUTION_IMAGES[-1]} step 10",
            "min": float(tensor.min()),
            "max": float(tensor.max()),
            "channels": channels,
            "starved_channels": [
                c["channel"] for c in channels if c["levels_spanned"] < STARVED_LEVELS
            ],
            "outlier_channels": [
                c for c in range(len(lo)) if float(hi[c]) > 8.0 * float(np.median(hi))
            ],
            "median_channel_rms": median_rms,
        },
        "consumers": consumers,
    }


def per_channel_ranges(
    float_fn: Function, quantized: Function, member: str, work: Path, names: list[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each named value's per channel min and max over the 300 calibration
    images (law 4: the counterfactual's ranges see no selection image)."""
    from npu_quant import feeds
    from npu_suite import manifest as suite

    transform = dataset.PREPROCESSING[member]
    images = np.asarray(
        feeds.image_tensors(
            dataset.CALIBRATION.samples(suite.cache_root()),
            transform,
            dataset.CALIBRATION.listing,
            work / "tensors",
            f"calibration-{transform.resize}-{transform.crop}-"
            f"{transform.interpolation}",
        )
    )
    pairs = {p.name: p for p in audit.activation_pairs(quantized)}
    wanted = {audit.producer_in(float_fn, quantized, pairs[n]).result: n for n in names}
    low: dict[str, np.ndarray] = {}
    high: dict[str, np.ndarray] = {}

    def observe(name: str, value: np.ndarray) -> None:
        if name not in wanted:
            return
        n = wanted[name]
        axes = (0, 2, 3) if value.ndim == 4 else (0,)
        lo, hi = value.min(axis=axes), value.max(axis=axes)
        low[n] = np.minimum(low[n], lo) if n in low else lo
        high[n] = np.maximum(high[n], hi) if n in high else hi

    for i in range(len(images)):
        refexec.execute(
            float_fn, [np.asarray(images[i : i + 1])], samples=0, observe=observe
        )
    return {n: (low[n], high[n]) for n in names}


def localize(args: argparse.Namespace) -> int:
    member, config, work = args.member, args.config, args.work
    calibration_doc = json.loads(
        (CALIBRATION / f"{member}.json").read_text(encoding="utf-8")
    )
    calibration = {v["key"]: v for v in calibration_doc["values"]}
    _, float_fn = build(member, work, None)
    npu_path, quantized = build(member, work, config)
    _, weights_only = build(member, work, config, activations=False)
    feeds = sqnr_script.inputs_of(member)
    reference = output(float_fn, feeds)

    def db(function: Function) -> float | None:
        return sqnr_script.sqnr_db(reference, output(function, feeds))

    pairs = audit.activation_pairs(quantized)
    names = [p.name for p in pairs]
    contractions = [
        op.location for op in quantized.operations if op.name in ("conv2d", "matmul")
    ]
    whole = {
        "int8": db(quantized),
        "weights_only": db(weights_only),
        "activations_only": db(
            audit.variant(quantized, float_fn, activations=None, float_weights=None)
        ),
    }
    print(f"{member} {config}: {whole}", flush=True)
    alone: dict[str, float | None] = {}
    for pair in pairs:
        alone[pair.name] = db(
            audit.variant(
                quantized, float_fn, activations={pair.name}, float_weights=None
            )
        )
        print(f"  activation {pair.name}: {alone[pair.name]}", flush=True)
    weights_alone: dict[str, float | None] = {}
    for name in [] if args.skip_weights else contractions:
        weights_alone[name] = db(
            audit.variant(
                weights_only,
                float_fn,
                activations=None,
                float_weights=[c for c in contractions if c != name],
            )
        )
        print(f"  weights {name}: {weights_alone[name]}", flush=True)

    finite = {k: v for k, v in alone.items() if v is not None}
    lowest = min(finite, key=lambda k: finite[k])
    culprits = [k for k, v in finite.items() if v < CULPRIT_DB] or [lowest]
    images = selection_tensors(member, work)
    records = [
        culprit_record(
            member,
            config,
            {p.name: p for p in pairs}[c],
            float_fn,
            quantized,
            calibration,
            images,
        )
        for c in culprits
    ]
    ranges = per_channel_ranges(float_fn, quantized, member, work, culprits)
    channelwise = quantized
    storage = {p.name: p.quantize.result_type.element_type for p in pairs}
    for name in culprits:
        scales, zeros = audit.per_channel_minmax(*ranges[name], storage[name])
        channelwise = audit.per_channel(channelwise, name, scales, zeros)
    off = audit.variant(
        quantized,
        float_fn,
        activations=[n for n in names if n not in culprits],
        float_weights=[],
    )
    counterfactuals: dict[str, Any] = {}
    for label, function in (
        ("int8_as_built", quantized),
        ("culprits_in_float", off),
        ("culprits_per_channel", channelwise),
    ):
        counterfactuals[label] = {
            "output_db": db(function),
            "selection": selection_score(function, images),
        }
        print(
            f"  {label}: {counterfactuals[label]['output_db']} dB, top-1 "
            f"{counterfactuals[label]['selection']['top1']['value']:.3f}",
            flush=True,
        )
    counterfactuals["culprits_per_channel"]["ranges"] = {
        n: {"min": [float(x) for x in lo], "max": [float(x) for x in hi]}
        for n, (lo, hi) in ranges.items()
    }
    document = {
        "schema": "npu-audit-localize/1",
        "member": member,
        "config": config,
        "npu_mlir_sha256": sha256_file(npu_path),
        "calibration_sha256": sha256_file(CALIBRATION / f"{member}.json"),
        "sqnr_inputs": f"selection split positions {list(sqnr_script.IMAGES)}",
        "reference": "the float module, reference interpreter, float64, exact",
        "output_db": whole,
        "activation_alone_db": alone,
        # None: not measured (`--skip-weights`); the weights only output
        # SQNR above still bounds what the weights do together.
        "weights_alone_db": None if args.skip_weights else weights_alone,
        "culprit_db": CULPRIT_DB,
        "culprits": records,
        "counterfactuals": counterfactuals,
        "manifest": manifest(),
    }
    write(OUT / f"{member}-{config}.json", document)
    return 0


# =============================================================================
# entropy
# =============================================================================


def ort_thresholds(member: str, variant: str) -> dict[str, float]:
    """onnxruntime's symmetric threshold per conv input, from a cross-check
    run: `scale * 127` (int8, zero point 0)."""
    path = CROSSCHECK / "ort" / f"{member}-{variant}.json"
    if not path.is_file():
        return {}
    quantizers = json.loads(path.read_text(encoding="utf-8"))["quantizers"]
    return {
        name: q["activation_scale"] * 127.0
        for name, q in quantizers.items()
        if "activation_scale" in q
    }


def entropy(args: argparse.Namespace) -> int:
    member = args.member
    doc = json.loads((CALIBRATION / f"{member}.json").read_text(encoding="utf-8"))
    ort_default = ort_thresholds(member, "entropy-symmetric")
    ort_2048 = ort_thresholds(member, "entropy2048-symmetric")
    rows = []
    for value in doc["values"]:
        counts = np.asarray(value["absolute_histogram"], dtype=np.int64)
        top = max(abs(value["min"]), abs(value["max"]))
        width = top / len(counts)
        unsigned = value["min"] >= 0.0
        levels = methods.symmetric_levels(unsigned)
        fixed = counts.copy()
        fixed[0] = fixed[1]
        consumer = value["consumers"][0].split()[-1]
        project = value["parameters"]["entropy-symmetric"]["range"][1]
        row = {
            "key": value["key"],
            "consumer": consumer,
            "producer": value["producer"],
            "unsigned": unsigned,
            "max_abs": top,
            "zero_bin_fraction": float(counts[0] / max(counts.sum(), 1)),
            "last_bin_fraction": float(counts[-1] / max(counts.sum(), 1)),
            "project": project,
            "trt_128_levels": audit.trt_entropy(counts, 128) * width,
            "trt_project_levels": audit.trt_entropy(counts, levels) * width,
            "nvidia_pytorch_quantization": audit.nvidia_entropy(counts, unsigned)
            * width,
            "project_first_bin_replaced": (
                methods.entropy_symmetric(methods.Histogram(0.0, top, fixed), levels)
                if counts.sum()
                else project
            ),
            "ort_entropy_default": ort_default.get(consumer),
            "ort_entropy_2048": ort_2048.get(consumer),
        }
        rows.append(row)
        print(
            f"{value['key']:>7} {consumer:>16} max {top:9.3f} project {project:8.3f} "
            f"trt128 {row['trt_128_levels']:8.3f} "
            f"trt {row['trt_project_levels']:8.3f} "
            f"nvidia {row['nvidia_pytorch_quantization']:8.3f}",
            flush=True,
        )
    document: dict[str, Any] = {
        "schema": "npu-audit-entropy/1",
        "member": member,
        "calibration_sha256": sha256_file(CALIBRATION / f"{member}.json"),
        "histogram": f"|x| over [0, max |x|], {methods.BINS} bins, "
        "300 calibration images",
        "thresholds": rows,
        "manifest": manifest(),
    }
    if args.selection:
        document["selection"] = entropy_selection(member, args.work, rows)
    write(OUT / f"{member}-entropy.json", document)
    return 0


def entropy_selection(
    member: str, work: Path, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """The entropy-symmetric model with every activation range taken from
    the pytorch-quantization search instead, beside the model as built."""
    _, float_fn = build(member, work, None)
    _, quantized = build(member, work, "entropy-symmetric")
    by_consumer = {r["consumer"]: r for r in rows}
    consumer_of: dict[str, str] = {}
    by_result = {op.result: op for op in quantized.operations}
    for op in quantized.operations:
        if op.name in audit.CONTRACTIONS:
            source = by_result.get(op.operands[0])
            if source is not None and source.name == "dequantize":
                consumer_of.setdefault(source.result, op.location)
    replaced = quantized
    for pair in audit.activation_pairs(quantized):
        row = by_consumer[consumer_of[pair.dequantize.result]]
        a = row["nvidia_pytorch_quantization"]
        p = methods.parameters(-a, a, symmetric=True, nonnegative=row["unsigned"])
        replaced = audit.retune(replaced, pair.name, p.scale, p.zero_point)
    images = selection_tensors(member, work)
    feeds = sqnr_script.inputs_of(member)
    reference = output(float_fn, feeds)
    out: dict[str, Any] = {}
    for label, function in (
        ("entropy_symmetric_as_built", quantized),
        ("entropy_symmetric_pytorch_quantization_ranges", replaced),
    ):
        out[label] = {
            "output_db": sqnr_script.sqnr_db(reference, output(function, feeds)),
            "selection": selection_score(function, images),
        }
        print(f"  {label}: {out[label]['selection']['top1']['value']:.3f}")
    return out


# =============================================================================
# high-sqnr
# =============================================================================


def high_sqnr(args: argparse.Namespace) -> int:
    member, config = args.member, args.config
    committed = json.loads(
        (REPO / "experiments" / "p7" / "sqnr" / f"{member}.json").read_text(
            encoding="utf-8"
        )
    )
    layers = committed["computed"][config]["layers_db"]
    high = {k: v for k, v in layers.items() if v is not None and v > 100.0}
    _, float_fn = build(member, args.work, None)
    _, quantized = build(member, args.work, config)
    feeds = sqnr_script.inputs_of(member)
    by_result = {op.result: op for op in quantized.operations}
    float_by_result = {op.result: op for op in float_fn.operations}
    explained = {}
    for name, value in sorted(high.items()):
        op = next(
            o
            for o in quantized.operations
            if o.location == name and o.name in audit.CONTRACTIONS
        )
        float_op = audit.float_counterpart(float_fn, op)
        source = by_result[op.operands[0]]
        inputs = values_of(quantized, [op.operands[0]], feeds)[op.operands[0]]
        float_inputs = values_of(float_fn, [float_op.operands[0]], feeds)[
            float_op.operands[0]
        ]
        if len(op.operands) > 2:
            bias_q = by_result[op.operands[2]]
            stored = np.asarray(by_result[bias_q.operands[0]].attributes["value"])
            bias = stored * np.asarray(bias_q.attributes["scales"])
            float_bias = np.asarray(
                float_by_result[float_op.operands[2]].attributes["value"]
            )
            noise = float(np.sum((bias - float_bias) ** 2))
            signal = float(np.sum(float_bias**2))
        else:
            noise, signal = 0.0, 0.0
        explained[name] = {
            "computed_db": value,
            "input_is_dequantized_activation": source.name == "dequantize",
            "weights_are_i8": by_result[op.operands[1]].name == "dequantize",
            "nonzero_inputs_quantized": int(np.count_nonzero(inputs)),
            "nonzero_inputs_float": int(np.count_nonzero(float_inputs)),
            "input_values": int(inputs.size),
            "bias_alone_db": (
                round(10.0 * np.log10(signal / noise), 3) if noise > 0 else None
            ),
        }
        print(name, explained[name], flush=True)
    write(
        OUT / f"{member}-{config}-high-sqnr.json",
        {
            "schema": "npu-audit-high-sqnr/1",
            "member": member,
            "config": config,
            "sqnr_inputs": f"selection split positions {list(sqnr_script.IMAGES)}",
            "layers": explained,
            "manifest": manifest(),
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    loc = commands.add_parser("localize")
    loc.add_argument("--member", required=True)
    loc.add_argument("--config", required=True, choices=methods.CONFIGS)
    loc.add_argument("--work", type=Path, required=True)
    loc.add_argument(
        "--skip-weights",
        action="store_true",
        help="skip each layer's weights alone (half the time on a large model)",
    )
    ent = commands.add_parser("entropy")
    ent.add_argument("--member", required=True)
    ent.add_argument("--selection", action="store_true")
    ent.add_argument("--work", type=Path)
    hi = commands.add_parser("high-sqnr")
    hi.add_argument("--member", required=True)
    hi.add_argument("--config", required=True, choices=methods.CONFIGS)
    hi.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "entropy" and args.selection and args.work is None:
        parser.error("--selection needs --work")
    commands_by_name: dict[str, Callable[[argparse.Namespace], int]] = {
        "localize": localize,
        "entropy": entropy,
        "high-sqnr": high_sqnr,
    }
    return commands_by_name[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
