# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P7's numbers in one file, recomputed from the committed result files.

    python scripts/quant_summary.py [--check]

Reads the D-0080 guard reports, the headline, the accuracy summary and its
per image files, the SQNR files, and the latency, throughput and compile
cells of `experiments/p7/`, and writes `experiments/p7/summary.json`:

* `guard`: per member, configuration and compiler type, whether the report
  passed, the differential's ratio range, the quantizers inert on the
  device at the guard's inputs (the key `dropped`, P7's name for them, which
  D-0100 corrected) and those inert in the reference, the red proof and the
  profile's DPU layer count;
* `accuracy`: ImageNetV2 top-1 and top-5 of FP32, FP16, the headline INT8
  build and NNCF per trained member, with NNCF against this project's
  headline INT8 as a paired delta;
* `latency`: device time per variant and session, and the ratios the
  prediction `p7-int8-latency` names, each with its bracket and whether it
  was met;
* `coverage`: per member, the INT8 build's DPU contraction layers and their
  summed DPU busy time against FP16's same layers (median over the
  profiled runs of the first session's latency cell);
* `sqnr`: computed output SQNR of every configuration and device SQNR.

docs/QUANTIZATION.md and the README's INT8 table quote this file; CI
recomputes it (`--check`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_quant import accuracy, methods  # noqa: E402
from npu_quant.guard import device_inert  # noqa: E402

P7 = REPO / "experiments" / "p7"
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
SESSIONS = ("s1", "s2")

# The brackets of experiments/predictions/p7-int8-latency.md, as written.
LATENCY_PREDICTION = "p7-int8-latency"
INT8_OVER_FP16 = {
    "resnet18": (0.40, 0.85),
    "mobilenet_v2": (0.60, 1.05),
    "mobilenet_v3_small": (0.70, 1.15),
    "efficientnet_b0": (0.65, 1.10),
    **{m: (0.80, 1.20) for m in SYNTHETIC},
}
SYNTHETIC_MEDIAN = (0.85, 1.10)
NNCF_OVER_INT8 = (0.60, 1.05)
THROUGHPUT_TOLERANCE = 0.15
WARM_COMPILE = (0.8, 1.6)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def within(value: float | None, bracket: tuple[float, float]) -> bool | None:
    return None if value is None else bracket[0] <= value <= bracket[1]


def suffix(compiler: str) -> str:
    return "" if compiler == "PLUGIN" else f"-{compiler}"


# The brackets of experiments/predictions/p7-int8-accuracy.md, as written,
# in percentage points of top-1 and top-5 (the same bracket for both).
ACCURACY_PREDICTION = "p7-int8-accuracy"
INT8_MINUS_FP32 = {
    "resnet18": (-1.5, 0.3),
    "mobilenet_v2": (-3.0, 0.3),
    "mobilenet_v3_small": (-52.7, -39.7),
    "efficientnet_b0": (-12.0, -2.0),
}
WITHIN_BEST = 1.0
NNCF_MINUS_INT8 = {"resnet18": (-1.0, 1.0), "efficientnet_b0": (-1.0, 10.0)}
FP16_DRIVER_MINUS_FP32 = (-0.3, 0.3)


def accuracy_answers(acc: dict[str, Any]) -> dict[str, Any]:
    """Each point of `p7-int8-accuracy`, with its value and whether it was
    met; None where the value does not exist (and why)."""
    out: dict[str, Any] = {}
    for member, entry in acc.items():
        runs = entry["runs"]
        ours = runs.get("int8_headline")
        points: dict[str, Any] = {}
        for k in ("top1", "top5"):
            value = (
                ours["percent"]["delta_vs_fp32"][k]["delta"]
                if ours is not None
                else None
            )
            points[f"int8_minus_fp32_{k}"] = {
                "value": value,
                "bracket": INT8_MINUS_FP32[member],
                "met": within(value, INT8_MINUS_FP32[member]),
            }
        best = max(
            (100 * c["top1"]["value"] for c in entry["int8_configs"].values()),
            default=None,
        )
        gap = None if best is None or ours is None else best - ours["percent"]["top1"]
        points["headline_within_1_of_best"] = {
            "best_top1": best,
            "gap": gap,
            "met": None if gap is None else gap <= WITHIN_BEST,
        }
        if member in NNCF_MINUS_INT8:
            delta = entry.get("nncf_vs_int8_headline")
            value = None if delta is None else delta["percent"]["top1"]["delta"]
            points["nncf_minus_int8_top1"] = {
                "value": value,
                "bracket": NNCF_MINUS_INT8[member],
                "met": within(value, NNCF_MINUS_INT8[member]),
                "why_none": (
                    None
                    if value is not None
                    else "NNCF's model failed its check (D-0089, D-0095)"
                ),
            }
        driver = runs.get("fp16_driver")
        if driver is not None:
            value = driver["percent"]["delta_vs_fp32"]["top1"]["delta"]
            points["fp16_driver_minus_fp32_top1"] = {
                "value": value,
                "bracket": FP16_DRIVER_MINUS_FP32,
                "met": within(value, FP16_DRIVER_MINUS_FP32),
            }
        out[member] = points
    return {"prediction": ACCURACY_PREDICTION, "members": out}


# =============================================================================
# Guard.
# =============================================================================


def guard_summary() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted((P7 / "guard").glob("*.json")):
        report = load(path)
        if report.get("schema") != "npu-int8-guard/2":
            continue
        differential = report.get("differential") or {}
        profile = report.get("profile") or {}
        out.setdefault(report["member"], {}).setdefault(report["config"], {})[
            report["compiler_type"]
        ] = {
            "passed": report["passed"],
            "bound_passed": report["bound"]["passed"],
            "quantizers": differential.get("quantizers"),
            "min_ratio": differential.get("min_ratio"),
            "max_ratio": differential.get("max_ratio"),
            "dropped": device_inert(differential),
            "inert": len(differential.get("inert") or []),
            "red_proof": report.get("red_proof"),
            "profile_dpu_layers": (
                f"{profile.get('present_on_dpu')}/{profile.get('quantized_ops')}"
            ),
            "report": path.relative_to(REPO).as_posix(),
        }
    return out


# =============================================================================
# Accuracy.
# =============================================================================


def ranks_of(member: str, run: str) -> str | None:
    document = load(P7 / "accuracy" / "imagenetv2" / f"{member}-{run}.json")
    return None if document is None else str(document["ranks"])


def points(delta: dict[str, Any]) -> dict[str, Any]:
    """A paired delta in percentage points, as the README prints it."""
    return {
        "delta": 100 * delta["delta"],
        "ci95": [100 * c for c in delta["ci95"]],
    }


def percent(row: dict[str, Any]) -> dict[str, Any]:
    """A run's top-1, top-5 and deltas in percent, as the README prints them."""
    out: dict[str, Any] = {}
    for k in ("top1", "top5"):
        out[k] = 100 * row[k]["value"]
        out[f"{k}_ci95"] = [100 * c for c in row[k]["ci95"]]
    for key, value in row.items():
        if key.startswith("delta_vs_"):
            out[key] = {k: points(value[k]) for k in ("top1", "top5")}
    return out


def accuracy_summary(headline: dict[str, Any]) -> dict[str, Any]:
    summary = load(P7 / "accuracy" / "summary.json")
    if summary is None:
        return {}
    data = summary["datasets"].get("imagenetv2", {})
    out: dict[str, Any] = {}
    for member in TRAINED:
        rows = data.get(member, {})
        config = headline["headline"].get(member)
        compiler = headline["compiler_type"].get(member, "PLUGIN")
        ours = f"int8-{config}{suffix(compiler)}" if config else None
        picked: dict[str, Any] = {}
        for label, run in (
            ("fp32", "fp32"),
            ("fp16", "fp16"),
            ("fp16_driver", "fp16-DRIVER"),
            ("int8_headline", ours),
            ("nncf", "nncf"),
        ):
            if run is not None and run in rows:
                picked[label] = {"run": run, **rows[run], "percent": percent(rows[run])}
        nncf_report = load(P7 / "nncf" / f"{member}-PLUGIN.json")
        entry: dict[str, Any] = {
            "headline_config": config,
            "compiler_type": compiler,
            "nncf_check_passed": None if nncf_report is None else nncf_report["passed"],
            "runs": picked,
            "int8_configs": {
                name: {
                    "top1": row["top1"],
                    "top5": row["top5"],
                    "delta_vs_fp32_top1": row.get("delta_vs_fp32", {}).get("top1"),
                }
                for name, row in sorted(rows.items())
                if name.startswith("int8-")
            },
        }
        a, b = ranks_of(member, "nncf"), ranks_of(member, ours) if ours else None
        if a is not None and b is not None:
            delta = {
                "top1": accuracy.paired_delta(a, b, 1),
                "top5": accuracy.paired_delta(a, b, 5),
            }
            entry["nncf_vs_int8_headline"] = {
                **delta,
                "percent": {k: points(v) for k, v in delta.items()},
            }
        out[member] = entry
    return out


# =============================================================================
# Latency, throughput, compile and coverage.
# =============================================================================


def cell(folder: Path, member: str, mode: str) -> Any:
    found = sorted(folder.glob(f"{member}-O0-*-{mode}.json"))
    return load(found[0]) if len(found) == 1 else None


def device_median(document: Any) -> float | None:
    if document is None or not document["metrics"].get("device_us"):
        return None
    return float(document["metrics"]["device_us"]["median"])


def session_ratio(
    times: dict[str, list[float | None]], top: str, bottom: str
) -> float | None:
    """The median over the sessions of each session's ratio, or None unless
    every session has both cells."""
    pairs = [
        t / b
        for t, b in zip(times[top], times[bottom], strict=True)
        if t is not None and b is not None
    ]
    return statistics.median(pairs) if len(pairs) == len(SESSIONS) else None


def latency_summary(headline: dict[str, Any]) -> dict[str, Any]:
    root = P7 / "latency"
    out: dict[str, Any] = {}
    synthetic_ratios: list[float] = []
    for member in TRAINED + SYNTHETIC:
        compiler = headline["compiler_type"].get(member, "PLUGIN")
        partner = "fp16" if compiler == "PLUGIN" else f"fp16-{compiler.lower()}"
        variants = {
            "fp16": "fp16",
            "fp16_partner": partner,
            "int8": "int8",
            "nncf": "nncf",
        }
        times: dict[str, list[float | None]] = {}
        for label, folder in variants.items():
            times[label] = [
                device_median(cell(root / s / folder, member, "latency"))
                for s in SESSIONS
            ]

        int8_ratio = session_ratio(times, "int8", "fp16_partner")
        entry: dict[str, Any] = {
            "compiler_type": compiler,
            "device_us": times,
            "int8_over_fp16": {
                "value": int8_ratio,
                "fp16_partner": partner,
                "bracket": INT8_OVER_FP16[member],
                "met": within(int8_ratio, INT8_OVER_FP16[member]),
            },
        }
        if compiler != "PLUGIN":
            entry["int8_over_fp16_plugin"] = session_ratio(times, "int8", "fp16")
            entry["fp16_partner_over_fp16_plugin"] = session_ratio(
                times, "fp16_partner", "fp16"
            )
        if member in TRAINED:
            nncf = session_ratio(times, "nncf", "int8")
            entry["nncf_over_int8"] = {
                "value": nncf,
                "bracket": NNCF_OVER_INT8,
                "met": within(nncf, NNCF_OVER_INT8),
            }
        elif int8_ratio is not None:
            synthetic_ratios.append(int8_ratio)
        entry["throughput"] = throughput_entry(member, partner, int8_ratio)
        entry["compile"] = compile_entry(member, partner)
        entry["coverage"] = coverage_entry(member, partner)
        out[member] = entry
    median = (
        statistics.median(synthetic_ratios)
        if len(synthetic_ratios) == len(SYNTHETIC)
        else None
    )
    return {
        "prediction": LATENCY_PREDICTION,
        "members": out,
        "synthetic_median_int8_over_fp16": {
            "value": median,
            "bracket": SYNTHETIC_MEDIAN,
            "met": within(median, SYNTHETIC_MEDIAN),
        },
    }


def rates(document: Any) -> dict[int, float] | None:
    if document is None:
        return None
    return {
        int(r["in_flight"]): float(r["rate"]["median"])
        for r in document["metrics"]["inferences_per_s"]
    }


def throughput_entry(
    member: str, partner: str, device_ratio: float | None
) -> dict[str, Any]:
    root = P7 / "throughput"
    fp16 = rates(cell(root / partner, member, "throughput"))
    int8 = rates(cell(root / "int8", member, "throughput"))
    nncf = rates(cell(root / "nncf", member, "throughput"))
    entry: dict[str, Any] = {"fp16": fp16, "int8": int8, "nncf": nncf}
    if fp16 and int8:
        value = int8[4] / fp16[4]
        expected = None if device_ratio is None else 1.0 / device_ratio
        entry["int8_over_fp16_at_4"] = {
            "value": value,
            "reciprocal_of_device_ratio": expected,
            "tolerance": THROUGHPUT_TOLERANCE,
            "met": (
                None
                if expected is None
                else abs(value - expected) <= THROUGHPUT_TOLERANCE
            ),
        }
    return entry


def compile_medians(document: Any) -> dict[str, float] | None:
    if document is None:
        return None
    m = document["metrics"]
    return {
        "cold_ms": float(m["cold_ms"]["median"]),
        "warm_ms": float(m["warm_ms"]["median"]),
    }


def compile_entry(member: str, partner: str) -> dict[str, Any]:
    root = P7 / "compile"
    fp16 = compile_medians(cell(root / partner, member, "compile"))
    int8 = compile_medians(cell(root / "int8", member, "compile"))
    nncf = compile_medians(cell(root / "nncf", member, "compile"))
    entry: dict[str, Any] = {"fp16": fp16, "int8": int8, "nncf": nncf}
    if fp16 and int8:
        value = int8["warm_ms"] / fp16["warm_ms"]
        entry["warm_int8_over_fp16"] = {
            "value": value,
            "bracket": WARM_COMPILE,
            "met": within(value, WARM_COMPILE),
        }
        entry["cold_int8_over_fp16"] = int8["cold_ms"] / fp16["cold_ms"]
    return entry


CONTRACTIONS = ("Convolution", "GroupConvolution", "MatMul", "FullyConnected")


def contraction_layers(document: Any) -> dict[str, float] | None:
    """Each contraction layer's median DPU busy time, by name (ADR 0045:
    the busy time, not the span, is a property of the layer)."""
    if document is None:
        return None
    layers = document["metrics"].get("profile", {}).get("layers") or []
    out: dict[str, float] = {}
    for layer in layers:
        if not any(c in layer["layer_type"] for c in CONTRACTIONS):
            continue
        if layer.get("dpu_us"):
            out[layer["name"]] = float(layer["dpu_us"]["median"])
    return out


def coverage_entry(member: str, partner: str) -> dict[str, Any]:
    root = P7 / "latency" / SESSIONS[0]
    fp16 = contraction_layers(cell(root / partner, member, "latency"))
    int8 = contraction_layers(cell(root / "int8", member, "latency"))
    if not fp16 or not int8:
        return {}
    common = sorted(set(fp16) & set(int8))
    faster = sum(1 for n in common if int8[n] < fp16[n])
    return {
        "contraction_layers_fp16": len(fp16),
        "contraction_layers_int8": len(int8),
        "matched_by_name": len(common),
        "int8_faster": faster,
        "dpu_busy_us_fp16": sum(fp16[n] for n in common),
        "dpu_busy_us_int8": sum(int8[n] for n in common),
    }


# =============================================================================
# SQNR.
# =============================================================================


def sqnr_summary() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for member in TRAINED + SYNTHETIC:
        document = load(P7 / "sqnr" / f"{member}.json")
        if document is None:
            continue
        out[member] = {
            "computed_output_db": {
                c: document["computed"][c]["output_db"] for c in methods.CONFIGS
            },
            "computed_layer_db_median": {
                c: document["computed"][c]["layer_db_median"] for c in methods.CONFIGS
            },
            "device_output_db": {
                name: v["output_db"]
                for name, v in (document.get("device") or {})
                .get("variants", {})
                .items()
            },
        }
    return out


def environment() -> dict[str, Any]:
    """The versions behind the numbers, from a guard and an NNCF report."""
    guard = load(P7 / "guard" / "resnet18-minmax-symmetric-PLUGIN.json")
    nncf = load(P7 / "nncf" / "resnet18-PLUGIN.json")
    if guard is None:
        return {}
    env = guard["environment"]
    return {
        "openvino_version": env["openvino_version"].split("-")[0],
        "npu_driver_version": env["driver_version"],
        "compiler_versions": env["compiler_versions"],
        "nncf_version": nncf["nncf"]["nncf_version"] if nncf else None,
    }


def document() -> dict[str, Any]:
    headline = load(P7 / "headline.json") or {"headline": {}, "compiler_type": {}}
    acc = accuracy_summary(headline)
    return {
        "schema": "npu-p7-summary/1",
        "environment": environment(),
        "headline": headline["headline"],
        "compiler_type": headline["compiler_type"],
        "guard": guard_summary(),
        "accuracy": acc,
        "accuracy_prediction": accuracy_answers(acc),
        "latency": latency_summary(headline),
        "sqnr": sqnr_summary(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    target = P7 / "summary.json"
    if args.check:
        same = target.is_file() and target.read_text(encoding="utf-8") == text
        print("summary: identical" if same else "summary: DIFFERS")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
