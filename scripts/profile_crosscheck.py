# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Cross-check npu-run's per layer profile against OpenVINO's PERF_COUNT.

For each reference model of ``oracle_run.py`` this compiles a blob with
``PERF_COUNT=YES`` (the compiler then builds profiling into the blob), and
profiles that same blob two ways:

- OpenVINO: ``import_model`` with ``PERF_COUNT``, then ``--samples`` fresh
  infer requests, one ``infer`` and one ``get_profiling_info()`` each. A
  fresh request per sample because a request's profile is that of its first
  inference and repeats on every later call (D-0076);
- npu-run: ``--profile`` over ``--samples`` timed runs, a fresh profiling
  query per run.

It then compares, layer by layer: the names and their order, the layer
types, the execution unit (OpenVINO's ``exec_type`` against npu-run's, which
applies the same rule to the same driver fields), and the times. OpenVINO
reports whole microseconds, truncated (``duration_ns`` and ``dpu_ns + sw_ns
+ dma_ns`` cast down), so the times are compared on that scale: the median
of OpenVINO's ``real_time`` against the median of npu-run's ``duration_ns``
truncated the same way.

Usage::

    python scripts/profile_crosscheck.py [--json experiments/p1/profile_crosscheck.json]
        [--npu-run build/bin/npu-run.exe] [--models conv,...] [--samples 20]

Exit status: 0 names, types and units agree for every model; 1 they do not;
2 the environment cannot run it.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

SCHEMA = "npu-profile-crosscheck/1"

# Measured while building this script, and written into every report so the
# numbers are read the right way.
NOTES = [
    "The verdict is on layer names and order, layer types and execution "
    "units. Times are reported, not gated.",
    "DPU and DMA layer times agree to about 1 us between the two tools, "
    "except for a layer that runs after a SHAVE layer (eltwise's "
    "Subtract_66): it shows the same two modes as the SHAVE layer before "
    "it, which suggests a layer's duration includes waiting for its "
    "predecessor.",
    "SHAVE layer times are bimodal on this driver: about 5 to 6 us on most "
    "runs and about 28 to 40 us on others. Which mode a run lands in "
    "depends on the run history, not on the tool: in one 15 run npu-run "
    "trial with no warmup most runs were slow, with one warmup most were "
    "fast. OpenVINO profiles the first inference of each fresh request, so "
    "its medians sit in the slow mode, while npu-run (one warmup) sits "
    "mostly in the fast mode. The per run samples of both tools are kept so "
    "the two modes can be seen.",
    "OpenVINO sets every layer's status to EXECUTED whatever the driver "
    "reports; npu-run keeps the driver's raw status in status_raw.",
]
HERE = Path(__file__).resolve().parent


def _load_oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location("oracle_run", HERE / "oracle_run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["oracle_run"] = module
    spec.loader.exec_module(module)
    return module


oracle = _load_oracle()

PROFILE_CONFIG = {**oracle.COMPILE_CONFIG, "PERF_COUNT": True}


def openvino_profiles(
    core: Any, blob: bytes, inputs: list[Any], samples: int
) -> list[list[dict[str, Any]]]:
    compiled = core.import_model(io.BytesIO(blob), "NPU", {"PERF_COUNT": True})
    feed = {i: x for i, x in enumerate(inputs)}
    out: list[list[dict[str, Any]]] = []
    for _ in range(samples):
        request = compiled.create_infer_request()
        request.infer(feed)
        out.append(
            [
                {
                    "name": p.node_name,
                    "node_type": p.node_type,
                    "exec_type": p.exec_type,
                    "status": str(p.status.name),
                    "real_time_us": p.real_time.total_seconds() * 1e6,
                    "cpu_time_us": p.cpu_time.total_seconds() * 1e6,
                }
                for p in request.get_profiling_info()
            ]
        )
        del request
    return out


def npu_run_profile(
    npu_run: Path,
    blob_path: Path,
    input_paths: list[Path],
    samples: int,
    work: Path,
) -> dict[str, Any]:
    report_path = work / "npu_run_profile.json"
    cmd = [
        str(npu_run),
        str(blob_path),
        "--warmup",
        "1",
        "--iterations",
        str(samples),
        "--profile",
        "--quiet",
        "--json",
        str(report_path),
    ]
    cmd += [f"--input={i}={p}" for i, p in enumerate(input_paths)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"npu-run exited {proc.returncode}: {proc.stderr.strip()}")
    report: dict[str, Any] = json.loads(report_path.read_text("utf-8"))
    return report


def compare(ov: list[list[dict[str, Any]]], npu: dict[str, Any]) -> dict[str, Any]:
    layers = npu["profile"]["layers"]
    ov_names = [p["name"] for p in ov[0]]
    npu_names = [lyr["name"] for lyr in layers]
    stable_ov = all([p["name"] for p in s] == ov_names for s in ov)
    rows = []
    for lyr in layers:
        match = [i for i, n in enumerate(ov_names) if n == lyr["name"]]
        row: dict[str, Any] = {
            "name": lyr["name"],
            "npu_run_layer_type": lyr["layer_type"],
            "npu_run_exec_type": lyr["exec_type"],
            "npu_run_status_raw": lyr["status_raw"],
            "npu_run_duration_ns_median": lyr["duration_ns"]["median"],
            "npu_run_duration_ns_min": lyr["duration_ns"]["min"],
            "npu_run_duration_ns_max": lyr["duration_ns"]["max"],
            "npu_run_compute_ns_median": lyr["dpu_ns"]["median"]
            + lyr["sw_ns"]["median"]
            + lyr["dma_ns"]["median"],
            "npu_run_samples_duration_us": [
                d // 1000 for d in lyr.get("samples_duration_ns", [])
            ],
        }
        if match:
            i = match[0]
            real = [s[i]["real_time_us"] for s in ov]
            cpu = [s[i]["cpu_time_us"] for s in ov]
            row.update(
                {
                    "openvino_samples_real_time_us": real,
                    "openvino_node_type": ov[0][i]["node_type"],
                    "openvino_exec_type": ov[0][i]["exec_type"],
                    "openvino_status": ov[0][i]["status"],
                    "openvino_real_time_us_median": statistics.median(real),
                    "openvino_real_time_us_min": min(real),
                    "openvino_real_time_us_max": max(real),
                    "openvino_cpu_time_us_median": statistics.median(cpu),
                }
            )
            npu_us = int(lyr["duration_ns"]["median"] // 1000)
            row["npu_run_duration_us_median_truncated"] = npu_us
            row["real_time_median_diff_us"] = (
                row["openvino_real_time_us_median"] - npu_us
            )
            # Both ranges on OpenVINO's whole microsecond scale. Overlap of
            # the ranges, not of the medians, is the fair test for layers
            # whose time is bimodal (see NOTES).
            lo_us = lyr["duration_ns"]["min"] // 1000
            hi_us = lyr["duration_ns"]["max"] // 1000
            row["median_within_1us"] = abs(row["real_time_median_diff_us"]) <= 1.0
            row["ranges_overlap"] = (
                row["openvino_real_time_us_min"] <= hi_us
                and row["openvino_real_time_us_max"] >= lo_us
            )
            row["type_agrees"] = row["openvino_node_type"] == lyr["layer_type"]
            row["exec_type_agrees"] = row["openvino_exec_type"] == lyr["exec_type"]
        rows.append(row)
    names_agree = ov_names == npu_names
    diffs = [
        abs(r["real_time_median_diff_us"]) for r in rows if "openvino_exec_type" in r
    ]
    return {
        "layer_count_openvino": len(ov_names),
        "layer_count_npu_run": len(npu_names),
        "names_and_order_agree": names_agree,
        "openvino_names_stable_across_samples": stable_ov,
        # npu-run lines its runs up by layer name (D-0086).
        "npu_run_aligned_by": npu["profile"].get("aligned_by", "position"),
        "npu_run_runs_reordered": npu["profile"].get("runs_reordered"),
        "types_agree": all(r.get("type_agrees", False) for r in rows),
        "exec_types_agree": all(r.get("exec_type_agrees", False) for r in rows),
        "max_abs_real_time_median_diff_us": max(diffs) if diffs else None,
        "layers_median_within_1us": sum(1 for r in rows if r.get("median_within_1us")),
        "layers_ranges_overlap": sum(1 for r in rows if r.get("ranges_overlap")),
        "layers": rows,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="profile_crosscheck", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--npu-run", type=Path, default=oracle.DEFAULT_NPU_RUN)
    ap.add_argument("--models", default=",".join(oracle.MODELS))
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args(argv)
    names = [n for n in args.models.split(",") if n]

    report: dict[str, Any] = {"schema": SCHEMA, "notes": NOTES, "models": {}}
    import openvino as ov

    core = ov.Core()
    if "NPU" not in core.available_devices or not args.npu_run.is_file():
        print("result: environment (no NPU, or npu-run not built)")
        return 2
    report["manifest"] = oracle.base_manifest(core)
    report["manifest"]["compile_config"] = PROFILE_CONFIG
    report["config"] = {"samples": args.samples, "models": names}
    ok = True
    with tempfile.TemporaryDirectory(prefix="npu-profile-") as tmp:
        work = Path(tmp)
        for name in names:
            model = oracle.MODELS[name]
            ov_model, inputs = model.build()
            stream = io.BytesIO()
            core.compile_model(ov_model, "NPU", PROFILE_CONFIG).export_model(stream)
            blob = stream.getvalue()
            mdir = work / name
            mdir.mkdir()
            blob_path = mdir / f"{name}.perf.blob"
            blob_path.write_bytes(blob)
            input_paths = []
            for i, x in enumerate(inputs):
                p = mdir / f"input{i}.npy"
                np.save(p, x)
                input_paths.append(p)
            ov_prof = openvino_profiles(core, blob, inputs, args.samples)
            npu = npu_run_profile(
                args.npu_run, blob_path, input_paths, args.samples, mdir
            )
            result = compare(ov_prof, npu)
            result["blob_sha256"] = oracle.sha256(blob)
            result["blob_bytes"] = len(blob)
            result["npu_run_property_flags"] = npu["graph"]["property_flags"]
            result["npu_run_manifest"] = npu["manifest"]
            report["models"][name] = result
            agree = (
                result["names_and_order_agree"]
                and result["types_agree"]
                and result["exec_types_agree"]
            )
            ok = ok and agree
            print(
                f"{name:<8} layers {result['layer_count_npu_run']:>3} "
                f"names {result['names_and_order_agree']} types "
                f"{result['types_agree']} units {result['exec_types_agree']} "
                f"medians within 1 us {result['layers_median_within_1us']}, "
                f"ranges overlap {result['layers_ranges_overlap']}, "
                f"max |median diff| "
                f"{result['max_abs_real_time_median_diff_us']} us"
            )
    report["result"] = "pass" if ok else "fail"
    print(f"result: {report['result']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(report, indent=2) + "\n", "utf-8", newline="\n"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
