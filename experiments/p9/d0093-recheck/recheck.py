#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The recheck of D-0093 and D-0099 (D-0100): are the quantizers the guard
called dropped absent from their blobs, or only inert on the device at the
guard's inputs?

    python experiments/p9/d0093-recheck/recheck.py STAGE --work DIR [--cases 0,1]

with ``NPU_SUITE_CACHE`` and ``NPU_TOOLS_DIR`` set. The nine cases are
`cases.json`: the eight configurations P7 excluded (D-0093) and the one
-O2 variant P8 excluded (D-0099), each with the pair its committed guard
report named. Every case is rebuilt with `scripts/int8_guard.py`'s own
build and refused unless its module and its blob have the sha256 the
committed report names. Every device wait goes through
`npu_quant.device.Runner` (10 s timeout). The stages, each writing
`<stage>.json` beside this file:

* ``reproduce``: the guard's differential for the pair, and for one
  control pair the guard found applied, with ``NPU_QDQ_OPTIMIZATION``
  unset, NO and YES; whether each blob is the committed one.
* ``presence``: the blob with the pair and the blob without it, run on
  the inputs of `npu_quant.guard.presence_inputs` (the guard's regular
  inputs at five gains and eight seeded noise inputs), compared by
  `npu_quant.guard.presence_check`; beside it, the pair's effect on
  OpenVINO's CPU plugin at f32 on the same inputs.
* ``clamp``: on the CPU, with the guard's reference interpreter, how much
  of the pair's effect at the guard's input is its clamp (the quantize's
  storage widened to i32, same scale and zero point) and how much its
  rounding.
* ``determinism``: one case compiled twice and run four times on the
  presence inputs: same blob, same outputs.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]

import int8_guard as G  # noqa: E402
from npu_bench import environment  # noqa: E402
from npu_compile.pipeline import (  # noqa: E402
    compile_blob,
    lower,
    serialize,
    sha256_file,
)
from npu_frontend.mlir_reader import TensorType, read_function  # noqa: E402
from npu_frontend.verify import verify  # noqa: E402
from npu_quant import device, feeds, guard  # noqa: E402

#: The control pair per member: one the committed guard reports found
#: applied in every case of that member.
CONTROL = {
    "efficientnet_b0": "node_mean_10/dequantize",
    "mobilenet_v3_small": "node_mean_1/dequantize",
}
SETTINGS = ("unset", "NO", "YES")


def git(*args: str) -> str | None:
    done = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def manifest(core: Any) -> dict[str, Any]:
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "environment": device.environment(core, "PLUGIN"),
        "state": environment.snapshot(cpu_interval_s=0.2),
    }


@dataclasses.dataclass
class Case:
    index: int
    member: str
    config: str
    compiler: str
    pair: str
    report: dict[str, Any]
    ir: Any
    text: str

    @property
    def name(self) -> str:
        return f"{self.member} {self.config} {self.compiler} {self.pair}"


def load_cases(work: Path, only: list[int] | None) -> list[Case]:
    cases = []
    for i, c in enumerate(json.loads((HERE / "cases.json").read_text("utf-8"))):
        if only is not None and i not in only:
            continue
        report = json.loads((REPO / c["report"]).read_text("utf-8"))
        ir = G.build(c["member"], c["config"], work)
        if sha256_file(ir.npu) != report["ir"]["npu_mlir_sha256"]:
            raise SystemExit(f"case {i}: the module is not the committed one")
        if c["pair"] not in guard.device_inert(report["differential"]):
            raise SystemExit(f"case {i}: the report does not name {c['pair']}")
        text = ir.npu.read_text(encoding="utf-8")
        cases.append(
            Case(
                i, c["member"], c["config"], c["compiler"], c["pair"], report, ir, text
            )
        )
    return cases


def without_pair_xml(case: Case, location: str) -> Path:
    folder = case.ir.npu.parent / "recheck"
    folder.mkdir(parents=True, exist_ok=True)
    xml = folder / (location.replace("/", "_") + ".xml")
    serialize(
        lower(guard.remove_pair(case.text, location), level=G.level_of(case.config)),
        xml,
        xml.with_suffix(".bin"),
    )
    return xml


def compile_(core: Any, xml: Path, compiler: str, setting: str = "unset") -> Any:
    extra = {} if setting == "unset" else {"NPU_QDQ_OPTIMIZATION": setting}
    return compile_blob(
        core,
        xml,
        offline=compiler == "PLUGIN",
        compiler_type=compiler,
        repeats=0,
        extra_config=extra,
    )


def outputs(core: Any, blob: Any, inputs: list[list[np.ndarray]]) -> list[np.ndarray]:
    runner = device.Runner(core, blob.data)
    out = [np.asarray(runner.run(f)[0]) for f in inputs]
    del runner
    return out


def guard_input(case: Case, function: Any, location: str) -> tuple[float, Any, Any]:
    """The guard's own choice of input for one pair: the stress inputs,
    then the inert gains, the first where the reference sees the pair."""
    pairs = {q.location: q for q in guard.activation_quantizers(function)}
    regular = G.regular_feeds(case.member)
    for gain in (guard.STRESS_GAIN, *G.INERT_GAINS):
        inputs = feeds.stressed(regular, gain)
        change = guard.exact_outputs(
            guard.without(function, [pairs[location]]), inputs
        ) - guard.exact_outputs(function, inputs)
        if np.any(change):
            return gain, inputs, change
    raise SystemExit(f"{case.name}: {location} is inert in the reference")


def stage_reproduce(core: Any, cases: list[Case]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        function = read_function(verify(case.text).generic)
        locations = {"pair": case.pair, "control": CONTROL[case.member]}
        chosen = {k: guard_input(case, function, v) for k, v in locations.items()}
        xmls = {k: without_pair_xml(case, v) for k, v in locations.items()}
        for setting in SETTINGS:
            base = compile_(core, case.ir.xml, case.compiler, setting)
            row: dict[str, Any] = {
                "case": case.index,
                "what": case.name,
                "setting": setting,
                "blob_sha256": base.sha256,
                "blob_is_the_reports": base.sha256 == case.report["blob"]["sha256"],
            }
            for tag, location in locations.items():
                gain, inputs, ref_change = chosen[tag]
                variant = compile_(core, xmls[tag], case.compiler, setting)
                b = guard.flatten([[o] for o in outputs(core, base, inputs)])
                v = guard.flatten([[o] for o in outputs(core, variant, inputs)])
                effect = guard._effect(ref_change, v - b)
                row[tag] = {
                    "quantizer": location,
                    "gain": gain,
                    "ratio": round(effect["ratio"], 4),
                    "reference_effect": round(effect["reference_effect"], 4),
                    "device_effect": round(effect["device_effect"], 6),
                    "bit_identical": bool(np.array_equal(v, b)),
                    "verdict": guard.differential_check(
                        [location], [ref_change], [v - b]
                    )["rows"][0]["verdict"],
                }
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


def stage_presence(core: Any, cases: list[Case]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        labels, inputs = guard.presence_inputs(G.regular_feeds(case.member))
        xml = without_pair_xml(case, case.pair)
        base = compile_(core, case.ir.xml, case.compiler)
        if base.sha256 != case.report["blob"]["sha256"]:
            raise SystemExit(f"{case.name}: the blob is not the committed one")
        variant = compile_(core, xml, case.compiler)
        check = guard.presence_check(
            labels, outputs(core, base, inputs), outputs(core, variant, inputs)
        )
        cpus = [
            core.compile_model(
                core.read_model(str(x)), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
            )
            for x in (case.ir.xml, xml)
        ]
        cpu_effects = []
        for feed in inputs:
            a, b = (np.asarray(cm(feed)[0], np.float64) for cm in cpus)
            cpu_effects.append(float(np.linalg.norm(b - a)))
        del cpus
        for r, e in zip(check["rows"], cpu_effects, strict=True):
            r["device_effect"] = round(r["device_effect"], 6)
            r["cpu_f32_effect"] = round(e, 6)
        row = {
            "case": case.index,
            "what": case.name,
            "blob_sha256": base.sha256,
            "blob_without_pair_sha256": variant.sha256,
            "inputs": check["inputs"],
            "device_outputs_differ_on": check["differ_on"],
            "cpu_f32_effect_nonzero_on": int(sum(e > 0 for e in cpu_effects)),
            "verdict": check["verdict"],
            "at_gain_4": {
                "device_differ_on": sum(
                    r["differ"]
                    for r in check["rows"]
                    if r["input"].endswith(" times 4")
                ),
                "cpu_nonzero_on": sum(
                    r["cpu_f32_effect"] > 0
                    for r in check["rows"]
                    if r["input"].endswith(" times 4")
                ),
                "of": sum(r["input"].endswith(" times 4") for r in check["rows"]),
            },
            "rows": check["rows"],
        }
        print(json.dumps({k: v for k, v in row.items() if k != "rows"}), flush=True)
        rows.append(row)
    return rows


def stage_clamp(cases: list[Case]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        function = read_function(verify(case.text).generic)
        pair = {q.location: q for q in guard.activation_quantizers(function)}[case.pair]
        wide = dataclasses.replace(
            function,
            operations=[
                (
                    dataclasses.replace(
                        op, result_type=TensorType(op.result_type.shape, "i32")
                    )
                    if op.result == pair.quantize
                    else op
                )
                for op in function.operations
            ],
        )
        gain, inputs, _ = guard_input(case, function, case.pair)
        q = guard.exact_outputs(function, inputs)
        none = guard.exact_outputs(guard.without(function, [pair]), inputs)
        noclamp = guard.exact_outputs(wide, inputs)
        row = {
            "case": case.index,
            "what": case.name,
            "gain": gain,
            "effect_of_removing_the_pair": round(float(np.linalg.norm(none - q)), 4),
            "effect_of_removing_only_its_clamp": round(
                float(np.linalg.norm(noclamp - q)), 4
            ),
            "effect_of_its_rounding": round(float(np.linalg.norm(none - noclamp)), 4),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def stage_determinism(core: Any, cases: list[Case]) -> list[dict[str, Any]]:
    case = cases[0]
    _, inputs = guard.presence_inputs(G.regular_feeds(case.member))
    first = compile_(core, case.ir.xml, case.compiler)
    second = compile_(core, case.ir.xml, case.compiler)
    runs = [outputs(core, first, inputs) for _ in range(3)]
    runs.append(outputs(core, second, inputs))
    differ = sum(
        int(not np.array_equal(runs[0][k], runs[j][k]))
        for j in (1, 2, 3)
        for k in range(len(inputs))
    )
    row = {
        "case": case.index,
        "what": case.name,
        "two_compiles_same_blob": first.sha256 == second.sha256,
        "blob_sha256": first.sha256,
        "runs": 4,
        "inputs": len(inputs),
        "outputs_differing_from_the_first_run": differ,
    }
    print(json.dumps(row), flush=True)
    return [row]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage", choices=("reproduce", "presence", "clamp", "determinism")
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cases", default=None)
    args = parser.parse_args(argv)
    import openvino as ov

    core = ov.Core()
    if args.stage != "clamp" and "NPU" not in core.available_devices:
        print(f"no NPU: OpenVINO sees {core.available_devices}", file=sys.stderr)
        return 2
    only = [int(i) for i in args.cases.split(",")] if args.cases else None
    cases = load_cases(args.work, only)
    record = {"schema": "npu-d0093-recheck/1", "stage": args.stage, **manifest(core)}
    try:
        if args.stage == "reproduce":
            record["rows"] = stage_reproduce(core, cases)
        elif args.stage == "presence":
            record["rows"] = stage_presence(core, cases)
        elif args.stage == "clamp":
            record["rows"] = stage_clamp(cases)
        else:
            record["rows"] = stage_determinism(core, cases)
    except device.DeviceTimeout as exc:
        print(f"the NPU did not answer: {exc}. Stopping.", file=sys.stderr)
        return 3
    out = HERE / f"{args.stage}.json"
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
