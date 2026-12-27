# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3, the attended device run: Intel's one-tile reference and the native emitter's blob on the NPU, between two runs of the installed blob.

N3's native emitter (ADR 0066) writes ``mb_conv_c64_h56_k3_f16`` for one
tile of the 5010 (``npu-compile --backend native``); Intel's compiler wrote
the same layer for one tile with ``NPU_TILES=1`` (the one-tile reference,
``experiments/n3/reference-compile.json``). Both blobs are new to the
device until the owner approves them: this script runs only blobs whose
sha256 the owner listed on the command line, only with the owner at the
laptop, and the orchestrator starts it. It follows
``scripts/n2_device_run.py``, whose guard pieces and recovery steps it
reuses, and ``scripts/n0_device_run.py``, whose input preparation and
reference bounds it reuses.

**The guard**, before anything touches the device. The run is refused,
with the reasons named, exit 2 and no device contact, unless all of these
hold:

- the installed blob's sha256 is the one ``experiments/p4/suite_o0.json``
  records for the member at ``-O0`` (the blob P4 ran and checked);
- every other blob's sha256 (the one-tile reference's and the emitter's)
  is in ``--approved``, the owner's list;
- every blob is read whole by ``npu-objdump --decode`` and passes the static
  validator (``scripts/n3_validate.py``, all seven checks, with the
  member's input and output shapes);
- the tree is clean, the laptop is on AC power, and the work directory
  holds no earlier run's outputs.

**The runs**, each through npu-run (`npu_compile.device.run_npu_run`, with
npu-run's ``--timeout-ms`` and ``--setup-timeout-ms`` under a process
timeout), on the same ``SEEDS`` seeded inputs, in this order: the installed
blob, the one-tile reference, the emitter's blob, the installed blob
again. Everything that needs no device (the guard, the inputs, the
reference interpreter's bounds) is done before the first run. At the first
timeout or npu-run failure the run stops, nothing further runs, nothing is
done to the device, the partial record is written and the owner's recovery
steps are printed.

**The checks**, per seed. Required for a pass: the emitter's outputs equal
the one-tile reference's bit for bit (the two blobs differ only in
``perf.metrics`` and ``info.compiler.hash``, ``experiments/n3/
comparison.json``); every blob's outputs lie within the derived FP16
tolerance of the reference interpreter; the two installed runs agree bit
for bit. Recorded, not required: the emitter's (and so the one-tile
reference's) outputs against the installed blob's bit for bit (a
three-tile and a one-tile program may split the work differently), and the
device times with the two ratios the prediction brackets.

**The record** is ``experiments/n3/device-run.json``, written only by a
real run, with the version manifest (git, OpenVINO, the driver as npu-run
loaded it, npu-run, every blob), the guard, every run and every check. No
OpenVINO device query is made.

``--dry-run`` performs the guard, prepares the inputs and prints the exact
npu-run commands, and touches nothing on the device. It reports the clean
tree, AC power and earlier outputs conditions as the real run would and
exits 2 if any fails, after printing the commands.

Usage (from the repository root, with the project venv)::

    python scripts/n3_device_run.py --dry-run --work C:/dev/n0/work/n3/device-run \\
        --approved <one-tile sha256> <emitter sha256>

Exit status: 0 every check passed (or the dry run's guard passed); 1 a check
failed; 2 refused (the guard, battery power, a dirty tree, missing tools);
3 npu-run failed or the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n0_device_run  # noqa: E402
import n2_device_run  # noqa: E402
import n3_validate  # noqa: E402

PREDICTION_ID = "n3-native-emitter"
SCHEMA = "n3-device-run/1"
MEMBER = "mb_conv_c64_h56_k3_f16"
#: The member's network input and output for the validator.
MODEL = n3_validate.Model(
    (n3_validate.Port((1, 64, 56, 56), "f16", "input"),),
    (n3_validate.Port((1, 64, 56, 56), "f16", "output"),),
)
OUT = REPO / "experiments" / "n3" / "device-run.json"
COMPARISON = REPO / "experiments" / "n3" / "comparison.json"
WORK_ROOT = Path("C:/dev/n0/work")
DEFAULT_INSTALLED = WORK_ROOT / "n2" / "compile" / "installed" / f"{MEMBER}.blob"
DEFAULT_REFERENCE = WORK_ROOT / "n3" / "ref" / "conv.tiles1.blob"
DEFAULT_NATIVE = WORK_ROOT / "n3" / "emit" / f"{MEMBER}.blob"
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = 0, 1, 2, 3
SEEDS = n0_device_run.SEEDS
WARMUP = n0_device_run.WARMUP
ITERATIONS = n0_device_run.ITERATIONS
#: (label, which blob) in run order.
ORDER = (
    ("installed_before", "installed"),
    ("one_tile", "one_tile"),
    ("native", "native"),
    ("installed_after", "installed"),
)
RECOVERY_STEPS = n2_device_run.RECOVERY_STEPS


# =============================================================================
# The guard: no device contact.
# =============================================================================


@dataclass
class Guard:
    blobs: dict[str, Path]
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.reasons and bool(self.checks) and all(self.checks.values())

    def check(self, name: str, ok: bool, reason: str) -> None:
        self.checks[name] = ok
        if not ok:
            self.reasons.append(f"{name}: {reason}")


def guard_blobs(
    blobs: dict[str, Path],
    approved: list[str],
    known_good_sha256: str | None,
    objdump: Path,
    model: n3_validate.Model = MODEL,
) -> Guard:
    """Every condition on the blobs under which they may reach the device."""
    result = Guard(blobs)
    missing = [str(p) for p in blobs.values() if not p.is_file()]
    if missing:
        result.check("blobs_exist", False, f"{', '.join(missing)} do not exist")
        return result
    installed_sha = n0_device_run.sha256_file(blobs["installed"])
    result.check(
        "installed_is_known_good",
        known_good_sha256 is not None and installed_sha == known_good_sha256,
        f"the installed blob's sha256 {installed_sha} is not the known-good "
        f"{known_good_sha256} of experiments/p4/suite_o0.json",
    )
    allowed = {a.lower() for a in approved}
    for which in ("one_tile", "native"):
        sha = n0_device_run.sha256_file(blobs[which])
        result.check(
            f"{which}_sha256_approved",
            sha in allowed,
            f"the {which} blob's sha256 {sha} is not in the approved list given "
            "on the command line",
        )
    for which, path in blobs.items():
        entry = n3_validate.validate_file(path, model, objdump)
        result.validation[which] = entry
        if "error" in entry:
            result.check(f"{which}_decodes_whole", False, entry["error"])
            continue
        whole = entry["checks"]["decodes_whole"]
        result.check(
            f"{which}_decodes_whole",
            whole["ok"],
            "; ".join(whole["problems"]),
        )
        failed = [n for n, c in entry["checks"].items() if not c["ok"]]
        result.check(
            f"{which}_validator_passes",
            not failed,
            "; ".join(
                f"{n}: {p}" for n in failed for p in entry["checks"][n]["problems"]
            ),
        )
    return result


def session_conditions(
    dirty: bool | None, state: dict[str, Any], work: Path, on_ac: bool
) -> dict[str, tuple[bool, str]]:
    """The conditions on the session: a clean tree, AC power and no earlier
    outputs in the work directory."""
    return {
        "tree_clean": (
            dirty is False,
            "the tree is dirty; the record must come from a commit",
        ),
        "on_ac_power": (on_ac, f"not on AC power ({state.get('power_source')})"),
        "no_earlier_runs": (
            not (work / "runs").exists(),
            f"{work / 'runs'} exists; the run starts from no outputs",
        ),
    }


# =============================================================================
# The runs.
# =============================================================================


def plan(
    blobs: dict[str, Path], prepared: n0_device_run.Prepared, work: Path
) -> list[tuple[str, int, Path, Path, list[str]]]:
    """``(label, seed, blob, output directory, npu-run command)`` in run order."""
    from npu_compile.device import npu_run_command

    steps = []
    for label, which in ORDER:
        for seed in SEEDS:
            out = work / "runs" / f"{label}_{seed}"
            command = npu_run_command(
                blobs[which],
                prepared.feeds[seed],
                out,
                warmup=WARMUP,
                iterations=ITERATIONS,
            )
            steps.append((label, seed, blobs[which], out, command))
    return steps


def evaluate(
    outputs: dict[tuple[str, int], list[np.ndarray]],
    prepared: n0_device_run.Prepared,
) -> dict[str, Any]:
    """Per seed: the emitter against the one-tile reference and the
    installed blob, the installed runs against each other, and every blob
    against the reference interpreter."""
    from npu_agreement import agreement
    from npu_compile.device import bitwise_equal

    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        got = {label: outputs[(label, seed)] for label, _ in ORDER}

        def against_reference(arrays: list[np.ndarray], seed: int = seed) -> list[Any]:
            return [
                {
                    "name": name,
                    **agreement(o.astype(np.float64), b.value, b.error, b.discrete),
                }
                for name, o, b in zip(
                    prepared.result_names, arrays, prepared.bounds[seed], strict=True
                )
            ]

        record: dict[str, Any] = {
            "native_equals_one_tile": bitwise_equal(got["native"], got["one_tile"]),
            "native_equals_installed": bitwise_equal(
                got["native"], got["installed_before"]
            ),
            "one_tile_equals_installed": bitwise_equal(
                got["one_tile"], got["installed_before"]
            ),
            "installed_runs_agree": bitwise_equal(
                got["installed_after"], got["installed_before"]
            ),
            "vs_reference_interpreter": {
                label: against_reference(got[label]) for label, _ in ORDER
            },
            "native_minus_installed_max_abs": [
                float(np.max(np.abs(n.astype(np.float64) - i.astype(np.float64))))
                for n, i in zip(got["native"], got["installed_before"], strict=True)
            ],
        }
        per_seed[str(seed)] = record
    return per_seed


def checks_of(per_seed: dict[str, Any]) -> tuple[dict[str, bool], dict[str, bool]]:
    """(required checks, recorded checks)."""
    seeds = per_seed.values()
    required = {
        "native_equals_one_tile": all(s["native_equals_one_tile"] for s in seeds),
        "all_within_tolerance": all(
            o["passed"]
            for s in seeds
            for outs in s["vs_reference_interpreter"].values()
            for o in outs
        ),
        "installed_runs_agree": all(s["installed_runs_agree"] for s in seeds),
    }
    recorded = {
        "native_equals_installed": all(s["native_equals_installed"] for s in seeds),
        "one_tile_equals_installed": all(s["one_tile_equals_installed"] for s in seeds),
    }
    return required, recorded


def timing(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Median device time per blob over its seeds, and the two ratios the
    prediction brackets."""
    medians: dict[str, float | None] = {}
    for label, _ in ORDER:
        values = [
            r["device_us_median"]
            for r in runs
            if r["label"] == label and r.get("device_us_median")
        ]
        medians[label] = float(np.median(values)) if values else None
    installed = [v for k, v in medians.items() if k.startswith("installed") and v]
    base = float(np.median(installed)) if installed else None
    one, native = medians.get("one_tile"), medians.get("native")
    return {
        "device_us_median": medians,
        "native_over_one_tile": native / one if native and one else None,
        "one_tile_over_installed": one / base if one and base else None,
        "brackets": {
            "native_over_one_tile": [0.95, 1.05],
            "one_tile_over_installed": [1.0, 3.0],
        },
    }


# =============================================================================
# The record.
# =============================================================================


def version_manifest(
    blobs: dict[str, Path], reports: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Versions from files and npu-run's reports; no OpenVINO device query."""
    from importlib import metadata

    from npu_bench import environment, results
    from run_benchmarks import tool_record

    sha, dirty = results.git_state()
    first = next(iter(reports.values()), None)
    tool = tool_record("npu-run", first)
    drivers = sorted(
        {
            str(r.get("manifest", {}).get("session", {}).get("driver", {}))
            for r in reports.values()
        }
    )
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": environment.cpu_model(),
        "openvino_version": metadata.version("openvino"),
        "npu_run": tool,
        "driver_as_npu_run_loaded_it": (
            {
                "umd_file_version": tool.get("driver_umd_file_version"),
                "api_version": tool.get("driver_api_version"),
                "same_in_every_run": len(drivers) == 1,
            }
            if first is not None
            else None
        ),
        "comparison_record_sha256": (
            n0_device_run.sha256_file(COMPARISON) if COMPARISON.is_file() else None
        ),
        "blobs": {
            which: {
                "file": path.name,
                "sha256": n0_device_run.sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for which, path in blobs.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--installed", type=Path, default=DEFAULT_INSTALLED)
    parser.add_argument("--one-tile", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--native", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument(
        "--approved",
        nargs="+",
        required=True,
        metavar="SHA256",
        help="the sha256 of the one-tile reference and the emitter's blob, as the owner approved them",
    )
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="inputs and npu-run outputs go here (nothing in it is committed)",
    )
    parser.add_argument("--objdump", type=Path, default=n3_validate.OBJDUMP)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="the guard and the npu-run commands only; nothing touches the device",
    )
    args = parser.parse_args(argv)

    from npu_bench import environment, predictions, results
    from npu_compile.device import DeviceTimeout, run_npu_run
    from npu_frontend.verify import find_tool

    if not args.objdump.is_file():
        print(f"refused: {args.objdump} does not exist", file=sys.stderr)
        return EXIT_REFUSED
    try:
        find_tool("npu-run")
    except Exception as exc:  # noqa: BLE001
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    blobs = {
        "installed": args.installed,
        "one_tile": args.one_tile,
        "native": args.native,
    }
    guard = guard_blobs(
        blobs, args.approved, n0_device_run.known_good_sha(MEMBER), args.objdump
    )
    for name, ok in guard.checks.items():
        print(f"guard {name}: {'pass' if ok else 'FAIL'}")
    if not guard.passed:
        for reason in guard.reasons:
            print(f"refused: {reason}", file=sys.stderr)
        print("refused: nothing was run on the device", file=sys.stderr)
        return EXIT_REFUSED

    work: Path = args.work.resolve()
    sha, dirty = results.git_state()
    state = environment.snapshot()
    conditions = session_conditions(dirty, state, work, environment.on_ac(state))
    for name, (ok, _) in conditions.items():
        print(f"guard {name}: {'pass' if ok else 'FAIL'}")
    session_reasons = [why for ok, why in conditions.values() if not ok]

    if args.dry_run:
        prepared = n0_device_run.prepare(MEMBER, work / MEMBER)
        steps = plan(blobs, prepared, work)
        print(f"git {sha} dirty={dirty}; power {state.get('power_source')}")
        print(
            f"dry run: the blob guard passed; {len(steps)} npu-run invocations, in order:"
        )
        for index, (label, seed, _, _, command) in enumerate(steps, 1):
            print(f"[{index}] {label} seed {seed}:")
            print("    " + subprocess.list2cmdline(command))
        for why in session_reasons:
            print(f"dry run: the real run would refuse: {why}")
        print("dry run: nothing was run on the device")
        return EXIT_REFUSED if session_reasons else EXIT_OK

    if session_reasons:
        for why in session_reasons:
            print(f"refused: {why}", file=sys.stderr)
        print("refused: nothing was run on the device", file=sys.stderr)
        return EXIT_REFUSED

    prepared = n0_device_run.prepare(MEMBER, work / MEMBER)
    steps = plan(blobs, prepared, work)
    landed = predictions.landing_sha(PREDICTION_ID)
    outputs: dict[tuple[str, int], list[np.ndarray]] = {}
    reports: dict[str, dict[str, Any]] = {}
    runs: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    for index, (label, seed, blob, out, command) in enumerate(steps, 1):
        record: dict[str, Any] = {
            "position": index,
            "label": label,
            "blob": dict(ORDER)[label],
            "seed": seed,
            "command": subprocess.list2cmdline(command),
        }
        runs.append(record)
        print(f"[{index}/{len(steps)}] {label} seed {seed}", flush=True)
        try:
            got, report = run_npu_run(
                blob, prepared.feeds[seed], out, warmup=WARMUP, iterations=ITERATIONS
            )
        except (DeviceTimeout, RuntimeError) as exc:
            kind = "timeout" if isinstance(exc, DeviceTimeout) else "npu_run_failed"
            record["error"] = {"kind": kind, "message": str(exc)}
            failure = {"position": index, "label": label, "seed": seed, "kind": kind}
            print(f"{label} seed {seed}: {exc}", file=sys.stderr)
            break
        outputs[(label, seed)] = got
        reports[f"{label}_{seed}"] = report
        per_run = report.get("output_hashes_per_run", [])
        record.update(
            {
                "ok": True,
                "outputs": n0_device_run.output_record(got),
                "timed_runs": len(per_run),
                "deterministic_within_invocation": len(per_run) > 0
                and len({tuple(r) for r in per_run}) == 1,
                "device_us_median": report.get("timing", {})
                .get("device_us", {})
                .get("median"),
            }
        )

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "prediction_id": PREDICTION_ID,
        "prediction_sha": landed,
        "member": MEMBER,
        "approved": sorted(a.lower() for a in args.approved),
        "manifest": version_manifest(blobs, reports),
        "power_source": state.get("power_source"),
        "guard": {"checks": guard.checks, "validation": guard.validation},
        "inputs": {
            "seeds": list(SEEDS),
            "generator": "npu_frontend.mapping_cases.seeded_inputs",
        },
        "npu_run": {
            "warmup": WARMUP,
            "timed_runs": ITERATIONS,
            "order": [label for label, _ in ORDER],
        },
        "runs": runs,
        "failure": failure,
    }
    if failure is not None:
        document["checks"] = {"no_device_failure": False}
        document["passed"] = False
        n0_device_run.write_record(document, args.out)
        print(
            f"stopped at run {failure['position']} ({failure['label']}, {failure['kind']}); "
            f"nothing further ran. Partial record: {args.out}",
            file=sys.stderr,
        )
        n2_device_run.print_recovery()
        return EXIT_TIMEOUT

    per_seed = evaluate(outputs, prepared)
    required, recorded = checks_of(per_seed)
    required["no_device_failure"] = True
    required["deterministic_within_invocation"] = all(
        r["deterministic_within_invocation"] for r in runs
    )
    document["per_seed"] = per_seed
    document["checks"] = required
    document["recorded"] = recorded
    document["timing"] = timing(runs)
    document["passed"] = all(required.values())
    n0_device_run.write_record(document, args.out)
    for name, ok in {**required, **recorded}.items():
        print(f"{name}: {'pass' if ok else 'FAIL'}")
    print(f"wrote {args.out}; passed: {document['passed']}")
    return EXIT_OK if document["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
