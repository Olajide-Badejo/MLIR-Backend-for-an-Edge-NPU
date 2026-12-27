# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4, the attended device run: Intel's installed blobs, Intel's one-tile network reference and the program writer's three blobs on the NPU, between two runs of the installed blobs.

N4's program writer (ADR 0067) writes ``resnet_block`` on one tile and on
three, and ``mb_conv_c64_h56_k3_f16`` on three (``npu-compile --backend
native --tiles N``); Intel's compiler wrote ``resnet_block`` for one tile
with ``NPU_TILES=1`` (the one-tile reference,
``experiments/n4/reference.json``). These four blobs are new to the device
until the owner approves them: this script runs only blobs whose sha256
the owner listed on the command line, only with the owner at the laptop,
and the orchestrator starts it. It follows ``scripts/n3_device_run.py``,
whose guard, session conditions and version manifest it reuses, and so
``scripts/n2_device_run.py`` (the recovery steps) and
``scripts/n0_device_run.py`` (the inputs and the reference interpreter's
bounds).

**The guard**, before anything touches the device. The run is refused,
with the reasons named, exit 2 and no device contact, unless all of these
hold:

- the two installed blobs' sha256 are the ones
  ``experiments/p4/suite_o0.json`` records for their members at ``-O0``
  (the blobs P4 ran and checked);
- every other blob's sha256 (the one-tile reference's and the program
  writer's three) is in ``--approved``, the owner's list;
- every blob is read whole by ``npu-objdump --decode`` and passes the static
  validator of N4 (``scripts/n4_validate.py``: N3's seven checks and N4's
  five, with the member's input and output shapes);
- the tree is clean, the laptop is on AC power, and the work directory
  holds no earlier run's outputs.

**The runs**, each through npu-run (``npu_compile.device.run_npu_run``, with
npu-run's ``--timeout-ms`` and ``--setup-timeout-ms`` under a process
timeout), on the same ``SEEDS`` seeded inputs per member, in this order
(``ORDER``): the installed blobs, the one-tile reference, the program
writer's blobs from the least new to the most new (``resnet_block`` on one
tile, ``mb_conv`` on three, ``resnet_block`` on three), the installed blobs
again. Everything that needs no device (the guard, the inputs, the
reference interpreter's bounds) is done before the first run. At the first
timeout or npu-run failure the run stops, nothing further runs, nothing is
done to the device, the partial record is written and the owner's recovery
steps are printed.

**The checks**, per seed. Required for a pass: every blob's outputs lie
within the derived FP16 tolerance of the reference interpreter; the two
runs of each installed blob agree bit for bit; no device failure; every
npu-run invocation gives the same outputs in each timed run; and the
prediction's pass rule (``experiments/predictions/
n4-multi-tile-network.md``): ``mb_conv`` on three tiles bit for bit equal
to the installed blob, ``resnet_block`` on three tiles bit for bit equal
to the one-tile blob of the program writer and within tolerance with the
installed blob, the one-tile blob of the program writer within tolerance
with Intel's one-tile reference. Recorded, not required: the one-tile
blob of the program writer against Intel's one-tile reference and that
reference against the installed blob, bit for bit; the largest
differences; every blob's device time and the three ratios the prediction
brackets.

**The record** is ``experiments/n4/device-run.json``, written only by a
real run, with the version manifest (git, OpenVINO, the driver as npu-run
loaded it, npu-run, every blob), the guard, every run and every check. No
OpenVINO device query is made.

``--dry-run`` performs the guard, prepares the inputs and prints the exact
npu-run commands, and touches nothing on the device. It reports the clean
tree, AC power and earlier outputs conditions as the real run would and
exits 2 if any fails, after printing the commands.

Usage (from the repository root, with the project venv)::

    python scripts/n4_device_run.py --dry-run --work C:/dev/n0/work/n4/device-run \\
        --approved <one-tile sha256> <three program writer sha256s>

Exit status: 0 every required check passed (or the dry run's guard passed);
1 a check failed; 2 refused (the guard, battery power, a dirty tree,
missing tools, not Windows); 3 npu-run failed or the NPU did not answer
within a timeout.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n0_device_run  # noqa: E402
import n2_device_run  # noqa: E402
import n3_device_run  # noqa: E402
import n3_validate  # noqa: E402
import n4_validate  # noqa: E402

PREDICTION_ID = "n4-multi-tile-network"
SCHEMA = "n4-device-run/1"
NETWORK = "resnet_block"
LAYER = "mb_conv_c64_h56_k3_f16"
#: Each member's network input and output, from its ONNX file, for the
#: validator.
MODELS = {
    NETWORK: n3_validate.Model(
        (n3_validate.Port((1, 8, 8, 8), "f32", "input"),),
        (n3_validate.Port((1, 8, 8, 8), "f32", "output"),),
    ),
    LAYER: n3_device_run.MODEL,
}
OUT = REPO / "experiments" / "n4" / "device-run.json"
COMPARISON = REPO / "experiments" / "n4" / "comparison.json"
WORK_ROOT = Path("C:/dev/n0/work")
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = 0, 1, 2, 3
SEEDS = n0_device_run.SEEDS
WARMUP = n0_device_run.WARMUP
ITERATIONS = n0_device_run.ITERATIONS
RECOVERY_STEPS = n2_device_run.RECOVERY_STEPS


@dataclass(frozen=True)
class Blob:
    """One blob of the run: its member, where it is by default, and whether
    it is an installed (known good) blob or one the owner approves."""

    member: str
    default: Path
    installed: bool


#: The blobs by name. The installed ``resnet_block`` is Intel's default
#: compile, equal to P4's installed blob (909b8b43); the installed
#: ``mb_conv`` is N2's copy of P4's (b4bea113).
BLOBS = {
    "resnet_installed": Blob(
        NETWORK, WORK_ROOT / "n4" / "ref" / f"{NETWORK}.default.blob", True
    ),
    "mb_conv_installed": Blob(
        LAYER, WORK_ROOT / "n2" / "compile" / "installed" / f"{LAYER}.blob", True
    ),
    "resnet_one_tile": Blob(
        NETWORK, WORK_ROOT / "n4" / "ref" / f"{NETWORK}.tiles1.blob", False
    ),
    "resnet_native_t1": Blob(
        NETWORK, WORK_ROOT / "n4" / "emit" / f"{NETWORK}.t1" / f"{NETWORK}.blob", False
    ),
    "mb_conv_native_t3": Blob(
        LAYER, WORK_ROOT / "n4" / "emit" / f"{LAYER}.t3" / f"{LAYER}.blob", False
    ),
    "resnet_native_t3": Blob(
        NETWORK, WORK_ROOT / "n4" / "emit" / f"{NETWORK}.t3" / f"{NETWORK}.blob", False
    ),
}
#: (label, blob name) in run order: the installed blobs, the reference, the
#: program writer's blobs from the least new to the most new, the installed
#: blobs again.
ORDER = (
    ("resnet_installed_before", "resnet_installed"),
    ("mb_conv_installed_before", "mb_conv_installed"),
    ("resnet_one_tile", "resnet_one_tile"),
    ("resnet_native_t1", "resnet_native_t1"),
    ("mb_conv_native_t3", "mb_conv_native_t3"),
    ("resnet_native_t3", "resnet_native_t3"),
    ("resnet_installed_after", "resnet_installed"),
    ("mb_conv_installed_after", "mb_conv_installed"),
)
#: The prediction's time ratios: (numerator label, denominator labels,
#: bracket). A denominator of two labels is their median.
RATIOS = {
    "mb_conv_native_t3_over_installed": (
        "mb_conv_native_t3",
        ("mb_conv_installed_before", "mb_conv_installed_after"),
        (0.6, 1.5),
    ),
    "resnet_native_t1_over_installed": (
        "resnet_native_t1",
        ("resnet_installed_before", "resnet_installed_after"),
        (0.7, 2.0),
    ),
    "resnet_native_t3_over_native_t1": (
        "resnet_native_t3",
        ("resnet_native_t1",),
        (0.8, 1.5),
    ),
}


def require_windows() -> None:
    """npu-run and the NPU 5010's driver are Windows only."""
    if sys.platform != "win32":
        raise OSError("the N4 device run is Windows only (npu-run, the NPU driver)")


# =============================================================================
# The guard: no device contact.
# =============================================================================


def guard_blobs(
    blobs: dict[str, Path],
    approved: list[str],
    known_good: dict[str, str | None],
    objdump: Path,
    models: dict[str, n3_validate.Model] = MODELS,
    ran_cleanly: dict[str, str] | None = None,
) -> n3_device_run.Guard:
    """Every condition on the blobs under which they may reach the device.
    ``known_good`` maps a member to the sha256 of its installed blob;
    ``ran_cleanly`` names blobs that ran cleanly on the device before
    (N4-C's second run, ``scripts/n4c_device_run.py``) and need that
    sha256, not an approval."""
    ran_cleanly = ran_cleanly or {}
    result = n3_device_run.Guard(blobs)
    missing = [str(p) for p in blobs.values() if not p.is_file()]
    if missing:
        result.check("blobs_exist", False, f"{', '.join(missing)} do not exist")
        return result
    allowed = {a.lower() for a in approved}
    for name, path in blobs.items():
        blob = BLOBS[name]
        sha = n0_device_run.sha256_file(path)
        if blob.installed:
            good = known_good.get(blob.member)
            result.check(
                f"{name}_is_known_good",
                good is not None and sha == good,
                f"the {name} blob's sha256 {sha} is not the known-good {good} "
                "of experiments/p4/suite_o0.json",
            )
        elif name in ran_cleanly:
            result.check(
                f"{name}_is_the_blob_that_ran",
                sha == ran_cleanly[name].lower(),
                f"the {name} blob's sha256 {sha} is not {ran_cleanly[name]}, "
                "the blob that ran cleanly",
            )
        else:
            result.check(
                f"{name}_sha256_approved",
                sha in allowed,
                f"the {name} blob's sha256 {sha} is not in the approved list "
                "given on the command line",
            )
    for name, path in blobs.items():
        entry = n4_validate.validate_file(path, models[BLOBS[name].member], objdump)
        result.validation[name] = entry
        if "error" in entry:
            result.check(f"{name}_decodes_whole", False, entry["error"])
            continue
        whole = entry["checks"]["decodes_whole"]
        result.check(f"{name}_decodes_whole", whole["ok"], "; ".join(whole["problems"]))
        failed = [n for n, c in entry["checks"].items() if not c["ok"]]
        result.check(
            f"{name}_validator_passes",
            not failed,
            "; ".join(
                f"{n}: {p}" for n in failed for p in entry["checks"][n]["problems"]
            ),
        )
    return result


# =============================================================================
# The runs.
# =============================================================================


def plan(
    blobs: dict[str, Path],
    prepared: dict[str, n0_device_run.Prepared],
    work: Path,
) -> list[tuple[str, int, Path, Path, list[str]]]:
    """``(label, seed, blob, output directory, npu-run command)`` in run order."""
    from npu_compile.device import npu_run_command

    steps = []
    for label, name in ORDER:
        member = BLOBS[name].member
        for seed in SEEDS:
            out = work / "runs" / f"{label}_{seed}"
            command = npu_run_command(
                blobs[name],
                prepared[member].feeds[seed],
                out,
                warmup=WARMUP,
                iterations=ITERATIONS,
            )
            steps.append((label, seed, blobs[name], out, command))
    return steps


def run_all(
    steps: list[tuple[str, int, Path, Path, list[str]]],
    prepared: dict[str, n0_device_run.Prepared],
) -> tuple[
    dict[tuple[str, int], list[np.ndarray]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
]:
    """Every step through npu-run in order, stopping at the first timeout
    or failure: (outputs, npu-run reports, run records, the failure)."""
    from npu_compile.device import DeviceTimeout, run_npu_run

    outputs: dict[tuple[str, int], list[np.ndarray]] = {}
    reports: dict[str, dict[str, Any]] = {}
    runs: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    for index, (label, seed, blob, out, command) in enumerate(steps, 1):
        name = dict(ORDER)[label]
        record: dict[str, Any] = {
            "position": index,
            "label": label,
            "blob": name,
            "member": BLOBS[name].member,
            "seed": seed,
            "command": subprocess.list2cmdline(command),
        }
        runs.append(record)
        print(f"[{index}/{len(steps)}] {label} seed {seed}", flush=True)
        try:
            got, report = run_npu_run(
                blob,
                prepared[BLOBS[name].member].feeds[seed],
                out,
                warmup=WARMUP,
                iterations=ITERATIONS,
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
    return outputs, reports, runs, failure


def max_abs(a: list[np.ndarray], b: list[np.ndarray]) -> list[float]:
    return [
        float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
        for x, y in zip(a, b, strict=True)
    ]


def evaluate(
    outputs: dict[tuple[str, int], list[np.ndarray]],
    prepared: dict[str, n0_device_run.Prepared],
) -> dict[str, Any]:
    """Per seed: every blob against the reference interpreter, the installed
    runs against each other, and the prediction's comparisons."""
    from npu_agreement import agreement
    from npu_compile.device import bitwise_equal

    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        got = {label: outputs[(label, seed)] for label, _ in ORDER}

        def against_reference(
            label: str, seed: int = seed, got: dict[str, Any] = got
        ) -> list[Any]:
            p = prepared[BLOBS[dict(ORDER)[label]].member]
            return [
                {
                    "name": name,
                    **agreement(o.astype(np.float64), b.value, b.error, b.discrete),
                }
                for name, o, b in zip(
                    p.result_names, got[label], p.bounds[seed], strict=True
                )
            ]

        reference = {label: against_reference(label) for label, _ in ORDER}

        def within(label: str, reference: dict[str, Any] = reference) -> bool:
            return all(o["passed"] for o in reference[label])

        per_seed[str(seed)] = {
            "vs_reference_interpreter": reference,
            "installed_runs_agree": {
                "resnet_block": bitwise_equal(
                    got["resnet_installed_before"], got["resnet_installed_after"]
                ),
                "mb_conv": bitwise_equal(
                    got["mb_conv_installed_before"], got["mb_conv_installed_after"]
                ),
            },
            "mb_conv_native_t3_equals_installed": bitwise_equal(
                got["mb_conv_native_t3"], got["mb_conv_installed_before"]
            ),
            "resnet_native_t3_equals_native_t1": bitwise_equal(
                got["resnet_native_t3"], got["resnet_native_t1"]
            ),
            "resnet_native_t1_equals_one_tile": bitwise_equal(
                got["resnet_native_t1"], got["resnet_one_tile"]
            ),
            "resnet_one_tile_equals_installed": bitwise_equal(
                got["resnet_one_tile"], got["resnet_installed_before"]
            ),
            "resnet_native_t1_and_one_tile_within_tolerance": within("resnet_native_t1")
            and within("resnet_one_tile"),
            "resnet_native_t3_and_installed_within_tolerance": within(
                "resnet_native_t3"
            )
            and within("resnet_installed_before"),
            "max_abs": {
                "resnet_native_t1_minus_one_tile": max_abs(
                    got["resnet_native_t1"], got["resnet_one_tile"]
                ),
                "resnet_native_t3_minus_installed": max_abs(
                    got["resnet_native_t3"], got["resnet_installed_before"]
                ),
                "mb_conv_native_t3_minus_installed": max_abs(
                    got["mb_conv_native_t3"], got["mb_conv_installed_before"]
                ),
            },
        }
    return per_seed


#: The prediction's pass rule for the outputs, required.
PREDICTED = (
    "mb_conv_native_t3_equals_installed",
    "resnet_native_t3_equals_native_t1",
    "resnet_native_t1_and_one_tile_within_tolerance",
    "resnet_native_t3_and_installed_within_tolerance",
)
#: Recorded for the comparison with Intel's blobs, not predicted.
OBSERVED = (
    "resnet_native_t1_equals_one_tile",
    "resnet_one_tile_equals_installed",
)


def checks_of(per_seed: dict[str, Any]) -> tuple[dict[str, bool], dict[str, bool]]:
    """(required checks, recorded checks)."""
    seeds = list(per_seed.values())
    required = {
        "all_within_tolerance": all(
            o["passed"]
            for s in seeds
            for outs in s["vs_reference_interpreter"].values()
            for o in outs
        ),
        "installed_runs_agree": all(
            all(s["installed_runs_agree"].values()) for s in seeds
        ),
        **{name: all(s[name] for s in seeds) for name in PREDICTED},
    }
    recorded = {name: all(s[name] for s in seeds) for name in OBSERVED}
    return required, recorded


def timing(
    runs: list[dict[str, Any]],
    ratio_brackets: (
        dict[str, tuple[str, tuple[str, ...], tuple[float, float]]] | None
    ) = None,
) -> dict[str, Any]:
    """Median device time per label over its seeds, and the three ratios
    the prediction brackets (``RATIOS`` unless others are given)."""
    medians: dict[str, float | None] = {}
    for label, _ in ORDER:
        values = [
            r["device_us_median"]
            for r in runs
            if r["label"] == label and r.get("device_us_median")
        ]
        medians[label] = float(np.median(values)) if values else None
    ratios: dict[str, Any] = {}
    for name, (top, bottom, bracket) in (ratio_brackets or RATIOS).items():
        numerator = medians.get(top)
        known = [v for v in (medians.get(b) for b in bottom) if v]
        denominator = float(np.median(known)) if known else None
        value = numerator / denominator if numerator and denominator else None
        ratios[name] = {
            "value": value,
            "bracket": list(bracket),
            "in_bracket": None if value is None else bracket[0] <= value <= bracket[1],
        }
    return {"device_us_median": medians, "ratios": ratios}


# =============================================================================
# The record.
# =============================================================================


def version_manifest(
    blobs: dict[str, Path], reports: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """N3's manifest (no OpenVINO device query) with N4's comparison record."""
    manifest = n3_device_run.version_manifest(blobs, reports)
    manifest["comparison_record_sha256"] = (
        n0_device_run.sha256_file(COMPARISON) if COMPARISON.is_file() else None
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, entry in BLOBS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=Path, default=entry.default, dest=name
        )
    parser.add_argument(
        "--approved",
        nargs="+",
        required=True,
        metavar="SHA256",
        help="the sha256 of the one-tile reference and the program writer's "
        "three blobs, as the owner approved them",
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
    try:
        require_windows()
    except OSError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    from npu_bench import environment, predictions, results
    from npu_frontend.verify import find_tool

    if not args.objdump.is_file():
        print(f"refused: {args.objdump} does not exist", file=sys.stderr)
        return EXIT_REFUSED
    try:
        find_tool("npu-run")
    except Exception as exc:  # noqa: BLE001
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    blobs: dict[str, Path] = {name: getattr(args, name) for name in BLOBS}
    known_good = {
        m: n0_device_run.known_good_sha(m)
        for m in sorted({b.member for b in BLOBS.values()})
    }
    guard = guard_blobs(blobs, args.approved, known_good, args.objdump)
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
    conditions = n3_device_run.session_conditions(
        dirty, state, work, environment.on_ac(state)
    )
    for name, (ok, _) in conditions.items():
        print(f"guard {name}: {'pass' if ok else 'FAIL'}")
    session_reasons = [why for ok, why in conditions.values() if not ok]

    if session_reasons and not args.dry_run:
        for why in session_reasons:
            print(f"refused: {why}", file=sys.stderr)
        print("refused: nothing was run on the device", file=sys.stderr)
        return EXIT_REFUSED

    prepared = {
        member: n0_device_run.prepare(member, work / member)
        for member in (NETWORK, LAYER)
    }
    steps = plan(blobs, prepared, work)

    if args.dry_run:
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

    landed = predictions.landing_sha(PREDICTION_ID)
    outputs, reports, runs, failure = run_all(steps, prepared)

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "prediction_id": PREDICTION_ID,
        "prediction_sha": landed,
        "members": [NETWORK, LAYER],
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
