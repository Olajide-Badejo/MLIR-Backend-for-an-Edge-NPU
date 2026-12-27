# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4-C, the second attended run: N4's run again, with the program writer's three-tile blobs after D-0113's fix.

N4-C's first attended run (``scripts/n4_device_run.py``) lost the device on
its 13th call, the writer's ``mb_conv`` on three tiles, whose variants read
fewer input rows than their outputs need (D-0113, fixed in 1ab2908). This
run repeats N4's run with the fixed blobs. It changes three things and
keeps everything else of ``scripts/n4_device_run.py`` (the order, the
inputs, npu-run's timeouts, the checks, the stop at the first failure and
the recovery steps):

**The guard** sorts the blobs three ways. The installed blobs must be P4's
known-good blobs, as before. The two blobs that ran cleanly in N4-C,
Intel's one-tile reference and the writer's one-tile blob, need no new
approval: their sha256 must be the ones in ``RAN_CLEANLY``, which the
partial record of N4-C (``experiments/n4/device-run.json``, read and
refused unless its sha256 is ``n4_partial_eval.PARTIAL_SHA256``) holds for
calls that completed on all three seeds. The writer's two fixed three-tile
blobs must be in ``--approved``, the owner's list. Every blob is read whole
and passes N4's validator, now with ``idu_workloads``. The tree is clean,
the laptop on AC power, the work directory new.

**The record** is ``experiments/n4/device-run-2.json``; N4-C's partial
record is never written again. It names this run's prediction
(``experiments/predictions/n4c-device-run.md``).

**The checks** are N4's, with this run's brackets for the three time
ratios, and one more recorded: the calls that also ran in N4-C give the
outputs the partial record holds, seed for seed, bit for bit.

``--dry-run`` performs the guard, prepares the inputs and prints the 24
npu-run commands; nothing touches the device.

Usage (from the repository root, with the project venv)::

    python scripts/n4c_device_run.py --dry-run --work C:/dev/n0/work/n4/device-run-2 \\
        --approved <the two fixed three-tile sha256s>

Exit status: as ``scripts/n4_device_run.py``: 0 every required check
passed (or the dry run's guard passed); 1 a check failed; 2 refused; 3
npu-run failed or the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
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
import n4_device_run as n4  # noqa: E402
import n4_partial_eval  # noqa: E402

PREDICTION_ID = "n4c-device-run"
SCHEMA = "n4c-device-run/1"
OUT = REPO / "experiments" / "n4" / "device-run-2.json"
COMPARISON = REPO / "experiments" / "n4" / "comparison-n4c.json"
FIX = n4.WORK_ROOT / "n4" / "fix" / "emit"
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = (
    n4.EXIT_OK,
    n4.EXIT_FAILED,
    n4.EXIT_REFUSED,
    n4.EXIT_TIMEOUT,
)

#: Where each blob is by default: N4's for the installed blobs and Intel's
#: one-tile reference, the fix's emit directory for the writer's blobs
#: (its one-tile blob is unchanged by the fix).
DEFAULTS = {
    "resnet_installed": n4.BLOBS["resnet_installed"].default,
    "mb_conv_installed": n4.BLOBS["mb_conv_installed"].default,
    "resnet_one_tile": n4.BLOBS["resnet_one_tile"].default,
    "resnet_native_t1": FIX / f"{n4.NETWORK}.t1" / f"{n4.NETWORK}.blob",
    "mb_conv_native_t3": FIX / f"{n4.LAYER}.t3" / f"{n4.LAYER}.blob",
    "resnet_native_t3": FIX / f"{n4.NETWORK}.t3" / f"{n4.NETWORK}.blob",
}
#: The blobs that ran cleanly in N4-C, by name: no new approval, these
#: sha256 only.
RAN_CLEANLY = {
    "resnet_one_tile": "12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d",
    "resnet_native_t1": "2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca",
}
#: This run's brackets (the prediction), for N4's three ratios.
RATIOS = {
    "mb_conv_native_t3_over_installed": (
        "mb_conv_native_t3",
        ("mb_conv_installed_before", "mb_conv_installed_after"),
        (0.6, 1.5),
    ),
    "resnet_native_t1_over_installed": (
        "resnet_native_t1",
        ("resnet_installed_before", "resnet_installed_after"),
        (0.7, 0.95),
    ),
    "resnet_native_t3_over_native_t1": (
        "resnet_native_t3",
        ("resnet_native_t1",),
        (0.9, 1.6),
    ),
}


def ran_cleanly_in_n4c(partial: dict[str, Any]) -> dict[str, list[str]]:
    """The problems, per blob of ``RAN_CLEANLY``, with the partial record's
    account of it: every seed completed, with that blob."""
    shas = {
        name: entry["sha256"]
        for name, entry in partial["manifest"].get("blobs", {}).items()
    }
    problems: dict[str, list[str]] = {}
    for name, sha in RAN_CLEANLY.items():
        found = []
        if shas.get(name) != sha:
            found.append(f"the partial record's {name} is {shas.get(name)}, not {sha}")
        done = {r["seed"] for r in partial["runs"] if r["blob"] == name and r.get("ok")}
        if done != set(n4.SEEDS):
            found.append(
                f"{name} completed on seeds {sorted(done)} in N4-C, not on all three"
            )
        problems[name] = found
    return problems


def reproduces(
    partial: dict[str, Any], outputs: dict[tuple[str, int], list[np.ndarray]]
) -> dict[str, Any]:
    """The calls of this run that also ran in N4-C, against the outputs the
    partial record holds for them."""
    found: dict[str, Any] = {}
    for run in partial["runs"]:
        if not run.get("ok"):
            continue
        got = outputs.get((run["label"], run["seed"]))
        if got is None:
            continue
        record = n0_device_run.output_record(got)
        found[f"{run['label']}_{run['seed']}"] = [o["sha256"] for o in record] == [
            o["sha256"] for o in run["outputs"]
        ]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    for name, default in DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=Path, default=default, dest=name
        )
    parser.add_argument(
        "--approved",
        nargs="+",
        required=True,
        metavar="SHA256",
        help="the sha256 of the writer's two fixed three-tile blobs, as the "
        "owner approved them",
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--objdump", type=Path, default=n3_validate.OBJDUMP)
    parser.add_argument("--partial", type=Path, default=n4_partial_eval.PARTIAL)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="the guard and the npu-run commands only; nothing touches the device",
    )
    args = parser.parse_args(argv)
    try:
        n4.require_windows()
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
        partial = n4_partial_eval.load_partial(args.partial)
    except Exception as exc:  # noqa: BLE001
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    blobs: dict[str, Path] = {name: getattr(args, name) for name in DEFAULTS}
    known_good = {
        m: n0_device_run.known_good_sha(m)
        for m in sorted({b.member for b in n4.BLOBS.values()})
    }
    guard = n4.guard_blobs(
        blobs, args.approved, known_good, args.objdump, ran_cleanly=RAN_CLEANLY
    )
    for name, found in ran_cleanly_in_n4c(partial).items():
        guard.check(f"{name}_ran_cleanly_in_n4c", not found, "; ".join(found))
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
        for member in (n4.NETWORK, n4.LAYER)
    }
    steps = n4.plan(blobs, prepared, work)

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
    outputs, reports, runs, failure = n4.run_all(steps, prepared)
    manifest = n4.version_manifest(blobs, reports)
    manifest["comparison_record_sha256"] = (
        n0_device_run.sha256_file(COMPARISON) if COMPARISON.is_file() else None
    )
    manifest["partial_record_sha256"] = n4_partial_eval.PARTIAL_SHA256
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "prediction_id": PREDICTION_ID,
        "prediction_sha": landed,
        "members": [n4.NETWORK, n4.LAYER],
        "approved": sorted(a.lower() for a in args.approved),
        "ran_cleanly_in_n4c": RAN_CLEANLY,
        "manifest": manifest,
        "power_source": state.get("power_source"),
        "guard": {"checks": guard.checks, "validation": guard.validation},
        "inputs": {
            "seeds": list(n4.SEEDS),
            "generator": "npu_frontend.mapping_cases.seeded_inputs",
        },
        "npu_run": {
            "warmup": n4.WARMUP,
            "timed_runs": n4.ITERATIONS,
            "order": [label for label, _ in n4.ORDER],
        },
        "runs": runs,
        "failure": failure,
        "reproduces_n4c": reproduces(partial, outputs),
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

    per_seed = n4.evaluate(outputs, prepared)
    required, recorded = n4.checks_of(per_seed)
    required["no_device_failure"] = True
    required["deterministic_within_invocation"] = all(
        r["deterministic_within_invocation"] for r in runs
    )
    recorded["reproduces_n4c"] = all(document["reproduces_n4c"].values())
    document["per_seed"] = per_seed
    document["checks"] = required
    document["recorded"] = recorded
    document["timing"] = n4.timing(runs, RATIOS)
    document["passed"] = all(required.values())
    n0_device_run.write_record(document, args.out)
    for name, ok in {**required, **recorded}.items():
        print(f"{name}: {'pass' if ok else 'FAIL'}")
    print(f"wrote {args.out}; passed: {document['passed']}")
    return EXIT_OK if document["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
