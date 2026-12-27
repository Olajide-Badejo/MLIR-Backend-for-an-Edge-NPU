# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N2, the attended device run: each hybrid blob on the NPU, between two runs of the installed one.

N2's hybrid path (``scripts/n2_hybrid.py compile``, ``experiments/n2/
hybrid.json``) compiles a member through this project's IE dialect text and
Intel's self-built backend. Every hybrid blob is new to the device until the
owner approves it: this script runs only blobs whose sha256 the owner listed
on the command line, only with the owner at the laptop, and the
orchestrator starts it. It generalises ``scripts/n0_device_run.py`` (whose
input preparation, reference bounds and record helpers it reuses) from one
self-built blob to several members.

**The guard**, before anything touches the device, for every member. The
run is refused, with the reasons named, exit 2 and no device contact,
unless all of these hold:

- the installed blob's sha256 is the one ``experiments/p4/suite_o0.json``
  records for the member at ``-O0`` (the blob P4 ran and checked);
- the hybrid blob's sha256 is in ``--approved`` (the owner's list);
- the hybrid blob is a well-formed blob by ``npu-objdump``: its inventory
  reads, and ``--decode`` reads every descriptor of a 5010 blob without a
  refusal or an error.

The guard also decides how the outputs are checked: when the hybrid blob
equals the installed blob apart from ``info.compiler.hash``
(`n0_reproduce.compare`, as N0), the code is identical and the outputs must
be bit for bit equal; otherwise the hybrid outputs, like the installed ones,
must lie within the derived FP16 tolerance of the reference interpreter.

**The runs**, each through npu-run (`npu_compile.device.run_npu_run`, with
npu-run's ``--timeout-ms`` and ``--setup-timeout-ms`` under a process
timeout), on the same ``SEEDS`` seeded inputs, member by member, in this
order: the installed blob, the hybrid blob, the installed blob again.
Everything that needs no device (the guard, the inputs, the reference
interpreter's bounds) is done for every member before the first run. At the
first timeout or npu-run failure the run stops, nothing further runs,
nothing is done to the device, the partial record is written and the
owner's recovery steps are printed (``RECOVERY_STEPS``, the list in
``docs/OPTION2.md``, "Device recovery").

**The checks**, per member and seed: the hybrid outputs against the
installed outputs (bit for bit when the code is identical, else both within
the tolerance of the reference interpreter, and the largest difference
recorded); the two installed runs bit for bit equal; the installed outputs
within the tolerance of the reference interpreter.

**The record** is ``experiments/n2/device-run.json``, written only by a real
run, with the version manifest (git, OpenVINO, the driver as npu-run loaded
it, npu-run, the Intel tools, every blob), the guard, every run and every
check. No OpenVINO device query is made.

``--dry-run`` performs the guard, prepares the inputs and prints the exact
npu-run commands, and touches nothing on the device.

Usage (from the repository root, with the project venv)::

    python scripts/n2_device_run.py --dry-run --blobs C:/dev/n0/work/n2/compile \\
        --work C:/dev/n0/work/n2/device-run --approved <sha256> <sha256>

Exit status: 0 every check passed (or the dry run's guard passed); 1 a check
failed; 2 refused (the guard, battery power, a dirty tree, missing tools);
3 npu-run failed or the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import json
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
import n0_reproduce  # noqa: E402

PREDICTION_ID = "n2-device-run"
SCHEMA = "n2-device-run/1"
MEMBERS = ("mb_conv_c64_h56_k3_f16", "lenet")
SUITE_O0 = n0_device_run.SUITE_O0
HYBRID = REPO / "experiments" / "n2" / "hybrid.json"
OUT = REPO / "experiments" / "n2" / "device-run.json"
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = 0, 1, 2, 3
SEEDS = n0_device_run.SEEDS
WARMUP = n0_device_run.WARMUP
ITERATIONS = n0_device_run.ITERATIONS
#: (label, which blob) in run order, per member.
ORDER = (
    ("installed_before", "installed"),
    ("hybrid", "hybrid"),
    ("installed_after", "installed"),
)
#: The owner's recovery steps (docs/OPTION2.md, "Device recovery"), printed
#: when a run stops. Agents never do any of these.
RECOVERY_STEPS = (
    "1. Stop everything that uses the NPU: close any Python, npu-run or "
    "OpenVINO process still running (Task Manager, Details).",
    "2. See whether Windows still sees the device: Device Manager, Neural "
    'processors, "Intel(R) NPU" (called Intel(R) AI Boost by some driver '
    "versions). A yellow mark or code 43 means the driver gave up on it. "
    "The driver may reset the device on its own (it did in N4-C); with no "
    "mark, go to step 3.",
    "3. Check it answers: .venv\\Scripts\\python scripts\\npu_agreement.py "
    "--suite --members lenet --json %TEMP%\\npu-check.json (exit 3 is a "
    "timeout). If it passes, the NPU is back.",
    "4. With the owner's approval: Device Manager, right-click \"Intel(R) "
    'NPU", Disable device, then Enable device (administrator rights). '
    "Repeat step 3.",
    "5. Reboot. Repeat step 3.",
    "6. If it still does not answer, note the driver version (Device "
    "Manager, Driver tab; measured with 32.0.100.4841) and do not reinstall "
    "or change the driver without deciding to.",
)


# =============================================================================
# The guard: no device contact.
# =============================================================================


def default_blobs(blobs: Path, member: str) -> tuple[Path, Path]:
    """Where ``n2_hybrid.py compile`` leaves a member's two blobs: the
    installed one, and the packaged hybrid one (or the bare ELF when the
    hybrid ELF could not be packaged)."""
    installed = blobs / "installed" / f"{member}.blob"
    packaged = blobs / f"{member}.hybrid.blob"
    return installed, (
        packaged if packaged.is_file() else blobs / "hybrid" / f"{member}.blob"
    )


def well_formed(objdump: Path, blob: Path) -> tuple[bool, str]:
    """``npu-objdump --json --decode`` reads the blob: exit 0, a section
    table, and a decode with no refusal and no error."""
    try:
        done = subprocess.run(
            [str(objdump), str(blob), "--json", "--decode"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"npu-objdump did not run: {exc}"
    if done.returncode != 0:
        return False, f"npu-objdump exit {done.returncode}: {done.stderr.strip()[:300]}"
    try:
        document = json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        return False, f"npu-objdump wrote no JSON: {exc}"
    return judge_objdump(document)


def judge_objdump(document: dict[str, Any]) -> tuple[bool, str]:
    sections = document.get("inventory", {}).get("sections") or []
    if not sections:
        return False, "npu-objdump found no sections"
    decode = document.get("decode")
    if not isinstance(decode, dict):
        return False, "npu-objdump did not decode the blob"
    if decode.get("refusal"):
        return False, f"npu-objdump --decode refused: {decode['refusal']}"
    if decode.get("applied") is not True:
        return False, "npu-objdump --decode was not applied"
    count = len(decode.get("descriptors") or [])
    if not count:
        return False, "npu-objdump --decode found no descriptor"
    return True, f"{len(sections)} sections, {count} descriptors decoded"


@dataclass
class MemberGuard:
    member: str
    installed: Path
    hybrid: Path
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    comparison: dict[str, Any] | None = None
    code_identical: bool = False

    @property
    def passed(self) -> bool:
        return not self.reasons and bool(self.checks) and all(self.checks.values())

    def check(self, name: str, ok: bool, reason: str) -> None:
        self.checks[name] = ok
        if not ok:
            self.reasons.append(f"{self.member}: {name}: {reason}")


def guard_member(
    member: str,
    installed: Path,
    hybrid: Path,
    approved: list[str],
    known_good_sha256: str | None,
    objdump: Path,
) -> MemberGuard:
    """Every condition under which ``member``'s hybrid blob may reach the
    device, and whether its code equals the installed blob's."""
    result = MemberGuard(member, installed, hybrid)
    for path in (installed, hybrid):
        if not path.is_file():
            result.check("blobs_exist", False, f"{path} does not exist")
            return result
    installed_sha = n0_device_run.sha256_file(installed)
    hybrid_sha = n0_device_run.sha256_file(hybrid)
    result.check(
        "installed_is_known_good",
        known_good_sha256 is not None and installed_sha == known_good_sha256,
        f"the installed blob's sha256 {installed_sha} is not the known-good "
        f"{known_good_sha256} of {SUITE_O0.relative_to(REPO).as_posix()}",
    )
    result.check(
        "hybrid_sha256_approved",
        hybrid_sha in {a.lower() for a in approved},
        f"the hybrid blob's sha256 {hybrid_sha} is not in the approved list "
        f"given on the command line",
    )
    ok, why = well_formed(objdump, hybrid)
    result.check("hybrid_well_formed", ok, why)
    if ok:
        try:
            result.comparison = n0_reproduce.compare(
                installed.read_bytes(),
                hybrid.read_bytes(),
                n0_reproduce.objdump(objdump, installed),
                n0_reproduce.objdump(objdump, hybrid),
            )
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
            result.check("comparison_read", False, f"npu-objdump failed: {exc}")
            return result
        result.code_identical = code_identical(result.comparison)
    return result


def code_identical(comparison: dict[str, Any]) -> bool:
    """Same size, same section table, every differing byte inside
    ``info.compiler.hash``: the code the installed blob carries."""
    if not comparison.get("size_equal") or comparison.get("differing_bytes") is None:
        return False
    rows = comparison.get("differing_sections", [])
    regions = set(comparison.get("differing_bytes_by_region") or {})
    return (
        comparison["sections"][0] == comparison["sections"][1]
        and regions <= {n0_reproduce.HASH_SECTION}
        and all(
            row.get("name") == n0_reproduce.HASH_SECTION
            and set(row.get("differs_in", [])) == {"content"}
            for row in rows
        )
    )


# =============================================================================
# The runs.
# =============================================================================


def plan(
    guards: list[MemberGuard],
    prepared: dict[str, n0_device_run.Prepared],
    work: Path,
) -> list[tuple[str, str, int, Path, Path, list[str]]]:
    """``(member, label, seed, blob, output directory, npu-run command)`` in
    run order: member by member, installed, hybrid, installed again."""
    from npu_compile.device import npu_run_command

    steps = []
    for g in guards:
        blobs = {"installed": g.installed, "hybrid": g.hybrid}
        for label, which in ORDER:
            for seed in SEEDS:
                out = work / "runs" / g.member / f"{label}_{seed}"
                command = npu_run_command(
                    blobs[which],
                    prepared[g.member].feeds[seed],
                    out,
                    warmup=WARMUP,
                    iterations=ITERATIONS,
                )
                steps.append((g.member, label, seed, blobs[which], out, command))
    return steps


def evaluate_member(
    outputs: dict[tuple[str, int], list[np.ndarray]],
    prepared: n0_device_run.Prepared,
    identical: bool,
) -> dict[str, Any]:
    """Per seed: hybrid against installed, installed against installed, and
    each against the reference interpreter."""
    from npu_agreement import agreement
    from npu_compile.device import bitwise_equal

    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        before = outputs[("installed_before", seed)]
        hybrid = outputs[("hybrid", seed)]

        def against_reference(got: list[np.ndarray], seed: int = seed) -> list[Any]:
            return [
                {
                    "name": name,
                    **agreement(o.astype(np.float64), b.value, b.error, b.discrete),
                }
                for name, o, b in zip(
                    prepared.result_names, got, prepared.bounds[seed], strict=True
                )
            ]

        record: dict[str, Any] = {
            "hybrid_equals_installed": bitwise_equal(hybrid, before),
            "installed_runs_agree": bitwise_equal(
                outputs[("installed_after", seed)], before
            ),
            "installed_vs_reference_interpreter": against_reference(before),
            "hybrid_vs_reference_interpreter": against_reference(hybrid),
            "hybrid_minus_installed_max_abs": [
                float(np.max(np.abs(h.astype(np.float64) - i.astype(np.float64))))
                for h, i in zip(hybrid, before, strict=True)
            ],
        }
        record["hybrid_check"] = (
            "bitwise" if identical else "both within tolerance of the reference"
        )
        record["hybrid_passed"] = (
            record["hybrid_equals_installed"]
            if identical
            else all(o["passed"] for o in record["hybrid_vs_reference_interpreter"])
            and all(o["passed"] for o in record["installed_vs_reference_interpreter"])
        )
        per_seed[str(seed)] = record
    return per_seed


def member_checks(per_seed: dict[str, Any]) -> dict[str, bool]:
    return {
        "hybrid_passed": all(s["hybrid_passed"] for s in per_seed.values()),
        "installed_runs_agree": all(
            s["installed_runs_agree"] for s in per_seed.values()
        ),
        "installed_within_tolerance": all(
            o["passed"]
            for s in per_seed.values()
            for o in s["installed_vs_reference_interpreter"]
        ),
    }


# =============================================================================
# The record.
# =============================================================================


def version_manifest(
    guards: list[MemberGuard], reports: dict[str, dict[str, Any]]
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
    hybrid = json.loads(HYBRID.read_text(encoding="utf-8")) if HYBRID.is_file() else {}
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
        "intel_tools": hybrid.get("manifest", {}).get("intel_tools"),
        "hybrid_record_sha256": (
            n0_device_run.sha256_file(HYBRID) if HYBRID.is_file() else None
        ),
        "blobs": {
            g.member: {
                which: {
                    "file": path.name,
                    "sha256": n0_device_run.sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for which, path in (("installed", g.installed), ("hybrid", g.hybrid))
            }
            for g in guards
        },
    }


def print_recovery(out: Any = sys.stderr) -> None:
    print(
        "Nothing was done to the device. The owner's recovery steps "
        '(docs/OPTION2.md, "Device recovery"):',
        file=out,
    )
    for step in RECOVERY_STEPS:
        print(f"  {step}", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--blobs",
        type=Path,
        required=True,
        help="the work directory of n2_hybrid.py compile",
    )
    parser.add_argument(
        "--approved",
        nargs="+",
        required=True,
        metavar="SHA256",
        help="the hybrid blobs' sha256 the owner approved",
    )
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="inputs and npu-run outputs go here (nothing in it is committed)",
    )
    parser.add_argument("--members", nargs="+", default=list(MEMBERS))
    parser.add_argument(
        "--objdump", type=Path, default=REPO / "build" / "bin" / "npu-objdump.exe"
    )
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

    guards = []
    for member in args.members:
        installed, hybrid = default_blobs(args.blobs, member)
        guards.append(
            guard_member(
                member,
                installed,
                hybrid,
                args.approved,
                n0_device_run.known_good_sha(member),
                args.objdump,
            )
        )
    for g in guards:
        for name, ok in g.checks.items():
            print(f"guard {g.member} {name}: {'pass' if ok else 'FAIL'}")
        if g.comparison is not None:
            print(
                f"guard {g.member}: code identical to the installed blob: "
                f"{g.code_identical} ({g.comparison['differing_bytes']} differing "
                f"bytes, by region {g.comparison.get('differing_bytes_by_region')})"
            )
    if not all(g.passed for g in guards):
        for g in guards:
            for reason in g.reasons:
                print(f"refused: {reason}", file=sys.stderr)
        print("refused: nothing was run on the device", file=sys.stderr)
        return EXIT_REFUSED

    work: Path = args.work.resolve()
    prepared = {
        g.member: n0_device_run.prepare(g.member, work / g.member) for g in guards
    }
    steps = plan(guards, prepared, work)
    sha, dirty = results.git_state()
    state = environment.snapshot()
    print(f"git {sha} dirty={dirty}; power {state.get('power_source')}")

    if args.dry_run:
        print(f"dry run: the guard passed; {len(steps)} npu-run invocations, in order:")
        for index, (member, label, seed, _, _, command) in enumerate(steps, 1):
            print(f"[{index}] {member} {label} seed {seed}:")
            print("    " + subprocess.list2cmdline(command))
        print("dry run: nothing was run on the device")
        return EXIT_OK

    if dirty:
        print("refused: the tree is dirty; the record must come from a commit")
        return EXIT_REFUSED
    if (work / "runs").exists():
        print(f"refused: {work / 'runs'} exists; the run starts from no outputs")
        return EXIT_REFUSED
    if not environment.on_ac(state):
        print(f"refused: not on AC power ({state.get('power_source')})")
        return EXIT_REFUSED

    landed = predictions.landing_sha(PREDICTION_ID)
    outputs: dict[str, dict[tuple[str, int], list[np.ndarray]]] = {
        g.member: {} for g in guards
    }
    reports: dict[str, dict[str, Any]] = {}
    runs: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    for index, (member, label, seed, blob, out, command) in enumerate(steps, 1):
        record: dict[str, Any] = {
            "position": index,
            "member": member,
            "label": label,
            "blob": dict(ORDER)[label],
            "seed": seed,
            "command": subprocess.list2cmdline(command),
        }
        runs.append(record)
        print(f"[{index}/{len(steps)}] {member} {label} seed {seed}", flush=True)
        try:
            got, report = run_npu_run(
                blob,
                prepared[member].feeds[seed],
                out,
                warmup=WARMUP,
                iterations=ITERATIONS,
            )
        except (DeviceTimeout, RuntimeError) as exc:
            kind = "timeout" if isinstance(exc, DeviceTimeout) else "npu_run_failed"
            record["error"] = {"kind": kind, "message": str(exc)}
            failure = {
                "position": index,
                "member": member,
                "label": label,
                "seed": seed,
                "kind": kind,
            }
            print(f"{member} {label} seed {seed}: {exc}", file=sys.stderr)
            break
        outputs[member][(label, seed)] = got
        reports[f"{member}_{label}_{seed}"] = report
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
        "members": list(args.members),
        "approved": sorted(a.lower() for a in args.approved),
        "manifest": version_manifest(guards, reports),
        "power_source": state.get("power_source"),
        "guard": {
            g.member: {
                "checks": g.checks,
                "code_identical": g.code_identical,
                "comparison": g.comparison,
            }
            for g in guards
        },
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
            f"stopped at run {failure['position']} ({failure['member']} "
            f"{failure['label']}, {failure['kind']}); nothing further ran. "
            f"Partial record: {args.out}",
            file=sys.stderr,
        )
        print_recovery()
        return EXIT_TIMEOUT

    per_member: dict[str, Any] = {}
    checks: dict[str, bool] = {"no_device_failure": True}
    for g in guards:
        per_seed = evaluate_member(
            outputs[g.member], prepared[g.member], g.code_identical
        )
        member_result = member_checks(per_seed)
        per_member[g.member] = {"per_seed": per_seed, "checks": member_result}
        for name, ok in member_result.items():
            checks[f"{g.member}.{name}"] = ok
    checks["deterministic_within_invocation"] = all(
        r["deterministic_within_invocation"] for r in runs
    )
    document["per_member"] = per_member
    document["checks"] = checks
    document["passed"] = all(checks.values())
    n0_device_run.write_record(document, args.out)
    for name, ok in checks.items():
        print(f"{name}: {'pass' if ok else 'FAIL'}")
    print(f"wrote {args.out}; passed: {document['passed']}")
    return EXIT_OK if document["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
