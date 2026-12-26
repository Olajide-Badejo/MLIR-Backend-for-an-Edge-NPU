# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N0, the device run: the self-built blob on the NPU, once, beside the installed one.

N0 showed that the self-built compiler's blob for ``mb_conv_c64_h56_k3_f16``
at ``-O0`` equals the installed compiler's blob in every byte except the
compiler commit in ``info.compiler.hash`` (``experiments/n0/reproduce.json``).
The owner approved running that one blob on the NPU once, attended. This
script is that run.

**The guard**, before anything touches the device. The run is refused, with
the reasons named, exit 2 and no device contact, unless all of these hold:

- the installed blob's sha256 is the one ``experiments/p4/suite_o0.json``
  records for the member (the blob P4 ran and checked);
- the self-built blob's sha256 is the one given on the command line;
- the two blobs have the same size and the same section table (npu-objdump);
- every differing byte lies inside ``info.compiler.hash``.

The section diff is `n0_reproduce.compare`, the same code that produced
N0's comparison.

**The runs**, each through npu-run (`npu_compile.device.run_npu_run`, with
npu-run's ``--timeout-ms`` and ``--setup-timeout-ms`` under a process
timeout), on the same ``SEEDS`` seeded inputs
(`npu_frontend.mapping_cases.seeded_inputs`, as `scripts/npu_agreement.py`),
in this order: the installed blob (the device is healthy), the self-built
blob, the installed blob again (the device is still healthy). Everything
that needs no device (the guard, the inputs, the reference interpreter's
bounds) is done before the first run.

**The checks**: the self-built outputs byte equal to the installed outputs
for every input; the two installed runs byte equal; the installed outputs
within the derived FP16 tolerance of the reference interpreter
(``tolerances.NPU_O0``, `npu_agreement.agreement`, as P4); no npu-run
failure.

**On a device timeout or any npu-run failure** the run stops at once and
nothing further runs; the partial record is written and nothing is done to
the device. The owner's recovery steps are in ``docs/OPTION2.md`` ("Device
recovery").

**The record** is ``experiments/n0/device-run.json``: the version manifest
(git sha and dirty state, OpenVINO, the driver as npu-run loaded it, the
compiler DLLs and versions, npu-run, the blob shas), the guard, every run
and every check. No OpenVINO device query is made; the driver version comes
from npu-run's own report.

``--dry-run`` performs the guard, prepares the inputs and prints the exact
npu-run commands, and touches nothing on the device.

Usage (from the repository root, with the project venv)::

    python scripts/n0_device_run.py --dry-run \\
        --installed-blob C:/dev/n0/work/reproduce/mb_conv_c64_h56_k3_f16.installed.blob \\
        --selfbuilt-blob C:/dev/n0/work/reproduce/mb_conv_c64_h56_k3_f16.selfbuilt.blob \\
        --selfbuilt-sha256 000c7d6b... --work C:/dev/n0/work/device-run

Exit status: 0 every check passed (or the dry run's guard passed); 1 a check
failed; 2 refused (the guard, battery power, a dirty tree, missing tools);
3 npu-run failed or the NPU did not answer within a timeout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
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

import n0_reproduce  # noqa: E402

PREDICTION_ID = "n0-device-run"
SCHEMA = "n0-device-run/1"
MEMBER = "mb_conv_c64_h56_k3_f16"
SUITE_O0 = REPO / "experiments" / "p4" / "suite_o0.json"
REPRODUCE = REPO / "experiments" / "n0" / "reproduce.json"
OUT = REPO / "experiments" / "n0" / "device-run.json"
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_TIMEOUT = 0, 1, 2, 3

#: The seeded inputs, from npu_agreement's seed.
SEED = 20261223
SEEDS = (SEED, SEED + 1, SEED + 2)
#: Per npu-run invocation: one warmup, then timed runs whose output hashes
#: npu-run reports run by run.
WARMUP = 1
ITERATIONS = 2
#: (label, which blob) in run order.
ORDER = (
    ("installed_before", "installed"),
    ("selfbuilt", "selfbuilt"),
    ("installed_after", "installed"),
)
RECOVERY = 'docs/OPTION2.md ("Device recovery")'


# =============================================================================
# The guard: no device contact.
# =============================================================================


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def known_good_sha(member: str, suite_o0: Path = SUITE_O0) -> str | None:
    """The sha256 of the blob P4 ran for ``member`` at ``-O0``."""
    document = json.loads(suite_o0.read_text(encoding="utf-8"))
    for entry in document["members"]:
        if entry["name"] == member:
            value: str = entry["manifest"]["blob"]["sha256"]
            return value
    return None


@dataclass
class Guard:
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    comparison: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return not self.reasons and bool(self.checks) and all(self.checks.values())

    def check(self, name: str, ok: bool, reason: str) -> None:
        self.checks[name] = ok
        if not ok:
            self.reasons.append(f"{name}: {reason}")


def guard(
    installed: Path,
    selfbuilt: Path,
    selfbuilt_sha256: str,
    known_good_sha256: str | None,
    objdump: Path,
) -> Guard:
    """Every condition under which the self-built blob may reach the device."""
    result = Guard()
    installed_sha = sha256_file(installed)
    selfbuilt_sha = sha256_file(selfbuilt)
    result.check(
        "installed_is_known_good",
        known_good_sha256 is not None and installed_sha == known_good_sha256,
        f"the installed blob's sha256 {installed_sha} is not the known-good "
        f"{known_good_sha256} of {SUITE_O0.relative_to(REPO).as_posix()}",
    )
    result.check(
        "selfbuilt_sha256_as_given",
        selfbuilt_sha == selfbuilt_sha256.lower(),
        f"the self-built blob's sha256 {selfbuilt_sha} is not the "
        f"{selfbuilt_sha256} given on the command line",
    )
    reference = installed.read_bytes()
    other = selfbuilt.read_bytes()
    try:
        comparison = n0_reproduce.compare(
            reference,
            other,
            n0_reproduce.objdump(objdump, installed),
            n0_reproduce.objdump(objdump, selfbuilt),
        )
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
        result.check("section_table_read", False, f"npu-objdump failed: {exc}")
        return result
    result.comparison = comparison
    result.check(
        "size_equal",
        bool(comparison["size_equal"]),
        f"the sizes differ: {comparison['bytes'][0]} and {comparison['bytes'][1]}",
    )
    rows = comparison["differing_sections"]
    layout = [
        row
        for row in rows
        if "only_in" in row or set(row.get("differs_in", [])) - {"content"}
    ]
    result.check(
        "section_table_equal",
        comparison["sections"][0] == comparison["sections"][1] and not layout,
        f"the section tables differ: {comparison['sections']} sections, {layout}",
    )
    by_region = comparison.get("differing_bytes_by_region") or {}
    outside = {k: v for k, v in by_region.items() if k != n0_reproduce.HASH_SECTION}
    content = [
        row.get("name") for row in rows if row.get("name") != n0_reproduce.HASH_SECTION
    ]
    result.check(
        "differences_only_in_compiler_hash",
        comparison["differing_bytes"] is not None and not outside and not content,
        f"bytes differ outside {n0_reproduce.HASH_SECTION}: {outside}, "
        f"sections {content}",
    )
    return result


# =============================================================================
# The runs.
# =============================================================================


@dataclass
class Prepared:
    names: list[str]
    feeds: dict[int, dict[str, Path]]
    """Per seed, npu-run's ``--input`` files."""
    bounds: dict[int, list[Any]]
    """Per seed, the reference interpreter's bounded outputs."""
    result_names: list[str]


def prepare(member: str, work: Path) -> Prepared:
    """The seeded inputs and the reference interpreter's bounds (no device)."""
    from npu_agreement import load_member
    from npu_frontend import import_model, refexec, tolerances
    from npu_frontend.mapping_cases import seeded_inputs
    from npu_frontend.mlir_reader import read_function

    model, _, _, _ = load_member(member, work)
    imported = import_model(model)
    function = read_function(imported.generic)
    names = list(imported.argument_names)
    feeds: dict[int, dict[str, Path]] = {}
    bounds: dict[int, list[Any]] = {}
    for seed in SEEDS:
        inputs = seeded_inputs(model, seed)
        directory = work / "inputs" / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        feeds[seed] = {}
        for key, array in inputs.items():
            feeds[seed][key] = directory / f"input_{key}.npy"
            np.save(feeds[seed][key], array)
        bounds[seed] = refexec.execute(
            function, [inputs[n] for n in names], arithmetic=tolerances.NPU_O0
        )
    return Prepared(names, feeds, bounds, list(imported.result_names))


def plan(
    blobs: dict[str, Path], prepared: Prepared, work: Path
) -> list[tuple[str, int, Path, list[str]]]:
    """``(label, seed, output directory, npu-run command)`` in run order."""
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
            steps.append((label, seed, out, command))
    return steps


def output_record(outputs: list[np.ndarray]) -> list[dict[str, Any]]:
    return [
        {
            "dtype": str(o.dtype),
            "shape": list(o.shape),
            "sha256": hashlib.sha256(o.tobytes()).hexdigest(),
        }
        for o in outputs
    ]


def evaluate(
    outputs: dict[tuple[str, int], list[np.ndarray]], prepared: Prepared
) -> dict[str, Any]:
    from npu_agreement import agreement
    from npu_compile.device import bitwise_equal

    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        before = outputs[("installed_before", seed)]
        tolerance = [
            {
                "name": name,
                **agreement(o.astype(np.float64), b.value, b.error, b.discrete),
            }
            for name, o, b in zip(
                prepared.result_names, before, prepared.bounds[seed], strict=True
            )
        ]
        per_seed[str(seed)] = {
            "selfbuilt_equals_installed": bitwise_equal(
                outputs[("selfbuilt", seed)], before
            ),
            "installed_runs_agree": bitwise_equal(
                outputs[("installed_after", seed)], before
            ),
            "installed_vs_reference_interpreter": tolerance,
        }
    return per_seed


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
    reproduce = json.loads(REPRODUCE.read_text(encoding="utf-8"))
    suite = json.loads(SUITE_O0.read_text(encoding="utf-8"))
    p4_environment = next(
        m["manifest"]["environment"] for m in suite["members"] if m["name"] == MEMBER
    )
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
        "p4_environment": {
            key: p4_environment.get(key)
            for key in (
                "openvino_version",
                "compiler_type",
                "compiler_version",
                "driver_version",
                "device_architecture",
            )
        },
        "installed_compiler_sha256": reproduce["manifest"]["installed_compiler_sha256"],
        "selfbuilt_compiler_sha256": reproduce["manifest"]["selfbuilt_compiler_sha256"],
        "reproduce_sha256": sha256_file(REPRODUCE),
        "blobs": {
            which: {
                "file": path.name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for which, path in blobs.items()
        },
    }


def write_record(document: dict[str, Any], out: Path) -> None:
    text = json.dumps(document, indent=2) + "\n"
    text = n0_reproduce.scrub(text)
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--installed-blob", type=Path, required=True)
    parser.add_argument("--selfbuilt-blob", type=Path, required=True)
    parser.add_argument("--selfbuilt-sha256", required=True)
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="inputs and npu-run outputs go here (nothing in it is committed)",
    )
    parser.add_argument("--member", default=MEMBER)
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

    for path in (args.installed_blob, args.selfbuilt_blob, args.objdump):
        if not path.is_file():
            print(f"refused: {path} does not exist", file=sys.stderr)
            return EXIT_REFUSED
    try:
        find_tool("npu-run")
    except Exception as exc:  # noqa: BLE001
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    checked = guard(
        args.installed_blob,
        args.selfbuilt_blob,
        args.selfbuilt_sha256,
        known_good_sha(args.member),
        args.objdump,
    )
    for name, ok in checked.checks.items():
        print(f"guard {name}: {'pass' if ok else 'FAIL'}")
    if checked.comparison is not None:
        c = checked.comparison
        print(
            f"guard: {c['differing_bytes']} differing bytes, by region "
            f"{c.get('differing_bytes_by_region')}, ranges {c.get('differing_ranges')}"
        )
    if not checked.passed:
        for reason in checked.reasons:
            print(f"refused: {reason}", file=sys.stderr)
        print("refused: nothing was run on the device", file=sys.stderr)
        return EXIT_REFUSED

    work: Path = args.work.resolve()
    blobs = {"installed": args.installed_blob, "selfbuilt": args.selfbuilt_blob}
    prepared = prepare(args.member, work)
    steps = plan(blobs, prepared, work)
    sha, dirty = results.git_state()
    state = environment.snapshot()
    print(f"git {sha} dirty={dirty}; power {state.get('power_source')}")

    if args.dry_run:
        print(f"dry run: the guard passed; {len(steps)} npu-run invocations, in order:")
        for index, (label, seed, _, command) in enumerate(steps, 1):
            print(f"[{index}] {label} seed {seed}:")
            print("    " + subprocess.list2cmdline(command))
        print("dry run: nothing was run on the device")
        return EXIT_OK

    if dirty:
        print("refused: the tree is dirty; the record must come from a commit")
        return EXIT_REFUSED
    if (work / "runs").exists():
        print(f"refused: {work / 'runs'} exists; the one run starts from no outputs")
        return EXIT_REFUSED
    if not environment.on_ac(state):
        print(f"refused: not on AC power ({state.get('power_source')})")
        return EXIT_REFUSED

    landed = predictions.landing_sha(PREDICTION_ID)
    outputs: dict[tuple[str, int], list[np.ndarray]] = {}
    reports: dict[str, dict[str, Any]] = {}
    runs: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    for index, (label, seed, out, command) in enumerate(steps, 1):
        which = dict(ORDER)[label]
        record: dict[str, Any] = {
            "position": index,
            "label": label,
            "blob": which,
            "seed": seed,
            "command": subprocess.list2cmdline(command),
        }
        runs.append(record)
        print(f"[{index}/{len(steps)}] {label} seed {seed}", flush=True)
        try:
            got, report = run_npu_run(
                blobs[which],
                prepared.feeds[seed],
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
                "outputs": output_record(got),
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
        "member": args.member,
        "manifest": version_manifest(blobs, reports),
        "power_source": state.get("power_source"),
        "guard": {"checks": checked.checks, "comparison": checked.comparison},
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
        write_record(document, args.out)
        print(
            f"stopped at run {failure['position']} ({failure['kind']}); nothing "
            f"further ran. Nothing was done to the device. The owner's recovery "
            f"steps are in {RECOVERY}. Partial record: {args.out}",
            file=sys.stderr,
        )
        return EXIT_TIMEOUT

    per_seed = evaluate(outputs, prepared)
    checks = {
        "selfbuilt_equals_installed": all(
            s["selfbuilt_equals_installed"] for s in per_seed.values()
        ),
        "installed_runs_agree": all(
            s["installed_runs_agree"] for s in per_seed.values()
        ),
        "installed_within_tolerance": all(
            o["passed"]
            for s in per_seed.values()
            for o in s["installed_vs_reference_interpreter"]
        ),
        "no_device_failure": True,
        "deterministic_within_invocation": all(
            r["deterministic_within_invocation"] for r in runs
        ),
    }
    document["per_seed"] = per_seed
    document["checks"] = checks
    document["passed"] = all(checks.values())
    write_record(document, args.out)
    for name, ok in checks.items():
        print(f"{name}: {'pass' if ok else 'FAIL'}")
    print(f"wrote {args.out}; passed: {document['passed']}")
    return EXIT_OK if document["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
