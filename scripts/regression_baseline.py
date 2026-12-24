#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The regression baseline (spec Section 15; ported in shape from v2's
``scripts/regression_baseline.py`` at e1a94d3, ADR 0039).

    python scripts/regression_baseline.py record
        [--variance experiments/p5/variance-steady]
        [--out experiments/baseline/baseline.json]
    python scripts/regression_baseline.py check --work DIR [--members a,b]
        [--inject hash|slow]
    python scripts/regression_baseline.py verify

``record`` derives the baseline from the committed second variance study,
the one at the settled clock (ADR 0041): per
member, the compiler input and the blob by sha256, the seeded inputs, the
output hashes (identical in every session, or it refuses), and a band per
timing metric (``npu_bench.bands``). It needs no device.

``check`` (local, on the NPU) compiles every member from the current tree
(``run_benchmarks.py prepare``), runs one latency session with the study's
warmup and run count, and compares (``npu_bench.bands.compare``): exact per
blob for correctness, banded for timing. A member outside a band on timing
alone is measured again in a second session, and the timing regression
stands only if the same metric is outside its band again
(``npu_bench.bands.confirm``, ADR 0041). ``--inject`` proves the check can fail: a
flipped output hash, or the device and host medians doubled.

``verify`` (CI, no device) re-derives the baseline from the committed
variance files and requires it to equal the committed baseline, so the
baseline cannot drift from the data it claims to come from.

Exit status: 0 every member passed; 1 a regression; 2 no NPU, no tools, not
on AC power; 3 the NPU did not answer; 4 no regression, but a member must be
re-baselined (a changed input or toolchain).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import bands, results  # noqa: E402

SCHEMA = "npu-regression-baseline/1"
VARIANCE = REPO / "experiments" / "p5" / "variance-steady"
BASELINE = REPO / "experiments" / "baseline" / "baseline.json"

EXIT_OK, EXIT_REGRESSION, EXIT_ENVIRONMENT, EXIT_TIMEOUT, EXIT_REBASELINE = (
    0,
    1,
    2,
    3,
    4,
)


def toolchain(manifest: dict[str, Any]) -> dict[str, Any]:
    return {f: manifest[f] for f in bands.TOOLCHAIN_FIELDS}


def derive(variance_dir: Path) -> dict[str, Any]:
    """The baseline document, from the committed variance results."""
    members: dict[str, Any] = {}
    measured_at = set()
    for path in sorted(variance_dir.glob("*-variance.json")):
        document = results.load_result(path)
        name = document["cell"]["member"]
        sessions = document["metrics"]["sessions"]
        outputs = {json.dumps(s["output_sha256"]) for s in sessions}
        if len(outputs) != 1:
            raise SystemExit(
                f"{name}: the outputs differ between sessions; no exact baseline"
            )
        protocols = {
            (s["warmup"], s["warmup_ms"], s["device_us"]["n"]) for s in sessions
        }
        if len(protocols) != 1:
            raise SystemExit(f"{name}: the sessions ran different protocols")
        warmup, warmup_ms, runs = protocols.pop()
        blob = document["manifest"]["blob"]
        measured_at.add(document["manifest"]["git_sha"])
        members[name] = {
            "cell": document["cell"]["name"].replace("-variance", "-latency"),
            "model_sha256": blob["model_sha256"],
            "xml_sha256": blob["xml_sha256"],
            "bin_sha256": blob["bin_sha256"],
            "blob_sha256": blob["sha256"],
            "inputs": {k: v["sha256"] for k, v in blob["inputs"].items()},
            "output_sha256": sessions[0]["output_sha256"],
            "toolchain": toolchain(document["manifest"]),
            "runs": runs,
            "warmup": warmup,
            "warmup_ms": warmup_ms,
            "bands": {
                metric: bands.derive_band(
                    [s[metric]["median"] for s in sessions], metric
                )
                for metric in ("device_us", "host_us")
            },
        }
    if not members:
        raise SystemExit(f"no variance results under {variance_dir}")
    return {
        "schema": SCHEMA,
        "derived_from": (
            f"{variance_dir.resolve().relative_to(REPO).as_posix()} "
            "(scripts/regression_baseline.py record)"
        ),
        "measured_at_git_sha": sorted(measured_at),
        "band_rule": bands.BAND_RULE,
        "correctness_rule": (
            "exact per blob: a changed blob for an unchanged compiler input, or a "
            "changed output hash for an unchanged blob and input, is a regression"
        ),
        "members": members,
    }


def record(args: argparse.Namespace) -> int:
    document = derive(args.variance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    print(f"recorded {len(document['members'])} members into {args.out}")
    return EXIT_OK


def verify(args: argparse.Namespace) -> int:
    committed = json.loads(args.out.read_text(encoding="utf-8"))
    derived = json.loads(results.dumps(derive(args.variance)))
    if committed != derived:
        print(
            f"{args.out} differs from what the committed variance results give; "
            "re-run `scripts/regression_baseline.py record`",
            file=sys.stderr,
        )
        return EXIT_REGRESSION
    print(
        f"{args.out}: {len(committed['members'])} members, derived from the variance study"
    )
    return EXIT_OK


def observed_from(cell: dict[str, Any]) -> dict[str, Any]:
    blob = cell["manifest"]["blob"]
    return {
        "model_sha256": blob["model_sha256"],
        "xml_sha256": blob["xml_sha256"],
        "bin_sha256": blob["bin_sha256"],
        "blob_sha256": blob["sha256"],
        "inputs": {k: v["sha256"] for k, v in blob["inputs"].items()},
        "output_sha256": cell["metrics"]["output_sha256"],
        "toolchain": toolchain(cell["manifest"]),
        "device_us": cell["metrics"]["device_us"]["median"],
        "host_us": cell["metrics"]["host_us"]["median"],
    }


def inject(observed: dict[str, Any], fault: str | None) -> dict[str, Any]:
    if fault == "hash":
        first = observed["output_sha256"][0]
        flipped = ("0" if first[0] != "0" else "1") + first[1:]
        observed["output_sha256"] = [flipped, *observed["output_sha256"][1:]]
    elif fault == "slow":
        observed["device_us"] *= 2.0
        observed["host_us"] *= 2.0
    return observed


def latency_session(
    args: argparse.Namespace, names: list[str], first: dict[str, Any], label: str
) -> int:
    """One latency session of ``names`` with the study's protocol, into
    ``work/<label>``; the harness's exit status."""
    harness = [sys.executable, str(REPO / "scripts" / "run_benchmarks.py")]
    step = [
        *harness, "latency", "--work", str(args.work), "--out", str(args.work / label),
        "--members", ",".join(names), "--profile-runs", "0", "--session", label,
        "--runs", str(first["runs"]), "--warmup", str(first["warmup"]),
        "--warmup-ms", str(first["warmup_ms"]),
    ]  # fmt: skip
    return subprocess.run(step, check=False).returncode


def compare_session(
    args: argparse.Namespace, baseline: dict[str, Any], names: list[str], label: str
) -> dict[str, list[bands.Finding]]:
    findings = {}
    for name in names:
        entry = baseline["members"][name]
        cell = results.load_result(args.work / label / f"{entry['cell']}.json")
        findings[name] = bands.compare(
            name, entry, inject(observed_from(cell), args.inject)
        )
    return findings


def check(args: argparse.Namespace) -> int:
    baseline = json.loads(args.out.read_text(encoding="utf-8"))
    names = args.members or list(baseline["members"])
    first = baseline["members"][names[0]]
    prepare = [
        sys.executable, str(REPO / "scripts" / "run_benchmarks.py"), "prepare",
        "--work", str(args.work), "--members", ",".join(names),
    ]  # fmt: skip
    code = subprocess.run(prepare, check=False).returncode
    if code == 0:
        code = latency_session(args, names, first, "check")
    if code != 0:
        print(f"the harness exited {code}", file=sys.stderr)
        return code if code in (2, 3) else 1
    by_member = compare_session(args, baseline, names, "check")
    # A member outside a band on timing alone is measured once more, in a
    # fresh session; its timing regression stands only if it repeats.
    doubtful = [n for n in names if bands.needs_confirming(by_member[n])]
    if doubtful:
        code = latency_session(args, doubtful, first, "check-confirm")
        if code != 0:
            print(f"the confirming session exited {code}", file=sys.stderr)
            return code if code in (2, 3) else 1
        again = compare_session(args, baseline, doubtful, "check-confirm")
        for name in doubtful:
            by_member[name] = bands.confirm(by_member[name], again[name])
    findings = [f for name in names for f in by_member[name]]
    for finding in findings:
        print(f"{finding.member}: {finding.kind}: {finding.what}")
    (args.work / "check.json").write_text(
        json.dumps(
            {
                "confirmed": doubtful,
                "findings": [f.as_json() for f in findings],
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    kinds = {f.kind for f in findings}
    if "regression" in kinds:
        return EXIT_REGRESSION
    return EXIT_REBASELINE if "rebaseline" in kinds else EXIT_OK


def csv(text: str) -> list[str]:
    return [part for part in text.split(",") if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("record", "verify", "check"):
        p = sub.add_parser(mode)
        p.add_argument("--variance", type=Path, default=VARIANCE)
        p.add_argument("--out", type=Path, default=BASELINE)
        if mode == "check":
            p.add_argument("--work", type=Path, required=True)
            p.add_argument("--members", type=csv)
            p.add_argument("--inject", choices=("hash", "slow"))
    args = parser.parse_args(argv)
    return int({"record": record, "verify": verify, "check": check}[args.mode](args))


if __name__ == "__main__":
    sys.exit(main())
