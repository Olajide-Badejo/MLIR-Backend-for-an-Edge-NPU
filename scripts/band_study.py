#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The band robustness study: sessions under recorded cold and warm
conditions, and the excursions from a baseline's bands (P5, ADR 0041).

    python scripts/band_study.py run --work DIR --raw DIR --load-build DIR
        [--schedule cold,warm,cold,warm,cold,warm,cold,warm]
        [--cold-idle-min 30] [--warm-load-min 10] [--free-min 30]
        [--runs 200] [--warmup 20] [--warmup-ms 2000] [--first-seed 101]
    python scripts/band_study.py condition cold|warm --load-build DIR
        [--cold-idle-min 30] [--warm-load-min 10] -- COMMAND...
    python scripts/band_study.py excursions --variance DIR --baseline-rev REV
        --out FILE

The second variance study ran six sessions in 80 minutes on one idle
evening, and its bands were left by single check sessions on a laptop that
had just built or had been idle for longer. ``run`` measures sessions in
the two conditions a developer runs a check in:

- **cold**: at least ``--cold-idle-min`` minutes with no NPU work and no
  heavy CPU work from this script, counted from the end of the last
  session, load or free window;
- **warm**: directly after at least ``--warm-load-min`` minutes of
  sustained CPU load, clean rebuilds of the build tree ``--load-build``
  (``cmake --build DIR --clean-first``) repeated until the time has passed.

After each warm session the script waits ``--free-min`` minutes, a window
in which other work may run, before the next cold session's idle time
starts; nothing else may use the NPU or load the CPU outside it. Each
session is one ``scripts/run_benchmarks.py latency`` run over every member
with the second study's protocol and no profiled runs, its condition
recorded in every manifest (``manifest.condition``) next to the thermal
reading and the power mode the harness records anyway. ``RAW/study.json``
logs every phase.

``condition`` makes one condition and then runs ``COMMAND`` with
``--condition LABEL --condition-detail TEXT`` appended: the validation
checks run as ``condition warm ... -- python
scripts/regression_baseline.py check ...``.

``excursions`` compares every session median of the variance results in
``--variance`` with the bands of ``experiments/baseline/baseline.json`` as
committed at ``--baseline-rev``, and writes every member, metric and
session outside its band.

Nothing here changes a power, driver or system setting. Exit status: 0
done; 1 a session, a load or a check failed; 2 not on AC power or no NPU;
3 the NPU did not answer.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_bench import bands, environment, results  # noqa: E402

LOG_SCHEMA = "npu-band-study-log/1"
EXCURSIONS_SCHEMA = "npu-band-excursions/1"
BASELINE_PATH = "experiments/baseline/baseline.json"

#: A session that has not finished in this long is stopped and reported.
SESSION_TIMEOUT_S = 3600
#: One clean rebuild that has not finished in this long fails the load.
LOAD_ROUND_TIMEOUT_S = 3600


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


def wait_idle(since: float, idle_min: float) -> str:
    """Sleep until ``idle_min`` minutes have passed since ``since``."""
    remaining = since + idle_min * 60 - time.time()
    if remaining > 0:
        time.sleep(remaining)
    return (
        f"no NPU work and no heavy CPU work from this project's processes for "
        f"{minutes(time.time() - since)} before the session"
    )


def load(build: Path, load_min: float) -> str:
    """Clean rebuilds of ``build`` until ``load_min`` minutes have passed."""
    started = time.time()
    rounds = 0
    while time.time() - started < load_min * 60:
        completed = subprocess.run(
            ["cmake", "--build", str(build), "--clean-first"],
            capture_output=True, text=True,
            timeout=LOAD_ROUND_TIMEOUT_S, check=False,
        )  # fmt: skip
        rounds += 1
        if completed.returncode != 0:
            raise RuntimeError(
                f"the load's rebuild of {build} exited {completed.returncode}: "
                f"{completed.stderr[-500:]}"
            )
    return (
        f"directly after {minutes(time.time() - started)} of sustained CPU load: "
        f"{rounds} clean rebuild(s) of the build tree {build.name} "
        f"(cmake --build --clean-first)"
    )


def condition_detail(args: argparse.Namespace, label: str, since: float) -> str:
    if label == "cold":
        return wait_idle(since, args.cold_idle_min)
    return load(args.load_build, args.warm_load_min)


def snapshot() -> dict[str, Any]:
    state = environment.snapshot(cpu_interval_s=1.0)
    return {
        key: state.get(key)
        for key in ("power_source", "power_mode", "cpu_load", "thermal")
    }


def run(args: argparse.Namespace) -> int:
    args.raw.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {
        "schema": LOG_SCHEMA,
        "config": {
            "schedule": args.schedule,
            "cold_idle_min": args.cold_idle_min,
            "warm_load_min": args.warm_load_min,
            "free_min": args.free_min,
            "load_build": args.load_build.name,
            "runs": args.runs,
            "warmup": args.warmup,
            "warmup_ms": args.warmup_ms,
            "profile_runs": 0,
            "cooldown_s": args.cooldown_s,
            "first_seed": args.first_seed,
        },
        "phases": [],
    }
    log_path = args.raw / "study.json"

    def note(phase: dict[str, Any]) -> None:
        log["phases"].append(phase)
        log_path.write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(phase), flush=True)

    since = time.time()
    for index, label in enumerate(args.schedule, start=1):
        session = f"s{index}"
        note({"phase": f"{label} condition", "session": session, "started": now()})
        try:
            detail = condition_detail(args, label, since)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            note({"phase": "load failed", "session": session, "error": str(error)})
            return 1
        command = [
            sys.executable, str(REPO / "scripts" / "run_benchmarks.py"), "latency",
            "--work", str(args.work), "--out", str(args.raw / session),
            "--session", session, "--order-seed", str(args.first_seed + index - 1),
            "--runs", str(args.runs), "--warmup", str(args.warmup),
            "--warmup-ms", str(args.warmup_ms), "--profile-runs", "0",
            "--cooldown-s", str(args.cooldown_s),
            "--condition", label, "--condition-detail", detail,
        ]  # fmt: skip
        entry: dict[str, Any] = {
            "phase": "session",
            "session": session,
            "condition": label,
            "detail": detail,
            "state_at_start": snapshot(),
            "started": now(),
        }
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=SESSION_TIMEOUT_S, check=False,
            )  # fmt: skip
            entry["exit"] = completed.returncode
            entry["stderr_tail"] = completed.stderr[-2000:]
        except subprocess.TimeoutExpired:
            entry["exit"] = "timeout"
        entry["ended"] = now()
        note(entry)
        if entry["exit"] != 0:
            return 3 if entry["exit"] in (3, "timeout") else 1
        since = time.time()
        if label == "warm" and index < len(args.schedule):
            note({"phase": "free window", "started": now(), "minutes": args.free_min})
            time.sleep(args.free_min * 60)
            since = time.time()
    note({"phase": "done", "at": now()})
    return 0


def condition(args: argparse.Namespace) -> int:
    command = list(args.command)
    if not command:
        print("condition: no command after --", file=sys.stderr)
        return 1
    print(f"{args.label} condition: started {now()}", flush=True)
    try:
        detail = condition_detail(args, args.label, time.time())
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"condition: {error}", file=sys.stderr)
        return 1
    print(f"{args.label} condition: {detail}; running at {now()}", flush=True)
    return subprocess.run(
        [*command, "--condition", args.label, "--condition-detail", detail],
        check=False,
    ).returncode


def baseline_at(rev: str) -> tuple[dict[str, Any], str]:
    text = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{rev}:{BASELINE_PATH}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return json.loads(text), hashlib.sha256(text.encode("utf-8")).hexdigest()


def excursions(args: argparse.Namespace) -> int:
    baseline, digest = baseline_at(args.baseline_rev)
    found: list[dict[str, Any]] = []
    sessions: dict[str, dict[str, Any]] = {}
    pairs = 0
    for path in sorted(args.variance.glob("*-variance.json")):
        document = results.load_result(path)
        name = document["cell"]["member"]
        entry = baseline["members"][name]
        for session in document["metrics"]["sessions"]:
            manifest = session["manifest"]
            label = session["label"]
            condition_label = (manifest.get("condition") or {}).get("label")
            seen = sessions.setdefault(
                label, {"condition": condition_label, "pairs": 0, "excursions": 0}
            )
            for metric in ("device_us", "host_us"):
                band = entry["bands"][metric]
                value = session[metric]["median"]
                pairs += 1
                seen["pairs"] += 1
                if bands.in_band(band, value):
                    continue
                seen["excursions"] += 1
                zones = (manifest.get("thermal_at_start") or {}).get("zones_celsius")
                found.append(
                    {
                        "member": name,
                        "metric": metric,
                        "session": label,
                        "condition": condition_label,
                        "median": value,
                        "low": band["low"],
                        "high": band["high"],
                        "direction": "slower" if value > band["high"] else "faster",
                        "thermal_zones_celsius_at_start": zones,
                    }
                )
    by_condition: dict[str, int] = {}
    for item in found:
        key = str(item["condition"])
        by_condition[key] = by_condition.get(key, 0) + 1
    document = {
        "schema": EXCURSIONS_SCHEMA,
        "written_by": "scripts/band_study.py excursions",
        "variance": args.variance.resolve().relative_to(REPO).as_posix(),
        "baseline": {
            "path": BASELINE_PATH,
            "rev": subprocess.run(
                ["git", "-C", str(REPO), "rev-parse", "--short", args.baseline_rev],
                capture_output=True, text=True, check=True,
            ).stdout.strip(),  # fmt: skip
            "sha256": digest,
        },
        "pairs": pairs,
        "excursions": len(found),
        "by_condition": by_condition,
        "by_direction": {
            d: sum(1 for item in found if item["direction"] == d)
            for d in ("slower", "faster")
        },
        "by_metric": {
            m: sum(1 for item in found if item["metric"] == m)
            for m in ("device_us", "host_us")
        },
        "sessions": dict(
            sorted(sessions.items(), key=lambda kv: int(kv[0].lstrip("s")))
        ),
        "items": found,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(results.dumps(document) + "\n", encoding="utf-8", newline="\n")
    print(
        f"{len(found)} excursions in {pairs} member, metric and session pairs "
        f"({by_condition})"
    )
    return 0


def csv(text: str) -> list[str]:
    return [part for part in text.split(",") if part]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    def conditions(p: argparse.ArgumentParser) -> None:
        p.add_argument("--load-build", type=Path, required=True)
        p.add_argument("--cold-idle-min", type=float, default=30.0)
        p.add_argument("--warm-load-min", type=float, default=10.0)

    p = sub.add_parser("run")
    conditions(p)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--schedule", type=csv, default=["cold", "warm"] * 4)
    p.add_argument("--free-min", type=float, default=30.0)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--warmup-ms", type=int, default=2000)
    p.add_argument("--cooldown-s", type=float, default=2.0)
    p.add_argument("--first-seed", type=int, default=101)
    p = sub.add_parser("condition")
    p.add_argument("label", choices=results.CONDITIONS)
    conditions(p)
    p = sub.add_parser("excursions")
    p.add_argument("--variance", type=Path, required=True)
    p.add_argument("--baseline-rev", required=True)
    p.add_argument("--out", type=Path, required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1 :]
    args = parser.parse_args(argv)
    args.command = command
    if args.mode == "run" and set(args.schedule) - set(results.CONDITIONS):
        parser.error(f"--schedule takes {results.CONDITIONS}")
    return int(
        {"run": run, "condition": condition, "excursions": excursions}[args.mode](args)
    )


if __name__ == "__main__":
    sys.exit(main())
