#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Release 3.1.0: the offline regression check of the release candidate.

    python scripts/r310_regression.py run --work DIR [--members a,b] [--out PATH]
    python scripts/r310_regression.py check [--record PATH]

3.1.0 adds an opt-in native backend beside 3.0.0's default path, which
must be unchanged. This script shows it with the NPU hidden from every
compile (the Level Zero loader's ``ZE_ENABLE_ALT_DRIVERS`` pointed at a
driver path that does not exist, as ``scripts/n0_reproduce.py`` does), so
nothing reaches the device:

1. **The default path.** Every suite member is compiled offline through
   the default path, each level in a fresh process, exactly as P8's
   ``scripts/levels_agreement.py`` compiled it (``npu_compile.levels``:
   the member's optimization and compiler type at the level,
   ``compile_onnx`` with no repeats). Each blob's sha256 and size must
   equal the recorded ones: P4's ``experiments/p4/suite_o0.json`` at
   ``-O0`` for all 38 members, and P8's ``experiments/p8/levels/<member>
   .json`` at ``-O0``, ``-O1`` and ``-O2`` wherever P8 compiled the blob
   offline (PLUGIN). P8 compiled ``mobilenet_v3_small`` and
   ``efficientnet_b0`` with DRIVER, the driver's compiler, which runs only
   on the device (ADR 0054); those six cells cannot be compiled with the
   NPU hidden and are listed as not checked, with that reason. Their
   ``-O0`` blob is still checked against P4's, which is PLUGIN.
2. **The native blobs.** The four blobs that ran on the device in N3-C and
   N4-C are written again by the documented commands (``python -m
   npu_compile ... --backend native [--tiles N]``, ``docs/OPTION2.md``)
   and must have the sha256 the device runs recorded
   (``experiments/n3/device-run.json``, ``experiments/n4/device-run-2.json``).

Any blob that differs fails the run (exit 1): the release stops. The
record is ``experiments/r310/offline-regression.json``. ``check`` reads it
again and recomputes every verdict from the referenced records, so a
record that claims a match the referenced files do not hold fails.

Exit status: 0 every blob equal; 1 a blob differs or a compile failed; 2
refused (the no-driver path exists, a member is missing from the cache).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

SCHEMA = "r310-offline-regression/1"
OUT = REPO / "experiments" / "r310" / "offline-regression.json"
P4 = "experiments/p4/suite_o0.json"
P8_LEVELS = "experiments/p8/levels"
LEVELS = ("O0", "O1", "O2")
#: A path with no driver behind it: the Level Zero loader then finds no NPU.
NO_DRIVER = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
CELL_TIMEOUT_S = 1800
#: The four blobs that ran on the device in N3-C and N4-C: the documented
#: command's arguments and where the device run recorded the sha256.
NATIVE: tuple[dict[str, Any], ...] = (
    {
        "key": "mb_conv_c64_h56_k3_f16.t1",
        "member": "mb_conv_c64_h56_k3_f16",
        "tiles": None,
        "record": "experiments/n3/device-run.json",
        "keys": ["manifest", "blobs", "native", "sha256"],
    },
    {
        "key": "mb_conv_c64_h56_k3_f16.t3",
        "member": "mb_conv_c64_h56_k3_f16",
        "tiles": 3,
        "record": "experiments/n4/device-run-2.json",
        "keys": ["manifest", "blobs", "mb_conv_native_t3", "sha256"],
    },
    {
        "key": "resnet_block.t1",
        "member": "resnet_block",
        "tiles": 1,
        "record": "experiments/n4/device-run-2.json",
        "keys": ["manifest", "blobs", "resnet_native_t1", "sha256"],
    },
    {
        "key": "resnet_block.t3",
        "member": "resnet_block",
        "tiles": 3,
        "record": "experiments/n4/device-run-2.json",
        "keys": ["manifest", "blobs", "resnet_native_t3", "sha256"],
    },
)


# =============================================================================
# Pure helpers (no tools; pytest runs them).
# =============================================================================


def read_json(path: str | Path) -> Any:
    return json.loads((REPO / path).read_text(encoding="utf-8"))


def field(path: str, keys: list[str]) -> Any:
    value = read_json(path)
    for key in keys:
        value = value[key]
    return value


def p4_blobs(document: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """P4's recorded ``-O0`` blob per member."""
    document = document or read_json(P4)
    return {
        m["name"]: {
            "sha256": m["manifest"]["blob"]["sha256"],
            "bytes": m["manifest"]["blob"]["bytes"],
        }
        for m in document["members"]
    }


def p8_cells(member: str) -> dict[str, dict[str, Any]]:
    """P8's recorded blob and compiler type per level of ``member``."""
    document = read_json(f"{P8_LEVELS}/{member}.json")
    return {
        level: {
            "sha256": cell["blob"]["sha256"],
            "bytes": cell["blob"]["bytes"],
            "compiler_type": cell["compiler_type"],
        }
        for level, cell in document["levels"].items()
    }


def plan(members: list[str]) -> list[dict[str, Any]]:
    """The cells to compile and the references each must equal.

    A cell is a member at a level. Its references are P4's blob (``-O0``)
    and P8's blob at the level where P8 compiled it with PLUGIN. A level
    with no PLUGIN reference is not compiled; ``not_offline`` lists it."""
    p4 = p4_blobs()
    cells = []
    for member in members:
        p8 = p8_cells(member)
        for level in LEVELS:
            refs = []
            if level == "O0":
                refs.append({"record": P4, **p4[member]})
            cell = p8.get(level)
            if cell is not None and cell["compiler_type"] == "PLUGIN":
                refs.append(
                    {
                        "record": f"{P8_LEVELS}/{member}.json",
                        "sha256": cell["sha256"],
                        "bytes": cell["bytes"],
                    }
                )
            if refs:
                cells.append({"member": member, "level": level, "references": refs})
    return cells


def not_offline(members: list[str]) -> list[dict[str, Any]]:
    """The recorded cells this check cannot compile with the NPU hidden."""
    out = []
    for member in members:
        for level, cell in p8_cells(member).items():
            if cell["compiler_type"] != "PLUGIN":
                out.append(
                    {
                        "member": member,
                        "level": level,
                        "record": f"{P8_LEVELS}/{member}.json",
                        "compiler_type": cell["compiler_type"],
                        "reason": "DRIVER compiles in the driver, which needs "
                        "the device (ADR 0054); not checked offline",
                    }
                )
    return out


def verdict(entry: dict[str, Any]) -> bool:
    """A cell is unchanged when it compiled and equals every reference."""
    return entry.get("returncode") == 0 and all(
        entry.get("blob_sha256") == r["sha256"]
        and entry.get("blob_bytes") == r["bytes"]
        for r in entry["references"]
    )


def summarize(document: dict[str, Any]) -> dict[str, Any]:
    cells = document["default_path"]
    native = document["native"]
    comparisons = sum(len(c["references"]) for c in cells)
    return {
        "members": len({c["member"] for c in cells}),
        "cells": len(cells),
        "cells_by_level": {
            level: sum(1 for c in cells if c["level"] == level) for level in LEVELS
        },
        "comparisons": comparisons,
        "comparisons_equal": sum(
            sum(
                1
                for r in c["references"]
                if c.get("blob_sha256") == r["sha256"]
                and c.get("blob_bytes") == r["bytes"]
            )
            for c in cells
        ),
        "cells_unchanged": sum(1 for c in cells if verdict(c)),
        "cells_differing": [
            f"{c['member']} {c['level']}" for c in cells if not verdict(c)
        ],
        "not_checked_offline": len(document["not_offline"]),
        "npu_hidden_in_every_compile": all(
            c.get("npu_device_present") is False for c in cells
        )
        and all(n.get("device_queried") is False for n in native),
        "native_blobs": len(native),
        "native_equal": sum(1 for n in native if n.get("equal")),
        "all_unchanged": all(verdict(c) for c in cells)
        and all(n.get("equal") for n in native),
    }


def check(document: dict[str, Any]) -> list[str]:
    """Recompute every verdict of a record from the files it names."""
    problems = []
    members = sorted({c["member"] for c in document["default_path"]})
    expected = {(c["member"], c["level"]): c["references"] for c in plan(members)}
    seen = set()
    for cell in document["default_path"]:
        key = (cell["member"], cell["level"])
        seen.add(key)
        if expected.get(key) != cell["references"]:
            problems.append(f"{key}: references are not the recorded blobs")
        if cell["unchanged"] != verdict(cell):
            problems.append(f"{key}: verdict does not recompute")
    if seen != set(expected):
        problems.append("the cells are not the plan's")

    def by_cell(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda r: (r["member"], r["level"]))

    if by_cell(document["not_offline"]) != by_cell(not_offline(members)):
        problems.append("not_offline is not what the records say")
    for entry in document["native"]:
        spec = next(n for n in NATIVE if n["key"] == entry["key"])
        recorded = field(spec["record"], spec["keys"])
        if entry["recorded_sha256"] != recorded:
            problems.append(f"{entry['key']}: recorded sha256 is not the device run's")
        if entry["equal"] != (entry.get("blob_sha256") == recorded):
            problems.append(f"{entry['key']}: verdict does not recompute")
    if {n["key"] for n in document["native"]} != {n["key"] for n in NATIVE}:
        problems.append("the native blobs are not the four that ran")
    if document["summary"] != summarize(document):
        problems.append("the summary does not recompute")
    return problems


# =============================================================================
# The compiles (need the build and the suite cache).
# =============================================================================


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hidden_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), env.get("PYTHONPATH", "")]
    )
    return env


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def cell_main(member: str, level: str, out_dir: Path) -> int:
    """One cell, in this (child) process: P8's compile of ``member`` at
    ``level``, offline with PLUGIN."""
    if os.environ.get("ZE_ENABLE_ALT_DRIVERS") != NO_DRIVER:
        raise SystemExit("cell: the NPU is not hidden from this process")
    from npu_compile import levels
    from npu_compile.pipeline import compile_onnx
    from npu_suite import manifest as suite

    found = {m.name: m for m in suite.members(suite.load_manifest())}
    entry = found[member]
    compile_onnx(
        entry.onnx_path(suite.cache_root()),
        out_dir,
        name=member,
        mode="offline",
        compiler_type="PLUGIN",
        repeats=0,
        optimization=levels.optimization(member, level),
    )
    return 0


def run_cell(cell: dict[str, Any], work: Path) -> dict[str, Any]:
    out = (work / cell["member"] / cell["level"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "cell",
        cell["member"],
        cell["level"],
        str(out),
    ]
    started = time.monotonic()
    done = subprocess.run(
        command,
        cwd=REPO,
        env=hidden_env(),
        capture_output=True,
        text=True,
        timeout=CELL_TIMEOUT_S,
    )
    entry = {
        **cell,
        "command": f"r310_regression.py cell {cell['member']} {cell['level']}",
        "returncode": done.returncode,
        "seconds": round(time.monotonic() - started, 1),
    }
    manifest_path = out / f"{cell['member']}.manifest.json"
    if done.returncode == 0 and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        blob = out / manifest["blob"]["file"]
        entry["blob_sha256"] = sha256_file(blob)
        entry["blob_bytes"] = blob.stat().st_size
        entry["compiler_type"] = manifest["environment"]["compiler_type"]
        entry["npu_device_present"] = manifest["environment"]["npu_device_present"]
    else:
        entry["error"] = (done.stderr or done.stdout)[-2000:]
    entry["unchanged"] = verdict(entry)
    return entry


def run_native(spec: dict[str, Any], work: Path) -> dict[str, Any]:
    from npu_suite import manifest as suite

    found = {m.name: m for m in suite.members(suite.load_manifest())}
    onnx = found[spec["member"]].onnx_path(suite.cache_root())
    out = (work / "native" / spec["key"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra = [] if spec["tiles"] is None else ["--tiles", str(spec["tiles"])]
    command = [
        sys.executable,
        "-m",
        "npu_compile",
        str(onnx),
        "--out-dir",
        str(out),
        "--backend",
        "native",
        *extra,
    ]
    done = subprocess.run(
        command,
        cwd=REPO / "python",
        env=hidden_env(),
        capture_output=True,
        text=True,
        timeout=CELL_TIMEOUT_S,
    )
    recorded = field(spec["record"], spec["keys"])
    entry: dict[str, Any] = {
        "key": spec["key"],
        "command": " ".join(
            ["python -m npu_compile", f"{spec['member']}.onnx", "--backend native"]
            + extra
        ),
        "record": spec["record"],
        "record_field": "/".join(spec["keys"]),
        "recorded_sha256": recorded,
        "returncode": done.returncode,
    }
    blob = out / f"{spec['member']}.blob"
    manifest_path = out / f"{spec['member']}.manifest.json"
    if done.returncode == 0 and blob.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry["blob_sha256"] = sha256_file(blob)
        entry["blob_bytes"] = blob.stat().st_size
        entry["tiles"] = manifest["native"]["tiles"]
        # The native backend makes no OpenVINO device query at all.
        entry["device_queried"] = manifest["environment"]["device_queried"]
    else:
        entry["error"] = (done.stderr or done.stdout)[-2000:]
    entry["equal"] = entry.get("blob_sha256") == recorded
    return entry


def run(args: argparse.Namespace) -> int:
    from npu_suite import manifest as suite

    if Path(NO_DRIVER).exists():
        print(f"{NO_DRIVER} must not exist: it hides the NPU", file=sys.stderr)
        return 2
    every = [m.name for m in suite.members(suite.load_manifest())]
    members = args.members.split(",") if args.members else every
    work: Path = args.work
    started = datetime.datetime.now(datetime.UTC)
    sha, dirty = git("rev-parse", "HEAD"), bool(
        git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!experiments")
    )
    cells = []
    for cell in plan(members):
        entry = run_cell(cell, work)
        cells.append(entry)
        print(
            f"{entry['member']} {entry['level']}: "
            f"{'unchanged' if entry['unchanged'] else 'DIFFERS'} "
            f"({entry.get('blob_sha256', 'no blob')[:12]}, {entry['seconds']} s)",
            flush=True,
        )
    native = []
    for spec in NATIVE:
        entry = run_native(spec, work)
        native.append(entry)
        print(
            f"native {entry['key']}: {'equal' if entry['equal'] else 'DIFFERS'} "
            f"({entry.get('blob_sha256', 'no blob')[:12]})",
            flush=True,
        )
    import openvino

    tools = REPO / "build" / "bin"
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "manifest": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": started.isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "os": platform.platform(),
            "openvino_version": openvino.__version__,
            "no_driver_path": NO_DRIVER,
            "tools": {
                name: sha256_file(tools / f"{name}.exe")
                for name in ("npu-opt", "npu-translate")
            },
        },
        "references": {
            "default_path_o0": P4,
            "default_path_levels": f"{P8_LEVELS}/<member>.json",
            "native": sorted({n["record"] for n in NATIVE}),
        },
        "default_path": cells,
        "not_offline": not_offline(members),
        "native": native,
    }
    document["summary"] = summarize(document)
    text = json.dumps(document, indent=2) + "\n"
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    s = document["summary"]
    print(
        f"wrote {args.out}: {s['cells_unchanged']} of {s['cells']} cells unchanged, "
        f"{s['comparisons_equal']} of {s['comparisons']} comparisons equal, "
        f"{s['native_equal']} of {s['native_blobs']} native blobs equal, "
        f"{s['not_checked_offline']} cells not checkable offline"
    )
    return 0 if s["all_unchanged"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="compile with the NPU hidden and compare")
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--members", help="comma separated (default: all 38)")
    r.add_argument("--out", type=Path, default=OUT)
    c = sub.add_parser("check", help="recompute the record's verdicts")
    c.add_argument("--record", type=Path, default=OUT)
    one = sub.add_parser("cell", help=argparse.SUPPRESS)
    one.add_argument("member")
    one.add_argument("level", choices=LEVELS)
    one.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "cell":
        return cell_main(args.member, args.level, args.out_dir)
    if args.command == "check":
        document = json.loads(args.record.read_text(encoding="utf-8"))
        problems = check(document)
        for problem in problems:
            print(problem, file=sys.stderr)
        if problems:
            return 1
        print(f"{args.record.name}: every verdict recomputes")
        return 0 if document["summary"]["all_unchanged"] else 1
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
