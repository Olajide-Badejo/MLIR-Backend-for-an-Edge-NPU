# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N0, Stage B: write the record of the self-built compiler.

Reads the N0 build directory (``C:\\dev\\n0``: the source checkouts, the
configure script, the step logs with their start and end stamps, and the
memory samples) and writes what was built, from which revisions, with which
flags and toolchain, how long each step took, and the disk and memory it
used. Nothing from Intel's sources is copied; revisions are named by
repository and commit.

Usage::

    python scripts/n0_build_record.py [--root C:/dev/n0] \\
        [--out experiments/n0/build.json]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
#: (step name, log stem, jobs) in build order; a missing stamp is skipped.
STEPS: tuple[tuple[str, str, int | None], ...] = (
    ("configure", "b-configure3", None),
    ("llvm_mlir_libraries_run_1_stopped_to_add_qspectre", "b-llvm-run1", 8),
    ("llvm_mlir_libraries", "b-llvm", 8),
    ("compiler_part_1_stopped_to_raise_jobs", "b-npu-part1", 4),
    ("compiler_part_2_stopped_by_the_commit_watchdog", "b-npu-part2", 8),
    ("compiler_part_3_stopped_by_the_commit_watchdog", "b-npu-part3", 6),
    ("compiler_part_4_stopped_by_the_commit_watchdog", "b-npu-part4", 4),
    ("compiler_part_5_stopped_by_the_commit_watchdog", "b-npu-part5", 3),
    ("compiler_part_6_one_job_to_find_the_heavy_unit", "b-npu-part6", 1),
    ("compiler_cost_model_data_one_at_a_time", "b-costdata", 1),
    (
        "compiler_part_7_stopped_by_the_commit_watchdog_in_the_final_link",
        "b-npu-part7",
        6,
    ),
    ("compiler_final_link_with_debug_fastlink", "b-npu", 1),
    ("tools_with_debug_fastlink", "b-tools", 4),
)
PRODUCTS = (
    "openvino_intel_npu_compiler.dll",
    "openvino_intel_npu_compiler_loader.dll",
    "openvino_intel_npu_vm_runtime.dll",
    "vpux-opt.exe",
    "vpux-translate.exe",
)
NOTES = (
    "ENABLE_QSPECTRE=ON adds nothing (its CMake condition compares with the "
    "variable MSVC, which is 1), so /Qspectre is in CMAKE_C_FLAGS and "
    "CMAKE_CXX_FLAGS; the first LLVM run lacked it and was redone.",
    "The four cost_model_data_*.cpp units embed the cost models as data; "
    "cost_model_data_6_1.cpp alone committed 9.2 GB, so they were built one at "
    "a time.",
    "A watchdog stopped Ninja whenever committed memory came within 2,500 MB "
    "of the commit limit (34,260 MB with a 2 GB page file; about 21 GB is "
    "committed by the rest of the laptop).",
    "The final links ran with the environment variable _LINK_=/DEBUG:FASTLINK: "
    "the full PDB merge of the compiler DLL passed a 14.5 GB working set and "
    "was stopped. The link keeps /OPT:REF /OPT:ICF; only the PDB differs "
    "(its type records stay in the object files).",
    "Intel built with MSVC 14.51.36231 and the OneCore toolchain; this build "
    "uses MSVC 14.44.35207 and the static CRT toolchain alone (ADR 0063).",
)
REPOSITORIES = {
    "npu_compiler": "https://github.com/openvinotoolkit/npu_compiler",
    "openvino": "https://github.com/openvinotoolkit/openvino",
}


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def stamp(path: Path) -> datetime.datetime | None:
    if not path.exists():
        return None
    return datetime.datetime.fromisoformat(
        path.read_text().strip().replace("Z", "+00:00")
    )


def exit_code(log: Path) -> int | None:
    if not log.exists():
        return None
    found = re.findall(r"^exit=(\d+)", log.read_text(errors="replace"), re.MULTILINE)
    return int(found[-1]) if found else None


def jobs_of(log: Path) -> int | None:
    found = (
        re.search(r"-j (\d+)", log.read_text(errors="replace"))
        if log.exists()
        else None
    )
    return int(found.group(1)) if found else None


def steps(logs: Path) -> list[dict[str, Any]]:
    out = []
    for name, stem, jobs in STEPS:
        start, end = stamp(logs / f"{stem}.start"), stamp(logs / f"{stem}.end")
        if start is None:
            continue
        log = logs / f"{stem}.log"
        if not log.exists():
            log = logs / f"{stem}-no-qspectre.log"
        record: dict[str, Any] = {
            "step": name,
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat() if end else None,
            "seconds": round((end - start).total_seconds()) if end else None,
            "jobs": jobs or jobs_of(log),
            "exit": exit_code(log),
        }
        lines = log.read_text(errors="replace").splitlines() if log.exists() else []
        progress = [ln for ln in lines if re.match(r"^\[\d+/\d+\]", ln)]
        record["ninja_edges_run"] = len(progress)
        out.append(record)
    return out


def memory(path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open()))

    def peak(key: str) -> float:
        return max(float(r[key]) for r in rows if r[key] not in ("", None))

    sizes = [float(r["build_dir_gb"]) for r in rows if r["build_dir_gb"]]
    return {
        "samples": len(rows),
        "interval_s": 20,
        "first_utc": rows[0]["utc"] + "+00:00",
        "last_utc": rows[-1]["utc"] + "+00:00",
        "commit_limit_mb": peak("commit_limit_mb"),
        "peak_committed_mb": peak("committed_mb"),
        "committed_before_build_mb": float(rows[0]["committed_mb"]),
        "min_available_mb": min(float(r["avail_mb"]) for r in rows),
        "peak_cl_processes": peak("cl_count"),
        "peak_cl_working_set_sum_mb": peak("cl_ws_mb"),
        "peak_cl_working_set_one_mb": peak("cl_max_ws_mb"),
        "peak_link_working_set_mb": peak("link_ws_mb"),
        "peak_build_dir_gb_sampled": max(sizes) if sizes else None,
    }


def watchdog(logs: Path) -> dict[str, Any]:
    """The commit watchdog samples every 5 s; the 20 s samples miss spikes."""
    peak = logs / "watchdog-peak.txt"
    stops = logs / "watchdog.log"
    out: dict[str, Any] = {"interval_s": 5, "stop_margin_mb": 2500}
    if peak.exists():
        when, committed, limit = peak.read_text().strip().split(",")
        out["peak_committed_mb"] = int(committed)
        out["peak_at_utc"] = when + "+00:00"
        out["commit_limit_mb"] = int(limit)
    out["stops"] = stops.read_text().strip().splitlines() if stops.exists() else []
    return out


def tree_gb(root: Path) -> float:
    total = 0
    for base, _, files in os.walk(root):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return round(total / 2**30, 2)


def version_info(path: Path) -> dict[str, str]:
    """The VS_VERSION_INFO strings of a PE file (Windows)."""
    if sys.platform != "win32":  # Windows only; also tells mypy so on Linux
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return {}
    buffer = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(path), 0, size, buffer):
        return {}
    pointer = ctypes.c_void_p()
    length = wintypes.UINT()
    version.VerQueryValueW(
        buffer,
        "\\VarFileInfo\\Translation",
        ctypes.byref(pointer),
        ctypes.byref(length),
    )
    if not length.value:
        return {}
    lang, page = ctypes.cast(pointer, ctypes.POINTER(wintypes.WORD * 2)).contents
    out = {}
    for key in ("ProductVersion", "FileVersion", "CompanyName", "FileDescription"):
        query = f"\\StringFileInfo\\{lang:04x}{page:04x}\\{key}"
        if version.VerQueryValueW(
            buffer, query, ctypes.byref(pointer), ctypes.byref(length)
        ):
            out[key] = ctypes.wstring_at(pointer, length.value).rstrip("\0")
    return out


def compiler_hash(data: bytes) -> str:
    marker = data.find(b"add_compiler_hash.cpp")
    window = data[max(0, marker - 4096) : marker] if marker >= 0 else b""
    found = re.findall(rb"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", window)
    return found[-1].decode() if found else ""


def products(bin_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in PRODUCTS:
        path = bin_dir / name
        if not path.exists():
            out[name] = None
            continue
        data = path.read_bytes()
        record: dict[str, Any] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "version_info": version_info(path),
        }
        if name == "openvino_intel_npu_compiler.dll":
            record["compiler_hash"] = compiler_hash(data)
        pdb = path.with_suffix(".pdb")
        record["pdb_bytes"] = pdb.stat().st_size if pdb.exists() else None
        out[name] = record
    return out


def configure_arguments(script: Path) -> tuple[dict[str, str], list[str]]:
    env: dict[str, str] = {}
    args: list[str] = []
    for line in script.read_text().splitlines():
        line = line.strip()
        if line.lower().startswith("set ") and "=" in line:
            key, value = line[4:].split("=", 1)
            env[key.strip()] = value.strip()
        elif line.startswith("cmake -G"):
            args += line.removeprefix("cmake ").rstrip("^ ").split(" ")
        elif line.startswith("-D"):
            args.append(line.split(" ||")[0].rstrip("^ ").strip())
    return env, args


def toolchain(log: Path) -> dict[str, str]:
    text = log.read_text(errors="replace")
    found = {
        "cl": re.search(r"Compiler Version (\S+) for x64", text),
        "cmake": re.search(r"cmake version (\S+)", text),
        "ninja": re.search(r"^(\d+\.\d+\.\d+)\s*$", text, re.MULTILINE),
        "windows_sdk": re.search(r"Use (\S+) Windows SDK version", text),
        "openvino_version": re.search(r"OpenVINO version is (.+)$", text, re.MULTILINE),
        "tbb": re.search(r"TBB \((\S+)\) is found", text),
    }
    out = {key: m.group(1).strip() for key, m in found.items() if m}
    out["msvc_toolset"] = "14.44.35207 (Visual Studio 2022 Build Tools)"
    return out


def sources(src: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, url in REPOSITORIES.items():
        root = src / name
        initialized = {}
        for line in git(root, "submodule", "status").splitlines():
            if line.startswith("-"):
                continue
            sha, path = line.strip().lstrip("+U ").split()[:2]
            initialized[path] = sha
        out[name] = {
            "repository": url,
            "commit": git(root, "rev-parse", "HEAD"),
            "core_autocrlf": git(root, "config", "--get", "core.autocrlf"),
            "submodules_checked_out": initialized,
        }
    npu = src / "npu_compiler"
    out["npu_compiler"]["lfs_fetchinclude"] = git(
        npu, "config", "--get", "lfs.fetchinclude"
    )
    pins = {}
    for line in git(npu, "ls-tree", "HEAD", "thirdparty/").splitlines():
        meta, path = line.split("\t", 1)
        if meta.split()[1] == "commit":
            pins[path] = meta.split()[2]
    out["npu_compiler"]["submodule_pins"] = pins
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("C:/dev/n0"))
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "n0" / "build.json"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    logs = root / "logs"
    env, arguments = configure_arguments(root / "scripts" / "configure.cmd")
    document = {
        "schema": "n0-build/1",
        "manifest": {
            "git_sha": git(REPO, "rev-parse", "HEAD"),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "os": platform.platform(),
            "logical_processors": os.cpu_count(),
            "root": str(root),
        },
        "sources": sources(root / "src"),
        "toolchain": toolchain(logs / "b-configure3.log"),
        "configure": {
            "environment": env,
            "arguments": arguments,
            "targets_built": [
                p.removesuffix(".exe").removesuffix(".dll") for p in PRODUCTS
            ],
        },
        "steps": steps(logs),
        "memory": memory(logs / "mem.csv"),
        "commit_watchdog": watchdog(logs),
        "disk_gb": {
            "build": tree_gb(root / "build"),
            "sources": tree_gb(root / "src"),
            "downloads": tree_gb(root / "downloads"),
        },
        "products": products(root / "src" / "openvino" / "bin" / "intel64" / "Release"),
        "notes": list(NOTES),
        "patches": sorted(
            p.name for p in (REPO / "experiments" / "n0" / "patches").glob("*")
        ),
    }
    text = json.dumps(document, indent=2) + "\n"
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
