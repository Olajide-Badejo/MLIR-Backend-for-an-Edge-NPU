# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N0, Stage C: compile one IR with the installed and the self-built compiler.

The installed PLUGIN compiler is ``openvino_intel_npu_compiler.dll`` in the
openvino wheel. The plugin loads ``openvino_intel_npu_compiler_loader.dll``
from the directory of ``openvino.dll``, and the loader loads the compiler from
its own directory. So a copy of the installed ``openvino`` package, put first
on ``PYTHONPATH``, with only the compiler DLL replaced, runs the self-built
compiler under the installed plugin and nothing else changed. The installed
package is never touched.

The same IR (from npu-compile at ``-O0``, offline) is compiled with the same
configuration (the pins, ``NPU_PLATFORM=5010``) in four fresh processes:

``installed``
    the installed package, as npu-compile runs it;
``installed_hidden``
    the installed package with the NPU hidden from the process;
``control``
    the copy with the installed compiler DLL, the NPU hidden;
``selfbuilt``
    the copy with the self-built compiler DLL, the NPU hidden.

The NPU is hidden by pointing the Level Zero loader at a driver path that
does not exist (``ZE_ENABLE_ALT_DRIVERS``, the loader's own development
switch), so the plugin finds no driver and no blob these processes write
reaches it. Each process records the modules it loaded: which compiler DLL
(path and sha256) and that no driver library was loaded.

Every blob is compared with npu-compile's blob byte for byte, and the
differing bytes are mapped to the ELF regions and sections they fall in.
Nothing here runs on the NPU: the brief allows a self-built blob on the
device only when it is byte identical to the installed compiler's, and the
result records whether it is.

Usage (from the repository root, with the project venv)::

    python scripts/n0_reproduce.py --ir-dir C:/dev/n0/work/ir \\
        --name mb_conv_c64_h56_k3_f16 \\
        --selfbuilt-dll C:/dev/n0/src/openvino/bin/intel64/Release/\\
openvino_intel_npu_compiler.dll \\
        --work-dir C:/dev/n0/work/reproduce --copies C:/dev/n0/ovcopy \\
        [--out experiments/n0/reproduce.json]

N1 (Stage B) runs the same four arms for several members with ``--names``
instead of ``--name``, and writes one document with a record per member
(schema ``n1-reproduce/1``, default ``experiments/n1/reproduce.json``,
prediction ``n1-blob-agreement``)::

    python scripts/n0_reproduce.py --ir-dir C:/dev/n0/work/n1/ir \\
        --names mb_conv_c64_h56_k3_f16 mb_conv_c24_h56_k1_f16 ... \\
        --selfbuilt-dll ... --work-dir C:/dev/n0/work/n1/reproduce \\
        --copies C:/dev/n0/ovcopy

Blobs stay in the work directory; none is committed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PREDICTION_ID = "n0-blob-reproduction"
N1_PREDICTION_ID = "n1-blob-agreement"
COMPILER = "openvino_intel_npu_compiler.dll"
LOADER = "openvino_intel_npu_compiler_loader.dll"
PLUGIN = "openvino_intel_npu_plugin.dll"
NO_DRIVER = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
CHILD_TIMEOUT_S = 900
HASH_SECTION = "info.compiler.hash"
#: (name, which package, NPU hidden)
ARMS: tuple[tuple[str, str, bool], ...] = (
    ("installed", "installed", False),
    ("installed_hidden", "installed", True),
    ("control", "control", True),
    ("selfbuilt", "selfbuilt", True),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def scrub(text: str) -> str:
    """Keep the user profile out of anything written to the repository."""
    home = str(Path.home())
    return text.replace(home, "%USERPROFILE%").replace(
        home.replace("\\", "/"), "%USERPROFILE%"
    )


# =============================================================================
# The child: one compile in a fresh process.
# =============================================================================


def loaded_modules() -> list[str]:
    """The full paths of every module loaded in this process (Windows)."""
    if sys.platform != "win32":  # Windows only; also tells mypy so on Linux
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    enum = kernel32.K32EnumProcessModules
    enum.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    enum.restype = wintypes.BOOL
    name = kernel32.K32GetModuleFileNameExW
    name.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    name.restype = wintypes.DWORD
    process = kernel32.GetCurrentProcess()
    handles = (wintypes.HMODULE * 8192)()
    needed = wintypes.DWORD()
    if not enum(process, handles, ctypes.sizeof(handles), ctypes.byref(needed)):
        raise OSError(ctypes.get_last_error(), "K32EnumProcessModules failed")
    count = min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(handles))
    buffer = ctypes.create_unicode_buffer(32768)
    paths = []
    for handle in handles[:count]:
        if name(process, handle, buffer, len(buffer)):
            paths.append(buffer.value)
    return paths


def module_record(paths: list[str], basename: str) -> dict[str, Any] | None:
    found = [p for p in paths if Path(p).name.lower() == basename.lower()]
    if not found:
        return None
    return {
        "path": scrub(found[0]),
        "sha256": sha256_file(Path(found[0])),
        "copies_loaded": len(found),
    }


def child(args: argparse.Namespace) -> int:
    import openvino as ov

    sys.path.insert(0, str(REPO / "python"))
    from npu_compile import pins, pipeline

    core = ov.Core()
    blob = pipeline.compile_blob(
        core, Path(args.xml), offline=True, repeats=args.repeats
    )
    Path(args.blob_out).write_bytes(blob.data)
    environment = pipeline.environment(core, pins.COMPILER_TYPE)
    paths = loaded_modules()
    driver_store = sorted(
        {
            Path(p).name
            for p in paths
            if "\\driverstore\\" in p.lower().replace("/", "\\")
        }
    )
    npu_driver = [n for n in driver_store if "npu" in n.lower()]
    level_zero = sorted(
        scrub(p)
        for p in paths
        if Path(p).name.lower().startswith(("ze_", "level_zero"))
    )
    record = {
        "openvino_package": scrub(str(Path(ov.__file__).parent)),
        "openvino_version": ov.__version__,
        "ze_enable_alt_drivers": os.environ.get("ZE_ENABLE_ALT_DRIVERS"),
        "config": blob.config,
        "blob_sha256": blob.sha256,
        "blob_bytes": len(blob.data),
        "deterministic": blob.deterministic,
        "repeat_hashes": blob.repeat_hashes,
        "cold_ms": blob.cold_ms,
        "warm_ms": blob.warm_ms,
        "environment": environment,
        "modules": {
            "openvino": module_record(paths, "openvino.dll"),
            "npu_plugin": module_record(paths, PLUGIN),
            "compiler_loader": module_record(paths, LOADER),
            "compiler": module_record(paths, COMPILER),
            "level_zero": level_zero,
            "driver_store": driver_store,
            "npu_driver": npu_driver,
            "count": len(paths),
        },
    }
    print("N0-CHILD-RESULT " + json.dumps(record))
    return 0


# =============================================================================
# The parent: copies, children, comparison.
# =============================================================================


def installed_package() -> Path:
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            "import openvino, os; print(os.path.dirname(openvino.__file__))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(found.stdout.strip())


def tree_digest(root: Path, skip: set[str]) -> dict[str, str]:
    return {
        str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.name not in skip
    }


def prepare_copy(
    source: Path, copies: Path, name: str, dll: Path | None
) -> dict[str, Any]:
    root = copies / name
    if root.exists():
        shutil.rmtree(root)
    target = root / "openvino"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    if dll is not None:
        shutil.copy2(dll, target / "libs" / COMPILER)
    same = tree_digest(source, {COMPILER}) == tree_digest(target, {COMPILER})
    return {
        "root": str(root),
        "identical_to_installed_except_compiler": same,
        "compiler_sha256": sha256_file(target / "libs" / COMPILER),
    }


def run_child(
    xml: Path, blob_out: Path, pythonpath: Path | None, hidden: bool
) -> dict[str, Any]:
    env = dict(os.environ)
    env.pop("ZE_ENABLE_ALT_DRIVERS", None)
    paths = [str(REPO / "python")]
    if pythonpath is not None:
        paths.insert(0, str(pythonpath))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if hidden:
        env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    command = [sys.executable, str(Path(__file__).resolve()), "child"]
    command += ["--xml", str(xml), "--blob-out", str(blob_out)]
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {CHILD_TIMEOUT_S} s"}
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("N0-CHILD-RESULT ")]
    if done.returncode != 0 or not lines:
        tail = scrub((done.stderr or done.stdout)[-2000:])
        return {"ok": False, "returncode": done.returncode, "error": tail}
    record: dict[str, Any] = json.loads(lines[-1].split(" ", 1)[1])
    record["ok"] = True
    return record


def elf_regions(
    data: bytes, sections: list[dict[str, Any]]
) -> list[tuple[int, int, str]]:
    """``(start, end, name)`` for every part of the blob the ELF describes."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    regions = [
        (0, 64, "elf.header"),
        (shoff, shoff + shentsize * shnum, "elf.section_headers"),
    ]
    for s in sections:
        if s["in_file"] and s["size"]:
            regions.append((s["offset"], s["offset"] + s["size"], s["name"]))
    return sorted(regions)


def region_of(offset: int, regions: list[tuple[int, int, str]], elf_end: int) -> str:
    for start, end, name in regions:
        if start <= offset < end:
            return name
    return "after.elf (plugin metadata)" if offset >= elf_end else "padding"


def objdump(tool: Path, blob: Path) -> dict[str, Any]:
    done = subprocess.run(
        [str(tool), str(blob), "--json"], capture_output=True, text=True, check=True
    )
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def section_bytes(data: bytes, section: dict[str, Any]) -> bytes:
    if not section["in_file"]:
        return b""
    return data[section["offset"] : section["offset"] + section["size"]]


def compiler_hash(data: bytes, sections: list[dict[str, Any]]) -> str:
    for s in sections:
        if s["name"] == HASH_SECTION:
            # A 32 byte header (offset, length, count) and then the text.
            raw = section_bytes(data, s)
            found = re.search(rb"[0-9a-f]{40}", raw)
            return found.group(0).decode() if found else raw.hex()
    return ""


def compare(
    reference: bytes, other: bytes, ref_dump: dict[str, Any], other_dump: dict[str, Any]
) -> dict[str, Any]:
    ref_sections = ref_dump["inventory"]["sections"]
    other_sections = other_dump["inventory"]["sections"]
    result: dict[str, Any] = {
        "identical": reference == other,
        "size_equal": len(reference) == len(other),
        "bytes": [len(reference), len(other)],
        "sha256": [sha256_bytes(reference), sha256_bytes(other)],
        "compiler_hash": [
            compiler_hash(reference, ref_sections),
            compiler_hash(other, other_sections),
        ],
    }
    elf_end = max(
        [s["offset"] + s["size"] for s in ref_sections if s["in_file"]]
        + [end for _, end, _ in elf_regions(reference, ref_sections)]
    )
    if result["size_equal"]:
        regions = elf_regions(reference, ref_sections)
        offsets = [
            i for i, (a, b) in enumerate(zip(reference, other, strict=True)) if a != b
        ]
        by_region: dict[str, int] = {}
        for offset in offsets:
            name = region_of(offset, regions, elf_end)
            by_region[name] = by_region.get(name, 0) + 1
        ranges: list[list[int]] = []
        for offset in offsets:
            if ranges and ranges[-1][1] == offset:
                ranges[-1][1] = offset + 1
            else:
                ranges.append([offset, offset + 1])
        result["differing_bytes"] = len(offsets)
        result["differing_ranges"] = ranges[:64]
        result["differing_bytes_by_region"] = by_region
    else:
        result["differing_bytes"] = None
    table: list[dict[str, Any]] = []
    for index in range(max(len(ref_sections), len(other_sections))):
        a = ref_sections[index] if index < len(ref_sections) else None
        b = other_sections[index] if index < len(other_sections) else None
        if a is None or b is None:
            table.append(
                {"index": index, "only_in": "reference" if b is None else "other"}
            )
            continue
        why = [
            key
            for key in ("name", "type", "kind", "size", "offset", "flags", "in_file")
            if a[key] != b[key]
        ]
        if section_bytes(reference, a) != section_bytes(other, b):
            why.append("content")
        if why:
            table.append({"index": index, "name": a["name"], "differs_in": why})
    result["sections"] = [len(ref_sections), len(other_sections)]
    result["differing_sections"] = table
    return result


def verdict(comparison: dict[str, Any]) -> dict[str, Any]:
    control = comparison["control_vs_installed"]
    selfbuilt = comparison["selfbuilt_vs_installed"]
    checks = {
        "control_identical": bool(control and control["identical"]),
        "selfbuilt_compiled": selfbuilt is not None,
        "size_equal": bool(selfbuilt and selfbuilt["size_equal"]),
        "differing_bytes_1_to_40": bool(
            selfbuilt
            and selfbuilt["differing_bytes"] is not None
            and 1 <= selfbuilt["differing_bytes"] <= 40
        ),
        "only_in_compiler_hash": bool(
            selfbuilt
            and selfbuilt.get("differing_bytes_by_region")
            and set(selfbuilt["differing_bytes_by_region"]) == {HASH_SECTION}
            and all(
                row.get("name") == HASH_SECTION
                for row in selfbuilt["differing_sections"]
            )
        ),
    }
    return {"checks": checks, "confirmed": all(checks.values())}


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def check_hidden_path() -> None:
    if Path(NO_DRIVER).exists():
        raise SystemExit(
            f"{NO_DRIVER} must not exist: it is the path that hides the NPU"
        )


def run_member(
    args: argparse.Namespace, member: str, work: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The four arms for one member: ``(arms, comparison, ref_dump, manifest)``.

    The reference is npu-compile's blob in ``--ir-dir``; every arm's blob is
    compared with it byte for byte and section by section.
    """
    ir_dir: Path = args.ir_dir
    xml = ir_dir / f"{member}.xml"
    reference_blob = ir_dir / f"{member}.blob"
    npu_manifest: dict[str, Any] = json.loads(
        (ir_dir / f"{member}.manifest.json").read_text("utf-8")
    )
    reference = reference_blob.read_bytes()
    ref_dump = objdump(args.objdump, reference_blob)
    arms: dict[str, Any] = {}
    comparison: dict[str, Any] = {}
    for name, package, hidden in ARMS:
        blob_out = work / f"{member}.{name}.blob"
        blob_out.unlink(missing_ok=True)
        pythonpath = None if package == "installed" else args.copies / package
        record = run_child(xml, blob_out, pythonpath, hidden)
        arms[name] = record
        print(
            f"{member} {name}: {'ok' if record['ok'] else 'FAILED'} "
            f"{record.get('blob_sha256', '')}"
        )
        if record["ok"]:
            other = blob_out.read_bytes()
            comparison[f"{name}_vs_installed"] = compare(
                reference, other, ref_dump, objdump(args.objdump, blob_out)
            )
        else:
            comparison[f"{name}_vs_installed"] = None
    return arms, comparison, ref_dump, npu_manifest


def npu_compile_record(npu_manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "git_sha": npu_manifest["git_sha"],
        "pipeline": npu_manifest["pipeline"],
        "model": npu_manifest["model"],
        "ir": npu_manifest["ir"],
        "blob": npu_manifest["blob"],
        "environment": npu_manifest["environment"],
    }


def isolation(arms: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "npu_hidden": hidden,
            "npu_driver_loaded": (
                bool(arms[name]["modules"]["npu_driver"]) if arms[name]["ok"] else None
            ),
        }
        for name, _, hidden in ARMS
    }


def write_document(document: dict[str, Any], out: Path) -> None:
    text = json.dumps(document, indent=2, sort_keys=False) + "\n"
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")


def parent(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO / "python"))
    from npu_bench import predictions
    from npu_compile import pins

    work: Path = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    check_hidden_path()

    source = installed_package()
    copies = {
        "control": prepare_copy(source, args.copies, "control", None),
        "selfbuilt": prepare_copy(source, args.copies, "selfbuilt", args.selfbuilt_dll),
    }
    installed_dll = sha256_file(source / "libs" / COMPILER)
    selfbuilt_dll = sha256_file(args.selfbuilt_dll)

    arms, comparison, ref_dump, npu_manifest = run_member(args, args.name, work)

    identical = bool(
        comparison["selfbuilt_vs_installed"]
        and comparison["selfbuilt_vs_installed"]["identical"]
    )
    landed = predictions.landing_sha(PREDICTION_ID)
    document = {
        "schema": "n0-reproduce/1",
        "prediction_id": PREDICTION_ID,
        "prediction_sha": landed,
        "member": args.name,
        "manifest": {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "os": platform.platform(),
            "config": pins.compile_config(offline=True),
            "npu_compile": npu_compile_record(npu_manifest),
            "installed_compiler_sha256": installed_dll,
            "selfbuilt_compiler_sha256": selfbuilt_dll,
            "build_record_sha256": (
                sha256_file(REPO / "experiments" / "n0" / "build.json")
                if (REPO / "experiments" / "n0" / "build.json").exists()
                else None
            ),
            "objdump": ref_dump.get("tool"),
            "no_driver_path": NO_DRIVER,
        },
        "copies": copies,
        "arms": arms,
        "comparison": comparison,
        "prediction": verdict(comparison),
        "device_isolation": isolation(arms),
        "device_run": {
            "allowed": identical,
            "ran": False,
            "reason": (
                "the self-built blob is byte identical to the installed compiler's"
                if identical
                else "the self-built blob is not byte identical to the installed "
                "compiler's, so the brief forbids running it on the NPU"
            ),
        },
    }
    write_document(document, args.out)
    print(
        f"wrote {args.out}; prediction confirmed: {document['prediction']['confirmed']}"
    )
    return 0


def parent_many(args: argparse.Namespace) -> int:
    """N1, Stage B: the four arms for each of ``--names``, one document."""
    sys.path.insert(0, str(REPO / "python"))
    from npu_bench import predictions
    from npu_compile import pins

    work: Path = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    check_hidden_path()
    source = installed_package()
    copies = {
        "control": prepare_copy(source, args.copies, "control", None),
        "selfbuilt": prepare_copy(source, args.copies, "selfbuilt", args.selfbuilt_dll),
    }
    members: dict[str, Any] = {}
    objdump_tool: Any = None
    for member in args.names:
        arms, comparison, ref_dump, npu_manifest = run_member(args, member, work)
        objdump_tool = ref_dump.get("tool")
        checks = verdict(comparison)
        selfbuilt = comparison["selfbuilt_vs_installed"]
        members[member] = {
            "npu_compile": npu_compile_record(npu_manifest),
            "installed_blob_sha256": (
                selfbuilt["sha256"][0] if selfbuilt else npu_manifest["blob"]["sha256"]
            ),
            "selfbuilt_blob_sha256": selfbuilt["sha256"][1] if selfbuilt else None,
            "arms": arms,
            "comparison": comparison,
            "verdict": {"checks": checks["checks"], "agrees": checks["confirmed"]},
            "device_isolation": isolation(arms),
        }
    agreeing = [m for m, rec in members.items() if rec["verdict"]["agrees"]]
    document = {
        "schema": "n1-reproduce/1",
        "prediction_id": N1_PREDICTION_ID,
        "prediction_sha": predictions.landing_sha(N1_PREDICTION_ID),
        "manifest": {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "os": platform.platform(),
            "config": pins.compile_config(offline=True),
            "installed_compiler_sha256": sha256_file(source / "libs" / COMPILER),
            "selfbuilt_compiler_sha256": sha256_file(args.selfbuilt_dll),
            "build_record_sha256": (
                sha256_file(REPO / "experiments" / "n0" / "build.json")
                if (REPO / "experiments" / "n0" / "build.json").exists()
                else None
            ),
            "objdump": objdump_tool,
            "no_driver_path": NO_DRIVER,
        },
        "copies": copies,
        "members": members,
        "summary": {
            "members": list(members),
            "agreeing": agreeing,
            "agreeing_count": len(agreeing),
            "differing": [m for m in members if m not in agreeing],
        },
        "device_run": {
            "ran": False,
            "reason": "N1 compiles only; nothing runs on the NPU",
        },
    }
    write_document(document, args.out)
    print(
        f"wrote {args.out}; {len(agreeing)} of {len(members)} members agree apart "
        f"from {HASH_SECTION}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode")
    one = sub.add_parser("child", help="one compile in this process (internal)")
    one.add_argument("--xml", required=True)
    one.add_argument("--blob-out", required=True)
    one.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--ir-dir", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--names", nargs="+", help="N1: several members, one document")
    parser.add_argument("--selfbuilt-dll", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--copies", type=Path)
    parser.add_argument(
        "--objdump", type=Path, default=REPO / "build" / "bin" / "npu-objdump.exe"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "child":
        return child(args)
    if args.name and args.names:
        parser.error("give --name or --names, not both")
    if args.out is None:
        phase = "n1" if args.names else "n0"
        args.out = REPO / "experiments" / phase / "reproduce.json"
    missing = [
        flag
        for flag, value in (
            ("--ir-dir", args.ir_dir),
            ("--name or --names", args.name or args.names),
            ("--selfbuilt-dll", args.selfbuilt_dll),
            ("--work-dir", args.work_dir),
            ("--copies", args.copies),
        )
        if value is None
    ]
    if missing:
        parser.error(f"missing {', '.join(missing)}")
    return parent_many(args) if args.names else parent(args)


if __name__ == "__main__":
    sys.exit(main())
