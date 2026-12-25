# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N0: establish which public sources the installed PLUGIN compiler was built from.

The installed compiler, ``openvino_intel_npu_compiler.dll`` in the openvino
wheel, is Intel's build of ``openvinotoolkit/npu_compiler``. Intel publishes
the same DLL with its PDB in the package that OpenVINO's own build downloads
(``src/plugins/intel_npu/cmake/download_compiler_libs.cmake`` pins its name,
commit and sha256). A PDB records the SHA-256 of every source file that went
into the DLL (``/ZH:SHA_256``), so each public source tree can be checked file
by file against what Intel compiled. This script does that and writes the
evidence ADR 0063 rests on.

For each source root (npu_compiler, its LLVM fork, its ELF library, its cost
model, OpenVINO) it counts the files the PDB records and how many are byte
identical in the given checkout, either with CRLF or LF line ends. For the
npu_compiler files that differ it tries two cosmetic explanations (another
copyright year range, one more blank line) and then compares the PDB's line
tables with the public file: a line the PDB maps code to that is blank or a
comment in the public file means the code itself differs.

It also records that the package DLL and the installed DLL are the same image
apart from their Authenticode signatures, that the PDB is the one the DLL
names, and which public data files (SHAVE kernels, cost models, strategy
caches) are embedded in the DLL byte for byte.

Usage::

    python scripts/n0_pin_evidence.py --package-dir DIR --installed-dll DLL \\
        --npu-compiler DIR --openvino DIR --pdbutil llvm-pdbutil.exe \\
        [--out experiments/n0/pin-evidence.json]

``--package-dir`` is the extracted ``npu_compiler_vcl_windows_2026-8_5_0-
a6ffbea.zip``. No Intel source, binary or PDB content beyond file names,
hashes and counts is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

JENKINS = "C:\\jenkins\\workspace\\default-ws\\"
NPU_ROOT = JENKINS + "NPU-Compiler\\"
OV_ROOT = JENKINS + "OpenVINO\\"
SUBMODULES = ("llvm-project", "elf", "vpucostmodel")
FILE_LINE = re.compile(r"^- \(SHA-256: ([0-9A-F]+)\) (.*)$")
LINES_HEADER = re.compile(r"^(\S.*) \((?:SHA-256|None): ?[0-9A-F]*\)$")
LINE_ENTRY = re.compile(r"(\d+) [0-9A-F]{8}")
MODULE_LINE = re.compile(r"^\s*Mod (\d+) \| `(.*)`")
COPYRIGHT = re.compile(rb"Copyright \(C\) (\d{4})(-\d{4})?")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def variants(data: bytes) -> set[str]:
    """SHA-256 of the bytes with LF and with CRLF line ends."""
    lf = data.replace(b"\r\n", b"\n")
    return {sha256(data), sha256(lf), sha256(lf.replace(b"\n", b"\r\n"))}


@dataclass
class Pdb:
    """What llvm-pdbutil reports about one PDB."""

    util: str
    path: Path
    files: dict[str, str] = field(default_factory=dict)
    module_files: dict[str, list[int]] = field(default_factory=dict)
    modules: dict[int, str] = field(default_factory=dict)

    def run(self, *args: str) -> str:
        done = subprocess.run(
            [self.util, "dump", *args, str(self.path)],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        )
        return done.stdout

    def load(self) -> None:
        current: int | None = None
        for line in self.run("--files").splitlines():
            module = re.match(r"^Mod (\d+) \|", line)
            if module:
                current = int(module.group(1))
                continue
            match = FILE_LINE.match(line)
            if match is None:
                continue
            digest, name = match.group(1).lower(), match.group(2)
            self.files[name] = digest
            if current is not None:
                self.module_files.setdefault(name.lower(), []).append(current)
        for line in self.run("--modules").splitlines():
            match = MODULE_LINE.match(line)
            if match:
                self.modules[int(match.group(1))] = match.group(2).lower()

    def guid(self) -> str:
        found = re.search(r"GUID: (\{[0-9A-F-]+\})", self.run("-summary"))
        return found.group(1) if found else ""

    def lines_for(self, source: str) -> set[int]:
        """Every line number the line tables map code to in SOURCE."""
        base = source.lower().rsplit("\\", 1)[-1]
        if base.endswith(".cpp"):
            picked = [i for i, n in self.modules.items() if n.endswith(f"\\{base}.obj")]
        else:
            picked = self.module_files.get(source.lower(), [])[:40]
        lines: set[int] = set()
        for index in picked:
            current = ""
            for raw in self.run("-l", f"--modi={index}").splitlines():
                header = LINES_HEADER.match(raw.strip())
                if header and not raw.startswith("  "):
                    current = header.group(1).lower()
                elif current == source.lower() and re.match(
                    r"^\s+\d+ [0-9A-F]{8}", raw
                ):
                    lines.update(
                        int(n) for n in LINE_ENTRY.findall(raw) if int(n) < 0xF00000
                    )
        return lines


def recorded(
    pdb: Pdb, prefix: str, exclude: Iterable[str] = (), only: Iterable[str] = ()
) -> dict[str, str]:
    """The PDB's files under PREFIX, as paths relative to it."""
    low = prefix.lower()
    skip = tuple(e.lower() for e in exclude)
    keep = tuple(o.lower() for o in only)
    out: dict[str, str] = {}
    for name, digest in pdb.files.items():
        if not name.lower().startswith(low):
            continue
        rel = name[len(low) :].lstrip("\\")
        if skip and rel.lower().startswith(skip):
            continue
        if keep and not rel.lower().startswith(keep):
            continue
        out[rel] = digest
    return out


def cosmetic(data: bytes, digest: str) -> str | None:
    """Name a copyright year or blank line change that explains DIGEST."""
    lines = data.replace(b"\r\n", b"\n").split(b"\n")
    for number, line in enumerate(lines[:6]):
        match = COPYRIGHT.search(line)
        if match is None:
            continue
        for first in range(2017, 2027):
            for last in [None, *range(2018, 2028)]:
                years = b"%d" % first + (b"-%d" % last if last else b"")
                fixed = (
                    line[: match.start()]
                    + b"Copyright (C) "
                    + years
                    + line[match.end() :]
                )
                if digest in variants(
                    b"\n".join([*lines[:number], fixed, *lines[number + 1 :]])
                ):
                    return f"copyright years {years.decode()}"
    for number in range(len(lines)):
        if digest in variants(b"\n".join([*lines[:number], b"", *lines[number:]])):
            return f"one more blank line before line {number + 1}"
    return None


def structural(pdb: Pdb, source: str, data: bytes) -> dict[str, int]:
    """Lines the PDB maps code to that are blank or comments in DATA."""
    text = data.replace(b"\r\n", b"\n").decode("utf-8", "replace").split("\n")
    lines = pdb.lines_for(source)
    suspicious = 0
    for number in lines:
        if number > len(text):
            suspicious += 1
            continue
        stripped = text[number - 1].strip()
        if not stripped or stripped.startswith(("//", "/*", "*", "#include")):
            suspicious += 1
    return {"lines_with_code": len(lines), "lines_not_code_in_public_file": suspicious}


def compare(
    pdb: Pdb,
    prefix: str,
    root: Path,
    exclude: Iterable[str] = (),
    classify: bool = False,
    only: Iterable[str] = (),
) -> dict[str, object]:
    files = recorded(pdb, prefix, exclude, only)
    identical = 0
    differing: list[dict[str, object]] = []
    missing: list[str] = []
    for rel, digest in sorted(files.items()):
        path = root / rel.replace("\\", "/")
        if not path.is_file():
            missing.append(rel.replace("\\", "/"))
            continue
        data = path.read_bytes()
        if digest in variants(data):
            identical += 1
            continue
        entry: dict[str, object] = {"path": rel.replace("\\", "/")}
        if classify:
            why = cosmetic(data, digest)
            if why is not None:
                entry["class"] = "cosmetic"
                entry["explanation"] = why
            else:
                entry.update(structural(pdb, prefix + "\\" + rel, data))
                entry["class"] = (
                    "code"
                    if entry["lines_not_code_in_public_file"]
                    else "same line structure"
                )
        differing.append(entry)
    return {
        "recorded": len(files),
        "identical": identical,
        "differing": differing,
        "missing": missing,
    }


def head(root: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def pe_image(path: Path) -> tuple[str, int]:
    """SHA-256 of a PE file without its certificate table and checksum."""
    data = bytearray(path.read_bytes())
    header = struct.unpack_from("<I", data, 0x3C)[0]
    optional = header + 24
    magic = struct.unpack_from("<H", data, optional)[0]
    directories = optional + (112 if magic == 0x20B else 96)
    offset, size = struct.unpack_from("<II", data, directories + 32)
    data[optional + 64 : optional + 68] = b"\0" * 4
    data[directories + 32 : directories + 40] = b"\0" * 8
    body = bytes(data[:offset]) if offset else bytes(data)
    return sha256(body), size


def product_version(dll: Path) -> str:
    text = dll.read_bytes().decode("utf-16le", "replace")
    found = re.search(r"\d{4}\.\d+\.\d+-\d+-[0-9a-f]{11}-[0-9a-f]{11}", text)
    return found.group(0) if found else ""


def compiler_hash(dll: Path) -> str:
    data = dll.read_bytes()
    marker = data.find(b"add_compiler_hash.cpp")
    window = data[max(0, marker - 4096) : marker] if marker >= 0 else b""
    found = re.findall(rb"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", window)
    return found[-1].decode() if found else ""


def embedded(dll_bytes: bytes, files: Iterable[Path], names: bool) -> dict[str, object]:
    paths = sorted(files)
    found = [p.name for p in paths if p.read_bytes() in dll_bytes]
    out: dict[str, object] = {"files": len(paths), "embedded_byte_for_byte": len(found)}
    if names:
        out["embedded"] = found
        out["not_embedded"] = [p.name for p in paths if p.name not in found]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--installed-dll", type=Path, required=True)
    parser.add_argument("--npu-compiler", type=Path, required=True)
    parser.add_argument("--openvino", type=Path, required=True)
    parser.add_argument("--pdbutil", required=True)
    parser.add_argument(
        "--out", type=Path, default=Path("experiments/n0/pin-evidence.json")
    )
    args = parser.parse_args(argv)

    package_dll = args.package_dir / "lib" / "openvino_intel_npu_compiler.dll"
    pdb = Pdb(
        args.pdbutil, args.package_dir / "pdb" / "openvino_intel_npu_compiler.pdb"
    )
    pdb.load()
    installed_image, installed_cert = pe_image(args.installed_dll)
    package_image, package_cert = pe_image(package_dll)
    dll_bytes = args.installed_dll.read_bytes()
    readobj = subprocess.run(
        [
            str(Path(args.pdbutil).with_name("llvm-readobj.exe")),
            "--coff-debug-directory",
            str(args.installed_dll),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    dll_guid = re.search(r"PDBGUID: (\{[0-9A-F-]+\})", readobj)

    npu = args.npu_compiler
    kernels = npu / "sw_runtime_kernels" / "kernels" / "prebuild" / "act_shave_bin"
    evidence: dict[str, object] = {
        "schema": "n0-pin-evidence/1",
        "installed_dll": {
            "product_version": product_version(args.installed_dll),
            "sha256": sha256(dll_bytes),
            "image_sha256_without_signature": installed_image,
            "certificate_table_bytes": installed_cert,
            "pdb_guid": dll_guid.group(1) if dll_guid else "",
            "compiler_hash": compiler_hash(args.installed_dll),
        },
        "package": {
            "name": "npu_compiler_vcl_windows_2026-8_5_0-a6ffbea.zip",
            "build_manifest": json.loads(
                (args.package_dir / "build_manifest.json").read_text()
            ),
            "dll_image_sha256_without_signature": package_image,
            "certificate_table_bytes": package_cert,
            "dll_image_equals_installed": package_image == installed_image,
            "pdb_guid": pdb.guid(),
            "pdb_source_files": len(pdb.files),
        },
        "revisions_compared": {
            "npu_compiler": head(npu),
            **{sub: head(npu / "thirdparty" / sub) for sub in SUBMODULES},
            "openvino": head(args.openvino),
        },
        "components": {
            "npu_compiler": compare(
                pdb,
                NPU_ROOT.rstrip("\\"),
                npu,
                [f"thirdparty\\{s}" for s in SUBMODULES],
                True,
            ),
            **{
                sub: compare(
                    pdb, NPU_ROOT + "thirdparty\\" + sub, npu / "thirdparty" / sub
                )
                for sub in SUBMODULES
            },
            "openvino": compare(
                pdb, OV_ROOT.rstrip("\\"), args.openvino, ["build-R-OC", "bin"]
            ),
            "openvino_trimmed_paths": compare(
                pdb, "", args.openvino, only=("src\\", "thirdparty\\", "cmake\\")
            ),
        },
        "embedded_shave_kernels": {
            arch: embedded(dll_bytes, kernels.glob(f"*.{arch}*"), names=False)
            for arch in ("3720xx", "4000xx", "5000xx", "6000xx")
        },
        "embedded_models_and_strategy_caches": embedded(
            dll_bytes,
            [
                *(npu / "thirdparty" / "vpucostmodel" / "models").glob("*"),
                *(npu / "artifacts" / "precomputed_strategy_cache").glob("*.ptc"),
            ],
            names=True,
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
