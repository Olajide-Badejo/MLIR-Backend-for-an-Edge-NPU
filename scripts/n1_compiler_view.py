# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N1, Stage A: the compiler's own view of a member's blob.

The self-built tools (N0, ``C:/dev/n0``) compile a member from the same
OpenVINO IR that npu-compile handed to the installed compiler, through the
route Intel's own debugging guide documents::

    vpux-translate --import-IE <xml>                       -> IE dialect
    vpux-opt --default-hw-mode --lower-VPUIP-to-ELF=<opts> -> ELF dialect
    vpux-translate --export-ELF                            -> ELF bytes

The ELF dialect module is the compiler's view of the blob: every section,
symbol and relocation as an op, and every descriptor as an op that names
its section, its offset in that section, its task index and the buffers it
refers to. Its descriptors print as hex in a release build; the field
values come from ``descriptor_view.exe`` (``scripts/n1_descriptor_view``),
which reads them with the compiler's own generated classes. The module just
before ``convert-VPUASM-to-NPUReg50XX`` is kept too: there the DPU and DMA
tasks are still symbolic (``VPUASM`` and ``VPUIPDPU`` ops).

The route is accepted for a member only when the ELF it exports equals the
installed compiler's blob: byte for byte over the ELF's length apart from
the 40 characters of ``info.compiler.hash`` (which carry the self-built
commit), with the installed blob longer only by the OpenVINO plugin's own
trailer (zero padding and a record that ends in ``OVNPU``). Then the view
describes exactly the bytes the installed compiler wrote.

The NPU is hidden from every tool process as in ``n0_reproduce.py``
(``ZE_ENABLE_ALT_DRIVERS`` names a driver path that does not exist). The
tools do not use Level Zero; hiding the device makes that a guarantee
rather than an observation. Nothing runs on the NPU.

Usage (from the repository root, with the project venv)::

    python scripts/n1_compiler_view.py --ir-dir C:/dev/n0/work/n1/ir \\
        --work-dir C:/dev/n0/work/n1/view --names mb_conv_c64_h56_k3_f16 ...

IR, blobs and views stay in the work directory; none is committed. The
summary goes to ``experiments/n1/compiler-view.json``.
"""

from __future__ import annotations

import argparse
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
N0_BIN = Path("C:/dev/n0/src/openvino/bin/intel64/Release")
TBB_BIN = Path("C:/dev/n0/src/openvino/temp/Windows_AMD64/tbb/bin")
NO_DRIVER = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
HASH_SECTION = "info.compiler.hash"
TOOL_TIMEOUT_S = 900
PLATFORM = "NPU5010"
#: The backend options the plugin's ELF pipeline sets for the 5010
#: (``BackendPipelineStrategy50XX::buildELFPipeline`` through
#: ``setupPWLMParams50XX``, npu_compiler 2504676
#: ``src/vpux_compiler/src/NPU50XX/pipeline_options.cpp``): full workload
#: management with pages, and barrier programming by DMAs. Without them
#: ``lower-VPUIP-to-ELF`` defaults to PWLM and fails in ``AddEnqueueOps``.
ELF_OPTIONS = (
    "workload-management-mode=FWLM_V1_PAGES "
    "workload-management-barrier-programming-mode=ALL_BARRIER_DMAS_SCHEDULED"
)
PRINT_BEFORE = "convert-VPUASM-to-NPUReg50XX"
TRAILER_MARK = b"OVNPU"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(TBB_BIN), str(N0_BIN), env.get("PATH", "")])
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    return env


def run(command: list[str], stderr_to: Path | None = None) -> dict[str, Any]:
    started = datetime.datetime.now(datetime.UTC)
    with open(stderr_to, "wb") if stderr_to else open(os.devnull, "wb") as err:
        done = subprocess.run(
            command,
            env=tool_env(),
            stdout=subprocess.PIPE,
            stderr=err,
            timeout=TOOL_TIMEOUT_S,
        )
    seconds = (datetime.datetime.now(datetime.UTC) - started).total_seconds()
    return {
        "command": [Path(command[0]).name, *command[1:]],
        "returncode": done.returncode,
        "seconds": round(seconds, 2),
    }


def section_table(objdump: Path, blob: Path) -> list[dict[str, Any]]:
    done = subprocess.run(
        [str(objdump), str(blob), "--json"], capture_output=True, text=True, check=True
    )
    sections: list[dict[str, Any]] = json.loads(done.stdout)["inventory"]["sections"]
    return sections


def compare_prefix(
    installed: bytes, exported: bytes, sections: list[dict[str, Any]]
) -> dict[str, Any]:
    """The exported ELF against the same length of the installed blob."""
    hash_ranges = [
        (s["offset"], s["offset"] + s["size"])
        for s in sections
        if s["name"] == HASH_SECTION and s["in_file"]
    ]
    n = len(exported)
    prefix = installed[:n]
    differing = [i for i in range(min(n, len(prefix))) if prefix[i] != exported[i]]
    outside = [i for i in differing if not any(a <= i < b for a, b in hash_ranges)]
    trailer = installed[n:]
    nonzero = [i for i, c in enumerate(trailer) if c]
    trailer_record = trailer[nonzero[0] :] if nonzero else b""
    return {
        "exported_bytes": n,
        "installed_bytes": len(installed),
        "differing_bytes": len(differing),
        "differing_outside_compiler_hash": len(outside),
        "first_outside": outside[:8],
        "trailer_bytes": len(trailer),
        "trailer_zero_padding": nonzero[0] if nonzero else len(trailer),
        "trailer_ends_with_ovnpu": trailer_record.endswith(TRAILER_MARK),
        "elf_equal_apart_from_compiler_hash": (
            len(installed) >= n and not outside and len(differing) <= 40
        ),
    }


def count_ops(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    pattern = re.compile(r'^\s*(?:%\S+ = )?"?((?:NPUReg50XX|VPUASM|VPUIPDPU|ELF)\.\w+)')
    for line in path.read_text("utf-8", errors="replace").splitlines():
        found = pattern.match(line)
        if found:
            counts[found.group(1)] = counts.get(found.group(1), 0) + 1
    return dict(sorted(counts.items()))


def view_member(args: argparse.Namespace, name: str) -> dict[str, Any]:
    work: Path = args.work_dir
    xml = args.ir_dir / f"{name}.xml"
    installed_blob = args.ir_dir / f"{name}.blob"
    ie = work / f"{name}.ie.mlir"
    asm = work / f"{name}.asm.mlir"
    elf = work / f"{name}.elf.mlir"
    blob = work / f"{name}.vpux.blob"
    for path in (ie, asm, elf, blob):
        path.unlink(missing_ok=True)
    translate = str(N0_BIN / "vpux-translate.exe")
    opt = str(N0_BIN / "vpux-opt.exe")
    steps = [
        run(
            [
                translate,
                f"--platform={PLATFORM}",
                "--import-IE",
                str(xml),
                "-o",
                str(ie),
            ]
        )
    ]
    if steps[-1]["returncode"] == 0:
        steps.append(
            run(
                [
                    opt,
                    f"--platform={PLATFORM}",
                    "--default-hw-mode",
                    f"--lower-VPUIP-to-ELF={ELF_OPTIONS}",
                    f"--mlir-print-ir-before={PRINT_BEFORE}",
                    str(ie),
                    "-o",
                    str(elf),
                ],
                stderr_to=asm,
            )
        )
    if steps[-1]["returncode"] == 0:
        steps.append(
            run(
                [
                    translate,
                    f"--platform={PLATFORM}",
                    "--export-ELF",
                    str(elf),
                    "-o",
                    str(blob),
                ]
            )
        )
    ok = all(step["returncode"] == 0 for step in steps) and blob.exists()
    record: dict[str, Any] = {"steps": steps, "ok": ok}
    if not ok:
        return record
    installed = installed_blob.read_bytes()
    record["installed_blob_sha256"] = sha256_file(installed_blob)
    record["exported_elf_sha256"] = sha256_file(blob)
    record["comparison"] = compare_prefix(
        installed, blob.read_bytes(), section_table(args.objdump, installed_blob)
    )
    record["elf_ops"] = count_ops(elf)
    record["asm_ops"] = count_ops(asm)
    return record


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ir-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument(
        "--objdump", type=Path, default=REPO / "build" / "bin" / "npu-objdump.exe"
    )
    parser.add_argument(
        "--out", type=Path, default=REPO / "experiments" / "n1" / "compiler-view.json"
    )
    args = parser.parse_args(argv)
    if Path(NO_DRIVER).exists():
        raise SystemExit(f"{NO_DRIVER} must not exist: it hides the NPU")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    members = {}
    for name in args.names:
        members[name] = view_member(args, name)
        verdict = (
            members[name]
            .get("comparison", {})
            .get("elf_equal_apart_from_compiler_hash")
        )
        print(f"{name}: ok={members[name]['ok']} elf_equal={verdict}")
    document = {
        "schema": "n1-compiler-view/1",
        "manifest": {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "os": platform.platform(),
            "platform": PLATFORM,
            "elf_options": ELF_OPTIONS,
            "print_ir_before": PRINT_BEFORE,
            "no_driver_path": NO_DRIVER,
            "tools": {
                name: sha256_file(N0_BIN / name)
                for name in ("vpux-opt.exe", "vpux-translate.exe")
            },
        },
        "members": members,
        "summary": {
            "route_holds_for": [
                n
                for n, r in members.items()
                if r.get("comparison", {}).get("elf_equal_apart_from_compiler_hash")
            ],
        },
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
