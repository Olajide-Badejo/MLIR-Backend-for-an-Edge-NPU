#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3, Stage E: the native emitter's blob against Intel's one-tile reference.

``compare`` (``experiments/n3/comparison.json``)
    reads both blobs and their ``npu-objdump --decode --json`` (NPU hidden)
    and compares them byte, section and field: the ELF header and section
    header table, every section's bytes, every decoded descriptor field,
    symbol and relocation, and the bytes after the ELF part. Every
    difference must have an explanation from the list below, or the verdict
    fails; the prediction (``experiments/predictions/n3-native-emitter.md``)
    is answered from the counts. ``--extra NAME NATIVE REFERENCE`` adds
    other layers, whose comparison is recorded beside the main one and
    does not decide the verdict.
``default-path`` (``experiments/n3/default-path.json``)
    compiles the default-path members with ``npu-compile`` (the OpenVINO
    backend, offline, NPU hidden) and checks each blob against the one P4
    recorded; N2's check (``scripts/n2_hybrid.py default-path``), run again
    on the N3 tree.

The explained differences:

``info.compiler.hash``
    Intel writes its compiler's source revision; the emitter writes its
    own identity, so a reader can tell who wrote a blob.
``perf.metrics``
    the ``VpuPerformanceMetrics`` record (npu_compiler_elf 5f0cf38,
    ``3rdparty/nnrt/details/api/vpu_pwrmgr_api.h``:32-44): Intel fills
    ``ticks`` (bytes 16 to 215) from its cost model's inference time and
    ``activity_factor`` (bytes 316 to 319) from its estimate; the emitter
    has no cost model and writes no ticks and the default activity factor
    (``VC src/dialect/VPU/utils/performance_metrics.cpp``). The frequency
    and bandwidth tables and the scalability table must be equal.
``after the ELF``
    OpenVINO's export appends its container record after the ELF padded
    to 4096 bytes; the driver is given the padded ELF alone (ELFW-06), and
    the emitter writes that.

Usage::

    python scripts/n3_compare.py compare --native BLOB --reference BLOB
        [--extra NAME NATIVE REFERENCE ...] [--out PATH]
    python scripts/n3_compare.py default-path --work-dir DIR [--out PATH]

No blob is written into the repository and nothing runs on the NPU.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import platform
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import n3_validate  # noqa: E402

OUT_DIR = REPO / "experiments" / "n3"
PREDICTION_ID = "n3-native-emitter"
PAGE = 4096
#: VpuPerformanceMetrics (vpu_pwrmgr_api.h:32-44): where each member lies.
PERF_TICKS = range(16, 216)
PERF_ACTIVITY = range(316, 320)
EXPLAINED_SECTIONS = ("info.compiler.hash", "perf.metrics")
#: What the other layers show, when they are compared.
OTHER_LAYERS_NOTE = (
    "Layers beyond the reference are emitted by the same rules, but their plan "
    "is the emitter's, not necessarily Intel's: the emitter always splits the "
    "input and output DMAs in two, one per DMA port, as the reference plan "
    "does, while Intel's compiler splits a DMA only when its cost model "
    "(VPUNN, through src/vpux_compiler/src/dialect/VPUIP/transforms/passes/"
    "detect_dma_split_candidate.cpp) finds idle time on the other port. Where "
    "the two plans differ the blobs differ in structure, and the emitter's "
    "blob for such a layer is checked only statically (n3_validate.py), not "
    "against Intel's and not on the device."
)
#: The prediction's brackets.
PREDICTED_SECTIONS = 37
BYTES_BRACKET = (0, 2000)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str | None:
    done = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def elf_end(doc: dict[str, Any], data: bytes) -> int:
    """The end of the ELF part: the section header table's end and every
    file-backed section's end, whichever is furthest."""
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shnum = struct.unpack_from("<H", data, 0x3C)[0]
    end = shoff + 64 * shnum
    for s in doc["inventory"]["sections"]:
        if s.get("in_file"):
            end = max(end, int(s["offset"]) + int(s["size"]))
    return end


def section_bytes(doc: dict[str, Any], data: bytes, name: str) -> bytes:
    s = next(x for x in doc["inventory"]["sections"] if x["name"] == name)
    if not s.get("in_file"):
        return b""
    return data[int(s["offset"]) : int(s["offset"]) + int(s["size"])]


def explain(name: str, offsets: list[int]) -> tuple[bool, str]:
    if name == "info.compiler.hash":
        return True, (
            "Intel's compiler writes its source revision, the emitter its own "
            "identity string"
        )
    if name == "perf.metrics":
        ticks = [o for o in offsets if o in PERF_TICKS]
        activity = [o for o in offsets if o in PERF_ACTIVITY]
        other = [o for o in offsets if o not in PERF_TICKS and o not in PERF_ACTIVITY]
        if other:
            return False, f"bytes {other[:8]} lie outside ticks and activity_factor"
        return True, (
            f"{len(ticks)} bytes of ticks (Intel: from its cost model's inference "
            f"time; the emitter: none) and {len(activity)} of activity_factor "
            "(Intel: its estimate; the emitter: the default); the frequency, "
            "bandwidth and scalability tables are equal"
        )
    return False, "no explanation"


def compare_descriptors(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    da, db = a["decode"]["descriptors"], b["decode"]["descriptors"]
    if len(da) != len(db):
        diffs.append(
            {"what": "descriptor count", "native": len(da), "reference": len(db)}
        )
    for x, y in zip(da, db, strict=False):
        key = f"{x['section']}[{x['index']}] {x['kind']}"
        if (x["section"], x["kind"], x["index"]) != (
            y["section"],
            y["kind"],
            y["index"],
        ):
            diffs.append(
                {
                    "what": "descriptor order",
                    "native": key,
                    "reference": f"{y['section']}[{y['index']}]",
                }
            )
            continue
        for f in sorted(set(x["fields"]) | set(y["fields"])):
            if x["fields"].get(f) != y["fields"].get(f):
                diffs.append(
                    {
                        "what": f"{key} {f}",
                        "native": x["fields"].get(f),
                        "reference": y["fields"].get(f),
                    }
                )
    for part in ("symbols", "relocations", "cmx"):
        if a["decode"][part] != b["decode"][part]:
            diffs.append(
                {
                    "what": part,
                    "native": len(a["decode"][part]),
                    "reference": len(b["decode"][part]),
                }
            )
    return diffs


def compare_pair(native: Path, reference: Path, objdump: Path) -> dict[str, Any]:
    na, ra = native.read_bytes(), reference.read_bytes()
    nd, rd = n3_validate.decode(native, objdump), n3_validate.decode(reference, objdump)
    n_end, r_end = elf_end(nd, na), elf_end(rd, ra)
    shnum = struct.unpack_from("<H", na, 0x3C)[0]
    header_bytes = 64 + 64 * shnum
    nsec = [
        (s["name"], s["type"], s["size"], s["offset"])
        for s in nd["inventory"]["sections"]
    ]
    rsec = [
        (s["name"], s["type"], s["size"], s["offset"])
        for s in rd["inventory"]["sections"]
    ]
    sections: list[dict[str, Any]] = []
    outside = 0
    unexplained: list[str] = []
    if nsec == rsec:
        for name, _, size, _ in nsec:
            x, y = section_bytes(nd, na, name), section_bytes(rd, ra, name)
            offsets = [i for i in range(min(len(x), len(y))) if x[i] != y[i]]
            if not offsets and len(x) == len(y):
                continue
            ok, why = explain(name, offsets)
            if name not in EXPLAINED_SECTIONS:
                outside += len(offsets) + abs(len(x) - len(y))
            if not ok:
                unexplained.append(name)
            sections.append(
                {
                    "section": name,
                    "bytes": size,
                    "differing": len(offsets),
                    "first_offsets": offsets[:16],
                    "explained": ok,
                    "explanation": why,
                }
            )
    header_diff = sum(
        1 for i in range(min(header_bytes, len(na), len(ra))) if na[i] != ra[i]
    )
    fields = compare_descriptors(nd, rd)
    if header_diff:
        unexplained.append("ELF header or section header table")
    if fields:
        unexplained.append("decoded fields, symbols or relocations")
    padded = n_end + (-n_end) % PAGE
    tail = {
        "native_elf_bytes": n_end,
        "reference_elf_bytes": r_end,
        "native_after_elf": len(na) - n_end,
        "reference_after_elf": len(ra) - r_end,
        "native_padding_is_zero_to_page": len(na) == padded and not any(na[n_end:]),
        "elf_parts_equal_length": n_end == r_end,
        "explanation": (
            "OpenVINO's export appends its container record after the ELF padded "
            "to 4096 bytes; the driver is given the padded ELF (ELFW-06), which "
            "is what the emitter writes"
        ),
    }
    if not tail["native_padding_is_zero_to_page"]:
        unexplained.append("the bytes after the native ELF")
    return {
        "native": {"file": native.name, "sha256": sha256_bytes(na), "bytes": len(na)},
        "reference": {
            "file": reference.name,
            "sha256": sha256_bytes(ra),
            "bytes": len(ra),
        },
        "section_table_equal": nsec == rsec,
        "sections": len(nsec),
        "reference_sections": len(rsec),
        "section_names_equal": [s[0] for s in nsec] == [s[0] for s in rsec],
        "header_and_section_table_differing_bytes": header_diff,
        "differing_sections": sections,
        "differing_bytes_total": sum(s["differing"] for s in sections),
        "differing_bytes_outside_hash_and_perf": outside if nsec == rsec else None,
        "field_differences": fields[:50],
        "field_difference_count": len(fields),
        "after_elf": tail,
        "unexplained": unexplained,
    }


def structure(doc: dict[str, Any]) -> dict[str, Any]:
    tasks = doc["inventory"]["tasks"]["per_tile"]
    return {
        "sections": len(doc["inventory"]["sections"]),
        "dma_lists": sorted(
            s["name"]
            for s in doc["inventory"]["sections"]
            if s["name"].startswith("task.dma.")
        ),
        "tasks_per_tile": [
            {k: (v.get("tasks") if isinstance(v, dict) else v) for k, v in t.items()}
            for t in tasks
        ],
    }


def compare(args: argparse.Namespace) -> int:
    objdump: Path = args.objdump
    main_pair = compare_pair(args.native, args.reference, objdump)
    extras: dict[str, Any] = {}
    for name, native, reference in args.extra:
        pair_native, pair_reference = Path(native), Path(reference)
        nd = n3_validate.decode(pair_native, objdump)
        rd = n3_validate.decode(pair_reference, objdump)
        same_table = [s["name"] for s in nd["inventory"]["sections"]] == [
            s["name"] for s in rd["inventory"]["sections"]
        ]
        entry: dict[str, Any] = {
            "native": {
                "sha256": sha256_bytes(pair_native.read_bytes()),
                "bytes": pair_native.stat().st_size,
            },
            "reference": {
                "sha256": sha256_bytes(pair_reference.read_bytes()),
                "bytes": pair_reference.stat().st_size,
            },
            "same_section_names": same_table,
            "native_structure": structure(nd),
            "reference_structure": structure(rd),
        }
        if same_table and len(nd["inventory"]["sections"]) == len(
            rd["inventory"]["sections"]
        ):
            pair = compare_pair(pair_native, pair_reference, objdump)
            entry["comparison"] = {
                k: pair[k]
                for k in (
                    "section_table_equal",
                    "differing_bytes_total",
                    "differing_bytes_outside_hash_and_perf",
                    "field_difference_count",
                    "unexplained",
                )
            }
        extras[name] = entry
    outside = main_pair["differing_bytes_outside_hash_and_perf"]
    verdict = {
        "section_table_equal": main_pair["section_table_equal"],
        "sections": main_pair["sections"],
        "all_differences_explained": not main_pair["unexplained"],
        "prediction": {
            "id": PREDICTION_ID,
            "section_table": f"equal, {PREDICTED_SECTIONS} sections",
            "section_table_outcome": main_pair["section_table_equal"]
            and main_pair["sections"] == PREDICTED_SECTIONS,
            "bytes_bracket": list(BYTES_BRACKET),
            "bytes_point": 0,
            "bytes_outcome": outside,
            "bytes_in_bracket": outside is not None
            and BYTES_BRACKET[0] <= outside <= BYTES_BRACKET[1],
        },
    }
    document = {
        "schema": "n3-comparison/1",
        "manifest": {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "os": platform.platform(),
            "npu_objdump_sha256": sha256_bytes(objdump.read_bytes()),
            "npu_translate_sha256": (
                sha256_bytes(args.translate.read_bytes())
                if args.translate.exists()
                else None
            ),
            "no_driver_path": n3_validate.NO_DRIVER,
            "reference_record": "experiments/n3/reference-compile.json",
        },
        "layer": "mb_conv_c64_h56_k3_f16",
        "main": main_pair,
        "verdict": verdict,
        "other_layers": extras,
        "other_layers_note": OTHER_LAYERS_NOTE if extras else None,
    }
    write(document, args.out or OUT_DIR / "comparison.json")
    print(
        f"sections equal {main_pair['section_table_equal']} ({main_pair['sections']}); "
        f"differing bytes {main_pair['differing_bytes_total']}, outside hash and perf "
        f"{outside}; field differences {main_pair['field_difference_count']}; "
        f"unexplained {main_pair['unexplained']}"
    )
    return 0 if not main_pair["unexplained"] else 1


def write(document: dict[str, Any], out: Path) -> None:
    text = json.dumps(document, indent=2) + "\n"
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")


def _load_n2() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "n2_hybrid", REPO / "scripts" / "n2_hybrid.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n2_hybrid"] = module
    spec.loader.exec_module(module)
    return module


def default_path(args: argparse.Namespace) -> int:
    n2 = _load_n2()
    out = args.out or OUT_DIR / "default-path.json"
    code: int = n2.default_path(
        argparse.Namespace(
            work_dir=args.work_dir, names=list(n2.DEFAULT_PATH_MEMBERS), out=out
        )
    )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser(
        "compare", help="the emitter's blob against the one-tile reference"
    )
    c.add_argument("--native", type=Path, required=True)
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument(
        "--extra",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "NATIVE", "REFERENCE"),
    )
    c.add_argument("--objdump", type=Path, default=n3_validate.OBJDUMP)
    c.add_argument(
        "--translate", type=Path, default=REPO / "build" / "bin" / "npu-translate.exe"
    )
    c.add_argument("--out", type=Path)
    d = sub.add_parser("default-path", help="default-path blobs against P4's")
    d.add_argument("--work-dir", type=Path, required=True)
    d.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if Path(n3_validate.NO_DRIVER).exists():
        raise SystemExit(f"{n3_validate.NO_DRIVER} must not exist: it hides the NPU")
    if args.command == "compare":
        return compare(args)
    return default_path(args)


if __name__ == "__main__":
    sys.exit(main())
