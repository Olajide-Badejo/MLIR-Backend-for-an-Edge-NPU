# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3, Stage A: Intel's one-tile reference for the native emitter's layer.

The native emitter of N3 (ADR 0066) writes one DPU layer on one tile of the
NPU 5010. Intel's default blob for the layer uses all three tiles, so the
comparison needs a blob Intel's compiler wrote for one tile. The documented
way to ask for it is the OpenVINO NPU property ``NPU_TILES``: the plugin
passes it to the compiler, whose option mapper turns it into the number of
DPU groups (npu_compiler 2504676,
``src/vpux_compiler/src/pipelines/options_mapper.cpp``, ``getNumberOfDPUGroups``;
one of the eleven files of ADR 0063). This script:

1. compiles the layer twice with the installed compiler, offline for
   ``NPU_PLATFORM=5010``, with ``NPU_TILES=1`` and with the default
   configuration as the control, in a child process that has the NPU
   hidden (``ZE_ENABLE_ALT_DRIVERS`` names a driver that does not exist);
2. runs N0's self-built compiler on the same model with one DPU group
   (``--init-compiler ... num-of-dpu-groups=1``), keeping the IR before
   the register lowering, and checks that its ELF equals the installed
   one-tile blob apart from ``info.compiler.hash`` (the N1 rule, ADR 0064);
3. decodes the reference with npu-objdump, cross-checks the four program
   structures N3 adds to the tables (work item, mapped inference, managed
   mapped inference, NN runtime configuration) against Intel's own
   generated classes through ``descriptor_view.exe``, and runs the native
   backend's ELF round trip on it;
4. writes ``experiments/n3/reference-compile.json`` (how the reference was
   made, its hashes and checks) and ``experiments/n3/reference.json`` (every
   section and every descriptor field of the reference, each value with its
   provenance: a fact of docs/HARDWARE_NOTES.md, a public source line, the
   model's data, or "not yet known").

No blob, IR or weight is written into the repository; they go to the work
directory (``C:/dev/n0/work/n3/ref`` by default). Nothing runs on the NPU.

Usage::

    python scripts/n3_reference.py [--work-dir DIR] [--skip-view]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n1_compiler_view  # noqa: E402

NO_DRIVER = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
MEMBER = "mb_conv_c64_h56_k3_f16"
IR_DIR = Path("C:/dev/n0/work/ir")
WORK = Path("C:/dev/n0/work/n3/ref")
VIEW_TOOL = Path("C:/dev/n0/work/n1/viewtool/descriptor_view.exe")
OUT_DIR = REPO / "experiments" / "n3"
CHILD_TIMEOUT_S = 900
CHILD_MARK = "N3-CHILD-RESULT "
#: The configuration the reference adds to the project's compile pins.
ONE_TILE = {"NPU_TILES": "1"}
#: The kinds N3 adds to the tables, as npu-objdump and descriptor_view
#: name them.
PROGRAM_KINDS = (
    "work_item",
    "mapped_inference",
    "managed_mapped_inference",
    "nnrt_config",
)
#: Their row prefixes in docs/HARDWARE_NOTES.md (scripts/n1_register_tables.py).
ROW_PREFIX = {
    "work_item": "WI",
    "mapped_inference": "MI",
    "managed_mapped_inference": "MMI",
    "nnrt_config": "RT",
}
CHECKED = "checked on the N3 one-tile reference"
NOT_EXERCISED = "not exercised by the N3 one-tile reference"
INIT_OPTIONS = (
    f"platform={n1_compiler_view.PLATFORM} num-of-dpu-groups=1 "
    f"{n1_compiler_view.ELF_OPTIONS}"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hidden_path() -> None:
    if Path(NO_DRIVER).exists():
        raise SystemExit(
            f"{NO_DRIVER} must not exist: it is the path that hides the NPU"
        )


# =============================================================================
# The child: one offline compile with the installed compiler.
# =============================================================================


def child(args: argparse.Namespace) -> int:
    if os.environ.get("ZE_ENABLE_ALT_DRIVERS") != NO_DRIVER:
        raise SystemExit("the child compiles only with the NPU hidden")
    import openvino as ov
    from npu_compile import pipeline

    extra = json.loads(args.extra)
    core = ov.Core()
    blob = pipeline.compile_blob(
        core, Path(args.xml), offline=True, repeats=2, extra_config=extra
    )
    Path(args.blob_out).write_bytes(blob.data)
    record = {
        "openvino_version": ov.__version__,
        "ze_enable_alt_drivers": os.environ.get("ZE_ENABLE_ALT_DRIVERS"),
        "config": blob.config,
        "blob_sha256": blob.sha256,
        "blob_bytes": len(blob.data),
        "deterministic": blob.deterministic,
        "repeat_hashes": blob.repeat_hashes,
    }
    print(CHILD_MARK + json.dumps(record))
    return 0


def run_child(xml: Path, blob_out: Path, extra: dict[str, str]) -> dict[str, Any]:
    env = dict(os.environ)
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    env["PYTHONPATH"] = str(REPO / "python")
    command = [sys.executable, str(Path(__file__).resolve()), "child"]
    command += ["--xml", str(xml), "--blob-out", str(blob_out)]
    command += ["--extra", json.dumps(extra)]
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timed out after {CHILD_TIMEOUT_S} s"}
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith(CHILD_MARK)]
    if done.returncode != 0 or not lines:
        return {
            "ok": False,
            "returncode": done.returncode,
            "error": (done.stderr or done.stdout)[-2000:],
        }
    record: dict[str, Any] = json.loads(lines[-1][len(CHILD_MARK) :])
    record["ok"] = True
    return record


# =============================================================================
# The self-built view with one DPU group.
# =============================================================================


def view(xml: Path, installed: Path, work: Path, objdump: Path) -> dict[str, Any]:
    ie = work / "conv1t.ie.mlir"
    init = work / "conv1t.init1.mlir"
    asm = work / "conv1t.asm.mlir"
    elf = work / "conv1t.elf.mlir"
    blob = work / "conv1t.vpux.blob"
    for path in (ie, init, asm, elf, blob):
        path.unlink(missing_ok=True)
    translate = str(n1_compiler_view.N0_BIN / "vpux-translate.exe")
    opt = str(n1_compiler_view.N0_BIN / "vpux-opt.exe")
    platform = f"--platform={n1_compiler_view.PLATFORM}"
    # --init-compiler sets the platform itself, so it runs alone: with
    # --default-hw-mode in the same call the resources are initialised
    # twice and the compiler refuses.
    commands = [
        [translate, platform, "--import-IE", str(xml), "-o", str(ie)],
        [opt, f"--init-compiler={INIT_OPTIONS}", str(ie), "-o", str(init)],
        [
            opt,
            platform,
            "--default-hw-mode=allow-custom-values=true",
            f"--lower-VPUIP-to-ELF={n1_compiler_view.ELF_OPTIONS}",
            f"--mlir-print-ir-before={n1_compiler_view.PRINT_BEFORE}",
            str(init),
            "-o",
            str(elf),
        ],
        [translate, platform, "--export-ELF", str(elf), "-o", str(blob)],
    ]
    steps = []
    for i, command in enumerate(commands):
        steps.append(n1_compiler_view.run(command, stderr_to=asm if i == 2 else None))
        if steps[-1]["returncode"] != 0:
            return {"steps": steps, "ok": False}
    record: dict[str, Any] = {"steps": steps, "ok": blob.exists()}
    if not record["ok"]:
        return record
    record["exported_elf_sha256"] = sha256_file(blob)
    record["comparison"] = n1_compiler_view.compare_prefix(
        installed.read_bytes(),
        blob.read_bytes(),
        n1_compiler_view.section_table(objdump, installed),
    )
    record["asm_ops"] = n1_compiler_view.count_ops(asm)
    return record


# =============================================================================
# Decode, cross-check and round trip.
# =============================================================================


def decode(objdump: Path, blob: Path) -> dict[str, Any]:
    done = subprocess.run(
        [str(objdump), str(blob), "--decode", "--json"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "ZE_ENABLE_ALT_DRIVERS": NO_DRIVER},
    )
    result: dict[str, Any] = json.loads(done.stdout)
    return result


def crosscheck(blob: Path, decoded: dict[str, Any]) -> dict[str, Any]:
    """The program structures through Intel's generated classes."""
    if not VIEW_TOOL.exists():
        return {"ran": False, "why": f"{VIEW_TOOL} not built"}
    data = blob.read_bytes()
    sections = {s["name"]: s for s in decoded["inventory"]["sections"]}
    tables = decoded["decode"]["tables"]["descriptors"]
    lines, ours = [], []
    for d in decoded["decode"]["descriptors"]:
        if d["kind"] not in PROGRAM_KINDS:
            continue
        size = tables[d["kind"]]["bytes"]
        start = sections[d["section"]]["offset"] + d["offset"]
        lines.append(f"{d['kind']} {data[start : start + size].hex()}")
        ours.append(d)
    done = subprocess.run(
        [str(VIEW_TOOL)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    views = [json.loads(ln) for ln in done.stdout.splitlines() if ln.strip()]
    mismatches: list[str] = []
    checked = 0
    for d, v in zip(ours, views, strict=True):
        if "error" in v:
            mismatches.append(f"{d['section']}+{d['offset']}: {v['error']}")
            continue
        theirs = {
            f"{r['name']}.{f['name']}": f["value"]
            for r in v["registers"]
            for f in r["fields"]
        }
        if set(theirs) != set(d["fields"]):
            mismatches.append(
                f"{d['kind']}: field sets differ: "
                f"{sorted(set(theirs) ^ set(d['fields']))[:6]}"
            )
        for key, value in theirs.items():
            if key in d["fields"]:
                checked += 1
                if d["fields"][key] != value:
                    mismatches.append(
                        f"{d['section']}+{d['offset']} {key}: "
                        f"{d['fields'][key]} vs {value}"
                    )
    # A row is checked when some descriptor holds a non-zero value in it
    # (zero does not tell the field's position apart) and that value agreed.
    field_status = {}
    for kind in PROGRAM_KINDS:
        for i, row in enumerate(tables[kind]["fields"], start=1):
            key = f"{row[0]}.{row[3]}"
            hit = any(d["fields"].get(key) for d in ours if d["kind"] == kind)
            field_status[f"{ROW_PREFIX[kind]}-F{i:03d}"] = (
                CHECKED if hit else NOT_EXERCISED
            )
    return {
        "ran": True,
        "field_status": field_status,
        "descriptors": len(ours),
        "fields_compared": checked,
        "mismatches": mismatches,
        "ok": not mismatches,
    }


def round_trip(objdump: Path, blob: Path, work: Path) -> dict[str, Any]:
    out = work / f"{blob.stem}.roundtrip.blob"
    done = subprocess.run(
        [str(objdump), str(blob), f"--round-trip={out}"],
        capture_output=True,
        text=True,
        env={**os.environ, "ZE_ENABLE_ALT_DRIVERS": NO_DRIVER},
    )
    return {
        "returncode": done.returncode,
        "report": done.stdout.strip().split(": ", 1)[-1],
        "identical": done.returncode == 0 and sha256_file(out) == sha256_file(blob),
    }


# =============================================================================
# The provenance record.
# =============================================================================

#: Provenance of the values the reference holds, by category. A value is
#: "zero" when it is zero and the lowering does not set it: a descriptor's
#: storage starts zeroed (npu_compiler 2504676,
#: include/vpux/compiler/dialect/VPURegMapped/descriptors.hpp line 349).
CATEGORIES = {
    "notes": "a fact of docs/HARDWARE_NOTES.md (its ID is given)",
    "source": "a rule of Intel's public sources at the pinned revisions",
    "model": "the model's data (shapes, names, weights, bias)",
    "zero": "zero, not set by the lowering; descriptor storage starts zeroed "
    "(VPURegMapped/descriptors.hpp line 349 at npu_compiler 2504676)",
    "unknown": "not yet known: no public source rule found yet",
}

#: Per section: its role and the provenance of its layout and bytes.
SECTION_ROLES: dict[str, tuple[str, str]] = {
    "": ("the null section", "notes:ELFW-04"),
    ".strtab": ("section names", "notes:ELFW-02"),
    ".symstrtab": ("symbol names", "notes:ELFW-02"),
    "MetadataSection": ("network metadata (serialised structures)", "unknown"),
    "buffer.Constant.0.constant": (
        "constants: enqueue word, barrier programming words, weight table "
        "and weights",
        "unknown",
    ),
    "program.managedBarrier": ("managed barrier descriptors", "notes:BAR"),
    "meta.PlatformInfo": ("platform information", "unknown"),
    "note.MappedInferenceVersion": ("mapped inference version note", "unknown"),
    "note.LoaderABIVersion": ("loader ABI version note", "unknown"),
    "perf.metrics": ("performance metrics", "unknown"),
    "info.compiler.hash": ("the compiler's source hash", "unknown"),
    "compatibility_string": ("the compatibility string", "notes:ELF-11"),
    "io.NetworkInput.0": ("the network input (logical)", "notes:ELFW-05"),
    "io.NetworkOutput.0": ("the network output (logical)", "notes:ELFW-05"),
    "program.metadata.cmx": ("CMX task metadata (logical)", "notes:CMX-05"),
    "buffer.DDR.0": ("DDR scratch (logical)", "notes:ELFW-05"),
    "buffer.CMX_NN.0": ("CMX working memory (logical)", "notes:ELF-12"),
}


def section_role(name: str) -> tuple[str, str]:
    if name in SECTION_ROLES:
        return SECTION_ROLES[name]
    for prefix, role in (
        ("task.dpu.invariant.", ("DPU invariant descriptors", "notes:INV")),
        ("task.dpu.variant.", ("DPU variant descriptors", "notes:VAR")),
        ("task.dma.", ("DMA descriptors", "notes:DMA")),
        ("program.workItem", ("work items", "notes:PRG-01")),
        ("program.mapped_inference", ("mapped inference", "notes:PRG-02")),
        ("program.nnrt_config", ("NN runtime configuration", "notes:PRG-01")),
        ("symtab", ("symbol table", "notes:ELFW-03")),
        ("rela.", ("relocations", "notes:ELF-05")),
    ):
        if name.startswith(prefix):
            return role
    return ("not classified", "unknown")


def field_provenance(value: int) -> str:
    """Stage A: zero fields are the zeroed storage; the rest are not yet
    traced to a rule. Stage E rewrites this from the emitter's own trace."""
    return "zero" if value == 0 else "unknown"


def provenance_record(
    decoded: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    inventory = decoded["inventory"]
    dec = decoded["decode"]
    sections = []
    for s in inventory["sections"]:
        role, prov = section_role(s["name"])
        sections.append(
            {
                "index": s["index"],
                "name": s["name"],
                "type": s.get("type"),
                "size": s["size"],
                "in_file": s["in_file"],
                "role": role,
                "provenance": prov,
            }
        )
    descriptors = []
    counts = {k: 0 for k in CATEGORIES}
    for d in dec["descriptors"]:
        fields = {}
        for key, value in d["fields"].items():
            prov = field_provenance(value)
            counts[prov] += 1
            fields[key] = [value, prov]
        descriptors.append(
            {
                "section": d["section"],
                "kind": d["kind"],
                "index": d["index"],
                "offset": d["offset"],
                "fields": fields,
            }
        )
    return {
        "schema": "npu-mlir/n3-reference/1",
        "what": "Intel's one-tile blob for the N3 layer, section by section "
        "and field by field, each value with its provenance. No blob bytes "
        "or weights are recorded; values are descriptor fields only.",
        "member": MEMBER,
        "blob": {
            "sha256": reference["blob_sha256"],
            "bytes": reference["blob_bytes"],
            "how": "installed compiler, offline NPU_PLATFORM=5010, NPU_TILES=1, "
            "NPU hidden (experiments/n3/reference-compile.json)",
        },
        "categories": CATEGORIES,
        "provenance_counts": counts,
        "sections": sections,
        "relocations": len(dec["relocations"]),
        "descriptors": descriptors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    c = sub.add_parser("child")
    c.add_argument("--xml", required=True)
    c.add_argument("--blob-out", required=True)
    c.add_argument("--extra", required=True)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--ir-dir", type=Path, default=IR_DIR)
    parser.add_argument(
        "--objdump", type=Path, default=REPO / "build" / "bin" / "npu-objdump.exe"
    )
    parser.add_argument("--skip-view", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.command == "child":
        return child(args)
    check_hidden_path()
    os.environ["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    work: Path = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    xml = args.ir_dir / f"{MEMBER}.xml"
    one_tile = work / "conv.tiles1.blob"
    default = work / "conv.default.blob"
    started = datetime.datetime.now(datetime.UTC)
    reference = run_child(xml, one_tile, ONE_TILE)
    control = run_child(xml, default, {})
    if not reference["ok"] or not control["ok"]:
        print(json.dumps({"reference": reference, "control": control}, indent=2))
        return 1
    installed_default = args.ir_dir / f"{MEMBER}.blob"
    control["equals_installed_blob_of_p4"] = (
        installed_default.exists()
        and sha256_file(installed_default) == control["blob_sha256"]
    )
    decoded = decode(args.objdump, one_tile)
    record: dict[str, Any] = {
        "schema": "npu-mlir/n3-reference-compile/1",
        "member": MEMBER,
        "started_utc": started.isoformat(timespec="seconds"),
        "how": {
            "property": "NPU_TILES=1 added to the project's compile pins "
            "(python/npu_compile/pins.py), offline NPU_PLATFORM=5010",
            "documented_by": "OpenVINO NPU plugin property NPU_TILES; mapped to "
            "the number of DPU groups by getNumberOfDPUGroups, npu_compiler "
            "2504676 src/vpux_compiler/src/pipelines/options_mapper.cpp (an "
            "eleven-file); DMA ports stay 2 (getNumberOfDMAEngines)",
            "npu": "hidden: ZE_ENABLE_ALT_DRIVERS names a driver that does not "
            "exist, in the child process that compiles",
        },
        "reference": reference,
        "control": control,
        "compatibility_string": decoded["inventory"].get("compatibility"),
        "sections": len(decoded["inventory"]["sections"]),
        "crosscheck": crosscheck(one_tile, decoded),
        "round_trip": round_trip(args.objdump, one_tile, work),
    }
    if not args.skip_view:
        record["view"] = view(xml, one_tile, work, args.objdump)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if record["crosscheck"].get("ok"):
        record["field_status"] = record["crosscheck"].pop("field_status")
    (out_dir / "reference-compile.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "reference.json").write_text(
        json.dumps(provenance_record(decoded, reference), indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ok = (
        reference["deterministic"]
        and record["crosscheck"].get("ok", False)
        and record["round_trip"]["identical"]
        and (
            args.skip_view
            or record["view"]
            .get("comparison", {})
            .get("elf_equal_apart_from_compiler_hash", False)
        )
    )
    print(
        f"reference {reference['blob_sha256']} {reference['blob_bytes']} B; "
        f"control {control['blob_sha256'][:16]}; crosscheck "
        f"{record['crosscheck'].get('fields_compared')} fields "
        f"{'ok' if record['crosscheck'].get('ok') else 'MISMATCH'}; "
        f"{record['round_trip']['report']}; view "
        f"{'skipped' if args.skip_view else record['view'].get('comparison')}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
