# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N1, Stage C: the NPU 5010 descriptor field tables, restated from source.

The descriptor layouts npu-objdump decodes (ADR 0064) are facts of Intel's
public register map for the NPU50XX family: npu_compiler 2504676,
``src/vpux_compiler/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td``.
That file declares each field (name, width, bit position, data type, MI
version), each register (name, byte size, byte offset, its fields) and each
descriptor (its registers in order). This script reads those declarations
for the four descriptors of N1 and the four program structures of N3
and writes them out in this project's own
shape, one row per (register, field) with the source line of the register's
declaration:

``lib/ObjDump/NPU5010Registers.inc``
    the C++ rows the decoder is built from;
``docs/HARDWARE_NOTES.md``
    the same rows as tables, between the ``BEGIN GENERATED`` and
    ``END GENERATED`` markers of each descriptor. The status column of an
    existing row is kept, so a regeneration does not reset what the
    cross-check established; ``--status-from`` sets it from a cross-check
    result.

Only names and numbers cross over; no text, comment or code of the source
is copied (the brief's rule; ADR 0064 records the licence reading).

Usage::

    python scripts/n1_register_tables.py [--types-td <path>] [--check]
        [--status-from experiments/n1/crosscheck.json]

``--check`` writes nothing and fails if either output would change. Without
the source checkout (``C:/dev/n0``) the script cannot run; the pytest that
calls it skips.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NPU_COMPILER = Path("C:/dev/n0/src/npu_compiler")
TYPES_TD_REL = (
    "src/vpux_compiler/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td"
)
COMMIT = "2504676f126743605ce9551f23d108775e32e262"
INC_OUT = REPO / "lib" / "ObjDump" / "NPU5010Registers.inc"
NOTES = REPO / "docs" / "HARDWARE_NOTES.md"

#: (the descriptor's name in the source, the decoder's kind, the note prefix)
DESCRIPTORS: tuple[tuple[str, str, str], ...] = (
    ("DpuInvariantRegister", "dpu_invariant", "INV"),
    ("DpuVariantRegister", "dpu_variant", "VAR"),
    ("DMARegister", "dma", "DMA"),
    ("VpuTaskBarrierMap", "managed_barrier", "BAR"),
    # N3 (ADR 0066): the program structures the native emitter writes.
    ("WorkItem", "work_item", "WI"),
    ("VpuMappedInference", "mapped_inference", "MI"),
    ("VpuManagedMappedInference", "managed_mapped_inference", "MMI"),
    ("VpuNNRTConfig", "nnrt_config", "RT"),
)

FIELD_RE = re.compile(
    r'def\s+(\w+)\s*:\s*NPUReg50XX_RegFieldWrapper<\s*"(\w+)"\s*,\s*(\d+)\s*,'
    r'\s*(\d+)\s*(?:,\s*"(\w+)"\s*)?(?:,\s*NPUReg50XX_Version<\s*(\d+)\s*,\s*(\d+)'
    r"\s*,\s*(\d+)\s*>\s*)?>\s*;"
)
REGISTER_RE = re.compile(
    r'def\s+(\w+)\s*:\s*NPUReg50XX_RegisterWrapper<\s*"(\w+)"\s*,\s*(\d+)\s*,'
    r"\s*(0x[0-9A-Fa-f]+|\d+)\s*,\s*\[([^\]]*)\]\s*(?:,\s*([^>]*))?>\s*;",
    re.S,
)
MAPPED_RE = re.compile(
    r'def\s+(\w+)\s*:\s*NPUReg50XX_RegMappedWrapper<\s*"(\w+)"\s*,\s*\[([^\]]*)\]',
    re.S,
)
BASELINE = (11, 13, 0)


@dataclass(frozen=True)
class Field:
    name: str
    width: int
    bit: int
    dtype: str
    version: tuple[int, int, int]
    line: int


@dataclass(frozen=True)
class Register:
    name: str
    size: int
    offset: int
    fields: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class Row:
    register: str
    offset: int
    size: int
    field: str
    bit: int
    width: int
    dtype: str
    version: tuple[int, int, int]
    line: int


def strip_comments(text: str) -> str:
    """Line comments blanked, with the line breaks kept for line numbers."""
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)


def names(listing: str) -> tuple[str, ...]:
    return tuple(re.findall(r'"(\w+)"', listing))


def parse(
    text: str,
) -> tuple[dict[str, Field], dict[str, Register], dict[str, list[str]]]:
    clean = strip_comments(text)

    def line_of(pos: int) -> int:
        return clean.count("\n", 0, pos) + 1

    fields: dict[str, Field] = {}
    for m in FIELD_RE.finditer(clean):
        version = (
            (int(m.group(6)), int(m.group(7)), int(m.group(8)))
            if m.group(6)
            else BASELINE
        )
        f = Field(
            m.group(2),
            int(m.group(3)),
            int(m.group(4)),
            m.group(5) or "UINT",
            version,
            line_of(m.start()),
        )
        old = fields.get(f.name)
        if old and (old.width, old.bit, old.dtype) != (f.width, f.bit, f.dtype):
            raise SystemExit(f"field {f.name} declared twice with different layouts")
        fields.setdefault(f.name, f)
    registers: dict[str, Register] = {}
    for m in REGISTER_RE.finditer(clean):
        r = Register(
            m.group(2),
            int(m.group(3)),
            int(m.group(4), 0),
            names(m.group(5)),
            line_of(m.start()),
        )
        prev = registers.get(r.name)
        if prev is not None and prev != r:
            if (prev.size, prev.offset, prev.fields) != (r.size, r.offset, r.fields):
                raise SystemExit(f"register {r.name} declared twice differently")
        registers.setdefault(r.name, r)
    mapped: dict[str, list[str]] = {}
    for m in MAPPED_RE.finditer(clean):
        mapped[m.group(2)] = list(names(m.group(3)))
    return fields, registers, mapped


def rows_for(
    descriptor: str,
    fields: dict[str, Field],
    registers: dict[str, Register],
    mapped: dict[str, list[str]],
) -> list[Row]:
    if descriptor not in mapped:
        raise SystemExit(f"descriptor {descriptor} not found")
    rows = []
    for reg_name in mapped[descriptor]:
        reg = registers.get(reg_name)
        if reg is None:
            raise SystemExit(f"{descriptor}: register {reg_name} not declared")
        for field_name in reg.fields:
            f = fields.get(field_name)
            if f is None:
                raise SystemExit(f"{reg_name}: field {field_name} not declared")
            if f.bit + f.width > 8 * reg.size:
                raise SystemExit(f"{reg_name}.{field_name} does not fit its register")
            rows.append(
                Row(
                    reg.name,
                    reg.offset,
                    reg.size,
                    f.name,
                    f.bit,
                    f.width,
                    f.dtype,
                    f.version,
                    reg.line,
                )
            )
    return rows


def descriptor_size(rows: list[Row]) -> int:
    return max(r.offset + r.size for r in rows)


def render_inc(tables: dict[str, list[Row]], digest: str) -> str:
    # The generated file's own header, not this file's: REUSE-IgnoreStart
    out = [
        "// SPDX-FileCopyrightText: 2023-2026 Intel Corporation",
        "// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>",
        "//",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        # REUSE-IgnoreEnd
        "// Restated by scripts/n1_register_tables.py from types.td of npu_compiler",
        f"// {COMMIT[:12]} (Apache-2.0): one row per register field, reformatted,",
        "// with source line numbers added.",
        "//",
        "// Generated by scripts/n1_register_tables.py; do not edit. The NPU 5010",
        "// descriptor fields npu-objdump decodes, restated one row per (register,",
        "// field) from the public register map of npu_compiler",
        f"// {COMMIT[:12]}, {TYPES_TD_REL.rsplit('/', 1)[-1]} in NPUReg50XX",
        f"// (sha256 {digest[:16]}...). docs/HARDWARE_NOTES.md has the same rows",
        "// with their source lines and status; ADR 0064 the licence reading.",
        "//",
        "// NPU_REG_TABLE(kind, bytes) opens a descriptor; NPU_REG_FIELD(register,",
        "// byte offset, byte size, field, bit, width, type, source line) is one",
        "// row of it.",
        "",
    ]
    for (descriptor, kind, _), rows in zip(DESCRIPTORS, tables.values(), strict=True):
        out.append(f"// {descriptor}")
        out.append(f"NPU_REG_TABLE({kind}, {descriptor_size(rows)})")
        for r in rows:
            out.append(
                f"NPU_REG_FIELD({r.register}, {r.offset}, {r.size}, {r.field}, "
                f"{r.bit}, {r.width}, {r.dtype}, {r.line})"
            )
        out.append(f"NPU_REG_TABLE_END({kind})")
        out.append("")
    return "\n".join(out)


def row_id(prefix: str, index: int) -> str:
    return f"{prefix}-F{index:03d}"


def render_table(prefix: str, rows: list[Row], status: dict[str, str]) -> list[str]:
    lines = [
        "| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, start=1):
        rid = row_id(prefix, i)
        bits = f"{r.bit}" if r.width == 1 else f"{r.bit + r.width - 1}:{r.bit}"
        dtype = (
            r.dtype
            if r.version == BASELINE
            else f"{r.dtype} (MI {'.'.join(map(str, r.version))})"
        )
        lines.append(
            f"| {rid} | `{r.register}` | 0x{r.offset:03X} | {r.size} | `{r.field}` | "
            f"{bits} | {dtype} | {r.line} | {status.get(rid, 'unchecked')} |"
        )
    return lines


STATUS_RE = re.compile(
    r"^\| ((?:INV|VAR|DMA|BAR|WI|MI|MMI|RT)-F\d{3}) \|.*\| ([^|]+) \|\s*$"
)


def existing_status(text: str) -> dict[str, str]:
    found = {}
    for line in text.splitlines():
        m = STATUS_RE.match(line)
        if m:
            found[m.group(1)] = m.group(2).strip()
    return found


def render_notes(
    text: str, tables: dict[str, list[Row]], status: dict[str, str]
) -> str:
    for (_, kind, prefix), rows in zip(DESCRIPTORS, tables.values(), strict=True):
        begin = f"<!-- BEGIN GENERATED {kind} -->"
        end = f"<!-- END GENERATED {kind} -->"
        if begin not in text or end not in text:
            raise SystemExit(f"{NOTES.name} has no {begin} ... {end} block")
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        body = "\n".join(render_table(prefix, rows, status))
        text = f"{head}{begin}\n{body}\n{end}{tail}"
    return text


def status_from(path: Path) -> dict[str, str]:
    """``rows.<ID>`` of a cross-check result: the status the check gave each row."""
    data = json.loads(path.read_text("utf-8"))
    rows: dict[str, str] = data["field_status"]
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--types-td", type=Path, default=NPU_COMPILER / TYPES_TD_REL, help="the source"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--status-from", type=Path)
    args = parser.parse_args(argv)
    source: Path = args.types_td
    if not source.exists():
        raise SystemExit(f"{source} not found (the N0 checkout at {COMMIT[:12]})")
    root = source
    for _ in TYPES_TD_REL.split("/"):
        root = root.parent
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if head and head != COMMIT:
        raise SystemExit(f"{root} is at {head}, not {COMMIT}")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    fields, registers, mapped = parse(raw.decode("utf-8"))
    tables = {
        kind: rows_for(descriptor, fields, registers, mapped)
        for descriptor, kind, _ in DESCRIPTORS
    }
    inc = render_inc(tables, digest)
    notes_text = NOTES.read_text("utf-8")
    status = existing_status(notes_text)
    if args.status_from:
        status.update(status_from(args.status_from))
    notes_new = render_notes(notes_text, tables, status)
    old_inc = INC_OUT.read_text("utf-8") if INC_OUT.exists() else ""
    changed = [
        p.name
        for p, a, b in ((INC_OUT, old_inc, inc), (NOTES, notes_text, notes_new))
        if a != b
    ]
    for (descriptor, _kind, _), rows in zip(DESCRIPTORS, tables.values(), strict=True):
        print(f"{descriptor}: {len(rows)} fields, {descriptor_size(rows)} bytes")
    if args.check:
        if changed:
            print(f"out of date: {', '.join(changed)}")
            return 1
        print("up to date")
        return 0
    INC_OUT.write_text(inc, encoding="utf-8", newline="\n")
    NOTES.write_text(notes_new, encoding="utf-8", newline="\n")
    print(f"wrote {', '.join(changed) or 'nothing (unchanged)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
