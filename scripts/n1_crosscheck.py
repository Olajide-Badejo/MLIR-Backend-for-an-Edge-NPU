# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N1, Stage E: the hardware notes and the decoder, checked against blobs.

For each member that agreed in Stage B (``experiments/n1/reproduce.json``),
the installed compiler's blob is decoded with ``npu-objdump --json
--decode`` and compared with the compiler's own view of it from Stage A
(``scripts/n1_compiler_view.py``):

- **every descriptor field**: each descriptor op of the final ELF-dialect
  IR is matched to the decoded descriptor at the same section and offset;
  its hex goes through ``descriptor_view.exe``, which reads it with Intel's
  own generated classes, and every (register, field) value and layout is
  compared with npu-objdump's. The descriptor's bytes in the blob are
  compared with the IR's hex too, and any set bit no table field covers is
  recorded with its location as not explained by the public sources;
- **sections, symbols and relocations**: each against the ELF-dialect op
  that made it (type, flags, values, sizes, offsets, addends);
- **the notes' facts**: each fact of ``docs/HARDWARE_NOTES.md`` is a
  function below that checks the decoded blob against what the fact says,
  using the IR just before the VPUASM to NPUReg50XX conversion for the
  symbolic values (kernel sizes, barrier lists, buffer offsets).

Statuses follow the notes: a fact or field row is ``checked on <members>``
when at least one member exercises it and every comparison agrees, ``not
exercised by these members`` when none does (for a field row: the field is
0 in every descriptor), and every disagreement is listed for resolution.
``--update-notes`` writes the fact statuses into the notes;
``scripts/n1_register_tables.py --status-from`` writes the field rows'.

Nothing runs on the NPU: only npu-objdump and descriptor_view run, and
neither uses Level Zero. Results go to ``experiments/n1/crosscheck.json``.

Usage (from the repository root, with the project venv)::

    python scripts/n1_crosscheck.py [--update-notes]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
N1_WORK = Path("C:/dev/n0/work/n1")
IR_DIR = N1_WORK / "ir"
VIEW_DIR = N1_WORK / "view"
VIEW_TOOL = N1_WORK / "viewtool" / "descriptor_view.exe"
OBJDUMP = REPO / "build" / "bin" / "npu-objdump.exe"
NOTES = REPO / "docs" / "HARDWARE_NOTES.md"
OUT = REPO / "experiments" / "n1" / "crosscheck.json"

SHORT = {
    "mb_conv_c64_h56_k3_f16": "conv3",
    "mb_conv_c24_h56_k1_f16": "conv1",
    "mb_depthwise_c144_h56_s2_f16": "dw",
    "mb_matmul_m197_k192_n576_f16": "matmul",
    "mb_elementwise_add_c64_h56_f16": "add",
    "mb_pooling_max_c64_h112_k3s2_f16": "pool",
    "mb_qdq_conv_per_channel_i8": "qdq",
}

# ELF-02: the standard flag the NE writer adds to relocation sections
# (core/include/vpux_elf/types/section_header.hpp:47).
SHF_INFO_LINK = 0x40

# ELF-01, ELF-02, ELF-09: the section types, flags and symbol types the
# ELF dialect prints by name, as numbers (standard ELF and NE
# vpu_extensions.hpp).
SECTION_TYPES = {
    "SHT_PROGBITS": 1,
    "SHT_SYMTAB": 2,
    "SHT_STRTAB": 3,
    "SHT_RELA": 4,
    "SHT_NOTE": 7,
    "SHT_NOBITS": 8,
    "VPU_SHT_NETDESC": 0x8AAAAAAA,
    "VPU_SHT_PROF": 0x8AAAAAAB,
    "VPU_SHT_CMX_METADATA": 0x8AAAAAAC,
    "VPU_SHT_CMX_WORKSPACE": 0x8AAAAAAD,
    "VPU_SHT_PERF_METRICS": 0x8AAAAAAE,
    "VPU_SHT_PLATFORM_INFO": 0x8AAAAAAF,
    "VPU_SHT_COMPILER_HASH": 0x8AAAAAB0,
    "VPU_SHT_DMA_SYMBOLS": 0x8AAAAAB1,
    "VPU_SHT_COMPAT_STR": 0x8AAAAAB2,
    "VPU_SHT_HPI": 0x8AAAAAB3,
}
SECTION_FLAGS = {
    "SHF_NONE": 0,
    "SHF_WRITE": 0x1,
    "SHF_ALLOC": 0x2,
    "SHF_EXECINSTR": 0x4,
    "SHF_INFO_LINK": 0x40,
    "VPU_SHF_JIT": 0x100000,
    "VPU_SHF_USERINPUT": 0x200000,
    "VPU_SHF_USEROUTPUT": 0x400000,
    "VPU_SHF_PROFOUTPUT": 0x800000,
    "VPU_SHF_PROC_DPU": 0x10000000,
    "VPU_SHF_PROC_DMA": 0x20000000,
    "VPU_SHF_PROC_SHAVE": 0x40000000,
}
SYMBOL_TYPES = {"STT_NOTYPE": 0, "STT_OBJECT": 1, "STT_SECTION": 3, "VPU_STT_ENTRY": 10}

CMX_BASE = 0x40000000  # CMX-01
WORKSPACE = CMX_BASE + 0x200000  # CMX-02
B21_B26 = 0x3F << 21  # ELF-05
LO_21 = (1 << 21) - 1

KIND_OF_OP = {
    "DPUInvariant": ("dpu_invariant", "invariant"),
    "DPUVariant": ("dpu_variant", "variant"),
    "NNDMA": ("dma", "dma"),
    "ManagedBarrier": ("managed_barrier", "barrier"),
}
PREFIX = {
    "dpu_invariant": "INV",
    "dpu_variant": "VAR",
    "dma": "DMA",
    "managed_barrier": "BAR",
}


# ---------------------------------------------------------------------------
# The compiler's view: the two IR modules of Stage A.
# ---------------------------------------------------------------------------

SECTION_RE = re.compile(r"ELF\.(Create\w*Section) @([\w.]+)(.*?)\{?\s*$")
INDEX_RE = re.compile(r"Index<(\d+):(\d+):(\d+)>")


def ints(text: str) -> list[int]:
    return [int(v) for v in re.findall(r"-?\d+", text)]


def ref_section(ref: str) -> str:
    """The section of ``@section::@symbol``."""
    return ref.lstrip("@").split("::")[0]


def ref_symbol(ref: str) -> str:
    return ref.split("::@")[-1]


@dataclass
class IrSection:
    name: str
    op: str
    attrs: str
    type: int
    flags: int


@dataclass
class ElfView:
    sections: dict[str, IrSection] = field(default_factory=dict)
    descriptors: list[dict[str, Any]] = field(default_factory=list)
    symbols: list[dict[str, Any]] = field(default_factory=list)
    relocations: list[dict[str, Any]] = field(default_factory=list)
    compatibility: str = ""


def section_type(op: str, attrs: str) -> int:
    if op == "CreateMetadataSection":
        return SECTION_TYPES["VPU_SHT_NETDESC"]
    if op == "CreateSymbolTableSection":
        return SECTION_TYPES["SHT_SYMTAB"]
    if op == "CreateRelocationSection":
        return SECTION_TYPES["SHT_RELA"]
    m = re.search(r"secType\((\w+)\)", attrs)
    return SECTION_TYPES[m.group(1)] if m else -1


def section_flags(attrs: str) -> int:
    m = re.search(r'secFlags\("([^"]*)"\)', attrs)
    value = 0
    for name in (m.group(1) if m else "SHF_NONE").split("|"):
        value |= SECTION_FLAGS[name]
    return value


def parse_elf_ir(text: str) -> ElfView:
    view = ElfView()
    current = ""
    for line in text.splitlines():
        m = SECTION_RE.search(line)
        if m:
            op, name, attrs = m.groups()
            current = name
            view.sections[name] = IrSection(
                name, op, attrs, section_type(op, attrs), section_flags(attrs)
            )
            continue
        m = re.search(r'NPUReg50XX\.(\w+) descriptor = "([0-9A-Fa-f]+)" \{(.*)\}', line)
        if m:
            offset = re.search(r"elfMemOffsetAttrKey = (\d+) : ui64", m.group(3))
            sym = re.search(r'sym_name = "(\w+)"', m.group(3))
            view.descriptors.append(
                {
                    "op": m.group(1),
                    "hex": m.group(2),
                    "offset": int(offset.group(1)) if offset else -1,
                    "sym": sym.group(1) if sym else "",
                    "section": current,
                }
            )
            continue
        m = re.search(
            r"ELF\.Symbol @([\w.]+) of\(@([\w.:@]+)\) type\(<(\w+)>\)(.*)", line
        )
        if m:
            size = re.search(r"size\((\d+)\)", m.group(4))
            value = re.search(r"value\((\d+)\)", m.group(4))
            view.symbols.append(
                {
                    "table": current,
                    "name": m.group(1),
                    "section": ref_section(m.group(2)),
                    "type": SYMBOL_TYPES[m.group(3)],
                    "size": int(size.group(1)) if size else 0,
                    "value": int(value.group(1)) if value else 0,
                }
            )
            continue
        m = re.search(
            r"ELF\.Reloc offset\((\d+)\) sourceSym\((@[\w.:@]+)\) relocType\(<(\w+)>\) "
            r"addend\((-?\d+)\)",
            line,
        )
        if m:
            view.relocations.append(
                {
                    "section": current,
                    "offset": int(m.group(1)),
                    "symbol": ref_symbol(m.group(2)),
                    "type_name": m.group(3),
                    "addend": int(m.group(4)),
                }
            )
            continue
        m = re.search(r'compatibilityString\("([^"]*)"\)', line)
        if m:
            view.compatibility = m.group(1)
    return view


@dataclass
class AsmView:
    """The symbolic tasks of the IR before VPUASM to NPUReg50XX."""

    buffers: dict[str, dict[str, Any]] = field(default_factory=dict)
    task_buffers: dict[str, int] = field(default_factory=dict)
    barriers: list[dict[str, Any]] = field(default_factory=list)
    dmas: list[dict[str, Any]] = field(default_factory=list)
    invariants: list[dict[str, Any]] = field(default_factory=list)
    variants: list[dict[str, Any]] = field(default_factory=list)
    reserved: dict[str, tuple[int, int]] = field(default_factory=dict)
    cmx_size: int = 0


def index_of(text: str) -> tuple[int, int, int]:
    m = INDEX_RE.search(text)
    if not m:
        raise ValueError(f"no index in {text[:80]}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def int_list(text: str | None) -> list[int]:
    return [int(v) for v in re.findall(r"(\d+) : ui\d+", text or "")]


def parse_asm_ir(text: str) -> AsmView:
    view = AsmView()
    current = ""
    reserved_name = ""
    block: dict[str, Any] | None = None
    for line in text.splitlines():
        m = SECTION_RE.search(line)
        if m:
            current = m.group(2)
            continue
        m = re.search(r"module @(\w+ReservedMemory)", line)
        if m:
            reserved_name = m.group(1)
            continue
        m = re.search(
            r"config\.MemoryResource (\d+) bytes of @CMX_NN( offset (\d+))?", line
        )
        if m:
            if m.group(3) is not None and reserved_name:
                view.reserved[reserved_name] = (int(m.group(1)), int(m.group(3)))
                reserved_name = ""
            elif m.group(3) is None:
                view.cmx_size = int(m.group(1))
            continue
        m = re.search(
            r'VPUASM\.DeclareBuffer @([\w"/.]+) !VPUASM\.Buffer< "(\w+)"\[(\d+)\] <(\d+)>',
            line,
        )
        if m and current:
            view.buffers[f"{current}::{m.group(1).strip(chr(34))}"] = {
                "memory": m.group(2),
                "index": int(m.group(3)),
                "offset": int(m.group(4)),
            }
            continue
        m = re.search(
            r"VPUASM\.DeclareTaskBuffer @(\w+) .*\{offset = (\d+) : ui64\}", line
        )
        if m:
            view.task_buffers[f"{current}::{m.group(1)}"] = int(m.group(2))
            continue
        m = re.search(
            r"VPUASM\.ManagedBarrier @(\w+) idx\(([^)]*)\)( workItemIdx\(([^)]*)\))? "
            r"\((\d+)\) => \((-?\d+)\) counts\((\d+) : (\d+)\)(.*)",
            line,
        )
        if m:
            count = re.search(r"work_item_count = (\d+)", m.group(9))
            view.barriers.append(
                {
                    "sym": m.group(1),
                    "index": index_of(m.group(2)),
                    "work_item": index_of(m.group(4))[2] if m.group(4) else None,
                    "work_item_count": int(count.group(1)) if count else 0,
                    "id": int(m.group(5)),
                    "next_same_id": int(m.group(6)),
                    "producers": int(m.group(7)),
                    "consumers": int(m.group(8)),
                }
            )
            continue
        if "VPUASM.NNDMA @" in line:
            dma_sym = re.search(r"VPUASM\.NNDMA @(\w+)", line)
            desc = re.search(r"dma_descriptor\(<([^>]*)>\)", line)
            tiles = re.search(r"tile_indexes\(\[([^\]]*)\]\)", line)
            assert dma_sym
            view.dmas.append(
                {
                    "sym": dma_sym.group(1),
                    "section": current,
                    "index": index_of(line),
                    "links": bool(re.search(r" links\(", line)),
                    "input": re.search(r"input\((@[^)]*)\)", line).group(1),  # type: ignore[union-attr]
                    "outputs": re.findall(
                        r"@[\w.]+::@[\w\"/.]+",
                        re.search(r"outputs\(\[([^\]]*)\]\)", line).group(1),  # type: ignore[union-attr]
                    ),
                    "waits": int_list(re.search(r"waits\(\[([^\]]*)\]\)", line).group(1)),  # type: ignore[union-attr]
                    "updates": int_list(re.search(r"updates\(\[([^\]]*)\]\)", line).group(1)),  # type: ignore[union-attr]
                    "start_after": int(re.search(r"start_after\((\d+)\)", line).group(1)),  # type: ignore[union-attr]
                    "clean_after": int(re.search(r"clean_after\((\d+)\)", line).group(1)),  # type: ignore[union-attr]
                    "out_of_order": "is_out_of_order" in line,
                    "hwp_id": "dma_hwp_id" in line,
                    "descriptor": (
                        {
                            k: int(v)
                            for k, v in re.findall(r"(\w+) = (-?\d+)", desc.group(1))
                        }
                        if desc
                        else None
                    ),
                    "tile_indexes": ints(tiles.group(1)) if tiles else None,
                }
            )
            continue
        m = re.search(r"VPUIPDPU\.(DPUInvariant|DPUVariant) @(\w+)(.*)", line)
        if m:
            kind, sym, rest = m.groups()
            attrs = dict(
                re.findall(r"(\w+) = (@[\w.:@\"/]+|#[\w.<>]+|![\w.<>:]+)", rest)
            )
            block = {
                "sym": sym,
                "section": current,
                "index": index_of(attrs.get("task_index") or rest),
                "attrs": attrs,
                "next_link": "nextLink(" in rest,
                "invariant_ref": (
                    re.search(r"invariant\((@[^)]*)\)", rest).group(1)  # type: ignore[union-attr]
                    if kind == "DPUVariant"
                    else None
                ),
            }
            (view.invariants if kind == "DPUInvariant" else view.variants).append(block)
            continue
        if block is None:
            continue
        m = re.search(r"VPUIPDPU\.IDUKernel kernel_x\((\d+)\) kernel_y\((\d+)\)", line)
        if m:
            block["kernel"] = (int(m.group(1)), int(m.group(2)))
        m = re.search(r"VPUIPDPU\.IDUStride stride_x\((\d+)\) stride_y\((\d+)\)", line)
        if m:
            block["stride"] = (int(m.group(1)), int(m.group(2)))
        m = re.search(
            r"VPUIPDPU\.IDUInActivations in_activations\(%\w+ : memref<([\dx]+)x", line
        )
        if m:
            block["in_shape"] = [int(v) for v in m.group(1).split("x")]
        if "VPUIPDPU.IDUInputLayerCfg" in line:
            block["input_layer_cfg"] = True
        m = re.search(
            r"VPUIPDPU\.ODUOutTensorSize dim_x\((\d+)\) dim_y\((\d+)\) dim_z\((\d+)\)",
            line,
        )
        if m:
            block["out_size"] = tuple(int(v) for v in m.groups())
        if "VPUIPDPU.ODUCfg" in line:
            block["odu_cfg"] = True
        m = re.search(
            r"VPUIPDPU\.BarrierCfg waits\(\[([^\]]*)\]\) updates\(\[([^\]]*)\]\) "
            r"start_after\((\d+)\) clean_after\((\d+)\)",
            line,
        )
        if m:
            block["waits"] = int_list(m.group(1))
            block["updates"] = int_list(m.group(2))
            block["start_after"] = int(m.group(3))
            block["clean_after"] = int(m.group(4))
        m = re.search(
            r"VPUIPDPU\.DPUGroup invariantIdx\(([^)]*)\) variantCount\((\d+)\)(.*)",
            line,
        )
        if m:
            block["group"] = {
                "invariant": index_of(m.group(1)),
                "count": int(m.group(2)),
                "first": "isFirstVariant" in m.group(3),
                "last": "isLastVariant" in m.group(3),
            }
        if "VPUIPDPU.ForceInvRead" in line:
            block["force_inv_read"] = True
        m = re.search(
            r"VPUIPDPU\.IDUWorkloadSet start_x\((\d+)\) start_y\((\d+)\) start_z\((\d+)\) "
            r"size_x\((\d+)\) size_y\((\d+)\) size_z\((\d+)\)",
            line,
        )
        if m:
            block["workload"] = tuple(int(v) for v in m.groups())
        m = re.search(
            r"VPUIPDPU\.IDUWeightSet weight_start\((\d+)\) weight_num\((\d+)\) weight_size\((\d+)\)",
            line,
        )
        if m:
            block["weights"] = tuple(int(v) for v in m.groups())
        m = re.search(
            r"VPUIPDPU\.IDUPadding pad_count\(<left = (\d+) : i64, right = (\d+) : i64, "
            r"top = (\d+) : i64, bottom = (\d+) : i64>\)",
            line,
        )
        if m:
            left, right, top, bottom = (int(v) for v in m.groups())
            block["padding"] = {"up": top, "left": left, "down": bottom, "right": right}
        m = re.search(
            r"VPUIPDPU\.ODUOutSubtensor begin_coord_x\((\d+)\) begin_coord_y\((\d+)\) "
            r"begin_coord_z\((\d+)\) end_coord_x\((\d+)\) end_coord_y\((\d+)\) end_coord_z\((\d+)\)",
            line,
        )
        if m:
            block["subtensor"] = tuple(int(v) for v in m.groups())
    return view


# ---------------------------------------------------------------------------
# The blob, decoded by npu-objdump.
# ---------------------------------------------------------------------------


@dataclass
class Blob:
    raw: bytes
    inventory: dict[str, Any]
    decode: dict[str, Any]
    sections: dict[str, dict[str, Any]]
    descriptors: dict[tuple[str, int], dict[str, Any]]


def decode_blob(path: Path) -> Blob:
    proc = subprocess.run(
        [str(OBJDUMP), "--json", "--decode", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(proc.stdout)
    inv, dec = doc["inventory"], doc["decode"]
    if not dec["applied"]:
        raise SystemExit(f"{path.name}: decode refused: {dec['refusal']}")
    return Blob(
        path.read_bytes(),
        inv,
        dec,
        {s["name"]: s for s in inv["sections"]},
        {(d["section"], d["offset"]): d for d in dec["descriptors"]},
    )


def run_view_tool(lines: list[str]) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [str(VIEW_TOOL)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(out) != len(lines):
        raise SystemExit(
            f"descriptor_view gave {len(out)} results for {len(lines)} inputs"
        )
    return out


# ---------------------------------------------------------------------------
# One member.
# ---------------------------------------------------------------------------


@dataclass
class Fact:
    exercised: int = 0
    agreed: int = 0
    disagreements: list[str] = field(default_factory=list)

    def check(self, ok: bool, what: str) -> None:
        self.exercised += 1
        if ok:
            self.agreed += 1
        elif len(self.disagreements) < 20:
            self.disagreements.append(what)


class Member:
    def __init__(self, name: str) -> None:
        self.name = name
        self.blob = decode_blob(IR_DIR / f"{name}.blob")
        self.elf = parse_elf_ir((VIEW_DIR / f"{name}.elf.mlir").read_text("utf-8"))
        self.asm = parse_asm_ir((VIEW_DIR / f"{name}.asm.mlir").read_text("utf-8"))
        self.facts: dict[str, Fact] = defaultdict(Fact)
        self.tables = self.blob.decode["tables"]["descriptors"]
        self.symbol_value = {
            s["name"]: s["value"]
            for s in self.blob.decode["symbols"]
            if s["table"] == "symtab"
        }

    # -- helpers ------------------------------------------------------------

    def fields(self, kind: str, section: str, offset: int) -> dict[str, int]:
        d = self.blob.descriptors.get((section, offset))
        if d is None or d["kind"] != kind:
            raise KeyError(f"{self.name}: no {kind} descriptor at {section}+{offset}")
        values: dict[str, int] = d["fields"]
        return values

    def task_fields(self, kind: str, index: tuple[int, int, int]) -> dict[str, int]:
        stride = self.tables[kind]["bytes"]
        prefix = {
            "dpu_invariant": "task.dpu.invariant",
            "dpu_variant": "task.dpu.variant",
            "dma": "task.dma",
        }[kind]
        return self.fields(kind, f"{prefix}.{index[0]}.{index[1]}", index[2] * stride)

    def buffer(self, ref: str) -> dict[str, Any] | None:
        return self.asm.buffers.get(ref.lstrip("@").replace("::@", "::"))

    def task_buffer_offset(self, ref: str) -> int:
        return self.asm.task_buffers[ref.lstrip("@").replace("::@", "::")]

    def memory_of(self, ref: str) -> str:
        section = ref_section(ref)
        if section.startswith("buffer.CMX_NN") or section == "program.metadata.cmx":
            return "CMX"
        if section.startswith("reg."):
            return "Register"
        return "DDR"

    @staticmethod
    def mask_lo(ids: list[int]) -> int:
        return sum(1 << b for b in set(ids) if b < 64)

    @staticmethod
    def mask_hi(ids: list[int]) -> int:
        return sum(1 << (b - 64) for b in set(ids) if b >= 64)

    @staticmethod
    def tile_mask(tiles: list[int]) -> int:
        return sum(1 << (21 + t) for t in set(tiles))

    # -- the field comparison -----------------------------------------------

    def compare_descriptors(self) -> dict[str, Any]:
        ops = [d for d in self.elf.descriptors if d["op"] in KIND_OF_OP]
        lines = [f"{KIND_OF_OP[d['op']][1]} {d['hex']}" for d in ops]
        views = run_view_tool(lines)
        field_values: dict[str, dict[str, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        mismatches: list[str] = []
        layout_mismatches: set[str] = set()
        unexplained: list[dict[str, Any]] = []
        bytes_equal = 0
        compared = 0
        matched: set[tuple[str, int]] = set()
        for op, view in zip(ops, views, strict=True):
            kind = KIND_OF_OP[op["op"]][0]
            where = f"{op['section']}+{op['offset']} ({op['sym']})"
            if "error" in view:
                mismatches.append(f"{where}: descriptor_view: {view['error']}")
                continue
            try:
                decoded = self.fields(kind, op["section"], op["offset"])
            except KeyError as e:
                mismatches.append(str(e))
                continue
            matched.add((op["section"], op["offset"]))
            table = self.tables[kind]
            rows = {f"{r[0]}.{r[3]}": r for r in table["fields"]}
            seen = set()
            for reg in view["registers"]:
                for f in reg["fields"]:
                    key = f"{reg['name']}.{f['name']}"
                    seen.add(key)
                    row = rows.get(key)
                    if row is None:
                        layout_mismatches.add(
                            f"{kind}: {key} is not in npu-objdump's table"
                        )
                        continue
                    layout = (
                        reg["offset"],
                        reg["size"],
                        f["bit"],
                        f["width"],
                        f["type"],
                    )
                    if (row[1], row[2], row[4], row[5], row[6]) != layout:
                        layout_mismatches.add(f"{kind}: {key} {row[1:7]} vs {layout}")
                    compared += 1
                    field_values[kind][key].append(decoded[key])
                    if decoded[key] != f["value"]:
                        mismatches.append(
                            f"{where}: {key} npu-objdump {decoded[key]:#x}, compiler {f['value']:#x}"
                        )
            for key in rows:
                if key not in seen:
                    layout_mismatches.add(
                        f"{kind}: {key} is not in the compiler's descriptor"
                    )
            # The bytes in the blob against the IR's hex, and the set bits
            # no field covers.
            sec = self.blob.sections[op["section"]]
            start = sec["offset"] + op["offset"]
            raw = self.blob.raw[start : start + table["bytes"]]
            if raw == bytes.fromhex(op["hex"]):
                bytes_equal += 1
            else:
                mismatches.append(f"{where}: blob bytes differ from the IR's hex")
            covered = bytearray(table["bytes"])
            for r in table["fields"]:
                for bit in range(r[1] * 8 + r[4], r[1] * 8 + r[4] + r[5]):
                    covered[bit // 8] |= 1 << (bit % 8)
            for i, (b, c) in enumerate(zip(raw, covered, strict=True)):
                if b & ~c & 0xFF:
                    unexplained.append(
                        {
                            "section": op["section"],
                            "descriptor_offset": op["offset"],
                            "byte": i,
                            "bits": f"{b & ~c & 0xFF:#04x}",
                        }
                    )
        unmatched = sorted(
            f"{s}+{o}" for (s, o) in self.blob.descriptors if (s, o) not in matched
        )
        return {
            "descriptors_in_ir": len(ops),
            "descriptors_decoded": len(self.blob.descriptors),
            "decoded_without_ir_op": unmatched,
            "fields_compared": compared,
            "field_mismatches": mismatches,
            "layout_mismatches": sorted(layout_mismatches),
            "descriptors_bytes_equal": bytes_equal,
            "unexplained_bits": unexplained,
            "_values": field_values,
        }

    # -- sections, symbols, relocations -------------------------------------

    def compare_structure(self) -> dict[str, Any]:
        problems: list[str] = []
        for name, sec in self.elf.sections.items():
            blob = self.blob.sections.get(name)
            if blob is None:
                problems.append(f"section {name}: not in the blob")
                continue
            self.facts["ELF-01"].check(
                blob["type"] == sec.type,
                f"{name}: type {blob['type']:#x}, IR {sec.type:#x}",
            )
            # ELF-02: the NE writer ORs SHF_INFO_LINK into every relocation
            # section's flags (relocation_section.cpp:54).
            want = sec.flags | (
                SHF_INFO_LINK if sec.type == SECTION_TYPES["SHT_RELA"] else 0
            )
            self.facts["ELF-02"].check(
                blob["flags"] == want,
                f"{name}: flags {blob['flags']:#x}, expected {want:#x} (IR {sec.flags:#x})",
            )
        blob_symbols = {(s["table"], s["name"]): s for s in self.blob.decode["symbols"]}
        for s in self.elf.symbols:
            b = blob_symbols.get((s["table"], s["name"]))
            if b is None:
                problems.append(f"symbol {s['table']}:{s['name']}: not in the blob")
                continue
            for key in ("type", "size", "value", "section"):
                if b[key] != s[key]:
                    problems.append(f"symbol {s['name']}: {key} {b[key]}, IR {s[key]}")
        ir_relocs = sorted(
            (r["section"], r["offset"], r["symbol"], r["type_name"], r["addend"])
            for r in self.elf.relocations
        )
        blob_relocs = sorted(
            (r["section"], r["offset"], r["symbol"], r["type_name"], r["addend"])
            for r in self.blob.decode["relocations"]
        )
        for r in self.blob.decode["relocations"]:
            ir_type = next(
                (
                    x["type_name"]
                    for x in self.elf.relocations
                    if (x["section"], x["offset"]) == (r["section"], r["offset"])
                ),
                None,
            )
            if ir_type is not None:
                self.facts["ELF-05"].check(
                    r["type_name"] == ir_type,
                    f"{r['section']}+{r['offset']}: type {r['type']} named {r['type_name']}, IR {ir_type}",
                )
        if ir_relocs != blob_relocs:
            only_ir = sorted(set(ir_relocs) - set(blob_relocs))[:10]
            only_blob = sorted(set(blob_relocs) - set(ir_relocs))[:10]
            problems.append(
                f"relocations differ: only in IR {only_ir}, only in blob {only_blob}"
            )
        if self.blob.inventory["compatibility"]["string"] != self.elf.compatibility:
            problems.append("compatibility string differs from the IR")
        return {
            "sections_in_ir": len(self.elf.sections),
            "symbols_in_ir": len(self.elf.symbols),
            "relocations_in_ir": len(ir_relocs),
            "relocations_in_blob": len(blob_relocs),
            "problems": problems,
        }

    # -- the notes' facts ---------------------------------------------------

    def check_facts(self, compiler_view: dict[str, Any]) -> None:
        f = self.facts
        compat = self.blob.inventory["compatibility"]["fields"]
        route = compiler_view["members"].get(self.name, {})
        route_ok = bool(route.get("ok")) and bool(
            route.get("comparison", {}).get("elf_equal_apart_from_compiler_hash")
        )
        f["PLAT-01"].check(
            compat.get("npu") == "5010" and route_ok, "npu=5010 and route"
        )
        f["PLAT-02"].check(route_ok, "the route reproduced the blob")
        f["PLAT-03"].check(route_ok, "FWLM options reproduced the blob")
        cmx_tiles = {
            c["tile"] for c in self.blob.decode["cmx"] if c["tile"] is not None
        }
        f["PLAT-04"].check(
            compat.get("t") == "3" and cmx_tiles <= {0, 1, 2}, f"t={compat.get('t')}"
        )
        ports = {
            int(n.split(".")[2])
            for n in self.blob.sections
            if n.startswith("task.dma.")
        }
        f["PLAT-05"].check(ports <= {0, 1}, f"DMA ports {sorted(ports)}")
        miv = [n for n in self.blob.inventory["notes"] if n["name"] == "MIV"]
        miv_ok = bool(miv) and bytes.fromhex(miv[0]["desc_hex"])[4:16] == bytes.fromhex(
            "0b0000000d00000000000000"
        )
        f["PLAT-06"].check(miv_ok and compat.get("mi") == "11.13.0", "MIV note 11.13.0")

        self.check_elf_facts()
        self.check_cmx_facts()
        self.check_barrier_facts()
        self.check_dpu_facts()
        self.check_dma_facts()

    def check_elf_facts(self) -> None:
        f = self.facts
        for kind, tasks in (
            ("task.dma", self.asm.dmas),
            ("task.dpu.invariant", self.asm.invariants),
            ("task.dpu.variant", self.asm.variants),
        ):
            for t in tasks:
                tile, lst, _ = t["index"]
                f["ELF-03"].check(
                    t["section"] == f"{kind}.{tile}.{lst}"
                    and t["section"] in self.blob.sections,
                    f"{t['sym']} in {t['section']}",
                )
        f["ELF-03"].check(
            ("program.managedBarrier" in self.blob.sections) == bool(self.asm.barriers),
            "program.managedBarrier",
        )
        for d in self.asm.dmas:
            port, lst, _ = d["index"]
            reads_cmx = self.memory_of(d["input"]) == "CMX"
            f["ELF-04"].check(
                lst == (1 if reads_cmx else 0),
                f"{d['sym']}: list {lst}, input {d['input']}",
            )
        relocs = self.blob.decode["relocations"]
        values = {
            (s["table"], s["name"]): s["value"] for s in self.blob.decode["symbols"]
        }
        cmx_used = any(self.memory_of(d["input"]) == "CMX" for d in self.asm.dmas)
        for r in relocs:
            if cmx_used:
                f["ELF-06"].check(
                    values[(r["symbol_table"], r["symbol"])] == 0,
                    f"{r['section']}+{r['offset']}: symbol {r['symbol']} has a value",
                )
        if not relocs and cmx_used:
            f["ELF-06"].check(True, "no relocations at all")
        by_place = {(r["target"], r["offset"]): r for r in relocs}
        for d in self.asm.dmas:
            tile, lst, i = d["index"]
            section = f"task.dma.{tile}.{lst}"
            base = i * 224
            src = by_place.get((section, base + 40))
            dst = by_place.get((section, base + 48))
            link = by_place.get((section, base + 0))
            if self.memory_of(d["input"]) == "DDR":
                f["ELF-07"].check(
                    src is not None and src["type_name"] == "R_VPU_64",
                    f"{d['sym']}: DDR input, src relocation {src}",
                )
            else:
                f["ELF-07"].check(
                    src is None, f"{d['sym']}: CMX input has an emitted relocation"
                )
            out = d["outputs"][0]
            if self.memory_of(out) == "DDR":
                f["ELF-07"].check(
                    dst is not None and dst["type_name"] == "R_VPU_64",
                    f"{d['sym']}: DDR output, dst relocation {dst}",
                )
            else:
                f["ELF-07"].check(
                    dst is None, f"{d['sym']}: non-DDR output has an emitted relocation"
                )
            if d["links"]:
                f["ELF-07"].check(
                    link is not None and link["type_name"] == "R_VPU_64",
                    f"{d['sym']}: link relocation {link}",
                )
        if self.asm.invariants or self.asm.variants:
            f["ELF-08"].check(
                not any(n.startswith("rela.task.dpu.") for n in self.blob.sections),
                "a rela.task.dpu section exists",
            )
        entry = [s for s in self.blob.decode["symbols"] if s["name"] == "entry"]
        f["ELF-09"].check(len(entry) == 1 and entry[0]["type"] == 10, f"entry {entry}")
        miv = [n for n in self.blob.inventory["notes"] if n["name"] == "MIV"]
        f["ELF-10"].check(len(miv) == 1 and miv[0]["type"] == 0xA000, f"MIV {miv}")
        compat = self.blob.inventory["compatibility"]["string"]
        f["ELF-11"].check(
            re.fullmatch(
                r"compiler=\d+\.\d+;npu=\w+;t=\d+;elf=\d+\.\d+\.\d+;mi=\d+\.\d+\.\d+",
                compat,
            )
            is not None
            and compat == self.elf.compatibility,
            compat,
        )
        for sec in self.blob.inventory["sections"]:
            name = sec["name"]
            if name.startswith("buffer.CMX_NN.") or name == "program.metadata.cmx":
                want = 0x8AAAAAAD if name.startswith("buffer.") else 0x8AAAAAAC
                syms = [
                    s
                    for s in self.blob.decode["symbols"]
                    if s["section"] == name and s["type"] == 3
                ]
                f["ELF-12"].check(
                    sec["type"] == want and not sec["in_file"] and len(syms) == 1,
                    f"{name}: type {sec['type']:#x}, in file {sec['in_file']}, {len(syms)} symbols",
                )
            if name in ("symtab.io.NetworkInput", "symtab.io.NetworkOutput"):
                want = 0x300000 if name.endswith("Input") else 0x500000
                f["ELF-12"].check(
                    sec["flags"] == want, f"{name}: flags {sec['flags']:#x}"
                )

    def check_cmx_facts(self) -> None:
        f = self.facts
        meta_size, meta_offset = self.asm.reserved.get(
            "CMXMetadataReservedMemory", (0, 0)
        )
        for c in self.blob.decode["cmx"]:
            if c["section"].startswith("buffer.CMX_NN."):
                f["CMX-02"].check(
                    c["symbol_value"] == WORKSPACE
                    and c["symbol_size"] == self.asm.cmx_size,
                    f"{c['section']}: {c['symbol_value']:#x} size {c['symbol_size']}",
                )
                f["CMX-04"].check(
                    c["symbol_size"] == 1571840 and self.asm.cmx_size == 1571840,
                    f"{c['section']}: size {c['symbol_size']}, IR {self.asm.cmx_size}",
                )
            elif c["section"] == "program.metadata.cmx":
                f["CMX-03"].check(
                    c["symbol_value"] == WORKSPACE + meta_offset
                    and c["symbol_size"] == meta_size,
                    f"metadata {c['symbol_value']:#x} size {c['symbol_size']}, IR offset "
                    f"{meta_offset} size {meta_size}",
                )
        stacks = self.asm.reserved.get("CMXStackFramesReservedMemory")
        f["CMX-05"].check(
            stacks == (2 * 7 * 1024 + 1024, 0)
            and (meta_size, meta_offset) == (81 * 1024, 15360),
            f"stacks {stacks}, metadata {(meta_size, meta_offset)}",
        )
        f["CMX-06"].check(
            self.asm.reserved.get("ActShaveProfilingReservedMemory", (0, 0))[0] == 512
            and self.asm.reserved.get("DpuProfilingReservedMemory", (0, 0))[0] == 1024,
            f"profiling {self.asm.reserved}",
        )
        # CMX-01 and CMX-07 through the DMA source addresses: a CMX buffer's
        # address is base + offset with its tile's bit.
        for d in self.asm.dmas:
            buf = self.buffer(d["input"])
            if buf is None or buf["memory"] != "CMX_NN":
                continue
            fields = self.task_fields("dma", d["index"])
            src = fields["dma_src_addr.dma_src"]
            f["CMX-01"].check(
                src & ~B21_B26 == CMX_BASE + buf["offset"],
                f"{d['sym']}: dma_src {src:#x}, buffer offset {buf['offset']}",
            )
            f["CMX-07"].check(
                src & B21_B26 == self.tile_mask([buf["index"]]),
                f"{d['sym']}: dma_src {src:#x}, tile {buf['index']}",
            )
        for d in self.asm.dmas:
            if (
                self.memory_of(d["input"]) == "DDR"
                and self.buffer(d["input"]) is not None
            ):
                fields = self.task_fields("dma", d["index"])
                f["CMX-07"].check(
                    fields["dma_src_addr.dma_src"] & B21_B26 == 0,
                    f"{d['sym']}: DDR source with tile bits",
                )
        for inv in self.asm.invariants:
            fields = self.task_fields("dpu_invariant", inv["index"])
            buf = self.buffer(inv["attrs"]["input"])
            if buf is None:
                continue
            f["CMX-08"].check(
                fields["act_offset1.act_offset1"]
                == (WORKSPACE + buf["offset"]) & LO_21,
                f"{inv['sym']}: act_offset1 {fields['act_offset1.act_offset1']:#x}, offset {buf['offset']}",
            )
        for inv in self.asm.invariants:
            f["CMX-09"].check(
                inv["section"].startswith("task.dpu.invariant.")
                and self.blob.sections[inv["section"]]["in_file"]
                and any(
                    self.memory_of(d["input"]) == "DDR"
                    and ref_section(d["input"]) == inv["section"]
                    and ref_section(d["outputs"][0]) == "program.metadata.cmx"
                    for d in self.asm.dmas
                ),
                f"{inv['sym']}: no DMA copies {inv['section']} into CMX metadata",
            )

    def check_barrier_facts(self) -> None:
        f = self.facts
        descs = sorted(
            (
                d
                for d in self.blob.decode["descriptors"]
                if d["kind"] == "managed_barrier"
            ),
            key=lambda d: d["offset"],
        )
        f["BAR-01"].check(
            len(descs) == len(self.asm.barriers)
            and all(b["index"][2] == i for i, b in enumerate(self.asm.barriers)),
            f"{len(descs)} entries, {len(self.asm.barriers)} barriers",
        )
        for b, d in zip(self.asm.barriers, descs, strict=False):
            v = d["fields"]
            want = {
                "tb_next_same_id.tb_next_same_id": b["next_same_id"] & 0xFFFFFFFF,
                "tb_producer_count.tb_producer_count": b["producers"],
                "tb_consumer_count.tb_consumer_count": b["consumers"],
                "tb_real_id.tb_real_id": b["id"],
                "tb_work_item_idx.tb_work_item_idx": b["work_item"] or 0,
                "tb_enqueue_count.tb_enqueue_count": (
                    b["work_item_count"] if b["work_item"] is not None else 0
                ),
            }
            for key, value in want.items():
                f["BAR-02"].check(
                    v[key] == value, f"{b['sym']}: {key} {v[key]}, IR {value}"
                )
        for d in self.asm.dmas:
            v = self.task_fields("dma", d["index"])
            for key, value in (
                (
                    "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
                    self.mask_lo(d["waits"]),
                ),
                (
                    "dma_barrier_cons_mask_upper.dma_barrier_cons_mask_upper",
                    self.mask_hi(d["waits"]),
                ),
                (
                    "dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower",
                    self.mask_lo(d["updates"]),
                ),
                (
                    "dma_barrier_prod_mask_upper.dma_barrier_prod_mask_upper",
                    self.mask_hi(d["updates"]),
                ),
                ("dma_barriers_sched.start_after_", d["start_after"]),
                ("dma_barriers_sched.clean_after_", d["clean_after"]),
            ):
                ok = v[key] == value
                f["BAR-04"].check(ok, f"{d['sym']}: {key} {v[key]:#x}, IR {value:#x}")
                if "mask" in key:
                    f["BAR-03"].check(ok, f"{d['sym']}: {key}")
        for inv in self.asm.invariants:
            if "waits" not in inv:
                continue
            v = self.task_fields("dpu_invariant", inv["index"])
            group, mask = reduce_wait_mask(self.mask_lo(inv["waits"]))
            for key, value in (
                (
                    "barriers_wait_mask_lo_.barriers_wait_mask_lo_",
                    self.mask_lo(inv["waits"]),
                ),
                (
                    "barriers_wait_mask_hi_.barriers_wait_mask_hi_",
                    self.mask_hi(inv["waits"]),
                ),
                (
                    "barriers_post_mask_lo_.barriers_post_mask_lo_",
                    self.mask_lo(inv["updates"]),
                ),
                (
                    "barriers_post_mask_hi_.barriers_post_mask_hi_",
                    self.mask_hi(inv["updates"]),
                ),
                ("barriers_group_mask_.group_", group),
                ("barriers_group_mask_.mask_", mask),
                ("barriers_sched_.start_after_", inv["start_after"]),
                ("barriers_sched_.clean_after_", inv["clean_after"]),
            ):
                ok = v[key] == value
                f["BAR-05"].check(ok, f"{inv['sym']}: {key} {v[key]:#x}, IR {value:#x}")
                if "mask_lo" in key or "mask_hi" in key:
                    f["BAR-03"].check(ok, f"{inv['sym']}: {key}")
        for var in self.asm.variants:
            if "waits" not in var or "group" not in var:
                continue
            v = self.task_fields("dpu_variant", var["index"])
            g = var["group"]
            first = g["first"] or g["count"] == 1
            last = g["last"] or g["count"] == 1
            waits = var["waits"] if first else []
            updates = var["updates"] if last else []
            for key, value in (
                ("cbarrier_lo.cbarrier_lo", self.mask_lo(waits)),
                ("cbarrier_hi.cbarrier_hi", self.mask_hi(waits)),
                ("pbarrier_lo.pbarrier_lo", self.mask_lo(updates)),
                ("pbarrier_hi.pbarrier_hi", self.mask_hi(updates)),
            ):
                ok = v[key] == value
                f["BAR-06"].check(ok, f"{var['sym']}: {key} {v[key]:#x}, IR {value:#x}")
                f["BAR-03"].check(ok, f"{var['sym']}: {key}")

    def check_dpu_facts(self) -> None:
        f = self.facts
        for inv in self.asm.invariants:
            v = self.task_fields("dpu_invariant", inv["index"])
            sym = inv["sym"]
            if "kernel" in inv:
                kx, ky = inv["kernel"]
                f["INV-01"].check(
                    (v["kernel_pad_cfg.kernel_x"], v["kernel_pad_cfg.kernel_y"])
                    == (kx, ky),
                    f"{sym}: kernel {v['kernel_pad_cfg.kernel_x']}x{v['kernel_pad_cfg.kernel_y']}, IR {kx}x{ky}",
                )
            if "stride" in inv:
                sx, sy = inv["stride"]
                want_y = (sy - 1, 1) if sx != sy else (0, 0)
                got: tuple[int, ...] = (
                    v["tensor_mode.stride"],
                    v["kernel_pad_cfg.stride_y"],
                    v["kernel_pad_cfg.stride_y_en"],
                )
                f["INV-02"].check(
                    got == (sx - 1, *want_y), f"{sym}: {got}, IR stride {sx},{sy}"
                )
            if "in_shape" in inv:
                _, c, h, w = inv["in_shape"]
                got = (
                    v["tensor_size0.tensor_size_x"],
                    v["tensor_size0.tensor_size_y"],
                    v["tensor_size1.tensor_size_z"],
                )
                f["INV-03"].check(got == (w, h, c), f"{sym}: {got}, IR WHC {(w, h, c)}")
            if "out_size" in inv:
                x, y, z = inv["out_size"]
                got = (
                    v["te_dim1.te_dim_x"],
                    v["te_dim0.te_dim_y"],
                    v["te_dim0.te_dim_z"],
                )
                f["INV-04"].check(
                    got == (x - 1, y - 1, z - 1), f"{sym}: {got}, IR {(x, y, z)}"
                )
            f["INV-05"].check(
                v["nvar_tag.nvar_tag"] == inv["index"][2] + 1,
                f"{sym}: nvar_tag {v['nvar_tag.nvar_tag']}",
            )
            if "group" in inv:
                f["INV-05"].check(
                    v["variant_count_.variant_count_"] == inv["group"]["count"],
                    f"{sym}: variant_count_ {v['variant_count_.variant_count_']}",
                )
            fixed = {
                "cmx_slice0_low_addr.cmx_slice0_low_addr": 0x4000000,
                "cmx_slice1_low_addr.cmx_slice1_low_addr": 0x4000000,
                "cmx_slice2_low_addr.cmx_slice2_low_addr": 0x4000000,
                "cmx_slice3_low_addr.cmx_slice3_low_addr": 0x4000000,
                "cmx_slice_size.cmx_slice_size": 0x18000,
            }
            for key, value in fixed.items():
                f["INV-06"].check(v[key] == value, f"{sym}: {key} {v[key]:#x}")
            if inv.get("odu_cfg"):
                for key, value in {
                    "odu_cfg.wcb_bypass": 0,
                    "z_config.addr_format_sel": 1,
                    "kernel_pad_cfg.rst_ctxt": 1,
                    "base_offset_a.base_offset_a": 0x200,
                }.items():
                    f["INV-07"].check(v[key] == value, f"{sym}: {key} {v[key]:#x}")
            buf = self.buffer(inv["attrs"].get("input", ""))
            if buf is not None:
                offset = (WORKSPACE + buf["offset"]) & LO_21
                eltwise = "ELTWISE" in inv["attrs"].get("nce_task_type", "")
                for n in (1, 2, 3) if eltwise else (0, 1, 2, 3):
                    key = f"act_offset{n}.act_offset{n}"
                    f["INV-08"].check(
                        v[key] == offset,
                        f"{sym}: {key} {v[key]:#x}, offset {offset:#x}",
                    )
                if eltwise:
                    f["INV-08"].check(
                        v["tensor_start.tensor_start"] == offset >> 4,
                        f"{sym}: tensor_start {v['tensor_start.tensor_start']:#x}, offset {offset:#x}",
                    )
        meta = self.symbol_value.get("elfsym.program.metadata.cmx", 0)
        for var in self.asm.variants:
            v = self.task_fields("dpu_variant", var["index"])
            sym = var["sym"]
            f["VAR-01"].check(
                v["invar_ptr.var_tag"] == var["index"][2] % 65535 + 1,
                f"{sym}: var_tag {v['invar_ptr.var_tag']}",
            )
            g = var.get("group")
            if g is not None:
                fixed = {
                    "dpu_cfg.workload_start_odu": 1,
                    "dpu_cfg.workload_start_idu": 1,
                    "dpu_cfg.workload_idu_auto_upd_0": 1,
                    "offset_addr.wt_swizzle_sel": 1,
                    "offset_addr.noc_clk_en": 1,
                    "dpu_cfg.workload_prm_sel": 0,
                    "var_cfg.invar_lptr_force": int(
                        g["first"] or var.get("force_inv_read", False)
                    ),
                    # VAR-02: the IR attribute alone (NPUReg50XX dpu_variant_rewriter.cpp:66),
                    # which VPUIPDPU sets only in groups of more than one variant.
                    "dpu_cfg.workload_odu_auto_upd": int(g["last"]),
                }
                for key, value in fixed.items():
                    f["VAR-02"].check(
                        v[key] == value, f"{sym}: {key} {v[key]}, expected {value}"
                    )
                tile = g["invariant"][0]
                f["VAR-03"].check(
                    v["invariant_index_.invariant_index_"] == g["invariant"][2],
                    f"{sym}: invariant_index_ {v['invariant_index_.invariant_index_']}",
                )
                if var["invariant_ref"]:
                    address = meta + self.task_buffer_offset(var["invariant_ref"])
                    want = (address & ~B21_B26) | self.tile_mask([tile])
                    f["VAR-03"].check(
                        v["invariant_.invariant_"] == want,
                        f"{sym}: invariant_ {v['invariant_.invariant_']:#x}, expected {want:#x}",
                    )
                    want_ptr = ((address & LO_21) >> 5) & 0xFFFF
                    f["VAR-04"].check(
                        v["invar_ptr.invar_ptr"] == want_ptr,
                        f"{sym}: invar_ptr {v['invar_ptr.invar_ptr']:#x}, expected {want_ptr:#x}",
                    )
            if "workload" in var:
                sx, sy, sz, wx, wy, wz = var["workload"]
                got = tuple(
                    v[k]
                    for k in (
                        "workload_start0.workload_start_x",
                        "workload_start0.workload_start_y",
                        "workload_start1.workload_start_z",
                        "workload_size0.workload_size_x",
                        "workload_size0.workload_size_y",
                        "workload_size1.workload_size_z",
                    )
                )
                want = (sx, sy, sz, wx, wy, -(-wz // 16) * 16)
                f["VAR-05"].check(got == want, f"{sym}: {got}, expected {want}")
            if "padding" in var:
                p = var["padding"]
                got = tuple(
                    v[f"workload_size1.pad_count_{k}"]
                    for k in ("up", "left", "down", "right")
                )
                want = (p["up"], p["left"], p["down"], p["right"])
                f["VAR-06"].check(got == want, f"{sym}: padding {got}, expected {want}")
            if "weights" in var:
                _, num, size = var["weights"]
                got = (v["weight_size.weight_size"], v["weight_num.weight_num"])
                want = (size, -(-num // 16) * 16)
                f["VAR-07"].check(got == want, f"{sym}: {got}, expected {want}")
            if "subtensor" in var:
                bx, by, bz, ex, ey, ez = var["subtensor"]
                got = tuple(
                    v[k]
                    for k in (
                        "te_beg1.te_beg_x",
                        "te_beg0.te_beg_y",
                        "te_beg0.te_beg_z",
                        "te_end1.te_end_x",
                        "te_end0.te_end_y",
                        "te_end0.te_end_z",
                    )
                )
                f["VAR-08"].check(got == (bx, by, bz, ex, ey, ez), f"{sym}: {got}")
            f["VAR-09"].check(
                v["var_cfg.next_sram_job_valid"] == int(var["next_link"]),
                f"{sym}: next_sram_job_valid {v['var_cfg.next_sram_job_valid']}",
            )

    def check_dma_facts(self) -> None:
        f = self.facts
        for d in self.asm.dmas:
            v = self.task_fields("dma", d["index"])
            sym = d["sym"]
            fixed = {
                "dma_cfg_fields.dma_cfg_fields_barrier_en": 1,
                "dma_cfg_fields.dma_cfg_fields_atp_en": 1,
                "dma_cfg_fields.dma_cfg_fields_src_burst_length": 15,
                "dma_cfg_fields.dma_cfg_fields_dst_burst_length": 15,
                "dma_cfg_fields.dma_cfg_fields_arb_qos": 255,
                "dma_cfg_fields.dma_cfg_fields_hwp_id_en": 1,
            }
            if not d["hwp_id"]:
                fixed["dma_cfg_fields.dma_cfg_fields_hwp_skip"] = 1
            for key, value in fixed.items():
                f["DMA-01"].check(v[key] == value, f"{sym}: {key} {v[key]}")
            f["DMA-02"].check(
                v["dma_cfg_fields.dma_cfg_fields_ord"] == int(not d["out_of_order"]),
                f"{sym}: ord {v['dma_cfg_fields.dma_cfg_fields_ord']}, out of order {d['out_of_order']}",
            )
            desc = d["descriptor"]
            if desc is not None:
                if desc["numPlanes"] > 1:
                    want = 2
                elif (
                    desc["srcWidth"] == desc["srcStride"]
                    and desc["dstWidth"] == desc["dstStride"]
                ):
                    want = 0
                else:
                    want = 1
                got = v["dma_cfg_fields.dma_cfg_fields_num_dim"]
                f["DMA-03"].check(
                    got == want, f"{sym}: num_dim {got}, expected {want} from {desc}"
                )
            src = v["dma_src_addr.dma_src"]
            buf = self.buffer(d["input"])
            src_tiles = (
                self.tile_mask([buf["index"]])
                if buf and buf["memory"] == "CMX_NN"
                else 0
            )
            f["DMA-04"].check(
                src & B21_B26 == src_tiles,
                f"{sym}: dma_src {src:#x}, expected tile bits {src_tiles:#x}",
            )
            dst = v["dma_dst_addr.dma_dst"]
            if self.memory_of(d["outputs"][0]) != "Register":
                tiles = self.tile_mask(d["tile_indexes"]) if d["tile_indexes"] else 0
                f["DMA-05"].check(
                    dst & B21_B26 == tiles,
                    f"{sym}: dma_dst {dst:#x}, tile indexes {d['tile_indexes']}",
                )
            if d["links"]:
                link = v["dma_link_address.dma_link_address"]
                f["DMA-06"].check(
                    link & B21_B26 == 0,
                    f"{sym}: link {link:#x} has tile bits though the next DMA is in DDR",
                )
            width_zero = (
                v["dma_width.dma_width_src"] == 0 and v["dma_width.dma_width_dst"] == 0
            )
            f["DMA-07"].check(
                v["dma_cfg_fields.dma_cfg_fields_memset_en"] == int(width_zero),
                f"{sym}: memset_en {v['dma_cfg_fields.dma_cfg_fields_memset_en']}, widths zero {width_zero}",
            )


def reduce_wait_mask(mask: int) -> tuple[int, int]:
    """BAR-05: the wait mask as one 8-barrier group, numbered from 1."""
    group = 0
    value = 0
    number = 1
    while mask:
        if mask & 0xFF:
            if group:
                return 0, 0
            group, value = number, mask & 0xFF
        mask >>= 8
        number += 1
    return group, value


# ---------------------------------------------------------------------------
# Statuses and the notes.
# ---------------------------------------------------------------------------

FACT_RE = re.compile(r"^\| ((?:PLAT|ELF|CMX|BAR|INV|VAR|DMA)-\d\d) \|")
FIELD_ROW_RE = re.compile(
    r"^\| ((?:INV|VAR|DMA|BAR)-F\d{3}) \| `(\w+)` \| \S+ \| \d+ \| `(\w+)` \|"
)


def members_phrase(names: list[str], all_names: list[str]) -> str:
    if names == all_names and len(all_names) == 7:
        return "all seven"
    return ", ".join(SHORT[n] for n in names)


def note_rows() -> tuple[list[str], dict[str, tuple[str, str]]]:
    facts: list[str] = []
    fields: dict[str, tuple[str, str]] = {}
    for line in NOTES.read_text("utf-8").splitlines():
        m = FACT_RE.match(line)
        if m:
            facts.append(m.group(1))
        m = FIELD_ROW_RE.match(line)
        if m:
            fields[m.group(1)] = (m.group(2), m.group(3))
    return facts, fields


def update_fact_status(status: dict[str, str]) -> None:
    lines = NOTES.read_text("utf-8").split("\n")
    for i, line in enumerate(lines):
        m = FACT_RE.match(line)
        if m and m.group(1) in status:
            head, _, _ = line.rstrip().rstrip("|").rpartition("|")
            lines[i] = f"{head}| {status[m.group(1)]} |"
    NOTES.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iter_rows(tables: dict[str, Any]) -> Iterator[tuple[str, str, str, str]]:
    for kind, table in tables.items():
        if kind not in PREFIX:
            # A program structure N3 added (ADR 0066); its rows are checked
            # by scripts/n3_reference.py, not by the N1 cross-check.
            continue
        for i, row in enumerate(table["fields"], start=1):
            yield f"{PREFIX[kind]}-F{i:03d}", kind, row[0], row[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-notes", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    for path in (OBJDUMP, VIEW_TOOL, IR_DIR, VIEW_DIR):
        if not path.exists():
            raise SystemExit(f"{path} not found")
    reproduce = json.loads(
        (REPO / "experiments" / "n1" / "reproduce.json").read_text("utf-8")
    )
    compiler_view = json.loads(
        (REPO / "experiments" / "n1" / "compiler-view.json").read_text("utf-8")
    )
    agreeing: list[str] = reproduce["summary"]["agreeing"]
    note_facts, note_fields = note_rows()

    results: dict[str, Any] = {}
    fact_by_member: dict[str, dict[str, Fact]] = {}
    values: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    mismatched_keys: set[str] = set()
    member_descriptors: dict[str, list[dict[str, Any]]] = {}
    tables: dict[str, Any] = {}
    for name in agreeing:
        member = Member(name)
        blob_sha = sha256_file(IR_DIR / f"{name}.blob")
        if blob_sha != reproduce["members"][name]["installed_blob_sha256"]:
            raise SystemExit(f"{name}: the blob is not the one Stage B compared")
        descriptors = member.compare_descriptors()
        structure = member.compare_structure()
        member.check_facts(compiler_view)
        tables = member.tables
        for kind, per_key in descriptors.pop("_values").items():
            for key, vals in per_key.items():
                values[kind][key].extend(vals)
        for mismatch in descriptors["field_mismatches"]:
            m = re.search(r": (\w+\.\w+) npu-objdump", mismatch)
            if m:
                mismatched_keys.add(m.group(1))
        fact_by_member[name] = member.facts
        member_descriptors[name] = member.blob.decode["descriptors"]
        results[name] = {
            "short": SHORT[name],
            "installed_blob_sha256": blob_sha,
            "descriptors": descriptors,
            "structure": structure,
            "facts": {
                fid: {
                    "exercised": fact.exercised,
                    "agreed": fact.agreed,
                    "disagreements": fact.disagreements,
                }
                for fid, fact in sorted(member.facts.items())
            },
        }
        print(
            f"{name}: {descriptors['fields_compared']} fields compared, "
            f"{len(descriptors['field_mismatches'])} mismatches, "
            f"{len(descriptors['layout_mismatches'])} layout mismatches, "
            f"{len(descriptors['unexplained_bits'])} unexplained bits, "
            f"{len(structure['problems'])} structure problems"
        )

    fact_status: dict[str, str] = {}
    fact_disagreements: dict[str, list[str]] = {}
    unknown_facts = sorted(
        {fid for facts in fact_by_member.values() for fid in facts} - set(note_facts)
    )
    for fid in note_facts:
        exercised = [
            n for n in agreeing if fact_by_member[n].get(fid, Fact()).exercised
        ]
        bad = {
            n: fact_by_member[n][fid].disagreements
            for n in exercised
            if fact_by_member[n][fid].agreed != fact_by_member[n][fid].exercised
        }
        if bad:
            fact_status[fid] = "unchecked"
            fact_disagreements[fid] = [
                f"{SHORT[n]}: {d}" for n, ds in bad.items() for d in ds[:5]
            ]
        elif exercised:
            fact_status[fid] = f"checked on {members_phrase(exercised, agreeing)}"
        else:
            fact_status[fid] = "not exercised by these members"

    field_status: dict[str, str] = {}
    row_mismatch: list[str] = []
    for rid, kind, reg, fld in iter_rows(tables):
        if note_fields.get(rid) != (reg, fld):
            row_mismatch.append(
                f"{rid}: notes {note_fields.get(rid)}, table {(reg, fld)}"
            )
        key = f"{reg}.{fld}"
        if key in mismatched_keys:
            field_status[rid] = "unchecked"
            continue
        nonzero = [
            n
            for n in agreeing
            if any(d["fields"][key] for d in member_descriptors[n] if d["kind"] == kind)
        ]
        field_status[rid] = (
            f"checked on {members_phrase(nonzero, agreeing)}"
            if nonzero
            else "not exercised by these members"
        )

    counts: dict[str, int] = defaultdict(int)
    for s in list(fact_status.values()) + list(field_status.values()):
        counts[s.split(" on ")[0] if s.startswith("checked on") else s] += 1
    document = {
        "schema": "n1-crosscheck/1",
        "manifest": {
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "os": platform.platform(),
            "npu_objdump_sha256": sha256_file(OBJDUMP),
            "descriptor_view_sha256": sha256_file(VIEW_TOOL),
            "device_run": False,
        },
        "members": results,
        "fact_status": fact_status,
        "fact_disagreements": fact_disagreements,
        "facts_without_a_note": unknown_facts,
        "field_status": field_status,
        "field_rows_not_matching_the_notes": row_mismatch,
        "summary": {
            "members": agreeing,
            "status_counts": dict(sorted(counts.items())),
            "field_mismatches": sum(
                len(r["descriptors"]["field_mismatches"]) for r in results.values()
            ),
            "layout_mismatches": sorted(
                {
                    m
                    for r in results.values()
                    for m in r["descriptors"]["layout_mismatches"]
                }
            ),
            "unexplained_bits": sum(
                len(r["descriptors"]["unexplained_bits"]) for r in results.values()
            ),
            "structure_problems": sum(
                len(r["structure"]["problems"]) for r in results.values()
            ),
            "facts_disagreeing": sorted(fact_disagreements),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=1, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(document["summary"], indent=1))
    if args.update_notes:
        update_fact_status(fact_status)
        print(f"updated the fact statuses in {NOTES.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
