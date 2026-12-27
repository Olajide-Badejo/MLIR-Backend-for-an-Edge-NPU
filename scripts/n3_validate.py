#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3, Stage E: the static validator of an NPU 5010 blob.

It reads ``npu-objdump --decode --json`` of a blob (run with the NPU hidden)
and checks what a blob must hold before it may go near the device:

``decodes_whole``
    npu-objdump decodes the blob with no refusal and no warning.
``cmx_layout``
    each tile's ``buffer.CMX_NN.<t>`` allocates no more than the CMX the
    compiler may use (CMX-04), its workspace symbol is 0x40200000 with that
    size (CMX-02), and the metadata symbol is the workspace plus the stack
    frames with the metadata range's size (CMX-03, CMX-05).
``dma_addresses``
    every DMA's source and destination, over its whole extent (width plus
    the dimension strides), lies in a declared buffer: a relocated address
    inside its symbol's section, a CMX address inside the allocated CMX of
    every tile its tile bits select (CMX-07, DMA-04, DMA-05), or a hardware
    FIFO of the 5010 (``wlm_register_config.cpp``); a DMA that moves
    nothing (DMA-07) is exempt.
``dpu_addresses``
    every CMX offset a DPU invariant or variant holds (activations, output,
    weights, weight table; CMX-08, INV-08) starts inside its tile's
    allocated CMX, and a variant's invariant pointer lies in the metadata
    range (VAR-03, CMX-09).
``barrier_counts``
    for each physical barrier, the producer and consumer counts of its
    configurations (BAR-02) add up to the tasks that signal and wait on it
    (DMAs by their masks, DPU tasks by their invariants', BAR-03 to BAR-05),
    and the mapped inference's barrier count is the number of
    configurations. npu-objdump does not decode SHAVE invocations, so in a
    blob that has them a barrier may count up to that many tasks more than
    the decoded ones; the check then holds the decoded tasks to at most the
    declared count, and says so.
``task_lists``
    each DMA list is linked in order, every DMA but the last to the next
    one (DMA-06, ELF-07), and terminated: the last has no link; the mapped
    inference names the first DMA of each list with that list's length,
    and the first invariant and variant of each tile with their counts;
    every work item points into a task section.
``io_matches_model``
    each network input and output section has the size of the model's
    tensor (when the model's shapes are given), DMAs read every byte of
    each input and write every byte of each output, and the model's tensor
    names appear in the blob's metadata section (when given).

Usage::

    python scripts/n3_validate.py BLOB [BLOB ...] [--input SHAPE:TYPE[:NAME]]
        [--output SHAPE:TYPE[:NAME]] [--objdump PATH] [--json]
    python scripts/n3_validate.py --record OUT BLOB ...

``SHAPE`` is ``1x64x56x56``; ``TYPE`` is ``f16``, ``f32``, ``i8`` or ``u8``.
Exit status: 0 every check passed for every blob; 1 a check failed; 2 a
blob could not be read or decoded at all.

Nothing runs on the NPU: npu-objdump is run with ``ZE_ENABLE_ALT_DRIVERS``
set to a driver that does not exist.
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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
NO_DRIVER = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
OBJDUMP = (
    REPO / "build" / "bin" / ("npu-objdump.exe" if os.name == "nt" else "npu-objdump")
)

CHECKS = (
    "decodes_whole",
    "cmx_layout",
    "dma_addresses",
    "dpu_addresses",
    "barrier_counts",
    "task_lists",
    "io_matches_model",
)

#: CMX-01, CMX-02, CMX-04: the CMX window, the workspace symbol and the
#: CMX the compiler may use per tile.
CMX_BASE = 0x40000000
WORKSPACE = 0x40200000
CMX_USABLE = 1571840
#: CMX-05: the stack frames, then the metadata range.
STACK_BYTES = 15360
METADATA_BYTES = 82944
#: CMX-07: tile t is bit 21 + t; the offset is the low 21 bits.
TILE_SHIFT = 21
OFFSET_MASK = (1 << TILE_SHIFT) - 1
#: The hardware FIFOs of the 5010 a DMA may write (npu_compiler 2504676,
#: src/vpux_compiler/src/NPU50XX/dialect/VPU/impl/wlm_register_config.cpp:
#: 12, 19, 24): the barrier FIFO, eight SHAVE FIFOs and four DPU FIFOs. A
#: FIFO's window is 32 bytes, the spacing of the FIFO addresses; the
#: barrier FIFO's is one 32 byte slot per physical barrier (the stride the
#: barrier programming DMA writes with, src/vpux_compiler/src/dialect/
#: VPUMI40XX/passes/add_barrier_configuration_ops.cpp, getBarrierFifoAddr),
#: and the 5010 has 16 barriers on each of its 3 tiles (src/vpux_compiler/
#: src/dialect/VPU/IR/attributes.cpp:55-56; PLAT-04).
FIFO_WINDOW = 32
BARRIERS_PER_TILE = 16
PLATFORM_TILES = 3
REGISTER_WINDOWS: tuple[tuple[int, int, str], ...] = (
    (0x2F010000, PLATFORM_TILES * BARRIERS_PER_TILE * FIFO_WINDOW, "barrier FIFO"),
    *((0x2F00C000 + 0x20 * i, FIFO_WINDOW, f"SHAVE FIFO {i}") for i in range(8)),
    *((0x2F000000 + 0x20 * i, FIFO_WINDOW, f"DPU FIFO {i}") for i in range(4)),
)
DMA_BYTES = 224
ELEMENT_BYTES = {"f16": 2, "f32": 4, "i8": 1, "u8": 1}

DPU_INVARIANT_OFFSETS = (
    "act_offset0.act_offset0",
    "act_offset1.act_offset1",
    "act_offset2.act_offset2",
    "act_offset3.act_offset3",
    "odu_ac_base.ac_base",
    "wt_offset.wt_offset",
)
DPU_VARIANT_OFFSETS = ("weight_start.weight_start",)


@dataclass
class Result:
    name: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def record(self) -> dict[str, Any]:
        return {"ok": self.ok, "problems": self.problems, "notes": self.notes}


@dataclass(frozen=True)
class Port:
    """A model input or output: its shape, element type and name."""

    shape: tuple[int, ...]
    element: str
    name: str | None = None

    @property
    def bytes(self) -> int:
        n = ELEMENT_BYTES[self.element]
        for d in self.shape:
            n *= d
        return n

    @classmethod
    def parse(cls, text: str) -> Port:
        parts = text.split(":")
        if len(parts) not in (2, 3) or parts[1] not in ELEMENT_BYTES:
            raise ValueError(
                f"{text!r} is not SHAPE:TYPE[:NAME] with TYPE one of "
                f"{', '.join(ELEMENT_BYTES)}"
            )
        try:
            shape = tuple(int(d) for d in parts[0].split("x"))
        except ValueError as exc:
            raise ValueError(f"{parts[0]!r} is not a shape like 1x64x56x56") from exc
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"{parts[0]!r} has an empty dimension")
        return cls(shape, parts[1], parts[2] if len(parts) == 3 else None)


@dataclass(frozen=True)
class Model:
    inputs: tuple[Port, ...] = ()
    outputs: tuple[Port, ...] = ()


# =============================================================================
# Reading the decode.
# =============================================================================


def hidden_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    return env


def decode(blob: Path, objdump: Path = OBJDUMP) -> dict[str, Any]:
    """``npu-objdump --decode --json`` of ``blob``, with the NPU hidden."""
    if Path(NO_DRIVER).exists():
        raise SystemExit(
            f"{NO_DRIVER} must not exist: it is the path that hides the NPU"
        )
    done = subprocess.run(
        [str(objdump), "--decode", "--json", str(blob)],
        env=hidden_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if done.returncode != 0:
        raise ValueError(
            f"npu-objdump could not decode {blob.name} (exit {done.returncode}): "
            + done.stderr.strip()[-500:]
        )
    document: dict[str, Any] = json.loads(done.stdout)
    return document


class View:
    """The parts of the decode the checks read, indexed."""

    def __init__(self, doc: dict[str, Any]) -> None:
        self.doc = doc
        self.inventory: dict[str, Any] = doc.get("inventory") or {}
        self.decoded: dict[str, Any] = doc.get("decode") or {}
        self.sections: dict[str, dict[str, Any]] = {
            s["name"]: s for s in self.inventory.get("sections", [])
        }
        self.symbols: dict[tuple[str, str], dict[str, Any]] = {
            (s["table"], s["name"]): s for s in self.decoded.get("symbols", [])
        }
        self.descriptors: list[dict[str, Any]] = self.decoded.get("descriptors", [])
        self.relocations: list[dict[str, Any]] = self.decoded.get("relocations", [])
        self.cmx: dict[int, int] = {}
        for entry in self.decoded.get("cmx", []):
            if entry.get("tile") is not None:
                self.cmx[int(entry["tile"])] = int(entry["allocated"])

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [d for d in self.descriptors if d["kind"] == kind]

    def reloc(self, section: str, index: int, register: str) -> dict[str, Any] | None:
        for r in self.relocations:
            if (
                r.get("target") == section
                and r.get("descriptor") == index
                and r.get("register") == register
            ):
                return r
        return None

    def symbol_section(self, reloc: dict[str, Any]) -> dict[str, Any] | None:
        symbol = self.symbols.get((reloc["symbol_table"], reloc["symbol"]))
        if symbol is None:
            return None
        return self.sections.get(symbol["section"])


def field_value(desc: dict[str, Any], name: str) -> int:
    return int(desc["fields"].get(name, 0))


def where(desc: dict[str, Any]) -> str:
    return f"{desc['section']}[{desc['index']}]"


# =============================================================================
# The checks.
# =============================================================================


def check_decodes_whole(v: View) -> Result:
    r = Result("decodes_whole")
    if not v.decoded:
        r.problems.append("npu-objdump gave no decode")
        return r
    if v.decoded.get("refusal"):
        r.problems.append(f"npu-objdump refused to decode: {v.decoded['refusal']}")
    for w in list(v.inventory.get("warnings", [])) + list(
        v.decoded.get("warnings", [])
    ):
        r.problems.append(f"npu-objdump warned: {w}")
    if not v.descriptors:
        r.problems.append("no descriptor was decoded")
    return r


def check_cmx_layout(v: View) -> Result:
    r = Result("cmx_layout")
    if not v.cmx:
        r.problems.append("no buffer.CMX_NN.<tile> section")
    for tile, allocated in sorted(v.cmx.items()):
        if allocated > CMX_USABLE:
            r.problems.append(
                f"buffer.CMX_NN.{tile} allocates {allocated} bytes, beyond the "
                f"{CMX_USABLE} the compiler may use (CMX-04)"
            )
        if allocated < STACK_BYTES + METADATA_BYTES:
            r.problems.append(
                f"buffer.CMX_NN.{tile} allocates {allocated} bytes, less than "
                f"the stack frames and metadata range it starts with (CMX-05)"
            )
    for entry in v.decoded.get("cmx", []):
        name = entry["section"]
        value, size = int(entry["symbol_value"]), int(entry["symbol_size"])
        if name.startswith("buffer.CMX_NN."):
            expected = (WORKSPACE, CMX_USABLE)
            rule = "CMX-02"
        elif name == "program.metadata.cmx":
            expected = (WORKSPACE + STACK_BYTES, METADATA_BYTES)
            rule = "CMX-03, CMX-05"
        else:
            continue
        if (value, size) != expected:
            r.problems.append(
                f"{name}'s symbol is {value:#x} size {size}, not "
                f"{expected[0]:#x} size {expected[1]} ({rule})"
            )
    return r


def dma_extent(desc: dict[str, Any], side: str) -> int:
    """The bytes a DMA spans on one side: its width plus, for each
    dimension it uses, the dimension's size times its stride."""
    f = desc["fields"]
    width = int(f.get(f"dma_width.dma_width_{side}", 0))
    extent = width
    dims = int(f.get("dma_cfg_fields.dma_cfg_fields_num_dim", 0))
    for k in range(1, dims + 1):
        size_key = (
            f"dma_dim_size.dma_dim_size_{side}_1"
            if k == 1
            else (
                f"dma_dim_size_2.dma_dim_size_{side}_2"
                if k == 2
                else f"dma_dim_size_{side}_{k}.dma_dim_size_{side}_{k}"
            )
        )
        stride_key = f"dma_stride_{side}_{k}.dma_stride_{side}_{k}"
        extent += int(f.get(size_key, 0)) * int(f.get(stride_key, 0))
    return extent


def check_address(
    v: View, desc: dict[str, Any], side: str, extent: int, problems: list[str]
) -> tuple[str, int] | None:
    """Checks one side of a DMA. Returns (section, start) for a relocated
    address, else None."""
    register = "dma_src_addr" if side == "src" else "dma_dst_addr"
    reloc = v.reloc(desc["section"], desc["index"], register)
    if reloc is not None:
        section = v.symbol_section(reloc)
        if section is None:
            problems.append(
                f"{where(desc)} {side}: relocation names {reloc['symbol']}, "
                "which has no section"
            )
            return None
        start = int(reloc["addend"])
        if start < 0 or start + extent > int(section["size"]):
            problems.append(
                f"{where(desc)} {side}: bytes {start} to {start + extent} of "
                f"{section['name']}, which holds {section['size']}"
            )
        return section["name"], start
    value = field_value(desc, f"{register}.dma_{side}")
    if value >> 28 == CMX_BASE >> 28:
        tiles = (value >> TILE_SHIFT) & 0x3F
        offset = value & OFFSET_MASK
        if not tiles:
            problems.append(
                f"{where(desc)} {side}: CMX address {value:#x} selects no tile"
            )
        for t in range(6):
            if not tiles >> t & 1:
                continue
            if t not in v.cmx:
                problems.append(
                    f"{where(desc)} {side}: CMX address {value:#x} selects tile "
                    f"{t}, which the blob does not declare"
                )
            elif offset + extent > v.cmx[t]:
                problems.append(
                    f"{where(desc)} {side}: CMX bytes {offset} to "
                    f"{offset + extent} of tile {t}, which allocates {v.cmx[t]}"
                )
        return None
    for base, size, _name in REGISTER_WINDOWS:
        if base <= value and value + extent <= base + size:
            return None
    problems.append(
        f"{where(desc)} {side}: address {value:#x} ({extent} bytes) is in no "
        "declared buffer, CMX tile or hardware FIFO"
    )
    return None


def check_dma_addresses(v: View) -> Result:
    r = Result("dma_addresses")
    for desc in v.of_kind("dma"):
        if field_value(desc, "dma_cfg_fields.dma_cfg_fields_memset_en"):
            continue
        for side in ("src", "dst"):
            check_address(v, desc, side, dma_extent(desc, side), r.problems)
    return r


def descriptor_tile(desc: dict[str, Any]) -> int:
    match = re.match(r"task\.dpu\.\w+\.(\d+)\.", desc["section"])
    return int(match.group(1)) if match else 0


def check_dpu_addresses(v: View) -> Result:
    r = Result("dpu_addresses")
    for kind, names in (
        ("dpu_invariant", DPU_INVARIANT_OFFSETS),
        ("dpu_variant", DPU_VARIANT_OFFSETS),
    ):
        for desc in v.of_kind(kind):
            tile = descriptor_tile(desc)
            limit = v.cmx.get(tile)
            if limit is None:
                r.problems.append(f"{where(desc)}: tile {tile} has no CMX section")
                continue
            for name in names:
                offset = field_value(desc, name) & OFFSET_MASK
                if offset >= limit:
                    r.problems.append(
                        f"{where(desc)} {name}: CMX offset {offset} is beyond "
                        f"tile {tile}'s allocated {limit}"
                    )
            if kind == "dpu_variant":
                pointer = field_value(desc, "invariant_.invariant_")
                offset = pointer & OFFSET_MASK
                if not STACK_BYTES <= offset < STACK_BYTES + METADATA_BYTES:
                    r.problems.append(
                        f"{where(desc)} invariant_: {pointer:#x} is outside the "
                        "metadata range (VAR-03, CMX-09)"
                    )
    return r


def mask_bits(desc: dict[str, Any], lo: str, hi: str) -> Iterable[int]:
    low = field_value(desc, lo)
    high = field_value(desc, hi)
    for b in range(64):
        if low >> b & 1:
            yield b
        if high >> b & 1:
            yield 64 + b


def undecoded_tasks(v: View) -> int:
    """The SHAVE invocations of the blob, which npu-objdump counts from the
    section sizes but does not decode."""
    totals = (v.inventory.get("tasks") or {}).get("totals") or {}
    strides = (v.inventory.get("tasks") or {}).get("strides_bytes") or {}
    entry = totals.get("shave_invocation") or {}
    if entry.get("tasks") is not None:
        return int(entry["tasks"])
    stride = int(strides.get("shave_invocation", 0))
    return int(entry.get("bytes", 0)) // stride if stride else 0


def check_barrier_counts(v: View) -> Result:
    r = Result("barrier_counts")
    configs = v.of_kind("managed_barrier")
    produced: dict[int, int] = {}
    consumed: dict[int, int] = {}
    tasks: list[tuple[dict[str, Any], tuple[str, str], tuple[str, str]]] = []
    for desc in v.of_kind("dma"):
        tasks.append(
            (
                desc,
                (
                    "dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower",
                    "dma_barrier_prod_mask_upper.dma_barrier_prod_mask_upper",
                ),
                (
                    "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
                    "dma_barrier_cons_mask_upper.dma_barrier_cons_mask_upper",
                ),
            )
        )
    for desc in v.of_kind("dpu_invariant"):
        tasks.append(
            (
                desc,
                (
                    "barriers_post_mask_lo_.barriers_post_mask_lo_",
                    "barriers_post_mask_hi_.barriers_post_mask_hi_",
                ),
                (
                    "barriers_wait_mask_lo_.barriers_wait_mask_lo_",
                    "barriers_wait_mask_hi_.barriers_wait_mask_hi_",
                ),
            )
        )
    for desc, prod, cons in tasks:
        for b in mask_bits(desc, *prod):
            produced[b] = produced.get(b, 0) + 1
        for b in mask_bits(desc, *cons):
            consumed[b] = consumed.get(b, 0) + 1
    final = None
    mmi = v.of_kind("managed_mapped_inference")
    if mmi:
        final = field_value(mmi[0], "MMI_final_barrier.MMI_final_barrier")
    declared_p: dict[int, int] = {}
    declared_c: dict[int, int] = {}
    for desc in configs:
        real = field_value(desc, "tb_real_id.tb_real_id")
        declared_p[real] = declared_p.get(real, 0) + field_value(
            desc, "tb_producer_count.tb_producer_count"
        )
        declared_c[real] = declared_c.get(real, 0) + field_value(
            desc, "tb_consumer_count.tb_consumer_count"
        )
    shaves = undecoded_tasks(v)
    if shaves:
        r.notes.append(
            f"{shaves} SHAVE invocations are not decoded: each barrier may count "
            "up to that many tasks more than the decoded ones"
        )
    for label, declared, counted, verb in (
        ("producers", declared_p, produced, "signal"),
        ("consumers", declared_c, consumed, "wait on"),
    ):
        for real in sorted(set(declared) | set(counted)):
            d, c = declared.get(real, 0), counted.get(real, 0)
            if c > d or d - c > shaves:
                r.problems.append(
                    f"physical barrier {real}: its configurations declare {d} "
                    f"{label}, and {c} decoded tasks {verb} it"
                )
    mi = v.of_kind("mapped_inference")
    if mi:
        count = field_value(
            mi[0], "taskReferenceCount_BarrierConfig.taskReferenceCount_BarrierConfig"
        )
        if count != len(configs):
            r.problems.append(
                f"the mapped inference counts {count} barrier configurations, "
                f"and program.managedBarrier holds {len(configs)}"
            )
    if final is not None and configs and not 0 <= final < len(configs):
        r.problems.append(
            f"the final barrier {final} is not one of the {len(configs)} configurations"
        )
    return r


def dma_lists(v: View) -> dict[tuple[int, int], list[dict[str, Any]]]:
    lists: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for desc in v.of_kind("dma"):
        match = re.fullmatch(r"task\.dma\.(\d+)\.(\d+)", desc["section"])
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            lists.setdefault(key, []).append(desc)
    for descs in lists.values():
        descs.sort(key=lambda d: int(d["index"]))
    return lists


def mi_reference(v: View, field_name: str) -> tuple[str, int] | None:
    for r in v.relocations:
        if (
            r.get("target") == "program.mapped_inference"
            and r.get("register") == field_name
        ):
            section = v.symbol_section(r)
            return (section["name"] if section else "?", int(r["addend"]))
    return None


def check_task_lists(v: View) -> Result:
    r = Result("task_lists")
    lists = dma_lists(v)
    mi = v.of_kind("mapped_inference")
    for (port, cmx), descs in sorted(lists.items()):
        name = f"task.dma.{port}.{cmx}"
        for i, desc in enumerate(descs):
            link = v.reloc(name, int(desc["index"]), "dma_link_address")
            if i + 1 < len(descs):
                expected = (name, (i + 1) * DMA_BYTES)
                got = None
                if link is not None:
                    section = v.symbol_section(link)
                    got = (section["name"] if section else "?", int(link["addend"]))
                if got != expected:
                    r.problems.append(
                        f"{where(desc)} links to {got}, not to the next DMA {expected}"
                    )
            else:
                if link is not None or field_value(
                    desc, "dma_link_address.dma_link_address"
                ) & ~(0x3F << TILE_SHIFT):
                    r.problems.append(
                        f"{where(desc)} is the last DMA of {name} and links on"
                    )
        if mi:
            kind = "CMX" if cmx else "DDR"
            ref = mi_reference(v, f"taskReferenceAddr_DMA_{kind}_{port}")
            if ref != (name, 0):
                r.problems.append(
                    f"the mapped inference's DMA_{kind}_{port} reference is {ref}, "
                    f"not the first DMA of {name}"
                )
            count = field_value(
                mi[0],
                f"taskReferenceCount_DMA_{kind}_{port}.taskReferenceCount_DMA_{kind}_{port}",
            )
            if count != len(descs):
                r.problems.append(
                    f"the mapped inference counts {count} DMAs in {name}, which holds {len(descs)}"
                )
    if mi:
        for kind, label in (("dpu_invariant", "DPU_inv"), ("dpu_variant", "DPU_var")):
            per_tile: dict[int, int] = {}
            for desc in v.of_kind(kind):
                per_tile[descriptor_tile(desc)] = (
                    per_tile.get(descriptor_tile(desc), 0) + 1
                )
            for tile in range(6):
                count = field_value(
                    mi[0],
                    f"taskReferenceCount_{label}_{tile}.taskReferenceCount_{label}_{tile}",
                )
                if count != per_tile.get(tile, 0):
                    r.problems.append(
                        f"the mapped inference counts {count} {kind}s on tile {tile}, "
                        f"and the blob holds {per_tile.get(tile, 0)}"
                    )
    for desc in v.of_kind("work_item"):
        reloc = v.reloc(desc["section"], int(desc["index"]), "desc_ptr")
        if reloc is None:
            r.problems.append(f"{where(desc)} points to no task")
            continue
        section = v.symbol_section(reloc)
        if section is None or not section["name"].startswith("task."):
            r.problems.append(
                f"{where(desc)} points into {reloc['symbol']}, not a task section"
            )
        elif not 0 <= int(reloc["addend"]) < int(section["size"]):
            r.problems.append(f"{where(desc)} points past the end of {section['name']}")
    return r


def metadata_bytes(v: View, blob: bytes | None) -> bytes | None:
    section = v.sections.get("MetadataSection")
    if blob is None or section is None or not section.get("in_file"):
        return None
    start = int(section["offset"])
    return blob[start : start + int(section["size"])]


def check_io(v: View, model: Model | None, blob: bytes | None) -> Result:
    r = Result("io_matches_model")
    inputs = sorted(n for n in v.sections if n.startswith("io.NetworkInput."))
    outputs = sorted(n for n in v.sections if n.startswith("io.NetworkOutput."))
    if not inputs or not outputs:
        r.problems.append("the blob declares no network input or no network output")
    if model is not None:
        for label, names, ports in (
            ("input", inputs, model.inputs),
            ("output", outputs, model.outputs),
        ):
            if not ports:
                continue
            if len(names) != len(ports):
                r.problems.append(
                    f"the blob has {len(names)} {label}s, the model {len(ports)}"
                )
                continue
            for name, port in zip(names, ports, strict=True):
                size = int(v.sections[name]["size"])
                if size != port.bytes:
                    r.problems.append(
                        f"{name} holds {size} bytes, and the model's {label} "
                        f"{'x'.join(map(str, port.shape))} {port.element} is {port.bytes}"
                    )
        meta = metadata_bytes(v, blob)
        for port in model.inputs + model.outputs:
            if port.name is None:
                continue
            if meta is None:
                r.notes.append(
                    f"the metadata section was not read, so {port.name!r} is unchecked"
                )
            elif port.name.encode("utf-8") not in meta:
                r.problems.append(
                    f"the tensor name {port.name!r} is not in the metadata section"
                )
    else:
        r.notes.append("no model given: the I/O sizes and names are not checked")
    # Every input byte read and every output byte written, by the DMAs.
    covered: dict[str, list[tuple[int, int]]] = {n: [] for n in inputs + outputs}
    for desc in v.of_kind("dma"):
        if field_value(desc, "dma_cfg_fields.dma_cfg_fields_memset_en"):
            continue
        for side in ("src", "dst"):
            register = "dma_src_addr" if side == "src" else "dma_dst_addr"
            reloc = v.reloc(desc["section"], desc["index"], register)
            if reloc is None:
                continue
            section = v.symbol_section(reloc)
            if section is None or section["name"] not in covered:
                continue
            is_input = section["name"].startswith("io.NetworkInput.")
            if is_input != (side == "src"):
                r.problems.append(
                    f"{where(desc)} {'writes' if is_input else 'reads'} {section['name']}"
                )
            start = int(reloc["addend"])
            covered[section["name"]].append((start, start + dma_extent(desc, side)))
    for name, spans in covered.items():
        size = int(v.sections[name]["size"])
        reach = 0
        for start, end in sorted(spans):
            if start > reach:
                break
            reach = max(reach, end)
        if reach < size:
            r.problems.append(
                f"the DMAs cover {name} only up to byte {reach} of {size}"
            )
    return r


def validate(
    doc: dict[str, Any], *, model: Model | None = None, blob: bytes | None = None
) -> list[Result]:
    v = View(doc)
    whole = check_decodes_whole(v)
    if not v.decoded:
        return [whole]
    return [
        whole,
        check_cmx_layout(v),
        check_dma_addresses(v),
        check_dpu_addresses(v),
        check_barrier_counts(v),
        check_task_lists(v),
        check_io(v, model, blob),
    ]


# =============================================================================
# The command line.
# =============================================================================


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str | None:
    done = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def validate_file(blob: Path, model: Model | None, objdump: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "set": blob.parent.name,
        "file": blob.name,
        "sha256": sha256_file(blob),
        "bytes": blob.stat().st_size,
    }
    try:
        doc = decode(blob, objdump)
    except (ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        entry["error"] = str(exc)
        entry["ok"] = False
        return entry
    results = validate(doc, model=model, blob=blob.read_bytes())
    entry["checks"] = {res.name: res.record() for res in results}
    entry["ok"] = all(res.ok for res in results)
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("blobs", nargs="+", type=Path)
    parser.add_argument(
        "--input", action="append", default=[], metavar="SHAPE:TYPE[:NAME]"
    )
    parser.add_argument(
        "--output", action="append", default=[], metavar="SHAPE:TYPE[:NAME]"
    )
    parser.add_argument("--objdump", type=Path, default=OBJDUMP)
    parser.add_argument("--json", action="store_true", help="print the results as JSON")
    parser.add_argument(
        "--record",
        type=Path,
        metavar="OUT",
        help="write the results with a version manifest",
    )
    args = parser.parse_args(argv)
    try:
        model = (
            Model(
                tuple(Port.parse(t) for t in args.input),
                tuple(Port.parse(t) for t in args.output),
            )
            if args.input or args.output
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    entries = [validate_file(b, model, args.objdump) for b in args.blobs]
    if args.json or args.record:
        document = {
            "schema": "n3-validate/1",
            "manifest": {
                "git_sha": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                    timespec="seconds"
                ),
                "python": platform.python_version(),
                "os": platform.platform(),
                "npu_objdump_sha256": (
                    sha256_file(args.objdump) if args.objdump.exists() else None
                ),
                "no_driver_path": NO_DRIVER,
            },
            "checks": list(CHECKS),
            "blobs": entries,
        }
        text = json.dumps(document, indent=2) + "\n"
        if args.record:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            args.record.write_text(text, encoding="utf-8", newline="\n")
        if args.json:
            print(text, end="")
    if not args.json:
        for entry in entries:
            if "error" in entry:
                print(f"{entry['file']}: cannot validate: {entry['error']}")
                continue
            failed = [n for n, c in entry["checks"].items() if not c["ok"]]
            print(
                f"{entry['file']}: {'pass' if not failed else 'FAIL ' + ', '.join(failed)}"
            )
            for n, c in entry["checks"].items():
                for p in c["problems"]:
                    print(f"  {n}: {p}")
    if any("error" in e for e in entries):
        return 2
    return 0 if all(e["ok"] for e in entries) else 1


if __name__ == "__main__":
    sys.exit(main())
