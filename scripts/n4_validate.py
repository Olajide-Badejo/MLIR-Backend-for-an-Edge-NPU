#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4, Stage F: the static validator of a program over several tiles.

It runs N3's seven checks (``scripts/n3_validate.py``) and adds five that a
program of several tasks on several tiles needs, and since N4-C a sixth
that every DPU task needs, all over ``npu-objdump --decode --json`` of the
blob (run with the NPU hidden):

``barrier_order``
    the program runs to the end under the barrier rules: a task starts when
    it is first in its list (a DMA list, or a tile's DPU tasks once that
    tile's enqueue DMA has run), the current configuration of every barrier
    it waits on has all its producers done, and the current configuration of
    every barrier it signals still expects a producer (BAR-02 to BAR-05); a
    barrier moves to its next configuration when its producers and
    consumers are all done. Then, on the order this gives (the producers of
    a barrier's configuration before its consumers, each list in order):
    every task that waits on or signals a barrier comes after the DMA that
    programmed that configuration (PLAN-02, PLAN-18), every configuration
    after the first of a physical barrier is used only after the consumers
    of the one before it, and every configuration is used up.
``per_tile_tasks``
    the DPU tasks of tile ``t`` are in ``task.dpu.invariant.t.0`` and
    ``task.dpu.variant.t.0``: each variant points to an invariant of its own
    tile (tile bits and index), every invariant has the variants it counts;
    where the program fetches its tasks (PLAN-12), each tile's invariants
    and variants are fetched into that tile's metadata range alone, and the
    tile's enqueue DMA comes after its fetches.
``cmx_per_tile``
    the program's tile count ``T`` (the compatibility string's ``t``) is
    the number of ``buffer.CMX_NN.t`` sections, tiles 0 to ``T - 1``; DPU
    tasks run on those tiles only; ``MMI_dpu_used`` is ``(1 << T) - 1``;
    the NN runtime has its two stacks on each of the ``T`` tiles at the
    same tile-local addresses, below the workspace (PLAN-19); and on each
    tile the CMX every task writes lies inside that tile's allocation.
``dma_tiles``
    every tile that runs DPU tasks receives data by DMA into its working
    CMX, and its results leave it: a DMA reads its CMX, or its DPU tasks
    write halo regions into a tile a DMA reads.
``intermediates``
    every intermediate a task reads (a DMA's source in CMX or in the DDR
    scratch buffer, a DPU task's input, its second input or its weight
    table) was written, at that address, by a task that comes before it in
    the order above; the network's inputs and the constants are given.
    A DPU task's write is taken as its whole output tensor (and the same
    range on the tiles its halo regions select), a DMA's as its whole
    extent; a DMA's read is checked at its first and last byte, a DPU
    task's at its first.
``idu_workloads``
    every variant's IDU workload is the input its output needs (D-0113,
    added after N4-C lost the device on a blob that broke it): along x and
    y, the workload size is ``(o - 1) * s + k - p_before - p_after`` for
    the variant's output extent ``o`` (its output subtensor, ``te_beg`` to
    ``te_end``), its invariant's kernel ``k`` and stride ``s`` and the
    variant's own pads, which is the input range the output reads, clipped
    to the input (Intel's ``inputForOutputDim``, src/core/tiling.cpp
    2293-2330; the pads are what the clipping leaves, ``backInferPadsTile``,
    1193-1215); and the workload lies inside its invariant's input tensor
    in x, y and z (z aligned up to 16, lower_to_registers.hpp 799-809).

A blob with SHAVE tasks (which npu-objdump does not decode) cannot be run
in order: ``barrier_order`` and ``intermediates`` then say so in a note and
check nothing, and the other checks check what is decoded.

Usage::

    python scripts/n4_validate.py BLOB [BLOB ...] [--input SHAPE:TYPE[:NAME]]
        [--output SHAPE:TYPE[:NAME]] [--objdump PATH] [--json]
    python scripts/n4_validate.py --record OUT BLOB ...

Exit status: 0 every check passed for every blob; 1 a check failed; 2 a
blob could not be read or decoded at all. Nothing runs on the NPU.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import n3_validate as n3
from n3_validate import Result, View, field_value, where

CHECKS = (
    *n3.CHECKS,
    "barrier_order",
    "per_tile_tasks",
    "cmx_per_tile",
    "dma_tiles",
    "intermediates",
    "idu_workloads",
)

#: The windows a DMA writes to program barriers and to start a tile's DPU
#: tasks (n3_validate.REGISTER_WINDOWS; PLAN-01, PLAN-02).
BARRIER_FIFO = n3.REGISTER_WINDOWS[0]
DPU_FIFO_BASE = 0x2F000000
DPU_FIFO_STRIDE = 0x20
#: A barrier configuration's bytes as the programming DMA writes it.
CONFIG_BYTES = 16
#: The working CMX of a tile starts after the stack frames and metadata.
DATA_START = n3.STACK_BYTES + n3.METADATA_BYTES

Space = tuple[str, int]  # ("cmx", tile) or ("ddr", 0)


@dataclass
class Task:
    key: str
    kind: str  # "dma" or "dpu"
    fifo: tuple[str, int, int]
    desc: dict[str, Any]
    waits: list[int]
    updates: list[int]
    variants: list[dict[str, Any]] = field(default_factory=list)
    wait_instances: list[int] = field(default_factory=list)
    update_instances: list[int] = field(default_factory=list)


def masks(desc: dict[str, Any], kind: str) -> tuple[list[int], list[int]]:
    if kind == "dma":
        prod = (
            "dma_barrier_prod_mask_lower.dma_barrier_prod_mask_lower",
            "dma_barrier_prod_mask_upper.dma_barrier_prod_mask_upper",
        )
        cons = (
            "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
            "dma_barrier_cons_mask_upper.dma_barrier_cons_mask_upper",
        )
    else:
        prod = (
            "barriers_post_mask_lo_.barriers_post_mask_lo_",
            "barriers_post_mask_hi_.barriers_post_mask_hi_",
        )
        cons = (
            "barriers_wait_mask_lo_.barriers_wait_mask_lo_",
            "barriers_wait_mask_hi_.barriers_wait_mask_hi_",
        )
    return sorted(n3.mask_bits(desc, *cons)), sorted(n3.mask_bits(desc, *prod))


def dma_rows(desc: dict[str, Any], side: str) -> int:
    """The rows of ``width`` bytes a DMA moves on one side."""
    f = desc["fields"]
    rows = 1
    dims = int(f.get("dma_cfg_fields.dma_cfg_fields_num_dim", 0))
    for k in range(1, dims + 1):
        key = (
            f"dma_dim_size.dma_dim_size_{side}_1"
            if k == 1
            else (
                f"dma_dim_size_2.dma_dim_size_{side}_2"
                if k == 2
                else f"dma_dim_size_{side}_{k}.dma_dim_size_{side}_{k}"
            )
        )
        rows *= int(f.get(key, 0)) + 1
    return rows


def dma_target(v: View, desc: dict[str, Any], side: str) -> tuple[str, Any]:
    """Where one side of a DMA points: ("section", (name, addend)),
    ("cmx", (tiles mask, offset)) or ("register", address)."""
    register = "dma_src_addr" if side == "src" else "dma_dst_addr"
    reloc = v.reloc(desc["section"], desc["index"], register)
    if reloc is not None:
        section = v.symbol_section(reloc)
        return "section", (section["name"] if section else "?", int(reloc["addend"]))
    value = field_value(desc, f"{register}.dma_{side}")
    if value >> 28 == n3.CMX_BASE >> 28:
        return "cmx", ((value >> n3.TILE_SHIFT) & 0x3F, value & n3.OFFSET_MASK)
    return "register", value


def tiles_of(mask: int) -> list[int]:
    return [t for t in range(6) if mask >> t & 1]


class Program:
    """The tasks of a blob, its barriers, and the order they run in."""

    def __init__(self, v: View) -> None:
        self.v = v
        self.tasks: list[Task] = []
        self.fifos: dict[tuple[str, int, int], list[int]] = {}
        for (port, lst), descs in sorted(n3.dma_lists(v).items()):
            for desc in descs:
                waits, updates = masks(desc, "dma")
                self.add(
                    Task(
                        n3.where(desc), "dma", ("dma", port, lst), desc, waits, updates
                    )
                )
        variants: dict[int, list[dict[str, Any]]] = {}
        for desc in v.of_kind("dpu_variant"):
            variants.setdefault(n3.descriptor_tile(desc), []).append(desc)
        for desc in sorted(
            v.of_kind("dpu_invariant"),
            key=lambda d: (n3.descriptor_tile(d), int(d["index"])),
        ):
            tile = n3.descriptor_tile(desc)
            index = int(desc["index"])
            waits, updates = masks(desc, "dpu")
            mine = [
                d
                for d in variants.get(tile, [])
                if field_value(d, "invariant_index_.invariant_index_") == index
            ]
            self.add(
                Task(
                    n3.where(desc), "dpu", ("dpu", tile, 0), desc, waits, updates, mine
                )
            )
        self.configs = sorted(
            v.of_kind("managed_barrier"), key=lambda d: int(d["index"])
        )
        self.programming = [
            i
            for i, t in enumerate(self.tasks)
            if t.kind == "dma"
            and self.writes_window(t, BARRIER_FIFO[0], BARRIER_FIFO[1])
        ]
        self.enqueue: dict[int, list[int]] = {}
        for i, t in enumerate(self.tasks):
            if t.kind != "dma":
                continue
            kind, value = dma_target(v, t.desc, "dst")
            if kind == "register" and 0 <= value - DPU_FIFO_BASE < 4 * DPU_FIFO_STRIDE:
                tile = (value - DPU_FIFO_BASE) // DPU_FIFO_STRIDE
                self.enqueue.setdefault(tile, []).append(i)
        self.order: list[int] = []
        self.ancestors: list[int] = [0] * len(self.tasks)
        self.instance_users: dict[int, list[int]] = {}
        self.instance_consumers: dict[int, list[int]] = {}
        self.instance_producers: dict[int, list[int]] = {}
        self.programmed_by: dict[int, int] = {}
        self.problems: list[str] = []

    def add(self, task: Task) -> None:
        self.fifos.setdefault(task.fifo, []).append(len(self.tasks))
        self.tasks.append(task)

    def writes_window(self, task: Task, base: int, size: int) -> bool:
        kind, value = dma_target(self.v, task.desc, "dst")
        return kind == "register" and base <= value < base + size

    def run(self, problems: list[str], notes: list[str]) -> bool:
        """Runs the program under the barrier rules; True if every task ran."""
        real = [field_value(c, "tb_real_id.tb_real_id") for c in self.configs]
        left_p = [
            field_value(c, "tb_producer_count.tb_producer_count") for c in self.configs
        ]
        left_c = [
            field_value(c, "tb_consumer_count.tb_consumer_count") for c in self.configs
        ]
        by_real: dict[int, list[int]] = {}
        for i, r in enumerate(real):
            by_real.setdefault(r, []).append(i)
        current = {r: 0 for r in by_real}
        programmed: set[int] = set()
        to_program = list(range(len(self.configs)))
        if not self.programming:
            programmed = set(to_program)
            to_program = []
            notes.append(
                "no DMA programs the barrier FIFO: the barriers are taken as "
                "programmed from the start"
            )
        enabled = {t: not self.enqueue for t in range(6)}
        head = {k: 0 for k in self.fifos}
        for t in self.tasks:
            for b in t.waits + t.updates:
                if b not in by_real:
                    problems.append(
                        f"{t.key} uses barrier {b}, which no configuration programs"
                    )
                    return False

        def inst(b: int) -> int | None:
            pos = current[b]
            return by_real[b][pos] if pos < len(by_real[b]) else None

        def ready(i: int) -> bool:
            t = self.tasks[i]
            if t.kind == "dpu" and not enabled[t.fifo[1]]:
                return False
            for b in t.waits:
                k = inst(b)
                if k is None or k not in programmed or left_p[k] or not left_c[k]:
                    return False
            for b in t.updates:
                k = inst(b)
                if k is None or k not in programmed or not left_p[k]:
                    return False
            return True

        def settle(b: int) -> None:
            while True:
                k = inst(b)
                if k is None or left_p[k] or left_c[k]:
                    return
                current[b] += 1

        remaining = len(self.tasks)
        while remaining:
            progressed = False
            for key in sorted(self.fifos):
                pos = head[key]
                if pos >= len(self.fifos[key]):
                    continue
                i = self.fifos[key][pos]
                if not ready(i):
                    continue
                t = self.tasks[i]
                for b in t.waits:
                    k = inst(b)
                    assert k is not None
                    left_c[k] -= 1
                    t.wait_instances.append(k)
                    self.instance_consumers.setdefault(k, []).append(i)
                for b in t.updates:
                    k = inst(b)
                    assert k is not None
                    left_p[k] -= 1
                    t.update_instances.append(k)
                    self.instance_producers.setdefault(k, []).append(i)
                for k in t.wait_instances + t.update_instances:
                    self.instance_users.setdefault(k, []).append(i)
                for b in set(t.waits + t.updates):
                    settle(b)
                if i in self.programming:
                    n = (
                        n3.field_value(t.desc, "dma_width.dma_width_dst")
                        * dma_rows(t.desc, "dst")
                        // CONFIG_BYTES
                    )
                    for k in to_program[:n]:
                        programmed.add(k)
                        self.programmed_by[k] = i
                    del to_program[:n]
                    for b in by_real:
                        settle(b)
                if t.kind == "dma":
                    for tile, enq in self.enqueue.items():
                        if i in enq:
                            enabled[tile] = True
                head[key] += 1
                self.order.append(i)
                remaining -= 1
                progressed = True
                break
            if not progressed:
                stuck = [
                    self.tasks[self.fifos[k][head[k]]].key
                    for k in sorted(self.fifos)
                    if head[k] < len(self.fifos[k])
                ]
                problems.append(
                    "no task can start: the barriers hold every list's next task "
                    f"({', '.join(stuck[:6])})"
                )
                return False
        for k in range(len(self.configs)):
            if left_p[k] or left_c[k]:
                problems.append(
                    f"barrier configuration {k} (physical {real[k]}) ends with "
                    f"{left_p[k]} producers and {left_c[k]} consumers that never came"
                )
        self.build_order()
        return True

    def build_order(self) -> None:
        """The order the run shows: each list in order, a tile's DPU tasks
        after its enqueue DMAs, a configuration's producers before its
        consumers. ``ancestors[i]`` holds the tasks that come before ``i``."""
        preds: dict[int, set[int]] = {i: set() for i in range(len(self.tasks))}
        for ids in self.fifos.values():
            for a, b in zip(ids, ids[1:], strict=False):
                preds[b].add(a)
        for tile, enq in self.enqueue.items():
            first = self.fifos.get(("dpu", tile, 0))
            if first:
                preds[first[0]].update(enq)
        for k, consumers in self.instance_consumers.items():
            for c in consumers:
                preds[c].update(self.instance_producers.get(k, []))
        for i in self.order:
            bits = 0
            for p in preds[i]:
                bits |= self.ancestors[p] | (1 << p)
            self.ancestors[i] = bits

    def before(self, a: int, b: int) -> bool:
        return bool(self.ancestors[b] >> a & 1)


def check_barrier_order(v: View, p: Program, ran: bool, shaves: int) -> Result:
    r = Result("barrier_order")
    if shaves:
        r.notes.append(
            f"{shaves} SHAVE tasks are not decoded: the program cannot be run "
            "in order, and the barriers' order is not checked"
        )
        return r
    if not ran:
        r.problems.extend(p.problems)
        return r
    r.problems.extend(p.problems)
    for k, users in sorted(p.instance_users.items()):
        prog = p.programmed_by.get(k)
        if prog is None:
            continue
        for u in sorted(set(users)):
            if u != prog and not p.before(prog, u):
                r.problems.append(
                    f"{p.tasks[u].key} uses barrier configuration {k} before "
                    f"{p.tasks[prog].key} programs it"
                )
    real = [field_value(c, "tb_real_id.tb_real_id") for c in p.configs]
    by_real: dict[int, list[int]] = {}
    for k, rid in enumerate(real):
        by_real.setdefault(rid, []).append(k)
    for rid, ks in sorted(by_real.items()):
        for a, b in zip(ks, ks[1:], strict=False):
            done = p.instance_consumers.get(a) or p.instance_producers.get(a, [])
            for u in sorted(set(p.instance_users.get(b, []))):
                for c in done:
                    if c != u and not p.before(c, u):
                        r.problems.append(
                            f"{p.tasks[u].key} uses physical barrier {rid}'s "
                            f"configuration {b} before {p.tasks[c].key} is done "
                            f"with configuration {a}"
                        )
    r.notes.append(
        f"{len(p.order)} tasks ran in order over {len(p.configs)} barrier "
        "configurations"
    )
    return r


def check_per_tile_tasks(v: View, p: Program, ran: bool) -> Result:
    r = Result("per_tile_tasks")
    invariants: dict[int, list[dict[str, Any]]] = {}
    for desc in v.of_kind("dpu_invariant"):
        invariants.setdefault(n3.descriptor_tile(desc), []).append(desc)
    for desc in v.of_kind("dpu_variant"):
        tile = n3.descriptor_tile(desc)
        pointer = field_value(desc, "invariant_.invariant_")
        bits = (pointer >> n3.TILE_SHIFT) & 0x3F
        if pointer and bits != 1 << tile:
            r.problems.append(
                f"{where(desc)} points to an invariant on tiles "
                f"{tiles_of(bits)}, not on its own tile {tile}"
            )
        index = field_value(desc, "invariant_index_.invariant_index_")
        if index >= len(invariants.get(tile, [])):
            r.problems.append(
                f"{where(desc)} names invariant {index}, and tile {tile} has "
                f"{len(invariants.get(tile, []))}"
            )
    for task in p.tasks:
        if task.kind != "dpu":
            continue
        count = field_value(task.desc, "variant_count_.variant_count_") or 1
        if len(task.variants) != count:
            r.problems.append(
                f"{task.key} counts {count} variants, and its tile has "
                f"{len(task.variants)} naming it"
            )
    fetches: dict[str, list[int]] = {}
    for i, task in enumerate(p.tasks):
        if task.kind != "dma":
            continue
        kind, src = dma_target(v, task.desc, "src")
        name = src[0] if kind == "section" else ""
        if name.startswith("task.dpu."):
            fetches.setdefault(name, []).append(i)
            dkind, dst = dma_target(v, task.desc, "dst")
            tile = int(name.split(".")[3])
            if dkind != "cmx" or dst[0] != 1 << tile:
                r.problems.append(
                    f"{task.key} fetches {name} into tiles "
                    f"{tiles_of(dst[0]) if dkind == 'cmx' else dst}, not tile {tile} alone"
                )
            elif not n3.STACK_BYTES <= dst[1] < DATA_START:
                r.problems.append(
                    f"{task.key} fetches {name} to offset {dst[1]}, outside the "
                    "metadata range"
                )
    if fetches:
        for tile in sorted(invariants):
            for kind in ("invariant", "variant"):
                name = f"task.dpu.{kind}.{tile}.0"
                if name not in fetches:
                    r.problems.append(f"no DMA fetches {name}")
            enq = p.enqueue.get(tile)
            if not enq:
                r.problems.append(f"tile {tile} has DPU tasks and no enqueue DMA")
                continue
            if not ran:
                r.notes.append(
                    f"tile {tile}: the order of its fetches and enqueue is not checked "
                    "(the program could not be run in order)"
                )
                continue
            for kind in ("invariant", "variant"):
                for f in fetches.get(f"task.dpu.{kind}.{tile}.0", []):
                    if not any(p.before(f, e) for e in enq):
                        r.problems.append(
                            f"tile {tile}'s enqueue does not come after "
                            f"{p.tasks[f].key}, which fetches its {kind}s"
                        )
    return r


def compat_tiles(v: View) -> int | None:
    fields = (v.inventory.get("compatibility") or {}).get("fields") or {}
    t = fields.get("t")
    return int(t) if t is not None else None


def dpu_output(desc: dict[str, Any]) -> tuple[int, int]:
    """A DPU task's output tensor: (CMX offset, bytes)."""
    base = (field_value(desc, "odu_ac_base.ac_base") << 4) & n3.OFFSET_MASK
    elements = (
        (field_value(desc, "te_dim1.te_dim_x") + 1)
        * (field_value(desc, "te_dim0.te_dim_y") + 1)
        * (field_value(desc, "te_dim0.te_dim_z") + 1)
    )
    bits = 1 << field_value(desc, "odu_cfg.dtype")
    return base, (elements * bits + 7) // 8


def halo_tiles(task: Task) -> list[int]:
    out: set[int] = set()
    for var in task.variants:
        for region in range(4):
            if field_value(var, f"halo_region{region}A.enable"):
                out.update(
                    tiles_of(field_value(var, f"halo_region{region}A.tile_select"))
                )
    return sorted(out)


def check_cmx_per_tile(v: View, p: Program) -> Result:
    r = Result("cmx_per_tile")
    tiles = compat_tiles(v)
    if tiles is None:
        r.problems.append("the compatibility string gives no tile count t")
        return r
    if sorted(v.cmx) != list(range(tiles)):
        r.problems.append(
            f"t={tiles}, and the blob's working CMX sections are for tiles {sorted(v.cmx)}"
        )
    for task in p.tasks:
        if task.kind == "dpu" and task.fifo[1] >= tiles:
            r.problems.append(
                f"{task.key} runs on tile {task.fifo[1]} of a {tiles} tile program"
            )
    mmi = v.of_kind("managed_mapped_inference")
    if mmi:
        used = field_value(mmi[0], "MMI_dpu_used.MMI_dpu_used")
        if used != (1 << tiles) - 1:
            r.problems.append(
                f"MMI_dpu_used is {used:#x}, not {(1 << tiles) - 1:#x} for t={tiles}"
            )
    for kind, prefix in (("mapped_inference", "MiNNRTCfg"), ("nnrt_config", "NNRTCfg")):
        records = v.of_kind(kind)
        if not records:
            continue
        stacks = [
            field_value(records[0], f"{prefix}_stack_{i}.{prefix}_stack_{i}")
            for i in range(12)
        ]
        first = stacks[:2]
        for t in range(6):
            pair = stacks[2 * t : 2 * t + 2]
            if t < tiles and pair != first:
                r.problems.append(
                    f"{kind}: tile {t}'s stacks are {pair}, not tile 0's {first}"
                )
            if t >= tiles and any(pair):
                r.problems.append(
                    f"{kind}: tile {t} has stacks in a {tiles} tile program"
                )
        for value in first:
            if not n3.CMX_BASE < value < n3.WORKSPACE:
                r.problems.append(
                    f"{kind}: a stack at {value:#x} is not below the workspace"
                )
    for task in p.tasks:
        if task.kind != "dpu":
            continue
        base, size = dpu_output(task.desc)
        # The tile's own output tensor; halo regions write parts of it.
        for t in [task.fifo[1]]:
            limit = v.cmx.get(t)
            if limit is not None and base + size > limit:
                r.problems.append(
                    f"{task.key} writes CMX bytes {base} to {base + size} of tile "
                    f"{t}, which allocates {limit}"
                )
    return r


def check_dma_tiles(v: View, p: Program) -> Result:
    r = Result("dma_tiles")
    into: set[int] = set()
    out_of: set[int] = set()
    for task in p.tasks:
        if task.kind != "dma":
            continue
        kind, dst = dma_target(v, task.desc, "dst")
        if kind == "cmx" and dst[1] >= DATA_START:
            into.update(tiles_of(dst[0]))
        kind, src = dma_target(v, task.desc, "src")
        if kind == "cmx" and src[1] >= DATA_START:
            out_of.update(tiles_of(src[0]))
    working = sorted({t.fifo[1] for t in p.tasks if t.kind == "dpu"})
    for tile in working:
        if tile not in into:
            r.problems.append(
                f"tile {tile} runs DPU tasks, and no DMA brings data into its CMX"
            )
        reaches = {tile}
        for task in p.tasks:
            if task.kind == "dpu" and task.fifo[1] == tile:
                reaches.update(halo_tiles(task))
        if not reaches & out_of:
            r.problems.append(
                f"tile {tile} runs DPU tasks, and no DMA reads its results "
                "(from its CMX or a tile its halo regions write)"
            )
    return r


def accesses(
    v: View, task: Task
) -> tuple[list[tuple[Space, int, int]], list[tuple[Space, int, str]]]:
    """A task's writes (space, start, end) and reads (space, address, what)."""
    writes: list[tuple[Space, int, int]] = []
    reads: list[tuple[Space, int, str]] = []
    if task.kind == "dma":
        if field_value(task.desc, "dma_cfg_fields.dma_cfg_fields_memset_en"):
            return writes, reads
        for side in ("src", "dst"):
            kind, value = dma_target(v, task.desc, side)
            extent = n3.dma_extent(task.desc, side)
            spaces: list[tuple[Space, int]] = []
            if kind == "cmx":
                spaces = [(("cmx", t), value[1]) for t in tiles_of(value[0])]
            elif kind == "section" and value[0].startswith("buffer.DDR"):
                spaces = [(("ddr", 0), value[1])]
            for space, start in spaces:
                if side == "dst":
                    writes.append((space, start, start + max(extent, 1)))
                else:
                    reads.append((space, start, "its source's first byte"))
                    if extent > 1:
                        reads.append(
                            (space, start + extent - 1, "its source's last byte")
                        )
        return writes, reads
    tile = task.fifo[1]
    own: Space = ("cmx", tile)
    base, size = dpu_output(task.desc)
    for t in [tile, *halo_tiles(task)]:
        writes.append((("cmx", t), base, base + size))
    act = field_value(task.desc, "act_offset0.act_offset0") & n3.OFFSET_MASK
    if not act:
        act = (
            field_value(task.desc, "tensor_start.tensor_start") << 4
        ) & n3.OFFSET_MASK
    reads.append((own, act, "its input"))
    eltwise = field_value(task.desc, "elops_wload.elop_wload")
    for var in task.variants:
        start = field_value(var, "weight_start.weight_start")
        if not start:
            continue
        if eltwise:
            reads.append((own, (start << 4) & n3.OFFSET_MASK, "its second input"))
        else:
            reads.append((own, start & n3.OFFSET_MASK, "its weight table"))
    return writes, reads


def check_intermediates(v: View, p: Program, ran: bool, shaves: int) -> Result:
    r = Result("intermediates")
    if shaves:
        r.notes.append(
            f"{shaves} SHAVE tasks are not decoded: what they write is not "
            "known, and the intermediates are not checked"
        )
        return r
    if not ran:
        r.notes.append("the program could not be run in order (see barrier_order)")
        return r
    all_writes = [accesses(v, t)[0] for t in p.tasks]
    checked = 0
    for i, task in enumerate(p.tasks):
        for space, address, what in accesses(v, task)[1]:
            checked += 1
            if not any(
                w != i
                and p.before(w, i)
                and any(s == space and a <= address < b for s, a, b in all_writes[w])
                for w in range(len(p.tasks))
            ):
                place = (
                    f"tile {space[1]} CMX" if space[0] == "cmx" else "the DDR scratch"
                )
                r.problems.append(
                    f"{task.key} reads {what} at {place} offset {address}, which "
                    "no task before it wrote"
                )
    r.notes.append(f"{checked} reads of intermediates checked")
    return r


def check_idu_workloads(v: View, p: Program) -> Result:
    """Every variant reads the input its output needs (D-0113)."""
    r = Result("idu_workloads")
    checked = 0
    for task in p.tasks:
        if task.kind != "dpu":
            continue
        inv = task.desc
        kx = field_value(inv, "kernel_pad_cfg.kernel_x")
        ky = field_value(inv, "kernel_pad_cfg.kernel_y")
        sx = field_value(inv, "tensor_mode.stride") + 1
        sy = (
            field_value(inv, "kernel_pad_cfg.stride_y") + 1
            if field_value(inv, "kernel_pad_cfg.stride_y_en")
            else sx
        )
        tensor = (
            field_value(inv, "tensor_size0.tensor_size_x"),
            field_value(inv, "tensor_size0.tensor_size_y"),
            -(-field_value(inv, "tensor_size1.tensor_size_z") // 16) * 16,
        )
        for var in task.variants:
            checked += 1
            out = (
                field_value(var, "te_end1.te_end_x")
                - field_value(var, "te_beg1.te_beg_x")
                + 1,
                field_value(var, "te_end0.te_end_y")
                - field_value(var, "te_beg0.te_beg_y")
                + 1,
            )
            pads = (
                field_value(var, "workload_size1.pad_count_left")
                + field_value(var, "workload_size1.pad_count_right"),
                field_value(var, "workload_size1.pad_count_up")
                + field_value(var, "workload_size1.pad_count_down"),
            )
            start = (
                field_value(var, "workload_start0.workload_start_x"),
                field_value(var, "workload_start0.workload_start_y"),
                field_value(var, "workload_start1.workload_start_z"),
            )
            size = (
                field_value(var, "workload_size0.workload_size_x"),
                field_value(var, "workload_size0.workload_size_y"),
                field_value(var, "workload_size1.workload_size_z"),
            )
            for axis, o, k, s, pad, got in (
                ("x", out[0], kx, sx, pads[0], size[0]),
                ("y", out[1], ky, sy, pads[1], size[1]),
            ):
                want = (o - 1) * s + k - pad
                if got != want:
                    r.problems.append(
                        f"{where(var)} reads {got} input {axis} for {o} output "
                        f"{axis} (kernel {k}, stride {s}, pads {pad}): the input "
                        f"its output needs is {want}"
                    )
            for axis, first, length, limit in zip(
                "xyz", start, size, tensor, strict=True
            ):
                if first + length > limit:
                    r.problems.append(
                        f"{where(var)} reads input {axis} {first} to "
                        f"{first + length - 1}, outside its invariant's {limit}"
                    )
    r.notes.append(f"{checked} variants checked")
    return r


def validate(
    doc: dict[str, Any], *, model: n3.Model | None = None, blob: bytes | None = None
) -> list[Result]:
    results = n3.validate(doc, model=model, blob=blob)
    v = View(doc)
    if not v.decoded:
        return results
    p = Program(v)
    shaves = n3.undecoded_tasks(v)
    notes: list[str] = []
    ran = False if shaves else p.run(p.problems, notes)
    order = check_barrier_order(v, p, ran, shaves)
    order.notes.extend(notes)
    return [
        *results,
        order,
        check_per_tile_tasks(v, p, ran),
        check_cmx_per_tile(v, p),
        check_dma_tiles(v, p),
        check_intermediates(v, p, ran, shaves),
        check_idu_workloads(v, p),
    ]


def validate_file(blob: Path, model: n3.Model | None, objdump: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "set": blob.parent.name,
        "file": blob.name,
        "sha256": n3.sha256_file(blob),
        "bytes": blob.stat().st_size,
    }
    try:
        doc = n3.decode(blob, objdump)
    except (ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        entry["error"] = str(exc)
        entry["ok"] = False
        return entry
    results = validate(doc, model=model, blob=blob.read_bytes())
    entry["checks"] = {res.name: res.record() for res in results}
    entry["ok"] = all(res.ok for res in results)
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("blobs", nargs="+", type=Path)
    parser.add_argument(
        "--input", action="append", default=[], metavar="SHAPE:TYPE[:NAME]"
    )
    parser.add_argument(
        "--output", action="append", default=[], metavar="SHAPE:TYPE[:NAME]"
    )
    parser.add_argument("--objdump", type=Path, default=n3.OBJDUMP)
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
            n3.Model(
                tuple(n3.Port.parse(t) for t in args.input),
                tuple(n3.Port.parse(t) for t in args.output),
            )
            if args.input or args.output
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    entries = [validate_file(b, model, args.objdump) for b in args.blobs]
    if args.json or args.record:
        document = {
            "schema": "n4-validate/1",
            "manifest": {
                "git_sha": n3.git("rev-parse", "HEAD"),
                "git_dirty": bool(
                    n3.git("status", "--porcelain", "--untracked-files=no")
                ),
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                    timespec="seconds"
                ),
                "python": platform.python_version(),
                "os": platform.platform(),
                "npu_objdump_sha256": (
                    n3.sha256_file(args.objdump) if args.objdump.exists() else None
                ),
                "no_driver_path": n3.NO_DRIVER,
            },
            "checks": list(CHECKS),
            "blobs": entries,
        }
        text = json.dumps(document, indent=2) + "\n"
        if "\\Users\\" in text or "/Users/" in text:
            raise SystemExit("refusing to write a user profile path")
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
                for problem in c["problems"]:
                    print(f"  {n}: {problem}")
    if any("error" in e for e in entries):
        return 2
    return 0 if all(e["ok"] for e in entries) else 1


if __name__ == "__main__":
    sys.exit(main())
