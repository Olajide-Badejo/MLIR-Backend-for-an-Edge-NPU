#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4, Stages C to E: the program writer's blobs against Intel's references.

``emit``
    compiles the three blobs of N4 with ``npu-compile --backend native``
    (offline, NPU hidden) from the suite's ONNX files: ``resnet_block`` on
    one tile (Stage C) and on three (Stage E), ``mb_conv_c64_h56_k3_f16`` on
    three (Stage D), into ``WORK/emit``.
``compare`` (``experiments/n4/comparison.json``)
    compares each blob with its reference (made by ``scripts/n4_reference.py``
    into ``WORK/ref``): Stage C against Intel's ``NPU_TILES=1`` blob of the
    network, Stage D against the installed three-tile blob of the layer,
    Stage E against the installed three-tile blob of the network and against
    Stage C's blob. The plans differ, so the comparison is by structure and
    by field: every section is equal or differs for a named reason, every
    decoded field that differs falls in a named category, and a record that
    the two plans hold in different numbers is explained by the plan. Any
    difference outside the named reasons fails the verdict. The prediction
    (``experiments/predictions/n4-multi-tile-network.md``) is answered for
    the structure; its device items wait for the attended run.
``default-path`` (``experiments/n4/default-path.json``)
    N2's check of the default path's blobs against P4's, run on the N4 tree.
``fixed`` (``experiments/n4/fixed-blobs.json``)
    N4-C: the blobs the writer writes after D-0113's fix (``emit`` into
    another work directory) against N4's blobs they replace, the one-tile
    blob that ran in N4-C and the two three-tile blobs, the first of which
    lost the device: their sha256 and sizes, every byte and decoded field
    that differs, and N4's validator on both (``scripts/n4_validate.py``,
    whose ``idu_workloads`` check fails on the blobs D-0113 broke). It
    names the prediction of the next attended run
    (``experiments/predictions/n4c-device-run.md``) and refuses to compare
    before that prediction is committed.

The categories of a differing field (``FIELD_CATEGORIES``) and the reasons a
section differs (``SECTION_REASONS``) are the whole of what the comparison
accepts; each states the plan choice behind it and where the rule is.

Usage::

    python scripts/n4_compare.py emit [--work-dir DIR]
    python scripts/n4_compare.py compare [--work-dir DIR] [--emit-dir DIR] [--out PATH]
    python scripts/n4_compare.py default-path --work-dir DIR [--out PATH]
    python scripts/n4_compare.py fixed --emit-dir DIR [--work-dir DIR] [--out PATH]

No blob is written into the repository and nothing runs on the NPU.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import re
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import n3_compare
import n3_validate
import n4_validate

REPO = Path(__file__).resolve().parents[1]
WORK = Path("C:/dev/n0/work/n4")
OUT_DIR = REPO / "experiments" / "n4"
PREDICTION = REPO / "experiments" / "predictions" / "n4-multi-tile-network.md"
PREDICTION_ID = "n4-multi-tile-network"
#: The prediction of N4-C's second attended run, committed before the
#: fixed blobs are compared with anything.
N4C_PREDICTION_ID = "n4c-device-run"

NETWORK = "resnet_block"
LAYER = "mb_conv_c64_h56_k3_f16"

#: The blobs of N4: name -> (member, tiles).
BLOBS: dict[str, tuple[str, int]] = {
    f"{NETWORK}.t1": (NETWORK, 1),
    f"{LAYER}.t3": (LAYER, 3),
    f"{NETWORK}.t3": (NETWORK, 3),
}

#: The references (``scripts/n4_reference.py``), by file in ``WORK/ref``.
REFERENCES = {
    "network_tiles1": f"{NETWORK}.tiles1.blob",
    "layer": f"{LAYER}.default.blob",
    "network": f"{NETWORK}.default.blob",
}

#: The output channels of the one convolution whose table and weights
#: both plans hold at the same offsets (Stage D's layer).
TABLE_CHANNELS = {"D": 64}

#: The stages: name -> (blob, reference, what).
STAGES: dict[str, tuple[str, str, str]] = {
    "C": (
        f"{NETWORK}.t1",
        "network_tiles1",
        "resnet_block on one tile against Intel's NPU_TILES=1 blob",
    ),
    "D": (
        f"{LAYER}.t3",
        "layer",
        "mb_conv_c64_h56_k3_f16 on three tiles against the installed blob",
    ),
    "E": (
        f"{NETWORK}.t3",
        "network",
        "resnet_block on three tiles against the installed blob",
    ),
}

#: The structure the prediction committed to, per stage.
PREDICTED = {
    "C": {"sections": 36, "dpu_tasks_per_tile": 4, "dmas": 13, "barriers": 8},
    "D": {"sections": 45, "dpu_tasks_per_tile": 2, "dmas": 24, "barriers": 11},
    "E": {"sections": 44, "dpu_tasks_per_tile": 4, "dmas": 29, "barriers": 18},
}

PLAN = "the program writer's plan (lib/Target/NPUNative/Program.cpp, ADR 0067)"

#: The categories a differing decoded field may fall in: (name, field
#: pattern, explanation). The first that matches names the field.
FIELD_CATEGORIES: list[tuple[str, str, str]] = [
    (
        "cmx-layout",
        r"^(act_offset\d|tensor_start|odu_ac_base|weight_start|base_offset_\w+|"
        r"odu_sp_base|se_addr|sparsity_addr)\.",
        "a CMX address: each plan lays out its own buffers; the writer puts the "
        "constants first at the same offsets on every tile and gives every "
        "tensor its own range, Intel's allocator reuses ranges "
        f"({PLAN}; the relocations of PLAN-15 and DPU-03)",
    ),
    (
        "barriers",
        r"^(barriers_\w+|cbarrier_\w+|pbarrier_\w+|tb_\w+|MMI_final_barrier|"
        r"taskReferenceCount_BarrierConfig|taskReferenceCount_MMI_task_configs)\.",
        "a barrier id, mask or count: the writer has one barrier per tensor a "
        "tile produces plus the start, conversion and final barriers and "
        "reuses none (PLAN-18); Intel's scheduler merges and reuses barriers",
    ),
    (
        "extents",
        r"^(tensor_size0|te_dim0\.te_dim_y|te_dim1|te_end0\.te_end_y|te_end1|"
        r"te_beg0|te_beg1|workload_size0|workload_start\w*|workload_size1\."
        r"pad_count_\w+|weight_size)\.?",
        "the extent, start or pads of a task's tensors or workload: on three "
        "tiles the band plan, the writer computing each tile's rows alone from "
        "a band widened by the halos (PLAN-20) and permuting each tile's band, "
        "Intel splitting the permute's flat view, spilling to DDR and "
        "exchanging halos between tiles; on one tile the permute's view of "
        "the input, sixteen channels with the zero channels where Intel "
        "permutes eight",
    ),
    (
        "halo",
        r"^halo_region\w+\.",
        "an ODU halo region: Intel's convolutions write their halo rows into "
        "the neighbouring tiles' CMX; the writer recomputes the halo rows on "
        "each tile (PLAN-20) and writes no halo region",
    ),
    (
        "channels",
        r"^(odu_cfg\.mode|tensor_size1\.tensor_cmp_size|z_config\.cm_sp_pattern|"
        r"kernel_pad_cfg\.layer1_wt_sp_ins|te_dim0\.te_dim_z|te_end0\.te_end_z)$",
        "the channel handling of an eight channel tensor: Intel reads eight "
        "channels with the compressed channel pattern and writes them "
        "super-dense; the writer pads every tensor to sixteen channels with "
        "zero channels and writes it dense, super-dense only for the NCHW "
        "output (PLAN-08)",
    ),
    (
        "activation-reuse",
        r"^(odu_cfg\.nthw|offset_addr\.nthw_ntk)$",
        "the MPE mode: Intel's cost model picks it per workload (NTHW_16 for "
        "the network's convolutions, VC src/NPU40XX/dialect/VPUIPDPU/"
        "transforms/passes/expand_dpu_config/expand_dpu_config_invariant_odu"
        ".cpp:84-96); the writer keeps N3's CUBOID_8x16 (NTHW_8)",
    ),
    (
        "dma-plan",
        r"^(taskReferenceCount_DMA_\w+|taskReferenceCount_MMI_work_item|"
        r"MMI_bootstrap_workitems_count|MMI_dma_from_cmx_used|"
        r"MMI_dma_from_ddr_used)\.",
        "a count of DMAs, DMA lists or work items: the writer's DMAs are its "
        "own (bands in and out per tile in two channel halves, one per port, "
        "weights broadcast once, a zero channel DMA); Intel's include DDR "
        "spills and halo copies; the masks are the fill of the ports used "
        "(PLAN-19)",
    ),
    (
        "variants",
        r"^(variant_count_|taskReferenceCount_DPU_var_\d)\.",
        "the variants of a DPU task: Intel's cost model splits some tasks into "
        "several workloads; the writer gives each task one workload",
    ),
]

#: The reasons a section may differ: (name pattern, reason).
SECTION_REASONS: list[tuple[str, str]] = [
    (
        r"^info\.compiler\.hash$",
        "Intel's compiler writes its source revision, the writer its own "
        "identity (N3's reason)",
    ),
    (r"^perf\.metrics$", "see n3_compare: ticks and activity factor (N3's reason)"),
    (
        r"^\.strtab$|^\.symstrtab$",
        "the string tables follow the section and symbol sets and their order",
    ),
    (
        r"^symtab(\.io\.\w+)?$",
        "the symbols name the sections by index, which shift with the plan's "
        "section set",
    ),
    (
        r"^buffer\.Constant\.0\.constant$",
        "the constants: the barrier configuration words follow the plan's "
        "barriers and the weight table's weight pointers its CMX layout "
        "(checked below where both plans hold the same weights); for the "
        "network, Intel folds the channel multiply into the weights and keeps "
        "eight channels, the writer zero-pads to sixteen and puts the "
        "multiply in the table's scale (PLAN-14)",
    ),
    (r"^program\.managedBarrier$", "the plan's barriers (PLAN-18)"),
    (r"^task\.dpu\.(invariant|variant)\.\d\.0$", "the fields listed by category"),
    (r"^task\.dma\.\d\.\d$", "the plan's DMAs (see the DMA summaries)"),
    (
        r"^program\.(mapped_inference|workItem)$",
        "the counts of the plan's tasks and DMA lists (fields listed by " "category)",
    ),
    (
        r"^buffer\.(DDR\.0|CMX_NN\.\d)$",
        "the allocated sizes: each plan's buffers (Intel's DDR spills; the "
        "writer's FP16 copy of an FP32 input only)",
    ),
    (
        r"^rela\.",
        "the relocations follow the plan's DMAs; the relocation sections are "
        "in order of first use (VC src/dialect/ELF/utils/reloc_manager.cpp:"
        "41-75, src/NPU50XX/dialect/NPUReg50XX/ops/dma.cpp:90-125), and "
        "Intel's first output-list DMA writes a DDR spill where the writer's "
        "writes the output",
    ),
    (
        r"^task\.dma\.1\.1$",
        "a list the plan uses and the other does not",
    ),
]


#: The reasons a record may be held in different numbers by the two plans.
RECORD_REASONS: dict[str, str] = {
    "dma": "the plans' DMAs (see dma_roles and the dma-plan category)",
    "managed_barrier": "the plans' barriers (the barriers category, PLAN-18)",
    "work_item": (
        "one work item per DMA list the plan uses and per tile's DPU group; "
        "Intel's one-tile plan leaves the second port's output list empty, "
        "the writer's writes the output in two halves, one per port"
    ),
    "dpu_variant": "the variants category: Intel splits some tasks into workloads",
}


def classify(field: str) -> str | None:
    for name, pattern, _ in FIELD_CATEGORIES:
        if re.search(pattern, field):
            return name
    return None


def section_reason(name: str) -> str | None:
    for pattern, reason in SECTION_REASONS:
        if re.search(pattern, name):
            return reason
    return None


def git(*args: str) -> str | None:
    done = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def summary(doc: dict[str, Any]) -> dict[str, Any]:
    """The structure of a decoded blob: sections, tasks, DMAs, barriers."""
    sections = [s["name"] for s in doc["inventory"]["sections"]]
    kinds = collections.Counter(d["kind"] for d in doc["decode"]["descriptors"])
    per_tile = collections.Counter(
        d["section"].split(".")[3]
        for d in doc["decode"]["descriptors"]
        if d["kind"] == "dpu_invariant"
    )
    lists = collections.Counter(
        d["section"] for d in doc["decode"]["descriptors"] if d["kind"] == "dma"
    )
    return {
        "sections": len(sections),
        "section_names": sections,
        "dpu_tasks_per_tile": dict(sorted(per_tile.items())),
        "dpu_variants": kinds.get("dpu_variant", 0),
        "dmas": kinds.get("dma", 0),
        "dma_lists": dict(sorted(lists.items())),
        "barriers": kinds.get("managed_barrier", 0),
        "work_items": kinds.get("work_item", 0),
    }


def descriptors(doc: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for d in doc["decode"]["descriptors"]:
        out[d["kind"]].append(d)
    return out


def compare_fields(nd: dict[str, Any], rd: dict[str, Any]) -> dict[str, Any]:
    """Every decoded field that differs, by category; records held in
    different numbers are compared by count only."""
    nk, rk = descriptors(nd), descriptors(rd)
    by_category: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    unexplained: list[str] = []
    counted: dict[str, dict[str, Any]] = {}
    equal_fields = 0
    for kind in sorted(set(nk) | set(rk)):
        a, b = nk.get(kind, []), rk.get(kind, [])
        same_shape = len(a) == len(b) and [d["section"] for d in a] == [
            d["section"] for d in b
        ]
        if not same_shape:
            counted[kind] = {
                "native": len(a),
                "reference": len(b),
                "reason": RECORD_REASONS.get(kind),
            }
            if kind not in RECORD_REASONS:
                unexplained.append(f"{kind}: {len(a)} records, not {len(b)}")
            continue
        for x, y in zip(a, b, strict=True):
            for f in sorted(set(x["fields"]) | set(y["fields"])):
                if x["fields"].get(f) == y["fields"].get(f):
                    equal_fields += 1
                    continue
                category = classify(f)
                if category is None:
                    unexplained.append(f"{x['section']}[{x['index']}] {f}")
                else:
                    by_category[category][f] += 1
    return {
        "equal_fields": equal_fields,
        "differing_by_category": {
            k: dict(sorted(v.items())) for k, v in sorted(by_category.items())
        },
        "records_in_different_numbers": counted,
        "unexplained": unexplained,
    }


def compare_sections(
    native: Path, reference: Path, nd: dict[str, Any], rd: dict[str, Any]
) -> dict[str, Any]:
    na, ra = native.read_bytes(), reference.read_bytes()
    rs = {s["name"]: s for s in rd["inventory"]["sections"]}
    ns = {s["name"]: s for s in nd["inventory"]["sections"]}
    equal: list[str] = []
    differing: list[dict[str, Any]] = []
    unexplained: list[str] = []
    for name in list(ns) + [n for n in rs if n not in ns]:
        x = n3_compare.section_bytes(nd, na, name) if name in ns else None
        y = n3_compare.section_bytes(rd, ra, name) if name in rs else None
        if (
            x is not None
            and y is not None
            and x == y
            and ns[name]["size"] == rs[name]["size"]
        ):
            equal.append(name)
            continue
        reason = section_reason(name)
        if reason is None:
            unexplained.append(name)
        differing.append(
            {
                "section": name,
                "native_bytes": ns[name]["size"] if name in ns else None,
                "reference_bytes": rs[name]["size"] if name in rs else None,
                "reason": reason,
            }
        )
    return {
        "equal": equal,
        "differing": differing,
        "unexplained": unexplained,
        "names_equal_as_sets": set(ns) == set(rs),
        "order_equal": list(ns) == list(rs),
    }


def table_check(
    native: Path,
    reference: Path,
    nd: dict[str, Any],
    rd: dict[str, Any],
    tiles: int,
    channels: int,
) -> dict[str, Any] | None:
    """Where both constants hold one convolution's table and weights at the
    same offsets: the weights equal byte for byte, and the weight table
    equal but for its weight pointers (CMX addresses)."""
    name = "buffer.Constant.0.constant"
    x = n3_compare.section_bytes(nd, native.read_bytes(), name)
    y = n3_compare.section_bytes(rd, reference.read_bytes(), name)
    if len(x) != len(y):
        return None
    # The table follows the enqueue words (64 bytes a tile) and the barrier
    # configuration words (16 T barriers of 16 bytes, PLAN-18).
    start = 64 * tiles + 256 * tiles
    table_end = start + 16 * channels
    pointers_only = all(
        x[o + 4 : o + 16] == y[o + 4 : o + 16] for o in range(start, table_end, 16)
    )
    deltas = {
        struct.unpack_from("<I", x, o)[0] - struct.unpack_from("<I", y, o)[0]
        for o in range(start, table_end, 16)
    }
    return {
        "channels": channels,
        "weights_equal": x[table_end:] == y[table_end:],
        "table_equal_but_weight_pointers": pointers_only,
        "weight_pointer_offsets": sorted(deltas),
        "enqueue_words_equal": x[: 64 * tiles] == y[: 64 * tiles],
    }


def dma_summary(doc: dict[str, Any]) -> dict[str, Any]:
    roles: collections.Counter[str] = collections.Counter()
    for d in doc["decode"]["descriptors"]:
        if d["kind"] != "dma":
            continue
        f = d["fields"]
        conv = f.get("dma_cfg_fields.dma_cfg_fields_conversion_cfg", 0)
        dst = int(f.get("dma_dst_addr.dma_dst", 0))
        tiles = bin((dst >> 21) & 0x3F).count("1")
        if conv:
            roles["conversion"] += 1
        elif dst >> 30 == 1 and tiles > 1:
            roles["broadcast"] += 1
        else:
            roles["other"] += 1
    return dict(sorted(roles.items()))


def compare_stage(
    stage: str, native: Path, reference: Path, objdump: Path, tiles: int
) -> dict[str, Any]:
    nd = n3_validate.decode(native, objdump)
    rd = n3_validate.decode(reference, objdump)
    ns, rs = summary(nd), summary(rd)
    predicted = PREDICTED[stage]
    got = {
        "sections": ns["sections"],
        "dpu_tasks_per_tile": sorted(set(ns["dpu_tasks_per_tile"].values())),
        "dmas": ns["dmas"],
        "barriers": ns["barriers"],
    }
    matches = (
        got["sections"] == predicted["sections"]
        and got["dpu_tasks_per_tile"] == [predicted["dpu_tasks_per_tile"]]
        and got["dmas"] == predicted["dmas"]
        and got["barriers"] == predicted["barriers"]
    )
    sections = compare_sections(native, reference, nd, rd)
    fields = compare_fields(nd, rd)
    unexplained = sections["unexplained"] + fields["unexplained"]
    native_bytes = native.read_bytes()
    reference_bytes = reference.read_bytes()
    return {
        "native": {
            "file": native.name,
            "sha256": n3_compare.sha256_bytes(native_bytes),
            "bytes": len(native_bytes),
        },
        "reference": {
            "file": reference.name,
            "sha256": n3_compare.sha256_bytes(reference_bytes),
            "bytes": len(reference_bytes),
        },
        "structure": {
            "native": {k: v for k, v in ns.items() if k != "section_names"},
            "reference": {k: v for k, v in rs.items() if k != "section_names"},
        },
        "prediction": {"predicted": predicted, "got": got, "matches": matches},
        "dma_roles": {"native": dma_summary(nd), "reference": dma_summary(rd)},
        "sections": sections,
        "fields": fields,
        "constants": (
            table_check(native, reference, nd, rd, tiles, TABLE_CHANNELS[stage])
            if stage in TABLE_CHANNELS
            else None
        ),
        "unexplained": unexplained,
        "verdict": "explained" if not unexplained else "unexplained differences",
    }


#: The bits of a CMX address that select the tile (bit 21 + t, PLAN-19).
TILE_BITS = 0x3F << 21


def tile_bits_only(u: Any, v: Any) -> bool:
    """Whether two values are one tile-local address on two tiles."""
    return isinstance(u, int) and isinstance(v, int) and not (u ^ v) & ~TILE_BITS


def same_tasks(one: Path, three: Path, objdump: Path) -> dict[str, Any]:
    """Stage E against Stage C: the same tasks on each tile, on bands. The
    DPU fields that are not band, layout or barrier fields must be equal."""
    a = descriptors(n3_validate.decode(one, objdump))
    b = descriptors(n3_validate.decode(three, objdump))
    allowed = {"cmx-layout", "barriers", "extents"}
    other: list[str] = []
    for kind in ("dpu_invariant", "dpu_variant"):
        tile0 = a[kind]
        for t in range(3):
            tile = [d for d in b[kind] if d["section"].endswith(f".{t}.0")]
            if len(tile) != len(tile0):
                other.append(f"{kind} tile {t}: {len(tile)} tasks, not {len(tile0)}")
                continue
            for x, y in zip(tile0, tile, strict=True):
                for f in sorted(set(x["fields"]) | set(y["fields"])):
                    u, v = x["fields"].get(f), y["fields"].get(f)
                    if u != v:
                        if tile_bits_only(u, v):
                            continue
                        if classify(f) not in allowed:
                            other.append(f"tile {t} {kind}[{x['index']}] {f}")
    return {
        "what": (
            "every DPU task of the three-tile blob against the same task of the "
            "one-tile blob: only CMX addresses, barriers, band sizes and pads, "
            "and the tile bits of a tile-local address may differ"
        ),
        "other_differences": other,
        "same_tasks": not other,
    }


def prediction_time() -> str | None:
    return git("log", "-1", "--format=%cI", "--", str(PREDICTION.relative_to(REPO)))


def emit(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO / "python"))
    from npu_compile.pipeline import compile_onnx
    from npu_suite import manifest as suite

    out = args.work_dir / "emit"
    for name, (member, tiles) in BLOBS.items():
        found = sorted(suite.cache_root().glob(f"onnx/*/{member}.onnx"))
        if len(found) != 1:
            raise SystemExit(f"{member}: no single ONNX file in the suite cache")
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        manifest = compile_onnx(
            found[0], target, name=member, backend="native", tiles=tiles
        )
        print(
            f"{name}: {manifest['blob']['bytes']} bytes "
            f"{manifest['blob']['sha256'][:16]} deterministic "
            f"{manifest['compiles']['native']['deterministic']}"
        )
    return 0


def blob_path(work: Path, name: str, emit_dir: Path | None = None) -> Path:
    member = BLOBS[name][0]
    return (emit_dir or work / "emit") / name / f"{member}.blob"


def compare(args: argparse.Namespace) -> int:
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    work: Path = args.work_dir
    emit_dir: Path | None = args.emit_dir
    objdump: Path = args.objdump
    blobs: dict[str, Any] = {}
    for name, (member, tiles) in BLOBS.items():
        path = blob_path(work, name, emit_dir)
        manifest = json.loads(
            (path.parent / f"{member}.manifest.json").read_text("utf-8")
        )
        data = path.read_bytes()
        blobs[name] = {
            "member": member,
            "tiles": tiles,
            "sha256": n3_compare.sha256_bytes(data),
            "bytes": len(data),
            "command": f"npu-compile --backend native --tiles {tiles} (-O0, offline)",
            "translate": manifest["native"]["command"],
            "deterministic": manifest["compiles"]["native"]["deterministic"],
        }
    stages: dict[str, Any] = {}
    for stage, (name, ref, what) in STAGES.items():
        entry = compare_stage(
            stage,
            blob_path(work, name, emit_dir),
            work / "ref" / REFERENCES[ref],
            objdump,
            BLOBS[name][1],
        )
        entry["what"] = what
        stages[stage] = entry
    stages["E"]["against_stage_c"] = same_tasks(
        blob_path(work, f"{NETWORK}.t1", emit_dir),
        blob_path(work, f"{NETWORK}.t3", emit_dir),
        objdump,
    )
    unexplained = {s: e["unexplained"] for s, e in stages.items() if e["unexplained"]}
    if not stages["E"]["against_stage_c"]["same_tasks"]:
        unexplained["E-against-C"] = stages["E"]["against_stage_c"]["other_differences"]
    document = {
        "schema": "n4-comparison/1",
        "what": __doc__.splitlines()[0] if __doc__ else "",
        "started_utc": started,
        "git_sha": git("rev-parse", "HEAD"),
        "prediction": {
            "id": PREDICTION_ID,
            "committed": prediction_time(),
            "comparison_started_utc": started,
            "structure_matches": {
                s: e["prediction"]["matches"] for s, e in stages.items()
            },
            "device_items": "open: they wait for the attended run (scripts/n4_device_run.py)",
        },
        "blobs_from": (
            "N4's emit directory"
            if emit_dir is None
            else "another emit directory: the blobs after D-0113's fix (N4-C)"
        ),
        "blobs": blobs,
        "categories": {name: why for name, _, why in FIELD_CATEGORIES},
        "stages": stages,
        "d_0109": (
            "open: the writer splits only the DMAs between a tile and the "
            "network's input or output into channel halves, by its own rule; "
            "it does not claim Intel's cost model's split"
        ),
        "unexplained": unexplained,
        "verdict": "explained" if not unexplained else "unexplained differences",
    }
    n3_compare.write(document, args.out or OUT_DIR / "comparison.json")
    print(f"verdict: {document['verdict']}")
    return 0 if not unexplained else 1


def default_path(args: argparse.Namespace) -> int:
    n2 = n3_compare._load_n2()
    out = args.out or OUT_DIR / "default-path.json"
    code: int = n2.default_path(
        argparse.Namespace(
            work_dir=args.work_dir, names=list(n2.DEFAULT_PATH_MEMBERS), out=out
        )
    )
    return code


def field_differences(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Every decoded field that differs between two decodes of the same
    record set, or the record kinds whose records differ in number."""
    ka, kb = descriptors(a), descriptors(b)
    found: list[dict[str, Any]] = []
    for kind in sorted(set(ka) | set(kb)):
        xa, xb = ka.get(kind, []), kb.get(kind, [])
        if [(d["section"], d["index"]) for d in xa] != [
            (d["section"], d["index"]) for d in xb
        ]:
            found.append({"kind": kind, "records": [len(xa), len(xb)]})
            continue
        for x, y in zip(xa, xb, strict=True):
            for f in sorted(set(x["fields"]) | set(y["fields"])):
                u, v = x["fields"].get(f), y["fields"].get(f)
                if u != v:
                    found.append(
                        {
                            "where": f"{x['section']}[{x['index']}]",
                            "field": f,
                            "n4": u,
                            "n4c": v,
                        }
                    )
    return found


def validation(path: Path, objdump: Path) -> dict[str, Any]:
    entry = n4_validate.validate_file(path, None, objdump)
    checks = entry.get("checks", {})
    return {
        "ok": entry["ok"],
        "failed": {n: c["problems"] for n, c in checks.items() if not c["ok"]},
        "idu_workloads_notes": checks.get("idu_workloads", {}).get("notes", []),
    }


def fixed(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(REPO / "python"))
    from npu_bench import predictions

    landed = predictions.landing_sha(N4C_PREDICTION_ID)
    if landed is None:
        raise SystemExit(
            f"experiments/predictions/{N4C_PREDICTION_ID}.md is not committed: "
            "the fixed blobs are not compared before their prediction"
        )
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    objdump: Path = args.objdump
    entries: dict[str, Any] = {}
    for name in BLOBS:
        old, new = blob_path(args.work_dir, name), blob_path(
            args.work_dir, name, args.emit_dir
        )
        a, b = old.read_bytes(), new.read_bytes()
        fields = field_differences(
            n3_validate.decode(old, objdump), n3_validate.decode(new, objdump)
        )
        entries[name] = {
            "n4": {
                "sha256": n3_compare.sha256_bytes(a),
                "bytes": len(a),
                "validator": validation(old, objdump),
            },
            "n4c": {
                "sha256": n3_compare.sha256_bytes(b),
                "bytes": len(b),
                "validator": validation(new, objdump),
            },
            "unchanged": a == b,
            "differing_bytes": sum(x != y for x, y in zip(a, b, strict=False))
            + abs(len(a) - len(b)),
            "differing_fields": fields,
            "only_idu_workloads": all(
                f.get("field", "").startswith(("workload_size", "workload_start"))
                for f in fields
            ),
        }
    document = {
        "schema": "n4c-fixed-blobs/1",
        "what": "N4-C: the writer's blobs after D-0113's fix against N4's",
        "started_utc": started,
        "git_sha": git("rev-parse", "HEAD"),
        "prediction": {
            "id": N4C_PREDICTION_ID,
            "sha": landed,
            "committed": git(
                "log",
                "-1",
                "--format=%cI",
                "--",
                f"experiments/predictions/{N4C_PREDICTION_ID}.md",
            ),
        },
        "npu_objdump_sha256": n3_validate.sha256_file(objdump),
        "blobs": entries,
    }
    n3_compare.write(document, args.out or OUT_DIR / "fixed-blobs.json")
    for name, entry in entries.items():
        print(
            f"{name}: {entry['n4']['sha256'][:8]} -> {entry['n4c']['sha256'][:8]}, "
            f"{len(entry['differing_fields'])} fields, "
            f"validator {entry['n4']['validator']['ok']} -> {entry['n4c']['validator']['ok']}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("emit", help="compile N4's three blobs")
    e.add_argument("--work-dir", type=Path, default=WORK)
    c = sub.add_parser("compare", help="Stages C to E against the references")
    c.add_argument("--work-dir", type=Path, default=WORK)
    c.add_argument(
        "--emit-dir",
        type=Path,
        help="the writer's blobs, if not WORK/emit (the references stay in WORK/ref)",
    )
    c.add_argument("--objdump", type=Path, default=n3_validate.OBJDUMP)
    c.add_argument("--out", type=Path)
    d = sub.add_parser("default-path", help="default-path blobs against P4's")
    d.add_argument("--work-dir", type=Path, required=True)
    d.add_argument("--out", type=Path)
    f = sub.add_parser("fixed", help="N4-C: the fixed blobs against N4's")
    f.add_argument("--work-dir", type=Path, default=WORK, help="N4's blobs in emit/")
    f.add_argument("--emit-dir", type=Path, required=True, help="the fixed blobs")
    f.add_argument("--objdump", type=Path, default=n3_validate.OBJDUMP)
    f.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if Path(n3_validate.NO_DRIVER).exists():
        raise SystemExit(f"{n3_validate.NO_DRIVER} must not exist: it hides the NPU")
    if args.command == "emit":
        return emit(args)
    if args.command == "compare":
        return compare(args)
    if args.command == "fixed":
        return fixed(args)
    return default_path(args)


if __name__ == "__main__":
    sys.exit(main())
