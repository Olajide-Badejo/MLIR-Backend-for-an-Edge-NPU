# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4, Stage A: Intel's references for the network and the split layer.

N4 (ADR 0067) extends the native emitter to a small network on one tile and
on the NPU 5010's three tiles, and N3's layer to three tiles. Its
references are Intel's blobs for the same models, compiled offline by the
installed compiler with the NPU hidden, in a child process (the N3 way,
``scripts/n3_reference.py``):

``network``
    the chosen network (``resnet_block``) with the default configuration,
    which uses all three tiles; the control is the blob P4 recorded;
``network_tiles1``
    the same with ``NPU_TILES=1`` (the documented property that the
    compiler's option mapper turns into one DPU group);
``layer``
    ``mb_conv_c64_h56_k3_f16`` with the default configuration, the
    installed three-tile blob that N3's device run ran (b4bea113).

Each is decoded with npu-objdump, round-tripped through the native ELF
reader, and summarised by structure (sections, tasks per tile, barriers,
DMA lists, the DMA kinds new in N4). For the one-tile network the
self-built compiler's own plan is printed too (``--init-compiler`` with one
DPU group, the IR before ``convert-VPUASM-to-NPUReg50XX``), with locations
kept (D-0106), and its ELF compared with the installed blob apart from the
compiler hash (the N1 rule): the plan a choice is read from, never a byte.

``experiments/n4/reference.json`` records how each reference was made and
what it holds; no blob, IR or weight is written into the repository.
Nothing runs on the NPU.

Usage::

    python scripts/n4_reference.py [--work-dir DIR] [--cand-dir DIR]
        [--skip-view]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n1_compiler_view  # noqa: E402
import n3_reference  # noqa: E402

NO_DRIVER = n3_reference.NO_DRIVER
NETWORK = "resnet_block"
LAYER = "mb_conv_c64_h56_k3_f16"
#: The installed three-tile blob of the layer that N3-C ran.
LAYER_INSTALLED_SHA256 = (
    "b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3"
)
#: The network's default blob as P4 recorded it (experiments/p4).
NETWORK_P4_SHA256 = "909b8b43"
WORK = Path("C:/dev/n0/work/n4/ref")
CAND = Path("C:/dev/n0/work/n4/cand")
IR_DIR = n3_reference.IR_DIR
OUT = REPO / "experiments" / "n4" / "reference.json"
INIT_OPTIONS = n3_reference.INIT_OPTIONS
#: DMA conversion modes (VC src/NPU50XX/dialect/NPUReg50XX/composers/
#: dma_composer.cpp:43-58; DMA_DATA_CONV_FP32_FP16 is 3).
CONVERSION = {0: "none", 3: "fp32_to_fp16"}
TILE_SHIFT = 21
TILE_BITS = 0x3F << TILE_SHIFT


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def field(desc: dict[str, Any], name: str) -> int:
    value: int = desc["fields"].get(name, 0)
    return value


def tiles_of(address: int) -> list[int]:
    return [t for t in range(6) if address & (1 << (TILE_SHIFT + t))]


def dma_summary(decoded: dict[str, Any]) -> dict[str, Any]:
    """The DMA kinds N4 adds, counted: conversions, broadcasts (a
    destination in more than one tile), and DMAs to or from each tile."""
    lists: dict[str, int] = {}
    conversions = broadcasts = strided = 0
    to_tile: dict[int, int] = {}
    from_tile: dict[int, int] = {}
    for d in decoded["decode"]["descriptors"]:
        if d["kind"] != "dma":
            continue
        lists[d["section"]] = lists.get(d["section"], 0) + 1
        if field(d, "dma_cfg_fields.dma_cfg_fields_conversion_cfg"):
            conversions += 1
        if field(d, "dma_cfg_fields.dma_cfg_fields_num_dim"):
            strided += 1
        dst = field(d, "dma_dst_addr.dma_dst")
        src = field(d, "dma_src_addr.dma_src")
        dst_tiles = tiles_of(dst) if dst >> 24 != 0x2F else []
        if len(dst_tiles) > 1:
            broadcasts += 1
        for t in dst_tiles:
            to_tile[t] = to_tile.get(t, 0) + 1
        for t in tiles_of(src):
            from_tile[t] = from_tile.get(t, 0) + 1
    return {
        "lists": dict(sorted(lists.items())),
        "conversions_fp32_to_fp16": conversions,
        "broadcasts": broadcasts,
        "strided": strided,
        "to_tile": {str(k): v for k, v in sorted(to_tile.items())},
        "from_tile": {str(k): v for k, v in sorted(from_tile.items())},
    }


def dpu_summary(decoded: dict[str, Any]) -> list[dict[str, Any]]:
    """Each DPU invariant's shape and output mode, in task order."""
    out = []
    for d in decoded["decode"]["descriptors"]:
        if d["kind"] != "dpu_invariant":
            continue
        out.append(
            {
                "section": d["section"],
                "index": d["index"],
                "kernel": [
                    field(d, "kernel_pad_cfg.kernel_x"),
                    field(d, "kernel_pad_cfg.kernel_y"),
                ],
                "eltwise": bool(field(d, "elops_wload.elop_wload")),
                "input_xyz": [
                    field(d, "tensor_size0.tensor_size_x"),
                    field(d, "tensor_size0.tensor_size_y"),
                    field(d, "tensor_size1.tensor_size_z"),
                ],
                "odu_permutation": field(d, "odu_cfg.permutation"),
                "odu_dtype": field(d, "odu_cfg.dtype"),
                "odu_nthw": field(d, "odu_cfg.nthw"),
                "superdense": bool(field(d, "odu_cfg.mode")),
                "ppe_fp_convert": field(d, "ppe_fp_cfg.ppe_fp_convert"),
                "relu_clamp_low_zero": field(d, "ppe_scale_lclamp.ppe_fp_scale_lclamp")
                == 0,
            }
        )
    return out


def program_summary(decoded: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, int] = {}
    for d in decoded["decode"]["descriptors"]:
        if d["kind"] in ("mapped_inference", "managed_mapped_inference"):
            fields.update(d["fields"])
    keep = (
        "MMI_dpu_used",
        "MMI_dma_from_ddr_used",
        "MMI_dma_from_cmx_used",
        "MMI_final_barrier",
        "MMI_barrier_configuration_stride",
        "taskReferenceCount_BarrierConfig",
    )
    picked: dict[str, Any] = {
        k.split(".")[-1]: v for k, v in fields.items() if k.split(".")[-1] in keep
    }
    picked["stacks"] = sorted(
        {
            v
            for k, v in fields.items()
            if k.startswith("MiNNRTCfg_stack_") and "size" not in k and v
        }
    )
    return picked


def summarise(blob: Path, objdump: Path, work: Path) -> dict[str, Any]:
    decoded = n3_reference.decode(objdump, blob)
    inventory = decoded["inventory"]
    tiles = inventory["tasks"]["per_tile"]
    return {
        "sha256": sha256_file(blob),
        "bytes": blob.stat().st_size,
        "compatibility_string": inventory.get("compatibility"),
        "sections": len(inventory["sections"]),
        "cmx_sections": sorted(
            s["name"]
            for s in inventory["sections"]
            if s["name"].startswith("buffer.CMX_NN")
        ),
        "tasks_per_tile": [
            {k: (v.get("tasks") if isinstance(v, dict) else v) for k, v in t.items()}
            for t in tiles
        ],
        "barriers": sum(
            1
            for d in decoded["decode"]["descriptors"]
            if d["kind"] == "managed_barrier"
        ),
        "dma": dma_summary(decoded),
        "dpu": dpu_summary(decoded),
        "program": program_summary(decoded),
        "round_trip": n3_reference.round_trip(objdump, blob, work),
    }


def view_network(
    xml: Path, installed: Path, work: Path, objdump: Path
) -> dict[str, Any]:
    """The self-built compiler's one-tile plan of the network, with
    locations kept (a multi-layer network needs them, D-0106)."""
    ie = work / f"{NETWORK}.1t.ie.mlir"
    init = work / f"{NETWORK}.1t.init.mlir"
    asm = work / f"{NETWORK}.1t.asm.mlir"
    elf = work / f"{NETWORK}.1t.elf.mlir"
    blob = work / f"{NETWORK}.1t.vpux.blob"
    for path in (ie, init, asm, elf, blob):
        path.unlink(missing_ok=True)
    translate = str(n1_compiler_view.N0_BIN / "vpux-translate.exe")
    opt = str(n1_compiler_view.N0_BIN / "vpux-opt.exe")
    platform = f"--platform={n1_compiler_view.PLATFORM}"
    debug = "--mlir-print-debuginfo"
    commands = [
        [translate, platform, "--import-IE", str(xml), debug, "-o", str(ie)],
        [opt, debug, f"--init-compiler={INIT_OPTIONS}", str(ie), "-o", str(init)],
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
    record["comparison"] = n1_compiler_view.compare_prefix(
        installed.read_bytes(),
        blob.read_bytes(),
        n1_compiler_view.section_table(objdump, installed),
    )
    record["asm_ops"] = n1_compiler_view.count_ops(asm)
    return record


#: What N4 adds to what N3 writes, and where each value comes from. The
#: rows are the record of Stage A; docs/HARDWARE_NOTES.md holds the facts.
NEW_IN_N4 = [
    {
        "what": "several DPU tasks on a tile, chained in one task group",
        "source": "VC dpu_variant_rewriter.cpp:63-70 (next_sram_job_valid, "
        "the link to the next variant); resolve_WLM_task_locations.cpp "
        "(slots at the end of the group's half)",
        "facts": ["PLAN-04", "PLAN-12"],
    },
    {
        "what": "a convolution with ReLU (the PPE's leaky ReLU with slope -0.0 "
        "and low clamp 0)",
        "source": "VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:295-316; "
        "lower_to_registers.hpp (PPEFpPreluMult, PPEFpClamp)",
        "facts": ["PLAN-13"],
    },
    {
        "what": "a per-channel multiply after the bias, as the weight table's "
        "scale (the PPE adds the bias before it scales)",
        "source": "VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:105",
        "facts": ["PLAN-14"],
    },
    {
        "what": "an elementwise add of two tensors, writing FP32",
        "source": "VC src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp (relocations); "
        "src/dialect/VPUIPDPU/passes/rewriters/utils.cpp:186-202 "
        "(ODU_DTYPE_32BIT for f32); lower_to_registers.hpp:515-519 "
        "(PPEFpConvert NONE writes no clamp)",
        "facts": ["PLAN-15"],
    },
    {
        "what": "an FP32 input converted to FP16 by a DMA",
        "source": "VC src/NPU50XX/dialect/NPUReg50XX/composers/dma_composer.cpp:"
        "43-58 (DMA_DATA_CONV_FP32_FP16, destination half the source)",
        "facts": ["PLAN-16"],
    },
    {
        "what": "strided DMAs (one row band of every channel)",
        "source": "VC src/utils/dma_transaction_utils.cpp:115-175 "
        "(reduceDimsForDma); src/dialect/VPUASM/dma_transaction.cpp:84-138",
        "facts": ["PLAN-17"],
    },
    {
        "what": "tiles 1 and 2: tile bits, broadcast DMAs, per-tile task lists, "
        "fetches and enqueues",
        "source": "CMX-07, DMA-04, DMA-05, PLAN-01, PLAN-04, PLAN-05",
        "facts": ["CMX-07", "DMA-05", "PLAN-01"],
    },
    {
        "what": "the program for several tiles: barriers available, MMI "
        "masks, NN runtime stacks per tile, slices in the metadata, t=3",
        "source": "VC src/dialect/VPUIP/utils/utils.cpp:105-113; "
        "src/conversion/rewriters/VPUMI40XX2VPUASM/mapped_inference_rewriter.cpp:"
        "228-250; src/dialect/VPUASM/utils.cpp (getCMXStackFrames); "
        "src/dialect/ELF/transforms/passes/add_compatibility_string.cpp",
        "facts": ["PLAN-18", "PLAN-19"],
    },
    {
        "what": "a height split with overlapping input bands, each tile " "independent",
        "source": "VC src/dialect/VPU/utils/multi_cluster_strategy_utils.cpp "
        "(SplitOverHeight); the overlap of a kernel's halo "
        "(src/dialect/VPU/utils/overlap_distribution_utils.cpp)",
        "facts": ["PLAN-20"],
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    c = sub.add_parser("child")
    c.add_argument("--xml", required=True)
    c.add_argument("--blob-out", required=True)
    c.add_argument("--extra", required=True)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--cand-dir", type=Path, default=CAND)
    parser.add_argument("--ir-dir", type=Path, default=IR_DIR)
    parser.add_argument(
        "--objdump", type=Path, default=REPO / "build" / "bin" / "npu-objdump.exe"
    )
    parser.add_argument("--skip-view", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.command == "child":
        return n3_reference.child(args)
    n3_reference.check_hidden_path()
    os.environ["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    work: Path = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now(datetime.UTC)
    net_xml = args.cand_dir / f"{NETWORK}.xml"
    layer_xml = args.ir_dir / f"{LAYER}.xml"
    jobs = {
        "network": (net_xml, work / f"{NETWORK}.default.blob", {}),
        "network_tiles1": (
            net_xml,
            work / f"{NETWORK}.tiles1.blob",
            dict(n3_reference.ONE_TILE),
        ),
        "layer": (layer_xml, work / f"{LAYER}.default.blob", {}),
    }
    references: dict[str, Any] = {}
    for key, (xml, blob, extra) in jobs.items():
        compiled = n3_reference.run_child(xml, blob, extra)
        if not compiled["ok"]:
            print(json.dumps({key: compiled}, indent=2))
            return 1
        references[key] = {
            "model": NETWORK if key.startswith("network") else LAYER,
            "how": "installed compiler, offline NPU_PLATFORM=5010, "
            + (
                f"{', '.join(f'{k}={v}' for k, v in extra.items())}, "
                if extra
                else "default configuration, "
            )
            + "NPU hidden (ZE_ENABLE_ALT_DRIVERS names a driver that does not exist)",
            "openvino_version": compiled["openvino_version"],
            "config": compiled["config"],
            "deterministic": compiled["deterministic"],
            **summarise(blob, args.objdump, work),
        }
    references["network"]["equals_p4_blob"] = references["network"][
        "sha256"
    ].startswith(NETWORK_P4_SHA256)
    references["layer"]["equals_n3c_installed_blob"] = (
        references["layer"]["sha256"] == LAYER_INSTALLED_SHA256
    )
    record: dict[str, Any] = {
        "schema": "npu-mlir/n4-reference/1",
        "what": "Intel's references for N4, made offline with the NPU hidden: "
        "how each was made and what it holds by structure. No blob bytes, IR "
        "or weights are recorded.",
        "started_utc": started.isoformat(timespec="seconds"),
        "network_choice": {
            "chosen": NETWORK,
            "why": "Of the suite's seven networks, conv_bn_relu_stack, "
            "dilated_stack and inception_block compile with SHAVE kernels "
            "(their installed -O0 blobs hold shave.kernel sections), as does "
            "lenet (its N2 blob, equal to the installed one, holds them); "
            "lenet_batched is lenet at batch 2 and was not considered further; "
            "depthwise_separable and resnet_block are DPU and DMA only. "
            "resnet_block was chosen because its layers are the ones N3 "
            "already writes (convolutions, the NCE permute's elementwise add) "
            "plus a ReLU, a per-channel scale and a residual add, while "
            "depthwise_separable needs a depthwise convolution and an average "
            "pool, two DPU task types N3 does not write. Its installed blob is "
            "known good (P4 ran it: 909b8b43, 44.2 us) and its intermediates "
            "are 1 KiB each.",
            "considered_first": "conv_bn_relu_stack: refused, SHAVE "
            "(shave.kernel, task.shave.invocation and task.shave.range "
            "sections in its installed blob)",
        },
        "references": references,
        "new_in_n4": NEW_IN_N4,
    }
    if not args.skip_view:
        view = view_network(
            net_xml, work / f"{NETWORK}.tiles1.blob", work, args.objdump
        )
        record["network_tiles1_view"] = {
            "how": "N0's self-built compiler, --init-compiler with one DPU group "
            "and --mlir-print-debuginfo, the IR printed before "
            f"{n1_compiler_view.PRINT_BEFORE}",
            "ok": view["ok"],
            "comparison": view.get("comparison"),
            "asm_ops": view.get("asm_ops"),
        }
    text = json.dumps(record, indent=1) + "\n"
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    for key, ref in references.items():
        print(
            f"{key}: {ref['sha256'][:16]} {ref['bytes']} B, "
            f"{ref['compatibility_string']}, {ref['barriers']} barriers, "
            f"deterministic {ref['deterministic']}"
        )
    print(f"wrote {out}")
    ok = all(
        r["deterministic"] and r["round_trip"]["identical"] for r in references.values()
    )
    ok = ok and references["layer"]["equals_n3c_installed_blob"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
