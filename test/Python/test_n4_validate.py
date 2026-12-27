# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4's validator, ``scripts/n4_validate.py`` (ADR 0067).

It runs N3's checks, five more for a program of several tasks on several
tiles, and since N4-C one for every variant's IDU workload (D-0113),
which also fails on the blob that lost the device where this machine has
it. The tests emit the residual block of
test/Target/NPUNative/network.mlir on three tiles, decode it with
npu-objdump (the NPU hidden), and break one thing at a time in the blob's
bytes, at the place npu-objdump's field tables give, so each new check is
shown failing on what it is for. The committed probe blob stands for
Intel's blobs here; the full set of Intel's N1 to N4 blobs is in
experiments/n4/validator.json.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import REPO, find_tool

NETWORK = REPO / "test" / "Target" / "NPUNative" / "network.mlir"
PROBE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


n3 = _load("n3_validate")
n4 = _load("n4_validate")


def failed(blob: Path) -> dict[str, list[str]]:
    entry = n4.validate_file(blob, None, find_tool("npu-objdump"))
    assert "error" not in entry, entry.get("error")
    return {
        name: check["problems"]
        for name, check in entry["checks"].items()
        if not check["ok"]
    }


def field_of(
    doc: dict[str, Any], section: str, kind: str, index: int
) -> dict[str, Any]:
    desc: dict[str, Any] = next(
        d
        for d in doc["decode"]["descriptors"]
        if d["section"] == section and d["kind"] == kind and d["index"] == index
    )
    return desc


def set_field(
    blob: Path,
    doc: dict[str, Any],
    changes: list[tuple[str, str, int, str, int]],
    name: str,
) -> Path:
    """The blob with each (section, kind, index, field, value) written."""
    data = bytearray(blob.read_bytes())
    for section, kind, index, fname, value in changes:
        register, sub = fname.split(".")
        rows = doc["decode"]["tables"]["descriptors"][kind]["fields"]
        row = next(r for r in rows if r[0] == register and r[3] == sub)
        desc = field_of(doc, section, kind, index)
        start = next(s for s in doc["inventory"]["sections"] if s["name"] == section)[
            "offset"
        ]
        at, bit, width = start + desc["offset"] + row[1], row[4], row[5]
        nbytes = (bit + width + 7) // 8
        word = int.from_bytes(data[at : at + nbytes], "little")
        mask = ((1 << width) - 1) << bit
        word = (word & ~mask) | ((value << bit) & mask)
        data[at : at + nbytes] = word.to_bytes(nbytes, "little")
    out = blob.with_name(f"{name}.blob")
    out.write_bytes(bytes(data))
    return out


@pytest.fixture(scope="module")
def network(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    find_tool("npu-objdump")
    blob = tmp_path_factory.mktemp("n4v") / "network.blob"
    done = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(NETWORK),
            "--ovir-to-native",
            "--native-tiles=3",
            "-o",
            str(blob),
        ],
        capture_output=True,
        env=n3.hidden_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    doc: dict[str, Any] = n3.decode(blob, find_tool("npu-objdump"))
    return blob, doc


def dma_with(doc: dict[str, Any], section: str, test: Any) -> dict[str, Any]:
    desc: dict[str, Any] = next(
        d
        for d in doc["decode"]["descriptors"]
        if d["kind"] == "dma" and d["section"] == section and test(d["fields"])
    )
    return desc


# =============================================================================
# Passing.
# =============================================================================


def test_the_writers_network_passes_every_check(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, _ = network
    entry = n4.validate_file(blob, None, find_tool("npu-objdump"))
    assert entry["ok"], entry["checks"]
    assert set(entry["checks"]) == set(n4.CHECKS)
    notes = entry["checks"]["barrier_order"]["notes"]
    assert any("tasks ran in order" in n for n in notes)
    assert any(
        "reads of intermediates" in n for n in entry["checks"]["intermediates"]["notes"]
    )


def test_intels_probe_blob_passes() -> None:
    entry = n4.validate_file(PROBE, None, find_tool("npu-objdump"))
    assert entry["ok"], entry["checks"]


def test_the_command_line_passes_and_records(
    network: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    blob, _ = network
    out = tmp_path / "record.json"
    code = n4.main(
        [str(blob), "--record", str(out), "--objdump", str(find_tool("npu-objdump"))]
    )
    assert code == 0
    record = json.loads(out.read_text("utf-8"))
    assert record["schema"] == "n4-validate/1"
    assert record["checks"] == list(n4.CHECKS)
    assert record["blobs"][0]["ok"] is True


# =============================================================================
# Each new check, failing on what it is for.
# =============================================================================


def test_barrier_order_fails_on_a_task_before_the_barriers_are_programmed(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    # The weights DMA heads the second port's list and waits on the start
    # barrier; without that wait nothing orders it after the programming.
    weights = dma_with(doc, "task.dma.1.0", lambda f: True)
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dma.1.0",
                "dma",
                weights["index"],
                "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
                0,
            )
        ],
        "unprogrammed",
    )
    problems = failed(mutated)
    assert "barrier_order" in problems
    assert any("before" in p and "programs it" in p for p in problems["barrier_order"])


def test_barrier_order_fails_on_a_wait_that_cannot_be_met(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    # A tile's input band waits on the final barrier, which only the output
    # DMAs signal, and they wait on the band's consumers.
    band = dma_with(
        doc,
        "task.dma.0.0",
        lambda f: f.get("dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower") == 2,
    )
    final = field_of(doc, "program.mapped_inference", "managed_mapped_inference", 1)[
        "fields"
    ]["MMI_final_barrier.MMI_final_barrier"]
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dma.0.0",
                "dma",
                band["index"],
                "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
                1 << final,
            )
        ],
        "deadlock",
    )
    problems = failed(mutated)
    assert any("no task can start" in p for p in problems["barrier_order"])


def test_per_tile_tasks_fails_on_a_variant_naming_a_missing_invariant(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dpu.variant.1.0",
                "dpu_variant",
                1,
                "invariant_index_.invariant_index_",
                9,
            )
        ],
        "index",
    )
    assert "per_tile_tasks" in failed(mutated)


def test_per_tile_tasks_fails_on_a_fetch_into_another_tile(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    tile1 = 1 << (n3.TILE_SHIFT + 1)
    fetch = dma_with(
        doc,
        "task.dma.0.0",
        lambda f: f.get("dma_dst_addr.dma_dst", 0) & (0x3F << n3.TILE_SHIFT) == tile1,
    )
    value = fetch["fields"]["dma_dst_addr.dma_dst"]
    moved = (value & ~(0x3F << n3.TILE_SHIFT)) | (1 << n3.TILE_SHIFT)
    mutated = set_field(
        blob,
        doc,
        [("task.dma.0.0", "dma", fetch["index"], "dma_dst_addr.dma_dst", moved)],
        "fetch",
    )
    problems = failed(mutated)
    assert any("not tile 1 alone" in p for p in problems["per_tile_tasks"])


def test_cmx_per_tile_fails_on_dpus_used_that_are_not_the_programs_tiles(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    mutated = set_field(
        blob,
        doc,
        [
            (
                "program.mapped_inference",
                "managed_mapped_inference",
                1,
                "MMI_dpu_used.MMI_dpu_used",
                3,
            )
        ],
        "dpu_used",
    )
    assert "cmx_per_tile" in failed(mutated)


def test_cmx_per_tile_fails_on_a_tile_without_its_stacks(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    mutated = set_field(
        blob,
        doc,
        [
            (
                "program.mapped_inference",
                "mapped_inference",
                0,
                "MiNNRTCfg_stack_4.MiNNRTCfg_stack_4",
                0,
            )
        ],
        "stacks",
    )
    assert "cmx_per_tile" in failed(mutated)


def test_dma_tiles_fails_when_no_dma_reads_a_tiles_results(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    tile2 = 1 << (n3.TILE_SHIFT + 2)
    changes = []
    for section in ("task.dma.0.1", "task.dma.1.1"):
        out = dma_with(
            doc,
            section,
            lambda f: f.get("dma_src_addr.dma_src", 0) & (0x3F << n3.TILE_SHIFT)
            == tile2,
        )
        value = out["fields"]["dma_src_addr.dma_src"]
        moved = (value & ~(0x3F << n3.TILE_SHIFT)) | (1 << (n3.TILE_SHIFT + 1))
        changes.append((section, "dma", out["index"], "dma_src_addr.dma_src", moved))
    mutated = set_field(blob, doc, changes, "outputs")
    problems = failed(mutated)
    assert any("tile 2" in p for p in problems["dma_tiles"])


def test_intermediates_fails_on_a_read_of_what_is_written_later(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    # The first convolution of tile 0 reads the elementwise add's output,
    # which the tile's last task writes.
    last = field_of(doc, "task.dpu.invariant.0.0", "dpu_invariant", 3)
    later = last["fields"]["odu_ac_base.ac_base"] << 4
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dpu.invariant.0.0",
                "dpu_invariant",
                1,
                "act_offset0.act_offset0",
                later,
            )
        ],
        "later",
    )
    problems = failed(mutated)
    assert any("no task before it wrote" in p for p in problems["intermediates"])


#: The program writer's mb_conv on three tiles that lost the device in N4-C
#: (D-0113), where this machine has it.
LOST = Path(
    "C:/dev/n0/work/n4/emit/mb_conv_c64_h56_k3_f16.t3/mb_conv_c64_h56_k3_f16.blob"
)
LOST_SHA256 = "189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8"


def test_idu_workloads_fails_on_a_workload_of_the_output_rows(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    # Tile 1's first convolution has no pads: its output band of rows needs
    # two input rows more than it writes. N4-C's fault wrote the output's.
    conv = field_of(doc, "task.dpu.variant.1.0", "dpu_variant", 1)["fields"]
    rows = conv["te_end0.te_end_y"] - conv["te_beg0.te_beg_y"] + 1
    assert conv["workload_size0.workload_size_y"] == rows + 2
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dpu.variant.1.0",
                "dpu_variant",
                1,
                "workload_size0.workload_size_y",
                rows,
            )
        ],
        "output_rows",
    )
    problems = failed(mutated)
    assert list(problems) == ["idu_workloads"]
    assert any(
        f"reads {rows} input y for {rows} output y" in p and f"is {rows + 2}" in p
        for p in problems["idu_workloads"]
    )


def test_idu_workloads_fails_on_a_workload_outside_its_input(
    network: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = network
    mutated = set_field(
        blob,
        doc,
        [
            (
                "task.dpu.variant.2.0",
                "dpu_variant",
                1,
                "workload_start0.workload_start_y",
                1,
            )
        ],
        "outside",
    )
    problems = failed(mutated)
    assert any("outside its invariant's" in p for p in problems["idu_workloads"])


@pytest.mark.skipif(not LOST.is_file(), reason="N4-C's blob is not on this machine")
def test_idu_workloads_fails_on_the_blob_that_lost_the_device() -> None:
    assert n3.sha256_file(LOST) == LOST_SHA256
    problems = failed(LOST)
    assert list(problems) == ["idu_workloads"]
    assert len(problems["idu_workloads"]) == 3


# =============================================================================
# The pieces.
# =============================================================================


def test_dma_rows_multiplies_the_dimensions() -> None:
    desc = {
        "fields": {
            "dma_cfg_fields.dma_cfg_fields_num_dim": 2,
            "dma_dim_size.dma_dim_size_dst_1": 3,
            "dma_dim_size_2.dma_dim_size_dst_2": 1,
        }
    }
    assert n4.dma_rows(desc, "dst") == 8
    assert n4.dma_rows({"fields": {}}, "dst") == 1


def test_dpu_output_sizes_by_the_odu_type() -> None:
    desc = {
        "fields": {
            "odu_ac_base.ac_base": 0x100,
            "te_dim1.te_dim_x": 3,
            "te_dim0.te_dim_y": 1,
            "te_dim0.te_dim_z": 15,
            "odu_cfg.dtype": 5,
        }
    }
    assert n4.dpu_output(desc) == (0x1000, 4 * 2 * 16 * 4)


def test_a_blob_with_shave_tasks_says_what_it_cannot_check() -> None:
    v = n3.View(
        {
            "inventory": {
                "tasks": {"totals": {"shave_invocation": {"tasks": 2}}},
                "compatibility": {"fields": {"t": "1"}},
            },
            "decode": {"descriptors": [], "cmx": []},
        }
    )
    p = n4.Program(v)
    order = n4.check_barrier_order(v, p, False, 2)
    middle = n4.check_intermediates(v, p, False, 2)
    assert order.ok and middle.ok
    assert "SHAVE" in order.notes[0] and "SHAVE" in middle.notes[0]
