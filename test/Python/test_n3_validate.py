# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3's static validator, ``scripts/n3_validate.py`` (ADR 0066).

The validator must pass on blobs Intel's compiler wrote and on the native
emitter's, and fail on a blob with any one rule broken. The tests emit the
small convolution of test/Target/NPUNative/conv.mlir, decode it with
npu-objdump (with the NPU hidden), and then break one thing at a time in
the blob's bytes, at the place npu-objdump's own field tables give, so each
check is shown to catch what it is for. The committed probe convolution
blob (N1) stands for Intel's blobs here; the full set of N1 and N2 blobs is
in experiments/n3/validator.json.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import REPO, find_tool

CONV = REPO / "test" / "Target" / "NPUNative" / "conv.mlir"
PROBE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


nv = _load("n3_validate")


def emit(tmp_path: Path) -> Path:
    import subprocess

    blob = tmp_path / "conv.blob"
    done = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(CONV),
            "--ovir-to-native",
            "-o",
            str(blob),
        ],
        capture_output=True,
        env=nv.hidden_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return blob


def failed(blob: Path, model: Any = None) -> set[str]:
    entry = nv.validate_file(blob, model, find_tool("npu-objdump"))
    assert "error" not in entry, entry.get("error")
    return {name for name, check in entry["checks"].items() if not check["ok"]}


def decoded(blob: Path) -> dict[str, Any]:
    doc: dict[str, Any] = nv.decode(blob, find_tool("npu-objdump"))
    return doc


def field_place(
    doc: dict[str, Any], section: str, kind: str, index: int, name: str
) -> tuple[int, int, int]:
    """(file offset of the register, bit, width) of a descriptor field."""
    register, field = name.split(".")
    rows = doc["decode"]["tables"]["descriptors"][kind]["fields"]
    row = next(r for r in rows if r[0] == register and r[3] == field)
    desc = next(
        d
        for d in doc["decode"]["descriptors"]
        if d["section"] == section and d["kind"] == kind and d["index"] == index
    )
    start = next(s for s in doc["inventory"]["sections"] if s["name"] == section)[
        "offset"
    ]
    return start + desc["offset"] + row[1], row[4], row[5]


def set_field(
    blob: Path,
    doc: dict[str, Any],
    section: str,
    kind: str,
    index: int,
    name: str,
    value: int,
) -> Path:
    data = bytearray(blob.read_bytes())
    at, bit, width = field_place(doc, section, kind, index, name)
    nbytes = (bit + width + 7) // 8
    word = int.from_bytes(data[at : at + nbytes], "little")
    mask = ((1 << width) - 1) << bit
    word = (word & ~mask) | ((value << bit) & mask)
    data[at : at + nbytes] = word.to_bytes(nbytes, "little")
    out = blob.with_name(f"mutated.{name.replace('.', '_')}.blob")
    out.write_bytes(bytes(data))
    return out


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    find_tool("npu-objdump")
    blob = emit(tmp_path_factory.mktemp("n3v"))
    return blob, decoded(blob)


SMALL = nv.Model(
    (nv.Port((1, 16, 8, 8), "f16", "input"),),
    (nv.Port((1, 16, 8, 8), "f16", "output"),),
)


# =============================================================================
# Passing.
# =============================================================================


def test_the_emitters_blob_passes_with_its_model(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, _ = native
    assert failed(blob, SMALL) == set()


def test_intels_probe_blob_passes() -> None:
    find_tool("npu-objdump")
    assert failed(PROBE) == set()


def test_the_command_line_passes_and_records(
    native: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    blob, _ = native
    out = tmp_path / "v.json"
    code = nv.main(
        [
            str(blob),
            "--input",
            "1x16x8x8:f16:input",
            "--output",
            "1x16x8x8:f16",
            "--record",
            str(out),
            "--objdump",
            str(find_tool("npu-objdump")),
        ]
    )
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["schema"] == "n3-validate/1"
    assert document["checks"] == list(nv.CHECKS)
    assert document["blobs"][0]["ok"] is True


# =============================================================================
# Failing: one broken rule per check.
# =============================================================================


def test_decodes_whole_fails_on_a_refused_decode(
    native: tuple[Path, dict[str, Any]],
) -> None:
    _, doc = native
    broken = json.loads(json.dumps(doc))
    broken["decode"]["refusal"] = "not an NPU 5010 blob"
    results = {r.name: r for r in nv.validate(broken)}
    assert not results["decodes_whole"].ok


def test_a_blob_that_is_not_an_elf_cannot_be_validated(tmp_path: Path) -> None:
    find_tool("npu-objdump")
    blob = tmp_path / "junk.blob"
    blob.write_bytes(b"not an elf" * 100)
    code = nv.main([str(blob), "--objdump", str(find_tool("npu-objdump"))])
    assert code == 2


def test_cmx_layout_fails_on_a_moved_workspace_symbol(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    symbol = next(
        s for s in doc["decode"]["symbols"] if s["name"] == "elfsym.buffer.CMX_NN.0"
    )
    table = next(
        s for s in doc["inventory"]["sections"] if s["name"] == symbol["table"]
    )
    data = bytearray(blob.read_bytes())
    at = table["offset"] + 24 * symbol["index"] + 8  # st_value
    struct.pack_into("<Q", data, at, 0x40300000)
    mutated = blob.with_name("cmx.blob")
    mutated.write_bytes(bytes(data))
    assert "cmx_layout" in failed(mutated)


def test_dma_addresses_fails_on_a_dma_past_the_allocated_cmx(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    dma = next(
        d
        for d in doc["decode"]["descriptors"]
        if d["kind"] == "dma"
        and d["fields"]["dma_dst_addr.dma_dst"] >> 28 == 4
        and d["fields"]["dma_width.dma_width_dst"] > 64
    )
    mutated = set_field(
        blob,
        doc,
        dma["section"],
        "dma",
        dma["index"],
        "dma_dst_addr.dma_dst",
        0x40200000 | 0x1F0000,
    )
    assert "dma_addresses" in failed(mutated)


def test_dma_addresses_fails_on_an_address_in_no_buffer(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob, doc, "task.dma.0.0", "dma", 4, "dma_dst_addr.dma_dst", 0x2F020000
    )
    assert "dma_addresses" in failed(mutated)


def test_dpu_addresses_fails_on_an_output_past_the_allocated_cmx(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob,
        doc,
        "task.dpu.invariant.0.0",
        "dpu_invariant",
        1,
        "odu_ac_base.ac_base",
        0x1FFF00,
    )
    assert "dpu_addresses" in failed(mutated)


def test_dpu_addresses_fails_on_an_invariant_pointer_outside_the_metadata(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob,
        doc,
        "task.dpu.variant.0.0",
        "dpu_variant",
        0,
        "invariant_.invariant_",
        0x40200040,
    )
    assert "dpu_addresses" in failed(mutated)


def test_barrier_counts_fails_on_a_wrong_producer_count(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob,
        doc,
        "program.managedBarrier",
        "managed_barrier",
        1,
        "tb_producer_count.tb_producer_count",
        3,
    )
    assert "barrier_counts" in failed(mutated)


def test_barrier_counts_fails_on_a_task_waiting_on_an_extra_barrier(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob,
        doc,
        "task.dma.0.0",
        "dma",
        5,
        "dma_barrier_cons_mask_lower.dma_barrier_cons_mask_lower",
        0x4,
    )
    assert "barrier_counts" in failed(mutated)


def test_task_lists_fails_on_a_wrong_dma_count(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    mutated = set_field(
        blob,
        doc,
        "program.mapped_inference",
        "mapped_inference",
        0,
        "taskReferenceCount_DMA_DDR_0.taskReferenceCount_DMA_DDR_0",
        5,
    )
    assert "task_lists" in failed(mutated)


def test_task_lists_fails_on_a_broken_link(native: tuple[Path, dict[str, Any]]) -> None:
    blob, doc = native
    link = next(
        r
        for r in doc["decode"]["relocations"]
        if r["register"] == "dma_link_address" and r["target"] == "task.dma.0.0"
    )
    rela = next(s for s in doc["inventory"]["sections"] if s["name"] == link["section"])
    data = bytearray(blob.read_bytes())
    for i in range(rela["size"] // 24):
        at = rela["offset"] + 24 * i
        offset, _, addend = struct.unpack_from("<QQq", data, at)
        if offset == link["offset"]:
            struct.pack_into("<q", data, at + 16, addend + 224)
    mutated = blob.with_name("link.blob")
    mutated.write_bytes(bytes(data))
    assert "task_lists" in failed(mutated)


def test_io_matches_model_fails_on_another_model(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, _ = native
    other = nv.Model(
        (nv.Port((1, 16, 8, 8), "f32", "input"),), (nv.Port((1, 16, 8, 8), "f16", "y"),)
    )
    assert failed(blob, other) == {"io_matches_model"}


def test_io_matches_model_fails_when_the_dmas_miss_input_bytes(
    native: tuple[Path, dict[str, Any]],
) -> None:
    blob, doc = native
    reads = [
        r
        for r in doc["decode"]["relocations"]
        if r["symbol"].startswith("elfsym.io.NetworkInput")
        and r["register"] == "dma_src_addr"
    ]
    first = min(reads, key=lambda r: r["addend"])
    section = first["target"]
    index = first["descriptor"]
    width = next(
        d
        for d in doc["decode"]["descriptors"]
        if d["section"] == section and d["kind"] == "dma" and d["index"] == index
    )["fields"]["dma_width.dma_width_src"]
    mutated = set_field(
        blob, doc, section, "dma", index, "dma_width.dma_width_src", width // 2
    )
    assert "io_matches_model" in failed(mutated)


# =============================================================================
# The pieces.
# =============================================================================


def test_a_port_is_parsed_and_sized() -> None:
    port = nv.Port.parse("1x64x56x56:f16:input")
    assert port.shape == (1, 64, 56, 56) and port.name == "input"
    assert port.bytes == 64 * 56 * 56 * 2
    for bad in ("1x64:f64", "1xx2:f16", "0x2:f16", "f16"):
        with pytest.raises(ValueError):
            nv.Port.parse(bad)


def test_a_bad_port_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as raised:
        nv.main(["x.blob", "--input", "1x2:f64"])
    assert raised.value.code == 2


def test_dma_extent_adds_the_dimensions() -> None:
    desc = {
        "fields": {
            "dma_width.dma_width_dst": 16,
            "dma_cfg_fields.dma_cfg_fields_num_dim": 1,
            "dma_dim_size.dma_dim_size_dst_1": 15,
            "dma_stride_dst_1.dma_stride_dst_1": 32,
            "dma_width.dma_width_src": 256,
        }
    }
    assert nv.dma_extent(desc, "dst") == 16 + 15 * 32
    assert nv.dma_extent(desc, "src") == 256


def test_the_npu_stays_hidden() -> None:
    assert nv.hidden_env()["ZE_ENABLE_ALT_DRIVERS"] == nv.NO_DRIVER
    assert not Path(nv.NO_DRIVER).exists()
