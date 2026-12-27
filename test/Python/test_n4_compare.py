# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4's comparison, ``scripts/n4_compare.py`` (ADR 0067).

The program writer's blobs are compared with Intel's by structure and by
field, and every difference must fall in a named category or the verdict
fails. The tests check the categories and the reasons on fields and
sections stated here, the comparison of two decodes that differ in a named
and in an unnamed way, the check of a weight table, and the recorded
result in experiments/n4/comparison.json.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import REPO


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


nc = _load("n4_compare")


@pytest.mark.parametrize(
    ("field", "category"),
    [
        ("act_offset0.act_offset0", "cmx-layout"),
        ("odu_ac_base.ac_base", "cmx-layout"),
        ("barriers_wait_mask_lo_.barriers_wait_mask_lo_", "barriers"),
        ("tb_producer_count.tb_producer_count", "barriers"),
        ("te_dim0.te_dim_y", "extents"),
        ("workload_size1.pad_count_up", "extents"),
        ("halo_region0A.enable", "halo"),
        ("odu_cfg.mode", "channels"),
        ("te_dim0.te_dim_z", "channels"),
        ("odu_cfg.nthw", "activation-reuse"),
        ("MMI_dma_from_cmx_used.MMI_dma_from_cmx_used", "dma-plan"),
        ("variant_count_.variant_count_", "variants"),
    ],
)
def test_a_field_falls_in_its_category(field: str, category: str) -> None:
    assert nc.classify(field) == category


@pytest.mark.parametrize(
    "field",
    [
        "ppe_fp_cfg.ppe_fp_convert",
        "odu_cfg.dtype",
        "kernel_pad_cfg.kernel_x",
        "MMI_dpu_used.MMI_dpu_used",
        "dma_cfg_fields.dma_cfg_fields_conversion_cfg",
    ],
)
def test_a_field_both_plans_hold_by_one_rule_is_in_no_category(field: str) -> None:
    assert nc.classify(field) is None


def test_sections_have_reasons_and_unknown_ones_do_not() -> None:
    for name in (
        "info.compiler.hash",
        "buffer.Constant.0.constant",
        "task.dpu.invariant.2.0",
        "rela.task.dma.0.1.symtab",
        "buffer.CMX_NN.1",
    ):
        assert nc.section_reason(name), name
    assert nc.section_reason("MetadataSection") is None
    assert nc.section_reason("meta.PlatformInfo") is None


def test_tile_bits_alone_are_one_address_on_two_tiles() -> None:
    assert nc.tile_bits_only(0x40206280, 0x40406280)
    assert not nc.tile_bits_only(0x40206280, 0x40406290)
    assert not nc.tile_bits_only("a", "b")


def doc(*descs: dict[str, Any]) -> dict[str, Any]:
    return {"decode": {"descriptors": list(descs)}}


def dpu(section: str, **fields: int) -> dict[str, Any]:
    return {"kind": "dpu_invariant", "section": section, "index": 0, "fields": fields}


def test_compare_fields_names_every_difference() -> None:
    a = doc(dpu("task.dpu.invariant.0.0", **{"act_offset0.act_offset0": 1}))
    b = doc(dpu("task.dpu.invariant.0.0", **{"act_offset0.act_offset0": 2}))
    out = nc.compare_fields(a, b)
    assert out["unexplained"] == []
    assert out["differing_by_category"] == {
        "cmx-layout": {"act_offset0.act_offset0": 1}
    }
    c = doc(dpu("task.dpu.invariant.0.0", **{"odu_cfg.dtype": 4}))
    d = doc(dpu("task.dpu.invariant.0.0", **{"odu_cfg.dtype": 5}))
    assert nc.compare_fields(c, d)["unexplained"] == [
        "task.dpu.invariant.0.0[0] odu_cfg.dtype"
    ]


def test_records_in_different_numbers_need_a_reason() -> None:
    a = doc({"kind": "dma", "section": "task.dma.0.0", "index": 0, "fields": {}})
    out = nc.compare_fields(a, doc())
    assert out["records_in_different_numbers"]["dma"]["reason"]
    assert out["unexplained"] == []
    b = doc({"kind": "shave", "section": "x", "index": 0, "fields": {}})
    assert nc.compare_fields(b, doc())["unexplained"] == ["shave: 1 records, not 0"]


def test_table_check_sees_weight_pointers_alone(tmp_path: Path) -> None:
    # One tile: 64 bytes of enqueue words, 256 of barrier words, a table of
    # two channels, then weights.
    start = 64 + 256
    native = bytearray(start + 32 + 8)
    reference = bytearray(native)
    for k in range(2):
        struct.pack_into("<4I", native, start + 16 * k, 1000 + k, 7, 8, 9)
        struct.pack_into("<4I", reference, start + 16 * k, 500 + k, 7, 8, 9)
    paths = []
    for name, data in (("n.bin", native), ("r.bin", reference)):
        path = tmp_path / name
        path.write_bytes(bytes(data))
        paths.append(path)
    section = {
        "name": "buffer.Constant.0.constant",
        "in_file": True,
        "offset": 0,
        "size": len(native),
    }
    d = {"inventory": {"sections": [section]}}
    out = nc.table_check(paths[0], paths[1], d, d, 1, 2)
    assert out is not None
    assert out["weights_equal"] and out["table_equal_but_weight_pointers"]
    assert out["weight_pointer_offsets"] == [500]


def test_the_recorded_comparison_is_explained() -> None:
    path = REPO / "experiments" / "n4" / "comparison.json"
    if not path.is_file():
        pytest.skip("experiments/n4/comparison.json is not written yet")
    record = json.loads(path.read_text("utf-8"))
    assert record["verdict"] == "explained"
    assert set(record["stages"]) == {"C", "D", "E"}
    assert all(record["prediction"]["structure_matches"].values())
    assert record["stages"]["E"]["against_stage_c"]["same_tasks"] is True
    constants = record["stages"]["D"]["constants"]
    assert constants["weights_equal"] and constants["table_equal_but_weight_pointers"]
    committed = datetime.datetime.fromisoformat(record["prediction"]["committed"])
    started = datetime.datetime.fromisoformat(
        record["prediction"]["comparison_started_utc"]
    )
    assert committed < started


def test_the_comparison_refuses_a_visible_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nc.n3_validate, "NO_DRIVER", str(REPO / "pyproject.toml"))
    with pytest.raises(SystemExit, match="hides the NPU"):
        nc.main(["compare"])
