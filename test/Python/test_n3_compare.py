# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3's comparison of the emitter's blob with Intel's one-tile reference,
``scripts/n3_compare.py`` (ADR 0066).

The comparison must find no difference between a blob and itself, explain
a difference in ``perf.metrics`` ticks and activity factor and in
``info.compiler.hash``, and refuse to explain any other: the tests make
each case from the emitter's blob of test/Target/NPUNative/conv.mlir.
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

CONV = REPO / "test" / "Target" / "NPUNative" / "conv.mlir"


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


nc = _load("n3_compare")


@pytest.fixture(scope="module")
def blob(tmp_path_factory: pytest.TempPathFactory) -> Path:
    find_tool("npu-objdump")
    out = tmp_path_factory.mktemp("n3c") / "conv.blob"
    done = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(CONV),
            "--ovir-to-native",
            "-o",
            str(out),
        ],
        capture_output=True,
        env=nc.n3_validate.hidden_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return out


def section(blob: Path, name: str) -> dict[str, Any]:
    doc = nc.n3_validate.decode(blob, find_tool("npu-objdump"))
    found: dict[str, Any] = next(
        s for s in doc["inventory"]["sections"] if s["name"] == name
    )
    return found


def mutate(blob: Path, name: str, at: int, out: str) -> Path:
    s = section(blob, name)
    data = bytearray(blob.read_bytes())
    data[s["offset"] + at] ^= 0xFF
    path = blob.with_name(out)
    path.write_bytes(bytes(data))
    return path


def test_a_blob_equals_itself(blob: Path) -> None:
    pair = nc.compare_pair(blob, blob, find_tool("npu-objdump"))
    assert pair["section_table_equal"] is True
    assert pair["differing_bytes_total"] == 0
    assert pair["field_difference_count"] == 0
    assert pair["unexplained"] == []
    assert pair["after_elf"]["native_padding_is_zero_to_page"] is True


def test_ticks_activity_factor_and_hash_are_explained(blob: Path) -> None:
    other = mutate(blob, "perf.metrics", 16, "ticks.blob")
    other = mutate(other, "perf.metrics", 316, "activity.blob")
    other = mutate(other, "info.compiler.hash", 20, "hash.blob")
    pair = nc.compare_pair(other, blob, find_tool("npu-objdump"))
    assert pair["unexplained"] == []
    assert pair["differing_bytes_outside_hash_and_perf"] == 0
    assert {s["section"] for s in pair["differing_sections"]} == {
        "perf.metrics",
        "info.compiler.hash",
    }


def test_a_perf_table_difference_is_not_explained(blob: Path) -> None:
    other = mutate(blob, "perf.metrics", 0, "freq.blob")
    pair = nc.compare_pair(other, blob, find_tool("npu-objdump"))
    assert pair["unexplained"] == ["perf.metrics"]


def test_a_difference_elsewhere_is_counted_and_not_explained(blob: Path) -> None:
    other = mutate(blob, "buffer.Constant.0.constant", 300, "constant.blob")
    pair = nc.compare_pair(other, blob, find_tool("npu-objdump"))
    assert "buffer.Constant.0.constant" in pair["unexplained"]
    assert pair["differing_bytes_outside_hash_and_perf"] == 1


def test_the_command_line_writes_the_verdict(blob: Path, tmp_path: Path) -> None:
    out = tmp_path / "comparison.json"
    code = nc.main(
        [
            "compare",
            "--native",
            str(blob),
            "--reference",
            str(blob),
            "--out",
            str(out),
            "--objdump",
            str(find_tool("npu-objdump")),
            "--extra",
            "same",
            str(blob),
            str(blob),
        ]
    )
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["verdict"]["all_differences_explained"] is True
    assert document["verdict"]["prediction"]["bytes_outcome"] == 0
    assert document["other_layers"]["same"]["comparison"]["differing_bytes_total"] == 0
    assert document["other_layers_note"]


def test_explain_names_what_it_cannot_explain() -> None:
    ok, why = nc.explain("perf.metrics", [3, 20])
    assert not ok and "outside ticks" in why
    assert nc.explain("task.dma.0.0", [0]) == (False, "no explanation")
