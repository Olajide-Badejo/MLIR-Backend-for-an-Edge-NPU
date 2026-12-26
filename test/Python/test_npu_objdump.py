# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-objdump on real blobs, and a mutation fuzz test of its ELF reader.

Two blobs are used: the committed lit fixture, and a blob compiled offline
for platform 5010 by ``scripts/probe_npu.py --offline`` at test time, so a
newer compiler's output is exercised too. Offline compilation needs no NPU
and runs on Windows (D-0075); elsewhere the offline blob's tests skip only
when the probe proved the compiler library absent, as in
``test_probe_npu.py``.

The fuzz test mutates both blobs (truncations, byte flips, section header
and ELF header field corruption) under fixed seeds and requires, for every
case, that npu-objdump either reads the file (exit 0, valid JSON) or refuses
it (exit 1 with ``npu-objdump: error: <file>: <reason>``). Anything else, a
crash, a hang, another exit code or a silent failure, fails the test with the
seed that reproduces it. The fixture is fuzzed a second time with
``--decode`` (N1, ADR 0064), whose reader of descriptors, symbols and
relocations is held to the same rule.

The tool is found by ``conftest.find_tool``; with ``NPU_REQUIRE_TOOLS=1``
(CI's build-and-test) a missing tool fails instead of skipping.
"""

from __future__ import annotations

import json
import os
import random
import re
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO, find_tool

FIXTURE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"
PROBE = REPO / "scripts" / "probe_npu.py"

# Cases per source blob. The default keeps the suite under a minute; set
# NPU_FUZZ_CASES higher for a longer campaign.
FUZZ_CASES = int(os.environ.get("NPU_FUZZ_CASES", "400"))

ELF64_EHDR = 64
ELF64_SHDR = 64
# (offset, struct format) of the section header fields, ELF64 little endian.
SHDR_FIELDS = {
    "sh_name": (0, "<I"),
    "sh_type": (4, "<I"),
    "sh_flags": (8, "<Q"),
    "sh_offset": (24, "<Q"),
    "sh_size": (32, "<Q"),
    "sh_link": (40, "<I"),
    "sh_info": (44, "<I"),
    "sh_addralign": (48, "<Q"),
    "sh_entsize": (56, "<Q"),
}
EHDR_FIELDS = {
    "e_shoff": (40, "<Q"),
    "e_shentsize": (58, "<H"),
    "e_shnum": (60, "<H"),
    "e_shstrndx": (62, "<H"),
}


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture(scope="module")
def offline_blob(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("offline")
    report_path = tmp / "probe.json"
    blob_path = tmp / "offline.blob"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROBE),
            "--offline",
            "--json",
            str(report_path),
            "--blob",
            str(blob_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = proc.stdout + proc.stderr
    assert report_path.is_file(), f"no probe report:\n{output}"
    report = json.loads(report_path.read_text("utf-8"))
    if report["result"] == "compiler-unavailable" and sys.platform != "win32":
        pytest.skip(
            "the OpenVINO NPU compiler is not in this install, so offline "
            f"compilation cannot run here: {report['missing_library']}"
        )
    assert proc.returncode == 0 and report["result"] == "pass", output
    return blob_path


def run(
    tool: Path, *args: str, timeout: float = 30
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(tool), *args], capture_output=True, text=True, timeout=timeout
    )


def inventory(tool: Path, blob: Path) -> dict[str, Any]:
    proc = run(tool, "--json", str(blob))
    assert proc.returncode == 0, proc.stderr
    data: dict[str, Any] = json.loads(proc.stdout)
    return data


def check_full_inventory(data: dict[str, Any], blob: Path) -> None:
    """What every reference blob must show: the brief's inventory items."""
    assert data["schema"] == "npu-objdump/1"
    assert data["blob"]["file"] == blob.name
    assert data["blob"]["bytes"] == blob.stat().st_size
    inv = data["inventory"]
    assert inv["warnings"] == []
    assert inv["compatibility"]["fields"]["npu"] == "5010"
    assert inv["metadata"]["name"] == "MetadataSection"
    assert inv["metadata"]["size"] > 0
    tasks = inv["tasks"]
    assert tasks["counts_inferred"] is True
    assert tasks["per_tile"], "no task sections per tile"
    assert tasks["totals"]["dpu_invariant"]["tasks"] >= 1
    assert tasks["totals"]["dpu_variant"]["tasks"] >= 1
    assert tasks["totals"]["dma"]["tasks"] >= 1
    assert inv["barriers"]["tasks"] >= 1
    mem = inv["memory"]
    assert mem["cmx"] and mem["cmx_total"] > 0
    assert mem["cmx_metadata"] is not None
    assert [d["name"] for d in mem["ddr"]] == ["buffer.DDR.0"]
    # D-0073: the CMX allocations are larger than the file and still read.
    assert mem["cmx_total"] > data["blob"]["bytes"]
    names = {s["name"] for s in inv["sections"]}
    assert {"MetadataSection", "compatibility_string"} <= names


def test_inventories_the_committed_fixture(objdump: Path) -> None:
    data = inventory(objdump, FIXTURE)
    check_full_inventory(data, FIXTURE)
    assert data["blob"]["sha256"] == (
        "ce74c15b3ced24f0efb6522b371c672c25c030805bbf7c197b68e79acd48d580"
    )


def test_inventories_an_offline_compiled_blob(
    objdump: Path, offline_blob: Path
) -> None:
    data = inventory(objdump, offline_blob)
    check_full_inventory(data, offline_blob)


def test_text_output_names_every_part(objdump: Path) -> None:
    proc = run(objdump, str(FIXTURE))
    assert proc.returncode == 0, proc.stderr
    for heading in (
        "compatibility: ",
        "metadata: MetadataSection",
        "sections by kind:",
        "tasks per tile",
        "barriers: ",
        "memory:",
        "notes:",
    ):
        assert heading in proc.stdout, heading
    assert "warning:" not in proc.stdout


def test_refuses_a_missing_file(objdump: Path, tmp_path: Path) -> None:
    proc = run(objdump, str(tmp_path / "absent.blob"))
    assert proc.returncode == 1
    assert proc.stderr.startswith("npu-objdump: error: absent.blob: cannot read")


# ---------------------------------------------------------------------------
# The mutation fuzz test.
# ---------------------------------------------------------------------------


def _put(data: bytearray, at: int, fmt: str, value: int) -> None:
    size = struct.calcsize(fmt)
    if at + size <= len(data):
        struct.pack_into(fmt, data, at, value & ((1 << (8 * size)) - 1))


def _extreme(rng: random.Random, size: int, file_size: int) -> int:
    return rng.choice(
        [
            0,
            1,
            file_size - 1,
            file_size,
            file_size + 1,
            (1 << (8 * size)) - 1,
            (1 << (8 * size - 1)),
            rng.randrange(1 << (8 * size)),
            rng.randrange(max(file_size, 1)),
        ]
    )


def mutate(blob: bytes, seed: int) -> tuple[str, bytes]:
    """One mutated copy of ``blob`` and a description, fixed by ``seed``."""
    rng = random.Random(seed)
    data = bytearray(blob)
    shoff = struct.unpack_from("<Q", blob, 40)[0]
    shnum = struct.unpack_from("<H", blob, 60)[0]
    kind = seed % 4
    if kind == 0:
        # Truncation: anywhere, but weighted towards the header and the
        # section header table, where the reader's first checks are.
        table_end = shoff + shnum * ELF64_SHDR
        cut = rng.choice(
            [
                rng.randrange(ELF64_EHDR + 1),
                rng.randrange(ELF64_EHDR, max(table_end, ELF64_EHDR + 1) + 1),
                rng.randrange(len(blob)),
            ]
        )
        return f"truncate to {cut} bytes", bytes(data[:cut])
    if kind == 1:
        flips = rng.randint(1, 16)
        where = []
        for _ in range(flips):
            at = rng.randrange(len(data))
            data[at] ^= 1 << rng.randrange(8)
            where.append(at)
        return f"flip bits at {sorted(where)}", bytes(data)
    if kind == 2:
        fields = []
        for _ in range(rng.randint(1, 3)):
            index = rng.randrange(shnum)
            name, (off, fmt) = rng.choice(list(SHDR_FIELDS.items()))
            value = _extreme(rng, struct.calcsize(fmt), len(blob))
            _put(data, shoff + index * ELF64_SHDR + off, fmt, value)
            fields.append(f"section {index} {name}={value:#x}")
        return "corrupt " + ", ".join(fields), bytes(data)
    name, (off, fmt) = rng.choice(list(EHDR_FIELDS.items()))
    value = _extreme(rng, struct.calcsize(fmt), len(blob))
    _put(data, off, fmt, value)
    return f"corrupt ELF header {name}={value:#x}", bytes(data)


def _fuzz(objdump: Path, blob: Path, tmp_path: Path, *flags: str) -> Counter[str]:
    source = blob.read_bytes()
    outcomes: Counter[str] = Counter()
    case = tmp_path / "case.blob"
    for seed in range(FUZZ_CASES):
        what, mutated = mutate(source, seed)
        case.write_bytes(mutated)
        try:
            proc = run(objdump, "--json", *flags, str(case), timeout=20)
        except subprocess.TimeoutExpired:
            pytest.fail(f"seed {seed} ({what}): npu-objdump hung")
        where = f"seed {seed} ({what})"
        if proc.returncode == 0:
            json.loads(proc.stdout)
            outcomes["read"] += 1
            continue
        assert (
            proc.returncode == 1
        ), f"{where}: exit {proc.returncode:#x}, not 0 or 1: {proc.stderr[-2000:]}"
        prefix = "npu-objdump: error: case.blob: "
        assert proc.stderr.startswith(prefix), f"{where}: {proc.stderr!r}"
        reason = proc.stderr[len(prefix) :].strip()
        assert reason, f"{where}: no reason given"
        assert proc.stdout == "", f"{where}: output despite the error"
        # The reason without the section it names, for a short summary.
        category = re.sub(r"section \d+( '[^']*')?", "section", reason)
        outcomes["refused: " + category.split(":")[0]] += 1
    return outcomes


def test_fuzz_the_committed_fixture(objdump: Path, tmp_path: Path) -> None:
    outcomes = _fuzz(objdump, FIXTURE, tmp_path)
    print(f"{FUZZ_CASES} cases: {dict(outcomes)}")
    # The mutations must reach both sides: some files read, most refused.
    assert outcomes["read"] > 0
    assert sum(v for k, v in outcomes.items() if k != "read") > 0


def test_fuzz_the_committed_fixture_decoded(objdump: Path, tmp_path: Path) -> None:
    outcomes = _fuzz(objdump, FIXTURE, tmp_path, "--decode")
    print(f"{FUZZ_CASES} cases: {dict(outcomes)}")
    assert outcomes["read"] > 0
    assert sum(v for k, v in outcomes.items() if k != "read") > 0


def test_fuzz_an_offline_compiled_blob(
    objdump: Path, offline_blob: Path, tmp_path: Path
) -> None:
    outcomes = _fuzz(objdump, offline_blob, tmp_path)
    print(f"{FUZZ_CASES} cases: {dict(outcomes)}")
    assert outcomes["read"] > 0
    assert sum(v for k, v in outcomes.items() if k != "read") > 0


def test_mutations_are_reproducible() -> None:
    source = FIXTURE.read_bytes()
    for seed in (0, 1, 2, 3, 97):
        assert mutate(source, seed) == mutate(source, seed)
