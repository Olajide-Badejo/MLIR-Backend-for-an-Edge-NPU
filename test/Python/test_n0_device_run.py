# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The guard of ``scripts/n0_device_run.py``, which runs before the device.

Copies of the committed fixture ``test/ObjDump/Inputs/probe_conv.blob`` in a
temporary directory: the guard refuses a byte changed outside
``info.compiler.hash``, a different size and a wrong installed sha, and
accepts a copy changed only inside ``info.compiler.hash``. The real N0 pair
is checked too where ``C:/dev/n0`` exists. Nothing here touches the NPU, and
no blob is written outside the temporary directory.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import REPO, find_tool

FIXTURE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"
N0_PAIR = Path("C:/dev/n0/work/reproduce")


def _load() -> ModuleType:
    path = REPO / "scripts" / "n0_device_run.py"
    spec = importlib.util.spec_from_file_location("n0_device_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first: the script's dataclasses look their module up.
    sys.modules["n0_device_run"] = module
    spec.loader.exec_module(module)
    return module


run = _load()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_section(objdump: Path, blob: Path) -> dict[str, Any]:
    done = subprocess.run(
        [str(objdump), str(blob), "--json"], capture_output=True, text=True, check=True
    )
    sections = json.loads(done.stdout)["inventory"]["sections"]
    found = [s for s in sections if s["name"] == run.n0_reproduce.HASH_SECTION]
    assert found, "the fixture has no info.compiler.hash section"
    section: dict[str, Any] = found[0]
    return section


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture
def installed(tmp_path: Path) -> Path:
    path = tmp_path / "installed.blob"
    path.write_bytes(FIXTURE.read_bytes())
    return path


def variant(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "selfbuilt.blob"
    path.write_bytes(data)
    return path


def check(objdump: Path, installed: Path, other: Path, known: str | None = None) -> Any:
    return run.guard(
        installed,
        other,
        sha(other.read_bytes()),
        sha(installed.read_bytes()) if known is None else known,
        objdump,
    )


def test_accepts_a_change_only_inside_the_compiler_hash(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    section = hash_section(objdump, installed)
    data = bytearray(installed.read_bytes())
    start, end = section["offset"], section["offset"] + section["size"]
    text = re.search(rb"[0-9a-f]{40}", bytes(data[start:end]))
    assert text is not None
    position = start + text.start()
    data[position] = ord("0") if data[position] != ord("0") else ord("1")
    result = check(objdump, installed, variant(tmp_path, bytes(data)))
    assert result.passed, result.reasons
    assert result.comparison["differing_bytes"] == 1


def test_accepts_identical_blobs(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    result = check(objdump, installed, variant(tmp_path, installed.read_bytes()))
    assert result.passed, result.reasons


def test_refuses_a_byte_changed_outside_the_compiler_hash(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    section = hash_section(objdump, installed)
    data = bytearray(installed.read_bytes())
    # A byte before the hash section, in the program's own sections.
    position = section["offset"] - 200
    data[position] ^= 0x01
    result = check(objdump, installed, variant(tmp_path, bytes(data)))
    assert not result.passed
    assert not result.checks["differences_only_in_compiler_hash"]
    assert any("differences_only_in_compiler_hash" in r for r in result.reasons)


def test_refuses_a_different_size(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    result = check(
        objdump, installed, variant(tmp_path, installed.read_bytes() + b"\0")
    )
    assert not result.passed
    assert not result.checks["size_equal"]
    assert any("size_equal" in r for r in result.reasons)


def test_refuses_a_wrong_installed_sha(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    other = variant(tmp_path, installed.read_bytes())
    result = check(objdump, installed, other, known="0" * 64)
    assert not result.passed
    assert not result.checks["installed_is_known_good"]
    assert any("installed_is_known_good" in r for r in result.reasons)


def test_refuses_a_selfbuilt_sha_other_than_given(
    objdump: Path, installed: Path, tmp_path: Path
) -> None:
    other = variant(tmp_path, installed.read_bytes())
    result = run.guard(installed, other, "f" * 64, sha(installed.read_bytes()), objdump)
    assert not result.passed
    assert not result.checks["selfbuilt_sha256_as_given"]


def test_the_known_good_sha_is_the_p4_blob() -> None:
    assert run.known_good_sha(run.MEMBER) == (
        "b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3"
    )
    assert run.known_good_sha("no_such_member") is None


def test_every_npu_run_command_carries_both_timeouts(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from npu_compile import device

    try:
        command = device.npu_run_command(
            tmp_path / "a.blob", {"input": tmp_path / "x.npy"}, tmp_path / "out"
        )
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"npu-run is not built: {exc}")
    assert "--timeout-ms" in command and "--setup-timeout-ms" in command


@pytest.mark.skipif(not N0_PAIR.is_dir(), reason=f"{N0_PAIR} is absent")
def test_the_real_n0_pair_passes_the_guard(objdump: Path) -> None:
    installed = N0_PAIR / "mb_conv_c64_h56_k3_f16.installed.blob"
    selfbuilt = N0_PAIR / "mb_conv_c64_h56_k3_f16.selfbuilt.blob"
    result = run.guard(
        installed,
        selfbuilt,
        "000c7d6b2c23db93a7edc77f14ef8d045d6408079eeeb1ce1819a9df2bf13c4e",
        run.known_good_sha(run.MEMBER),
        objdump,
    )
    assert result.passed, result.reasons
    assert result.comparison["differing_bytes"] == 38
