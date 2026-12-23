# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Tests for scripts/probe_npu.py.

The offline test runs everywhere, CI included, and is the first real check
that OpenVINO can compile for NPU platform 5010 on a machine with no NPU. The
on-device test is marked ``npu`` and is skipped, with the reason printed, when
no NPU is present. The ELF tests need neither OpenVINO nor a device.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "probe_npu.py"


def _load_probe() -> ModuleType:
    spec = importlib.util.spec_from_file_location("probe_npu", PROBE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = _load_probe()


def _run_probe(tmp_path: Path, *extra: str) -> tuple[int, dict[str, Any], str]:
    report_path = tmp_path / "probe.json"
    blob_path = tmp_path / "probe.blob"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROBE),
            "--json",
            str(report_path),
            "--blob",
            str(blob_path),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = proc.stdout + proc.stderr
    assert report_path.is_file(), f"no JSON report written:\n{output}"
    report = json.loads(report_path.read_text("utf-8"))
    return proc.returncode, report, output


# ---------------------------------------------------------------------------
# The ELF reader, on hand built files.
# ---------------------------------------------------------------------------


def _elf64(sections: list[tuple[str, int, int, bytes | None]]) -> bytes:
    """Build a minimal little endian ELF64 REL file.

    Each section is (name, sh_type, size, payload); payload None means the
    section carries no bytes in the file and is written at offset 0, the way
    the NPU compiler writes its CMX allocations.
    """
    names = b"\0"
    name_offsets = []
    for name, *_ in sections:
        name_offsets.append(len(names))
        names += name.encode() + b"\0"
    shstr_name = len(names)
    names += b".shstrtab\0"

    body = b""
    offsets = []
    for _, _, _, payload in sections:
        if payload is None:
            offsets.append(0)
        else:
            offsets.append(64 + len(body))
            body += payload
    shstr_offset = 64 + len(body)
    body += names
    shoff = 64 + len(body)
    count = len(sections) + 2  # NULL first, .shstrtab last

    header = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    header += struct.pack(
        "<HHIQQQIHHHHHH", 1, 0, 1, 0, 0, shoff, 0, 64, 0, 0, 64, count, count - 1
    )
    table = bytes(64)
    for (_, sh_type, size, _), name_off, off in zip(
        sections, name_offsets, offsets, strict=True
    ):
        table += struct.pack(
            "<IIQQQQIIQQ", name_off, sh_type, 0, 0, off, size, 0, 0, 1, 0
        )
    table += struct.pack(
        "<IIQQQQIIQQ", shstr_name, 3, 0, 0, shstr_offset, len(names), 0, 0, 1, 0
    )
    return header + body + table


def test_elf_summary_reads_sections_and_allocations() -> None:
    data = _elf64(
        [
            ("task.dma.0.0", 1, 16, bytes(16)),
            ("program.metadata.cmx", 0x8AAAAAAC, 51200, None),
        ]
    )
    summary = probe.summarize_elf(data)
    assert summary["elf_class"] == "ELF64"
    assert summary["type"] == "REL"
    assert summary["section_count"] == 4
    by_name = {s["name"]: s for s in summary["sections"]}
    assert by_name["task.dma.0.0"]["in_file"] is True
    assert by_name["program.metadata.cmx"]["in_file"] is False
    assert by_name["program.metadata.cmx"]["type"] == "0x8aaaaaac"
    assert summary["allocated_bytes_not_in_file"] == 51200


def test_elf_summary_refuses_what_is_not_elf() -> None:
    with pytest.raises(ValueError, match="not an ELF file"):
        probe.summarize_elf(b"MZ" + bytes(100))


def test_elf_summary_refuses_a_section_past_the_end() -> None:
    data = bytearray(_elf64([("task.dma.0.0", 1, 16, bytes(16))]))
    # Grow the first real section's size (section header 1, sh_size at +32).
    shoff = struct.unpack_from("<Q", data, 40)[0]
    struct.pack_into("<Q", data, shoff + 64 + 32, 1 << 20)
    with pytest.raises(ValueError, match="lies outside the file"):
        probe.summarize_elf(bytes(data))


def test_error_bound_scales_with_precision() -> None:
    x, w, b = probe.make_inputs()
    f16 = probe.error_bound(x, w, b, "f16")
    f32 = probe.error_bound(x, w, b, "f32")
    assert (f16 > f32).all()
    with pytest.raises(probe.ProbeEnvironmentError):
        probe.error_bound(x, w, b, "u4")


# ---------------------------------------------------------------------------
# The probe itself.
# ---------------------------------------------------------------------------


# The message OpenVINO 2026.5.1 raised on ubuntu-latest in CI run 51205942782,
# where the wheel ships no NPU compiler (D-0075). Paths shortened.
LINUX_MISSING_COMPILER = (
    "Exception from src/plugins/intel_npu/src/compiler_adapter/src/"
    "compiler_adapter_factory.cpp:62:\nVCL compiler loading failed, aborting. "
    "Error: Exception from src/plugins/intel_npu/src/utils/src/vcl/vcl_api.cpp:24:"
    '\nCannot load library "/opt/site-packages/openvino/libs/'
    'libopenvino_intel_npu_compiler_loader.so": /opt/site-packages/openvino/libs/'
    "libopenvino_intel_npu_compiler_loader.so: cannot open shared object file: "
    "No such file or directory"
)


class _RaisingCore:
    def __init__(self, message: str) -> None:
        self.message = message

    def compile_model(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(self.message)


def _offline_args(tmp_path: Path) -> Any:
    import argparse

    return argparse.Namespace(platform="5010", blob=str(tmp_path / "x.blob"))


def test_missing_compiler_library_is_named_not_reported_as_a_failed_compile(
    tmp_path: Path,
) -> None:
    report: dict[str, Any] = {}
    with pytest.raises(probe.CompilerUnavailableError) as info:
        probe.run_offline(
            _RaisingCore(LINUX_MISSING_COMPILER), _offline_args(tmp_path), report
        )
    assert info.value.missing == (
        "/opt/site-packages/openvino/libs/libopenvino_intel_npu_compiler_loader.so"
    )


def test_a_compiler_that_loaded_and_failed_is_still_a_failure(tmp_path: Path) -> None:
    report: dict[str, Any] = {}
    message = "Compilation failed. vclAllocatedExecutableCreate result 0x7800000a"
    with pytest.raises(RuntimeError) as info:
        probe.run_offline(_RaisingCore(message), _offline_args(tmp_path), report)
    assert not isinstance(info.value, probe.CompilerUnavailableError)


def test_offline_compile_for_platform_5010(tmp_path: Path) -> None:
    code, report, output = _run_probe(tmp_path, "--offline")
    # Windows is the supported target and its openvino wheel ships the NPU
    # compiler, so there any result but "pass" fails this test, the missing
    # compiler included. Elsewhere the wheel may not ship it (D-0075); that one
    # case is skipped, with the missing library quoted, and only when the probe
    # proved the library absent rather than the compile wrong.
    if report["result"] == "compiler-unavailable" and sys.platform != "win32":
        pytest.skip(
            "the OpenVINO NPU compiler is not in this install, so offline "
            f"compilation cannot run here: {report['missing_library']} "
            f"(NPU libraries present: {report.get('npu_libraries_present')})"
        )
    assert code == 0, output
    assert report["mode"] == "offline"
    assert report["result"] == "pass", output
    assert report["compile"]["config"] == {
        "NPU_PLATFORM": "5010",
        "NPU_COMPILER_TYPE": "PLUGIN",
    }
    blob = report["blob"]
    assert blob["elf_magic_ok"] is True
    assert blob["elf"]["section_count"] > 0
    assert (tmp_path / "probe.blob").read_bytes()[:4] == b"\x7fELF"


@pytest.mark.npu
def test_on_device_probe(tmp_path: Path) -> None:
    code, report, output = _run_probe(tmp_path, "--iterations", "20")
    assert code == 0, output
    assert report["result"] == "pass", output
    props = report["npu_properties"]
    for key in probe.NPU_PROPERTIES:
        assert key in props and "error" not in str(props[key]), (key, props.get(key))
    assert report["accuracy"]["within_bound"] is True
    assert report["blob"]["elf_magic_ok"] is True
    assert report["blob_reimport"]["ran"] is True
