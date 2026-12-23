# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Probe the Intel NPU through OpenVINO, on the device or offline.

Device mode (the default) records the OpenVINO version, the NPU's properties
and the OS version, compiles a tiny convolution for the NPU, runs it, compares
the output with OpenVINO's CPU plugin at fp32 under a derived error bound,
exports the compiled blob, re-imports and reruns it, and summarises the blob's
ELF sections. It needs an NPU and exits 2 without one.

Offline mode (``--offline``) compiles the same model for an NPU platform
without using an NPU device, exports the blob and checks its ELF header. It is
what CI runs, on runners that have no NPU. The property that selects the
target is ``NPU_PLATFORM`` (``ov::intel_npu::platform`` in C++), set to the
architecture number, ``5010`` for this laptop's NPU. The compiler is pinned to
``NPU_COMPILER_TYPE=PLUGIN``: the compiler shipped in the openvino wheel needs
no device, while ``DRIVER``, the compiler inside the NPU driver, refuses with
"Could not find a valid NPU device" when the platform names a device that is
not present. Measured on 2026-12-22 with OpenVINO 2026.5.1 and driver
32.0.100.4841 (docs/adr/0016): ``5010`` and ``NPU5010`` are both accepted and
give byte identical blobs, that blob is byte identical to the one a default
on-device compile produces, ``4000`` gives a different blob, and the driver
compiler's blob differs from the plugin compiler's.

Usage::

    python scripts/probe_npu.py [--json PATH] [--blob PATH]
    python scripts/probe_npu.py --offline [--platform 5010] [--json PATH]

Exit status: 0 when every check passed, 1 when a check failed, 2 when the
environment cannot run the probe at all (no NPU in device mode, no OpenVINO),
3 when offline compilation is impossible because the OpenVINO install has no
NPU compiler library (result "compiler-unavailable", with the library named).
The openvino 2026.5.1 wheel ships that library on Windows and not on Linux
(D-0075), so CI's offline proof is the Windows job.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import platform
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

SCHEMA = "npu-probe/1"

# The properties the spec's P0 row and Section 3 record for the device.
NPU_PROPERTIES = (
    "FULL_DEVICE_NAME",
    "DEVICE_ARCHITECTURE",
    "DEVICE_GOPS",
    "NPU_MAX_TILES",
    "NPU_DRIVER_VERSION",
    "NPU_COMPILER_VERSION",
    "NPU_COMPILER_TYPE",
    "OPTIMIZATION_CAPABILITIES",
)

OFFLINE_PLATFORM_PROPERTY = "NPU_PLATFORM"
OFFLINE_COMPILER_TYPE = "PLUGIN"
DEFAULT_PLATFORM = "5010"

ELF_MAGIC = b"\x7fELF"

# Unit roundoff of each precision the NPU can report it ran at.
UNIT_ROUNDOFF = {
    "f32": 2.0**-24,
    "f16": 2.0**-11,
    "bf16": 2.0**-8,
}

SEED = 20261222
INPUT_SHAPE = (1, 8, 32, 32)
WEIGHT_SHAPE = (16, 8, 3, 3)

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_ENVIRONMENT = 2
EXIT_COMPILER_UNAVAILABLE = 3

# How OpenVINO 2026.5.1 reports the missing compiler on a hosted Linux runner
# (CI run 51205942782), from vcl_api.cpp:
#   Cannot load library "/opt/.../openvino/libs/libopenvino_intel_npu_compiler_loader.so":
#   ... cannot open shared object file: No such file or directory
# Single quotes or no quotes are accepted too, in case another version words it
# differently; the path must name an npu_compiler library either way.
_CANNOT_LOAD = re.compile(
    r"Cannot load library [\"']?(?P<path>[^\"'\n]*?npu_compiler[^\"'\s:]*?"
    r"\.(?:so(?:\.\d+)*|dll|dylib))"
)


class ProbeEnvironmentError(RuntimeError):
    """The probe cannot run here; not a failed check."""


class CompilerUnavailableError(RuntimeError):
    """The OpenVINO install has no NPU compiler library to compile with.

    Distinct from a failed compile: the openvino 2026.5.1 Linux x86_64 wheel
    ships the NPU plugin but not the compiler or its loader, while the Windows
    wheel ships both (D-0075). The missing library is named, never guessed.
    """

    def __init__(self, missing: str, message: str) -> None:
        super().__init__(message)
        self.missing = missing


# ---------------------------------------------------------------------------
# ELF summary. Pure Python, so it is testable without OpenVINO and without a
# blob, and so the probe depends on nothing that might itself misread the file.
# ---------------------------------------------------------------------------

_SECTION_TYPES = {
    0: "NULL",
    1: "PROGBITS",
    2: "SYMTAB",
    3: "STRTAB",
    4: "RELA",
    5: "HASH",
    6: "DYNAMIC",
    7: "NOTE",
    8: "NOBITS",
    9: "REL",
    11: "DYNSYM",
}

_ELF_TYPES = {0: "NONE", 1: "REL", 2: "EXEC", 3: "DYN", 4: "CORE"}


def _section_type_name(sh_type: int) -> str:
    return _SECTION_TYPES.get(sh_type, f"0x{sh_type:08x}")


def summarize_elf(data: bytes, top: int = 10) -> dict[str, Any]:
    """Summarise an ELF64 file's header and section table.

    Raises ValueError for anything that is not a well formed ELF64 file, with
    the reason, rather than returning a partial summary.
    """
    if data[:4] != ELF_MAGIC:
        raise ValueError(f"not an ELF file: first bytes are {data[:4].hex()}")
    if len(data) < 64:
        raise ValueError(f"truncated ELF header: {len(data)} bytes")
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2:
        raise ValueError(f"only ELF64 is supported, EI_CLASS is {ei_class}")
    if ei_data not in (1, 2):
        raise ValueError(f"unknown EI_DATA {ei_data}")
    endian = "<" if ei_data == 1 else ">"

    e_type, e_machine, _version, _entry, _phoff, e_shoff, _flags, _ehsize = (
        struct.unpack_from(endian + "HHIQQQIH", data, 16)
    )
    _phentsize, _phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        endian + "HHHHH", data, 54
    )

    if e_shoff == 0:
        raise ValueError("the file has no section header table")
    if e_shentsize != 64:
        raise ValueError(f"ELF64 section header size is {e_shentsize}, not 64")

    def header(index: int) -> tuple[int, ...]:
        offset = e_shoff + index * e_shentsize
        if offset + 64 > len(data):
            raise ValueError(f"section header {index} lies outside the file")
        return struct.unpack_from(endian + "IIQQQQIIQQ", data, offset)

    # Extended numbering: with 0xff00 or more sections, e_shnum is 0 and the
    # real count is in section 0's sh_size; likewise e_shstrndx and sh_link.
    first = header(0)
    count = e_shnum if e_shnum != 0 else first[5]
    strndx = e_shstrndx if e_shstrndx != 0xFFFF else first[6]
    if strndx >= count:
        raise ValueError(f"string table index {strndx} >= section count {count}")

    raw = [header(i) for i in range(count)]
    str_off, str_size = raw[strndx][4], raw[strndx][5]
    if str_off + str_size > len(data):
        raise ValueError("the section name string table lies outside the file")
    names = data[str_off : str_off + str_size]

    def name_at(offset: int) -> str:
        if offset >= len(names):
            raise ValueError(f"section name offset {offset} outside the table")
        end = names.find(b"\0", offset)
        return names[offset : end if end >= 0 else len(names)].decode(
            "utf-8", "replace"
        )

    sections: list[dict[str, Any]] = []
    for sh_name, sh_type, sh_flags, _a, sh_offset, sh_size, *_rest in raw:
        # A section has bytes in the file unless it is NULL or NOBITS, or has
        # offset 0. The last case is not textbook ELF but is what the NPU
        # compiler emits: its vendor types (0x8aaaaaac for program.metadata.cmx,
        # 0x8aaaaaad for the CMX_NN buffers, seen 2026-12-22) describe on-chip
        # memory to allocate, carry a size and no bytes, and sit at offset 0
        # with a size larger than the whole file. Offset 0 is the ELF header,
        # so no real section can start there.
        in_file = sh_type not in (0, 8) and sh_offset != 0
        if in_file and sh_offset + sh_size > len(data):
            raise ValueError(f"section {name_at(sh_name)!r} lies outside the file")
        sections.append(
            {
                "name": name_at(sh_name),
                "type": _section_type_name(sh_type),
                "flags": sh_flags,
                "size": sh_size,
                "in_file": in_file,
            }
        )

    by_type: dict[str, int] = {}
    for section in sections:
        by_type[section["type"]] = by_type.get(section["type"], 0) + 1

    return {
        "elf_class": "ELF64",
        "endianness": "little" if ei_data == 1 else "big",
        "type": _ELF_TYPES.get(e_type, f"0x{e_type:04x}"),
        "machine": e_machine,
        "section_count": count,
        "sections_by_type": dict(sorted(by_type.items())),
        "sections_in_file": sum(1 for s in sections if s["in_file"]),
        "file_bytes_in_sections": sum(s["size"] for s in sections if s["in_file"]),
        "allocated_bytes_not_in_file": sum(
            s["size"] for s in sections if not s["in_file"]
        ),
        "largest_sections_in_file": sorted(
            (s for s in sections if s["in_file"]), key=lambda s: -s["size"]
        )[:top],
        "sections": sections,
    }


# ---------------------------------------------------------------------------
# The model, its fp64 reference and the error bound.
# ---------------------------------------------------------------------------


def make_inputs() -> (
    tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]
):
    """The seeded input, weights and bias of the probe convolution."""
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal(INPUT_SHAPE).astype(np.float32)
    w = (rng.standard_normal(WEIGHT_SHAPE) * 0.1).astype(np.float32)
    b = (rng.standard_normal((1, WEIGHT_SHAPE[0], 1, 1)) * 0.1).astype(np.float32)
    return x, w, b


def build_model(w: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> Any:
    """Convolution 3x3, stride 1, pad 1, plus bias, then ReLU."""
    import openvino as ov
    from openvino import opset13 as ops

    x = ops.parameter(list(INPUT_SHAPE), np.float32, name="x")
    conv = ops.convolution(x, ops.constant(w), [1, 1], [1, 1], [1, 1], [1, 1])
    y = ops.relu(ops.add(conv, ops.constant(b)))
    return ov.Model([y], [x], "probe_conv")


def conv_fp64(
    x: npt.NDArray[np.floating[Any]], w: npt.NDArray[np.floating[Any]]
) -> npt.NDArray[np.float64]:
    """3x3, stride 1, pad 1 convolution in float64, no bias."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    out: npt.NDArray[np.float64] = np.einsum(
        "nchwij,ocij->nohw", windows, w.astype(np.float64)
    )
    return out


def gamma(n: int, u: float) -> float:
    """Higham's gamma_n = n u / (1 - n u), the worst case relative error bound
    of an n term floating point sum of products computed with unit roundoff u.
    """
    if n * u >= 1.0:
        raise ValueError(f"n u = {n * u} >= 1, the bound is meaningless")
    return n * u / (1.0 - n * u)


def error_bound(
    x: npt.NDArray[np.float32],
    w: npt.NDArray[np.float32],
    b: npt.NDArray[np.float32],
    device_precision: str,
) -> npt.NDArray[np.float64]:
    """Per element bound on |device - cpu|.

    Each output is a K term dot product plus a bias, K = Cin * 3 * 3. Along
    the path of any one product there are at most K + 4 roundings: the input,
    the weight, the product, K additions (the bias add included) and the final
    conversion back to f32. Each side's error is therefore at most
    gamma_{K+4}(u) * S where S = sum |x_i w_i| + |b|; ReLU is 1-Lipschitz and
    cannot enlarge it. The CPU runs at f32, so the bound on the difference is
    the sum of both sides' bounds. This is a worst case bound, not an
    estimate: a correct device cannot exceed it, and an incorrect one
    (a wrong weight layout, a dropped bias) exceeds it by orders of magnitude.
    """
    if device_precision not in UNIT_ROUNDOFF:
        raise ProbeEnvironmentError(
            f"the NPU reports execution precision {device_precision!r}, which "
            "this probe has no error bound for"
        )
    k = w.shape[1] * w.shape[2] * w.shape[3]
    s = conv_fp64(np.abs(x), np.abs(w)) + np.abs(b.astype(np.float64))
    total = gamma(k + 4, UNIT_ROUNDOFF[device_precision]) + gamma(
        k + 4, UNIT_ROUNDOFF["f32"]
    )
    bound: npt.NDArray[np.float64] = total * s
    return bound


# ---------------------------------------------------------------------------
# Environment and properties.
# ---------------------------------------------------------------------------


def jsonable(value: Any) -> Any:
    """Turn an OpenVINO property value into something json.dumps accepts."""
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    if isinstance(value, dict):
        return {str(jsonable(k)): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [jsonable(v) for v in value]
    if hasattr(value, "get_type_name"):  # ov.Type, e.g. f16
        return str(value.get_type_name())
    if hasattr(value, "name"):  # pybind11 enums
        return str(value.name)
    return str(value)


def os_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    if sys.platform == "win32":
        info["windows_build"] = sys.getwindowsversion().build
    return info


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def read_npu_properties(core: Any) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for key in NPU_PROPERTIES:
        try:
            props[key] = jsonable(core.get_property("NPU", key))
        except Exception as exc:  # noqa: BLE001 - recorded, never hidden
            props[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return props


def npu_libraries() -> list[str]:
    """The NPU related shared libraries in the installed openvino package."""
    try:
        import openvino
    except ImportError:
        return []
    libs = Path(openvino.__file__).resolve().parent / "libs"
    if not libs.is_dir():
        return []
    return sorted(p.name for p in libs.iterdir() if "npu" in p.name.lower())


def export_blob(compiled: Any) -> bytes:
    stream = io.BytesIO()
    compiled.export_model(stream)
    return stream.getvalue()


def blob_record(data: bytes, path: Path) -> dict[str, Any]:
    path.write_bytes(data)
    record: dict[str, Any] = {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "first_bytes": data[:16].hex(),
        "elf_magic_ok": data[:4] == ELF_MAGIC,
    }
    try:
        record["elf"] = summarize_elf(data)
    except ValueError as exc:
        record["elf"] = {"error": str(exc)}
    return record


# ---------------------------------------------------------------------------
# The two modes.
# ---------------------------------------------------------------------------


def run_offline(core: Any, args: argparse.Namespace, report: dict[str, Any]) -> bool:
    x, w, b = make_inputs()
    model = build_model(w, b)
    config = {
        OFFLINE_PLATFORM_PROPERTY: args.platform,
        "NPU_COMPILER_TYPE": OFFLINE_COMPILER_TYPE,
    }
    report["compile"] = {"device": "NPU", "config": config, "used_npu_device": False}
    report["npu_libraries_present"] = npu_libraries()
    start = time.perf_counter()
    try:
        compiled = core.compile_model(model, "NPU", config)
    except Exception as exc:
        # Only a load failure of the compiler library itself is classified as
        # "unavailable". Every other exception, including one raised by a
        # compiler that loaded, stays a failed compile.
        match = _CANNOT_LOAD.search(str(exc))
        if match:
            raise CompilerUnavailableError(match.group("path"), str(exc)) from exc
        raise
    report["compile"]["compile_ms"] = round((time.perf_counter() - start) * 1e3, 1)
    data = export_blob(compiled)
    blob = blob_record(data, Path(args.blob))
    report["blob"] = blob
    ok = bool(blob["elf_magic_ok"]) and "error" not in blob["elf"]
    report["checks"] = {"elf_magic": blob["elf_magic_ok"], "elf_parses": ok}
    return ok


def _timed_runs(request: Any, feed: dict[int, Any], iterations: int) -> list[float]:
    times: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        request.infer(feed)
        times.append((time.perf_counter() - start) * 1e6)
    return times


def run_on_device(core: Any, args: argparse.Namespace, report: dict[str, Any]) -> bool:
    x, w, b = make_inputs()
    model = build_model(w, b)
    feed = {0: x}

    # The CPU plugin defaults to bf16 on processors with native bf16, which
    # would make it a worse reference than the NPU. f32 is asked for by name.
    cpu_config = {"INFERENCE_PRECISION_HINT": "f32"}
    cpu = core.compile_model(model, "CPU", cpu_config)
    cpu_request = cpu.create_infer_request()
    cpu_request.infer(feed)
    cpu_out = cpu_request.get_output_tensor(0).data.copy()

    start = time.perf_counter()
    npu = core.compile_model(model, "NPU")
    compile_ms = (time.perf_counter() - start) * 1e3
    precision = jsonable(npu.get_property("INFERENCE_PRECISION_HINT"))
    npu_request = npu.create_infer_request()
    npu_request.infer(feed)  # warm up, and the output that is compared
    npu_out = npu_request.get_output_tensor(0).data.copy()
    times = _timed_runs(npu_request, feed, args.iterations)

    bound = error_bound(x, w, b, str(precision))
    diff = np.abs(npu_out.astype(np.float64) - cpu_out.astype(np.float64))
    # Where the bound is exactly zero (no input reached that output) the only
    # acceptable difference is zero; guard the division instead of hiding it.
    ratio = np.where(bound > 0, diff / np.where(bound > 0, bound, 1.0), np.inf)
    ratio = np.where((bound == 0) & (diff == 0), 0.0, ratio)
    worst = float(ratio.max())
    scale = float(np.abs(cpu_out).max())

    data = export_blob(npu)
    blob = blob_record(data, Path(args.blob))
    reimported = core.import_model(io.BytesIO(data), "NPU")
    re_request = reimported.create_infer_request()
    re_request.infer(feed)
    re_out = re_request.get_output_tensor(0).data
    reimport_equal = bool(np.array_equal(re_out, npu_out))

    report["compile"] = {
        "device": "NPU",
        "config": {},
        "compile_ms": round(compile_ms, 1),
        "execution_precision": precision,
        "used_npu_device": True,
    }
    report["accuracy"] = {
        "reference": "OpenVINO CPU plugin, INFERENCE_PRECISION_HINT=f32",
        "max_abs_diff": float(diff.max()),
        "max_rel_diff_to_output_scale": float(diff.max() / scale) if scale else None,
        "output_scale": scale,
        "bound": "gamma_{K+4}(u_device) + gamma_{K+4}(u_f32) times sum |x w| + |b|",
        "worst_fraction_of_bound": worst,
        "within_bound": worst <= 1.0,
    }
    report["timing"] = {
        "what": "synchronous infer() wall clock, host overhead included",
        "iterations": args.iterations,
        "median_us": round(float(np.median(times)), 1),
        "p10_us": round(float(np.percentile(times, 10)), 1),
        "p90_us": round(float(np.percentile(times, 90)), 1),
    }
    report["blob"] = blob
    report["blob_reimport"] = {"ran": True, "bitwise_equal_to_original": reimport_equal}
    report["checks"] = {
        "within_bound": worst <= 1.0,
        "elf_magic": blob["elf_magic_ok"],
        "elf_parses": "error" not in blob["elf"],
    }
    # Re-import equality is recorded but is not a check here: determinism is
    # measured at P1, and the probe must not claim it before then.
    return all(bool(v) for v in report["checks"].values())


def print_report(report: dict[str, Any]) -> None:
    print(f"mode                 {report['mode']}")
    print(f"openvino             {report['openvino_version']}")
    print(f"available devices    {report['available_devices']}")
    print(f"os                   {report['os']['platform']}")
    for key, value in report.get("npu_properties", {}).items():
        print(f"  {key:<24} {value}")
    compile_info = report.get("compile", {})
    print(f"compile              {compile_info}")
    if "accuracy" in report:
        acc = report["accuracy"]
        print(
            f"accuracy             max |npu - cpu| {acc['max_abs_diff']:.3e}, "
            f"{acc['worst_fraction_of_bound']:.3e} of the bound, "
            f"within bound: {acc['within_bound']}"
        )
    if "timing" in report:
        t = report["timing"]
        print(
            f"timing               median {t['median_us']} us "
            f"(p10 {t['p10_us']}, p90 {t['p90_us']}, {t['iterations']} runs, "
            "host overhead included)"
        )
    blob = report.get("blob")
    if blob:
        print(
            f"blob                 {blob['bytes']} bytes, sha256 "
            f"{blob['sha256'][:16]}, first bytes {blob['first_bytes']}, "
            f"ELF magic ok: {blob['elf_magic_ok']}"
        )
        elf = blob["elf"]
        if "error" in elf:
            print(f"  ELF error: {elf['error']}")
        else:
            print(
                f"  {elf['elf_class']} {elf['endianness']} endian, type "
                f"{elf['type']}, machine {elf['machine']}, "
                f"{elf['section_count']} sections"
            )
            print(f"  sections by type: {elf['sections_by_type']}")
            for s in elf["largest_sections_in_file"]:
                print(f"    {s['name'][:40]:<40} {s['type']:<10} {s['size']:>10}")
    if "blob_reimport" in report:
        print(f"blob re-import       {report['blob_reimport']}")
    print(f"checks               {report.get('checks')}")
    print(f"result               {report['result']}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="probe_npu", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--offline",
        action="store_true",
        help="compile for --platform without using an NPU device",
    )
    ap.add_argument(
        "--platform",
        default=DEFAULT_PLATFORM,
        help=f"NPU_PLATFORM value for --offline (default {DEFAULT_PLATFORM})",
    )
    ap.add_argument("--json", metavar="PATH", help="also write the report as JSON")
    ap.add_argument(
        "--blob",
        metavar="PATH",
        default="probe_npu.blob",
        help="where to write the compiled blob (default probe_npu.blob)",
    )
    ap.add_argument(
        "--iterations", type=int, default=100, help="timed runs in device mode"
    )
    args = ap.parse_args(argv)

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "offline" if args.offline else "device",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "os": os_info(),
    }

    status = EXIT_OK
    try:
        try:
            import openvino as ov
        except ImportError as exc:
            raise ProbeEnvironmentError(f"cannot import openvino: {exc}") from exc
        report["openvino_version"] = ov.__version__
        core = ov.Core()
        devices = list(core.available_devices)
        report["available_devices"] = devices
        npu_present = "NPU" in devices
        report["npu_present"] = npu_present
        if npu_present:
            report["npu_properties"] = read_npu_properties(core)
        if args.offline:
            ok = run_offline(core, args, report)
        else:
            if not npu_present:
                raise ProbeEnvironmentError(
                    f"no NPU visible to OpenVINO (available devices: {devices}); "
                    "use --offline to compile without one"
                )
            ok = run_on_device(core, args, report)
        status = EXIT_OK if ok else EXIT_CHECK_FAILED
        report["result"] = "pass" if ok else "fail"
    except CompilerUnavailableError as exc:
        report["result"] = "compiler-unavailable"
        report["missing_library"] = exc.missing
        report["error_detail"] = str(exc)
        report["error"] = (
            "the NPU compiler library is absent from this OpenVINO install: "
            f"{exc.missing}"
        )
        status = EXIT_COMPILER_UNAVAILABLE
    except ProbeEnvironmentError as exc:
        report["result"] = "environment"
        report["error"] = str(exc)
        status = EXIT_ENVIRONMENT
    except Exception as exc:  # noqa: BLE001 - reported loudly, never swallowed
        report["result"] = "fail"
        report["error"] = f"{type(exc).__name__}: {exc}"
        status = EXIT_CHECK_FAILED

    report.setdefault("openvino_version", None)
    report.setdefault("available_devices", [])
    print_report(report)
    if "error" in report:
        print(f"error                {report['error']}", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
