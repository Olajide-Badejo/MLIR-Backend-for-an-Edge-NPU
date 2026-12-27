# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N2: the hybrid path, this project's IR handed to Intel's backend as MLIR text.

Three subcommands, each writing one document under ``experiments/n2/``.

``stage-a`` (``stage-a.json``)
    The hand-off proven with Intel's own IR before any emitter exists.
    ``vpux-translate --import-IE`` turns npu-compile's OpenVINO IR into
    Intel's IE dialect; the module is printed as text in several forms and
    each is fed back through ``vpux-opt`` from the IE level to the ELF:

    - ``custom``: the custom op form, as ``--import-IE`` prints it (the form
      N1's route used);
    - ``custom_debuginfo``: the same with every location printed;
    - ``generic``: the generic op form exactly as Intel's printer writes it;
    - ``generic_custom_constants``: the generic op form with each
      ``const.Declare`` rewritten into its custom form (the one op whose
      attribute does not print in a form the parser reads back);
    - ``bytecode``: MLIR bytecode, written by Intel's own ``vpux-opt``;
    - ``no_network_info``: the custom form without ``net.NetworkInfo``, to
      show the op is required.

    The exported ELF of each accepted form is compared with the installed
    compiler's blob, which is longer only by the OpenVINO plugin's
    container (zero padding to 4096 bytes and a record ending in ``OVNPU``).

``compile`` (``hybrid.json``)
    Stage C, per model: npu-compile's default path (the installed compiler)
    and its hybrid backend (``--backend hybrid``: the emitter, then
    ``vpux-opt`` and ``vpux-translate --export-ELF``), each in its own
    process with the NPU hidden. The hybrid ELF is compared with the
    installed blob byte for byte and by section; when the ELF pads to the
    installed blob's payload size it is also packaged in the installed
    blob's plugin container (`package`), the form every blob this project
    has run had, and that file is compared whole (`n0_reproduce.compare`).
    Both blobs are decoded descriptor by descriptor (``npu-objdump
    --decode``). At the IR level, the emitter's text and ``--import-IE`` of
    the same model's XML each run the IE pipeline and the module before
    the first IE to VPU pass is kept and compared.

``default-path`` (``default-path.json``)
    npu-compile's default path, NPU hidden, for several members, against
    the blob sha256 P4 recorded for each (``experiments/p4/suite_o0.json``):
    the hybrid work must leave every default-path blob unchanged.

The NPU is hidden from every process here: the Level Zero loader's
``ZE_ENABLE_ALT_DRIVERS`` names a driver path that does not exist, as in
``n0_reproduce.py``. npu-compile's manifest asks OpenVINO for the devices it
sees; with the NPU hidden it sees none, so no device is queried. Nothing runs
on the NPU.

Usage (from the repository root, with the project venv)::

    python scripts/n2_hybrid.py stage-a --work-dir C:/dev/n0/work/n2/stage-a
    python scripts/n2_hybrid.py compile --work-dir C:/dev/n0/work/n2/compile
    python scripts/n2_hybrid.py default-path --work-dir C:/dev/n0/work/n2/default

IR, blobs and weights stay in the work directory; none is committed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n0_reproduce  # noqa: E402

PREDICTION_ID = "n2-hybrid-blobs"
N0_BIN = Path("C:/dev/n0/src/openvino/bin/intel64/Release")
TBB_BIN = Path("C:/dev/n0/src/openvino/temp/Windows_AMD64/tbb/bin")
NO_DRIVER = n0_reproduce.NO_DRIVER
HASH_SECTION = n0_reproduce.HASH_SECTION
PLATFORM = "NPU5010"
#: The backend options of the plugin's ELF pipeline for the 5010 (N1,
#: ``scripts/n1_compiler_view.py``).
ELF_OPTIONS = (
    "workload-management-mode=FWLM_V1_PAGES "
    "workload-management-barrier-programming-mode=ALL_BARRIER_DMAS_SCHEDULED"
)
#: The first pass after the IE pipeline (``buildLowerIE2VPUPipeline``,
#: npu_compiler 2504676 ``src/vpux_compiler/src/conversion/pipelines.cpp``):
#: the module before it is the IE dialect after every IE pass.
FIRST_IE_TO_VPU_PASS = "convert-dynamic-quant-to-VPU-NCE"
TOOL_TIMEOUT_S = 900
COMPILE_TIMEOUT_S = 1800
#: The plugin's container (OpenVINO 88f8c6bf7c46,
#: ``src/plugins/intel_npu/src/compiler_adapter/src/graph.cpp``
#: ``export_blob``): the compiler's blob, zeros up to a multiple of the
#: standard page size (``utils.hpp``: 4096), then the metadata record, whose
#: last 13 bytes are the padded payload size (u64, little endian) and the
#: magic ``OVNPU`` (``metadata.cpp`` ``MetadataBase::write``).
PAGE = 4096
MAGIC = b"OVNPU"
#: The members of the brief: the stepping stone and the gate model.
MODELS = ("mb_conv_c64_h56_k3_f16", "lenet")
#: Default-path members checked against P4's blobs: the two models and
#: three others (a 1x1 convolution, a pool and a synthetic block).
DEFAULT_PATH_MEMBERS = (
    "mb_conv_c64_h56_k3_f16",
    "lenet",
    "mb_conv_c24_h56_k1_f16",
    "mb_pooling_max_c64_h112_k3s2_f16",
    "resnet_block",
)
SUITE_O0 = REPO / "experiments" / "p4" / "suite_o0.json"
OUT_DIR = REPO / "experiments" / "n2"


# =============================================================================
# Pure helpers (no tools; pytest runs them on CI).
# =============================================================================


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


_GENERIC_DECLARE = re.compile(
    r'"const\.Declare"\(\) <\{content = #const\.Content'
    r"(?P<value>dense<.*?> : (?P<type>tensor<[^>]*>))\}> : \(\) -> (?P=type)"
)


def generic_with_custom_constants(text: str) -> tuple[str, int]:
    """Intel's generic form with each ``const.Declare`` in its custom form.

    In the generic form the constant's ``#const.Content`` attribute prints as
    its mnemonic followed directly by the custom body (``#const.Contentdense<
    ...>``), which no parser reads back; the custom op form prints the same
    content as ``const.Declare T = dense<...> : T``. Returns the text and the
    number of ops rewritten."""
    return _GENERIC_DECLARE.subn(r"const.Declare \g<type> = \g<value>", text)


_NETWORK_INFO = re.compile(
    r"^(?P<indent>[ \t]*)net\.NetworkInfo .*?^(?P=indent)\}(?! outputsInfo)[^\n]*\n",
    re.MULTILINE | re.DOTALL,
)


def without_network_info(text: str) -> tuple[str, int]:
    """The custom form with its ``net.NetworkInfo`` op removed."""
    return _NETWORK_INFO.subn("", text, count=1)


def elf_length(data: bytes) -> int:
    """Where an ELF64 file ends: the furthest of its header, its section
    header table and every section with file bytes (``SHT_NOBITS`` has
    none)."""
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2:
        raise ValueError("not an ELF64 file")
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    end = max(64, shoff + shentsize * shnum)
    for index in range(shnum):
        base = shoff + index * shentsize
        if base + 64 > len(data):
            raise ValueError("the section header table runs past the file")
        (kind,) = struct.unpack_from("<I", data, base + 4)
        offset, size = struct.unpack_from("<QQ", data, base + 0x18)
        # npu-objdump's rule (D-0073): NULL, NOBITS and any section at offset
        # 0 (the compiler's on-chip allocations) have no bytes in the file.
        if kind not in (0, 8) and offset != 0:
            end = max(end, offset + size)
    if end > len(data):
        raise ValueError("a section runs past the file")
    return end


def padded(length: int) -> int:
    return (length + PAGE - 1) // PAGE * PAGE


def container(blob: bytes) -> dict[str, Any]:
    """The plugin's container around a compiler blob: the ELF's length, the
    zero padding, the record and the payload size the record names."""
    if not blob.endswith(MAGIC) or len(blob) < 13:
        raise ValueError(f"the blob does not end with {MAGIC.decode()}")
    elf = elf_length(blob)
    (payload,) = struct.unpack_from("<Q", blob, len(blob) - 13)
    if payload != padded(elf) or payload > len(blob):
        raise ValueError(
            f"the record names a payload of {payload} bytes, and the ELF of "
            f"{elf} bytes pads to {padded(elf)}"
        )
    if any(blob[elf:payload]):
        raise ValueError("the padding after the ELF is not all zero")
    return {
        "elf_bytes": elf,
        "payload_bytes": payload,
        "padding_bytes": payload - elf,
        "record_bytes": len(blob) - payload,
    }


def package(elf: bytes, installed: bytes) -> bytes | None:
    """``elf`` in the installed blob's container, or None when it cannot be.

    The record holds the padded payload size, so it applies unchanged only
    to an ELF that pads to the same size; anything else is refused."""
    frame = container(installed)
    if elf_length(elf) != len(elf) or padded(len(elf)) != frame["payload_bytes"]:
        return None
    payload = frame["payload_bytes"]
    return elf + bytes(payload - len(elf)) + installed[payload:]


def compare_elf(installed: bytes, elf: bytes) -> dict[str, Any]:
    """The exported ELF against the installed blob's ELF, byte for byte."""
    frame = container(installed)
    reference = installed[: frame["elf_bytes"]]
    n = min(len(reference), len(elf))
    differing = [i for i in range(n) if reference[i] != elf[i]]
    return {
        "installed_elf_bytes": len(reference),
        "exported_elf_bytes": len(elf),
        "size_equal": len(reference) == len(elf),
        "differing_bytes_in_common_length": len(differing),
        "first_differing": differing[:8],
    }


def only_compiler_hash(comparison: dict[str, Any]) -> bool:
    """``n0_reproduce.compare``'s result says: same size, same section
    table, and every differing byte inside ``info.compiler.hash``."""
    if not comparison.get("size_equal") or comparison.get("differing_bytes") is None:
        return False
    regions = set(comparison.get("differing_bytes_by_region") or {})
    rows = comparison.get("differing_sections", [])
    return (
        comparison["sections"][0] == comparison["sections"][1]
        and regions <= {HASH_SECTION}
        and all(row.get("name") == HASH_SECTION for row in rows)
        and all(set(row.get("differs_in", [])) == {"content"} for row in rows)
    )


_LOC = re.compile(r" loc\((?:[^()]|\([^()]*\))*\)")


def normalize_ir(text: str) -> list[str]:
    """IR text for comparison: no locations, no blank lines, no trailing
    spaces, no ``// -----`` banners of the printer."""
    lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        line = _LOC.sub("", line).rstrip()
        if not line or line.startswith("// -----") or line.startswith("#loc"):
            continue
        lines.append(line)
    return lines


def ir_diff(a: str, b: str, limit: int = 40) -> dict[str, Any]:
    """Line diff of two normalized modules: whether they are equal, and the
    first differing lines (each cut to 300 characters)."""
    import difflib

    left, right = normalize_ir(a), normalize_ir(b)
    delta = [
        line[:300]
        for line in difflib.unified_diff(left, right, "import", "emitter", n=0)
        if not line.startswith(("---", "+++"))
    ]
    return {
        "equal": left == right,
        "lines": [len(left), len(right)],
        "diff_lines": len([d for d in delta if d[:1] in "+-"]),
        "diff": delta[:limit],
    }


_DECLARE = re.compile(
    r"^\s*(?P<ssa>%\S+) = const\.Declare (?P<final>.+?) = "
    r"(?P<base>dense<[^>]*>) : (?P<base_type>tensor<[^>]*>)"
    r"(?:, \[(?P<transformations>.*)\])?$"
)


_ELEMENT = {"f16": "<f2", "f32": "<f4"}


def base_array(base: str, base_type: str) -> Any:
    """A constant's base value as a numpy array (f16 or f32 tensors, in hex
    or decimal form, as MLIR prints them)."""
    import numpy as np

    found = re.fullmatch(r"tensor<((?:\d+x)*)(f16|f32)>", base_type)
    if not found:
        raise ValueError(f"not a float tensor type: {base_type}")
    shape = [int(d) for d in found.group(1).split("x") if d]
    dtype = np.dtype(_ELEMENT[found.group(2)])
    body = base[len("dense<") : -1]
    if body.startswith('"0x'):
        data = np.frombuffer(bytes.fromhex(body[3:-1]), dtype=dtype)
    else:
        numbers = [float(x) for x in re.findall(r"[-+0-9.eEinfa]+", body) if x]
        data = np.array(numbers, dtype=dtype)
    count = int(np.prod(shape)) if shape else 1
    if data.size == 1 and count != 1:
        data = np.full(count, data[0], dtype=dtype)
    return data.reshape(shape)


#: One transformation: a map (whose ``->`` holds a ``>``) or a bracketed list.
_TRANSFORM = re.compile(
    r"#const\.(\w+)<("
    r"affine_map<\([^)]*\) -> \([^)]*\)>"
    r"|\[[^\]]*\](?:, \[[^\]]*\])*"
    r"|[^<>]*"
    r")>"
)


def split_transformations(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in _TRANSFORM.finditer(text or "")]


def apply_transformations(array: Any, steps: list[tuple[str, str]]) -> Any:
    """Reshape and Transpose, the two Intel constant transformations the
    emitter's constants carry before the common suffix."""
    import numpy as np

    for kind, argument in steps:
        if kind == "Reshape":
            array = array.reshape([int(x) for x in re.findall(r"-?\d+", argument)])
        elif kind == "Transpose":
            found = re.fullmatch(
                r"affine_map<\(([^)]*)\) -> \(([^)]*)\)>", argument.strip()
            )
            if not found:
                raise ValueError(f"cannot read the permutation {argument}")
            dims = [d.strip() for d in found.group(1).split(",")]
            order = [dims.index(d.strip()) for d in found.group(2).split(",")]
            array = np.transpose(array, order)
        else:
            raise ValueError(f"no evaluator for #const.{kind}")
    return array


def same_constant(pair: dict[str, Any], bases: tuple[str, str]) -> dict[str, Any]:
    """Whether two lazy constants hold the same value: the transformation
    lists' common suffix is set aside, the remaining prefixes are applied
    to each base, and the two results are compared element by element (bit
    for bit) and by shape."""
    left = split_transformations(pair["transformations"][0])
    right = split_transformations(pair["transformations"][1])
    common = 0
    while (
        common < min(len(left), len(right))
        and left[len(left) - 1 - common] == right[len(right) - 1 - common]
    ):
        common += 1
    try:
        a = apply_transformations(
            base_array(bases[0], pair["base_type"][0]), left[: len(left) - common]
        )
        b = apply_transformations(
            base_array(bases[1], pair["base_type"][1]), right[: len(right) - common]
        )
    except ValueError as exc:
        return {"evaluated": False, "reason": str(exc)}
    return {
        "evaluated": True,
        "common_suffix": common,
        "prefixes": [left[: len(left) - common], right[: len(right) - common]],
        "shape_after_prefix": [list(a.shape), list(b.shape)],
        "equal": a.shape == b.shape and a.tobytes() == b.tobytes(),
    }


def constant_differences(a: str, b: str) -> dict[str, Any]:
    """Two modules' ``const.Declare`` ops, pair by pair in order, and their
    other lines. Intel's constants are lazy: a base value and a list of
    transformations applied when the constant is materialised, so two
    constants of one final type can hold different bases and lists. Returns
    whether every non-constant line is equal, and for each pair whose text
    differs: the final type of each and each base's type, data sha256 and
    transformation list."""

    def split(text: str) -> tuple[list[str], list[re.Match[str]]]:
        others, declares = [], []
        for line in normalize_ir(text):
            found = _DECLARE.match(line)
            if found:
                declares.append(found)
            else:
                others.append(line)
        return others, declares

    left_other, left = split(a)
    right_other, right = split(b)
    pairs: list[dict[str, Any]] = []
    for x, y in zip(left, right, strict=False):
        if x.group(0) == y.group(0):
            continue
        pairs.append(
            {
                "ssa": [x["ssa"], y["ssa"]],
                "final_type": [x["final"], y["final"]],
                "final_type_equal": x["final"] == y["final"],
                "base_type": [x["base_type"], y["base_type"]],
                "base_sha256": [
                    sha256_bytes(x["base"].encode()),
                    sha256_bytes(y["base"].encode()),
                ],
                "transformations": [
                    x["transformations"] or "",
                    y["transformations"] or "",
                ],
            }
        )
        pairs[-1]["same_value"] = same_constant(pairs[-1], (x["base"], y["base"]))
    return {
        "constants": [len(left), len(right)],
        "other_lines_equal": left_other == right_other,
        "differing_constants": pairs,
        "only_constant_bases_and_transformations_differ": left_other == right_other
        and len(left) == len(right)
        and all(p["final_type_equal"] and p["ssa"][0] == p["ssa"][1] for p in pairs),
        "every_differing_constant_holds_the_same_value": all(
            p["same_value"].get("equal") for p in pairs
        ),
    }


def decode_differences(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Descriptor by descriptor: two ``npu-objdump --json --decode``
    documents' ``decode`` members, compared field by field."""

    def flat(value: Any, prefix: str, out: dict[str, Any]) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                flat(inner, f"{prefix}.{key}" if prefix else key, out)
        elif isinstance(value, list):
            for index, inner in enumerate(value):
                flat(inner, f"{prefix}[{index}]", out)
        else:
            out[prefix] = value

    left: dict[str, Any] = {}
    right: dict[str, Any] = {}
    flat(a, "", left)
    flat(b, "", right)
    keys = sorted(set(left) | set(right))
    differing = [k for k in keys if left.get(k) != right.get(k)]
    return {
        "fields": [len(left), len(right)],
        "equal": not differing,
        "differing_count": len(differing),
        "differing": [
            {"field": k, "installed": left.get(k), "hybrid": right.get(k)}
            for k in differing[:64]
        ],
    }


def known_good(member: str, suite_o0: Path = SUITE_O0) -> dict[str, Any] | None:
    """The blob P4 recorded for ``member`` at ``-O0``: sha256 and size."""
    document = json.loads(suite_o0.read_text(encoding="utf-8"))
    for entry in document["members"]:
        if entry["name"] == member:
            blob: dict[str, Any] = entry["manifest"]["blob"]
            return {"sha256": blob["sha256"], "bytes": blob["bytes"]}
    return None


def scrub(text: str) -> str:
    return n0_reproduce.scrub(text)


# =============================================================================
# The tools (need C:/dev/n0).
# =============================================================================


def hidden_env(extra_path: list[Path] | None = None) -> dict[str, str]:
    """This process's environment with the NPU hidden (and the self-built
    tools' directories first on PATH when given)."""
    env = dict(os.environ)
    if extra_path:
        env["PATH"] = os.pathsep.join([*map(str, extra_path), env.get("PATH", "")])
    env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
    return env


def tool_env() -> dict[str, str]:
    return hidden_env([TBB_BIN, N0_BIN])


def run_tool(command: list[str], stderr_to: Path | None = None) -> dict[str, Any]:
    started = datetime.datetime.now(datetime.UTC)
    with open(stderr_to, "wb") if stderr_to else open(os.devnull, "wb") as err:
        done = subprocess.run(
            command,
            env=tool_env(),
            stdout=subprocess.PIPE,
            stderr=err,
            timeout=TOOL_TIMEOUT_S,
        )
    seconds = (datetime.datetime.now(datetime.UTC) - started).total_seconds()
    record: dict[str, Any] = {
        "command": [Path(command[0]).name, *(scrub(c) for c in command[1:])],
        "returncode": done.returncode,
        "seconds": round(seconds, 2),
    }
    if done.returncode != 0 and stderr_to is not None and stderr_to.exists():
        text = stderr_to.read_text("utf-8", errors="replace")
        errors = [ln[ln.find("error:") :] for ln in text.splitlines() if "error:" in ln]
        record["first_error"] = scrub((errors or text.splitlines() or [""])[0])[:400]
    return record


def vpux_opt_command(
    source: Path, out: Path, *, print_before: str | None = None
) -> list[str]:
    """``vpux-opt`` from the IE level to the ELF dialect (N1's route)."""
    command = [
        str(N0_BIN / "vpux-opt.exe"),
        f"--platform={PLATFORM}",
        "--default-hw-mode",
        f"--lower-VPUIP-to-ELF={ELF_OPTIONS}",
    ]
    if print_before:
        command.append(f"--mlir-print-ir-before={print_before}")
    return [*command, str(source), "-o", str(out)]


def export_command(elf_mlir: Path, out: Path) -> list[str]:
    return [
        str(N0_BIN / "vpux-translate.exe"),
        f"--platform={PLATFORM}",
        "--export-ELF",
        str(elf_mlir),
        "-o",
        str(out),
    ]


def import_command(xml: Path, out: Path, *extra: str) -> list[str]:
    return [
        str(N0_BIN / "vpux-translate.exe"),
        f"--platform={PLATFORM}",
        "--import-IE",
        *extra,
        str(xml),
        "-o",
        str(out),
    ]


def to_elf(
    source: Path, stem: Path, *, print_before: str | None = None
) -> dict[str, Any]:
    """``source`` through vpux-opt and --export-ELF; ``stem``.elf.mlir,
    ``stem``.elf and ``stem``.log (vpux-opt's stderr, with the module
    printed before ``print_before`` when given)."""
    elf_mlir, elf, log, export_log = (
        Path(f"{stem}{suffix}")
        for suffix in (".elf.mlir", ".elf", ".log", ".export.log")
    )
    for path in (elf_mlir, elf, log, export_log):
        path.unlink(missing_ok=True)
    steps = [
        run_tool(
            vpux_opt_command(source, elf_mlir, print_before=print_before),
            stderr_to=log,
        )
    ]
    if steps[-1]["returncode"] == 0:
        steps.append(run_tool(export_command(elf_mlir, elf), stderr_to=export_log))
    ok = all(s["returncode"] == 0 for s in steps) and elf.exists()
    record: dict[str, Any] = {"steps": steps, "accepted": ok}
    if ok:
        record["elf_sha256"] = sha256_file(elf)
        record["elf_bytes"] = elf.stat().st_size
    return record


def objdump_json(objdump: Path, blob: Path, *extra: str) -> dict[str, Any]:
    done = subprocess.run(
        [str(objdump), str(blob), "--json", *extra],
        capture_output=True,
        text=True,
        check=True,
    )
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def base_manifest() -> dict[str, Any]:
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "python": platform.python_version(),
        "os": platform.platform(),
        "platform": PLATFORM,
        "elf_options": ELF_OPTIONS,
        "no_driver_path": NO_DRIVER,
        "npu_compiler_commit": "2504676f126743605ce9551f23d108775e32e262",
        "intel_tools": {
            name: sha256_file(N0_BIN / name)
            for name in ("vpux-opt.exe", "vpux-translate.exe")
        },
    }


def write_document(document: dict[str, Any], out: Path) -> None:
    text = scrub(json.dumps(document, indent=2) + "\n")
    if "\\Users\\" in text or "/Users/" in text:
        raise SystemExit("refusing to write a user profile path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")


def onnx_path(member: str) -> Path:
    """The member's ONNX file in the suite cache."""
    from npu_suite import manifest as suite

    found = sorted(suite.cache_root().glob(f"onnx/*/{member}.onnx"))
    if len(found) != 1:
        raise SystemExit(
            f"{member}: expected one ONNX file in the suite cache, found {found}"
        )
    return found[0]


def npu_compile(
    member: str, out_dir: Path, *extra: str, repeats: int = 2
) -> dict[str, Any]:
    """``python -m npu_compile`` at -O0 offline in a fresh process with the
    NPU hidden; its manifest, or the failure."""
    out_dir = out_dir.resolve()
    command = [
        sys.executable,
        "-m",
        "npu_compile",
        str(onnx_path(member).resolve()),
        "--out-dir",
        str(out_dir),
        "--name",
        member,
        "--mode",
        "offline",
        "--level",
        "O0",
        "--repeats",
        str(repeats),
        *extra,
    ]
    env = hidden_env()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "python"), env.get("PYTHONPATH", "")]
    )
    started = datetime.datetime.now(datetime.UTC)
    done = subprocess.run(
        command,
        cwd=REPO / "python",
        env=env,
        capture_output=True,
        text=True,
        timeout=COMPILE_TIMEOUT_S,
    )
    seconds = (datetime.datetime.now(datetime.UTC) - started).total_seconds()
    record: dict[str, Any] = {
        "command": ["python", "-m", "npu_compile", f"{member}.onnx", *command[6:]],
        "returncode": done.returncode,
        "seconds": round(seconds, 1),
    }
    if done.returncode != 0:
        record["stderr_tail"] = scrub(done.stderr[-2000:])
        return record
    manifest = json.loads((out_dir / f"{member}.manifest.json").read_text("utf-8"))
    record["manifest"] = manifest
    return record


# =============================================================================
# Stage A.
# =============================================================================


def stage_a(args: argparse.Namespace) -> int:
    work: Path = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    name = args.name
    compiled = npu_compile(name, work / "ir")
    if compiled["returncode"] != 0:
        print(compiled.get("stderr_tail", ""), file=sys.stderr)
        return 1
    manifest = compiled["manifest"]
    installed_path = work / "ir" / f"{name}.blob"
    installed = installed_path.read_bytes()
    good = known_good(name)
    xml = work / "ir" / f"{name}.xml"

    forms: dict[str, dict[str, Any]] = {}
    custom = work / f"{name}.custom.mlir"
    debuginfo = work / f"{name}.custom_debuginfo.mlir"
    generic = work / f"{name}.generic.mlir"
    imports = {
        "custom": run_tool(import_command(xml, custom)),
        "custom_debuginfo": run_tool(
            import_command(xml, debuginfo, "--mlir-print-debuginfo")
        ),
        "generic": run_tool(
            import_command(
                xml, generic, "--mlir-print-op-generic", "--mlir-print-debuginfo"
            )
        ),
    }
    if any(r["returncode"] != 0 for r in imports.values()):
        print(f"import failed: {imports}", file=sys.stderr)
        return 1
    mixed_text, rewritten = generic_with_custom_constants(generic.read_text("utf-8"))
    mixed = work / f"{name}.generic_custom_constants.mlir"
    mixed.write_text(mixed_text, encoding="utf-8", newline="\n")
    bytecode = work / f"{name}.mlirbc"
    imports["bytecode"] = run_tool(
        [
            str(N0_BIN / "vpux-opt.exe"),
            f"--platform={PLATFORM}",
            "--emit-bytecode",
            str(custom),
            "-o",
            str(bytecode),
        ]
    )
    bare_text, removed = without_network_info(custom.read_text("utf-8"))
    bare = work / f"{name}.no_network_info.mlir"
    bare.write_text(bare_text, encoding="utf-8", newline="\n")
    sources = {
        "custom": custom,
        "custom_debuginfo": debuginfo,
        "generic": generic,
        "generic_custom_constants": mixed,
        "bytecode": bytecode,
        "no_network_info": bare,
    }
    for form, source in sources.items():
        record = to_elf(source, work / f"{name}.{form}")
        record["input_sha256"] = sha256_file(source)
        record["input_bytes"] = source.stat().st_size
        if record["accepted"]:
            elf = (work / f"{name}.{form}.elf").read_bytes()
            record["vs_installed_elf"] = compare_elf(installed, elf)
            packaged = package(elf, installed)
            if packaged is not None:
                out = work / f"{name}.{form}.packaged.blob"
                out.write_bytes(packaged)
                comparison = n0_reproduce.compare(
                    installed,
                    packaged,
                    n0_reproduce.objdump(args.objdump, installed_path),
                    n0_reproduce.objdump(args.objdump, out),
                )
                record["packaged"] = {
                    "sha256": sha256_bytes(packaged),
                    "bytes": len(packaged),
                    "comparison": comparison,
                    "equal_apart_from_compiler_hash": only_compiler_hash(comparison),
                }
        forms[form] = record
        verdict = record.get("packaged", {}).get("equal_apart_from_compiler_hash")
        print(f"{form}: accepted={record['accepted']} equal_apart_from_hash={verdict}")

    n0_selfbuilt = json.loads(
        (REPO / "experiments" / "n0" / "reproduce.json").read_text("utf-8")
    )["arms"]["selfbuilt"]["blob_sha256"]
    document = {
        "schema": "n2-stage-a/1",
        "manifest": base_manifest(),
        "member": name,
        "installed": {
            "npu_compile": {k: v for k, v in compiled.items() if k != "manifest"},
            "blob_sha256": manifest["blob"]["sha256"],
            "blob_bytes": manifest["blob"]["bytes"],
            "known_good": good,
            "is_known_good": good is not None
            and manifest["blob"]["sha256"] == good["sha256"],
            "npu_device_present": manifest["environment"]["npu_device_present"],
            "container": container(installed),
        },
        "imports": imports,
        "rewrites": {
            "generic_custom_constants_declares_rewritten": rewritten,
            "no_network_info_ops_removed": removed,
        },
        "forms": forms,
        "n0_selfbuilt_blob_sha256": n0_selfbuilt,
        "summary": {
            "accepted": [f for f, r in forms.items() if r["accepted"]],
            "refused": [f for f, r in forms.items() if not r["accepted"]],
            "equal_apart_from_compiler_hash": [
                f
                for f, r in forms.items()
                if r.get("packaged", {}).get("equal_apart_from_compiler_hash")
            ],
            "packaged_equals_n0_selfbuilt_blob": [
                f
                for f, r in forms.items()
                if r.get("packaged", {}).get("sha256") == n0_selfbuilt
            ],
        },
    }
    write_document(document, args.out or OUT_DIR / "stage-a.json")
    return 0


# =============================================================================
# Stage C: compile and compare.
# =============================================================================

_DUMP_BANNER = re.compile(r"^// -----// IR Dump Before .*$", re.MULTILINE)


def printed_module(log: str) -> str:
    """The module vpux-opt printed before the pass (the text after the one
    ``IR Dump Before`` banner), or empty."""
    found = list(_DUMP_BANNER.finditer(log))
    if not found:
        return ""
    return log[found[-1].end() :].strip() + "\n"


def verdict(elf: dict[str, Any], packaged: dict[str, Any] | None) -> dict[str, Any]:
    """Whether the hybrid blob is the installed one apart from the hash."""
    equal = bool(packaged and packaged["equal_apart_from_compiler_hash"])
    return {
        "elf_size_equal": elf["size_equal"],
        "packaged": packaged is not None,
        "equal_apart_from_compiler_hash": equal,
        "code_identical_to_installed": equal,
    }


def compile_member(args: argparse.Namespace, name: str) -> dict[str, Any]:
    work: Path = args.work_dir.resolve()
    installed_dir, hybrid_dir, view = work / "installed", work / "hybrid", work / "view"
    view.mkdir(parents=True, exist_ok=True)
    installed_run = npu_compile(name, installed_dir)
    hybrid_run = npu_compile(name, hybrid_dir, "--backend", "hybrid")
    record: dict[str, Any] = {
        "installed": {k: v for k, v in installed_run.items() if k != "manifest"},
        "hybrid": {k: v for k, v in hybrid_run.items() if k != "manifest"},
    }
    if installed_run["returncode"] != 0 or hybrid_run["returncode"] != 0:
        record["ok"] = False
        return record
    good = known_good(name)
    installed_manifest = installed_run["manifest"]
    hybrid_manifest = hybrid_run["manifest"]
    installed_path = installed_dir / f"{name}.blob"
    installed = installed_path.read_bytes()
    elf_path = hybrid_dir / f"{name}.blob"
    elf = elf_path.read_bytes()
    record["installed"].update(
        {
            "blob_sha256": installed_manifest["blob"]["sha256"],
            "blob_bytes": installed_manifest["blob"]["bytes"],
            "deterministic": installed_manifest["compiles"]["offline"]["deterministic"],
            "known_good": good,
            "is_known_good": good is not None
            and installed_manifest["blob"]["sha256"] == good["sha256"],
            "npu_device_present": installed_manifest["environment"][
                "npu_device_present"
            ],
            "container": container(installed),
        }
    )
    record["hybrid"].update(
        {
            "elf_sha256": hybrid_manifest["blob"]["sha256"],
            "elf_bytes": hybrid_manifest["blob"]["bytes"],
            "deterministic": hybrid_manifest["compiles"]["hybrid"]["deterministic"],
            "backend_ms": hybrid_manifest["compiles"]["hybrid"]["ms"],
            "ie_mlir_sha256": hybrid_manifest["ir"]["ie_mlir_sha256"],
            "same_front_half": all(
                installed_manifest["ir"][key] == hybrid_manifest["ir"][key]
                for key in ("npu_mlir_sha256", "ovir_mlir_sha256", "xml_sha256")
            ),
            "commands": hybrid_manifest["hybrid"]["commands"],
        }
    )
    elf_comparison = compare_elf(installed, elf)
    record["elf_vs_installed_elf"] = elf_comparison
    packaged = package(elf, installed)
    packaged_record: dict[str, Any] | None = None
    hybrid_blob = elf_path
    if packaged is not None:
        hybrid_blob = work / f"{name}.hybrid.blob"
        hybrid_blob.write_bytes(packaged)
        comparison = n0_reproduce.compare(
            installed,
            packaged,
            n0_reproduce.objdump(args.objdump, installed_path),
            n0_reproduce.objdump(args.objdump, hybrid_blob),
        )
        packaged_record = {
            "file": hybrid_blob.name,
            "sha256": sha256_bytes(packaged),
            "bytes": len(packaged),
            "comparison": comparison,
            "equal_apart_from_compiler_hash": only_compiler_hash(comparison),
        }
    else:
        record["by_section_bare_elf"] = n0_reproduce.compare(
            installed[: container(installed)["elf_bytes"]],
            elf,
            n0_reproduce.objdump(args.objdump, installed_path),
            n0_reproduce.objdump(args.objdump, elf_path),
        )
    record["packaged"] = packaged_record
    record["decode"] = decode_differences(
        objdump_json(args.objdump, installed_path, "--decode").get("decode", {}),
        objdump_json(args.objdump, hybrid_blob, "--decode").get("decode", {}),
    )

    # The IR level: Intel's import of the same XML and the emitter's text,
    # each at the IE entry and after every IE pass.
    imported = view / f"{name}.import.ie.mlir"
    record["ir"] = {
        "import": run_tool(
            import_command(
                installed_dir / f"{name}.xml", imported, "--mlir-print-debuginfo"
            )
        )
    }
    emitter_ie = hybrid_dir / f"{name}.ie.mlir"
    routes = {"import": imported, "emitter": emitter_ie}
    after: dict[str, str] = {}
    for route, source in routes.items():
        stem = view / f"{name}.{route}"
        result = to_elf(source, stem, print_before=FIRST_IE_TO_VPU_PASS)
        log = Path(f"{stem}.log").read_text("utf-8", errors="replace")
        after[route] = printed_module(log)
        Path(f"{stem}.after_ie.mlir").write_text(
            after[route], encoding="utf-8", newline="\n"
        )
        record["ir"][route] = result
    record["ir"]["import_route_elf_vs_installed"] = (
        compare_elf(installed, Path(f"{view / name}.import.elf").read_bytes())
        if record["ir"]["import"].get("accepted")
        else None
    )
    record["ir"]["emitter_route_elf_equals_hybrid_blob"] = (
        record["ir"]["emitter"].get("elf_sha256") == hybrid_manifest["blob"]["sha256"]
    )
    record["ir"]["at_ie_entry"] = ir_diff(
        imported.read_text("utf-8"), emitter_ie.read_text("utf-8")
    )
    record["ir"]["after_ie_passes"] = ir_diff(after["import"], after["emitter"])
    record["ir"]["after_ie_passes_constants"] = constant_differences(
        after["import"], after["emitter"]
    )
    record["verdict"] = verdict(elf_comparison, packaged_record)
    record["approval_candidate"] = {
        "file": hybrid_blob.name,
        "sha256": sha256_file(hybrid_blob),
        "bytes": hybrid_blob.stat().st_size,
        "form": "packaged" if packaged_record else "bare ELF",
        "code_identical_to_installed": record["verdict"]["code_identical_to_installed"],
    }
    record["ok"] = True
    return record


def compile_models(args: argparse.Namespace) -> int:
    from npu_bench import predictions

    args.work_dir.mkdir(parents=True, exist_ok=True)
    members = {}
    for name in args.names:
        members[name] = compile_member(args, name)
        v = members[name].get("verdict", {})
        print(
            f"{name}: ok={members[name]['ok']} "
            f"equal_apart_from_hash={v.get('equal_apart_from_compiler_hash')}"
        )
    import openvino

    manifest = base_manifest()
    manifest["openvino_version"] = openvino.__version__
    manifest["npu_objdump_sha256"] = sha256_file(args.objdump)
    equal = [
        n
        for n, r in members.items()
        if r.get("verdict", {}).get("equal_apart_from_compiler_hash")
    ]
    document = {
        "schema": "n2-hybrid/1",
        "prediction_id": PREDICTION_ID,
        "prediction_sha": predictions.landing_sha(PREDICTION_ID),
        "manifest": manifest,
        "members": members,
        "summary": {
            "compiled": [n for n, r in members.items() if r.get("ok")],
            "equal_apart_from_compiler_hash": equal,
            "equal_count": len(equal),
            "prediction_bracket": "2 of 2 equal apart from info.compiler.hash",
            "prediction_confirmed": len(equal) == len(MODELS)
            and set(args.names) == set(MODELS),
            "approval_candidates": {
                n: r["approval_candidate"]
                for n, r in members.items()
                if "approval_candidate" in r
            },
        },
    }
    write_document(document, args.out or OUT_DIR / "hybrid.json")
    return 0 if all(r.get("ok") for r in members.values()) else 1


def default_path(args: argparse.Namespace) -> int:
    work: Path = args.work_dir.resolve()
    members: dict[str, Any] = {}
    for name in args.names:
        run = npu_compile(name, work / name)
        good = known_good(name)
        entry = {k: v for k, v in run.items() if k != "manifest"}
        if run["returncode"] == 0:
            blob = run["manifest"]["blob"]
            entry.update(
                {
                    "blob_sha256": blob["sha256"],
                    "blob_bytes": blob["bytes"],
                    "known_good": good,
                    "unchanged": good is not None and blob["sha256"] == good["sha256"],
                    "npu_device_present": run["manifest"]["environment"][
                        "npu_device_present"
                    ],
                }
            )
        else:
            entry["unchanged"] = False
        members[name] = entry
        print(f"{name}: unchanged={entry['unchanged']}")
    manifest = base_manifest()
    manifest["tools"] = {
        tool: sha256_file(REPO / "build" / "bin" / f"{tool}.exe")
        for tool in ("npu-opt", "npu-translate")
    }
    all_unchanged = all(e["unchanged"] for e in members.values())
    document: dict[str, Any] = {
        "schema": "n2-default-path/1",
        "manifest": manifest,
        "reference": "experiments/p4/suite_o0.json",
        "members": members,
        "summary": {
            "unchanged": [n for n, e in members.items() if e["unchanged"]],
            "all_unchanged": all_unchanged,
        },
    }
    write_document(document, args.out or OUT_DIR / "default-path.json")
    return 0 if all_unchanged else 1


# =============================================================================
# The command line.
# =============================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    objdump_default = REPO / "build" / "bin" / "npu-objdump.exe"

    a = sub.add_parser("stage-a", help="prove the hand-off with Intel's own IR")
    a.add_argument("--work-dir", type=Path, required=True)
    a.add_argument("--name", default=MODELS[0])
    a.add_argument("--objdump", type=Path, default=objdump_default)
    a.add_argument("--out", type=Path)

    c = sub.add_parser("compile", help="Stage C: hybrid against installed")
    c.add_argument("--work-dir", type=Path, required=True)
    c.add_argument("--names", nargs="+", default=list(MODELS))
    c.add_argument("--objdump", type=Path, default=objdump_default)
    c.add_argument("--out", type=Path)

    d = sub.add_parser("default-path", help="default-path blobs against P4's")
    d.add_argument("--work-dir", type=Path, required=True)
    d.add_argument("--names", nargs="+", default=list(DEFAULT_PATH_MEMBERS))
    d.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if Path(NO_DRIVER).exists():
        raise SystemExit(f"{NO_DRIVER} must not exist: it hides the NPU")
    if args.command == "stage-a":
        return stage_a(args)
    if args.command == "compile":
        return compile_models(args)
    return default_path(args)


if __name__ == "__main__":
    sys.exit(main())
