# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-compile's pipeline: ONNX to an NPU blob, with a manifest (Section 13).

1. **Import**: the ONNX frontend (``npu_frontend.import_model``), whose output
   ``npu-opt`` has verified.
2. **Name**: the ONNX input and output names become ``ovir.name`` on the
   function's arguments and results, so the IR's tensors carry them.
3. **Optimize and lower** (spec Section 13): ``npu-opt --npu-o0``, the -O0
   pipeline, where this project makes its precision decisions (ADR 0033)
   and nothing else; ``--npu-o1`` adds the hygiene of ADR 0056 in front of
   it. At -O2 (ADR 0059) the hard sigmoid fold (ADR 0058) and the INT8 pass
   (ADR 0049) with the mixed precision policy (ADR 0057) run first, then
   -O1's pipeline. A ``Quantization`` at -O0 (``npu-compile --quantize``)
   is P7's route: ``--npu-quantize`` then ``--npu-o0``.
4. **Serialize**: ``npu-translate --ovir-to-ir``, an OpenVINO IR ``.xml`` and
   ``.bin`` (ADR 0035).
5. **Compile**: OpenVINO's NPU plugin, with the pinned compiler, platform and
   hints (``pins.py``, ADR 0034), then ``export_model``: the blob.

Everything after step 4 is Intel's compiler. A manifest beside every blob
says what made it: the commit, every intermediate hash, the OpenVINO,
compiler and driver versions, the configuration and the cache state.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import platform
import re
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import onnx
from npu_frontend import import_model
from npu_frontend.verify import find_tool
from onnx import ModelProto

from . import pins

SCHEMA: Final[str] = "npu-compile-manifest/1"
REPO: Final[Path] = Path(__file__).resolve().parents[2]

#: Compiles after the first, in the same process: they show whether the
#: compiler is deterministic and how long a compile takes once its library
#: is loaded.
DEFAULT_REPEATS: Final[int] = 2

# A compiler library that will not load: the openvino wheel for Linux ships
# no NPU compiler (D-0075), so offline compilation is impossible there. Only
# this is "unavailable"; any other exception is a failed compile.
_CANNOT_LOAD = re.compile(
    r"Cannot load library [\"']?(?P<path>[^\"'\n]*?npu_compiler[^\"'\s:]*?"
    r"\.(?:so(?:\.\d+)*|dll|dylib))"
)


class CompileError(RuntimeError):
    """A stage of npu-compile failed; the message names the stage."""


class CompilerUnavailableError(CompileError):
    """The OpenVINO install has no NPU compiler that loads here."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


# =============================================================================
# Naming the interface.
# =============================================================================


def mlir_string(text: str) -> str:
    """``text`` as an MLIR string literal."""
    out = []
    for byte in text.encode("utf-8"):
        char = chr(byte)
        if char in '"\\' or byte < 0x20 or byte >= 0x7F:
            out.append(f"\\{byte:02X}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


_HEADER = re.compile(r"^(?P<indent>\s*)func\.func @\w+\(", re.MULTILINE)
_ARGUMENT = re.compile(r"(%arg(?P<index>\d+): tensor<[^>]*>)")


def name_signature(
    module_text: str, argument_names: Sequence[str], result_names: Sequence[str]
) -> str:
    """The module with ``ovir.name`` on each argument and result.

    Reads the one function header ``npu-opt`` printed: arguments are
    ``%argN: tensor<...>`` and results ``-> tensor<...>`` or
    ``-> (tensor<...>, ...)``, all static tensors without encoding (the
    dialect allows nothing else), so neither can hold a ``>`` or a comma
    inside a type.
    """
    headers = list(_HEADER.finditer(module_text))
    if len(headers) != 1:
        raise CompileError(
            f"name: expected one func.func in the imported module, found {len(headers)}"
        )
    start = headers[0].start()
    end = module_text.index("\n", start)
    header = module_text[start:end]
    arrow = header.rfind(") -> ")
    if arrow < 0 or not header.endswith(" {"):
        raise CompileError(f"name: cannot read the function header {header!r}")
    arguments, results = header[: arrow + 1], header[arrow + len(") -> ") : -2]

    def with_name(match: re.Match[str]) -> str:
        index = int(match.group("index"))
        return f"{match.group(1)} {{ovir.name = {mlir_string(argument_names[index])}}}"

    named_arguments, count = _ARGUMENT.subn(with_name, arguments)
    if count != len(argument_names):
        raise CompileError(
            f"name: the header has {count} arguments and the model {len(argument_names)}"
        )
    types = results[1:-1].split(", ") if results.startswith("(") else [results]
    if len(types) != len(result_names):
        raise CompileError(
            f"name: the header has {len(types)} results and the model {len(result_names)}"
        )
    named_results = ", ".join(
        f"{t} {{ovir.name = {mlir_string(n)}}}"
        for t, n in zip(types, result_names, strict=True)
    )
    new_header = f"{named_arguments} -> ({named_results}) {{"
    return module_text[:start] + new_header + module_text[end:]


# =============================================================================
# The tools.
# =============================================================================


def run_tool(name: str, args: Sequence[str], data: bytes, stage: str) -> bytes:
    completed = subprocess.run(
        [str(find_tool(name)), *args], input=data, capture_output=True, check=False
    )
    if completed.returncode != 0:
        raise CompileError(
            f"{stage}: {name} failed (exit {completed.returncode}):\n"
            + completed.stderr.decode("utf-8", errors="replace").strip()
        )
    return completed.stdout


@dataclass(frozen=True)
class Quantization:
    """What ``--npu-quantize`` applies (ADR 0049): a calibration statistics
    file, one of its configurations, whether activations are quantized
    (``False`` only for the D-0080 guard's weights only model), and the ops
    the mixed precision policy keeps float (ADR 0057), by ONNX name."""

    calibration: Path
    config: str
    activations: bool = True
    keep_float: tuple[str, ...] = ()

    def option(self) -> str:
        path = self.calibration.resolve().as_posix()
        if any(c in path for c in " {}'\""):
            raise CompileError(
                f"quantize: the calibration path {path!r} holds a character "
                "MLIR pass options cannot carry"
            )
        for name in self.keep_float:
            if not name or any(c in name for c in " ,{}'\"="):
                raise CompileError(
                    f"quantize: the op name {name!r} cannot be passed in keep-float"
                )
        flag = "true" if self.activations else "false"
        keep = f" keep-float={','.join(self.keep_float)}" if self.keep_float else ""
        return (
            f"--npu-quantize=calibration={path} config={self.config} "
            f"activations={flag}{keep}"
        )

    def record(self) -> dict[str, Any]:
        return {
            "calibration_file": self.calibration.name,
            "calibration_sha256": sha256_file(self.calibration),
            "config": self.config,
            "activations": self.activations,
            "keep_float": list(self.keep_float),
        }


#: The optimization levels of spec Section 13.
LEVELS: Final[tuple[str, ...]] = ("O0", "O1", "O2")


@dataclass(frozen=True)
class Optimization:
    """What a level runs (spec Section 13).

    - ``O0``: the lowering (ADR 0033); with ``quantization``, P7's INT8
      route (the pass, then the lowering).
    - ``O1``: the hygiene of ADR 0056, then the lowering.
    - ``O2`` (ADR 0059): the hard sigmoid fold (ADR 0058) if
      ``fold_hard_sigmoid``, the INT8 pass with the mixed precision policy
      if ``quantization`` (ADR 0057), then -O1. A leave one out variant is
      an ``O2`` with one piece off.
    """

    level: str = "O0"
    quantization: Quantization | None = None
    fold_hard_sigmoid: bool = False

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise CompileError(f"the level must be one of {LEVELS}, not {self.level!r}")
        if self.level == "O1" and (self.quantization or self.fold_hard_sigmoid):
            raise CompileError("-O1 is hygiene only: no quantization and no fold")
        if self.level == "O0" and self.fold_hard_sigmoid:
            raise CompileError("-O0 runs no rewrite")

    @property
    def lowering(self) -> str:
        """The npu-opt pipeline that ends the level."""
        return "--npu-o0" if self.level == "O0" else "--npu-o1"

    def record(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "quantization": (
                None if self.quantization is None else self.quantization.record()
            ),
            "fold_hard_sigmoid": self.fold_hard_sigmoid,
        }


def fold_hard_sigmoid(npu_text: str) -> str:
    """``npu-opt --npu-fold-hard-sigmoid`` (ADR 0058), with debug information."""
    out = run_tool(
        "npu-opt",
        ["-", "--npu-fold-hard-sigmoid", "--mlir-print-debuginfo"],
        npu_text.encode("utf-8"),
        "rewrite",
    )
    return out.decode("utf-8").replace("\r\n", "\n")


def quantize(npu_text: str, quantization: Quantization) -> str:
    """``npu-opt --npu-quantize`` on a verified npu module; the quantized
    npu module, with debug information."""
    out = run_tool(
        "npu-opt",
        ["-", quantization.option(), "--mlir-print-debuginfo"],
        npu_text.encode("utf-8"),
        "quantize",
    )
    return out.decode("utf-8").replace("\r\n", "\n")


def lower(npu_text: str, *, compute_precision: str = "f16", level: str = "O0") -> str:
    """The pipeline that ends ``level`` on a verified npu module (``--npu-o0``,
    or ``--npu-o1`` for -O1 and -O2, whose own passes run before it); the ovir
    module."""
    if compute_precision == "f16":
        pipeline = [Optimization(level).lowering]
    else:
        pipeline = [f"--convert-npu-to-ovir=compute-precision={compute_precision}"]
    out = run_tool(
        "npu-opt",
        ["-", *pipeline, "--mlir-print-debuginfo"],
        npu_text.encode("utf-8"),
        "lower",
    )
    return out.decode("utf-8").replace("\r\n", "\n")


def serialize(ovir_text: str, xml_path: Path, bin_path: Path) -> None:
    """``npu-translate --ovir-to-ir``: the .xml and the .bin."""
    xml = run_tool(
        "npu-translate",
        ["-", "--ovir-to-ir", f"--ir-weights={bin_path}"],
        ovir_text.encode("utf-8"),
        "serialize",
    )
    xml_path.write_bytes(xml)


@dataclass
class IR:
    """The intermediate files of one model, and the names of its interface."""

    npu: Path
    ovir: Path
    xml: Path
    bin: Path
    argument_names: tuple[str, ...]
    result_names: tuple[str, ...]


def optimize(npu_text: str, optimization: Optimization) -> str:
    """The passes of ``optimization`` that run before its lowering: the npu
    module the reference interpreter checks the device against."""
    if optimization.fold_hard_sigmoid:
        npu_text = fold_hard_sigmoid(npu_text)
    if optimization.quantization is not None:
        npu_text = quantize(npu_text, optimization.quantization)
    return npu_text


def build_ir(
    model: ModelProto,
    out_dir: Path,
    name: str,
    *,
    compute_precision: str = "f16",
    quantization: Quantization | None = None,
    optimization: Optimization | None = None,
) -> IR:
    """Import, name, optimize, lower and serialize ``model`` into ``out_dir``.

    ``optimization`` is the level (-O0 by default); ``quantization`` alone is
    P7's -O0 INT8 route and cannot be given with it. The ``.npu.mlir``
    written is the module after the level's own passes and before its
    lowering (the quantized module, with INT8), the one the reference
    interpreter checks the device against.
    """
    if optimization is None:
        optimization = Optimization("O0", quantization)
    elif quantization is not None:
        raise CompileError("give the quantization inside the optimization")
    out_dir.mkdir(parents=True, exist_ok=True)
    imported = import_model(model)
    npu_text = name_signature(
        imported.text, imported.argument_names, imported.result_names
    )
    npu_text = optimize(npu_text, optimization)
    ovir_text = lower(
        npu_text, compute_precision=compute_precision, level=optimization.level
    )
    ir = IR(
        npu=out_dir / f"{name}.npu.mlir",
        ovir=out_dir / f"{name}.ovir.mlir",
        xml=out_dir / f"{name}.xml",
        bin=out_dir / f"{name}.bin",
        argument_names=imported.argument_names,
        result_names=imported.result_names,
    )
    ir.npu.write_text(npu_text, encoding="utf-8", newline="\n")
    ir.ovir.write_text(ovir_text, encoding="utf-8", newline="\n")
    serialize(ovir_text, ir.xml, ir.bin)
    return ir


# =============================================================================
# Intel's compiler.
# =============================================================================


@dataclass
class Blob:
    data: bytes
    config: dict[str, str]
    cold_ms: float
    warm_ms: list[float] = field(default_factory=list)
    repeat_hashes: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return sha256_bytes(self.data)

    @property
    def deterministic(self) -> bool:
        return all(h == self.sha256 for h in self.repeat_hashes)


def _export(compiled: Any) -> bytes:
    stream = io.BytesIO()
    compiled.export_model(stream)
    return stream.getvalue()


def compile_blob(
    core: Any,
    xml: Path,
    *,
    offline: bool,
    compiler_type: str = pins.COMPILER_TYPE,
    repeats: int = DEFAULT_REPEATS,
    extra_config: dict[str, str] | None = None,
) -> Blob:
    """Read the IR and compile it for the NPU, ``1 + repeats`` times.

    The first compile is "cold" (in a fresh process it includes loading the
    compiler library); the others are "warm". No compile cache is set, so
    with the PLUGIN compiler every one of them compiles. ``extra_config`` is
    for measurements only (the DRIVER compiler's cache switch).
    """
    model = core.read_model(str(xml))
    config = pins.compile_config(offline=offline, compiler_type=compiler_type)
    config.update(extra_config or {})
    try:
        start = time.perf_counter()
        compiled = core.compile_model(model, "NPU", config)
        cold = (time.perf_counter() - start) * 1e3
    except Exception as exc:
        if _CANNOT_LOAD.search(str(exc)):
            raise CompilerUnavailableError(f"compile: {exc}") from exc
        raise CompileError(f"compile: the NPU compiler refused the IR:\n{exc}") from exc
    blob = Blob(_export(compiled), config, round(cold, 1))
    del compiled
    for _ in range(repeats):
        start = time.perf_counter()
        again = core.compile_model(model, "NPU", config)
        blob.warm_ms.append(round((time.perf_counter() - start) * 1e3, 1))
        blob.repeat_hashes.append(sha256_bytes(_export(again)))
        del again
    return blob


# =============================================================================
# The manifest.
# =============================================================================


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _property(core: Any, key: str, options: dict[str, str] | None = None) -> Any:
    try:
        value = (
            core.get_property("NPU", key, options)
            if options
            else core.get_property("NPU", key)
        )
    except Exception as exc:  # noqa: BLE001 - recorded, never hidden
        return {"unavailable": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"}
    return value if isinstance(value, str | int | float | bool) else str(value)


def environment(core: Any, compiler_type: str) -> dict[str, Any]:
    """What a manifest records about the machine and the OpenVINO install."""
    import openvino as ov

    devices = list(core.available_devices)
    return {
        "openvino_version": ov.__version__,
        "onnx_version": onnx.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "npu_device_present": "NPU" in devices,
        "compiler_type": compiler_type,
        "compiler_version": _property(
            core, "NPU_COMPILER_VERSION", {"NPU_COMPILER_TYPE": compiler_type}
        ),
        "driver_version": _property(core, "NPU_DRIVER_VERSION"),
        "device_architecture": _property(core, "DEVICE_ARCHITECTURE"),
        "full_device_name": _property(core, "FULL_DEVICE_NAME"),
        # No CACHE_DIR is set, so OpenVINO's model cache is off and every
        # compile compiles; the driver's own cache matters only to the
        # DRIVER compiler type, and its setting is recorded too.
        "compile_cache": {
            "cache_dir": _property(core, "CACHE_DIR"),
            "npu_bypass_umd_caching": _property(core, "NPU_BYPASS_UMD_CACHING"),
        },
    }


def tool_record(name: str) -> dict[str, str]:
    path = find_tool(name)
    return {"name": path.name, "sha256": sha256_file(path)}


def compile_onnx(
    model_path: Path,
    out_dir: Path,
    *,
    name: str | None = None,
    mode: str = "offline",
    compiler_type: str = pins.COMPILER_TYPE,
    repeats: int = DEFAULT_REPEATS,
    quantization: Quantization | None = None,
    optimization: Optimization | None = None,
    backend: str = "openvino",
    intel_tools: Path | None = None,
    tiles: int | None = None,
) -> dict[str, Any]:
    """The whole pipeline on one ONNX file; writes the files and the manifest.

    ``mode`` is ``offline`` (``NPU_PLATFORM`` set, no device needed),
    ``device`` (the NPU present decides the platform), or ``both``, which
    compiles both ways, keeps the offline blob and records whether the two
    are byte identical (writing the device blob beside it when not).

    ``backend`` is ``openvino`` (the default: OpenVINO's NPU plugin) or
    ``hybrid`` (N2: this project's IE dialect text through Intel's self-built
    backend, found in ``intel_tools``; `compile_onnx_hybrid`) or ``native``
    (N3: this project's own emitter of one FP16 convolution on one tile; N4:
    its program writer on ``tiles`` tiles; `compile_onnx_native`). ``tiles``
    goes with the native backend only.
    """
    if tiles is not None and backend != "native":
        raise CompileError(
            f"backend: --tiles goes with the native backend, not {backend}"
        )
    if backend == "hybrid":
        return compile_onnx_hybrid(
            model_path,
            out_dir,
            name=name,
            mode=mode,
            repeats=repeats,
            quantization=quantization,
            optimization=optimization,
            intel_tools=intel_tools,
        )
    if backend == "native":
        if quantization is not None:
            raise CompileError(
                "backend: the native backend writes FP16 at -O0 only, not with --quantize"
            )
        return compile_onnx_native(
            model_path,
            out_dir,
            name=name,
            mode=mode,
            repeats=repeats,
            optimization=optimization,
            tiles=1 if tiles is None else tiles,
        )
    if backend != "openvino":
        raise CompileError(
            f"backend must be openvino, hybrid or native, not {backend!r}"
        )
    import openvino as ov

    if mode not in ("offline", "device", "both"):
        raise CompileError(f"mode must be offline, device or both, not {mode!r}")
    name = name or model_path.stem
    model_bytes = model_path.read_bytes()
    model = onnx.load_from_string(model_bytes)
    if optimization is None:
        optimization = Optimization("O0", quantization)
    elif quantization is not None:
        raise CompileError("give the quantization inside the optimization")
    ir = build_ir(model, out_dir, name, optimization=optimization)
    core = ov.Core()
    env = environment(core, compiler_type)
    if mode != "offline" and not env["npu_device_present"]:
        raise CompileError(
            f"compile: mode {mode} needs an NPU, and OpenVINO sees {list(core.available_devices)}"
        )

    blobs: dict[str, Blob] = {}
    if mode in ("offline", "both"):
        blobs["offline"] = compile_blob(
            core, ir.xml, offline=True, compiler_type=compiler_type, repeats=repeats
        )
    if mode in ("device", "both"):
        blobs["device"] = compile_blob(
            core, ir.xml, offline=False, compiler_type=compiler_type, repeats=repeats
        )
    kept = blobs["offline"] if "offline" in blobs else blobs["device"]
    blob_path = out_dir / f"{name}.blob"
    blob_path.write_bytes(kept.data)

    compiles: dict[str, Any] = {}
    for key, blob in blobs.items():
        compiles[key] = {
            "config": blob.config,
            "blob_sha256": blob.sha256,
            "blob_bytes": len(blob.data),
            "cold_ms": blob.cold_ms,
            "warm_ms": blob.warm_ms,
            "deterministic": blob.deterministic,
        }
    offline_equals_device: bool | None = None
    if len(blobs) == 2:
        offline_equals_device = blobs["offline"].sha256 == blobs["device"].sha256
        if not offline_equals_device:
            (out_dir / f"{name}.device.blob").write_bytes(blobs["device"].data)

    git_sha = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "name": name,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha,
        "git_dirty": None if dirty is None else bool(dirty),
        "pipeline": f"-{optimization.level}",
        "quantization": (
            None
            if optimization.quantization is None
            else optimization.quantization.record()
        ),
        "optimization": optimization.record(),
        "model": {"file": model_path.name, "sha256": sha256_bytes(model_bytes)},
        "interface": {
            "inputs": list(ir.argument_names),
            "outputs": list(ir.result_names),
        },
        "ir": {
            "npu_mlir_sha256": sha256_file(ir.npu),
            "ovir_mlir_sha256": sha256_file(ir.ovir),
            "xml_sha256": sha256_file(ir.xml),
            "bin_sha256": sha256_file(ir.bin),
            "bin_bytes": ir.bin.stat().st_size,
        },
        "tools": [tool_record("npu-opt"), tool_record("npu-translate")],
        "pins": {
            "compiler_type": compiler_type,
            "platform": pins.PLATFORM,
            "inference_precision_hint": pins.INFERENCE_PRECISION,
            "performance_hint": pins.PERFORMANCE_HINT,
        },
        "environment": env,
        "mode": mode,
        "compiles": compiles,
        "offline_equals_device": offline_equals_device,
        "blob": {
            "file": blob_path.name,
            "sha256": kept.sha256,
            "bytes": len(kept.data),
        },
    }
    (out_dir / f"{name}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


# =============================================================================
# The hybrid backend (N2, ADR 0065).
# =============================================================================

HYBRID_SCHEMA: Final[str] = "npu-compile-manifest/1+hybrid"


def compile_onnx_hybrid(
    model_path: Path,
    out_dir: Path,
    *,
    name: str | None = None,
    mode: str = "offline",
    repeats: int = DEFAULT_REPEATS,
    quantization: Quantization | None = None,
    optimization: Optimization | None = None,
    intel_tools: Path | None = None,
) -> dict[str, Any]:
    """The front half as the default path runs it, then the hybrid backend
    (`npu_compile.hybrid`): the IE dialect text and Intel's self-built
    backend. Writes ``NAME.ie.mlir``, ``NAME.hybrid.elf.mlir``, the blob and
    the manifest. No OpenVINO device query is made; only ``offline`` is a
    mode here, since Intel's tools compile for the 5010 with no device."""
    import openvino as ov

    from . import hybrid

    if mode != "offline":
        raise CompileError(
            f"backend: the hybrid backend compiles offline only, not in mode {mode}"
        )
    try:
        tools = hybrid.IntelTools.locate(intel_tools)
    except hybrid.HybridUnavailableError as exc:
        raise CompilerUnavailableError(str(exc)) from exc
    name = name or model_path.stem
    model_bytes = model_path.read_bytes()
    model = onnx.load_from_string(model_bytes)
    if optimization is None:
        optimization = Optimization("O0", quantization)
    elif quantization is not None:
        raise CompileError("give the quantization inside the optimization")
    ir = build_ir(model, out_dir, name, optimization=optimization)
    ie = out_dir / f"{name}.ie.mlir"
    try:
        hybrid.emit_ie(ir.ovir, ie)
        produced = hybrid.compile_ie(tools, ie, out_dir, name, repeats=repeats)
    except hybrid.HybridError as exc:
        raise CompileError(str(exc)) from exc
    blob_path = out_dir / f"{name}.blob"
    blob_path.write_bytes(produced.data)
    elf_mlir = out_dir / f"{name}.hybrid.elf.mlir"
    commands = hybrid.backend_commands(tools, ie, elf_mlir, blob_path)
    git_sha = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    manifest: dict[str, Any] = {
        "schema": HYBRID_SCHEMA,
        "name": name,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha,
        "git_dirty": None if dirty is None else bool(dirty),
        "pipeline": f"-{optimization.level}",
        "backend": "hybrid",
        "quantization": (
            None
            if optimization.quantization is None
            else optimization.quantization.record()
        ),
        "optimization": optimization.record(),
        "model": {"file": model_path.name, "sha256": sha256_bytes(model_bytes)},
        "interface": {
            "inputs": list(ir.argument_names),
            "outputs": list(ir.result_names),
        },
        "ir": {
            "npu_mlir_sha256": sha256_file(ir.npu),
            "ovir_mlir_sha256": sha256_file(ir.ovir),
            "xml_sha256": sha256_file(ir.xml),
            "bin_sha256": sha256_file(ir.bin),
            "bin_bytes": ir.bin.stat().st_size,
            "ie_mlir_sha256": sha256_file(ie),
            "elf_mlir_sha256": sha256_file(elf_mlir),
        },
        "tools": [tool_record("npu-opt"), tool_record("npu-translate")],
        "intel_tools": tools.record(),
        "hybrid": {
            "platform": hybrid.PLATFORM,
            "elf_options": hybrid.ELF_OPTIONS,
            "commands": [hybrid.display(c) for c in commands],
            "npu_hidden": hybrid.NO_DRIVER,
        },
        "environment": {
            "openvino_version": ov.__version__,
            "onnx_version": onnx.__version__,
            "python": platform.python_version(),
            "os": platform.platform(),
            "device_queried": False,
        },
        "mode": mode,
        "compiles": {
            "hybrid": {
                "blob_sha256": produced.sha256,
                "blob_bytes": len(produced.data),
                "ms": produced.ms,
                "deterministic": produced.deterministic,
            }
        },
        "offline_equals_device": None,
        "blob": {
            "file": blob_path.name,
            "sha256": produced.sha256,
            "bytes": len(produced.data),
        },
    }
    (out_dir / f"{name}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


# =============================================================================
# The native backend (N3, ADR 0066).
# =============================================================================

NATIVE_SCHEMA: Final[str] = "npu-compile-manifest/1+native"
# The tiles of the NPU 5010 (DPU_GROUPS_3), the most the native backend
# writes (include/NPU/Target/NPUNative/Network.h, kMaxNativeTiles).
MAX_NATIVE_TILES: Final[int] = 3


def _native_tiles_args(tiles: int) -> list[str]:
    """The ``--native-tiles`` option of a run on ``tiles`` tiles: none for
    one, the translation's default, so N3's command stays as it was."""
    return [] if tiles == 1 else [f"--native-tiles={tiles}"]


def _native_translate(ovir: Path, option: str, out: Path, tiles: int = 1) -> None:
    completed = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(ovir),
            option,
            *_native_tiles_args(tiles),
            "-o",
            str(out),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        out.unlink(missing_ok=True)
        raise CompileError(
            f"native: npu-translate {option} failed (exit "
            f"{completed.returncode}):\n"
            + completed.stderr.decode("utf-8", errors="replace").strip()
        )


def native_emit(ovir: Path, blob: Path, trace: Path, tiles: int = 1) -> float:
    """``npu-translate --ovir-to-native`` and ``--ovir-to-native-trace`` on
    ``tiles`` tiles: the blob and the value trace. Returns the blob's emit
    time in ms."""
    start = time.perf_counter()
    _native_translate(ovir, "--ovir-to-native", blob, tiles)
    ms = (time.perf_counter() - start) * 1000.0
    _native_translate(ovir, "--ovir-to-native-trace", trace, tiles)
    return round(ms, 1)


def compile_onnx_native(
    model_path: Path,
    out_dir: Path,
    *,
    name: str | None = None,
    mode: str = "offline",
    repeats: int = DEFAULT_REPEATS,
    optimization: Optimization | None = None,
    tiles: int = 1,
) -> dict[str, Any]:
    """The front half as the default path runs it at -O0, then this
    project's native backend (``npu-translate --ovir-to-native``): N3's
    emitter of one FP16 convolution on one tile, or N4's program writer of
    a chain of convolutions with a residual add on ``tiles`` tiles (1 to 3,
    ADR 0067), or a named refusal. Writes the blob,
    ``NAME.native.trace.tsv`` (every value the backend set, with the rule it
    follows) and the manifest. Neither OpenVINO's compiler nor a device is
    used; ``offline`` is the only mode."""
    if mode != "offline":
        raise CompileError(
            f"backend: the native backend compiles offline only, not in mode {mode}"
        )
    if optimization is None:
        optimization = Optimization("O0", None)
    if optimization.level != "O0" or optimization.quantization is not None:
        raise CompileError(
            "backend: the native backend writes FP16 at -O0 only, not "
            f"-{optimization.level}"
            + (" with --quantize" if optimization.quantization is not None else "")
        )
    if repeats < 1:
        raise CompileError(f"repeats must be at least 1, not {repeats}")
    if not 1 <= tiles <= MAX_NATIVE_TILES:
        raise CompileError(
            f"backend: the native backend writes 1 to {MAX_NATIVE_TILES} tiles "
            f"(the NPU 5010 has {MAX_NATIVE_TILES}), not {tiles}"
        )
    name = name or model_path.stem
    model_bytes = model_path.read_bytes()
    model = onnx.load_from_string(model_bytes)
    ir = build_ir(model, out_dir, name, optimization=optimization)
    blob_path = out_dir / f"{name}.blob"
    trace_path = out_dir / f"{name}.native.trace.tsv"
    ms = native_emit(ir.ovir, blob_path, trace_path, tiles)
    data = blob_path.read_bytes()
    deterministic = True
    for _ in range(repeats - 1):
        again = out_dir / f"{name}.native.again.blob"
        again_trace = out_dir / f"{name}.native.again.trace.tsv"
        native_emit(ir.ovir, again, again_trace, tiles)
        deterministic &= again.read_bytes() == data
        again.unlink()
        again_trace.unlink()
    digest = sha256_bytes(data)
    git_sha = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    manifest: dict[str, Any] = {
        "schema": NATIVE_SCHEMA,
        "name": name,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha,
        "git_dirty": None if dirty is None else bool(dirty),
        "pipeline": f"-{optimization.level}",
        "backend": "native",
        "quantization": None,
        "optimization": optimization.record(),
        "model": {"file": model_path.name, "sha256": sha256_bytes(model_bytes)},
        "interface": {
            "inputs": list(ir.argument_names),
            "outputs": list(ir.result_names),
        },
        "ir": {
            "npu_mlir_sha256": sha256_file(ir.npu),
            "ovir_mlir_sha256": sha256_file(ir.ovir),
            "xml_sha256": sha256_file(ir.xml),
            "bin_sha256": sha256_file(ir.bin),
            "bin_bytes": ir.bin.stat().st_size,
            "native_trace_sha256": sha256_file(trace_path),
        },
        "tools": [tool_record("npu-opt"), tool_record("npu-translate")],
        "native": {
            "platform": pins.PLATFORM,
            "tiles": tiles,
            "command": " ".join(
                [
                    "npu-translate",
                    ir.ovir.name,
                    "--ovir-to-native",
                    *_native_tiles_args(tiles),
                    "-o",
                    blob_path.name,
                ]
            ),
        },
        "environment": {
            "onnx_version": onnx.__version__,
            "python": platform.python_version(),
            "os": platform.platform(),
            "device_queried": False,
        },
        "mode": mode,
        "compiles": {
            "native": {
                "blob_sha256": digest,
                "blob_bytes": len(data),
                "ms": ms,
                "deterministic": deterministic,
            }
        },
        "offline_equals_device": None,
        "blob": {"file": blob_path.name, "sha256": digest, "bytes": len(data)},
    }
    (out_dir / f"{name}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
