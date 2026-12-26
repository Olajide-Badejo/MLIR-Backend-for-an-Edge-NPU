# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-compile's hybrid backend (N2, ADR 0065): Intel's backend from the IE level.

The default backend hands OpenVINO IR to OpenVINO's NPU plugin, whose
compiler imports it into its IE dialect and compiles from there. The hybrid
backend writes that IE dialect itself and hands it to Intel's compiler as
MLIR text:

1. ``npu-translate --ovir-to-intel-ie`` writes the ovir module (the one the
   default path serializes, after ADR 0033's precision policy) as an IE
   dialect module: ``NAME.ie.mlir``.
2. Intel's ``vpux-opt --platform=NPU5010 --default-hw-mode
   --lower-VPUIP-to-ELF=<the plugin's 5010 options>`` runs every pass from
   the IE level down to the ELF dialect: ``NAME.hybrid.elf.mlir``.
3. Intel's ``vpux-translate --export-ELF`` writes the blob: ``NAME.blob``,
   the ELF as the compiler writes it, without the plugin's container.

Intel's tools are the ones built from source in N0 (``docs/OPTION2.md``):
``vpux-opt.exe`` and ``vpux-translate.exe``, found in ``$NPU_INTEL_TOOLS_DIR``
or ``C:/dev/n0/src/openvino/bin/intel64/Release``, with oneTBB's DLL from
``$NPU_INTEL_TBB_DIR`` or the N0 tree. Every tool runs with the NPU hidden
from its process (``ZE_ENABLE_ALT_DRIVERS`` at a driver path that does not
exist), and nothing here asks OpenVINO about a device. The result is new
code until shown otherwise: a hybrid blob runs on the NPU only with the
owner's approval, attended (``scripts/n2_device_run.py``).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from npu_frontend.verify import find_tool

TOOLS_ENV: Final[str] = "NPU_INTEL_TOOLS_DIR"
TBB_ENV: Final[str] = "NPU_INTEL_TBB_DIR"
DEFAULT_TOOLS: Final[Path] = Path("C:/dev/n0/src/openvino/bin/intel64/Release")
DEFAULT_TBB: Final[Path] = Path("C:/dev/n0/src/openvino/temp/Windows_AMD64/tbb/bin")
#: A Level Zero driver path that does not exist: with it the loader finds no
#: driver, so no process here can reach the NPU (``n0_reproduce.py``).
NO_DRIVER: Final[str] = "C:\\dev\\n0\\no-driver\\ze_no_driver.dll"
PLATFORM: Final[str] = "NPU5010"
#: The options the plugin's ELF pipeline sets for the 5010 (N1,
#: ``scripts/n1_compiler_view.py``): full workload management with pages and
#: barriers programmed by DMAs.
ELF_OPTIONS: Final[str] = (
    "workload-management-mode=FWLM_V1_PAGES "
    "workload-management-barrier-programming-mode=ALL_BARRIER_DMAS_SCHEDULED"
)
TOOL_TIMEOUT_S: Final[int] = 900


class HybridError(RuntimeError):
    """A stage of the hybrid backend failed; the message names the stage."""


class HybridUnavailableError(HybridError):
    """Intel's self-built tools are not on this machine."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class IntelTools:
    """Where Intel's self-built ``vpux-opt`` and ``vpux-translate`` are."""

    bin_dir: Path
    tbb_dir: Path

    @property
    def opt(self) -> Path:
        return self.bin_dir / "vpux-opt.exe"

    @property
    def translate(self) -> Path:
        return self.bin_dir / "vpux-translate.exe"

    @classmethod
    def locate(
        cls, bin_dir: Path | None = None, environ: Mapping[str, str] | None = None
    ) -> IntelTools:
        """``bin_dir``, else ``$NPU_INTEL_TOOLS_DIR``, else N0's tree; refused
        when either tool is missing there."""
        environ = os.environ if environ is None else environ
        tools = cls(
            bin_dir or Path(environ.get(TOOLS_ENV) or DEFAULT_TOOLS),
            Path(environ.get(TBB_ENV) or DEFAULT_TBB),
        )
        missing = [p.name for p in (tools.opt, tools.translate) if not p.is_file()]
        if missing:
            raise HybridUnavailableError(
                f"backend: Intel's {' and '.join(missing)} not found in "
                f"{tools.bin_dir} (build them as docs/OPTION2.md says, or set "
                f"{TOOLS_ENV})"
            )
        return tools

    def env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """The tools' environment: their DLLs first on PATH, the NPU hidden."""
        env = dict(os.environ if base is None else base)
        env["PATH"] = os.pathsep.join(
            [str(self.tbb_dir), str(self.bin_dir), env.get("PATH", "")]
        )
        env["ZE_ENABLE_ALT_DRIVERS"] = NO_DRIVER
        return env

    def record(self) -> dict[str, Any]:
        return {
            "vpux-opt.exe": sha256_file(self.opt),
            "vpux-translate.exe": sha256_file(self.translate),
        }


def backend_commands(
    tools: IntelTools, ie: Path, elf_mlir: Path, blob: Path
) -> list[list[str]]:
    """The two commands of Intel's backend: IE text to ELF dialect, ELF
    dialect to bytes."""
    return [
        [
            str(tools.opt),
            f"--platform={PLATFORM}",
            "--default-hw-mode",
            f"--lower-VPUIP-to-ELF={ELF_OPTIONS}",
            str(ie),
            "-o",
            str(elf_mlir),
        ],
        [
            str(tools.translate),
            f"--platform={PLATFORM}",
            "--export-ELF",
            str(elf_mlir),
            "-o",
            str(blob),
        ],
    ]


def display(command: Sequence[str]) -> list[str]:
    """A command as a manifest records it: tool names, file names."""
    return [Path(command[0]).name] + [
        Path(c).name if ("/" in c or "\\" in c) and not c.startswith("--") else c
        for c in command[1:]
    ]


def emit_ie(ovir: Path, ie: Path) -> None:
    """``npu-translate --ovir-to-intel-ie``: the IE dialect text."""
    completed = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(ovir),
            "--ovir-to-intel-ie",
            "-o",
            str(ie),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        ie.unlink(missing_ok=True)
        raise HybridError(
            f"emit: npu-translate --ovir-to-intel-ie failed (exit "
            f"{completed.returncode}):\n"
            + completed.stderr.decode("utf-8", errors="replace").strip()
        )


def _run(command: list[str], env: Mapping[str, str], stage: str) -> float:
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            env=dict(env),
            capture_output=True,
            check=False,
            timeout=TOOL_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise HybridError(
            f"{stage}: {Path(command[0]).name} did not finish within "
            f"{TOOL_TIMEOUT_S} s"
        ) from exc
    if completed.returncode != 0:
        tail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise HybridError(
            f"{stage}: {Path(command[0]).name} failed (exit "
            f"{completed.returncode}):\n{tail[-4000:]}"
        )
    return round((time.perf_counter() - start) * 1e3, 1)


@dataclass
class HybridBlob:
    data: bytes
    ms: list[float]
    repeat_hashes: list[str]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def deterministic(self) -> bool:
        return all(h == self.sha256 for h in self.repeat_hashes)


def compile_ie(
    tools: IntelTools, ie: Path, out_dir: Path, name: str, *, repeats: int = 0
) -> HybridBlob:
    """Intel's backend on ``ie``, ``1 + repeats`` times; the first ELF dialect
    module stays as ``NAME.hybrid.elf.mlir``."""
    env = tools.env()
    elf_mlir = out_dir / f"{name}.hybrid.elf.mlir"
    blob = out_dir / f"{name}.hybrid.elf"
    ms: list[float] = []
    hashes: list[str] = []
    data = b""
    for attempt in range(1 + repeats):
        opt, export = backend_commands(tools, ie, elf_mlir, blob)
        blob.unlink(missing_ok=True)
        elapsed = _run(opt, env, "backend") + _run(export, env, "export")
        ms.append(round(elapsed, 1))
        produced = blob.read_bytes()
        if attempt == 0:
            data = produced
        else:
            hashes.append(hashlib.sha256(produced).hexdigest())
    blob.unlink(missing_ok=True)
    return HybridBlob(data, ms, hashes)
