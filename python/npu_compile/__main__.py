# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The npu-compile command line.

    python -m npu_compile MODEL.onnx --out-dir DIR [--name NAME]
        [--mode offline|device|both] [--compiler-type PLUGIN|DRIVER]
        [--repeats N]

Writes NAME.npu.mlir, NAME.ovir.mlir, NAME.xml, NAME.bin, NAME.blob and
NAME.manifest.json into DIR and prints the manifest's summary.

Exit status: 0 compiled; 1 a stage failed (the message names it); 3 the
OpenVINO install has no NPU compiler that loads here (D-0075).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import pins
from .pipeline import CompileError, CompilerUnavailableError, compile_onnx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="npu-compile", description=__doc__.splitlines()[0]
    )
    parser.add_argument("model", type=Path, help="the ONNX model")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", help="the file stem (default: the model's)")
    parser.add_argument(
        "--mode", choices=("offline", "device", "both"), default="offline"
    )
    parser.add_argument(
        "--compiler-type",
        choices=("PLUGIN", "DRIVER"),
        default=pins.COMPILER_TYPE,
        help="NPU_COMPILER_TYPE; PLUGIN is the pin (ADR 0034), DRIVER is for comparison",
    )
    parser.add_argument(
        "--repeats", type=int, default=2, help="warm compiles after the first"
    )
    args = parser.parse_args(argv)
    try:
        manifest = compile_onnx(
            args.model,
            args.out_dir,
            name=args.name,
            mode=args.mode,
            compiler_type=args.compiler_type,
            repeats=args.repeats,
        )
    except CompilerUnavailableError as exc:
        print(f"npu-compile: {exc}", file=sys.stderr)
        return 3
    except CompileError as exc:
        print(f"npu-compile: {exc}", file=sys.stderr)
        return 1
    for mode, record in manifest["compiles"].items():
        print(
            f"{manifest['name']}: {mode} blob {record['blob_bytes']} bytes "
            f"sha256 {record['blob_sha256'][:16]} cold {record['cold_ms']} ms "
            f"warm {record['warm_ms']} ms deterministic {record['deterministic']}"
        )
    if manifest["offline_equals_device"] is not None:
        print(
            f"{manifest['name']}: offline blob equals device blob: {manifest['offline_equals_device']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
