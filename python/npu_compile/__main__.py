# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The npu-compile command line.

    python -m npu_compile MODEL.onnx --out-dir DIR [--name NAME]
        [--mode offline|device|both] [--compiler-type PLUGIN|DRIVER]
        [--repeats N] [--level O0|O1|O2]
        [--quantize CALIBRATION.json --quantize-config CONFIG [--keep-float A,B]]
        [--no-fold-hard-sigmoid]

Writes NAME.npu.mlir, NAME.ovir.mlir, NAME.xml, NAME.bin, NAME.blob and
NAME.manifest.json into DIR and prints the manifest's summary.

``--level`` is the optimization level of spec Section 13: ``O0`` (the
default) lowers; ``O1`` adds the hygiene of ADR 0056; ``O2`` (ADR 0059)
adds the hard sigmoid fold (ADR 0058; ``--no-fold-hard-sigmoid`` turns it
off) and, with ``--quantize``, the INT8 pass (ADR 0049) with the ops named
by ``--keep-float`` kept float (ADR 0057). ``--quantize`` at ``O0`` is P7's
route: the INT8 pass, then the -O0 lowering.

Exit status: 0 compiled; 1 a stage failed (the message names it); 3 the
OpenVINO install has no NPU compiler that loads here (D-0075).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import pins
from .pipeline import (
    LEVELS,
    CompileError,
    CompilerUnavailableError,
    Optimization,
    Quantization,
    compile_onnx,
)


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
    parser.add_argument(
        "--quantize",
        type=Path,
        metavar="CALIBRATION",
        help="quantize to INT8 with this calibration statistics file (ADR 0049)",
    )
    parser.add_argument(
        "--quantize-config",
        metavar="CONFIG",
        help="the configuration to apply, <method>-<symmetry> (with --quantize)",
    )
    parser.add_argument("--level", choices=LEVELS, default="O0")
    parser.add_argument(
        "--keep-float",
        default="",
        metavar="A,B",
        help="ops kept float by the mixed precision policy (with --quantize)",
    )
    parser.add_argument(
        "--no-fold-hard-sigmoid",
        action="store_true",
        help="at O2, leave hard sigmoids alone (a leave one out ablation)",
    )
    args = parser.parse_args(argv)
    if (args.quantize is None) != (args.quantize_config is None):
        parser.error("--quantize and --quantize-config go together")
    keep = tuple(n for n in args.keep_float.split(",") if n)
    if keep and args.quantize is None:
        parser.error("--keep-float needs --quantize")
    if args.level == "O1" and args.quantize:
        parser.error("-O1 is hygiene only: --quantize needs O0 or O2")
    quantization = (
        Quantization(args.quantize, args.quantize_config, keep_float=keep)
        if args.quantize
        else None
    )
    try:
        optimization = Optimization(
            args.level,
            quantization,
            fold_hard_sigmoid=args.level == "O2" and not args.no_fold_hard_sigmoid,
        )
        manifest = compile_onnx(
            args.model,
            args.out_dir,
            name=args.name,
            mode=args.mode,
            compiler_type=args.compiler_type,
            repeats=args.repeats,
            optimization=optimization,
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
