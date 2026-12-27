# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The npu-compile command line.

    python -m npu_compile MODEL.onnx --out-dir DIR [--name NAME]
        [--mode offline|device|both] [--compiler-type PLUGIN|DRIVER]
        [--repeats N] [--level O0|O1|O2]
        [--quantize CALIBRATION.json --quantize-config CONFIG [--keep-float A,B]]
        [--no-fold-hard-sigmoid]
        [--backend openvino|hybrid|native [--intel-tools DIR] [--tiles 1|2|3]]

Writes NAME.npu.mlir, NAME.ovir.mlir, NAME.xml, NAME.bin, NAME.blob and
NAME.manifest.json into DIR and prints the manifest's summary.

``--level`` is the optimization level of spec Section 13: ``O0`` (the
default) lowers; ``O1`` adds the hygiene of ADR 0056; ``O2`` (ADR 0059)
adds the hard sigmoid fold (ADR 0058; ``--no-fold-hard-sigmoid`` turns it
off) and, with ``--quantize``, the INT8 pass (ADR 0049) with the ops named
by ``--keep-float`` kept float (ADR 0057). ``--quantize`` at ``O0`` is P7's
route: the INT8 pass, then the -O0 lowering.

``--backend hybrid`` (N2, ADR 0065) replaces OpenVINO's compile with this
project's IE dialect text (``NAME.ie.mlir``) and Intel's self-built backend
(``vpux-opt`` and ``vpux-translate`` from ``--intel-tools``, by default N0's
build); offline only, and no OpenVINO device query is made.
``--backend native`` (N3, ADR 0066) writes the blob with this project's own
emitter (``npu-translate --ovir-to-native``): one FP16 convolution, with an
optional bias, on one tile of the 5010, at ``-O0`` and offline only; any
other model is refused by name. It also writes ``NAME.native.trace.tsv``,
every value the emitter set with the rule it follows. With ``--tiles``
(N4, ADR 0067) or a model that is more than one convolution, it writes
with the program writer: a chain of FP16 convolutions with bias, channel
scale and ReLU, an optional residual add, FP32 at the boundary, split over
height on 1 to 3 tiles. The default, ``openvino``, is the path of every
release.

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
    parser.add_argument(
        "--backend",
        choices=("openvino", "hybrid", "native"),
        default="openvino",
        help="openvino (the default), hybrid: IE text through Intel's "
        "self-built backend (N2), or native: this project's own emitter "
        "(N3, N4)",
    )
    parser.add_argument(
        "--tiles",
        type=int,
        choices=(1, 2, 3),
        help="with --backend native: the tiles to split over (default 1)",
    )
    parser.add_argument(
        "--intel-tools",
        type=Path,
        metavar="DIR",
        help="with --backend hybrid: the directory of vpux-opt and vpux-translate",
    )
    args = parser.parse_args(argv)
    if args.intel_tools is not None and args.backend != "hybrid":
        parser.error("--intel-tools goes with --backend hybrid")
    if args.backend == "hybrid" and args.mode != "offline":
        parser.error("--backend hybrid compiles offline only")
    if args.tiles is not None and args.backend != "native":
        parser.error("--tiles goes with --backend native")
    if args.backend == "native" and args.mode != "offline":
        parser.error("--backend native compiles offline only")
    if args.backend == "native" and (args.level != "O0" or args.quantize):
        parser.error("--backend native writes FP16 at -O0 only")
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
            backend=args.backend,
            intel_tools=args.intel_tools,
            tiles=args.tiles,
        )
    except CompilerUnavailableError as exc:
        print(f"npu-compile: {exc}", file=sys.stderr)
        return 3
    except CompileError as exc:
        print(f"npu-compile: {exc}", file=sys.stderr)
        return 1
    if args.backend == "native":
        record = manifest["compiles"]["native"]
        print(
            f"{manifest['name']}: native blob on {manifest['native']['tiles']} "
            f"tile(s) {record['blob_bytes']} bytes "
            f"sha256 {record['blob_sha256'][:16]} emit {record['ms']} ms "
            f"deterministic {record['deterministic']}"
        )
        return 0
    if args.backend == "hybrid":
        record = manifest["compiles"]["hybrid"]
        print(
            f"{manifest['name']}: hybrid blob {record['blob_bytes']} bytes "
            f"sha256 {record['blob_sha256'][:16]} backend {record['ms']} ms "
            f"deterministic {record['deterministic']}"
        )
        return 0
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
