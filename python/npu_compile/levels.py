# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""What each suite member runs at each optimization level (spec Section 13).

- ``O0``: the lowering (ADR 0033).
- ``O1``: the hygiene of ADR 0056, then the lowering.
- ``O2`` (ADR 0059): the hard sigmoid fold (ADR 0058), then INT8
  quantization at the member's P7 headline configuration
  (``experiments/p7/headline.json``, ADR 0052) with its committed
  calibration file and the mixed precision policy
  (``experiments/p8/mixed_precision/policy.json``, ADR 0057), then -O1. A
  member with no calibration file (the float microbenchmarks, ViT-Tiny,
  and the four quantized microbenchmarks, whose ONNX is already QDQ) is
  not quantized at -O2; ADR 0059 says why.

The compiler type of a member is its P7 headline's (DRIVER for
``mobilenet_v3_small`` and ``efficientnet_b0``, ADR 0054, PLUGIN for every
other member) at every level and in every ablation variant, so that an
ablation holds the compiler, its type, the driver and OpenVINO fixed
(law 4).

A leave one out variant is ``O2`` with one piece off: ``quantize``,
``mixed_precision`` or ``fold_hard_sigmoid``. Its name is
``O2-no-<piece>``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final

from . import pins
from .pipeline import CompileError, Optimization, Quantization

REPO: Final[Path] = Path(__file__).resolve().parents[2]
HEADLINE: Final[Path] = REPO / "experiments" / "p7" / "headline.json"
CALIBRATION: Final[Path] = REPO / "experiments" / "p7" / "calibration"
POLICY: Final[Path] = REPO / "experiments" / "p8" / "mixed_precision" / "policy.json"

#: The pieces of -O2 that a leave one out ablation switches off, one at a time.
O2_PIECES: Final[tuple[str, ...]] = ("quantize", "mixed_precision", "fold_hard_sigmoid")


def _json(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def headline() -> dict[str, str]:
    """Member to headline configuration (ADR 0052)."""
    return dict(_json(HEADLINE)["headline"])


def compiler_type(member: str) -> str:
    """The member's compiler type at every level (ADR 0054)."""
    types: dict[str, str] = _json(HEADLINE)["compiler_type"]
    return types.get(member, pins.COMPILER_TYPE)


def keep_float(member: str, policy: Path = POLICY) -> tuple[str, ...]:
    """The ops the mixed precision policy keeps float for ``member``; none
    when the policy file does not exist yet or does not name the member."""
    if not policy.is_file():
        return ()
    members: dict[str, Any] = _json(policy)["members"]
    return tuple(members.get(member, {}).get("keep_float", ()))


def variant(level: str, without: Iterable[str] = ()) -> str:
    """The name of a level or a leave one out variant: ``O2-no-quantize``."""
    off = sorted(set(without))
    unknown = [p for p in off if p not in O2_PIECES]
    if unknown:
        raise CompileError(f"no -O2 piece named {unknown}; the pieces are {O2_PIECES}")
    if off and level != "O2":
        raise CompileError("only -O2 has pieces to leave out")
    return level + "".join(f"-no-{p.replace('_', '-')}" for p in off)


def parse_variant(name: str) -> tuple[str, frozenset[str]]:
    """The inverse of `variant`."""
    level, *rest = name.split("-no-")
    pieces = frozenset(p.replace("-", "_") for p in rest)
    if variant(level, pieces) != name:
        raise CompileError(f"{name!r} is not a level or a leave one out variant")
    return level, pieces


def optimization(
    member: str, level: str, without: Iterable[str] = (), policy: Path = POLICY
) -> Optimization:
    """The ``Optimization`` of ``member`` at ``level`` with the pieces in
    ``without`` switched off."""
    off = frozenset(without)
    variant(level, off)
    if level != "O2":
        return Optimization(level)
    config = headline().get(member)
    calibration = CALIBRATION / f"{member}.json"
    quantization = None
    if "quantize" not in off and config and calibration.is_file():
        kept = () if "mixed_precision" in off else keep_float(member, policy)
        quantization = Quantization(calibration, config, True, kept)
    return Optimization(
        "O2", quantization, fold_hard_sigmoid="fold_hard_sigmoid" not in off
    )


def precision(member: str, optimization: Optimization, imported_text: str) -> str:
    """The cell's precision: ``int8-<config>`` (``-mp`` with a mixed precision
    policy) for a member -O2 quantizes, else what the imported member is."""
    q = optimization.quantization
    if q is not None:
        return f"int8-{q.config}" + ("-mp" if q.keep_float else "")
    return "int8-qdq" if "npu.quantize" in imported_text else "fp16"
