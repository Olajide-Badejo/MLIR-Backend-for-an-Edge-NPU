# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The round trip through `npu-opt`: nothing leaves the importer unverified.

`npu-opt` has the `npu` dialect registered, so parsing a module runs every
operation's ODS constraints and hand written verifier (ADR 0022). The importer
returns what `npu-opt` printed, never what it wrote itself (ADR 0028).

Two invocations, both load bearing:

1. the default printer with debug information, the readable custom form with
   every `NameLoc`, which is the imported module;
2. the generic printer with every elements attribute in hexadecimal, which is
   the only form where an operation's properties `<{...}>` and its discardable
   attributes `{...}` are distinguishable, and which the reference
   interpreter reads (`mlir_reader.py`).

Ported from v2's `builder.py` at e1a94d3 (ADR 0027): `find_tool`, the
two-invocation round trip and `_reject_discardable_attributes`. The MLIR
context and the bindings are not ported, because nothing is built through them.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .diagnostics import VerificationError

REPO_ROOT = Path(__file__).resolve().parents[2]

# An npu operation in generic form, up to the end of its operand list. What
# follows is an optional properties dictionary, then an optional discardable
# one, then the type signature. Anchoring on the operand list keeps this a
# scanner over a known printer's output rather than a parser for MLIR.
_GENERIC_NPU_OP = re.compile(r'"(npu\.[a-z_0-9]+)"\([^)]*\)\s*')
_NPU_OP_NAME = re.compile(r'^\s*%\S+ = "(npu\.[a-z_0-9]+)"\(', re.MULTILINE)
_STRING_LITERAL = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')


def find_tool(name: str) -> Path:
    """Locate one of this project's built tools, or say where it was sought.

    In order: an environment variable named after the tool (`NPU_OPT` for
    `npu-opt`), then `NPU_TOOLS_DIR` (the variable the pytest suite and CI
    already use), then this repository's `build/bin`, then `PATH`. There is
    no branch that returns nothing: a caller that got unverified IR because a
    binary was missing would have no way to tell.
    """
    exe = name + (".exe" if sys.platform == "win32" else "")
    variable = name.upper().replace("-", "_")
    override = os.environ.get(variable)
    if override:
        candidate = Path(override)
        if candidate.is_file():
            return candidate
        raise VerificationError(
            f"{variable} is set to {override!r}, which is not a file. Unset it "
            f"or point it at a built {name}."
        )
    searched: list[Path] = []
    tools_dir = os.environ.get("NPU_TOOLS_DIR")
    if tools_dir:
        searched.append(Path(tools_dir) / exe)
    searched.append(REPO_ROOT / "build" / "bin" / exe)
    for candidate in searched:
        if candidate.is_file():
            return candidate
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)
    places = ", ".join(str(path) for path in searched)
    raise VerificationError(
        f"{name} was not found, and the importer cannot verify without it. "
        f"Looked at ${variable}, {places} and PATH. Build it with "
        f"`cmake --build build --target {name}`."
    )


def _run_npu_opt(module_text: str, extra_args: Sequence[str]) -> str:
    completed = subprocess.run(
        [str(find_tool("npu-opt")), "-", *extra_args],
        input=module_text.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise VerificationError(
            "npu-opt rejected the module the importer built. This is a defect "
            "in the frontend rather than in the model: either a converter "
            "emitted the wrong operation, or the shape ONNX inferred disagrees "
            "with the shape the dialect computes for itself.\n\nnpu-opt said:\n"
            + completed.stderr.decode("utf-8", errors="replace").strip()
        )
    return completed.stdout.decode("utf-8").replace("\r\n", "\n")


def reject_discardable_attributes(generic_text: str) -> None:
    """Refuse any `npu` operation that carries a discardable attribute.

    The parser moves an inherent attribute written in the plain dictionary
    into the operation's properties, and keeps an attribute whose name matches
    no inherent one as discardable. So `strydes` for `strides` would parse,
    print and verify, with the real `strides` absent or defaulted and the typo
    riding along unread. The generic printer writes properties as `<{...}>`
    and discardables as a plain `{...}` after them, and no operation this
    package emits has a legitimate discardable attribute, so any is an error.
    """
    for line in generic_text.splitlines():
        # String literals (the weights, the locations) can hold no brace that
        # matters and can be megabytes long, so they are emptied first; the
        # printer escapes a quote inside a literal, so the pattern is exact.
        line = _STRING_LITERAL.sub('""', line)
        match = _GENERIC_NPU_OP.search(line)
        if match is None:
            continue
        mnemonic = match.group(1)
        rest = line[match.end() :]
        if rest.startswith("<{"):
            depth = 0
            for index, character in enumerate(rest):
                if character == "{":
                    depth += 1
                elif character == "}":
                    depth -= 1
                    if depth == 0:
                        rest = rest[index + 1 :].lstrip(">").lstrip()
                        break
        if not rest.startswith("{"):
            continue
        leftover = rest[: rest.find("}") + 1]
        raise VerificationError(
            f"{mnemonic} carries the discardable attributes {leftover}. An "
            "attribute whose name matches no inherent one is kept rather than "
            "rejected, so the operation verifies without the attribute the "
            "importer meant to set. Check the spelling against NPUOps.td."
        )


@dataclass(frozen=True)
class VerifiedModule:
    """A module `npu-opt` parsed and verified, in the two forms it printed."""

    text: str
    """The custom form with debug information: the imported module."""

    generic: str
    """The generic form, every elements attribute in hexadecimal."""

    def op_counts(self) -> dict[str, int]:
        """How many of each `npu` operation the module holds."""
        counts = Counter(
            match.group(1) for match in _NPU_OP_NAME.finditer(self.generic)
        )
        return dict(sorted(counts.items()))


def verify(module_text: str) -> VerifiedModule:
    """Round trip a module through `npu-opt` and return both printed forms."""
    generic = _run_npu_opt(
        module_text,
        [
            "--mlir-print-op-generic",
            "--mlir-print-debuginfo",
            # Zero: every non splat elements attribute prints as raw bytes,
            # which the reference interpreter reads exactly and quickly.
            "--mlir-print-elementsattrs-with-hex-if-larger=0",
        ],
    )
    reject_discardable_attributes(generic)
    text = _run_npu_opt(module_text, ["--mlir-print-debuginfo"])
    return VerifiedModule(text=text, generic=generic)
