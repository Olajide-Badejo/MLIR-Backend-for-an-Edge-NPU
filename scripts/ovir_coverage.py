#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The mechanical lit coverage check of the ovir dialect, the npu to ovir
lowering and the OpenVINO IR serializer (P4 gate, Section 18).

It is dialect_coverage.py's check (P2) applied to the three P4 layers, with
that script's helpers reused, and it fails when anything has no test:

- **ovir ops.** Every op in OVIROps.td needs a CHECK naming it in its custom
  form in a file under test/Dialect/OVIR whose RUN lines round trip through
  npu-opt, a GENERIC line naming it in its generic form, an expected-error
  naming it in a --verify-diagnostics file, and a CHECK of its layer
  (``type="<Type>" version="opset<N>"``) under test/Target/OpenVINOIR.
- **OpenVINO and Serves lines.** Each op's description has an
  ``OpenVINO: <Type>-<version>.`` line that must agree with the op's
  TableGen class arguments (which the serializer writes), and a
  ``Serves:`` line naming npu ops that exist. Every npu op must be served
  by some ovir op, so no npu op is left without a lowering target.
- **Rules.** Every diagnostic in OVIROps.cpp, NPUToOVIR.cpp, OVIRToIR.cpp
  OVIRToIE.cpp (the N2 emitter) and OVIRToNative.cpp (the N3 native
  emitter) is ``emitOpError() << "<literal>" ...`` with a distinct first
  literal, which must appear in an expected-error under test/Dialect/OVIR,
  test/Conversion/NPUToOVIR, test/Target/OpenVINOIR, test/Target/IntelIE
  and test/Target/NPUNative respectively.
- **Lowering.** Every npu op appears in a file under
  test/Conversion/NPUToOVIR whose RUN lines lower it and check the result
  with FileCheck.
- **Type constraints.** Every distinct constraint summary in
  docs/OVIR_REFERENCE.md must appear in an expected-error under
  test/Dialect/OVIR, and so must one dynamic shape and one encoded tensor.

    python scripts/ovir_coverage.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dialect_coverage import (  # noqa: E402
    SUMMARY_PREFIX,
    SUMMARY_RE,
    Gaps,
    TestFile,
    expected_errors,
    load_tests,
    next_code_line,
    verifier_rules,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OVIR_IR = Path("include/NPU/Dialect/OVIR/IR")
NPU_IR = Path("include/NPU/Dialect/NPU/IR")

# def OVIR_AddOp : OVIR_BinaryOp<"Add"> {, with the header possibly wrapped.
OVIR_DEF_RE = re.compile(
    r"^def\s+(?P<record>OVIR_\w+)\s*:\s*(?P<base>OVIR_\w+)\s*<(?P<args>[^>]*)>",
    re.MULTILINE,
)
NPU_DEF_RE = re.compile(
    r"^def\s+NPU_\w+\s*:\s*NPU_\w+<\s*\"(?P<mnemonic>\w+)\"", re.MULTILINE
)
OPENVINO_RE = re.compile(
    r"^\s*OpenVINO:\s*(?P<type>\w+)-(?P<version>\d+)\.\s*$", re.MULTILINE
)
SERVES_RE = re.compile(r"^\s*Serves:\s*(?P<names>[^\n]+?)\.\s*$", re.MULTILINE)

# The rules of each source file, and where their tests live.
RULE_SOURCES = (
    (Path("lib/Dialect/OVIR/IR/OVIROps.cpp"), Path("test/Dialect/OVIR")),
    (Path("lib/Conversion/NPUToOVIR/NPUToOVIR.cpp"), Path("test/Conversion/NPUToOVIR")),
    (Path("lib/Target/OpenVINOIR/OVIRToIR.cpp"), Path("test/Target/OpenVINOIR")),
    (Path("lib/Target/IntelIE/OVIRToIE.cpp"), Path("test/Target/IntelIE")),
    (Path("lib/Target/NPUNative/OVIRToNative.cpp"), Path("test/Target/NPUNative")),
)


def class_arguments(base: str, args: str) -> tuple[str, str, int] | None:
    """(mnemonic, OpenVINO type, version) from an op's TableGen header."""
    strings = re.findall(r"\"(\w+)\"", args)
    numbers = [int(n) for n in re.findall(r"(?<![\w\"])(\d+)(?![\w\"])", args)]
    if base == "OVIR_Op" and len(strings) >= 2 and numbers:
        return strings[0], strings[1], numbers[0]
    if base == "OVIR_BinaryOp" and strings:
        return strings[0], strings[0], 1
    if base == "OVIR_UnaryOp" and strings and numbers:
        return strings[0], strings[0], numbers[0]
    return None


def check(root: Path, show: bool) -> Gaps:
    gaps = Gaps()
    ops_td = (root / OVIR_IR / "OVIROps.td").read_text(encoding="utf-8")
    npu_td = (root / NPU_IR / "NPUOps.td").read_text(encoding="utf-8")
    reference = (root / "docs/OVIR_REFERENCE.md").read_text(encoding="utf-8")
    dialect_tests = load_tests(root / "test/Dialect/OVIR")
    lowering_tests = load_tests(root / "test/Conversion/NPUToOVIR")
    target_tests = load_tests(root / "test/Target/OpenVINOIR")
    dialect_expectations = expected_errors(dialect_tests)

    def rel(test: TestFile) -> str:
        return test.path.relative_to(root).as_posix()

    table: list[tuple[str, str]] = []
    npu_ops = {f"npu.{m.group('mnemonic')}" for m in NPU_DEF_RE.finditer(npu_td)}
    if not npu_ops:
        gaps.errors.append("no op definitions found in NPUOps.td.")
    served: set[str] = set()

    # ---- ovir ops. ---------------------------------------------------------
    definitions = list(OVIR_DEF_RE.finditer(ops_td))
    if not definitions:
        gaps.errors.append("no op definitions found in OVIROps.td.")
    for index, match in enumerate(definitions):
        arguments = class_arguments(match.group("base"), match.group("args"))
        if arguments is None:
            gaps.errors.append(
                f"{match.group('record')}: cannot read the mnemonic, OpenVINO "
                f"type and version from {match.group('base')}<...>; this "
                "check knows OVIR_Op, OVIR_BinaryOp and OVIR_UnaryOp."
            )
            continue
        mnemonic, ov_type, version = arguments
        name = f"ovir.{mnemonic}"
        end = (
            definitions[index + 1].start()
            if index + 1 < len(definitions)
            else len(ops_td)
        )
        body = ops_td[match.end() : end]

        line = OPENVINO_RE.search(body)
        if not line:
            gaps.errors.append(f"{name} has no 'OpenVINO: <Type>-<version>.' line.")
        elif (line.group("type"), int(line.group("version"))) != (ov_type, version):
            gaps.errors.append(
                f"{name}'s description says OpenVINO "
                f"{line.group('type')}-{line.group('version')}, but its class "
                f"arguments, which the serializer writes, say {ov_type}-{version}."
            )
        serves = SERVES_RE.search(body)
        if not serves:
            gaps.errors.append(f"{name} has no 'Serves:' line.")
        else:
            for npu in (n.strip() for n in serves.group("names").split(",")):
                if npu not in npu_ops:
                    gaps.errors.append(
                        f"{name}'s Serves line names {npu}, which is not an op "
                        "of the npu dialect."
                    )
                served.add(npu)

        custom = re.compile(rf"(?<![\"\w.]){re.escape(name)}\b")
        generic = f'"{name}"'
        diagnostic = f"'{name}' op"
        layer = f'type="{ov_type}" version="opset{version}"'
        round_trip = [
            rel(t)
            for t in dialect_tests
            if t.has_run("| npu-opt |")
            and any(
                re.match(r"\s*//\s*CHECK(-\w+)?:", text) and custom.search(text)
                for text in t.lines
            )
        ]
        generic_form = [
            rel(t)
            for t in dialect_tests
            if t.has_run("--mlir-print-op-generic")
            and any(
                re.match(r"\s*//\s*GENERIC(-\w+)?:", text) and generic in text
                for text in t.lines
            )
        ]
        invalid = sorted(
            {rel(t) for t, _, text in dialect_expectations if diagnostic in text}
        )
        serialized = [
            rel(t)
            for t in target_tests
            if t.has_run("--ovir-to-ir")
            and any(
                re.match(r"\s*//\s*CHECK(-\w+)?:", text) and layer in text
                for text in t.lines
            )
        ]
        for kind, where in (
            ("custom form round trip", round_trip),
            ("generic form", generic_form),
            ("verify-diagnostics", invalid),
            ("serialized layer", serialized),
        ):
            if where:
                table.append((f"{name}: {kind}", where[0]))
            else:
                gaps.errors.append(f"{name} has no lit test of its {kind}.")

    # ---- npu ops: served and lowered. --------------------------------------
    for npu in sorted(npu_ops):
        if npu not in served:
            gaps.errors.append(
                f"{npu} is in no ovir op's Serves line, so nothing says what it lowers to."
            )
        use = re.compile(rf"(?<![\"\w.]){re.escape(npu)}\b")
        lowered = [
            rel(t)
            for t in lowering_tests
            if (t.has_run("--npu-o0") or t.has_run("--convert-npu-to-ovir"))
            and t.has_run("FileCheck")
            and any(
                not text.lstrip().startswith("//") and use.search(text)
                for text in t.lines
            )
        ]
        if lowered:
            table.append((f"{npu}: lowering", lowered[0]))
        else:
            gaps.errors.append(f"{npu} has no lit test of its lowering to ovir.")

    # ---- Rules. ------------------------------------------------------------
    for source, tests_dir in RULE_SOURCES:
        expectations = expected_errors(load_tests(root / tests_dir))
        for rule in verifier_rules(root / source, gaps):
            where = [rel(t) for t, _, text in expectations if rule in text]
            label = rule if len(rule) <= 64 else rule[:61] + "..."
            if where:
                table.append((f"{source.stem}: {label}", where[0]))
            else:
                gaps.errors.append(
                    f"no expected-error under {tests_dir.as_posix()} exercises "
                    f"the {source.name} rule {rule!r}."
                )

    # ---- Type constraints. -------------------------------------------------
    for summary in sorted(set(SUMMARY_RE.findall(reference))):
        where = [rel(t) for t, _, text in dialect_expectations if summary in text]
        if where:
            table.append((f"type: {summary[len(SUMMARY_PREFIX) :]}", where[0]))
        else:
            gaps.errors.append(f"no expected-error shows the constraint {summary!r}.")
    predicates = {
        "type: a dynamic shape is refused": re.compile(r"tensor<[^>]*\?"),
        "type: an encoding is refused": re.compile(r"tensor<[^>]*,"),
    }
    for label, pattern in predicates.items():
        where = [
            rel(t)
            for t, index, text in dialect_expectations
            if "must be static shape tensor without encoding" in text
            and pattern.search(next_code_line(t, index))
        ]
        if where:
            table.append((label, where[0]))
        else:
            gaps.errors.append(f"no expected-error shows that {label[6:]}.")

    if show:
        width = max(len(label) for label, _ in table)
        for label, location in table:
            print(f"  {label:<{width}}  {location}")
        print()
    return gaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--quiet", action="store_true", help="omit the table")
    args = parser.parse_args(argv)
    print("ovir-coverage")
    print()
    gaps = check(args.root, not args.quiet)
    for error in gaps.errors:
        print(f"  error: {error}")
    print("ovir-coverage: FAIL" if gaps.errors else "ovir-coverage: pass")
    return 1 if gaps.errors else 0


if __name__ == "__main__":
    sys.exit(main())
