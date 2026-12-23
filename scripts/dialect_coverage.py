#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The mechanical lit coverage check of the npu dialect (P2 gate, Section 18).

It lists every op and every verifier rule with the lit file that exercises
it, and fails when any has none. "Exercises" is decided from the files, not
from a hand kept table:

- **Ops.** Every op in NPUOps.td needs a CHECK line naming it in its custom
  form in a file whose RUN lines round trip through npu-opt, a GENERIC line
  naming it in its generic form, and an expected-error naming it in a
  --verify-diagnostics file.
- **Verifier rules.** Every diagnostic in NPUOps.cpp is written
  ``emitOpError() << "<literal>" ...`` with a first literal no other
  diagnostic shares (adjacent literals are joined, as C++ joins them). That
  literal must appear in some expected-error. Any other way of emitting a
  diagnostic in that file is refused, because a rule this script cannot see
  is a rule nobody has to test.
- **Type constraints.** Every distinct constraint summary in the generated
  reference ("static shape tensor without encoding of ...") must appear in an
  expected-error, and so must one dynamic shape and one encoded tensor, the
  two predicates every summary shares.
- **Census.** The ONNX op types the ``Census:`` lines name, plus the
  dialect's ``Census, no op:`` line, must equal the op types of the census
  summary in experiments/p2/op_census.json, in both directions; the token
  ``initializer`` (a graph initializer, not an op type) is the one exception.

    python scripts/dialect_coverage.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IR = Path("include/NPU/Dialect/NPU/IR")

OP_DEF_RE = re.compile(
    r"^def\s+(?P<record>NPU_\w+)\s*:\s*NPU_\w+<\s*\"(?P<mnemonic>\w+)\"",
    re.MULTILINE,
)
CENSUS_RE = re.compile(r"^\s*Census:\s*(?P<names>[^.\n]+)\.\s*$", re.MULTILINE)
NO_OP_RE = re.compile(r"^\s*Census, no op:\s*(?P<names>[^.\n]+)\.\s*$", re.MULTILINE)
EXPECTED_RE = re.compile(r"expected-(?:error|warning|remark)[^{]*\{\{(?P<text>.*)\}\}")
STRING_RE = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
DIAG_CALL_RE = re.compile(r"\b(emitOpError|emitError|emitWarning|emitRemark)\s*\(")
SUMMARY_PREFIX = "static shape tensor without encoding of "
SUMMARY_RE = re.compile(re.escape(SUMMARY_PREFIX) + r"[^|\n]*? values")
CENSUS_NOT_AN_OP = "initializer"


@dataclass
class Gaps:
    errors: list[str] = field(default_factory=list)


@dataclass
class TestFile:
    path: Path
    run_lines: list[str]
    lines: list[str]

    def has_run(self, fragment: str) -> bool:
        return any(fragment in line for line in self.run_lines)


def strip_comments(source: str) -> str:
    """C++ source without // and /* */ comments, string literals kept."""
    out: list[str] = []
    index, length = 0, len(source)
    while index < length:
        char = source[index]
        if char == '"':
            match = STRING_RE.match(source, index)
            end = match.end() if match else index + 1
            out.append(source[index:end])
            index = end
        elif source.startswith("//", index):
            newline = source.find("\n", index)
            index = length if newline < 0 else newline
        elif source.startswith("/*", index):
            close = source.find("*/", index + 2)
            out.append("\n" * source.count("\n", index, close))
            index = length if close < 0 else close + 2
        elif char == "'" and source.startswith("'\"'", index):
            out.append("'\"'")
            index += 3
        else:
            out.append(char)
            index += 1
    return "".join(out)


def unescape(literal: str) -> str:
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), literal)


def verifier_rules(ops_cpp: Path, gaps: Gaps) -> list[str]:
    """The first literal of every diagnostic in NPUOps.cpp."""
    source = strip_comments(ops_cpp.read_text(encoding="utf-8"))
    rules: list[str] = []
    for call in DIAG_CALL_RE.finditer(source):
        line = source.count("\n", 0, call.start()) + 1
        name = call.group(1)
        rest = source[call.end() :]
        form = re.match(r"\)\s*<<\s*", rest)
        if name != "emitOpError" or not form or not rest[form.end() :].startswith('"'):
            gaps.errors.append(
                f"{ops_cpp.name}:{line}: a diagnostic not written as "
                f'emitOpError() << "<literal>" .... This check can only see '
                "rules in that form; rewrite it so its coverage is checked."
            )
            continue
        position = form.end()
        parts: list[str] = []
        while True:
            literal = STRING_RE.match(rest, position)
            if not literal:
                break
            parts.append(unescape(literal.group(1)))
            position = literal.end()
            gap = re.match(r"\s*", rest[position:])
            position += gap.end() if gap else 0
        rules.append("".join(parts))
    seen: set[str] = set()
    for rule in rules:
        if rule in seen:
            gaps.errors.append(
                f"two diagnostics in {ops_cpp.name} start with the literal "
                f"{rule!r}; make each first literal distinctive, or a test of "
                "one would count for both."
            )
        seen.add(rule)
    return rules


def load_tests(tests_dir: Path) -> list[TestFile]:
    files: list[TestFile] = []
    for path in sorted(tests_dir.rglob("*.mlir")):
        lines = path.read_text(encoding="utf-8").splitlines()
        runs = [line for line in lines if re.match(r"\s*//\s*RUN:", line)]
        files.append(TestFile(path, runs, lines))
    return files


def expected_errors(tests: list[TestFile]) -> list[tuple[TestFile, int, str]]:
    """(file, line index, expected text) for every expectation."""
    found: list[tuple[TestFile, int, str]] = []
    for test in tests:
        if not test.has_run("--verify-diagnostics"):
            continue
        for index, line in enumerate(test.lines):
            match = EXPECTED_RE.search(line)
            if match:
                found.append((test, index, match.group("text")))
    return found


def next_code_line(test: TestFile, index: int) -> str:
    for line in test.lines[index + 1 :]:
        if line.strip() and not line.strip().startswith("//"):
            return line
    return ""


def check(root: Path, census_path: Path, show: bool) -> Gaps:
    gaps = Gaps()
    ops_td = (root / IR / "NPUOps.td").read_text(encoding="utf-8")
    dialect_td = (root / IR / "NPUDialect.td").read_text(encoding="utf-8")
    ops_cpp = root / "lib/Dialect/NPU/IR/NPUOps.cpp"
    reference = (root / "docs/DIALECT_REFERENCE.md").read_text(encoding="utf-8")
    tests = load_tests(root / "test/Dialect/NPU")
    expectations = expected_errors(tests)

    def rel(test: TestFile) -> str:
        return test.path.relative_to(root).as_posix()

    table: list[tuple[str, str]] = []

    # ---- Ops. --------------------------------------------------------------
    definitions = list(OP_DEF_RE.finditer(ops_td))
    if not definitions:
        gaps.errors.append("no op definitions found in NPUOps.td.")
    census_names: dict[str, str] = {}
    for index, match in enumerate(definitions):
        name = f"npu.{match.group('mnemonic')}"
        end = (
            definitions[index + 1].start()
            if index + 1 < len(definitions)
            else len(ops_td)
        )
        census = CENSUS_RE.search(ops_td[match.end() : end])
        if not census:
            gaps.errors.append(f"{name} has no 'Census:' line in its description.")
        else:
            for onnx in census.group("names").split(","):
                census_names.setdefault(onnx.strip(), name)

        custom = re.compile(rf"(?<![\"\w.]){re.escape(name)}\b")
        generic = f'"{name}"'
        diagnostic = f"'{name}' op"
        round_trip = [
            rel(t)
            for t in tests
            if t.has_run("| npu-opt |")
            and any(
                re.match(r"\s*//\s*CHECK(-\w+)?:", line) and custom.search(line)
                for line in t.lines
            )
        ]
        generic_form = [
            rel(t)
            for t in tests
            if t.has_run("--mlir-print-op-generic")
            and any(
                re.match(r"\s*//\s*GENERIC(-\w+)?:", line) and generic in line
                for line in t.lines
            )
        ]
        invalid = sorted({rel(t) for t, _, text in expectations if diagnostic in text})
        for kind, where in (
            ("custom form round trip", round_trip),
            ("generic form", generic_form),
            ("verify-diagnostics", invalid),
        ):
            if where:
                table.append((f"{name}: {kind}", where[0]))
            else:
                gaps.errors.append(f"{name} has no lit test of its {kind}.")

    # ---- Verifier rules. ---------------------------------------------------
    for rule in verifier_rules(ops_cpp, gaps):
        where = [rel(t) for t, _, text in expectations if rule in text]
        label = rule if len(rule) <= 72 else rule[:69] + "..."
        if where:
            table.append((f"rule: {label}", where[0]))
        else:
            gaps.errors.append(f"no expected-error exercises the rule {rule!r}.")

    # ---- Type constraints. -------------------------------------------------
    for summary in sorted(set(SUMMARY_RE.findall(reference))):
        where = [rel(t) for t, _, text in expectations if summary in text]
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
            for t, index, text in expectations
            if "must be static shape tensor without encoding" in text
            and pattern.search(next_code_line(t, index))
        ]
        if where:
            table.append((label, where[0]))
        else:
            gaps.errors.append(f"no expected-error shows that {label[6:]}.")

    # ---- Census. -----------------------------------------------------------
    no_op = NO_OP_RE.search(dialect_td)
    named = set(census_names) - {CENSUS_NOT_AN_OP}
    if no_op:
        named |= {onnx.strip() for onnx in no_op.group("names").split(",")}
    else:
        gaps.errors.append("NPUDialect.td has no 'Census, no op:' line.")
    census = json.loads(census_path.read_text(encoding="utf-8"))
    recorded = set(census["summary"])
    for onnx in sorted(recorded - named):
        gaps.errors.append(
            f"the census records {onnx}, which no op's Census line names and "
            "the dialect's 'Census, no op:' line does not account for."
        )
    for onnx in sorted(named - recorded):
        gaps.errors.append(
            f"a Census line names {onnx}, which the census does not record. "
            "The op set is the census: an op type no suite model needs has no "
            "place here."
        )
    table.append(("census: ONNX op types accounted for", f"{len(recorded)}"))

    if show:
        width = max(len(label) for label, _ in table)
        for label, location in table:
            print(f"  {label:<{width}}  {location}")
        print()
    return gaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--census", type=Path, help="the census JSON")
    parser.add_argument("--quiet", action="store_true", help="omit the table")
    args = parser.parse_args(argv)
    root: Path = args.root
    census = args.census or root / "experiments/p2/op_census.json"
    print("dialect-coverage")
    print()
    gaps = check(root, census, not args.quiet)
    for error in gaps.errors:
        print(f"  error: {error}")
    print("dialect-coverage: FAIL" if gaps.errors else "dialect-coverage: pass")
    return 1 if gaps.errors else 0


if __name__ == "__main__":
    sys.exit(main())
