#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Enforces law 2 of the 3.0.0 specification (Section 0.2): no `npu` operation
# that represents imported computation may exist unless it is importable from
# ONNX, lowerable to `ovir`, serializable to OpenVINO IR, accepted by the Intel
# compiler for NPU 5010, executed on the NPU (or partitioned to the CPU with a
# recorded reason), and exercised by at least one suite model. The one
# alternative to meeting a layer is a dated entry in docs/EXEMPTIONS.md naming
# the phase that resolves it.
#
# Ported from the 2.0.0 tree (e1a94d3, ADR 0025). What changed, and why:
#
# - The six layers are the 3.0.0 stages, not 2.0.0's five (no ISA, no
#   simulator).
# - **A layer with no evidence yet needs an exemption.** 2.0.0 reported a
#   layer whose phase had not landed as "not decidable" and passed. That made
#   an op added before its importer invisible to the check, which is exactly
#   the state P2 leaves every op in. Here the absence of evidence is a gap
#   like any other, so every gap is written down with a date and a phase.
# - **Evidence is a file the producing phase writes, not a substring search.**
#   2.0.0 grepped source files for a mnemonic, which `add` satisfies inside
#   any word. A layer is now evidenced by `<evidence dir>/<layer>.json`, which
#   the phase that builds the layer writes from what it actually did (see
#   `load_evidence` for the format). Until such a file exists, nothing is
#   evidenced.
# - An exemption for a gap that has closed is stale and fails the check, so
#   the block cannot outlive its reasons.
# - `--due PN` fails on every entry whose resolving phase is PN or earlier,
#   which is how a phase gate checks that its own entries are gone.
#
# The classification (imported computation or structural) is read out of the
# ODS description, not out of a table here, so an op cannot be reclassified to
# make the check pass without changing NPUOps.td and the generated reference.
#
#   python scripts/check-reachability.py              the check, as CI runs it
#   python scripts/check-reachability.py --due P4     the P4 gate's form

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The six layers of law 2, in the order the pipeline meets them, with the
# phase of the 3.0.0 roadmap (Section 18) that builds each. The phases are
# documentation for the report; an exemption names its own phase.
LAYERS: dict[str, str] = {
    "import": "importable from ONNX (P3)",
    "lowering": "lowerable to ovir (P4)",
    "serialization": "serializable to OpenVINO IR (P4)",
    "compiler": "accepted by the Intel compiler for NPU 5010 (P4)",
    "execution": "executed on the NPU, or partitioned with a reason (P4, P8)",
    "model": "exercised by a suite model (P3 to P4)",
}

# The layer a structural operation is not held to: it corresponds to no ONNX
# node, so importability is a requirement it can never meet.
STRUCTURAL_EXCLUDES = ("import",)

EVIDENCE_SCHEMA = "npu-reachability-evidence/1"

# An operation definition. The colon may start the next line, which is how a
# long record name is wrapped:
#
#   def NPU_AddOp : NPU_BroadcastBinaryOp<"add"> {
#   def NPU_ScaledDotProductAttentionOp
#       : NPU_Op<"scaled_dot_product_attention", [Pure]> {
OP_DEF_RE = re.compile(
    r"^def\s+(?P<record>NPU_\w+)\s*:\s*NPU_\w+<\s*\"(?P<mnemonic>\w+)\"",
    re.MULTILINE,
)

# The classification line inside an operation's description.
CLASSIFICATION_RE = re.compile(
    r"^\s*Reachability:\s*(?P<kind>imported computation|structural)\s*\.\s*$",
    re.MULTILINE,
)

# One entry of the EXEMPT block: an op, one layer or a comma separated list of
# layers, the date granted, the resolving phase, and a reason.
EXEMPT_ENTRY_RE = re.compile(
    r"^(?P<op>npu\.\w+)\s+(?P<layers>[\w,]+)\s+"
    r"(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<phase>P\d+)\s+(?P<reason>\S.*?)\s*$"
)


@dataclass
class Operation:
    """One operation of the npu dialect, as the ODS source describes it."""

    record: str
    mnemonic: str
    classification: str | None = None

    @property
    def name(self) -> str:
        return f"npu.{self.mnemonic}"

    @property
    def required_layers(self) -> tuple[str, ...]:
        if self.classification == "structural":
            return tuple(layer for layer in LAYERS if layer not in STRUCTURAL_EXCLUDES)
        return tuple(LAYERS)


@dataclass
class Exemption:
    op: str
    layer: str
    date: str
    phase: str
    reason: str
    line: int


@dataclass
class Findings:
    """What the check found, kept as data so the report is written once."""

    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # op name -> the layers it neither meets nor is exempted from.
    missing: dict[str, list[str]] = field(default_factory=dict)


def parse_operations(source: str) -> list[Operation]:
    """The operation list and each operation's classification.

    The classification belongs to the definition that most recently opened,
    which makes a missing one detectable: the next definition starts and the
    previous one still has none.
    """
    operations: list[Operation] = []
    matches = list(OP_DEF_RE.finditer(source))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        body = source[match.end() : end]
        operation = Operation(match.group("record"), match.group("mnemonic"))
        classification = CLASSIFICATION_RE.search(body)
        if classification:
            kind = classification.group("kind")
            operation.classification = (
                "structural" if kind == "structural" else "imported"
            )
        operations.append(operation)
    return operations


def parse_exemptions(text: str, errors: list[str]) -> list[Exemption]:
    """The EXEMPT block of docs/EXEMPTIONS.md, one Exemption per layer.

    The block is the first fenced code block after the `## EXEMPT` heading.
    It is parsed positionally, and a line inside it that is neither a comment
    nor a well formed entry is an error rather than something skipped, because
    a malformed entry silently ignored is an exemption nobody can see.
    """
    heading = re.search(r"^##\s+EXEMPT\s*$", text, re.MULTILINE)
    if not heading:
        errors.append("the exemptions file has no '## EXEMPT' heading.")
        return []
    fence = re.search(
        r"^```\s*\n(?P<block>.*?)^```\s*$",
        text[heading.end() :],
        re.MULTILINE | re.DOTALL,
    )
    if not fence:
        errors.append("the '## EXEMPT' heading is followed by no fenced block.")
        return []

    first_line = text[: heading.end() + fence.start("block")].count("\n") + 1
    exemptions: list[Exemption] = []
    for offset, line in enumerate(fence.group("block").splitlines()):
        number = first_line + offset
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entry = EXEMPT_ENTRY_RE.match(stripped)
        if not entry:
            errors.append(
                f"exemptions line {number} is not an entry of the form "
                f"'npu.<op> <layer>[,<layer>...] YYYY-MM-DD P<n> <reason>': "
                f"{stripped!r}"
            )
            continue
        try:
            datetime.date.fromisoformat(entry.group("date"))
        except ValueError:
            errors.append(
                f"exemptions line {number} has the date "
                f"{entry.group('date')}, which is not a calendar date."
            )
        for layer in entry.group("layers").split(","):
            exemptions.append(
                Exemption(
                    op=entry.group("op"),
                    layer=layer,
                    date=entry.group("date"),
                    phase=entry.group("phase"),
                    reason=entry.group("reason"),
                    line=number,
                )
            )
    return exemptions


def load_evidence(evidence_dir: Path, errors: list[str]) -> dict[str, set[str]]:
    """The ops each layer is evidenced for, by layer.

    A layer is evidenced by `<evidence_dir>/<layer>.json`:

        {"schema": "npu-reachability-evidence/1",
         "layer": "import",
         "ops": {"npu.conv2d": "<what shows it, e.g. a test or a model>"}}

    The phase that builds the layer writes it from what it did (P3's importer
    tests for import and model, P4's lowering, serializer, compile and run for
    the rest), and its own tests keep it true. A layer with no file has no
    evidence for any op. A file that does not match the format is an error,
    not an empty layer, because an evidence file that cannot be read would
    otherwise turn into a demand for exemptions that hides the real fault.
    """
    evidence: dict[str, set[str]] = {layer: set() for layer in LAYERS}
    for layer in LAYERS:
        path = evidence_dir / f"{layer}.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"evidence file {path.name} cannot be read: {exc}")
            continue
        if (
            not isinstance(data, dict)
            or data.get("schema") != EVIDENCE_SCHEMA
            or data.get("layer") != layer
            or not isinstance(data.get("ops"), dict)
        ):
            errors.append(
                f"evidence file {path.name} does not have the form "
                f'{{"schema": "{EVIDENCE_SCHEMA}", "layer": "{layer}", '
                '"ops": {...}}.'
            )
            continue
        evidence[layer] = set(data["ops"])
    return evidence


def phase_number(phase: str) -> int:
    return int(phase[1:])


def check(
    ops_td: Path, exemptions_path: Path, evidence_dir: Path, due: str | None
) -> Findings:
    findings = Findings()

    if not ops_td.is_file():
        findings.errors.append(f"{ops_td} does not exist: no operations to check.")
        return findings
    operations = parse_operations(ops_td.read_text(encoding="utf-8"))
    if not operations:
        findings.errors.append(
            f"no operation definitions were found in {ops_td}. Either the "
            "dialect is empty or the definition pattern no longer matches, "
            "and the second would report an empty dialect as compliant."
        )
        return findings

    exemptions = parse_exemptions(
        (
            exemptions_path.read_text(encoding="utf-8")
            if exemptions_path.is_file()
            else ""
        ),
        findings.errors,
    )
    evidence = load_evidence(evidence_dir, findings.errors)
    by_name = {operation.name: operation for operation in operations}
    exempt_pairs: dict[tuple[str, str], Exemption] = {}

    # ---- Step 1. Classification, from the ODS description. ----------------
    for operation in operations:
        if operation.classification is None:
            findings.errors.append(
                f"{operation.name} ({operation.record}) carries no "
                "classification. Add a line reading exactly 'Reachability: "
                "imported computation.' or 'Reachability: structural.' to its "
                "description."
            )

    # ---- Step 2. The exemption block itself. ------------------------------
    #
    # A stale entry weakens the law rather than recording history, so every
    # way an entry can be stale is an error: an op that does not exist, a
    # layer that is not one of the six, a duplicate, a requirement the op is
    # not held to, a gap that has closed, and (with --due) a phase that has
    # arrived.
    for entry in exemptions:
        where = f"exemptions line {entry.line}"
        target = by_name.get(entry.op)
        if target is None:
            findings.errors.append(
                f"{where} exempts {entry.op}, which is not an operation of "
                "the dialect. Delete the entry: an exemption outlives no op."
            )
            continue
        if entry.layer not in LAYERS:
            findings.errors.append(
                f"{where} exempts {entry.op} from '{entry.layer}', which is "
                f"not one of the layers {', '.join(LAYERS)}."
            )
            continue
        if (entry.op, entry.layer) in exempt_pairs:
            findings.errors.append(
                f"{where} exempts {entry.op} from '{entry.layer}' a second "
                f"time (first on line {exempt_pairs[(entry.op, entry.layer)].line})."
            )
            continue
        exempt_pairs[(entry.op, entry.layer)] = entry
        if entry.layer not in target.required_layers:
            findings.errors.append(
                f"{where} exempts the structural op {entry.op} from "
                f"'{entry.layer}', which it is never held to. That records a "
                "permanent property as a temporary gap. Delete the entry."
            )
        elif entry.op in evidence[entry.layer]:
            findings.errors.append(
                f"{where} exempts {entry.op} from '{entry.layer}', but the "
                f"{entry.layer} evidence now covers it. The gap has closed; "
                "delete the entry in the commit that closed it."
            )
        if due is not None and phase_number(entry.phase) <= phase_number(due):
            findings.errors.append(
                f"{where} exempts {entry.op} from '{entry.layer}' until "
                f"{entry.phase}, and --due {due} says that phase has arrived. "
                "The gap must be closed, or the op deleted."
            )

    # ---- Step 3. The layers. ----------------------------------------------
    for operation in operations:
        for layer in operation.required_layers:
            if operation.name in evidence[layer]:
                continue
            if (operation.name, layer) in exempt_pairs:
                continue
            findings.missing.setdefault(operation.name, []).append(layer)

    # ---- The notes, which say what this run did and did not establish. ----
    imported = [op for op in operations if op.classification == "imported"]
    structural = [op for op in operations if op.classification == "structural"]
    findings.notes.append(
        f"{len(operations)} operations: {len(imported)} imported computation, "
        f"{len(structural)} structural."
    )
    evidenced = [
        layer for layer in LAYERS if (evidence_dir / f"{layer}.json").is_file()
    ]
    findings.notes.append(
        "layers with an evidence file: "
        + (", ".join(evidenced) if evidenced else "none")
        + ". Every other layer is a gap for every op, and passes only by "
        "exemption."
    )
    phases: dict[str, int] = {}
    for entry in exemptions:
        phases[entry.phase] = phases.get(entry.phase, 0) + 1
    findings.notes.append(
        f"{len(exemptions)} (op, layer) exemptions in force"
        + (
            ", resolving at "
            + ", ".join(
                f"{phase} ({count})"
                for phase, count in sorted(
                    phases.items(), key=lambda item: phase_number(item[0])
                )
            )
            if phases
            else ""
        )
        + "."
    )
    if due is not None:
        findings.notes.append(f"--due {due}: entries resolving by {due} fail.")
    return findings


def report(findings: Findings) -> int:
    print("check-reachability")
    print()
    for note in findings.notes:
        print(f"  note: {note}")
    print()
    if findings.missing:
        print("  Operations neither meeting nor exempted from a layer:")
        print()
        width = max(len(name) for name in findings.missing)
        for name in sorted(findings.missing):
            print(f"    {name:<{width}}  missing: {', '.join(findings.missing[name])}")
        print()
        print(
            "  Each of these gains the layer or is deleted. The one alternative "
            "is a dated entry in docs/EXEMPTIONS.md naming the resolving phase."
        )
        print()
    for error in findings.errors:
        print(f"  error: {error}")
    if findings.errors:
        print()
    failed = bool(findings.errors or findings.missing)
    print("check-reachability: FAIL" if failed else "check-reachability: pass")
    return 1 if failed else 0


def phase_argument(value: str) -> str:
    if not re.fullmatch(r"P\d+", value):
        raise argparse.ArgumentTypeError(f"expected a phase like P4, got {value!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Law 2: every imported computation op of the npu dialect is "
            "importable, lowerable, serializable, compiled, executed and "
            "exercised by a suite model, or exempted with a date and a phase."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="the repository root the default paths are under",
    )
    parser.add_argument("--ops-td", type=Path, help="the ODS op definitions")
    parser.add_argument("--exemptions", type=Path, help="the exemptions file")
    parser.add_argument(
        "--evidence-dir", type=Path, help="the directory of <layer>.json files"
    )
    parser.add_argument(
        "--due",
        type=phase_argument,
        help="fail on every exemption resolving at this phase or earlier",
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    ops_td = args.ops_td or root / "include/NPU/Dialect/NPU/IR/NPUOps.td"
    exemptions = args.exemptions or root / "docs/EXEMPTIONS.md"
    evidence_dir = args.evidence_dir or root / "experiments/reachability"
    return report(check(ops_td, exemptions, evidence_dir, args.due))


if __name__ == "__main__":
    sys.exit(main())
