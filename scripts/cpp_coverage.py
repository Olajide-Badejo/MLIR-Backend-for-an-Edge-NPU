#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The C++ line coverage of this project's sources, and its floor (ADR 0043).

    python scripts/cpp_coverage.py COBERTURA.xml [--json OUT] [--floor PERCENT]

Reads the Cobertura file that Microsoft's code coverage console writes
(``Microsoft.CodeCoverage.Console collect --output-format cobertura``) around
a run of a build configured with ``-DNPU_ENABLE_COVERAGE=ON``, or the merge of
several such files. Run directly, each GoogleTest binary yields one; lit's
chain of processes does not (ADR 0043). A source file linked into several binaries
appears once per binary; a line counts as covered when any binary ran it.
Only this project's own sources count: ``include/NPU``, ``lib`` and
``tools`` below the repository root (``--root``), not LLVM, MLIR, the
vendored Level Zero headers, the build tree's generated files or the tests.

Exit status: 0 at or above the floor; 1 below it; 2 the file holds none of
this project's sources.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any

#: The floor, in percent of lines. None is set yet: the console does not
#: follow lit to npu-opt, so no measurement covers the compiler (ADR 0043).
FLOOR_PERCENT = 0.0

REPO = Path(__file__).resolve().parents[1]
#: This project's C++ sources, as a path below the repository root.
OWN = re.compile(r"^(?:include/NPU|lib|tools)/.+\.(?:cpp|h)$")


def own_path(filename: str, root: Path = REPO) -> str | None:
    """The path below the repository root, if ``filename`` is one of this
    project's sources (Windows paths compare without case)."""
    path = PurePosixPath(filename.replace("\\", "/")).as_posix()
    prefix = str(root).replace("\\", "/").rstrip("/") + "/"
    if not path.lower().startswith(prefix.lower()):
        return None
    below = path[len(prefix) :]
    return below if OWN.match(below) else None


def line_hits(cobertura: Path, root: Path = REPO) -> dict[str, dict[int, int]]:
    """Per own source file, the largest hit count of each line over every
    binary that contains it."""
    files: dict[str, dict[int, int]] = {}
    for cls in ET.parse(cobertura).getroot().iter("class"):
        path = own_path(cls.get("filename", ""), root)
        if path is None:
            continue
        lines = files.setdefault(path, {})
        for line in cls.iter("line"):
            number, hits = int(line.get("number", "0")), int(line.get("hits", "0"))
            lines[number] = max(lines.get(number, 0), hits)
    return files


def summarise(files: dict[str, dict[int, int]]) -> dict[str, Any]:
    def rate(covered: int, valid: int) -> float:
        return 100.0 * covered / valid if valid else 0.0

    per_file = {}
    per_dir: dict[str, list[int]] = {}
    for path, lines in sorted(files.items()):
        covered = sum(1 for hits in lines.values() if hits > 0)
        per_file[path] = {"lines_valid": len(lines), "lines_covered": covered}
        top = "/".join(path.split("/")[:2])
        totals = per_dir.setdefault(top, [0, 0])
        totals[0] += covered
        totals[1] += len(lines)
    covered = sum(f["lines_covered"] for f in per_file.values())
    valid = sum(f["lines_valid"] for f in per_file.values())
    return {
        "lines_valid": valid,
        "lines_covered": covered,
        "line_percent": rate(covered, valid),
        "directories": {
            d: {"lines_valid": v, "lines_covered": c, "line_percent": rate(c, v)}
            for d, (c, v) in sorted(per_dir.items())
        },
        "files": per_file,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("cobertura", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--floor", type=float, default=FLOOR_PERCENT)
    parser.add_argument("--root", type=Path, default=REPO)
    args = parser.parse_args(argv)
    summary = summarise(line_hits(args.cobertura, args.root))
    if not summary["lines_valid"]:
        print(
            f"{args.cobertura} covers none of this project's sources", file=sys.stderr
        )
        return 2
    for directory, d in summary["directories"].items():
        print(f"{directory}: {d['line_percent']:.1f} % of {d['lines_valid']} lines")
    print(
        f"total: {summary['line_percent']:.1f} % of {summary['lines_valid']} lines "
        f"(floor {args.floor:.1f} %)"
    )
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if summary["line_percent"] < args.floor:
        print(
            f"C++ line coverage {summary['line_percent']:.1f} % is below the floor "
            f"of {args.floor:.1f} %",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
