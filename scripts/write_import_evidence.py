#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Write `experiments/reachability/import.json` from what the importer did.

Imports every minimal model of `npu_frontend.mapping_cases` (each verified
through `npu-opt`) and records, per `npu` op, the cases whose imported module
contains it. The file is the `import` layer's evidence for
`scripts/check-reachability.py` (law 2), written by this tool and never by
hand; `test_frontend_mapping.py` checks the same imports on every run.

    python -I scripts/write_import_evidence.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from npu_frontend import import_model  # noqa: E402
from npu_frontend.mapping_cases import CASES  # noqa: E402

OUTPUT = REPO / "experiments" / "reachability" / "import.json"


def main() -> int:
    reached: dict[str, list[str]] = {}
    for case in CASES:
        imported = import_model(case.build())
        for op in imported.op_counts():
            reached.setdefault(op, []).append(f"{case.name} ({case.onnx_op})")
    sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    dirty = subprocess.run(
        # This script's output is under experiments/ and is rewritten by
        # it, so it does not make the tree that produced it dirty.
        ["git", "-C", str(REPO), "status", "--porcelain", "--", ".", ":!experiments"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(
            {
                "schema": "npu-reachability-evidence/1",
                "layer": "import",
                "written_by": "scripts/write_import_evidence.py",
                "git_sha": sha + ("-dirty" if dirty else ""),
                "ops": {
                    op: "imported from ONNX and verified by npu-opt in "
                    "npu_frontend.mapping_cases: " + ", ".join(cases)
                    for op, cases in sorted(reached.items())
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(reached)} ops reached by {len(CASES)} cases; wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
