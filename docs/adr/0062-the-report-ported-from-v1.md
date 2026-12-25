<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 62. The 3.0.0 report: v1's structure, every number a generated macro

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** P9, release 3.0.0
- **Diataxis type:** explanation

## Context

The P9 brief asks for a LaTeX report of the release under `report/`. Spec
Section 5 requires ported tooling to carry an ADR naming its source
commit. v1 had a report built with tectonic (tag `v1.0.0`, commit
b276195: `report/Makefile`, `report/main.tex`, `report/sections/*`,
`report/scripts/results_to_tex.py`). v2's `report.yml` was never switched
on (tag `v2.0.0`, e1a94d3). Only `report/references.bib` was carried into
3.0.0 (ADR 0017's list).

Law 3 says no number appears in a report unless a committed result file
with a full version manifest reproduces it. v1's script generated a
results table and a few macros, but its prose was not checked: a number
typed into a section would have passed.

## Decision

**Ported from b276195, by structure:**

| 3.0.0 | v1 source at b276195 | Kept | Changed |
|---|---|---|---|
| `report/Makefile` | `report/Makefile` | regenerate, then `tectonic main.tex` | a `check` target; the `.toc` in `clean` |
| `report/main.tex` | `report/main.tex` | article class, geometry, booktabs, hyperref, `\input{generated/macros}`, one `\input` per section, plain BibTeX | the sections are 3.0.0's (the brief's list); `adjustbox` for wide tables; a table of contents |
| `report/scripts/results_to_tex.py` | `report/scripts/results_to_tex.py` | generate `generated/macros.tex` and tables from committed results; idempotent | every macro names its file and field (`MACROS`); the tables are the README's traced tables set in LaTeX, plus two read from `experiments/p9/`; `--check` |
| `report/references.bib` | carried forward at P0 | the existing entries | the entries the 3.0.0 sections cite |

Nothing from v1's sections is reused: they describe the simulated machine.

**Every number in the prose is a macro.** `test/Python/test_report_macros.py`
reads every macro's field again from a file tracked by git under
`experiments/` and requires a faithful rounding; requires the README
tables in `report/generated/` to be the README's own (which
`test_traceability.py` traces) and every number of the other tables to be
a field of their files; requires every macro used to be defined and every
one defined to be used; and refuses any digit in the prose outside a
macro, except in a short list of names (defect and ADR ids, phase and
level names, the architecture, release tags, issue numbers). Each rule is
shown failing. Protocol constants (six sessions, two hundred runs) are
written as words; they are the method, not measurements.

**The generated files are committed** (`report/generated/`), like the
README's measured sections, so a stale macro is a red check, never a
silent rebuild. `.github/workflows/report.yml` runs `results_to_tex.py
--check` and builds the PDF with tectonic 0.17.0, its Linux release binary
pinned by sha256 (`8533d07f...a3b7`), on a push that touches `report/**`,
`experiments/**`, `scripts/readme_measured.py` or the workflow, and on
demand, with read-only permissions, and uploads the PDF as an artifact.
The PDF is not committed.

## Consequences

- A result that changes after the report is written turns
  `results_to_tex.py --check` red, in the python CI job through the test
  and in `report.yml`, until the report is regenerated and reread.
- Built locally on 2026-12-25 with the Windows release binary of tectonic
  0.17.0 (sha256 `99ffcfdb...f08d` of `tectonic.exe`, from the zip
  `f61ce51f...845f`), downloaded into a scratch folder, not installed.
- The dash lint covers `.tex` files: no em or en dashes and no `--` in
  the prose.
