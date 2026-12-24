<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 43. Coverage floors: a Python floor by coverage.py, and the C++ gap

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 16 sets coverage floors as a gate: a Python floor measured
with coverage.py, pinned in the lock, and a C++ floor under MSVC if it can
be had without a system-wide install; otherwise an ADR records the gap.
Every floor that is set, CI enforces. A floor is set from a measurement of
what CI actually runs, slightly below it, so that it catches a drop and
not noise.

## Python

coverage.py 7.18.0 is pinned in `requirements-lock.txt` and
`requirements-suite.txt`. `[tool.coverage.run]` measures `python` and
`scripts` (not `scripts/testdata`). The python CI job runs
`python -m coverage run -m pytest` and then `python -m coverage report`,
which fails below `fail_under` in `pyproject.toml`.

Measured at 7dd737f in a clean worktree the way the Windows job runs it,
with no built tools, no suite cache and no NPU (`-m "not npu"`): 265
passed, 297 skipped, 12 deselected, and 40.8 percent of 7314 statements.
Most of the rest is code that needs the tools or the device, which those
skipped tests cover locally. The floor is 39.0, 1.8 points below. On Linux
the job reports the number without gating it, since the offline compile
has no compiler to load there and the figure is lower for that reason
alone.

`coverage report --fail-under=99` on the same data exits 2, which is the
red the floor relies on.

## C++

The spec allows a C++ floor only without a system-wide install.
Microsoft.CodeCoverage.Console 17.14.3 already ships with the Visual
Studio 2022 Build Tools this project builds with, so nothing was
installed. `-DNPU_ENABLE_COVERAGE=ON` adds the debug information it needs
(`/Z7`, `/DEBUG:FULL /PROFILE`) and changes no code generation.
`scripts/cpp_coverage.py` reads its Cobertura output, keeps this project's
own sources (`include/NPU`, `lib`, `tools`), merges a file linked into
several binaries by its best hit per line, and compares the total with a
floor; `test/Python/test_cpp_coverage.py` proves it passes, goes red below
the floor and refuses a file with none of the project's sources.

What could be measured, on the `build-cov` tree:

| Route | Result |
|---|---|
| `collect` around a GoogleTest binary | works; the four unit test binaries cover 40.9 % of the 1655 lines linked into them (`lib/ObjDump` 96.5 %, `lib/Runtime` 88.4 %, `lib/Registration` 100 %, `lib/Dialect` 14.5 %, `lib/Conversion` 0 %) |
| `collect` around `check-npu`, around lit with the venv or the base interpreter, with `-j1`, and with `CollectFromChildProcesses` set | 113 of 113 tests pass and the report is empty: dynamic instrumentation does not follow lit's chain of processes to `npu-opt`, `npu-run` or the test binaries |
| `instrument` (static) | works on `npu-run.exe` and `NPURuntimeTests.exe`; fails on the 128 MB `npu-opt.exe` with E_FAIL (2147500037) |

The GoogleTest figure leaves out `npu-opt` and every pass, conversion and
serializer that only the lit suite drives. Its denominator is only the
lines linked into the unit test binaries, so 40.9 percent is not the
project's coverage, and a floor on it would not catch a drop in the
compiler.

## Decision

1. The Python floor is 39.0 percent of statements, set in
   `pyproject.toml` and enforced by the Windows python CI job.
2. No C++ floor is set in P5. `cpp_coverage.py` keeps a floor of 0, so it
   only reports. The CMake option and the script stay, so the floor can be
   set once a route covers the lit suite.
3. Routes to try later, none needing a system-wide install: run each lit
   `RUN:` line's tool under its own `collect` (a lit substitution that
   wraps `npu-opt`), split `npu-opt` so static instrumentation fits, or a
   clang-cl build with LLVM's source based coverage, which needs a second
   LLVM build.

## Consequences

- A Python change that drops line coverage below 39.0 percent turns the
  Windows python job red.
- A C++ change can lower coverage without any gate noticing. The unit test
  number is informational and recorded here, not in CI.
- The C++ floor is an open question for a later phase, with the three
  routes above.
