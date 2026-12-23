<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 17. Tooling ported from v2 at e1a94d3

- **Status:** Accepted
- **Date:** 2026-12-22
- **Phase:** P0, release 3.0.0
- **Diataxis type:** reference

## Context

Section 5 of the spec says "from scratch" applies to the architecture, and that
proven tooling is reused on purpose, with an ADR naming the source commit. The
source for every port in this record is the v2 tree at commit **e1a94d3**, the
last `main` of the simulated line, tagged `v2.0.0` and kept on the branch `v2`.
Files were read with `git show v2:<path>`; the v2 tree was never checked out
over the 3.0.0 working tree.

P0 ports only the tooling it needs. The importer core, the model generator,
the reference interpreter, the result schema and manifest, the regression
baseline tooling and the coverage scripts are ported in the phases that use
them (P3 and P5), each with its own record.

## Decision

| 3.0.0 file | v2 source at e1a94d3 | How it was ported |
|---|---|---|
| `scripts/dash_lint.py` | `scripts/dash_lint.py` | Rules and self test unchanged. The module docstring now describes this tree's interpreter policy. The scanned file types gain `.ps1`, `.cmd`, `.bat` and the dotfiles `.gitattributes`, `.gitignore`, `.clang-format` and `lit.local.cfg`, which this tree has and v2 did not scan. |
| `scripts/dash-lint.sh` | `scripts/dash-lint.sh` | Same entry point and arguments. Prefers the project venv in either layout (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Linux) instead of `~/npu-venv`, and test runs each fallback interpreter, because `python3` on Windows is often the Microsoft Store stub. |
| `scripts/testdata/dash-lint-fixture/` (8 files) | `scripts/testdata/dash-lint-fixture/` | Byte identical: every file has the same git blob id as in v2. |
| `.pre-commit-config.yaml` | `.pre-commit-config.yaml` | Same hooks. black and ruff revisions moved to the versions in `requirements-lock.txt` (26.12.0 and v0.17.8), and `mixed-line-ending` skips batch files, which keep CRLF. |
| `.clang-format` | `.clang-format` | Unchanged. |
| `REUSE.toml` | `REUSE.toml` | The structure and the one rule (an entry only for a file that cannot carry a header) are v2's. The entries are this tree's: `LICENSE`, the three files carried forward by 0f25cf1, and the dash lint fixture. The download location uses the new repository name. |
| `CMakeLists.txt` (GoogleTest section) | `CMakeLists.txt` | The two source search (LLVM's `llvm_gtest`, else a system GoogleTest) is v2's. Simplified because LLVM is now built with `LLVM_INSTALL_GTEST=ON`, which puts the include directories on the target, and hardened: finding neither is a configure error unless `NPU_ENABLE_UNITTESTS=OFF`. |
| `test/lit.cfg.py`, `test/lit.site.cfg.py.in`, `test/CMakeLists.txt` | the same paths | Shape kept (both follow the LLVM standalone example). Rewritten for this tree: Windows notes, `%python`, the bindings feature, and the nested `Unit` suite. |
| `pyproject.toml` (ruff, black, mypy, pytest sections) | `pyproject.toml` | Rule selection and strictness kept. Targets moved from py311 to py312, the floor of this tree, for v2's D-0038 reason. |

Nothing specific to the simulated machine was ported: no ISA, `.nbin` format,
simulator, cycle cost model, or v2 dialect.

## Consequences

- The dash lint, REUSE setup and formatter configuration behave as they did in
  v2, so the habits and the CI gates carry over.
- Each later port names its source commit in its own ADR, as this one does.
