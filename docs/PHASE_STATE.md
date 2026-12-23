<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-23.

## Current phase

**P3, the ONNX frontend and the model suite, release 3.0.0.** Branch
`phase/v3-p3-frontend-and-suite`, cut from `main` at 53f807a (P2 merged).
Local commits only; nothing pushed. The local gate is met; CI has not run on
this branch.

## Gate (spec Section 18, P3 row, and the P3 brief)

| Clause | Status |
|---|---|
| Every suite member imports and verifies, and the reference agrees with onnxruntime within tolerance | **Verified:** 38 of 38 (5 trained, 7 synthetic, 22 microbenchmarks, 4 INT8 QDQ), worst error 0.42 of the tolerance (`experiments/p3/agreement.json`). The 34 mapping cases agree too. |
| Every refusal has a test | **Verified mechanically:** 67 rules in `npu_frontend.diagnostics.RULES`, one test each; a test reads the package source so no rule escapes the catalogue, and `docs/FRONTEND.md` lists exactly the catalogue. |
| Licences verified | **Done** from primary sources (ADR 0030): ViT-Tiny Apache-2.0; torchvision states no weight licence and defers to the user (open question 2). |
| The manifest pins every weight and export by hash | **Done:** 5 weight sha256 (each cross checked against a second source), 38 export sha256 of the canonical form; deterministic in two fresh runs. |
| `check-reachability.py --due P3` | **Passes:** import and model evidence written by the tools; 88 (op, layer) exemptions left, all P4. Shown red: the P2 exemptions give 44 stale entry errors, and an injected P3 entry fails `--due P3`. |
| check-npu in `build` and `build-ci` | **91 of 91** in each. |
| pytest, with the suite tests locally | **265 passed, 4 skipped** in the project venv (the skips need the export stack); **269 passed, 0 skipped** in a venv from `requirements-suite.txt`, including the 40 `suite` tests. |
| Lints | dash lint clean and self test 8 of 8, `reuse lint` compliant, ruff, black and mypy clean, clang-format 19.1.5 clean on all 31 C++ files, dialect coverage passes. |
| Each new gate can go red | **Shown:** clang-format, a tampered weight, a changed export pin, a tampered cached export, stale and due exemptions, and the tolerance on injected importer faults (engineering log). |

## Open questions for the owner

1. Push `phase/v3-p3-frontend-and-suite` and check CI, especially the new
   suite job (its first run on a hosted runner also checks the export
   hashes on a second machine) and the frontend tests in build-and-test.
2. **The torchvision weights have no licence of their own.** torchvision's
   documentation leaves it to the user to determine permission; they were
   trained on ImageNet, whose terms allow non-commercial research. Confirm
   that this project's use is within that (ADR 0030).
3. **The evaluation dataset** (ADR 0031, proposed): Imagenette (built), or
   an ImageNet validation subset you provide.
4. **f16 accumulation.** The f16 tolerance of a contraction assumes f16
   accumulation, because the dialect does not fix the accumulator type.
   Fixing f32 accumulation for f16 ops would tighten it; P4 can decide once
   the NPU's f16 arithmetic is measured (ADR 0029).
5. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## Next command

Locally, inside `vcvars64.bat`, with the suite venv for the last two lines:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
python scripts\check-reachability.py --due P3
python -I scripts\fetch_suite.py
python -I scripts\suite_agreement.py --no-write
```
