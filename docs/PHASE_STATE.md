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

**P4, the ovir dialect, the OpenVINO IR serializer, npu-compile and the
first runs on the NPU, release 3.0.0.** Branch `phase/v3-p4-ovir-and-npu`,
cut from `main` at bb0e95b (P3 merged). Local commits only; nothing
pushed. **Part A is done** and its local gate is met; **part B is next**
on the same branch (brief `v3-P4-B-suite-on-npu.md`). CI has not run on
this branch.

## Gate, part A (spec Section 18, P4 row, and the part A brief)

| Clause | Status |
|---|---|
| Every npu op lowers, with full lit coverage shown by the coverage check | **Verified mechanically:** `scripts/ovir_coverage.py` passes: 24 ovir ops each with a round trip, generic form, diagnostic and serialized layer test; 22 of 22 npu ops served and with a lowering test; 55 verifier, 6 lowering and 7 serializer rules each with an expected-error. Shown red on 9 broken copies (`test_ovir_coverage.py`). |
| Serializer output accepted by read_model for every part A member, structural comparison, deterministic | **Verified:** for every mapping case and the four P1 reference shapes (`test_npu_compile.py`, 38 models), plus the three suite members in the agreement run; byte identical second run for all 38. |
| npu-compile compiles every part A member offline and on the device, with manifests | **Verified:** all 7; offline blob byte identical to the device blob for all 7; three compiles give one blob (`experiments/p4/part-a.json`). |
| Every member runs on the NPU, agrees bitwise with OpenVINO, within the provisional FP16 tolerance vs both references | **Verified:** all 7 bitwise equal through npu-run and OpenVINO; worst ratio 0.056 of the provisional tolerance against onnxruntime and against the reference interpreter. The tolerance is provisional and loose (`experiments/p4/README.md`). |
| check-npu, pytest, every lint, the new CI steps locally | Pass: check-npu 107/107 in both builds; pytest 441 passed, 4 skipped (the suite stack and Pillow are not in the dev venv); reuse, dash-lint, black, ruff, mypy, clang-format 19.1.5, dialect and ovir coverage clean. |
| Each new gate can go red | **Shown:** ovir coverage (9 broken copies), the reference staleness diff (an edited summary gives a diff, exit 1), the structural comparison (a test), the bitwise and tolerance checks (`npu_agreement.py --inject flip|offset`, exit 1), the rank 0 regression test (fails on the old line). |

## Open questions for the owner

1. Push `phase/v3-p4-ovir-and-npu` and check CI after part B, especially
   the new ovir coverage step, the ovir reference diff and npu-compile's
   offline compiles on windows-latest.
2. **The evaluation dataset** (ADR 0031, proposed): unchanged from P3.
3. **The torchvision weights' licence** (ADR 0030): unchanged from P3.
4. **FakeQuantize at f16** (ADR 0033): the limits are f16, so a per
   channel grid can differ from ONNX's by one f16 rounding of the limits,
   and a value near a tie can land one step away (seen on the CPU). Part B
   runs the QDQ members on the NPU and decides.
5. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## Part B: what it starts from

- The accumulation study and the f16 tolerance model: the single hook is
  `PrecisionPolicy::contraction()` in `NPUToOVIR.cpp` (ADR 0033), and
  `refexec.execute(precision="f16")` is the provisional model to replace.
- The whole suite: `scripts/npu_agreement.py` runs any member by name
  (`--members`), with every device wait under a timeout.
- Law 2: `docs/EXEMPTIONS.md` is untouched by part A; the lowering,
  serialization, compiler and execution evidence is part B's.
- Next free ids: ADR 0036, defect D-0080.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\ovir_coverage.py
.venv\Scripts\python scripts\npu_agreement.py
```
