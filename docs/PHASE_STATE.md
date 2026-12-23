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

**P4 is done, at its stop point: it works end to end on real hardware.**
The ovir dialect, the OpenVINO IR serializer, npu-compile, and the whole
suite on the NPU 5010 under a tolerance derived from the device's measured
arithmetic, release 3.0.0. Branch `phase/v3-p4-ovir-and-npu`, cut from
`main` at bb0e95b (P3 merged). Local commits only; nothing pushed. Part
A's CI run 51359659570 at 159d482 was green on all five jobs; part B has
not run on CI. Part A's gate table is in the engineering log (its local gate
paragraph) and in git history of this file.

## Gate, part B (spec Section 18, P4 row, and the part B brief)

| Clause | Status |
|---|---|
| Accumulation decided by microbenchmarks through the whole pipeline, ADR, the interpreter models the device | **Verified:** `experiments/p4/accumulation.json` (ff32184, clean): f16 accumulation refuted for all six probes, products exact, f32 not wider; ADR 0036; `CONTRACTION_ACCUMULATOR = "f32"`; `test_accumulation.py` re-derives the verdicts everywhere and re-runs the study on the NPU. |
| FP16 tolerance derived, measured constants labelled and re-measured by a test, any widening a finding | **Verified:** `tolerances.NPU_O0` (ADR 0037); constants from `experiments/p4/kernel_error.json` (f755db3, clean), checked by `test_tolerance_constants.py` everywhere and re-measured on the NPU; one widening, the entry flush, recorded with its measurement. |
| All 38 members on the NPU at -O0, both references, OpenVINO bitwise, manifests and compile times, top-1 | **Verified:** `experiments/p4/suite_o0.json` (8bf1a8b, clean): 38 of 38 pass; worst ratio 0.615 (`mb_conv_c64_h56_k3_f32`); top-1 16, 16, 15, 14 and 16 of 16 for the trained models. |
| INT8 QDQ on the NPU under an INT8 aware tolerance, profile observation | **Verified:** all four pass (ratios 0.19 to 0.34); the discrete bound of ADR 0037; profile in `experiments/p4/qdq_profile.json` (FakeQuantize a DPU layer of its own); int8 DPU arithmetic not claimed (P7, TO VERIFY). |
| Serializer fuzzing, CI seed count and a large local run | **Verified:** `test_ovir_fuzz.py`, 300 seeds in CI; 10000 locally: 5888 serialized, 299 broken and valid, 3813 refused, 0 failures. Found and fixed D-0081 to D-0085. |
| Law 2 closed | **Verified:** the four evidence files written by the suite run cover all 22 ops; the exemption block is empty; `check-reachability.py --due P4` passes. |
| CI: offline compile of the whole suite, fuzz test, tolerance re-measurement | **Added, not yet run on CI:** the suite job compiles all 38 members offline (77 passed locally in the suite venv); build-and-test runs the fuzz, accumulation and constants tests. |
| Full local gate, each new gate can go red | **Verified:** `check.cmd` 108 of 108 lit tests in both builds; pytest 501 passed, 4 skipped (the suite export stack, absent from the main venv); the suite venv 77 passed (38 offline compiles, 38 agreements, 1 export); ruff, black, mypy, clang-format 19.1.5, reuse and the dash lint clean; check-reachability (also `--due P4`), dialect coverage and OVIR coverage pass; both op references current. Red proofs: `npu_agreement --inject flip` and `--inject offset` fail; the constants test fails with NPU_ELEMENTARY_ERROR 4 or NPU_ENTRY_FLUSH 2^-15; the offline compile fails with platform 9999; `check-reachability.py --due P4` fails while the exemption block still held entries; the fuzz test fails at seed 61 before D-0081 to D-0085 were fixed. |

## Open questions for the owner

1. Push `phase/v3-p4-ovir-and-npu` and check CI, especially the suite
   job's offline compile of all 38 members on windows-latest and the
   `npu-tools` artifact.
2. **D-0080**: whether to report the dropped per tensor FakeQuantize to
   OpenVINO upstream. No matching issue was found; nothing was filed.
3. **The evaluation dataset** (ADR 0031, proposed): unchanged from P3.
4. **The torchvision weights' licence** (ADR 0030): unchanged from P3.
5. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## What P5 starts from

- Every member runs on the NPU from this project's IR, and
  `scripts/npu_agreement.py --suite` is the regression run; its JSON and the
  evidence files must be regenerated from a clean tree after any change
  that alters the IR.
- The tolerance model is `tolerances.NPU_O0`; a constant changes only with
  a new measurement (`scripts/npu_kernel_error.py`) and its test.
- The bound on the deep SE CNNs is wide (ADR 0037, consequences).
- Next free ids: ADR 0039, defect D-0086.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\check-reachability.py --due P4
.venv\Scripts\python scripts\npu_agreement.py --suite
```
