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

**P1, hardware walking skeleton, release 3.0.0.** Branch
`phase/v3-p1-hardware-skeleton`, cut from `main` at ec0bfb5 (P0 merged).
Local commits only; nothing pushed. The local gate is met; CI has not run
on this branch.

## Gate (spec Section 18, P1 row, and the P1 brief)

| Clause | Status |
|---|---|
| `npu-run` executes an OpenVINO-compiled blob through Level Zero | **Verified** on the NPU 5010, driver 32.0.100.4841: four reference models, plus the committed fixture under pytest. |
| Oracle agreement | **Verified, bitwise** for conv, matmul, eltwise and cnn (`experiments/p1/oracle.json`). No tolerance needed (ADR 0021). |
| Determinism measured | **Verified:** 50 runs per path per model in 5 processes, one distinct output hash per path; two compiles give the same blob. Committed with manifests. |
| Gate can fail | **Shown:** `oracle_run.py --inject-flip` exits 1 (`test_oracle_goes_red_on_a_flipped_byte`). |
| Per layer profile captured and cross-checked | **Done** (`experiments/p1/profile_crosscheck.json`): names, order, types and execution units agree on all 16 layers; DPU and DMA times agree to about 1 us; SHAVE times are bimodal, recorded with every sample. |
| `npu-objdump` inventory | **Verified** on all eight reference blobs (four models, with and without `PERF_COUNT`) and the committed fixture; text and JSON. |
| Fuzz test | **Passes:** 400 cases per blob by default; a 5000 case campaign on each blob passes after D-0077. |
| `check-npu` green locally | **Verified** in `build` (LLVM build tree) and `build-ci` (the packaged LLVM): 54 discovered, 54 passed (3 lit and 15 GoogleTest for npu-objdump, 29 runtime GoogleTest, 4 registration, 2 smoke, 1 bindings). |
| pytest, including `npu` tests | **21 passed, 0 skipped** on this laptop. The CI tool step replayed against `build-ci/bin` with `NPU_REQUIRE_TOOLS=1`: 13 passed. |
| Lints | dash lint clean and self test 8 of 8, `reuse lint` compliant, ruff, black and mypy clean, clang-format clean on the 20 new C++ files. |
| ADRs | 0018 (Level Zero headers and loading), 0019 (runtime), 0020 (objdump parser), 0021 (determinism). |
| Device recovery | Not needed: no timeout or watchdog exit happened in P1. |

## Open questions for the owner

1. Push `phase/v3-p1-hardware-skeleton` and check that CI is green,
   especially the new build-and-test step, which has only been replayed
   locally.
2. The SHAVE cores' two speeds are not explained by public information.
   Whether P5's cost model needs them characterised is a P5 question.
3. The committed fixture `test/ObjDump/Inputs/probe_conv.blob` is compiler
   output for this project's own seeded model, marked MIT in REUSE.toml.
   Confirm that is acceptable, or replace it with a fixture compiled at
   test time.
4. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\oracle_run.py --json experiments\p1\oracle.json
```
