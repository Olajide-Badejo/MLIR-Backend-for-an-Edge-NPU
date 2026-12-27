<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (N2-C, the hybrid blobs on the NPU).

## Current phase

**N2, Option 2's third phase: done, with the device run.** N2 merged to
`main` at 9c2d723 (PR #38). `npu-translate --ovir-to-intel-ie` writes
this project's `ovir` module as Intel's IE dialect text, and
`npu-compile --backend hybrid` has the self-built Intel backend finish
the blob (ADR 0065). For `mb_conv_c64_h56_k3_f16` and `lenet` at `-O0`
the hybrid blob is the installed compiler's apart from the 38 bytes of
`info.compiler.hash`. N2 itself ran nothing on the NPU: the self-built
tools ran with the NPU hidden from their process.

The device run (N2-C) is on branch `phase/v3-n2c-device-run`, cut from
9c2d723, with local commits only. The owner approved running the two
hybrid blobs on the NPU, attended, and they ran on 2026-12-27
(`scripts/n2_device_run.py` at 9c2d723, `experiments/n2/device-run.json`):
for both members and all three seeded inputs the hybrid output is byte
equal to the installed blob's, the installed blob's two runs agree and
pass the reference check, and none of the 18 calls failed. The
prediction (df7237f) is confirmed; ADR 0065 has the addendum.
`docs/OPTION2.md` has the N2 section.

N0 merged at 113a8fb, N0-C (the self-built blob on the NPU, once,
attended) at 6bbd720, N1 at f85aa02, and N2 at 9c2d723.

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0, N1 and N2 under `[Unreleased]`.

## Gate (the N2 brief)

| Clause | Status |
|---|---|
| Stage A: the hand-off level and form, proved with Intel's own IE text | **Done** (7f6281a the script, 5b10feb the result). IE, as text in the custom op form with the network info; the generic form and bytecode are refused, a module without network info crashes `vpux-opt`. |
| Stage B: the prediction, then the emitter and `--backend hybrid` | **Done** (3b87d34 the prediction, 16f89d0 the emitter and backend). Eight ops covered, everything else refused by name; lit tests for every op and refusal. |
| Stage C: both models compiled and compared, every difference explained | **Done** (c3822d9). Both equal to the installed blob apart from `info.compiler.hash`; decoded fields all equal; the IR differences at the IE entry and after the IE passes explained (`lenet`'s six fully connected constants hold the same values). Prediction confirmed 2 of 2. |
| Stage D: whether a run is needed, and the blobs | **Done**. Both blobs are code identical to installed blobs; a run would confirm on the device, and was the owner's call. |
| Stage E: the attended run prepared, dry run only | **Done** (7b469c0 the script and its tests, df7237f the prediction). The dry run passed the guard for both members and listed the 18 calls; nothing ran in N2. |
| Stage F: OPTION2.md, ADR 0065, PHASE_STATE, CHANGELOG, logs, DESIGN_DECISIONS, README, PIPELINE, ARCHITECTURE | **Done** (782728b). |
| N2-C: the device run, with the owner's approval and the owner at the laptop | **Done** (a2f3620 the record, unedited; this commit the docs). Run at 9c2d723 from a clean tree on AC power, dry run first. All checks pass: `no_device_failure`, `deterministic_within_invocation`, and for both members `hybrid_passed` (bitwise, maximum absolute difference 0), `installed_runs_agree` and `installed_within_tolerance` (worst ratio 0.256). Prediction n2-device-run confirmed. |
| Default path unchanged | **Yes** (434e8b1): five members give P4's sha256 byte for byte. |
| check-npu in `build` and `build-ci` | **Passes**: 150 of 150 lit tests in each tree (`build`, then `build-ci`), at 7b469c0; no C++ changed after it. |
| `pytest -m "not npu"` | **Passes**: 833 passed, 7 skipped, 12 deselected (the `npu` tests), 23 minutes, at 434e8b1 with the Stage F changes uncommitted, run with the NPU hidden from the process so that no test could query it. The first run found the ovir coverage test's tree copy missing the IE emitter (10 failures in that file), fixed in ccd53c7; the rerun above includes the fix. The skips are environmental, as at N1. The N2 tests that need `C:\dev\n0` ran here; in CI they skip with the reason. |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean**: dash lint (and its self test), reuse lint (2105 of 2105 files), ruff, black, mypy and `mypy --platform linux` (151 files), clang-format 19.1.5 over the tracked `.cpp` and `.h` files as CI runs it; the reachability, dialect, ovir coverage, baseline and README checks pass. |

**The blobs the owner approved, and that ran** (in
`C:\dev\n0\work\n2\compile`, never committed):

| Member | File | sha256 | Bytes | Code equals installed |
|---|---|---|---|---|
| `mb_conv_c64_h56_k3_f16` | `mb_conv_c64_h56_k3_f16.hybrid.blob` | `000c7d6b2c23db93a7edc77f14ef8d045d6408079eeeb1ce1819a9df2bf13c4e` | 118,913 | yes: byte for byte the N0 blob that ran on 2026-12-26 |
| `lenet` | `lenet.hybrid.blob` | `f25b7aadba9dea33dd733e67beda539f9b45edc10dd59dd98740532c4796088b` | 213,121 | yes, apart from the 38 bytes of `info.compiler.hash` |

**Closed: whether the hybrid blobs may run on the NPU** (N2-C). The owner
approved the two blobs above, and they ran and matched. The approval
covered those two blobs only: every later N phase blob that is to run on
the device needs the owner's own approval first, and runs attended.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done, with the device run
   (above); N1, hardware notes from the Apache-2.0 sources reviewed
   against blobs, is merged. N2, the hybrid path, is merged, and its
   device run (N2-C) is done on its branch (above). N3, this project's own
   emitter for DMA and one DPU convolution on one tile, is next (spec
   Section 19).
   Option 2 releases on the 3.x line (decided at N0). N3 and N4 need the
   owner present.
2. **The cost model's second round** (decided 2026-12-24): improving the
   convolution predictions needs new held out networks, since the 38 are
   used up as a fair test.
3. **The real ImageNet validation set**, optional (spec Sections 6, 19
   and 22).
4. **Upstream reports.** D-0080 is openvinotoolkit/openvino#40750 and
   D-0089 #41576. D-0088 (FP8 FakeConvert) has no issue recorded. D-0093
   and D-0099 were not reported, and after D-0100 they are not compiler
   defects as stated.
5. **The compiler type of the two DRIVER members** (D-0100, ADR 0054):
   revisit with the readmitted configurations and a selection split run
   of each.
6. **The verdict rule on microbenchmarks** (ADR 0060): 15 false changes
   in 91 comparisons of one blob. A band based rule is the next step if a
   verdict ever rests on a microbenchmark.
7. **Quantization loses on three small synthetic graphs**
   (`lenet_batched`, `resnet_block`, `inception_block`); a size threshold
   would be a new policy.
8. **That the 5010 is VPUNN's `NPU_5_0`** is still an assumption (ADR
   0047).
9. **The C++ coverage route** (ADR 0043): the floor is local only.
10. **Energy** needs an NPU power domain readable without elevation (ADR
    0042).
11. **What drives the NPU's clock**: the settle is measured, not
    explained (`docs/MEASUREMENT.md`).
12. **The torchvision weights' licence** (ADR 0030).
13. **The regression check's device time band can go red under sustained
    load.** It happened once, in the orchestrator's full pytest run at
    4f41792: same blob, both sessions out of band, and a pass when the
    test ran alone. Find out what changes the NPU's clock after long load
    (see item 11) before relying on that test in a long run.

## What the next phase starts from

- `npu-compile --level O0|O1|O2` builds any member; the INT8 headline is
  `experiments/p7/headline.json` and the mixed precision policy
  `experiments/p8/mixed_precision/policy.json`.
- Every INT8 build goes through `scripts/int8_guard.py` first, a QDQ
  member included (`--members mb_qdq_...`); `--stage presence` separates
  a pair inert at the guard's inputs from one that is not in the blob.
- Intel's compiler, self-built, is in `C:\dev\n0\src\openvino\bin\intel64\Release`
  (`openvino_intel_npu_compiler.dll`, `vpux-opt.exe`, `vpux-translate.exe`);
  `scripts/n0_reproduce.py` runs it beside the installed OpenVINO with the
  NPU hidden. `scripts/n0_device_run.py` is the guarded, attended device
  run of a self-built blob beside the installed one; its guard refuses any
  difference outside `info.compiler.hash`.
- `npu-objdump --decode` reads a 5010 blob's descriptors, symbols,
  relocations and CMX layout; `docs/HARDWARE_NOTES.md` says what each
  field means and where it comes from. `scripts/n1_compiler_view.py` gives
  the compiler's own view of a member and `scripts/n1_crosscheck.py`
  checks the notes and the decoder against it (the N1 work lives in
  `C:\dev\n0\work\n1`).
- `npu-compile --backend hybrid` compiles a model through the IE emitter
  and the self-built Intel backend; `scripts/n2_hybrid.py` compares it
  with the installed compiler and `scripts/n2_device_run.py` is the
  guarded, attended device run of hybrid blobs (the N2 work lives in
  `C:\dev\n0\work\n2`).
- Next free ids: ADR 0066, defect D-0107.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-n2c-device-run` and merge by PR (check `main` first). Next is
N3 (spec Section 19: this project's own emitter for DMA plus one DPU
convolution on one tile, output matching the reference), which needs a
brief and the owner present. Locally, the N2 checks without the device:

```
.venv\Scripts\python scripts\n2_device_run.py --blobs C:\dev\n0\work\n2\compile --work %TEMP%\n2-device-run ^
  --approved 000c7d6b2c23db93a7edc77f14ef8d045d6408079eeeb1ce1819a9df2bf13c4e f25b7aadba9dea33dd733e67beda539f9b45edc10dd59dd98740532c4796088b ^
  --dry-run
.venv\Scripts\python scripts\n2_hybrid.py compile --work-dir C:\dev\n0\work\n2\compile-check --out %TEMP%\n2-hybrid.json
.venv\Scripts\python scripts\n2_hybrid.py default-path --work-dir C:\dev\n0\work\n2\default-check --out %TEMP%\n2-default.json
.venv\Scripts\python -m pytest -m "not npu"
```
