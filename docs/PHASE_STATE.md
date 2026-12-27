<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (N4-C done: the second attended run passed
with the fixed three-tile blobs; Option 2's planned phases N0 to N4 are
done; the release of 3.1.0 is the owner's decision).

## Current phase

**N4-C done: N4's attended device run, completed by a second run with the
fixed three-tile blobs, which passed all 24 calls. N4's gate, a small
network runs natively, is met, and Option 2's planned phases, N0 to N4,
are done.** Branch `phase/v3-n4c2-device-run`, cut from 40504c0 (N4-C's
offline work merged, PR #44), local commits only (not pushed); the
orchestrator merges it.

- **The first run** (`experiments/n4/device-run.json`, f392fa3b, committed
  unedited at 25516b1): calls 1 to 12 passed; call 13, the writer's
  `mb_conv` on three tiles (189463a6), lost the device
  (`ZE_RESULT_ERROR_DEVICE_LOST` after about 61 s). The device came back
  without intervention and the health check passed.
- **The fault** (D-0113, HARDWARE_NOTES PLAN-22), found offline: the
  writer's variants told the IDU to read their output's rows where the
  public rule makes them read the input rows the output needs. Fixed for
  both writers (1ab2908); the validator's `idu_workloads` checks it.
- **The second run** (`experiments/n4/device-run-2.json`, sha256
  `e4d02ab69ee6c1158e7ef7429c207f02c3425072a193a6e8bb4f4c681f30833a`,
  committed unedited): 2026-12-27 from 19:32:45 UTC at 40504c0, the owner
  present and the two fixed blobs approved. All 24 calls passed. The
  writer's `mb_conv` on three tiles (ca7f3cfe) is bit for bit the
  installed blob on every seed, and its network on three tiles (716b4aa0)
  bit for bit its one-tile network; every output is within tolerance; the
  N4-C calls reproduce; the three time ratios are inside their brackets
  (0.684, 0.824, 1.219), and the writer's `mb_conv` on three tiles was
  faster than the installed blob in this run (86.3 to 87.1 us against
  installed readings of 103 to 142), with only 2 timed runs a call and
  the installed blob's time moving within the run.
- **D-0113 isolated:** the fixed `mb_conv` blob differs from the blob that
  lost the device in three `workload_size_y` fields only and ran cleanly,
  so those fields caused the device loss.
- **Predictions:** `n4c-device-run` (2ae11b1) is answered in full and
  holds. `n4-multi-tile-network` (b8477bf) stays falsified by the first
  run's device failure; its items left open there are answered by the
  second run with the fixed blobs in place of the ones it named, and hold.

N4-C's offline work merged at 40504c0 (PR #44). N4 merged at 5aad3ae (PR
#43). N3 merged at 16b239b (PR #40) and N3-C at f5c9b6f (PR #41). The
D-0089 correction merged at c053f4a (PR #42). N0 merged at 113a8fb, N0-C
at 6bbd720, N1 at f85aa02, N2 at 9c2d723 and N2-C at 2fd65d3 (PR #39).

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 to N4-C under `[Unreleased]`. Whether to release
Option 2 now as 3.1.0 is the owner's decision (next command).

## Gate (N4-C's second run)

| Clause | Status |
|---|---|
| The record committed alone, unedited | **Done** (8bf34c5): `experiments/n4/device-run-2.json`, sha256 `e4d02ab69ee6c1158e7ef7429c207f02c3425072a193a6e8bb4f4c681f30833a`, staged and committed byte for byte. |
| The run's required checks | **All pass**: all_within_tolerance, installed_runs_agree, mb_conv_native_t3_equals_installed, resnet_native_t3_equals_native_t1, resnet_native_t1_and_one_tile_within_tolerance, resnet_native_t3_and_installed_within_tolerance, no_device_failure, deterministic_within_invocation; `passed` true. |
| The recorded comparisons | resnet_native_t1_equals_one_tile false (as predicted: the multiply's place differs), resnet_one_tile_equals_installed true, reproduces_n4c true. |
| The prediction `n4c-device-run` | **Answered in full, holds** (committed at 2ae11b1, an ancestor of the run's commit 40504c0). |
| D-0113 | **Resolved and isolated on the device** (`docs/DEFECT_LOG.md`). |
| N4's spec gate: a small network runs natively | **Met**: `resnet_block` on one tile and on three, from this project's blobs, within tolerance of Intel's and bit for bit between one tile and three. |
| The records | **Done** (this commit): OPTION2 (the second run, N4's gate, Option 2's phases done), ADR 0067 addendum, DEFECT_LOG (D-0113), HARDWARE_NOTES (PLAN-20 and PLAN-22 statuses), PHASE_STATE, CHANGELOG, ENGINEERING_LOG, README's Option 2 limitation. |
| Lints and checks | **Clean**: dash lint and its self test (10 of 10 expectations), reuse lint, ruff, black, mypy and `mypy --platform linux` (173 files), `readme_measured.py --check`. |
| The device-run tests | **Pass**: 79 passed with the NPU hidden from the process (`test_n0_device_run`, `test_n2_device_run`, `test_n3_device_run`, `test_n4_device_run`, `test_n4c_device_run`, `test_n4_partial_eval`, `test_n1_crosscheck`, `test_release`, `test_predictions`, the last of which checks that no prediction file was edited after it landed). Nothing ran on the NPU. |

**The approvals, closed.** Every approval of an N phase covered only the
blobs it named, by sha256, and none carries over to any other blob. The
second N4-C run ran again two blobs that had run cleanly in the first
(12cba852, 2059872b), which its guard required by sha256, and the owner
approved only the two fixed blobs for it:

| Run | Blobs approved | Outcome |
|---|---|---|
| N0-C | the self-built `mb_conv` blob | ran, outputs equal to the installed blob's |
| N2-C | the two hybrid blobs (000c7d6b, f25b7aad) | ran, outputs equal to the installed blobs' |
| N3-C | Intel's one-tile reference (589dcca0), the emitter's blob (5e0263b9) | ran, outputs equal bit for bit |
| N4-C, first run | Intel's one-tile network (12cba852), the writer's one-tile network (2059872b), `mb_conv` on three tiles (189463a6), the network on three tiles (7fc840d4) | the first two ran cleanly; 189463a6 lost the device (D-0113); 7fc840d4 never ran |
| N4-C, second run | the fixed `mb_conv` on three tiles (ca7f3cfe), the fixed network on three tiles (716b4aa0) | ran, all 24 calls passed |

No blob awaits approval. 189463a6 and 7fc840d4 are superseded and must
not run.

## After the release

The open questions, turned into the post-release list:

1. **Option 2's release.** Its planned phases, N0 to N4, are done, each
   with its attended device run (above): Intel's compiler built and its
   blob reproduced, the hardware notes and the decoder, the hybrid path,
   this project's own emitter for one convolution on one tile, and its
   program writer for a small network and the three tiles. The owner
   decides whether to release it as 3.1.0 (the 3.x line, decided at N0).
   Open within Option 2: D-0109 (Intel's DMA split is not reproduced),
   why the driver's wait in N4-C took 61 s, and everything the writer
   refuses by name (INT8, SHAVE tasks, depthwise convolutions, pooling, a
   stride above 1, barrier and CMX reuse); any later N phase needs its
   own brief and its own approvals.
2. **The cost model's second round** (decided 2026-12-24): improving the
   convolution predictions needs new held out networks, since the 38 are
   used up as a fair test.
3. **The real ImageNet validation set**, optional (spec Sections 6, 19
   and 22).
4. **Upstream reports.** D-0080 is openvinotoolkit/openvino#40750 and
   D-0089 #41576, its record corrected on 2026-12-27 after the upstream
   trace (no reported result affected). D-0088 (FP8 FakeConvert) has no issue recorded. D-0093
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
- `npu-compile --backend native` and `npu-translate --ovir-to-native`
  write one FP16 convolution for one tile (ADR 0066);
  `scripts/n3_validate.py` checks any 5010 blob statically,
  `scripts/n3_compare.py` compares a native blob with Intel's, and
  `scripts/n3_device_run.py` is the guarded, attended device run (the N3
  work lives in `C:\dev\n0\work\n3`).
- `npu-compile --backend native --tiles N` and `npu-translate
  --ovir-to-native --native-tiles=N` write a small network or a split
  over one to three tiles (ADR 0067); `scripts/n4_validate.py` checks
  programs over several tiles, `scripts/n4_compare.py` compares with
  Intel's references, and `scripts/n4_device_run.py` is the guarded,
  attended device run (the N4 work lives in `C:\dev\n0\work\n4`).
- `scripts/n4_partial_eval.py` evaluates the completed calls of a partial
  device record offline from its run directories, refusing any output or
  input that is not the one recorded; `scripts/n4c_device_run.py` is the
  second attended run with the fixed three-tile blobs (the N4-C work
  lives in `C:\dev\n0\work\n4\fix`, `n4c` and `device-run-2`). The
  validator's `idu_workloads` checks every variant's IDU workload against
  the input its output needs (PLAN-22).
- Next free ids: ADR 0068, defect D-0114.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-n4c2-device-run` and merge by PR (check `main` first). Then ask
the owner whether to release Option 2 as 3.1.0; if so, the release
follows `docs/RELEASE.md` on the 3.x line. After that, the post-release
list above: the cost model's second round, the optional real ImageNet
step and the rest. Locally, the checks without the device:

```
.venv\Scripts\python -m pytest -m "not npu" test/Python/test_n4c_device_run.py test/Python/test_n4_device_run.py test/Python/test_predictions.py
.venv\Scripts\python scripts\readme_measured.py --check
.venv\Scripts\python -m pytest -m "not npu"
```
