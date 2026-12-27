<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (N4-C: the attended run lost the device on
the first three-tile blob; D-0113 found offline and fixed; the second
attended run awaits the owner's approval).

## Current phase

**N4-C, N4's attended device run: calls 1 to 12 passed, call 13 lost the
device, the fault is fixed offline, and the second attended run awaits
the owner's approval.** Branch `phase/v3-n4c-device-run`, cut from
5aad3ae (N4 merged, PR #43), local commits only (not pushed).

- **The run.** With the owner's approval of N4's four sha256 values and
  the owner at the laptop, `scripts/n4_device_run.py` ran the installed
  blobs, Intel's one-tile network reference and the writer's one-tile
  network (calls 1 to 12, all within tolerance). Call 13, the writer's
  `mb_conv` on three tiles (189463a6), seed 20261223, ended with
  `ZE_RESULT_ERROR_DEVICE_LOST` from the wait of its first execution,
  about 61 s after it started (npu-run's own timeout is 10 s). The device
  came back without intervention and the health check passed. The
  partial record is committed unedited (25516b1, sha256 f392fa3b...) and
  evaluated offline (dfce934, `experiments/n4/device-run-partial-eval.json`).
  The prediction `n4-multi-tile-network` is falsified.
- **The fault** (D-0113, HARDWARE_NOTES PLAN-22): the writer's variants
  told the IDU to read their output's rows (19, 18, 19 on the three tiles)
  where the public rule makes them read the input rows the output needs
  (20 each). N3's emitter had the same confusion, harmless for its layer.
  Both take the range from one rule now (1ab2908), and the validator's
  `idu_workloads` check fails on both of N4's three-tile blobs and passes
  on 32 Intel blob files, N3's and the fixed blobs. That this fault lost
  the device is the likeliest reading, not a shown one.
- **The second attended run, prepared.** The prediction
  (`experiments/predictions/n4c-device-run.md`, 2ae11b1, 17:19:24 UTC)
  came before the fixed blobs were compared (17:20:03 UTC); its structure
  half holds (`experiments/n4/fixed-blobs.json`). `scripts/n4c_device_run.py`
  repeats N4's run with the two fixed blobs; only its dry run ran.

N4 (a small network and the three tiles, ADR 0067) merged at 5aad3ae (PR
#43). N3 merged at 16b239b (PR #40) and N3-C at f5c9b6f (PR #41). The
D-0089 correction merged at c053f4a (PR #42). N0 merged at 113a8fb, N0-C
at 6bbd720, N1 at f85aa02, N2 at 9c2d723 and N2-C at 2fd65d3 (PR #39).

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 to N4-C under `[Unreleased]`.

## Gate (the N4-C brief, `tasks/v3-N4-C-device-lost.md`)

| Clause | Status |
|---|---|
| Step 1: the partial record committed alone, unedited | **Done** (25516b1): `experiments/n4/device-run.json`, sha256 `f392fa3b497002176e22383973ed337595d15162d29d0c6faf48bfbf2310ccf2`. |
| Step 2: the completed calls evaluated offline | **Done** (75ab222 the tool, dfce934 the record): 12 calls, every output within tolerance and its sha256 the record's, the inputs reproduced byte for byte; two prediction items answered (both hold), one falsified, five unanswered. |
| Step 3: the fault found statically, fixed, a validator check with mutation tests, D-0113 | **Done** (1ab2908). The IDU workload rule (PLAN-22); `inputForOutput` in `Encoding.h` for both writers; `idu_workloads` with two mutation tests and a test on the failed blob; unit and lit tests of both writers. Which wait: the warm-up execution's `zeEventHostSynchronize`. Why 61 s and not 10 s: not in npu-run's source or any public source (the driver returned `DEVICE_LOST`, not `NOT_READY`); recorded as not known. |
| Step 4: the prediction before the fixed blobs are compared | **Done** (2ae11b1, 2026-12-27 17:19:24 UTC; the comparison started at 17:20:03 UTC, 72806b5). |
| Step 5: the next run prepared, dry run only | **Done** (884aae2). `scripts/n4c_device_run.py`, a new work directory (`C:\dev\n0\work\n4\device-run-2`); the dry run passed all 23 guard checks and listed the 24 calls; nothing ran on the device. |
| Step 6: the records | **Done** (this commit): DEFECT_LOG (D-0113), OPTION2 (the N4-C section, the second run, the recovery note), ADR 0067 addendum, HARDWARE_NOTES (VAR-05 and VAR-06 restated, PLAN-22), PHASE_STATE, CHANGELOG, ENGINEERING_LOG; `scripts/n2_device_run.py`'s recovery step 2. |
| The validator passes on Intel's blobs and fails on the failed blob | **Yes** (`experiments/n4/validator.json`: 36 blobs, the fixed three, N3's and 32 Intel files, all pass; `test_n4_validate.py`: 189463a6 fails `idu_workloads` only, on its three variants). |
| N3's blob and the writer's one-tile blob unchanged | **Yes**: 5e0263b9 and 2059872b byte for byte (`test_n4_native_compile.py`, `experiments/n4/fixed-blobs.json`). |
| Default path unchanged | **Yes** (cab454d, `experiments/n4/default-path-n4c.json`): five members give P4's sha256 byte for byte, from a clean tree. |
| check-npu in `build` and `build-ci` | **Passes**: 196 of 196 lit tests in each tree (`C:\dev\npu-check.cmd`, the NPU hidden), with the IDU checks added to `network.mlir`. |
| `pytest -m "not npu"` | **Passes**: 973 passed, 7 skipped, 12 deselected (the `npu` tests), 25 minutes, with the step 6 records uncommitted and the NPU hidden from the process. The skips are environmental (the suite's export stack, timm, torchvision and Pillow not installed; the dialect references in `build` older than their ODS source). |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean**: dash lint, reuse lint (2171 of 2171 files), ruff, black, mypy and `mypy --platform linux` (173 files), clang-format 19.1.5 over the tracked `.cpp` and `.h` files; the reachability, dialect, ovir coverage, baseline, README and register table (`n1_register_tables.py --check`) checks pass. |

**The blobs awaiting the owner's approval** (neither has run on the
device; both in `C:\dev\n0\work\n4\fix\emit`, never committed):

| Blob | File | sha256 | Bytes | How it differs from Intel's three-tile blob | How it differs from the blob it replaces |
|---|---|---|---|---|---|
| The writer's `mb_conv` on three tiles, fixed | `mb_conv_c64_h56_k3_f16.t3\mb_conv_c64_h56_k3_f16.blob` | `ca7f3cfea904d3ebed6ce65db85bd19a56ab25a4ed57d2fdeb981298c8733d59` | 118,784 | the installed blob's 45 sections, weights byte for byte and weight table values apart from the weight pointers; each tile computes its band of 19, 18 or 19 output rows from its own 20 input rows, where Intel splits the permute's view, spills to DDR and writes halo regions (24 DMAs against 26, 11 barriers against 7); and N3's differences (performance hints, compiler identity, no OpenVINO container) | from 189463a6, which lost the device: `workload_size_y` of each tile's convolution variant, 19, 18, 19 to 20, 20, 20 (6 bytes); nothing else |
| The writer's network on three tiles, fixed | `resnet_block.t3\resnet_block.blob` | `716b4aa0fb7d48ead5319c96afe4789458929cbc0787387c8b7ec8b92bbc6bd0` | 57,344 | the one-tile plan on bands of 2, 2 and 4 output rows, where Intel has halo regions, DDR spills and several workloads per task (29 DMAs against 41, 18 barriers against 11, 12 variants against 15); and N3's differences | from 7fc840d4, which never ran: `workload_size_y` of both convolutions on each tile, 3 and 2 to 4 and 3, 4 and 2 to 6 and 4, 5 and 4 to 6 and 5 (8 bytes); nothing else |

The blobs that ran cleanly in N4-C need no new approval; the guard
requires their sha256 and that all three of their seeds completed in the
partial record: Intel's one-tile network reference
(`12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d`,
`C:\dev\n0\work\n4\ref\resnet_block.tiles1.blob`) and the writer's
one-tile network
(`2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca`,
unchanged by the fix, `fix\emit\resnet_block.t1\resnet_block.blob`). The
installed blobs the run starts and ends with are P4's known-good
`resnet_block` (`909b8b4355e7f108f7f10571b8c69a1e5975d8dfcdd631b15693163af586e37c`)
and `mb_conv_c64_h56_k3_f16`
(`b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3`).

**The second attended run**, only after the owner approves the two
sha256 values above, from a clean tree, on AC power, with the owner at
the laptop (24 npu-run calls in N4's order, each under npu-run's
timeouts; it stops at the first failure, prints the recovery steps and
writes `experiments/n4/device-run-2.json`):

```
.venv\Scripts\python scripts\n4c_device_run.py --work C:\dev\n0\work\n4\device-run-2 ^
  --approved ca7f3cfea904d3ebed6ce65db85bd19a56ab25a4ed57d2fdeb981298c8733d59 716b4aa0fb7d48ead5319c96afe4789458929cbc0787387c8b7ec8b92bbc6bd0
```

If the fixed `mb_conv` blob loses the device again, D-0113 was not the
whole cause: stop, follow the recovery steps (`docs/OPTION2.md`; the
driver may reset the device on its own, so check Device Manager first),
and investigate offline again. The N4-C approval covered N4's four blobs
only; it grants nothing for the two fixed blobs.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done, with the device run
   (above); N1, hardware notes from the Apache-2.0 sources reviewed
   against blobs, is merged. N2, the hybrid path, is merged, and its
   device run (N2-C) is merged. N3, this project's own emitter for DMA
   and one DPU convolution on one tile, is merged, and its device run
   (N3-C) is merged. N4 (several tiles, barriers across them, a small
   network) is merged. Its device run, N4-C, ran the one-tile network
   cleanly and lost the device on the first three-tile blob; the fault
   (D-0113) is fixed on its branch, and the second attended run waits for
   the owner's approval of two blobs (above). Option 2 releases on the
   3.x line (decided at N0).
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
`phase/v3-n4c-device-run` and merge by PR (check `main` first). Then ask
the owner to approve the two sha256 values above (ca7f3cfe..., the fixed
`mb_conv` on three tiles, and 716b4aa0..., the fixed network on three
tiles) and to be at the laptop, and run the attended command above from
a clean tree at the merge. D-0109 stays open; D-0113 is fixed, and the
second run tests whether it was the cause. Locally, the N4-C checks
without the device:

```
.venv\Scripts\python scripts\n4c_device_run.py --dry-run --work C:\dev\n0\work\n4\device-run-2 ^
  --approved ca7f3cfea904d3ebed6ce65db85bd19a56ab25a4ed57d2fdeb981298c8733d59 716b4aa0fb7d48ead5319c96afe4789458929cbc0787387c8b7ec8b92bbc6bd0
.venv\Scripts\python scripts\n4_partial_eval.py --work C:\dev\n0\work\n4\device-run --eval-work %TEMP%\n4-partial --out %TEMP%\n4-partial-eval.json
.venv\Scripts\python scripts\n4_compare.py fixed --emit-dir C:\dev\n0\work\n4\fix\emit --out %TEMP%\n4-fixed.json
.venv\Scripts\python -m pytest -m "not npu"
```
