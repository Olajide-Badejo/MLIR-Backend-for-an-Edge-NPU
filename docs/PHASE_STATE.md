<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (N4: the program writer, a small network
and the three tiles; the device run awaits the owner's approval).

## Current phase

**N4, Option 2's fifth phase: compile done, the device run awaits the
owner's approval.** Branch `phase/v3-n4-network`, cut from c053f4a, local
commits only (not pushed). `npu-translate --ovir-to-native
--native-tiles=N` and `npu-compile --backend native --tiles N` write a
chain of FP16 convolutions with bias, channel scale and ReLU, an optional
residual add and FP32 at the boundary, on one to three tiles of the 5010,
every value from a cited rule (ADR 0067). The plans are the program
writer's own: each tile computes its band of output rows from an
overlapping band of input rows. The network is `resnet_block`. The
structure of all three blobs matched the prediction committed before the
writer existed, every difference from Intel's blobs is explained, and
N3's blob is unchanged (5e0263b9). N4 ran nothing on the NPU.

N3 (one convolution on one tile, ADR 0066) merged at 16b239b (PR #40) and
its device run, N3-C, at f5c9b6f (PR #41): the emitter's output equals
Intel's byte for byte on the device. The D-0089 correction merged at
c053f4a (PR #42). N0 merged at 113a8fb, N0-C at 6bbd720, N1 at f85aa02,
N2 at 9c2d723 and N2-C at 2fd65d3 (PR #39).

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 to N4 under `[Unreleased]`.

## Gate (the N4 brief)

| Clause | Status |
|---|---|
| Stage A: the network and Intel's references | **Done** (27d23f4). `resnet_block`, the only DPU and DMA network with N3's layers plus a ReLU, a scale and an add; Intel's references compiled offline with the NPU hidden: the network by default (909b8b43) and with `NPU_TILES=1` (12cba852), `mb_conv` by default (b4bea113) (`experiments/n4/reference.json`). |
| Stage B: the prediction, before any comparison | **Done** (b8477bf, 2026-12-27 13:26:48 UTC; the recorded comparison started at 14:02:31 UTC). |
| Stage C: several layers on one tile | **Done** (5f893c4 the writer, 78c7b93 the comparison). `resnet_block` on one tile: 36 sections, 4 DPU tasks, 13 DMAs, 8 barriers, as predicted; every difference from Intel's one-tile blob explained (channels, the multiply's place, `NTHW`, CMX layout, extents, barriers, the DMA plan). |
| Stage D: one layer on three tiles | **Done** (78c7b93). `mb_conv_c64_h56_k3_f16` on three tiles: 45 sections, 2 DPU tasks a tile, 24 DMAs, 11 barriers, as predicted; the installed blob's 45 sections, weights byte for byte, weight table apart from its weight pointers; bands 19, 18, 19 (PLAN-20, Intel's segmented split where the views allow). |
| Stage E: the network on three tiles | **Done** (78c7b93). 44 sections, 4 DPU tasks a tile, 29 DMAs, 18 barriers, as predicted; every difference from the installed blob explained (halo regions, workload splits, DMA plan, barriers); every task the same as the one-tile blob's on a band of rows. |
| Every value from a cited rule; refusals by name, each a lit test | **Done**. `--ovir-to-native-trace` gives every value's rule; every refusal an `ovir` module can reach is in `invalid-network.mlir`, `invalid.mlir` or `invalid-tiles*.mlir`, the rest in `NetworkTest.cpp`; `ovir_coverage` passes. |
| N3's blob unchanged | **Yes**: 5e0263b9 byte for byte, a test through `npu-compile` (`test_n4_native_compile.py`). |
| New options through `npu-translate` and `npu-compile` | **Done** (73c9d35): `--native-tiles=N`, `--tiles N`. |
| D-0109 | **Open**: the writer splits only the network's input and output DMAs, by its own rule; no public rule gives Intel's split. |
| Stage F: the validator | **Done** (78c7b93). Five checks added to N3's seven; passes on the writer's blobs, N3's and 32 Intel blob files of N1 to N4; fails on a blob mutated against each new check (`test_n4_validate.py`). |
| Stage G: the attended run prepared, dry run only | **Done** (579ace8, f54e9ea). The dry run passed all 18 blob guard checks and listed the 24 calls; nothing ran on the device. |
| Stage H: the records | **Done** (this commit): OPTION2.md, ADR 0067, HARDWARE_NOTES (PLAN-20 cites `splitSegmentedShape`; PLAN-21), PHASE_STATE, CHANGELOG, ENGINEERING_LOG, DEFECT_LOG (D-0110 to D-0112), DESIGN_DECISIONS, docs/README, PIPELINE, ARCHITECTURE; the new emitter files are in `test_ovir_coverage.py`'s tree copy. |
| Default path unchanged | **Yes** (78c7b93, `experiments/n4/default-path.json`): five members give P4's sha256 byte for byte. |
| check-npu in `build` and `build-ci` | **Passes**: 194 of 194 lit tests in each tree (`C:\dev\npu-check.cmd`, the NPU hidden). |
| `pytest -m "not npu"` | **Passes**: 955 passed, 7 skipped, 12 deselected (the `npu` tests), 25 minutes, with the Stage H changes uncommitted, under coverage.py and with the NPU hidden from the process. Python line coverage 51.2 percent locally, floor 39.0. The skips are environmental; the N4 tests that need `C:\dev\n0` ran here and skip in CI with the reason. |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean**: dash lint, reuse lint (2161 of 2161 files), ruff, black, mypy and `mypy --platform linux` (169 files), clang-format 19.1.5 over the tracked `.cpp` and `.h` files; the reachability, dialect, ovir coverage, baseline and README checks pass. |

**The blobs awaiting the owner's approval** (none has run on the device;
all in `C:\dev\n0\work\n4`, never committed):

| Blob | File | sha256 | Bytes | What differs from an Intel-written blob |
|---|---|---|---|---|
| Intel's one-tile network reference | `ref\resnet_block.tiles1.blob` | `12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d` | 36,993 | nothing: the installed compiler wrote it, asked for one tile instead of three |
| The writer's network on one tile | `emit\resnet_block.t1\resnet_block.blob` | `2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca` | 49,152 | the writer's plan: sixteen channels with zero padding where Intel keeps eight in a compressed mode, the multiply in the weight table's scale where Intel folds it into the weights, the output in two halves on both ports (13 DMAs against 10, 8 barriers against 7); and N3's differences: no ticks and the default activity factor in the performance hints, the writer's compiler identity, no OpenVINO container after the ELF |
| The writer's `mb_conv` on three tiles | `emit\mb_conv_c64_h56_k3_f16.t3\mb_conv_c64_h56_k3_f16.blob` | `189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8` | 118,784 | the installed blob's sections, weights and weight table values, but each tile computes its own band of 19, 18 or 19 rows from an overlapping input band, where Intel splits the permute's view, spills to DDR and writes halo regions to the neighbouring tiles (24 DMAs against 26, 11 barriers against 7); and N3's differences |
| The writer's network on three tiles | `emit\resnet_block.t3\resnet_block.blob` | `7fc840d4345856b3f184b21f70552505039693cf805596510a4dbdc3994dc072` | 57,344 | the one-tile plan on bands of 2, 2 and 4 rows, where Intel's plan has halo regions, DDR spills and several workloads per task (29 DMAs against 41, 18 barriers against 11, 12 variants against 15); and N3's differences |

The installed blobs the run starts and ends with are P4's known-good
`resnet_block` (`909b8b4355e7f108f7f10571b8c69a1e5975d8dfcdd631b15693163af586e37c`,
`ref\resnet_block.default.blob`) and `mb_conv_c64_h56_k3_f16`
(`b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3`,
`C:\dev\n0\work\n2\compile\installed`), which have run before and need no
new approval.

**The attended run (N4-C)**, only after the owner approves the four
sha256 values above, from a clean tree, on AC power, with the owner at
the laptop (24 npu-run calls, each under npu-run's timeouts; it stops at
the first failure and prints the recovery steps):

```
.venv\Scripts\python scripts\n4_device_run.py --work C:\dev\n0\work\n4\device-run ^
  --approved 12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d 2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca 189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8 7fc840d4345856b3f184b21f70552505039693cf805596510a4dbdc3994dc072
```

The N3-C approval covered N3's two blobs only; it grants nothing here.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done, with the device run
   (above); N1, hardware notes from the Apache-2.0 sources reviewed
   against blobs, is merged. N2, the hybrid path, is merged, and its
   device run (N2-C) is merged. N3, this project's own emitter for DMA
   and one DPU convolution on one tile, is merged, and its device run
   (N3-C) is merged. N4 (several tiles, barriers across them, a small
   network) is compiled and checked on its branch; its device run waits
   for the owner's approval of four blobs (above). Option 2 releases on
   the 3.x line (decided at N0).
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
- Next free ids: ADR 0068, defect D-0113.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-n4-network` and merge by PR (check `main` first). Then ask the
owner to approve the four sha256 values above and to be at the laptop,
and run the attended command above from a clean tree at the merge. D-0109
stays open. Locally, the N4 checks without the device:

```
.venv\Scripts\python scripts\n4_device_run.py --dry-run --work C:\dev\n0\work\n4\device-run ^
  --approved 12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d 2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca 189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8 7fc840d4345856b3f184b21f70552505039693cf805596510a4dbdc3994dc072
.venv\Scripts\python scripts\n4_compare.py compare --out %TEMP%\n4-comparison.json
.venv\Scripts\python scripts\n4_compare.py default-path --work-dir C:\dev\n0\work\n4\default-check --out %TEMP%\n4-default.json
.venv\Scripts\python -m pytest -m "not npu"
```
