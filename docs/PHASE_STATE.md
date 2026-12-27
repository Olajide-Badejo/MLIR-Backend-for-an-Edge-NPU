<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (D-0089 corrected, and the study of
what the corrected finding touches).

## Current phase

**N3, Option 2's fourth phase: done, with the device run.** N3 merged to
`main` at 16b239b (PR #40). `npu-translate --ovir-to-native` and the
opt-in `npu-compile --backend native` write one FP16 convolution for one
tile of the 5010 as the ELF the driver loads, every value from a cited
rule of Intel's public sources (ADR 0066). For `mb_conv_c64_h56_k3_f16`
the emitter's blob has the 37 sections of Intel's one-tile reference and
every decoded field, symbol and relocation; the 93 differing bytes are
the ticks and activity factor in `perf.metrics` (53) and
`info.compiler.hash` (40), all explained, and none outside them. N3
itself ran nothing on the NPU.

The device run (N3-C) merged to `main` at f5c9b6f (PR #41). The owner approved running the two N3
blobs on the NPU, attended, and they ran on 2026-12-27
(`scripts/n3_device_run.py` at 16b239b, `experiments/n3/device-run.json`):
for all three seeded inputs the emitter's output is byte equal to the
one-tile reference's and the installed blob's, every output passes the
reference check, and none of the 12 calls failed. Both timing brackets
held, on thin timing evidence (2 timed runs per call, the installed blob
itself moving by about a quarter between its passes). The prediction
(d877ec0) is answered in full; ADR 0066 has the addendum.
`docs/OPTION2.md` has the N3 section.

N0 merged at 113a8fb, N0-C at 6bbd720, N1 at f85aa02, N2 at 9c2d723,
N2-C (the hybrid blobs on the NPU) at 2fd65d3 (PR #39), N3 at 16b239b
(PR #40) and N3-C at f5c9b6f (PR #41).

**Closed: correct D-0089** (branch `phase/v3-d0089-correction`, cut
from f5c9b6f, local commits only). The record now says what the upstream
trace found in Intel's source at 2504676: with NNCF's per kernel column
limits the per channel ranges are lost, and with one range per output
channel on a float constant SplitFakeQuant's legacy branch drops the
weight quantizer, so the attribution study's third column ran
unquantized depthwise weights. The impact study
(`experiments/p7/nncf/d0089-impact.json`, prediction
`experiments/predictions/d0089-impact.md`, offline, the NPU hidden)
finds the branch firing 17, 11 and 16 times in the reduced NNCF models
and never in NNCF's `resnet18` or the 62 INT8 IRs of this project's own,
whose quantized contractions all reach the DPU with quantized weights.
No reported result is affected and no defect is opened; D-0089 stays
open, upstream, reported. ADR 0055 has the addendum.

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 to N3 under `[Unreleased]`.

## Gate (the N3 brief)

| Clause | Status |
|---|---|
| Stage A: Intel's one-tile reference | **Done** (832257e). The installed compiler with `NPU_TILES=1`, offline, deterministic; the self-built compiler with `num-of-dpu-groups=1` gives the same ELF apart from the hash, and its IR is the plan (`experiments/n3/reference-compile.json`). |
| Stage B: the ELF writer | **Done** (832257e). `lib/Target/NPUNative/Elf.cpp`; `npu-objdump --round-trip` gives 86 Intel blobs back byte for byte. |
| Stage C: the prediction, before the emitter | **Done** (d877ec0). |
| Stage D: the emitter and `--backend native` | **Done** (6a5384d). Every field by register and field name through `NPU5010Registers.inc`, every value traced with its rule; every refusal a lit test. |
| Stage E: the comparison, the validator, the other layers | **Done** (d8d82a6 the scripts, 61aed94 the records). 93 bytes differ, all explained; 0 outside `perf.metrics` and the hash; 0 field differences. The validator passes on the emitter's blob and 23 Intel blobs, and fails on a blob broken against each of its seven checks. At three other layers Intel's plan differs (D-0109). |
| Stage F: the attended run prepared, dry run only | **Done** (d8d82a6). The dry run at 61aed94 passed all 12 guard checks and listed the 12 calls; nothing ran on the device. |
| Stage G: OPTION2.md, ADR 0066, HARDWARE_NOTES, PHASE_STATE, CHANGELOG, logs, DESIGN_DECISIONS, README, PIPELINE, ARCHITECTURE | **Done** (3cabcc0). |
| N3-C: the device run, with the owner's approval and the owner at the laptop | **Done** (c1009ee the record, unedited; this commit the docs). Run at 16b239b from a clean tree on AC power. All checks pass: `native_equals_one_tile`, `all_within_tolerance` (worst ratio 0.187), `installed_runs_agree`, `no_device_failure`, `deterministic_within_invocation`; recorded, both true: `native_equals_installed`, `one_tile_equals_installed`. Timing: emitter over one-tile 0.995 in [0.95, 1.05], one-tile over installed 1.14 in [1.0, 3.0] (point 1.5), on 2 timed runs per call. Prediction n3-native-emitter answered in full. |
| Default path unchanged | **Yes** (61aed94, `experiments/n3/default-path.json`): five members give P4's sha256 byte for byte. |
| check-npu in `build` and `build-ci` | **Passes**: 176 of 176 lit tests in each tree, at 61aed94; no C++ changed after it. |
| `pytest -m "not npu"` | **Passes**: 877 passed, 7 skipped, 12 deselected (the `npu` tests), 24 minutes, at b5a8bd6 with the Stage G changes uncommitted, under coverage.py and with the NPU hidden from the process. The first run found the ovir coverage test's tree copy missing the native emitter (11 failures in that file), fixed in b5a8bd6, as at N2. Python line coverage 49.5 percent locally, floor 39.0. The skips are environmental; the N3 tests that need `C:\dev\n0` ran here and skip in CI with the reason. |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean** with the Stage G changes: dash lint (and its self test), reuse lint (2134 of 2134 files), ruff, black, mypy and `mypy --platform linux` (159 files), clang-format 19.1.5 over the tracked `.cpp` and `.h` files; the reachability, dialect, ovir coverage, baseline and README checks pass. |

**The blobs the owner approved, and that ran** (never committed):

| Blob | File | sha256 | Bytes | What differs from an Intel-written blob |
|---|---|---|---|---|
| Intel's one-tile reference | `C:\dev\n0\work\n3\ref\conv.tiles1.blob` | `589dcca09742d032760d11168251f2ffc5eaf0c3ff2ed3ddc93b59dc8d5bb7fd` | 110,721 | nothing: the installed compiler wrote it, asked for one tile instead of three |
| The emitter's blob | `C:\dev\n0\work\n3\emit\mb_conv_c64_h56_k3_f16.blob` | `5e0263b99e7df9f0deb1202bde1631209a32abe5040e4cfb80af86a8078c4436` | 110,592 | no ticks and the default activity factor in the performance hints, the emitter's compiler identity, and no OpenVINO container after the ELF |

The installed blob the run started and ended with is P4's known-good
`mb_conv_c64_h56_k3_f16` at `-O0` (sha256 `b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3`),
which had run before and needed no new approval.

**Closed: whether the N3 blobs may run on the NPU** (N3-C). The owner
approved the two blobs above, and they ran and matched. The approval
covered those two blobs only: every later N phase blob that is to run on
the device needs the owner's own approval first, and runs attended.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done, with the device run
   (above); N1, hardware notes from the Apache-2.0 sources reviewed
   against blobs, is merged. N2, the hybrid path, is merged, and its
   device run (N2-C) is merged. N3, this project's own emitter for DMA
   and one DPU convolution on one tile, is merged, and its device run
   (N3-C) is merged. N4 is next (spec Section 19:
   several tiles, barriers across them, a small network). Option 2
   releases on the 3.x line (decided at N0). N4 needs the owner present,
   and each of its blobs the owner's approval by sha256.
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
- Next free ids: ADR 0067, defect D-0110.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-d0089-correction` and merge by PR (check `main` first). Next is
N4 (spec Section 19: several tiles, the barriers between them, a small
network), which needs a brief, the owner present and the owner's
approval of each blob's sha256 before it runs. D-0109 stays open: only
the reference layer has run. Locally, the N3 checks without the device:

```
.venv\Scripts\python scripts\n3_device_run.py --dry-run --work %TEMP%\n3-device-run ^
  --approved 589dcca09742d032760d11168251f2ffc5eaf0c3ff2ed3ddc93b59dc8d5bb7fd 5e0263b99e7df9f0deb1202bde1631209a32abe5040e4cfb80af86a8078c4436
.venv\Scripts\python scripts\n3_compare.py compare --native C:\dev\n0\work\n3\emit\mb_conv_c64_h56_k3_f16.blob ^
  --reference C:\dev\n0\work\n3\ref\conv.tiles1.blob --out %TEMP%\n3-comparison.json
.venv\Scripts\python scripts\n3_compare.py default-path --work-dir C:\dev\n0\work\n3\default-check --out %TEMP%\n3-default.json
.venv\Scripts\python -m pytest -m "not npu"
```
