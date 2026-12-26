<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-26 (N1, the hardware notes).

## Current phase

**N1, Option 2's second phase: done, pending the orchestrator's review.**
Branch `phase/v3-n1-hardware-notes`, cut from the N0-C merge (6bbd720),
local commits only. `docs/HARDWARE_NOTES.md` describes how Intel's public
compiler programs the NPU 5010 for single-layer networks, from the
Apache-2.0 sources only; `npu-objdump --decode` decodes those structures
(ADR 0064); the cross-check against seven members' blobs agrees on every
decoded field, every fact is checked on all seven, and two notes were
corrected with their evidence (D-0104, D-0105). N1 ran nothing on the
NPU: it compiled only, and the self-built tools ran with the NPU hidden
from their process. `docs/OPTION2.md` has the N1 section.

N0 merged at 113a8fb and N0-C (the self-built blob on the NPU, once,
attended) at 6bbd720.

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 and N1 under `[Unreleased]`.

## Gate (the N1 brief)

| Clause | Status |
|---|---|
| Stage A: the compiler's own view of a blob, and how to produce it | **Done** (c3394cb the tools, 272b14d the result). `vpux-translate --import-IE`, `vpux-opt --default-hw-mode --lower-VPUIP-to-ELF` (FWLM_V1_PAGES, ALL_BARRIER_DMAS_SCHEDULED) printing the IR before `convert-VPUASM-to-NPUReg50XX`, `vpux-translate --export-ELF`, the NPU hidden; the ELF equals each installed blob apart from the hash and the plugin trailer. `descriptor_view.exe` reads the descriptor hex with Intel's generated classes. |
| Stage B: a prediction, then the seven members compiled by both compilers | **Done** (e879bf4 the prediction, 2d42f28 `--names`, 20bd7a3 the result). All seven agree apart from `info.compiler.hash`; prediction confirmed 7 of 7. |
| Stage C: the notes, every fact cited, committed unchecked | **Done** (34d1446). 57 facts, 454 generated field rows; the facts that pass through the eleven files are marked. |
| Stage D: the decoder in npu-objdump, ADR 0064 | **Done** (5e3fe82). |
| Stage E: the cross-check, every disagreement resolved, statuses set, tests | **Done** (3c193c4 the script, 39c7fe4 and 2d9bef3 the two corrections, e1a76d7 the result, 37531ef the pytest). 33,999 field values, zero mismatches; 57 facts checked on all seven; 153 field rows checked, 301 not exercised, none not explained. |
| Stage F: OPTION2.md, PHASE_STATE, CHANGELOG, logs, DESIGN_DECISIONS, README | **Done** (this commit). |
| check-npu in `build` and `build-ci` | **Passes**: 147 of 147 lit tests in each tree (`build`, then `build-ci`), at 37531ef with the Stage F docs uncommitted (no C++ changed after 5e3fe82). |
| `pytest -m "not npu"` | **Passes**: 795 passed, 7 skipped, 12 deselected (the `npu` tests), 22 minutes, at 37531ef with the Stage F docs uncommitted. The skips are environmental: five need the optional suite stack of `requirements-suite.txt` and two the dialect reference pages in `build`, which `check-npu` does not regenerate. The N1 tests that need `C:\dev\n0` ran here; in CI they skip with the reason. |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean**: dash lint (and its self test), reuse lint (2088 of 2088 files), ruff, black, mypy and `mypy --platform linux` (146 files), clang-format 19.1.5 over the tracked `.cpp` and `.h` files as CI runs it. |

**Closed: whether a self-built blob may run on the NPU** (N0-C). The owner
approved one blob, the self-built `mb_conv_c64_h56_k3_f16` at `-O0`, and
it ran and matched. The approval covered that blob only: every later N
phase blob that is to run on the device needs the owner's own approval
first, and runs attended. N1 ran none.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done, with the device run
   (above); N1, hardware notes from the Apache-2.0 sources reviewed
   against blobs, is done on its branch (above). N2, the hybrid path, is
   next once N1 merges (spec Section 19).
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
- Next free ids: ADR 0065, defect D-0106.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-n1-hardware-notes` and merge (check `main` first). Locally, the
N1 checks without the device:

```
.venv\Scripts\python scripts\n1_crosscheck.py --out %TEMP%\n1-crosscheck.json
.venv\Scripts\python scripts\n1_register_tables.py --check
.venv\Scripts\python -m pytest -m "not npu"
```
