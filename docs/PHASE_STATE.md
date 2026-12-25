<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-25 (N0).

## Current phase

**N0, Option 2's first phase: done, pending the orchestrator's review.**
Branch `phase/v3-n0-intel-compiler`, cut from v3.0.0 (7872ab1), with
local commits only. Intel's NPU compiler is built from its public sources
under `C:\dev\n0` (`docs/OPTION2.md` has the recipe), and its blob for
`mb_conv_c64_h56_k3_f16` at `-O0` is the installed compiler's blob except
for the 38 bytes of `info.compiler.hash`, the compiler's commit id
(`experiments/n0/reproduce.json`). ADR 0063 is accepted. Nothing
self-built ran on the NPU.

**Release line for Option 2: 3.x, decided.** The owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks. The minor number is assigned when an N phase is released;
the CHANGELOG keeps N0 under `[Unreleased]`.

## Gate (the N0 brief)

| Clause | Status |
|---|---|
| Stage A: the revisions pinned with evidence, before any build | **Done** (67bec63). ADR 0063 and `experiments/n0/pin-evidence.json`. The exact source (npu_compiler a6ffbea) is not public; the public 2504676 is used, with the gap measured (eleven files differ in code). That judgment is the orchestrator's to review. |
| Stage B: the compiler built | **Done** (42e28fb). `experiments/n0/build.json`: about 75 minutes of building, 44 GB of disk, committed memory up to 33.4 GB of 34.3 GB. Two upstream build defects worked around: D-0102 and D-0103. |
| Stage C: a prediction committed before the comparison | **Done** (3dfc9eb, `experiments/predictions/n0-blob-reproduction.md`). |
| Stage C: the blobs compared byte for byte and by section | **Done** (39ca5c5). 38 differing bytes, all in `info.compiler.hash`; the control identical. Prediction confirmed. |
| Stage C: the self-built blob on the NPU only if byte identical | **Not run, as the rule requires.** The blob is not byte identical (the commit id), so it did not run; the self-built compiler ran with the NPU hidden from its process. |
| Stage D: OPTION2.md, recovery steps, ADR, PHASE_STATE, CHANGELOG, logs | **Done** (728a7b0 and this commit). |
| Viable route | **Yes**: the difference is fully explained (the brief's definition). |
| check-npu in `build` and `build-ci` | **Passes**: 129 of 129 lit tests in each tree (`build`, then `build-ci`), at 728a7b0. |
| `pytest -m "not npu"` | **Passes**: 779 passed, 8 skipped, 12 deselected (the `npu` tests), 23 minutes. The skips are environmental: five need the optional suite stack or ImageNetV2 (`requirements-suite.txt`), one the suite export stack, and two the dialect reference pages in `build`, which `check-npu` does not regenerate. |
| Lints: dash lint, reuse, ruff, black, mypy, clang-format | **Clean**: dash lint (and its self test), reuse lint (2064 of 2064 files), ruff, black, mypy (140 files), clang-format 19.1.5. |

**Open for the orchestrator and the owner.** Whether a self-built blob
may ever run on the NPU, given that one can never be byte identical to an
installed blob (it carries its compiler's commit). One route would be
evidence that the driver ignores `info.compiler.hash`; nothing here
decides it.

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N1 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 is done (above); N1, hardware notes
   from the Apache-2.0 sources reviewed against N0 blobs, is next.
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
  NPU hidden.
- Next free ids: ADR 0064, defect D-0104.

## Next command

For the orchestrator, after reviewing the branch: decide with the owner
whether a self-built blob may run on the NPU (see the gate above), then
push `phase/v3-n0-intel-compiler` and merge. Locally, the N0 checks:

```
.venv\Scripts\python scripts\n0_reproduce.py --ir-dir C:\dev\n0\work\ir --name mb_conv_c64_h56_k3_f16 --selfbuilt-dll C:\dev\n0\src\openvino\bin\intel64\Release\openvino_intel_npu_compiler.dll --work-dir C:\dev\n0\work\reproduce --copies C:\dev\n0\ovcopy --out %TEMP%\reproduce.json
.venv\Scripts\python -m pytest -m "not npu"
```
