<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-27 (R310: 3.1.0 released pending the tag;
Option 2's phases N0 to N4 ship as opt-in, experimental backends).

## Current phase

**R310: 3.1.0 released pending the tag.** The release work is done on
branch `phase/v3-r310-release`, cut from a4180f8 (N4-C's second run
merged, PR #45), local commits only (not pushed). The orchestrator
verifies it, merges it by PR, tags `v3.1.0` and publishes the GitHub
release with the report PDF that `report.yml` builds. Nothing in this
phase ran on the NPU: every compile and test ran with the NPU hidden
(`ZE_ENABLE_ALT_DRIVERS` pointed at a driver path that does not exist,
pytest `-m "not npu"`).

- **Version 3.1.0** in `CMakeLists.txt`, `pyproject.toml` and npu-run's
  manifest.
- **The offline regression check** (`scripts/r310_regression.py`,
  `experiments/r310/offline-regression.json`, at ea71572 from a clean
  tree): 110 of 110 default-path compiles of the 38 members give the
  recorded blob byte for byte (146 of 146 comparisons, P4 at `-O0`, P8
  at every level it compiled offline); the six DRIVER cells compile only
  on the device and were not checked; the four native blobs that ran on
  the device are written again byte for byte. No blob differs, so
  nothing stops the release.
- **The checks**, with the NPU hidden: `npu-check.cmd` 196 of 196 in
  both trees; `pytest -m "not npu"` 990 passed, 7 skipped, 12
  deselected; REUSE, ruff, black, mypy, the dash lint and the
  generators' `--check`s clean.
- **ADR 0068**: what 3.1.0 promises for the native and hybrid backends.
- **The report**: the new section "Native code generation"
  (`report/sections/option2.tex`), every number a traced macro; title,
  abstract, introduction, conclusion and post-release section for
  3.1.0; built locally with tectonic 0.17.0 (ADR 0062's binary, sha256
  checked) without errors.
- **RELEASE.md** (the 3.1.0 section), **README** (the native and hybrid
  backends), **CHANGELOG** (`[3.1.0] - 2026-12-27`), ARCHITECTURE, the
  docs index, OPTION2 and BUILD.
- **The fresh-clone QA** of `main` (a4180f8), recorded in the engineering
  log (R310).

Option 2's phases: N0 at 113a8fb (PR #35), N0-C 6bbd720 (#36), N1
f85aa02 (#37), N2 9c2d723 (#38), N2-C 2fd65d3 (#39), N3 16b239b (#40),
N3-C f5c9b6f (#41), the D-0089 correction c053f4a (#42), N4 5aad3ae
(#43), N4-C 40504c0 (#44) and its second run a4180f8 (#45).

## Gate (R310)

| Clause | Status |
|---|---|
| Version 3.1.0 | **Done**: CMake, pyproject, npu-run's manifest; historical mentions of 3.0.0 kept. |
| RELEASE.md, one row per Option 2 gate with its evidence | **Done**: N0 to N4 met, each with record, script, test and merge commit; `test/Python/test_release.py` checks each gate from the committed records. |
| ADR 0068 | **Done**. |
| The report chapter, every number traced | **Done**: `results_to_tex.py --check` clean, `test_report_macros.py` passes (new formats `sha8` and `checked`, two new tables, each traced). |
| README | **Done**; `readme_measured.py --check` clean, `test_traceability.py` passes. |
| Offline regression check | **Done, every blob equal** (above). |
| Fresh-clone QA | **Done** (engineering log, R310). |
| Lints, checks, tests | See the engineering log's R310 entry for the commands and results. |

**The approvals.** No blob awaits approval. Every approval of an N phase
covered only the blobs it named; 189463a6 and 7fc840d4 are superseded and
must not run. The rule ships with the release (ADR 0068): any new blob
either backend writes runs only with the owner's approval of its sha256
and the owner present.

| Run | Blobs approved | Outcome |
|---|---|---|
| N0-C | the self-built `mb_conv` blob | ran, outputs equal to the installed blob's |
| N2-C | the two hybrid blobs (000c7d6b, f25b7aad) | ran, outputs equal to the installed blobs' |
| N3-C | Intel's one-tile reference (589dcca0), the emitter's blob (5e0263b9) | ran, outputs equal bit for bit |
| N4-C, first run | Intel's one-tile network (12cba852), the writer's one-tile network (2059872b), `mb_conv` on three tiles (189463a6), the network on three tiles (7fc840d4) | the first two ran cleanly; 189463a6 lost the device (D-0113); 7fc840d4 never ran |
| N4-C, second run | the fixed `mb_conv` on three tiles (ca7f3cfe), the fixed network on three tiles (716b4aa0) | ran, all 24 calls passed |

## After the release

The post-release list:

1. **The cost model's second round** (decided 2026-12-24): improving the
   convolution predictions needs new held out networks, since the 38 are
   used up as a fair test.
2. **The real ImageNet validation set**, optional (spec Sections 6, 19
   and 22).
3. **D-0109**: Intel's split of the DMAs between its two ports is not
   reproduced by the native backend, so its blobs for other single
   convolutions differ from Intel's in structure and have not run.
4. **INT8 and SHAVE tasks in the native backend**, and with them the
   layer kinds it refuses by name (depthwise convolutions, pooling,
   matrix products, activations other than ReLU, strides above one,
   barrier and CMX reuse). Each step is a new N phase with its own brief,
   prediction and approvals. Also open from N4-C: why the driver's wait
   lasted about 61 s before `ZE_RESULT_ERROR_DEVICE_LOST`.
5. **DRIVER against PLUGIN for `efficientnet_b0` and
   `mobilenet_v3_small`** (D-0100, ADR 0054): revisit the compiler type
   of the two DRIVER members with the readmitted configurations and a
   selection split run of each. Their P8 cells are also the only default
   path blobs the offline regression check cannot recompile.
6. **Band robustness under load.** The regression check's device time
   band can go red under sustained load: it happened once, in the
   orchestrator's full pytest run at 4f41792 (same blob, both sessions
   out of band, a pass when the test ran alone). Find out what changes
   the NPU's clock after long load (item 12) before relying on that test
   in a long run.
7. **Upstream reports.** D-0080 is openvinotoolkit/openvino#40750 and
   D-0089 #41576, its record corrected on 2026-12-27 after the upstream
   trace (no reported result affected). D-0088 (FP8 FakeConvert) has no
   issue recorded. D-0093 and D-0099 were not reported, and after D-0100
   they are not compiler defects as stated.
8. **The verdict rule on microbenchmarks** (ADR 0060): 15 false changes
   in 91 comparisons of one blob. A band based rule is the next step if a
   verdict ever rests on a microbenchmark.
9. **Quantization loses on three small synthetic graphs**
   (`lenet_batched`, `resnet_block`, `inception_block`); a size threshold
   would be a new policy.
10. **That the 5010 is VPUNN's `NPU_5_0`** is still an assumption (ADR
    0047).
11. **The C++ coverage route** (ADR 0043): the floor is local only.
12. **What drives the NPU's clock**: the settle is measured, not
    explained (`docs/MEASUREMENT.md`).
13. **Energy** needs an NPU power domain readable without elevation (ADR
    0042).
14. **The torchvision weights' licence** (ADR 0030).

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
- `scripts/r310_regression.py run --work DIR` recompiles every default
  path blob 3.0.0 recorded offline, and the four native blobs that ran,
  with the NPU hidden, and compares them byte for byte.
- Next free ids: ADR 0069, defect D-0114.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-r310-release`, open the PR to `main` (check `main` first), let
CI and `report.yml` run (the PDF artifact `npu-mlir-report`), merge, then
tag `v3.1.0` on the merge and publish the GitHub release with that PDF.
After that, the post-release list above. Locally, the checks without the
device:

```
set ZE_ENABLE_ALT_DRIVERS=C:\dev\n0\no-driver\ze_no_driver.dll
.venv\Scripts\python scripts\r310_regression.py check
.venv\Scripts\python report\scripts\results_to_tex.py --check
.venv\Scripts\python scripts\readme_measured.py --check
.venv\Scripts\python -m pytest -m "not npu"
```
