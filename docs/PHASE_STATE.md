<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-25.

## Current phase

**3.0.0 released pending the tag.** P9, the release phase, is done on
branch `phase/v3-p9-release`, cut from `main` at 827ccfd, with local
commits only. What remains of 3.0.0 is the orchestrator's: push the
branch, see CI green on both triggers, merge, and tag `v3.0.0`
(`docs/RELEASE.md`, item 8).

P9 covers:
- `docs/RELEASE.md`, the definition of done with its evidence, and
  `docs/GATES.md`, every gate with its red proof;
- the report (`report/`, ADR 0062) and the README, every number traced;
- the docs set reviewed against P5 to P8, with `docs/ARCHITECTURE.md`
  and an index;
- QA from a fresh clone, which found D-0101 and two gaps in BUILD.md;
- the regression check of the release candidate;
- the `mb_qdq_*` members through the D-0080 guard (all four pass);
- the correction of D-0093 and D-0099 (D-0100).

**The D-0100 consequences, stated once here.** The nine configurations P7
and P8 excluded as dropped by the compiler were excluded on a basis that
does not hold: each pair is in its blob and was only inert on the device
at the guard's four inputs. The gate itself never let a wrong number
through. DRIVER stays the compiler type of `efficientnet_b0` and
`mobilenet_v3_small` for 3.0.0, because switching would change blobs that
were measured. Whether ADR 0052's rule would pick another headline with
those configurations readmitted cannot be said from the committed
selection data. No ImageNetV2 run was made for the correction. ADR 0057
still has no mixed precision comparison of `mobilenet_v3_small`'s own
`-O2` build.

## Gate (the P9 brief)

| Clause | Status |
|---|---|
| `docs/RELEASE.md`: one row per item of spec Section 21 with its evidence and a re-verify command | **Done.** Items 1 to 5 and 7 met; item 6 met for the gates, CI pending the push; item 8 is the orchestrator's. `test/Python/test_release.py` re-verifies items 1, 3 and 7. |
| The docs set complete and current | **Done.** `docs/ARCHITECTURE.md`, `docs/README.md` (index), `docs/GATES.md`, `docs/RELEASE.md` added; BUILD, PIPELINE, MEASUREMENT, QUANTIZATION, PASSES and BREAKING_CHANGES updated; `test_release.py` checks the index lists every doc and DESIGN_DECISIONS every ADR. |
| The report, every number a traced macro | **Done.** `report/` (ADR 0062), `report/scripts/results_to_tex.py --check` passes, `test_report_macros.py` 9 of 9; the PDF builds locally with tectonic 0.17.0. `report.yml` has not run on GitHub. |
| The README written from results, every number traced | **Done.** `readme_measured.py --check` passes; `test_traceability.py` passes. |
| QA from a fresh clone | **Done.** At 827ccfd with the published LLVM package: `check-npu` 129 of 129, `pytest -m "not npu"` 660 passed, 82 skipped; the quickstart on the NPU found D-0101, fixed at 4c58f06, after which `lenet` passed. The clone is deleted. |
| Regression check of the release candidate | **Passed.** At 6ed35fc, warm, 38 of 38; two single session host latency excursions cleared by the confirming session (`experiments/p9/regression-rc/`). |
| Every gate proven able to fail | **Done** (`docs/GATES.md`). |
| The `mb_qdq_*` guard | **Done.** All four pass with PLUGIN on their measured blobs (`experiments/p9/mb-qdq-guard/`). |
| The D-0093 and D-0099 correction | **Done.** D-0100, with the evidence in `experiments/p9/d0093-recheck/`. |
| check-npu, pytest, lints, `--check` tools | **Verified locally, not on CI.** `check-npu` 129 of 129 in both builds. Full pytest with the tools, the suite cache and the NPU at bdb22e6: 792 passed, 5 skipped (the export stack, Pillow), 2 failed: the new staleness red proof on `build/`, whose generated references were stale; fixed at 9743222 (it now skips on a stale build), after which the changed files pass, 40 of 40, and the test passes in both builds after `npu-dialect-doc`. Clean: ruff, black, mypy, clang-format, reuse, the dash lint and its self test. Pass: check-reachability, dialect and OVIR coverage, `regression_baseline.py verify`, every summary `--check`, `readme_measured.py --check`, `results_to_tex.py --check`. The orchestrator's full pytest at 4f41792 gave 793 passed, 1 failed and 5 skipped: `test_regression_baseline.py::test_the_device_check_passes_and_goes_red`, with `lenet` device time medians of 40.9 and 42.0 us in its two sessions against the band [29.04, 36.74], after two clean check-npu builds and 24 minutes of device tests; the blob was unchanged (32ea2db6eebe), the test passed when run alone straight after, and lints and every `--check` tool were clean. |

## After the release

The open questions, turned into the post-release list:

1. **Option 2, N0 to N4**: this project's own code generation for parts
   of a model (spec Section 19). N0 decides whether it releases as 3.x or
   4.0.0 (spec Section 22). N3 and N4 need the owner present.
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
- Next free ids: ADR 0063, defect D-0102.

## Next command

For the orchestrator, after reviewing the branch: push
`phase/v3-p9-release`, check CI and the report workflow, merge, tag
`v3.0.0`. Locally, inside `vcvars64.bat`, the release checks:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\readme_measured.py --check
.venv\Scripts\python report\scripts\results_to_tex.py --check
```
