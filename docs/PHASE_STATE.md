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

**P8 is done: -O1 and -O2 exist as pipeline levels, every member passes
both references at all three, and every pass is credited only with what
its leave one out ablation shows.** It covers:
- the bands on another UTC day, cold and warm, both 38 of 38;
- `-O1`, canonicalization with eight named patterns and CSE (ADR 0056);
- `-O2`, the hard sigmoid fold (ADR 0058), `npu-quantize` at the P7
  headline with a mixed precision policy (ADR 0057), then the hygiene
  (ADR 0059);
- the ablation in two sessions with a fixed verdict rule and its null
  control (ADR 0060);
- CPU partitioning, measured and not built (ADR 0061);
- four predictions, each committed before its cells.

The findings:
- **-O1 changes one blob in 38**: Intel's compiler already does the
  hygiene. On `conv_bn_relu_stack`, the batch normalization fold gives no
  device time change beyond the overlap.
- **Quantization is the -O2 gain** on the trained CNNs (device time 0.575
  to 0.862 of the float build) and loses on three small synthetic graphs.
- **The hard sigmoid fold gains 6 percent** on `mobilenet_v3_small` and
  takes nine `HSigmoid` layers off SHAVE. It stays.
- **Mixed precision** takes `mobilenet_v3_small` from 9.26 to 53.77
  ImageNetV2 top-1 (FP32 54.72) and `efficientnet_b0` up 1.93 points, at
  no device time cost beyond the overlap on `efficientnet_b0`.
- **D-0099**, upstream: with the fold and without the policy, DRIVER
  drops a quantizer of `mobilenet_v3_small`. The guard catches it.
- **The verdict rule is liberal on microbenchmarks**: 15 false changes in
  91 comparisons of one blob, all on microbenchmarks, none on a member a
  P8 verdict rests on.
- **No CPU partition pays**: one attention layer is 316 us on the CPU
  against 126 us of SHAVE time.

Branch `phase/v3-p8-optimization`, cut from `main` at dc511ae. Local
commits only; nothing pushed. P7's gate tables are in the git history of
this file. The details are in `docs/PASSES.md` and ADRs 0056 to 0061.

## Gate (the P8 brief, Section 5)

| Clause | Status |
|---|---|
| The bands on another day, cold and warm, with every excursion and any confirmed failure | **Verified.** Both checks on 2026-12-25 UTC at dc511ae, 38 of 38 each (`experiments/p8/band-other-day/`, fe58b0e). Cold: one single session excursion, `mb_elementwise_mul_c112_h14_channel_f32` device time 36.20 us against [28.05, 35.03]. Warm: one, `mb_conv_c24_h56_k1_f32` host latency 148.60 us against [65.47, 146.98]. Both cleared by the confirming session; no confirmed failure, no defect. |
| -O1 and -O2 exist as levels; every pass lit tested and reachable; every member passes both references at all three levels; every INT8 model guarded | **Verified.** `npu-compile --level` and `npu-opt --npu-o0/o1/o2`. Each of the eight canonicalization patterns, the fold and `keep-float` has a lit test, each pattern's run again with the pattern disabled under `not FileCheck`; `check-reachability.py` passes. `experiments/p8/levels/`: 114 of 114 cells pass against the reference interpreter and onnxruntime (91 fp16, 23 INT8); worst ratio 0.615 of the tolerance at -O0 and -O1, 0.704 at -O2. Every INT8 build this project's quantization makes (11 at -O2) has a passing guard report of its own blob (`experiments/p8/guard/`, CI checked); the one that fails (D-0099) has no number. The four `mb_qdq_*` microbenchmarks, which arrive quantized and compile to one blob at every level, were not guarded, as in P4 to P7: the guard needs a calibration file (open question 9). |
| Every claimed gain is a leave one out ablation with versions fixed, intervals and overlap, prediction first; no accuracy setting chosen on ImageNetV2 | **Verified.** Two sessions at 25bb6c0 from a clean worktree, PLUGIN 524293 or DRIVER 524290 per member, driver 32.0.100.4841, OpenVINO 2026.5.1 (`experiments/p8/ablation/summary.json`, ADR 0060). `p8-o1-hygiene` and `p8-o2-latency` at c4994de and `p8-mixed-precision-accuracy` at 25bb6c0, each before its cells (`test_predictions.py`). The mixed precision policy was chosen on the calibration and selection splits only; ImageNetV2 was run once per -O2 build after the prediction. |
| CPU partitioning decided by measurement and recorded by ADR | **Verified.** ADR 0061 from `experiments/p8/cpu/` (prediction `p8-cpu-partition` first): no partition pays; nothing built. |
| check-npu, pytest and every lint green; device free checks in CI; coverage floor | **Verified locally, not on CI** (nothing pushed). `check-npu` 129 of 129 in both builds. pytest with the tools, the suite cache and the NPU: 748 passed, 1 failed, 5 skipped (the export stack and Pillow) at ecf9632; the failure was a test expectation missing the new `keep_float` field, fixed at ffc6b9e (shown red before, the file 6 of 6 after). Clean: ruff, black, mypy (132 files), clang-format 19.1.5, reuse and the dash lint. Pass: check-reachability, dialect and OVIR coverage, `regression_baseline.py verify`, `quant_summary.py --check`, `headline.py --check`, `crosscheck.py summary --check`, `evaluate.py summary --check`, `ablation.py --check`, `levels_agreement.py summary --check`, `cpu_partition.py summary --check`, `mixed_precision.py policy --check` and `readme_measured.py --check`. The new device free checks (`test_optimization_summaries.py`, `test_levels.py`, `test_qdq_export.py`, the P8 parts of `test_predictions.py`, `test_quantization_accuracy.py` and `test_traceability.py`) run in the python CI job. Coverage the way the Windows job runs (clean worktree at ecf9632, no tools, no suite cache, `-m "not npu"`): 424 passed, 318 skipped, 45.8 percent of 13304 statements, against the floor of 39.0. |

## Open questions for the owner

1. **After the release** (decided 2026-12-24 and 2026-12-25): the cost
   model's second round (P6 open question 1: improving the convolution
   predictions needs new held-out networks, since the 38 are used up as a
   fair test), and the optional real ImageNet step (spec Sections 19 and
   22).
2. **D-0099 is upstream**, the D-0093 family: DRIVER drops
   `node_mean_4/dequantize` of `mobilenet_v3_small` when the hard sigmoid
   fold is applied without the mixed precision policy. Worth adding to the
   D-0093 report.
3. **The verdict rule on microbenchmarks** (ADR 0060): 15 false changes in
   91 same blob comparisons. A band based rule (P8 deliverable 6) was cut;
   it is the next step if a later phase draws a verdict on a
   microbenchmark.
4. **Quantization loses on three small synthetic graphs**
   (`lenet_batched`, `resnet_block`, `inception_block`), and the profiles
   do not show why. -O2 quantizes them anyway, since quantization is what
   -O2 is; a size threshold would be a new policy.
5. **D-0093 and D-0089 upstream reports** (P7 open questions 2 and 3),
   unchanged.
6. **That the 5010 is VPUNN's `NPU_5_0`** is still an assumption (ADR
   0047).
7. **Push `phase/v3-p8-optimization` and check CI.** It has not run there.
   (P7 merged as PR #31, merge commit dc511ae.)
8. From P5, unchanged: the C++ coverage floor (ADR 0043); energy needs
   elevation (ADR 0042); D-0080 upstream (openvinotoolkit/openvino
   #40750); what drives the clock; the torchvision weights' licence (ADR
   0030); WSL2 and the NPU.

9. **The `mb_qdq_*` microbenchmarks have never been through the D-0080
   guard.** They arrive as QDQ ONNX with their own scales and no
   calibration file, which the guard's differential reads. Their numbers
   since P4 stand unguarded; extending the guard to imported quantizers
   would close it.

## What the next phase starts from

- `npu-compile --level O2` builds the optimized model of any member; the
  policy is `experiments/p8/mixed_precision/policy.json` and the headline
  `experiments/p7/headline.json`.
- Every INT8 build still goes through `scripts/int8_guard.py` first;
  `--compiler-type member` uses the member's headline compiler type.
- `run_benchmarks.py` takes `--level` and `--without` for leave one out
  variants; `scripts/ablation.py` applies the rule of ADR 0060.
- Next free ids: ADR 0062, defect D-0100.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\ablation.py --check
.venv\Scripts\python scripts\levels_agreement.py summary --check
.venv\Scripts\python scripts\cpu_partition.py summary --check
.venv\Scripts\python scripts\mixed_precision.py policy --check
.venv\Scripts\python scripts\evaluate.py summary --check
.venv\Scripts\python scripts\readme_measured.py --check
```
