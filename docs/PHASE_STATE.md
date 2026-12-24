<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-24.

## Current phase

**P7 is done, at its stop point: INT8 post-training quantization of the
eleven CNNs, shown applied on the device, with its accuracy, SQNR and
latency measured.** It covers:
- the ImageNetV2 and Imagenette datasets;
- calibration by four methods in two symmetries;
- the `npu-quantize` pass;
- the D-0080 guard, rebuilt around a device differential;
- the compiler type rule, which puts `efficientnet_b0` and
  `mobilenet_v3_small` on DRIVER;
- the headline rule;
- NNCF as the comparator;
- the FP8 probe;
- two predictions committed before their measurements.

**Then P7 was audited before merge** (ADR 0055). The audit used a CPU
cross-check against onnxruntime and NNCF, and localization by quantizer in
the reference interpreter, on the Imagenette selection split only. Its
findings:
- No INT8 collapse is a defect of this project. The `mobilenet_v3_small`
  and `efficientnet_b0` collapses come from per tensor activation
  quantization at the first depthwise input. The `mobilenet_v2` entropy
  collapse comes from TensorRT's KL method on ReLU6 outputs.
- NNCF's failures on the NPU are Intel's compiler (D-0089, corrected).
- Three defects were fixed, each with a red test first, and none changed
  a verdict:
  - one in the NNCF check's bypass (D-0096);
  - two in the audit's own tool (D-0097, D-0098).
- No INT8 model, policy, number or prediction changed.

Branch `phase/v3-p7-quantization`, cut from `main` at 19d9211. Local
commits only; nothing pushed. P6's gate table is in the git history of
this file. The details are in `docs/QUANTIZATION.md`.

## Gate (the P7 brief, Section 5)

| Clause | Status |
|---|---|
| Calibration on Imagenette only; no ImageNetV2 image or result chose a setting; listings committed and checked | **Verified.** Calibration uses 300 images from Imagenette's train folder, and the headline uses 500 from its val folder. By file name, 286 of the 300 and 482 of the 500 are ImageNet training images, so selection top-1 is relative, not an estimate of accuracy on unseen images (ADR 0048). ImageNetV2 is evaluation only. The listings are under `models/datasets/` (593f9bb) and are checked by `dataset_listings.py --check` and the dataset tests. `headline.json` was committed at 50f5fed and the prediction at 4bbc92f, before the first INT8 ImageNetV2 run. Every INT8 ImageNetV2 file names the prediction and descends from it (`test_predictions.py`). |
| INT8 for every CNN; every reported model passed the guard; profile coverage reported | **Verified.** There are 104 guard reports: 11 CNNs by 8 configurations with PLUGIN, plus 2 members by 8 with DRIVER. 96 pass. Every one of the 8 failures is a quantizer the compiler dropped (D-0093), and those configurations are excluded. Every quantized op is a DPU contraction layer in the profile. The profile has no precision field, so the indirect evidence is the contractions' DPU busy time under INT8 (`docs/QUANTIZATION.md`). CI checks that every committed INT8 or NNCF accuracy file names a passing report of its own blob. |
| ImageNetV2 accuracy for the trained four at FP32, FP16 and every INT8 configuration, with intervals and paired deltas; NNCF; predictions first | **Verified,** with NNCF for `resnet18` only. NNCF's other three models fail its check (D-0089, D-0095). Each configuration whose guard failed under the member's compiler type is listed as not run. `experiments/p7/accuracy/summary.json` and `experiments/p7/summary.json` are recomputed in CI. `p7-int8-accuracy`: 13 of the 15 answerable points met. |
| Latency, throughput, compile time and SQNR, FP16 against INT8, as an ablation with versions fixed; FP8 ADR | **Verified.** Two latency sessions, throughput at 1, 2 and 4 in flight, and cold and warm compile, for all 11 CNNs plus NNCF's `resnet18`, measured at 6f8a7ab from a clean worktree. Computed per layer SQNR and device SQNR. `p7-int8-latency`: 34 of the 35 answerable points met. The FP8 finding is ADR 0053. |
| check-npu, pytest and every lint green; device free checks in CI; coverage floor holds | **Verified locally, not on CI** (nothing pushed). `check-npu`: 116 of 116 lit tests in both builds. pytest with the tools and the NPU, device tests included, at 4b3a059: 699 passed, 5 skipped (the suite export stack). Clean: ruff, black, mypy (118 files), clang-format 19.1.5, reuse and the dash lint. Pass: check-reachability, dialect and OVIR coverage, `regression_baseline.py verify`, `quant_summary.py --check`, `headline.py --check`, `evaluate.py summary --check` and `readme_measured.py --check`. The P7 device free checks run in the python CI job unchanged: the accuracy and P7 summary recomputes, the headline recompute, the guard and accuracy refusals, the prediction ordering and the INT8 README tracing. Coverage, measured the way the Windows job runs (clean worktree at 4b3a059, no tools, no suite cache, `-m "not npu"`): 378 passed, 314 skipped, 45.8 percent of 11456 statements, against the floor of 39.0. Red proofs: the guard's planted pair on every model but `inception_block`, where the doctored model fails instead; the INT8 and NNCF refusals without a passing report; the traced INT8 README catches a typed number, a sign and a measurement outside its section; D-0095's regular scale agreement fails the three wrong NNCF models. |

## Gate of the audit (the P7-B brief, Section 5)

| Clause | Status |
|---|---|
| The cross-check table for the four trained CNNs on the selection split, with versions and settings; the verdict per collapse follows from it and from the localization | **Verified.** `experiments/p7/crosscheck/summary.json` (047b5a2) holds onnxruntime 1.32.0, NNCF 3.5.0 on the CPU, this project's IR on the CPU, its NPU runs and FP32, for all four members. pytest and `crosscheck.py summary --check` recompute it from the per image files. The tables, the settings and what onnxruntime cannot express are in ADR 0055 and `docs/QUANTIZATION.md`. The localizations under `experiments/p7/audit/` cover `mobilenet_v3_small` at its headline and at `minmax-asymmetric`, `efficientnet_b0` at both min-max configurations, `mobilenet_v2` at both entropy configurations with the entropy thresholds against TensorRT, pytorch-quantization and onnxruntime, and the two layers above 100 dB. Each verdict in ADR 0055 names the files it follows from. |
| Every defect logged with a test red before its fix; every changed INT8 model passed the guard, with its prediction first | **Verified.** D-0096 (`test_the_nncf_bypass_keeps_a_depthwise_weight_quantizer`, red with `assert 2 == 1`), D-0097 (`test_the_float_counterpart_of_a_matmul_is_not_its_bias_add`, red with the bias add returned for the matmul) and D-0098 (`test_per_channel_zero_points_fit_the_pairs_storage`, red with `DID NOT RAISE`), each in `docs/DEFECT_LOG.md` with its fix commit. No INT8 model changed, so no guard run, prediction or ImageNetV2 run was needed, and none was taken. NNCF's three check reports were measured again after D-0096 and still fail. |
| No ImageNetV2 result informed any diagnosis or choice | **Verified.** `crosscheck.py`, `quant_audit.py` and `nncf_attribution.py` read the 300 calibration images and the selection split only (the guard's images are selection positions). None opens an ImageNetV2 listing or result. The ImageNetV2 figures in ADR 0055's context are P7's, quoted to state what was audited. |
| check-npu, pytest and every lint green; device free checks in CI; coverage floor holds; the four summary checks pass | **Verified locally, not on CI** (nothing pushed). At 913bd2c: `check-npu` 116 of 116 in both builds; pytest with the tools and the NPU, device tests included: 714 passed, 6 skipped (the suite export stack, and the listings against their trees without `NPU_SUITE_CACHE`; with it, `test_dataset.py` passes that test too). Clean: ruff, black, mypy (123 files), clang-format 19.1.5, reuse (1462 files) and the dash lint with its self test. Pass: check-reachability, dialect and OVIR coverage, `regression_baseline.py verify`, `quant_summary.py --check`, `headline.py --check`, `evaluate.py summary --check`, `readme_measured.py --check` and `crosscheck.py summary --check`. The new device free checks are in `test/Python/test_quantization_audit.py`, which the python CI job runs: the cross-check summary and the entropy thresholds recomputed from the committed files, and the three red tests. Coverage, measured the way the Windows job runs (clean worktree at f61a94c, no tools, no suite cache, `-m "not npu"`; no code changed after it): 394 passed, 314 skipped, 45.2 percent of 12361 statements, against the floor of 39.0. |

## Open questions for the owner

1. **Decided 2026-12-24.** The cost model's second round (P6 open question
   1, a revised form validated on a new held-out set) is skipped for 3.0.0.
   It will be done after the release, together with the optional real
   ImageNet step (spec Sections 19 and 22).
2. **D-0093 is upstream.** Intel's NPU compiler, with both compiler types,
   drops some activation quantizers of this project's own INT8 models.
   Whether it does depends on the calibrated scale. Worth reporting
   upstream with `efficientnet_b0`'s IR. The guard keeps every such build
   out of the numbers.
3. **NNCF's defaults are wrong on this NPU for three of the four networks**
   (D-0089). The audit located the cause in Intel's compiler, PLUGIN and
   DRIVER alike: it miscomputes a depthwise weight FakeQuantize that has
   one range per kernel column, which is how NNCF writes them. The models
   are right on the CPU. The comparator stands for `resnet18` only. This
   is worth reporting upstream with the minimal graph of
   `scripts/nncf_attribution.py`.
4. **The two mobile networks with SiLU and hard swish lose most of their
   accuracy in INT8.** `mobilenet_v3_small` drops 45.46 points and
   `efficientnet_b0` 2.25. Per channel activations, or keeping the stem's
   first depthwise layer in f16, would change the float policy (ADR 0049).
   That decision belongs to P8 or later. The audit measured the evidence
   on the selection split (ADR 0055). With the one stem quantizer per
   channel, `mobilenet_v3_small` scores 73.2 percent at its headline,
   against 18.4 as built and 74.4 for FP32. `efficientnet_b0` at
   `minmax-asymmetric` scores 86.4 percent with its ten culprit quantizers
   per channel, against 54.2 as built and 87.0 for FP32.
5. **The bands on another day** (P6 item 6, P7 Deliverable 9). P7 ran
   entirely on 2026-12-24 UTC, so the two checks under
   `band_study.py condition`, cold and warm, are left to P8.
6. **That the 5010 is VPUNN's `NPU_5_0`** (not `NPU_5_0_W`) is still an
   assumption (ADR 0047).
7. **Push `phase/v3-p7-quantization` and check CI.** It has not run there.
   (P5 merged as PR #29 and P6 as PR #30, merge commit 19d9211.)
8. From P5, unchanged:
   - the band rule and outliers;
   - the C++ coverage floor (ADR 0043);
   - energy needs elevation (ADR 0042);
   - D-0080 upstream (openvinotoolkit/openvino #40750);
   - what drives the clock;
   - the torchvision weights' licence (ADR 0030);
   - WSL2 and the NPU.

## What P8 starts from

- `npu-quantize` and its option are in place. P8 composes `-O2` and can
  put the pass in it.
- Any new INT8 build must pass `scripts/int8_guard.py` before any number
  is taken from it. The accuracy, SQNR and latency scripts refuse a blob
  without a passing report. The headline file names the compiler type per
  member (`experiments/p7/headline.json`).
- `run_benchmarks.py prepare` takes `--quantize`, `--nncf` and
  `--compiler-type`.
- Next free ids: ADR 0056, defect D-0099.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\quant_summary.py --check
.venv\Scripts\python scripts\headline.py --check
.venv\Scripts\python scripts\evaluate.py summary --check
.venv\Scripts\python scripts\readme_measured.py --check
.venv\Scripts\python scripts\crosscheck.py summary --check
```
