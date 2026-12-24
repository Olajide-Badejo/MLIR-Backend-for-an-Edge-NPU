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

**P6 is done, at its stop point: the cost model is built, calibrated on a
sweep, validated against a prediction, and its misses are stated.** The
layer inventory, the sweep of 152 single op models in two sessions, the
analytic model with every constant labelled, the calibration, the
validation on the 38 suite members (prediction `p6-cost-model-error`, 11
of 17 points met), the cross-check against Intel's VPUNN, release 3.0.0.
Branch `phase/v3-p6-cost-model`, cut from `main` at b1a5729. Local commits
only; nothing pushed. P5's gate table is in git history of this file.

## Gate (the P6 brief, Section 5)

| Clause | Status |
|---|---|
| Sweeps measured with manifests at the P5 protocol | **Verified:** `experiments/p6/sweep/s1` (10:27:37 to 10:50:05 UTC) and `s2` (10:50:42 to 11:13:07 UTC), 152 models each, at 8a088c8 from a clean worktree, every result through the schema with `manifest.sweep_model` (29a2ac8). |
| Every constant labelled; calibrated ones trace to committed results | **Verified:** `python/npu_cost/constants_5010.json` (fe0637b): 5 assumptions with their sources (`DEVICE_GOPS` among them), 66 calibrated with fit, method and result files, 3 inferred with evidence; `test_cost_model.py` refuses an unlabelled constant (9 ways), checks every fit file is a sweep result and never a suite member (red on a doctored glob), and refits the constants from the committed sweep. |
| Validation on never fitted profiles, per layer type and per member, prediction committed before it | **Verified:** `p6-cost-model-error` at fd04fc3; `experiments/p6/validation` (s1 11:22 to 11:27, s2 11:28 to 11:33 UTC) at fd04fc3, every result naming the prediction; `experiments/p6/validation_error.json` (443c901), recomputed by `test_cost_model.py`; answered in ADR 0046. |
| Intel cross-check done or its absence recorded | **Verified:** done, ADR 0047; `experiments/p6/intel_crosscheck.json` (e3dde70). |
| check-npu, pytest and every lint green; device free checks in CI; coverage floor holds | **Verified locally, not on CI** (nothing pushed): `check-npu` 113 of 113 lit tests in both builds; pytest 618 passed, 4 skipped (the suite export stack), with the tools and the NPU, device tests included, at e3dde70, and `test_cost_model.py` 26 passed at a375959; ruff, black, mypy (Windows), clang-format 19.1.5, reuse and the dash lint clean; check-reachability, dialect and OVIR coverage, `regression_baseline.py verify` and `readme_measured.py --check` pass. The device free checks (`test_cost_model.py`, `test_cost_sweep.py` without tools, `test_traceability.py`, `test_predictions.py`) run in the python CI job unchanged. Coverage measured the way the Windows job runs (clean worktree at a375959, no tools, no suite cache, `-m "not npu"`): 312 passed, 298 skipped, 47.0 percent of 9194 statements against the floor of 39.0. Red proofs: `validate --check` exits 1 with one constant moved by 1 percent; the constants schema refuses 9 kinds of unlabelled constant; the fit trace goes red on a glob into the suite's results; the calibration check goes red on a constant edited by 1 percent; the README cost section's check catches a typed number, a sign and a number from another row; the cross-check summary goes red when one layer's number moves. |

## Open questions for the owner

1. **A second round of the cost model needs a new validation set.** The
   model fails inside networks because every sweep layer touches a graph
   boundary (ADR 0046). A sweep of chained models would fix the form, but
   the suite's profiles are now known, so validating a revised model on
   them would be tuning on the validation set. Options: hold out new
   networks (another ImageNet model, or a split of the suite decided
   before any refit), or accept a disclosed second pass on the same suite.
2. **That the 5010 is VPUNN's `NPU_5_0`** (not `NPU_5_0_W`) is an
   assumption (ADR 0047); nothing published maps the two names.
3. **The bands on another day** (P6 item 6): P6 ran entirely on
   2026-12-24 UTC, so the two regression checks under
   `band_study.py condition` cold and warm are left to P7.
4. Push `phase/v3-p5-measurement` and `phase/v3-p6-cost-model` and check
   CI: neither has run there.
5. From P5, unchanged: the band rule and outliers; the C++ coverage floor
   (ADR 0043); energy needs elevation (ADR 0042); D-0080 upstream
   (openvinotoolkit/openvino #40750); what drives the clock; the
   torchvision weights' licence (ADR 0030); WSL2 and the NPU.

## What P7 starts from

- `python -m npu_cost predict` predicts single op models and the MatMul,
  Add, MVN, Convert and Transpose layers of a network usefully; do not use
  it for a network's device time or for the convolutions, depthwise
  convolutions, broadcast Multiplies, pools and SHAVE activations inside
  one (`docs/COST_MODEL.md`).
- The profile's busy times per layer (`dpu_us`, `sw_us`, `dma_us`) are in
  every latency result from fcc25d7 on; a layer's span is a property of
  the schedule, not of the layer.
- A cell can name the prediction it answers: `run_benchmarks.py latency
  --prediction ID`.
- Next free ids: ADR 0048, defect D-0088.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\regression_baseline.py verify
set PYTHONPATH=python
.venv\Scripts\python -m npu_cost validate --inventory experiments/p6/inventory/suite.json --results experiments/p6/validation/s1 experiments/p6/validation/s2 --prediction p6-cost-model-error --out experiments/p6/validation_error.json --check
```
