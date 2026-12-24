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

**P5 is done, at its stop point: its numbers are honest.** The result
schema and manifest, the benchmark harness, two variance studies over all
38 members, the clock ramp, the layer mode survey, the regression
baseline, re-derived after a band robustness study under cold and warm
conditions, the energy inventory, the README's measured section and the
coverage floors, release 3.0.0. Branch `phase/v3-p5-measurement`, cut from
`main` at d9e315b. Local commits only; nothing pushed, so none of P5 has
run on CI. P4's gate table is in git history of this file.

## Gate (the P5 brief, Section 5)

| Clause | Status |
|---|---|
| Spread measured for all 38 members, within and across sessions, with manifests; SHAVE bimodality characterised | **Verified:** `experiments/p5/variance` (57edc6f, 6 sessions from 22:15 to 23:34 UTC, 20 warmup runs) and `experiments/p5/variance-steady` (91b1b24, 6 sessions from 00:05 to 01:26 UTC, 20 runs and 2000 ms), both clean; `experiments/p5/clock_ramp.json` (dcc8e41) and `experiments/p5/shave_modes.json` (bc80394), clean. Bimodal layers: 250 in 34 members, 198 DPU, 27 SHAVE, 25 DMA; the mode follows the clock and the idle time between runs (ADR 0041). |
| Spread prediction committed first, answered without edits | **Verified:** `p5-session-spread` (ea61679) before the first study, 3 of 10 points met outright, 2 in part or for another reason, 5 not; `p5-steady-spread` (4b93f57) before the second, 5 of 8 met. Neither file was edited after its study; `test_predictions.py` checks it. |
| Performance baselines banded from the spread, correctness exact per blob, both able to fail | **Verified:** `experiments/baseline/baseline.json` from the second study and the band robustness study pooled, 14 sessions per member, rule unchanged (ADR 0044); `test_regression_baseline.py` proves a band violation and a hash change each fail, without a device and on it (`--inject slow`, `--inject hash`). Before re-deriving, three full checks of the unchanged tree left a band on four members (one confirmed, `conv_bn_relu_stack`). The band robustness study (`experiments/p5/band-robustness`, 489c409: 8 sessions, 4 cold and 4 warm, 04:18 to 08:35 UTC, prediction `p5-band-robustness` at 92cfae6) found 23 of 608 excursions against the old bands; validation of the new bands (`experiments/p5/band-validation`, b9a4155): a cold and a warm check in fresh sessions, 38 of 38 passed each, zero confirmed failures, three single session excursions cleared by their confirming sessions. |
| Every README number traced | **Verified:** `test_traceability.py` (14 tests), including red tests for a typed number in the table or the prose and a number taken from another member; `readme_measured.py --check` in CI. |
| Energy finding recorded | **Verified:** `experiments/p5/energy_sources.json`, ADR 0042: no NPU source; package RAPL readable and recorded; energy per inference null with its reason. |
| Coverage floors set from measurement and enforced, or the C++ gap recorded | **Verified:** Python floor 39.0 (measured 40.8 of 7314 statements), enforced by the Windows python CI job; C++ gap recorded in ADR 0043 (unit test binaries 40.9 % of their 1655 linked lines; lit not followed, `npu-opt.exe` not instrumentable). |
| check-npu, pytest and every lint green | **Verified** at 9bcbb15, after the band robustness study: `check-npu` 113 of 113 lit tests in both builds; pytest 576 passed, 4 skipped (the suite export stack and its packages, absent from the main venv), with the tools and the NPU, device tests included; ruff, black, mypy (Windows and Linux), clang-format 19.1.5, reuse and the dash lint clean; check-reachability (also `--due P4`), dialect and OVIR coverage, `regression_baseline.py verify` and `readme_measured.py --check` pass. Red proofs: `verify --baseline` exits 1 on a baseline with one band edited; `readme_measured.py --check` exits 1 and a traceability test fails with one README number changed; `coverage report --fail-under=99` exits 2; `cpp_coverage.py` exits 1 below a floor and 2 on a file with none of the project's sources; `regression_baseline.py check --inject hash` and `--inject slow` fail on the NPU; `test_predictions.py` goes red on a prediction committed after its measurement; the schema refuses an unknown condition. |

## Open questions for the owner

1. Push `phase/v3-p5-measurement` and check CI: the Python coverage floor
   on windows-latest is set from a local run without tools that mirrors
   the job, not from the job itself.
2. **The bands are from one night and one morning.** They now hold in a
   cold and a warm check (ADR 0044), but 14 sessions over eight and a half
   hours are one laptop on one day; the trained models were 2 to 7 percent
   faster in the morning than in the night. Add sessions from other days
   before a timing claim in P6 leans on a narrow band?
3. **The band rule and outliers.** Twice the largest deviation over 14
   sessions gives five host bands a lower limit below zero (slowdown only)
   and device half widths up to 90 percent for the members that switch
   clock levels. A rule robust to one outlier session (a quantile) would be
   narrower; changing the rule was out of scope.
4. **The C++ coverage floor** (ADR 0043): three routes, none needing a
   system-wide install; which, and when.
5. **Energy needs elevation.** SRUM and the ETW power providers need an
   elevated session, which this project does not use. Accept null energy,
   or allow one elevated read?
6. **D-0080** is filed upstream as openvinotoolkit/openvino #40750; no
   reply recorded yet.
7. **The clock.** The ramp and the idle sensitivity are measured; what
   drives them (a firmware governor, a power state) is not observable from
   user space and is unverified.
8. **The torchvision weights' licence** (ADR 0030): unchanged.
9. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## What P6 starts from

- A performance claim needs a cell from `scripts/run_benchmarks.py` at a
  clean commit, compared against `experiments/baseline/baseline.json` with
  `scripts/regression_baseline.py check`; 200 timed runs after 20 runs and
  2000 ms of warmup, never fewer.
- The device's clock ramps and drops with idle time, so any experiment
  that leaves gaps between runs measures a different device (ADR 0041).
- After any change that alters a blob, the baseline's hashes change and
  must be regenerated from a clean tree, with the change explained.
- ADR 0031 is accepted: ImageNetV2 matched frequency for evaluation,
  Imagenette train for calibration; the real ImageNet is deferred.
- Run a check as `scripts/band_study.py condition cold|warm ... --
  python scripts/regression_baseline.py check ...` to record the laptop's
  condition with it; a single session excursion that its confirming
  session clears is noise, not a regression (ADR 0041, ADR 0044).
- Next free ids: ADR 0045, defect D-0088.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\regression_baseline.py verify
.venv\Scripts\python scripts\regression_baseline.py check
```
