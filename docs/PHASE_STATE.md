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
baseline, the energy inventory, the README's measured section and the
coverage floors, release 3.0.0. Branch `phase/v3-p5-measurement`, cut from
`main` at d9e315b. Local commits only; nothing pushed, so none of P5 has
run on CI. P4's gate table is in git history of this file.

## Gate (the P5 brief, Section 5)

| Clause | Status |
|---|---|
| Spread measured for all 38 members, within and across sessions, with manifests; SHAVE bimodality characterised | **Verified:** `experiments/p5/variance` (57edc6f, 6 sessions from 22:15 to 23:34 UTC, 20 warmup runs) and `experiments/p5/variance-steady` (91b1b24, 6 sessions from 00:05 to 01:26 UTC, 20 runs and 2000 ms), both clean; `experiments/p5/clock_ramp.json` (dcc8e41) and `experiments/p5/shave_modes.json` (bc80394), clean. Bimodal layers: 250 in 34 members, 198 DPU, 27 SHAVE, 25 DMA; the mode follows the clock and the idle time between runs (ADR 0041). |
| Spread prediction committed first, answered without edits | **Verified:** `p5-session-spread` (ea61679) before the first study, 3 of 10 points met outright, 2 in part or for another reason, 5 not; `p5-steady-spread` (4b93f57) before the second, 5 of 8 met. Neither file was edited after its study; `test_predictions.py` checks it. |
| Performance baselines banded from the spread, correctness exact per blob, both able to fail | **Verified, with one open failure:** `experiments/baseline/baseline.json` from the second study; `test_regression_baseline.py` proves a band violation and a hash change each fail, without a device and on it (`--inject slow`, `--inject hash`). The full check on an unchanged tree passes 37 of 38: `conv_bn_relu_stack` is out of its device time band in two sessions (31.88 and 35.57 us against 27.80 to 31.81), with the device warmer than during the study. Not widened after the fact. |
| Every README number traced | **Verified:** `test_traceability.py` (14 tests), including red tests for a typed number in the table or the prose and a number taken from another member; `readme_measured.py --check` in CI. |
| Energy finding recorded | **Verified:** `experiments/p5/energy_sources.json`, ADR 0042: no NPU source; package RAPL readable and recorded; energy per inference null with its reason. |
| Coverage floors set from measurement and enforced, or the C++ gap recorded | **Verified:** Python floor 39.0 (measured 40.8 of 7314 statements), enforced by the Windows python CI job; C++ gap recorded in ADR 0043 (unit test binaries 40.9 % of their 1655 linked lines; lit not followed, `npu-opt.exe` not instrumentable). |
| check-npu, pytest and every lint green | **Verified** at 98191ad: `check-npu` 113 of 113 lit tests in both builds; pytest 570 passed, 4 skipped (the suite export stack, absent from the main venv), with the tools and the NPU, device tests included; ruff, black, mypy (Windows and Linux), clang-format 19.1.5, reuse and the dash lint clean; check-reachability (also `--due P4`), dialect and OVIR coverage, `regression_baseline.py verify` and `readme_measured.py --check` pass. Red proofs: `verify` exits 1 on a baseline with one band edited; `readme_measured.py --check` exits 1 and a traceability test fails with one README number changed; `coverage report --fail-under=99` exits 2; `cpp_coverage.py` exits 1 below a floor and 2 on a file with none of the project's sources; `regression_baseline.py check --inject hash` and `--inject slow` fail on the NPU; `test_predictions.py` goes red on a prediction committed after its measurement. |

## Open questions for the owner

1. Push `phase/v3-p5-measurement` and check CI: the Python coverage floor
   on windows-latest is set from a local run without tools that mirrors
   the job, not from the job itself.
2. **`conv_bn_relu_stack`'s band.** The bands come from six sessions in one
   evening. Two hours later, warmer, one member failed twice. Re-derive the
   bands from sessions on several days before treating a timing failure
   as a regression?
3. **The C++ coverage floor** (ADR 0043): three routes, none needing a
   system-wide install; which, and when.
4. **Energy needs elevation.** SRUM and the ETW power providers need an
   elevated session, which this project does not use. Accept null energy,
   or allow one elevated read?
5. **D-0080** is filed upstream as openvinotoolkit/openvino #40750; no
   reply recorded yet.
6. **The clock.** The ramp and the idle sensitivity are measured; what
   drives them (a firmware governor, a power state) is not observable from
   user space and is unverified.
7. **The torchvision weights' licence** (ADR 0030): unchanged.
8. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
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
- Next free ids: ADR 0044, defect D-0088.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\regression_baseline.py verify
.venv\Scripts\python scripts\regression_baseline.py check
```
