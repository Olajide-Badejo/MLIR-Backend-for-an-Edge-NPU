<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: how the timing bands hold up on a cold and on a warm laptop

- **id:** p5-band-robustness
- **written:** 2026-12-24
- **result field:** `metrics.across_sessions.device_us.session_medians`, `metrics.across_sessions.host_us.session_medians`, the `bands` of `experiments/baseline/baseline.json`, and the findings of the two validation checks
- **direction:** a third study under recorded cold and warm conditions lands outside the second study's bands more often than an idle evening did, mostly after load and mostly slower; bands re-derived from both studies are wider and hold in two fresh checks
- **magnitude bracket:** 8 to 40 single session excursions over the third study's sessions against the current bands (member and metric outside its band, counted per session); more in the warm sessions than in the cold ones; the median device band half width over the 38 members grows from 13.6 percent of the centre to between 15 and 27 percent; both validation checks have zero confirmed failures, with at most 3 single session excursions between them
- **answered at:** P5

## Hypothesis

Written before the third study runs, after the second study
(`experiments/p5/variance-steady`, 6 sessions from 00:05 to 01:26 UTC on
one idle evening) and three full regression checks on the unchanged tree.

**What I had seen when writing this.** The bands of
`experiments/baseline/baseline.json` are all set by twice the largest
deviation of a session median from the centre, with a median half width of
13.6 percent of the centre for device time and 34.9 percent for host
latency. Three full check sessions on the unchanged tree, one or two hours
after the study and once just after a build and the pytest suite, left a
band 2, 2 and 1 times out of 76 member and metric pairs each: four
different members, three of them on device time, and the one confirmed
failure, `conv_bn_relu_stack`, slower than its band while the laptop's ACPI
thermal zones read 43 and 39 degrees against about 33 during the study.

The third study: at least 6 fresh sessions over at least four hours, half
of them **cold** (after at least 30 minutes with no NPU work and no heavy
CPU work from this project's processes) and half **warm** (directly after
at least 10 minutes of sustained CPU load, a clean rebuild of a build
tree), with the study's protocol (20 runs and 2000 ms of warmup, 200 timed
runs) and no profiled runs.

1. **Excursions are more frequent than on the idle evening, but rare.**
   Six sessions in 80 minutes at one thermal state undersample the
   conditions. I expect about 2 to 5 percent of the member and metric
   pairs of a session outside the current bands: 8 to 40 over 8 sessions
   (608 pairs).
2. **Warm sessions leave the bands more than cold ones.** A hot package
   shares its power and thermal budget with the NPU, and the checks that
   failed ran warm. The cold sessions resemble the idle evening.
3. **Re-derived bands are wider.** Pooling 12 or more sessions under the
   unchanged rule (centre the median of session medians, half width the
   largest of twice the largest deviation, 2 percent of the centre and the
   absolute floor) widens the median device half width to between 15 and
   27 percent of the centre.
4. **They hold.** Two fresh checks after re-deriving, one cold and one
   warm, have zero confirmed failures, and at most 3 single session
   excursions between them.

## Acceptance criterion

Fixed before any of the third study's data exists: **the re-derived bands
pass validation only if both validation checks, one cold and one warm, in
fresh sessions not used to derive them, have zero confirmed failures.** A
single session excursion that the confirming session clears is reported
but does not fail validation. If either check has a confirmed failure, the
bands are not tuned further; the failure is reported as it is.

## What would falsify it

Fewer than 8 or more than 40 single session excursions in the third study
against the current bands; as many or more excursions in the cold sessions
as in the warm ones; a median re-derived device half width outside 15 to
27 percent of the centre; a confirmed failure in either validation check,
or more than 3 single session excursions between them.

## How this gets checked

`scripts/band_study.py` runs the third study's sessions with their
conditions in each manifest; `scripts/variance_study.py summarise
--prediction p5-band-robustness` writes its variance results, and
`scripts/band_study.py excursions` counts the excursions against the
baseline as committed before the study. `scripts/regression_baseline.py
record` re-derives the bands from both studies, and two
`scripts/regression_baseline.py check` runs under recorded conditions
validate them. The answer goes in ADR 0041 and the engineering log, each
point marked met or not. This file is not edited after it lands;
`test_predictions.py` checks that.
