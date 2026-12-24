<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 44. Timing bands from cold and warm sessions, validated in fresh checks

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0041 derived the regression baseline's timing bands from the second
variance study: six sessions in 80 minutes on one idle evening. Three full
checks of the unchanged tree then left a band on four different members,
once confirmed (`conv_bn_relu_stack`) and the rest cleared by the
confirming session. Six sessions at one thermal state undersample the
conditions a developer runs the check in: just after a build, or after
the laptop has been idle. The spec asks for sessions spread "over at least
an hour, longer if the spread demands it". It did.

The band rule and its constants (ADR 0041, decision 4) and the confirm rule
were not changed, and no band was widened by hand. The question was only
whether more sessions, under the conditions that broke the bands, give
bands that hold.

## The prediction

`p5-band-robustness` (committed at 92cfae6, before any of the study's
data existed) predicted 8 to 40 single session excursions against the
second study's bands, more in the warm sessions than in the cold ones, a
median re-derived device half width of 15 to 27 percent of the centre,
and two validation checks with zero confirmed failures and at most 3
single session excursions between them. It also fixed the acceptance
criterion: the re-derived bands pass only if both validation checks, one
cold and one warm, in fresh sessions not used to derive them, have zero
confirmed failures.

## The study

`scripts/band_study.py run`, at 863aeb3 in a clean worktree, measured 8
sessions alternating cold and warm, from 04:18 to 08:35 UTC: 4 hours 12
minutes between the first session's start and the last's. Each session is
one `run_benchmarks.py latency` run over all 38 members with the second
study's protocol (20 runs and 2000 ms of warmup, 200 timed runs, a 2 s
cooldown between cells) and no profiled runs, in an order shuffled by a
seed of its own (101 to 108). Every cell's manifest records the condition
(`manifest.condition`), the ACPI thermal zone and the power mode.

- **Cold** (s1, s3, s5, s7): 30.0 minutes with no NPU work and no heavy
  CPU work from this project's processes, counted from the end of the
  previous session, load or free window.
- **Warm** (s2, s4, s6, s8): directly after 10.0 to 10.2 minutes of clean
  rebuilds of the `build-ci` tree (`cmake --build --clean-first`, 32 or 33
  rounds of about 19 s each).
- After each warm session, a 30 minute free window, in which other work
  (tests, commits) could run, then the next cold session's 30 minutes.

Why this schedule: alternating the conditions spreads both over the whole
four hours, so a drift over the morning cannot pass for a condition
effect; four of each gives the two conditions equal weight; 30 minutes of
idle and 10 of load are the brief's minimums, and the free windows keep
everything else off the machine during the idle and timed parts.

At each session's start the thermal zone read 30 degrees cold and 62
degrees warm; over the cells it read 31 to 35 cold and 42 to 60 warm.
The power scheme stayed Balanced, the overlay "Best power efficiency"
effective and "Best performance" actual, on AC throughout; nothing was
changed.

**Excursions against the second study's bands**
(`experiments/p5/band-robustness/excursions.json`, baseline as committed
at 92cfae6): 23 of 608 member, metric and session pairs, 3.8 percent: 11
cold and 12 warm, 12 device and 11 host, 18 slower and 5 faster. Per
session 4, 3, 2, 2, 4, 3, 1, 4. The repeat offenders:
`mb_pooling_avg_c64_h56_k2s2_f16` device time (4 sessions, 42.2 to 43.3 us
against a high of 41.9), `efficientnet_b0` host latency (5 sessions,
faster than the band's low of 509.1 us), `conv_bn_relu_stack` device time
(2 warm sessions, 32.2 and 36.1 against 31.8).

A 32 degree difference at the start of a session moved nothing a band
can see: cold and warm sessions left the bands equally often. What the
second study missed was not a thermal state but more draws of the small
members' switching between clock levels, and a shift of the trained
models: all five are 2 to 7 percent faster in device time than in the
second study (`resnet18` 411.6 against 440.6 us), steadier between
sessions (device session range 0.6 to 2.1 percent), and `efficientnet_b0`'s
host latency is about 10 percent lower. The study's medians over members:
device IQR 3.2 percent, device session range 13.2 percent, host session
range 21.5 percent.

## Re-derived bands

`scripts/regression_baseline.py record` now pools the sessions of both
studies per member (`VARIANCE`), refusing studies that ran different
blobs, toolchains, protocols or outputs, and applies the unchanged rule
to all 14 session medians. No band was set by hand, and the rule was not
changed: twice the largest deviation over 14 sessions is more cautious
than over 6, which is the point.

- Device time: the median half width over the 38 members grew from 13.6
  to 23.3 percent of the centre; 29 bands are wider, 9 narrower or equal
  (the centre moved). No lower limit is below zero.
- Host latency: the median half width grew from 34.9 to 37.6 percent; 23
  bands are wider. Five lower limits are below zero (`lenet_batched`,
  `mb_conv_c24_h56_k1_f16`, `mb_conv_c256_h14_k3_f32`,
  `mb_depthwise_c144_h56_s1_f16`, `mb_depthwise_c144_h56_s2_f16`): one
  session median far above the rest doubles into a half width larger than
  the centre. Those bands catch a slowdown only, and print as
  `0 (slowdown only)`.

The full table of old against new bands is in the engineering log's P5
entry.

## Validation

Two full `regression_baseline.py check` runs against the re-derived
baseline, at e79e87c in a clean worktree, in fresh sessions not used to
derive it, each made by `scripts/band_study.py condition`
(`experiments/p5/band-validation/`):

| Check | Condition | Thermal zone over the cells | Single session excursions | Confirming session | Confirmed failures |
|---|---|---|---|---|---|
| cold, 09:07 to 09:12 UTC | 30.0 min idle, then the check's own compile of the 38 members | 35 to 37 degrees | `lenet` device time 39.74 us against 29.04 to 36.74 | 32.76 us, inside | 0 |
| warm, 09:22 to 09:28 UTC | 10.1 min of clean rebuilds of `build-ci` (32 rounds) | 41 to 52 degrees | `mb_matmul_m197_k192_n576_f16` device time 43.85 us against 26.28 to 37.21, and host latency 94.70 us against 53.85 to 92.85 | 31.85 and 76.50 us, inside | 0 |

Every other member passed both checks outright: blob, outputs and both
bands. **Both checks have zero confirmed failures, so the re-derived
bands pass the acceptance criterion.** Three single session excursions,
in two members, were cleared by their confirming sessions; the members
are among those that switch between clock levels.

**The prediction, answered** (`p5-band-robustness`, not edited):

| Point | Predicted | Measured | |
|---|---|---|---|
| Single session excursions against the second study's bands | 8 to 40 | 23 of 608 pairs | met |
| More in the warm sessions than in the cold ones | warm > cold | 12 against 11 | met on the letter; no real difference, and the reason given (heat) was wrong |
| Median re-derived device half width | 15 to 27 % | 23.3 % | met |
| Confirmed failures in the two validation checks | 0 | 0 | met |
| Single session excursions in the two validation checks | at most 3 | 3 | met, at the limit |

One statement in the prediction's background was inaccurate: it gave the
second study's thermal zone as about 33 degrees. Its cells read 31 to 43,
median 36; the checks that failed read 38 to 44.

## Decision

1. **The baseline's bands come from the second study and the band
   robustness study together**, 14 sessions per member, with the band
   rule of ADR 0041 unchanged. `regression_baseline.py record` pools
   them, `verify` re-derives them in CI.
2. **The confirm rule stays.** Both validation checks needed it: a single
   session of a small member still lands outside a band now and then, and
   the confirming session cleared each one.
3. **Checks record their condition** (`--condition`, filled in by
   `band_study.py condition`), so a failure can be read against the state
   of the laptop.
4. **A band whose lower limit is below zero is shown as
   `0 (slowdown only)`**, in the check's output and the docs; the
   arithmetic is unchanged.

## Consequences

- The device bands are wider: a median half width of 23.3 percent of the
  centre. A real slowdown has to be larger than that, or repeat across
  the confirming session, to be caught for a small member; for the
  trained models, which settle, the device bands stay at 5.5 to 20.7
  percent.
- Five host bands catch slowdowns only. One very slow session median
  doubles into a half width larger than the centre; a rule that is
  robust to a single outlier (a quantile of 14 sessions instead of twice
  the largest deviation) would be narrower, but changing the rule was out
  of this study's scope and is an open question.
- 14 sessions over about eight and a half hours (00:05 to 08:35 UTC) of
  one laptop are still one night and one laptop. A driver
  update or another machine needs its own studies (a re-baseline, spec
  Section 20).
- The trained models ran 2 to 7 percent faster in the morning study than
  in the night one, inside their bands. If that drift continues, the
  bands for the steady members will need sessions from more days.
