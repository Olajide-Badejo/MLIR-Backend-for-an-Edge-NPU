<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the spread of the suite on the NPU 5010 once its clock has settled

- **id:** p5-steady-spread
- **written:** 2026-12-24
- **result field:** `metrics.across_sessions.device_us.range_rel`, `metrics.across_sessions.host_us.range_rel`, `metrics.within_session.device_us.iqr_rel_median`, `metrics.across_sessions.device_us.median_of_session_medians`
- **direction:** with two seconds of warmup the device time is faster than the first study's for every member, and spreads less within a session and between sessions than in the first study; host latency still spreads more than device time
- **magnitude bracket:** within session device IQR over median: median over the 38 members between 0.5 and 4 percent; device session range: median over members between 1 and 6 percent, worst between 3 and 25 percent; host session range: median between 5 and 40 percent, worst between 15 and 120 percent; the median of session medians within 5 percent of the clock ramp's steady level for at least 34 of the 38 members
- **answered at:** P5

## Hypothesis

Written after the first study (`experiments/p5/variance`, prediction
`p5-session-spread`) and after `experiments/p5/clock_ramp.json`, before the
second study runs.

**What I had seen when writing this.** The first study warmed up for 20
runs and timed 200 back to back. Its device time falls through those runs
with a lag one autocorrelation near 1, and the clock ramp shows why: from
an idle device, device time falls to about half over the first few hundred
milliseconds of back to back runs (`resnet18` 812 to 418 us,
`vit_tiny_patch16_224` 2217 to 964 us, `lenet` 59 to 32 us), and every
member is within 5 percent of its steady level after 300 to 700 ms. Some
small members keep moving between levels afterwards: for 8 of them more
than 20 percent of the later 100 ms windows lie outside that band. The first study's
200 runs lasted between about 30 and 300 ms, so it measured the ramp: its
median session range was 22.6 percent and its median within session IQR
10.1 percent of the median.

The second study: 6 sessions, 15 minutes apart, each a fresh process
running every member once in a shuffled order: 20 warmup runs and then
back to back warmup until 2000 ms have passed, then 200 timed runs in the
same npu-run process; then a profiled npu-run process of 30 runs after the
same warmup.

1. **Every member is faster than in the first study**, because every timed
   run is at the settled clock.
2. **Device time barely spreads within a session**: the IQR is a few
   percent of the median, because the trend that made the first study's IQR
   is gone. Median over members between 0.5 and 4 percent.
3. **Device time spreads little between sessions**: median session range
   between 1 and 6 percent, worst between 3 and 25 percent. The small
   members of the clock ramp still move by several percent after settling,
   so the worst is not small.
4. **Host latency still spreads more than device time**: median session
   range between 5 and 40 percent, worst between 15 and 120 percent. The
   Windows side does not settle with the NPU's clock.
5. **The steady level is reproducible**: the median of session medians is
   within 5 percent of the clock ramp's steady level, measured in another
   process at another time, for at least 34 of the 38 members.

## What would falsify it

A member whose median of session medians is not below the first study's; a
median within session device IQR outside 0.5 to 4 percent; a median device
session range outside 1 to 6 percent, or a worst outside 3 to 25; a median
host session range outside 5 to 40 percent, or a worst outside 15 to 120,
or a median host range not above the median device range; fewer than 34
members within 5 percent of the clock ramp's steady level.

## How this gets checked

`scripts/variance_study.py summarise --prediction p5-steady-spread` writes
`experiments/p5/variance-steady/`, whose every file names this prediction by
`prediction_id` and by the commit that added it. The answer goes in ADR 0041
and the engineering log, each point marked met or not. This file is not
edited after it lands; `test_predictions.py` checks that.
