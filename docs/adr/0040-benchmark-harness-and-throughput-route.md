<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 40. The benchmark harness, and throughput through OpenVINO's asynchronous API

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 15 asks for warmup then N measured runs, the median, the IQR
and a 95 percent bootstrap interval, device time apart from host latency,
throughput with K requests in flight, cooldown between cells, and the
compile time distribution with its cache state. The P5 brief adds that
`npu-run` may need several executions in flight to measure throughput,
and that the route taken, npu-run extended or OpenVINO's asynchronous API,
is recorded here with the reason.

## Decision

`scripts/run_benchmarks.py` (`docs/MEASUREMENT.md`), shaped like v2's
harness (ADR 0039):

- **The matrix** is suite member x optimisation level (`-O0`, the only one
  yet) x precision (what the member is: `fp16`, or `int8-qdq` for the four
  members with quantize and dequantize) x mode (`latency`, `throughput`,
  `compile`). It is computed from `models/suite.json`, never written out.
- **`prepare` compiles once.** Every member is compiled with npu-compile's
  pins (offline, whose blob is the device's, ADR 0034), plus a second blob
  with `PERF_COUNT=YES` for the profile, which is a different blob and is
  recorded as one. Every later run is checked against these blobs' sha256.
- **Latency**, per cell: a cooldown (2 s), the machine state, then one
  npu-run process with a warmup of 20 runs and then 2000 ms of back to back
  runs (`--warmup-ms`, because the NPU's clock takes up to 700 ms of
  sustained work to settle, ADR 0041), and N back to back runs (200), device
  time from the global timestamps (ADR 0019) beside host latency and host
  overhead, every sample kept; then a second npu-run process on the
  profiling blob (30 runs) for the per layer profile, whose own device time
  is kept apart, because profiling changes the blob and adds work between
  runs. The order of cells can be shuffled with a seed, which the variance
  study does per session.
- **Statistics** (`npu_bench.stats`): NumPy's linear percentiles, as npu-run
  uses, and a percentile bootstrap of the median with a fixed seed and
  2000 resamples, so the same samples always give the same interval.
- **Compile time**, per member: five fresh processes, each compiling the
  member's IR once cold (the first compile in the process, which loads the
  compiler library) and four times warm, with npu-compile's pins plus
  `NPU_BYPASS_UMD_CACHING=YES`, and no `CACHE_DIR`. The pinned PLUGIN
  compiler runs in process and never used the driver's cache (ADR 0034);
  the bypass is set so "cold" keeps its meaning if a later phase pins the
  DRIVER compiler, and every blob is checked to equal the pinned blob.
- **Safety.** Performance cells refuse to start off AC power (spec Section
  15) and re-check before each cell. Every npu-run wait has its timeout,
  every process its timeout, every OpenVINO wait `wait_for`; a timeout ends
  the run with exit 3 and nothing is done to the device. Power plans,
  modes and vendor profiles are read, never set.

**Throughput goes through OpenVINO's asynchronous API**, not through
npu-run:

- K infer requests on one `import_model` of the pinned blob are kept in
  flight: the oldest is waited on with `wait_for` (10 s) and resubmitted at
  once; completions are counted over ten windows of one second after one
  second of warmup, for K of 1, 2 and 4, each member in a fresh process
  under a process timeout. The result is inferences per second as a
  distribution over windows, measured on the host; there is no device time
  for overlapping executions.
- Why not npu-run: one graph, one command list and one fence per process
  is what makes its device time exact (two global timestamps around one
  execution, ADR 0019). K in flight needs K command lists, K sets of bound
  buffers and K events, and the timestamps of overlapping executions no
  longer bound one execution each. That is a second runtime design, with
  its own tests, for a number an application gets through OpenVINO anyway.
  OpenVINO's NPU plugin runs the same blob and agrees with npu-run bit for
  bit (ADR 0021), and its asynchronous queue is how an application would
  obtain throughput, so measuring through it reports what an application
  gets.
- The cost, recorded: throughput is host observed and includes OpenVINO's
  own submission overhead; it is not comparable with npu-run's device time
  and is reported beside it, never subtracted from it. If a later phase
  needs device time with K in flight, npu-run grows a second mode then, with
  this record superseded.

## Consequences

- Every cell writes one result file through the schema (ADR 0039), named
  `<member>-O0-<precision>-<mode>.json`.
- The run counts here are the variance study's outcome (ADR 0041).
- Measured (`experiments/results/*-throughput.json`): with four requests
  in flight, 27 of the 38 members complete more inferences per second than
  one over their settled device time, by up to 37 percent
  (`mb_qdq_matmul_per_tensor_i8`). So either executions overlap in part on
  the device, or the timestamped interval of one execution includes work
  that the next can overlap; which is not known from public information.
  Neither number is wrong; they answer different questions, and the
  README prints both.
- `PERFORMANCE_HINT` stays `LATENCY` (ADR 0034): the throughput cells
  measure the latency blob with more requests in flight, not a blob
  compiled for throughput. A throughput hint gives another blob and would
  be a separate cell.
