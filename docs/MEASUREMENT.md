<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Measurement: the harness, the result files, the bands and the predictions

*Diataxis type: reference, with how-to sections.*

Every timing number of this project is measured on the Intel NPU 5010 of
the development laptop by the scripts below, written through one schema,
and reported as a distribution (law 4). No number goes into the README or a
document unless a committed result file reproduces it (law 3,
`test_traceability.py`). The decisions are ADRs 0039 (the schema and the
port from v2), 0040 (the harness and the throughput route), 0041 (the
variance study and the runs per cell), 0042 (energy), 0043 (coverage) and
0044 (the bands from cold and warm sessions).

## How to run it

Inside the project venv, on AC power, with the tools built (`docs/BUILD.md`)
and the suite fetched (`scripts/fetch_suite.py`). Results are only
committed from a clean tree: the manifest records `git_dirty`, and
`test_result_schema.py` refuses a committed result measured dirty.

```
python scripts/run_benchmarks.py prepare --work W
python scripts/run_benchmarks.py latency --work W --warmup-ms 2000   # experiments/results/
python scripts/run_benchmarks.py throughput --work W
python scripts/run_benchmarks.py compile --work W
python scripts/variance_study.py run --work W --raw R --warmup-ms 2000   # six sessions, 15 minutes apart
python scripts/variance_study.py summarise --raw R --out experiments/p5/variance-steady \
    --prediction p5-steady-spread
python scripts/clock_ramp.py --work W                      # experiments/p5/clock_ramp.json
python scripts/band_study.py run --work W --raw R3 --load-build build-ci   # cold and warm sessions
python scripts/variance_study.py summarise --raw R3 --out experiments/p5/band-robustness \
    --prediction p5-band-robustness
python scripts/band_study.py excursions --variance experiments/p5/band-robustness \
    --baseline-rev REV --out experiments/p5/band-robustness/excursions.json
python scripts/run_benchmarks.py latency --work W --warmup-ms 2000 \
    --prediction p6-cost-model-error --out experiments/p6/validation/s1
python scripts/cost_sweep.py latency --work SW --out experiments/p6/sweep/s1   # docs/COST_MODEL.md
python scripts/regression_baseline.py record               # experiments/baseline/
python scripts/regression_baseline.py check --work W2      # the local regression check
python scripts/band_study.py condition warm --load-build build-ci -- \
    python scripts/regression_baseline.py check --work W3  # a check under a recorded condition
python scripts/shave_modes.py --work W                     # experiments/p5/shave_modes.json
python scripts/energy_sources.py --work W                  # experiments/p5/energy_sources.json
```

`W` is a scratch directory (blobs, inputs and IR are never committed).
Each script's docstring has its options and exit codes; all of them refuse
to measure on battery (exit 2) and stop on a device timeout (exit 3),
doing nothing to the device. Do not use the NPU for anything else while a
measurement runs, and keep the machine otherwise quiet: host latency feels
every other process. Power plans, the power mode and the vendor profile are
recorded, never set.

## The cells

The matrix is suite member x optimisation level x precision x mode, named
`<member>-<level>-<precision>-<mode>`:

- **member**: the 38 of `models/suite.json`;
- **optimisation level**: `O0` for the P5 matrix and the variance study;
  P8 measured `O1`, `O2` and the leave one out variants of `O2` under
  `experiments/p8/latency/<session>/<variant>/`, two sessions at this
  protocol, read by `scripts/ablation.py` (ADR 0060);
- **precision**: what the member is: `fp16` (every float member computes in
  f16 on the NPU, ADR 0033), or `int8-qdq` for the four members with
  quantize and dequantize;
- **mode**: `latency`, `throughput` or `compile`; the variance study's
  per member files are kind `variance`.

## The result file (`npu-result`, schema version 1)

Every file has every key; a field that could not be measured is `null`
with a `<field>_null_reason` beside it (`npu_bench.results.NULL_REASONS`).

| Key | Content |
|---|---|
| `schema`, `schema_version`, `kind` | `npu-result`, `1`, one of `latency`, `throughput`, `compile`, `variance`. |
| `cell` | `member`, `group`, `opt_level`, `precision`, `mode`, `name`. |
| `content_hash` | sha256 over this project's C++ and Python sources, the suite manifest, the lock file and the harness: when it differs from the current tree's, the result is stale. |
| `manifest.git_sha`, `git_dirty` | The commit the run's code came from; dirty means tracked or untracked files outside `experiments/` differed. |
| `manifest.timestamp_utc`, `os`, `python`, `cpu_model` | When and where. |
| `manifest.driver_version`, `compiler_type`, `compiler_version`, `openvino_version`, `device_architecture`, `device_name` | From OpenVINO's NPU properties, as npu-compile records them. |
| `manifest.power_source` | `source` (`ac`, `battery`, `unknown`), the battery charge, from `GetSystemPowerStatus`. A performance cell off AC is refused by the writer. |
| `manifest.power_mode` | The active power scheme (GUID and name) and the power mode overlay of the Settings slider, effective and actual (GUID and name), from `powrprof`. |
| `manifest.vendor_profile` | ASUS Armoury Crate's operating mode, raw from its registry key; ASUS does not document the values, so they are compared, not named. |
| `manifest.cpu_load_at_start` | The busy share of all logical processors over one second before the cell (`GetSystemTimes`). |
| `manifest.thermal_at_start` | Every ACPI thermal zone in degrees Celsius (`Thermal Zone Information` counters): the firmware's view, not a die sensor. |
| `manifest.tools` | npu-run's file sha256, the commit and dirty state it was built from, and the driver's UMD file version it loaded. |
| `manifest.blob` | The blob's file, sha256 and size, and the model, IR (`.xml`, `.bin`) and input hashes it came from. |
| `manifest.pins`, `session`, `run_order_position`, `cooldown_s` | npu-compile's pins; the session label and the cell's position in it; the cooldown before it. |
| `manifest.condition` (optional) | `label` (`cold` or `warm`) and `detail`, what made the condition (`scripts/band_study.py`); absent from results measured without one. |
| `energy` | `npu_energy_mj_per_inference` and `package_energy_mj_per_inference`, both null with their reason (ADR 0042). |
| `prediction_id`, `prediction_sha` | The prediction this result answers and the commit that added it, or both null. |
| `metrics` | By kind, below. |

A **summary** (`npu_bench.stats.summary`) is `n`, `median`, `p25`, `p75`,
`iqr`, `ci95_low`, `ci95_high` (a percentile bootstrap of the median, 2000
resamples, seed 20261223, named in `ci95_method`), `min`, `max`, `mean`.
Percentiles are NumPy's linear method, as npu-run's.

**`latency`**: `warmup` (runs) and `warmup_ms` (back to back time after
them, npu-run `--warmup-ms`), `warmup_done` (the runs and milliseconds the
warmup took), `runs`; `device_us` (the global timestamps around
the graph execute, ADR 0019), `host_us` (submit to the return of both
waits), `host_overhead_us` (per run, host minus device), each a summary;
`samples_device_ns`, `samples_host_ns`; `output_sha256` after the last run;
`profile`: the profiling blob's hash and whether it equals the pinned one
(it does not: `PERF_COUNT` changes the blob), its own device time while
profiling, how npu-run lined the runs' layers up (`layers_aligned_by`:
`name`; `position` in results from before D-0086), how many runs listed
them in another order (`runs_reordered`), and per layer `name`,
`layer_type`, `exec_type`, a summary of `duration_us` (the span: first
task's start to last compute task's end) and every sample; since P6 also
summaries of `dpu_us`, `sw_us` and `dma_us` (each engine's busy time, summed
over the layer's tasks, tiles and DMA engines) and `start_us_last_run`.
The cost model predicts the busy times, not the span (ADR 0045). A sweep
result (`scripts/cost_sweep.py`, group `sweep`) also carries
`manifest.sweep_model`: the generator, its version, the model's name, op,
precision, parameters and sha256, which must equal the blob's
`model_sha256`.

**`throughput`**: `route` (ADR 0040), `in_flight` (the K values),
`window_s`, `windows`, and per K a summary of inferences per second over
the windows with every window's rate; `optimal_number_of_infer_requests` as
the compiled model reports it.

**`compile`**: `processes`, `warm_per_process`, summaries `cold_ms` (the
first compile in a fresh process, which includes loading the compiler
library) and `warm_ms` (later compiles in the same process), every sample,
`cache_state` (the configuration, no OpenVINO model cache, the driver's
cache bypassed, what cold and warm mean), and `blob_equals_pinned`.

**`variance`**: `sessions` (per session its manifest, the device and host
summaries and samples, the output hashes, the profile, and the bimodality
of its device time); `within_session` (per metric, each session's IQR and
interval width over its median); `across_sessions` (per metric, the session
medians, their median, range and largest deviation, absolute and relative,
and a robust standard deviation; whether the blob and the outputs were
identical in every session); `bimodality` (of the pooled device time, how
many sessions were bimodal, and per profiled layer its pooled durations and
verdict, pooled by name; `null` with `layers_null_reason` for sessions
profiled by position, D-0086); `runs_per_cell` (ADR 0041).

**Bimodality** (`npu_bench.stats.bimodality`) splits the samples at Otsu's
threshold and calls them bimodal when the two groups' medians are more than
four times the larger group's robust standard deviation apart and the
smaller group holds at least five percent of the samples.

## The warmup, and the clock ramp

From idle, the NPU's device time falls to about half over the first 300 to
700 ms of back to back work and then holds
(`experiments/p5/clock_ramp.json`, `scripts/clock_ramp.py`): a warmup
counted in runs leaves a long graph and a short one at different points of
that ramp. Cells therefore warm up by time, `--warmup-ms 2000`, about three
times the slowest member's settling time, after the usual 20 runs; the
result is the time of a busy NPU, and an inference on an idle NPU is
slower. The first variance study ran with 20 warmup runs only and measured
the ramp; it stays committed as that finding (ADR 0041).

## The variance studies

A session is a fresh harness process after a cooldown, running every member
once in an order shuffled by the session's index. Six sessions start 15
minutes apart. Within a session, the spread is that of one npu-run
process's back to back runs; across sessions, that of the per session
medians. `experiments/p5/variance/` is the first study (20 warmup runs,
prediction `p5-session-spread`), `experiments/p5/variance-steady/` the
second (20 runs and 2000 ms, prediction `p5-steady-spread`), which the
baseline and the README use. Their answers, and how many runs a cell needs,
are ADR 0041.

## Layer profiles and the SHAVE modes

The driver lists a run's profiled layers in an order that changes from run
to run where branches run side by side, so npu-run lines every run up by
layer name (D-0086), and gives a fresh profiling query to every timed run,
the first included (D-0087). `scripts/shave_modes.py` surveys every member
at the settled clock, pooled by name over three processes, and then runs
the members with a bimodal layer under controlled histories: no warmup,
the first study's, the settled clock, and idle gaps before each run.

## The regression baseline and its bands

`experiments/baseline/baseline.json` is derived by
`regression_baseline.py record` from the committed variance studies at the
settled clock, the second study and the band robustness study, their
sessions pooled per member (`VARIANCE` in the script; `--variance`, repeated,
names others). CI re-derives it (`verify`), so it cannot drift from its
data. `--baseline` names the file: the one `record` writes and the one
`check` and `verify` read. A check repeats the study's
protocol (warmup runs, warmup milliseconds, timed runs), recorded per
member in the baseline.

- **Correctness is exact per blob.** A changed blob for an unchanged
  compiler input (the IR's `.xml` and `.bin`), or a changed output hash for
  an unchanged blob and input, is a regression. A changed input or a
  changed driver, compiler or OpenVINO version asks for a re-baseline (exit
  4), recorded in `docs/BREAKING_CHANGES.md` (spec Section 20).
- **Timing is banded.** Per member and per metric (device median, host
  median): centre, the median of the pooled session medians; half width, the
  largest of twice the largest session deviation, two percent of the
  centre, and an absolute floor (1 us for device time, 10 us for host
  latency). The reasons are in `npu_bench.bands`. A member whose check
  session lands outside a band, either way, on timing alone, is measured
  again in a fresh session, and fails only if the same metric is outside
  its band again (ADR 0041).
- **A lower limit below zero prints as 0, slowdown only.** A member whose
  session medians spread widely can get a half width larger than its
  centre. No median can be below zero, so that band only catches a
  slowdown; the check's output and the docs show the limit as
  `0 (slowdown only)`, and the baseline keeps the arithmetic's value.

`regression_baseline.py check` runs locally on the NPU; `--inject hash` and
`--inject slow` prove it fails. Its `check.json` names the baseline it
read, the condition, the members it confirmed and every finding.

### Conditions

`scripts/band_study.py` measures sessions in the two conditions a
developer runs a check in, and records the label and what made it in every
manifest (`manifest.condition`, optional; results from before it have
none), next to the ACPI thermal reading and the power mode:

- **cold**: at least 30 minutes with no NPU work and no heavy CPU work from
  this project's processes;
- **warm**: directly after at least 10 minutes of sustained CPU load, clean
  rebuilds of a build tree (`cmake --build DIR --clean-first`).

`band_study.py condition cold|warm ... -- COMMAND` makes one condition and
runs `COMMAND` with `--condition` and `--condition-detail` appended; that is
how the validation checks of ADR 0041 ran. Nothing changes a setting. CI checks the schema, the band arithmetic
and the committed baseline without a device.

## Predictions

A prediction is a file in `experiments/predictions/` with a machine read
header (`id`, `written`, `result field`, `direction`, `magnitude bracket`,
`answered at`) and two sections, `## Hypothesis` and
`## What would falsify it`. It is committed before the measurement it
predicts, in an earlier commit, and never edited: `test_predictions.py`
requires every result that names it to be measured at a descendant of the
commit that added it, and the file to have been touched by that one commit
only. A wrong prediction stays as written; the answer goes in the ADR and
the engineering log beside it.

## Energy

No NPU power source is exposed on Windows 11 Home without an install, and
the package RAPL counter that is exposed cannot isolate the NPU; every
energy field is null with that reason. ADR 0042 and
`experiments/p5/energy_sources.json` have the inventory and the
measurement behind it.
