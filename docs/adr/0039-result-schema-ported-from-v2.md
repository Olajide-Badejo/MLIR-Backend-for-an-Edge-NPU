<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 39. The result schema, manifest, content hash, predictions and regression baseline, ported from v2 at e1a94d3

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 5 lists the result schema, manifest and content hash, and the
regression baseline tooling, among the tooling to port from v2, each with
an ADR naming the source commit; ADR 0017 deferred them to the phase that
uses them. Spec Section 15 says what a 3.0.0 manifest must hold, and law 3
says no number is published unless a committed result with that manifest
reproduces it. P5 is the first phase that writes timing results.

The source is the v2 tree at **e1a94d3** (tag `v2.0.0`, branch `v2`), read
with `git show v2:<path>` and never checked out.

## Decision

| 3.0.0 file | v2 source at e1a94d3 | What was kept, what changed |
|---|---|---|
| `python/npu_bench/results.py` | `python/npu_frontend/results.py` | Kept: one JSON per cell written through a `.tmp` rename; a schema version a reader refuses to guess past; every key present, a null always beside a `<field>_null_reason` and a value never beside one; reasons written once in a table; a content hash over the sources for staleness, not the git sha; `field_at` and `values_of`, which refuse a typo and a null instead of reading them as zero. Changed: the fields are the NPU's (kinds `latency`, `throughput`, `compile`, `variance`; device time, host latency and host overhead as distributions; the per layer profile), the manifest is spec Section 15's (driver, compiler version and type, OpenVINO, device architecture, power source, power scheme and mode, vendor profile, CPU load, thermal reading), performance cells off AC power are refused, and the writer puts lists of samples on one line. Dropped: everything of the simulator (cycles, DRAM bytes, roofline, SCALE-Sim, Accelergy, the scratchpad budget in the cell key). |
| `python/npu_bench/predictions.py` | `python/npu_frontend/predictions.py` | Kept: the machine read header (id, written, result field, direction, magnitude bracket, answered at) and the two required sections; the ancestor test by `git merge-base --is-ancestor`; v2's D-0042 (a git exit that is not an answer raises) and D-0041 (a history question in a shallow checkout is refused). Added: `revisions`, so a test proves an entry was never edited after it landed. |
| `scripts/regression_baseline.py`, `python/npu_bench/bands.py` | `scripts/regression_baseline.py` | Kept: record and check as two modes, a versioned baseline file, a failure that says what moved. Changed: v2 compared a deterministic simulator with zero tolerance; here correctness stays exact per blob (ADR 0021) and timing gets bands derived from the variance study (ADR 0041), never equality. A `verify` mode re-derives the committed baseline from the committed variance results, which CI runs. Dropped: the lit, gtest and pytest count halves, which this tree's CI already covers. |
| `scripts/run_benchmarks.py` | `experiments/run_benchmarks.py` | The shape only (ADR 0040): the matrix computed, cells serial, one result file each through the schema. |
| `test/Python/test_result_schema.py`, `test_predictions.py`, `test_regression_baseline.py`, `test_traceability.py` | the same names | Each rewritten for the new fields; the rule that every check is also shown failing is kept. |

`npu_bench.environment`, which reads the machine's state for the manifest,
is new: v2 ran in a container and had nothing comparable to record.

## Consequences

- A result written by the harness and a result read by a test or the
  README check go through one validator, so a field cannot drift between
  writer and reader.
- A result that predates a schema change is refused, not guessed at; a
  change of shape bumps `SCHEMA_VERSION` and is declared in
  `docs/BREAKING_CHANGES.md` first.
- The prediction tests need history; CI's Python jobs check out with
  `fetch-depth: 0`.
