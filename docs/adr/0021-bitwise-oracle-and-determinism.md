<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 21. The correctness baseline on the NPU is bitwise equality, per blob and driver

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P1, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 9 makes OpenVINO's `import_model` of the same blob the oracle
for `npu-run`, and carries a **[TO VERIFY P1]** item: run to run
determinism on the NPU. If it did not hold, a tolerance would replace
equality, with the reason recorded. Every later phase's correctness checks
depend on which of the two it is.

## Decision

The measurement (`scripts/oracle_run.py`, results in
`experiments/p1/oracle.json`):

- Four reference models: `conv` (the probe convolution), `matmul`
  (`[16,64] x [64,32] + b`), `eltwise` (`sigmoid(tanh(x*a + b)*x - c)` on
  `1x16x16x16`, which puts work on the SHAVE cores) and `cnn`
  (conv, ReLU, pool twice, fully connected, softmax on `1x3x32x32`), all
  FP32, seeded inputs.
- Each compiled twice with `NPU_COMPILER_TYPE=PLUGIN`; the exported blob is
  then run 5 sessions of 10 runs through OpenVINO and through npu-run (a
  fresh process per session, no warmup), 50 runs per path per model, with
  the SHA-256 of every output of every run.

| Model | Blob bytes | Compile deterministic | OpenVINO distinct outputs (50 runs) | npu-run distinct outputs (50 runs) | npu-run vs OpenVINO |
|---|---|---|---|---|---|
| conv | 45,185 | yes | 1 | 1 | bitwise equal |
| matmul | 61,569 | yes | 1 | 1 | bitwise equal |
| eltwise | 106,625 | yes | 1 | 1 | bitwise equal |
| cnn | 102,529 | yes | 1 | 1 | bitwise equal |

Driver 32.0.100.4841, OpenVINO 2026.5.1, NPU compiler 8.5 (plugin), AC
power, 2026-12-23.

So the **[TO VERIFY P1]** item closes as verified: on this platform the NPU
is deterministic run to run and session to session, and npu-run's output is
bit for bit OpenVINO's. The decision:

- **The correctness baseline is exact equality**, per blob and per driver:
  for the same blob on the same driver, any output that differs in any bit
  from the recorded one is a failure. No tolerance is introduced, so none
  is recorded in DEFECT_LOG.
- **The scope is the blob, not the model.** The NPU's FP32 path runs in
  reduced precision internally (the probe's error bound, P0), so the NPU's
  output differs from a CPU reference; that difference is measured against
  a derived bound, not equality. Equality applies between two executions of
  the same blob.
- **A driver or compiler update re-baselines.** The manifests record both
  versions, and a mismatch after an update is investigated, not absorbed.

The gate can fail: `oracle_run.py --inject-flip` flips one bit of npu-run's
first output before the comparison and the oracle exits 1 naming the model
(`test_oracle_goes_red_on_a_flipped_byte`, and by hand on 2026-12-23: one
differing byte, 1 ulp, exit 1).

## Consequences

- Later phases compare their own runtime results to recorded outputs with
  `==` on bytes, and any nondeterminism found later is a defect with a
  DEFECT_LOG entry before any tolerance is considered.
- Timing is not deterministic and is never compared for equality: it is
  reported as distributions (ADR 0019). SHAVE layer times in particular are
  bimodal (`experiments/p1/profile_crosscheck.json`).
- Four small FP32 models are the evidence. Larger models, other precisions
  and concurrent workloads may show nondeterminism this study could not;
  each phase that adds them runs the same study.

## Alternatives considered

- **A tolerance from the start.** Rejected: it would hide exactly the
  nondeterminism the study was asked to find, and there was none to hide.
