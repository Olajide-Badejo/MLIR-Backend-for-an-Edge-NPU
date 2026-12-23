<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# P1 results

Measured on the Intel NPU 5010 of the development laptop, driver
32.0.100.4841, OpenVINO 2026.5.1, on AC power. Each file carries its own
manifest (commit, tool and driver versions, time, configuration).

| File | Written by | What it holds |
|---|---|---|
| `oracle.json` | `python scripts/oracle_run.py --sessions 5 --runs 10 --json experiments/p1/oracle.json` | For each reference model: bitwise agreement of npu-run with OpenVINO's `import_model` on the same blob, determinism within each path over 50 runs (5 sessions of 10), and whether two compiles give the same blob |
| `profile_crosscheck.json` | `python scripts/profile_crosscheck.py --samples 20 --json experiments/p1/profile_crosscheck.json` | npu-run's per layer profile against OpenVINO's `PERF_COUNT` profile of the same blob: names, order, types, execution units and times, with every sample of both tools |

Summary of these runs:

- All four models (conv, matmul, eltwise, cnn) agree bitwise, both paths are
  deterministic over 50 runs, and the compile is deterministic: equality is
  the correctness baseline (ADR 0021).
- The profiles agree on names, order, types and execution units for every
  layer. DPU and DMA times agree to about 1 us. SHAVE layer times are bimodal
  (about 6 us or about 28 to 40 us depending on run history), which is why
  their medians differ between the tools; the `notes` field of
  `profile_crosscheck.json` explains it, and D-0076 covers the profiling
  query behaviour found on the way.

Paths in the manifests are system paths only (`C:\WINDOWS\...`); npu-run
records blob and input files by basename.
