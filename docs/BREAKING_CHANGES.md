<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Breaking changes

*Diataxis type: reference.*

This file records every deliberate break: a change to the recorded baseline,
to a public interface, or to the environment the numbers depend on. Each entry
is written **before**, or in the same change as, the thing it describes, never
after. An entry written after a number moved is an explanation; one written
before is a decision.

Per spec Section 3, an NPU driver or NPU compiler version change is an entry
here too, because it can move every measured number at once and triggers
re-baselining.

Each entry gives the date, the phase, what breaks, why, and what a reader who
depended on the old behaviour should do.

## From v2 to v3, plainly

Release 3.0.0 is not an upgrade of 2.0.0. It is a different compiler for a
different machine, built in the same repository.

| | v2 (`v2.0.0`, e1a94d3) | v3 (3.0.0) |
|---|---|---|
| Target | a simulated edge NPU, defined by this project | the Intel NPU 5010 in the owner's laptop, a real device |
| Native code | this project's ISA, binary format and encoder | Intel's NPU compiler, from OpenVINO IR (spec Option 1) |
| Execution | this project's C++ simulator | the device, through Level Zero (`npu-run`) or OpenVINO |
| Performance numbers | simulated cycles from an analytical cost model | measured device time and host latency, as distributions with a full version manifest |
| Dialects | a tensor dialect and an instruction dialect with an explicit memory model | `npu` (tensor level) and `ovir` (OpenVINO opset) |
| Tools | `npu-opt`, the encoder, the simulator | `npu-opt`, `npu-translate`, `npu-run`, `npu-objdump`, `npu-compile` (Python) |
| Toolchain | its own LLVM pin | LLVM and MLIR 23.1.8 built with MSVC, Python 3.12, OpenVINO 2026.5.1, native Windows |
| Repository | `MLIR-Backend-for-a-Simulated-Edge-NPU` | renamed `MLIR-Backend-for-an-Edge-NPU`; GitHub redirects the old address |

**Nothing of v2 builds or runs from the v3 tree**, and no v2 number is
comparable with a v3 number: a simulated cycle count and a measured device
time are different quantities. v2 stays at the tag `v2.0.0` and on the
branch `v2`, v1 at `v1.0.0` and on `v1`.

**Ported on purpose, each under an ADR naming its source commit** (spec
Section 5): the ONNX importer core and mapping table (ADR 0027), the
seeded model generator, the numpy reference interpreter (ADR 0029), the
result schema, manifest and content hash (ADR 0039), the regression
baseline tooling, the dash lint, the REUSE setup (ADR 0017), the coverage
scripts, and the report's structure (ADR 0062). The kept logs
(`CHANGELOG.md`, `docs/ENGINEERING_LOG.md`, `docs/DEFECT_LOG.md`) continue
across the line; ADRs continue from 0015 and defects from D-0073.

## Entries

### 2026-12-22, P0: the v2 source tree is removed

- **What breaks:** everything in the v2 tree. Commit 0f25cf1 on
  `phase/v3-p0-foundations` removes the simulated NPU's compiler, ISA, binary
  format, simulator, cycle cost model, benchmarks, results and their CI. None
  of it builds or runs from the 3.0.0 tree.
- **Why:** release 3.0.0 targets the real Intel NPU 5010 instead of a simulated
  machine (spec Section 0.1). Two compilers for two machines in one tree would
  leave every build, lit run and reachability check to guess which one it
  meant.
- **What to do instead:** v2 is tagged `v2.0.0` and kept on the branch `v2`,
  both at e1a94d3; its unfinished INT8 phase is on `phase/p14-int8`. v1 is at
  `v1.0.0` and on the branch `v1`.
- **Carried forward unchanged:** `CHANGELOG.md`, `docs/ENGINEERING_LOG.md`,
  `docs/DEFECT_LOG.md`, `report/references.bib`, `LICENSE` and `LICENSES/`.
- **Numbering:** ADRs continue from 0015 and defect ids from D-0073, so nothing
  collides with v2 history.

### 2026-12-24, P5: npu-run's profile lines layers up by name; the first regression baseline

- **What breaks:** npu-run's JSON (`npu-run/1`). `profile.layer_count_consistent`
  is gone; in its place are `aligned_by` (`name`), `layers_aligned`,
  `runs_reordered`, `runs_without_layers` and, when the names do not line
  up, `alignment_error`. A layer's samples are now that layer's in every
  run; before, a sample could be another layer's (D-0086, D-0087).
  `config.warmup_ms` and `timing.warmup_runs` and `timing.warmup_elapsed_ms`
  are new.
- **Why:** the per layer samples were wrong for models whose branches run
  side by side, and the warmup needs a time as well as a count (ADR 0041).
- **What to do instead:** read `profile.layers_aligned` where
  `layer_count_consistent` was read. Per layer numbers from an npu-run
  before 643f49c are not per layer for branched models; the first variance
  study's are null for that reason.
- **`regression_baseline.py --out` is now `--baseline`** in every mode, since
  `check` and `verify` read the file it names; `baseline.json`'s
  `derived_from` is a list of variance directories, with `derived_by`
  beside it.
- **The first baseline:** `experiments/baseline/baseline.json`, derived
  from `experiments/p5/variance-steady` and `experiments/p5/band-robustness`
  (ADR 0044) with driver 32.0.100.4841, compiler
  type PLUGIN at version 524293, OpenVINO 2026.5.1, architecture 5010. A
  change of any of these asks for a re-baseline (`regression_baseline.py
  check`, exit 4), recorded here.

### 2026-12-25, P9: the guard names a quantizer inert on the device, not dropped

- **What breaks:** the D-0080 guard report (`npu-int8-guard/2`). In a
  report written from P9 on, the differential's list of quantizers below
  the ratio threshold is `device_inert`, not `dropped`, and each row has a
  `verdict`. A report can carry a `presence` block (`int8_guard.py --stage
  presence`). The configuration `imported` is new: it guards the pairs a
  QDQ ONNX member imports with.
- **Why:** D-0100. A zero device change at the guard's few inputs does
  not show that the compiler dropped the pair; the P9 recheck found every
  such pair in its blob.
- **What to do instead:** read the list through
  `npu_quant.guard.device_inert()`, which reads both keys. Reports
  committed before P9 keep `dropped`; they are results and are not
  rewritten. The gate (`passed`) is unchanged.

