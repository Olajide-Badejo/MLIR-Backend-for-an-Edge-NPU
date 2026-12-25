<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 56. -O1 is hygiene: canonicalization and CSE, with no gain expected on the device

- **Status:** Proposed
- **Date:** 2026-12-25
- **Phase:** P8, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 13 defines `-O1` as hygiene on the npu dialect: constant
folding, canonicalization, CSE and dead code elimination, a named level
in `npu-compile` and `npu-opt`. Intel's NPU compiler receives the
OpenVINO IR and runs its own folding, fusion and dead code removal on it,
so the question is not whether the hygiene is correct (lit tests show
that) but whether it changes anything the device runs.

## Decision

**What -O1 runs.** `--canonicalize` then `--cse`, then the -O0 lowering,
as the pass pipeline `npu-o1` and `npu-compile --level O1`.
Canonicalization applies the dialect's folders (exact, since P2), the
eight patterns of `lib/Dialect/NPU/IR/NPUCanonicalization.cpp` (listed in
docs/PASSES.md) and removes every op without a use, since every npu op
is pure; that is the dead code elimination. CSE merges equal ops.

**Each pattern is exact in real arithmetic.** One changes the rounding of
f32 constants: the batch normalization fold, which computes `W k` and
`(b - mean) k + beta` in double and stores f32. The -O0 lowering rounds
the same values to f16 anyway, so the change is below the f16 rounding the
tolerance of ADR 0037 already covers; the 38 by 3 check
(`experiments/p8/levels/`) is the evidence.

**Each lit test is shown able to fail.** Every pattern has a debug name,
and its test runs a second time with
`--canonicalize="disable-patterns=<name>"` piped to `not FileCheck`.

**The prediction** (`experiments/predictions/p8-o1-hygiene.md`, committed
before any -O1 cell) is near zero gain. It is answered in Results.

## Results

To be filled.

## Consequences

- `-O1` is the base of `-O2`: every -O2 build ends with the hygiene.
- A pattern that showed no device gain stays, by the rule of ADR 0060:
  hygiene is kept for what it does to the IR (smaller modules, fewer ops
  for the reference interpreter), not for device time, and the ablation
  says so.
