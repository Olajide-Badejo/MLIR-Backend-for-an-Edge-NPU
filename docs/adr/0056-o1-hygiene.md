<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 56. -O1 is hygiene: canonicalization and CSE, with no gain expected on the device

- **Status:** Accepted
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

**What -O1 changes in the blob.** For 37 of the 38 members the -O1 blob
is byte identical to the -O0 blob: Intel's compiler already does what the
hygiene does, so whatever -O1 removes from the IR it would have removed.
The one exception is `conv_bn_relu_stack`, the only member with a batch
normalization, whose blob changes through the fold
(`experiments/p8/ablation/summary.json`).

**Device time, `conv_bn_relu_stack`, O1 against O0.** Median ratio 1.114
(session 1 1.210, session 2 1.018), envelopes overlapping: no change
beyond the overlap. Host latency 1.182 (1.247, 1.121), envelopes apart:
a loss of the host metric, which does not decide.

**Correctness.** Every member at -O1 passes against both the reference
interpreter and onnxruntime (`experiments/p8/levels/`, 38 of 38); the
worst error ratio at -O1 is 0.615 of the tolerance
(`mb_conv_c64_h56_k3_f32`), the same as at -O0.

**The prediction** (`p8-o1-hygiene`): the same blob for 37 members, met;
no change beyond the overlap for `conv_bn_relu_stack`, met; its ratio
inside 0.98 to 1.02, missed (1.114, carried by session 1); its host
verdict "no change", missed (a loss). The hygiene stays by the rule of
ADR 0060; its device effect on the one member it changes is no gain,
and the host loss is reported as a finding against it.

## Consequences

- `-O1` is the base of `-O2`: every -O2 build ends with the hygiene.
- A pattern that showed no device gain stays, by the rule of ADR 0060:
  hygiene is kept for what it does to the IR (smaller modules, fewer ops
  for the reference interpreter), not for device time, and the ablation
  says so.
