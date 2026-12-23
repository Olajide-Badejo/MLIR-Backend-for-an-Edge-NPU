<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 37. The FP16 tolerance model: the NPU's arithmetic in the reference interpreter

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

Law 1 asks that every comparison with a reference have a tolerance derived
from the computation, not chosen. P3 built the machinery (ADR 0029): the
reference interpreter evaluates the module exactly in float64 and in 16
perturbed samples, each rounding replaced by a uniform error of its scale,
and the tolerance is `CONFIDENCE = 8` times the per element spread. Part A
of P4 ran models on the NPU under a provisional constant instead, recorded
as such. Part B replaces it with a model of what the NPU at -O0 computes:
f16 values (ADR 0033), contractions summed in f32 (ADR 0036), the NPU's own
transcendental kernels, and INT8 quantizers whose error is discrete.

## Decision

**An `Arithmetic` names the implementation under test**
(`npu_frontend/tolerances.py`): its compute precision, the error of its
elementary kernels and of its softmax, how a quantizer's error is
modelled, and its behaviour below f16's normal range. `ONNXRUNTIME` is P3's
model, unchanged. `NPU_O0` is the device:

| Where | What the model does | Source |
|---|---|---|
| Argument entry | f32 to f16, one rounding, `u |x| + 2^-25`; below `2^-14` the argument may lose all of itself | measured (flush) |
| Elementwise op | one rounding of the result, `u |y| + 2^-25`, f16 `u = 2^-11` | derived |
| Contraction | products exact, sum in f32 (`sqrt(K) u_f32` of the sum of magnitudes), one rounding of the result; a bias is a second rounding | ADR 0036 |
| Pool, normalisation statistics | sums in the compute type, f16 | ADR 0036 (the pool stages in f16) |
| Sigmoid, HSwish, HSigmoid, Gelu | `8 u max(|x|, 1)` | measured 2.20, constant 8 |
| Softmax in attention | `32 u p` plus a floor of `2^-14` for a weight below the normal range | measured 11.35 and a flush, constants 32 and 2^-14 |
| INT8 quantizer | discrete: exact levels, and a deterministic bound for every level the device may choose instead | derived below |

Every unit roundoff carries the reference's own `2^-53`. The tolerance is

- against the reference interpreter: `8 sigma_npu + discrete`;
- against onnxruntime: `8 sqrt(sigma_npu^2 + sigma_onnxruntime^2) +
  discrete`, both scales from the same interpreter run.

**The measured constants** follow ADR 0029's rule: the maximum measured
error, doubled, rounded up to a power of two. `scripts/npu_kernel_error.py`
measures them through the whole pipeline on inputs exact in f16
(`experiments/p4/kernel_error.json`, at f755db3, clean tree): Gelu is the
worst elementary kernel at 2.20 units (HSwish 2.16, HSigmoid 1.31, Sigmoid
0.79); the softmax 11.35 units over its normal range weights. Each constant
is labelled measured in the source, `test_tolerance_constants.py` checks
everywhere that it is the one the committed measurement derives, and on a
machine with the NPU re-measures it.

**Below f16's normal range** the NPU flushes in two places and nowhere
else that was measured. The softmax returns 0 for a weight below `2^-14`
(the probe's 453 such weights were up to 5.96e-5 from exact). And the f32
to f16 conversion of an argument returns 0 for every f16 subnormal: all
2046 in the underflow probe, losing up to 6.1e-5, while the same values
given as f16 inputs are kept and products that land in the subnormal range
round with gradual underflow. The model follows exactly that: the softmax
floor, and at the entry an error of up to `|x|` for an argument below
`2^-14`; everywhere else `UNDERFLOW` (half the smallest subnormal).

**The INT8 aware bound.** -O0 lowers an activation QuantizeLinear and
DequantizeLinear pair to one FakeQuantize whose limits `il = s (qmin - z)`
and `ih = s (qmax - z)` are rounded once to f16 (ADR 0033, and ADR 0038 for
the choice). The device quantizes on that grid exactly: inside the range
every measured level equals the f16 limit grid's level (0 differences over
35073 and 36865 inputs), apart from position ties, which it rounds up. A
stochastic model of the position (P3's) cannot bound such an error: the
level is a step function of the input, and an input near a level boundary
may land on either side of it. So the quantizer is discrete:

1. Every sample takes the exact level; the quantizer adds no spread.
2. For each element, the interval the device's input may lie in is the
   exact input plus or minus `8 sigma` of the samples reaching the
   quantizer plus any deterministic bound carried in; on the f16 limit
   grid that is a position interval, widened by `4 u_f32 (|p| + levels)` for
   an implementation that computes the position in f32
   (`QUANTIZER_ARITHMETIC`, measured 0 on the NPU).
3. Every level reachable from that interval with either tie rule is one
   the device may choose; the bound in levels is the largest distance from
   the exact level.
4. The dequantize turns it into a value: the distance between the f16
   grid's level and the exact level, plus the grid value's rounding to f16,
   plus the levels times the grid step.
5. The bound is carried through the ops that follow by each op's exact
   sensitivity (`refexec._carry`): data movement and add pass it on; a
   multiplication, matmul or convolution maps it through the absolute
   values of the other operand (plus the product of two bounds); a max pool
   takes the window's largest bound and an average pool its mean; batch
   norm scales it; ReLU and clamp pass it on and sigmoid (1/4), hard swish
   (3/2), Gelu (1.129) and hard sigmoid (alpha) scale it by their largest
   slope. An op with no rule (a layer norm, an attention) raises rather than
   drop the bound, by name.
6. The bound adds to the tolerance, unscaled: it is a worst case, not a
   spread.

`test_reference_interpreter.py` shows the bound covers an emulation of the
NPU's quantizer, and that it fails both an implementation one level off and
one that does not clamp. Weights (Convert, Subtract, Multiply by an f16
scale) are not discrete: their scale's rounding is one perturbation per
channel and sample, shared by every weight of the channel.

## What was widened, and why

Following the brief, a widening is a finding with its reason. One was
made after the first measurement: **the entry flush.** The first full suite
run (at c6d2860) failed `mb_elementwise_mul_c112_h14_channel_f32` at ratio
159 against both references: its output was exactly
`f32(ftz(f16(x)) * ftz(f16(s)))` on all 21952 elements, and two inputs
below `2^-14` had become 0. The model had assumed gradual underflow at the
entry. The underflow probe placed the flush in the conversion, the constant
was added with its measurement, and the member passes at ratio 0.37. No
other constant changed after a suite run.

## Consequences

- The provisional constant of part A is gone; `scripts/npu_agreement.py`
  checks every member with the model above, and
  `experiments/p4/suite_o0.json` records each bound, its discrete part, and
  the ratio of error to bound.
- The layer norm's bound with a large offset is loose: one pass statistics
  in f16 cancel catastrophically under the model, so for rows of `100 +
  N(0, 1)` the bound is hundreds of times the value while the device's error
  was 0.026. The model is not wrong there, only uninformative; a device
  that computes the mean in f32 is better than it assumes.
- The INT8 bound is deterministic and dominates a QDQ member's tolerance:
  in the four members its discrete part is 0.099 to 0.152 of a largest
  bound of 0.104 to 0.167. It never hides a device that picks a level the
  analysis says it cannot.
- On the deep trained CNNs with squeeze and excitation the bound is wide:
  a median of about 1.07 (mobilenet_v3_small) and 0.91 (efficientnet_b0)
  in logit units, against errors of 0.065 and 0.008 (ratios 0.052 and
  0.016). Eight standard deviations of many compounded f16 roundings is
  honest under the model and weak as a check; top-1 agreement (15 and 14 of
  16) is reported beside it as a sanity signal only.
