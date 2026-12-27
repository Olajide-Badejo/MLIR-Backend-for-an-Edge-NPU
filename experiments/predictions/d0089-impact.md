<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the legacy branch of SplitFakeQuant drops no weight quantizer of a reported result, and drops every reduced depthwise weight quantizer of the D-0089 probe

- **id:** d0089-impact
- **written:** 2026-12-27
- **result field:** in `experiments/p7/nncf/d0089-impact.json`, per IR, `legacy_branch_fired` (the weight FakeQuantize ops that Intel's `split-fake-quant` replaces with their unquantized constant, counted by the locations the pass gives them, `const_no_rescale` and `const_rescaled`), `weight_fq_on_float` (FakeQuantize ops whose data input is a float constant, before `split-fake-quant`) and `dpu_weights` (the DPU contraction ops and how many have a quantized weight element type); per group, `groups.<group>.verdict`. The groups: `nncf_resnet18` (NNCF's `resnet18`, the IR behind README's NNCF top-1 57.0 and device time 228 / 229), `project_int8` (every IR of this project's own behind a committed INT8 result: P7 accuracy, latency and throughput, P8 accuracy and latency at `-O2` and its variants), `nncf_reduced_limits` (NNCF's `mobilenet_v2`, `mobilenet_v3_small` and `efficientnet_b0` with the depthwise weight limits reduced to one per output channel, the D-0089 probe of `experiments/p7/nncf/attribution.json`)
- **direction:** `nncf_resnet18` and `project_int8` not affected (no weight quantizer dropped); `nncf_reduced_limits` affected (every reduced depthwise weight quantizer dropped)
- **magnitude bracket:** `nncf_resnet18`: `legacy_branch_fired` 0 and `weight_fq_on_float` 0; all 21 contractions (20 convolutions and the classifier) reach the DPU with quantized weights. `project_int8`: `legacy_branch_fired` 0 and `weight_fq_on_float` 0 in every IR; every quantized contraction reaches the DPU with quantized weights. `nncf_reduced_limits`: `legacy_branch_fired` exactly 17, 11 and 16 (the counts the probe changed), with 0 in the same three models as NNCF built them; no other weight quantizer of them fired
- **answered at:** the D-0089 correction (branch `phase/v3-d0089-correction`)

## Hypothesis

I am writing this before the study has run on any model. What I know:

- The upstream trace of 2026-12-27 (`C:\dev\n0\work\upstream-41576`)
  found, in Intel's public npu_compiler at 2504676, that SplitFakeQuant
  replaces a FakeQuantize on a float constant with the constant itself
  when its limits are not one value ("Legacy model", lines 431 to 457 of
  `split_fake_quant.cpp`), rescaled when the output and input ranges
  differ by one common ratio. Its reproducer with limits of shape
  `[C,1,1,1,1]` went from one FakeQuantize to none at that pass. A
  constant whose stored type is an integer does not enter that branch.
- NNCF 3.5.0 writes a depthwise convolution's weights as an f16
  Constant, Convert, Reshape and FakeQuantize (D-0096). The D-0089 probe
  reduced those limits to one per output channel and changed 17, 11 and
  16 FakeQuantize ops. Their stored type is f16, so I expect every one of
  them to take the legacy branch. As NNCF built them, the limits vary on
  two axes, `getQuantizedType` refuses them, the pattern does not apply
  and the FakeQuantize survives to the SHAVE kernel, as the trace showed.
- NNCF's `resnet18` IR has a `.bin` of 11,725,540 bytes, about one byte
  per weight for its 11.7 million parameters. So I expect NNCF's weight
  compression to have stored its convolution and classifier weights as
  i8 constants, Convert, (Subtract,) Multiply, which no FakeQuantize on a
  float constant comes from, and which the compiler quantizes. It has no
  depthwise convolution, so no Reshape blocks the compression.
- This project lowers weights as `i8 Const -> Convert -> Multiply` (ADR
  0038), and the mixed precision policy keeps some ops float, with float
  weights and no quantizer at all. So no IR of this project's should hold
  a FakeQuantize on a float constant, and the legacy branch has nothing
  to fire on.

I give about 80 percent to the whole bracket holding. The likeliest way
for `nncf_resnet18` to fail is a weight quantizer NNCF did not compress
(the classifier's, say) reaching the compiler on a float constant with
per channel limits. The likeliest way for `nncf_reduced_limits` to fail
is a reduced quantizer whose output and input limits differ by a ratio
per channel, which the branch refuses ("In and out limits differ"), so
it would survive. For `project_int8`, I expect the import or the
compiler to turn the i8 Multiply into a FakeQuantize whose constant is
stored as i8, which does not fire; a float stored constant there would
falsify it.

Secondary, not part of the verdict: where the reported blob came from
the installed PLUGIN compiler, the self-built compiler's blob equals it
apart from `info.compiler.hash`, as N1 found for seven single layer
members. I give that about 60 percent for whole networks, because ADR
0063 found 11 files differing in code. The DRIVER compiler is inside the
NPU driver and cannot run with the NPU hidden; for the members reported
with DRIVER, only the IR and the self-built compiler's view can be
shown.

## What would falsify it

For `nncf_resnet18` or any IR of `project_int8`: `legacy_branch_fired`
above 0, a FakeQuantize on a float constant, or a quantized contraction
reaching the DPU with float weights. For `nncf_reduced_limits`: any of
the 17, 11 or 16 reduced quantizers not replaced by its constant at
`split-fake-quant`, any other weight quantizer of those models firing
the branch, or the branch firing in the models as NNCF built them.
