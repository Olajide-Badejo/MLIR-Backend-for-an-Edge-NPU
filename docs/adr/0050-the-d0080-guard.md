<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 50. The D-0080 guard: a model is INT8 only if the device shows it

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

D-0080: the Intel NPU compiler (OpenVINO 2026.5.1, driver 32.0.100.4841)
silently drops a per tensor FakeQuantize whose input and output ranges are
equal and that nothing quantized follows (upstream
openvinotoolkit/openvino #40750). Every activation quantizer of this
project's `-O0` lowering is such a FakeQuantize (ADR 0038). A model whose
quantizers were dropped is an FP16 model with int8 weights; its accuracy
would be reported as INT8's and would flatter it. Spec Section 14 and the
P7 brief: never report a model as INT8 unless the device has shown that its
quantizers were applied; make the check able to fail, and prove it red.

## What the device can and cannot tell

- **The profile has no precision.** OpenVINO's `get_profiling_info` and the
  Level Zero profile give, per layer, its name, type, execution unit, status
  and times (driver 32.0.100.4841); `get_runtime_model` is trivial on the
  NPU. Whether the DPU multiplied int8 cannot be read; the brief's "the
  profile shows the quantized layers in INT8" is answered by what can be:
  every quantized op is a DPU contraction layer, and the quantizers were
  applied (below). Spec Section 14's TO VERIFY item (ADR 0024) closes this
  way.
- **The INT8 aware tolerance is too weak.** ADR 0037's bound on a deep
  network grows layer by layer until its median is larger than the
  outputs (on `resnet18`, 121 against outputs of about 6), and a model with
  every activation quantizer removed passes it. It stays in the guard as
  check 1, a device that fails it is wrong, but it cannot tell an INT8
  model from its FP16 twin.
- **Applied quantizers are visible in the numbers.** A quantizer adds its
  rounding and clamping to the computation. Inputs four times the regular
  ones (`STRESS_GAIN`) make every quantizer clamp, so its effect on the
  output is large.

## Decision

`npu_quant.guard` and `scripts/int8_guard.py`, guard schema 2. A model's
report passes when all of these hold:

1. **Bound**: the device is within the ADR 0037 tolerance of the reference
   interpreter's quantized module on the four regular inputs.
2. **Differential**: for every activation quantizer `i`, the module without
   that one quantizer is compiled and run on the device; removing it must
   change the device's output on the stress inputs by at least half as much
   as it changes the reference's (`ratio_i >= 0.5`). A dropped quantizer is
   absent from both blobs and gives `ratio_i = 0` exactly. A quantizer
   whose removal leaves the reference's output exactly unchanged on the
   stress inputs is looked at again on the regular inputs scaled by 1,
   0.5, 0.25 and 2 (`INERT_GAINS`), and judged at the first scale where it
   has an effect. Clamping at the stress scale can hide a quantizer:
   `mobilenet_v3_small`'s `node_relu_6` has no effect at gain 4 and an
   effect of 10.3 at gain 1, where the device shows none. Only a quantizer
   with no effect at any of the five scales is **inert**, for example one
   behind a squeeze and excitation ReLU that is 0 on every input (two to
   four in `mobilenet_v3_small`). Applied or not, the device then computes
   the quantized model, so it is listed and not failed.
3. **A red proof on this model**: a pair planted on the output, which feeds
   no int8 op, must look dropped (`ratio < 0.5`); it does on every model but
   `inception_block`, where the compiler keeps it (the output is a
   concatenation of convolutions it quantizes), and there the doctored
   model's failing attribution check is the red proof.
4. **Profile**: every op the pass quantized is a DPU layer of a contraction
   type (by its ONNX name, or a renamed fused layer in order).

The report also keeps the **attribution fit and the doctored model**: the
device's deviation regressed on every quantizer's effect at once, and the
same model built with `activations=false`, which must fail that fit. It was
the gate of schema 1 and was demoted (D-0091): on `resnet18` at
`entropy-symmetric` it called the classifier's input quantizer dropped
(coefficient 0.62) when removing it changes the device's output by 0.95 of
the reference's change, and it is singular on a model with inert
quantizers. The direction of the differential (`cos_i`) is reported and not
gated on: in a deep network the rounding of a middle layer is noise whose
realisation differs between f16 and float64, so the device's change has the
right size and only partly the right direction.

The accuracy, SQNR and latency scripts refuse an INT8 blob unless a report
for the same IR and blob sha256 passed (`evaluate.py`,
`run_benchmarks.py prepare --quantize`, `sqnr.py device`), and the CI test
`test_every_committed_int8_accuracy_names_a_passing_guard_of_its_blob`
checks every committed INT8 accuracy file.

**Compiler type.** The guard runs with either compiler type, and each
report names its own. Under PLUGIN the guard found quantizers of
`efficientnet_b0` and `mobilenet_v3_small` below its threshold, which P7
read as dropped by the compiler (D-0093; corrected by D-0100: they are in
their blobs, inert on the device at the guard's inputs). Under the
brief's rule those two members are measured with DRIVER, and their DRIVER
builds are guarded the same way (ADR 0054). Under DRIVER the guard found
such quantizers too, in other configurations.

## Results

All 104 reports are in `experiments/p7/guard/`: eleven CNNs in eight
configurations with PLUGIN, plus the two DRIVER members in eight with
DRIVER. Their summary is in `experiments/p7/summary.json` under `guard`.

| Model | Compiler type | Configurations passed | Activation quantizers | Differential ratio, lowest to highest | Inert on the device at the guard's inputs (P7: dropped) | Inert in the reference | Red proof | Profile, DPU layers |
|---|---|---|---|---|---|---|---|---|
| `resnet18` | PLUGIN | 8 of 8 | 18 | 0.88 to 1.16 | none | 0 | planted | 21/21 |
| `mobilenet_v2` | PLUGIN | 8 of 8 | 53 | 0.70 to 1.33 | none | 0 | planted | 53/53 |
| `mobilenet_v3_small` | PLUGIN | 7 of 8 | 54 | 0.00 to 1.65 | `node_relu_6` at `minmax-symmetric` | 2, 4 | planted | 54/54 |
| `mobilenet_v3_small` | DRIVER | 7 of 8 | 54 | 0.00 to 1.67 | `node_relu_6` at `minmax-symmetric` | 2, 4 | planted | 54/54 |
| `efficientnet_b0` | PLUGIN | 4 of 8 | 82 | 0.00 to 3.00 | `node_mean_11` at `minmax-asymmetric`; `node_mean_11` at `minmax-symmetric`; `node_mean_11` at `percentile-asymmetric`; `node_mean_11` at `percentile-symmetric` | 0 | planted | 82/82 |
| `efficientnet_b0` | DRIVER | 6 of 8 | 82 | 0.00 to 2.05 | `node_mean_11` at `entropy-asymmetric`; `node_mean_1` at `mse-asymmetric` | 0 | planted | 82/82 |
| `lenet` | PLUGIN | 8 of 8 | 5 | 0.98 to 1.01 | none | 0 | planted | 5/5 |
| `lenet_batched` | PLUGIN | 8 of 8 | 5 | 1.00 to 1.01 | none | 0 | planted | 5/5 |
| `depthwise_separable` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |
| `resnet_block` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |
| `inception_block` | PLUGIN | 8 of 8 | 1 | 1.00 to 1.00 | none | 0 | doctored | 3/3 |
| `conv_bn_relu_stack` | PLUGIN | 8 of 8 | 3 | 0.97 to 1.28 | none | 0 | planted | 3/3 |
| `dilated_stack` | PLUGIN | 8 of 8 | 2 | 1.00 to 1.00 | none | 0 | planted | 2/2 |

- **Eight reports fail, and only the differential caught them.** All
  eight passed the bound check. In seven of them the device's effect is
  exactly 0 on the guard's inputs, which P7 read as the pair missing from
  the compiled blob; P9 showed the pair is there (see the correction
  below). In the eighth, `efficientnet_b0` at `percentile-asymmetric` under
  PLUGIN, the device's effect is 0.96 against the reference's 2.17. That
  is a ratio of 0.44, with a direction unrelated to the quantizer's
  (cos -0.005).
- **Five of the eight were found only by the second look.** At the stress
  scale the quantizer had no effect in those five, so they would have been
  called inert. They are: both percentile configurations of
  `efficientnet_b0` under PLUGIN, its `entropy-asymmetric` under DRIVER,
  and `mobilenet_v3_small` at `minmax-symmetric` under both compiler types.
  The second look was added in 617936d, before any of these reports was
  final.
- **The red proof held on every report.** The planted pair was dropped,
  with a ratio of 0, on every model but `inception_block`. There the
  doctored model failed the attribution fit.
- **The profile check passed everywhere.** Every quantized op was a DPU
  contraction layer, by name or as a renamed fused layer.
- The reports of `resnet18`, `mobilenet_v2` and the synthetic CNNs were
  written before the inert recheck existed. None of them has an inert
  quantizer, so the recheck would not change them.

## Consequences

- The guard costs one compile per activation quantizer: about 4 s per
  configuration of a synthetic CNN, 35 s for `resnet18`, a minute for the
  mobile networks, more for `efficientnet_b0`. It runs once per model and
  configuration, before any number of that model.
- The guard shows quantizers applied; it does not show the DPU multiplied
  int8. Per layer time against FP16 (docs/QUANTIZATION.md) is the indirect
  evidence of that.
- A configuration that fails is excluded from every INT8 table and listed
  with its reason.

## Correction (2026-12-25, P9, D-0100)

The P9 recheck (`experiments/p9/d0093-recheck/`) found every pair the guard called dropped in its blob: compiled with and without the pair, the two blobs' NPU outputs differ on 4 to 22 of 28 inputs in all nine cases (eight of P7, one of P8). A zero device change on the guard's four inputs at one scale showed the pair inert on the device at those inputs, not absent; its effect there is mostly rounding that reaches the outputs only where it tips a later quantizer. D-0093 and D-0099 are not compiler defects as far as shown, and the guard's verdict is now named `device_inert`.

What stays: the gate. A quantizer below the threshold still fails the
report, so every number of 3.0.0 comes from a build whose quantizers all
changed the device's output on the guard's inputs; excluding a build
never produced a wrong number. What changes: the verdict's name, and the
docs. `int8_guard.py --stage presence` now separates a pair that is in
the blob from one the inputs cannot distinguish, without changing
`passed`. The four `mb_qdq_*` microbenchmarks, which arrive quantized,
passed the guard in P9 (`--configs imported`,
`experiments/p9/mb-qdq-guard/`), so every INT8 build of 3.0.0 is now
guarded.
