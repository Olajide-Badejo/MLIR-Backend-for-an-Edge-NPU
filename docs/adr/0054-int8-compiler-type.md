<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 54. The compiler type of INT8 results: DRIVER where the guard failed PLUGIN

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P7, release 3.0.0
- **Diataxis type:** explanation

## Context

ADR 0034 pins `NPU_COMPILER_TYPE` to PLUGIN, the compiler OpenVINO ships
inside its NPU plugin, which compiles offline for platform 5010. The other
type, DRIVER, is the compiler inside the NPU driver, which needs the
device. The P7 brief: if PLUGIN drops this project's quantizers, record a
defect, measure with DRIVER, and write this ADR.

The D-0080 guard's device differential (ADR 0050) failed PLUGIN builds
of two members, and P7 read the failures as drops (D-0093). In
`efficientnet_b0` the pair at `node_mean_11` showed no device change in
both min-max and both percentile configurations; in `mobilenet_v3_small`
the pair at `node_relu_6` at `minmax-symmetric`. P9 showed these pairs are
in their blobs and only inert on the device at the guard's inputs
(D-0100, the correction below).

## Decision

**Per member, one compiler type for every INT8 configuration**: PLUGIN,
unless the guard failed a PLUGIN configuration of the member on a
quantizer (P7's words: "PLUGIN dropped a quantizer"), then DRIVER
(`scripts/headline.py`, `experiments/p7/headline.json` key
`compiler_type`). DRIVER builds are guarded like PLUGIN's, each with its
own report (`experiments/p7/guard/<member>-<config>-DRIVER.json`), and only
a configuration whose DRIVER report passed is used.

**The FP16 partner has the same compiler.** For a DRIVER member, FP16 is
measured with DRIVER as well (accuracy `fp16-DRIVER`, latency
`latency/<session>/fp16-driver/`), so that INT8 against FP16 compares one
compiler; the PLUGIN FP16 numbers stay as the release's FP16 numbers and
the cross compiler ratios are reported beside them.

**Recorded everywhere.** Every guard report, accuracy file, latency,
throughput and compile cell records its compiler type and both compilers'
versions (PLUGIN 524293, DRIVER 524290 as OpenVINO reports
`NPU_COMPILER_VERSION`; driver 32.0.100.4841, OpenVINO 2026.5.1). A DRIVER
accuracy file is named with a `-DRIVER` suffix.

## Results

The rule was committed in cb34cd8, before any DRIVER guard had run. The
guard then gave:

| Member | PLUGIN passes | DRIVER passes | Inert on the device under DRIVER (P7: dropped) |
|---|---|---|---|
| `efficientnet_b0` | 4 of 8 | 6 of 8 | `node_mean_1` at `mse-asymmetric`, `node_mean_11` at `entropy-asymmetric` |
| `mobilenet_v3_small` | 7 of 8 | 7 of 8 | `node_relu_6` at `minmax-symmetric`, the same pair as under PLUGIN |

DRIVER fails the guard as well, in different configurations, and the
guard keeps every such build out of every INT8 number. For
`efficientnet_b0` DRIVER leaves more configurations to choose from. For
`mobilenet_v3_small` the two compiler types tie, and the rule picks
DRIVER.

## Consequences

- DRIVER compiles on the device, so these members' builds need the NPU
  present; PLUGIN's offline build stays for everything else.
- NNCF's models are compiled by PLUGIN (ADR 0052).
- The rule reads the guard's reports, so it picks PLUGIN again with no
  change of code if the PLUGIN reports pass; the guard decides.

## Correction (2026-12-25, P9, D-0100)

The P9 recheck (`experiments/p9/d0093-recheck/`) found every pair the guard called dropped in its blob: compiled with and without the pair, the two blobs' NPU outputs differ on 4 to 22 of 28 inputs in all nine cases (eight of P7, one of P8). A zero device change on the guard's four inputs at one scale showed the pair inert on the device at those inputs, not absent; its effect there is mostly rounding that reaches the outputs only where it tips a later quantizer. D-0093 and D-0099 are not compiler defects as far as shown, and the guard's verdict is now named `device_inert`.

**ADR 0054's reason for DRIVER does not hold.** No quantizer of either
member is shown to be dropped by PLUGIN, so the condition this ADR names
("PLUGIN drops quantizers") is not met by evidence. **DRIVER stays for
3.0.0**: every INT8 number of `efficientnet_b0` and `mobilenet_v3_small`,
in P7 and P8, was measured on DRIVER blobs that passed the guard, and
switching would change blobs that were measured. Revisiting the compiler
type is post-release work.

**Would ADR 0052's rule have chosen another headline?** With the nine
configurations readmitted, the rule's first step would give PLUGIN for
both members, and no committed selection split run of either member with
PLUGIN exists; under DRIVER, the three excluded DRIVER configurations
(`efficientnet_b0` at `mse-asymmetric` and `entropy-asymmetric`,
`mobilenet_v3_small` at `minmax-symmetric`) have no selection split run
either (`experiments/p7/headline.json`, `selection_top1_correct` null).
The data to answer the question does not exist, and no ImageNetV2 run was
made to stand in for it.
