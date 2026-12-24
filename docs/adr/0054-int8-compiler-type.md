<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 54. The compiler type of INT8 results: DRIVER where PLUGIN drops quantizers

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

The D-0080 guard's device differential (ADR 0050) found that PLUGIN does
drop them, in two members (D-0093). In `efficientnet_b0` it drops the pair
at `node_mean_11` in both min-max and both percentile configurations. In
`mobilenet_v3_small` it drops the pair at `node_relu_6` at
`minmax-symmetric`. Whether a pair is dropped depends on the scale the
calibration gives it. A configuration that passes is therefore luck, not
a property of the compiler.

## Decision

**Per member, one compiler type for every INT8 configuration**: PLUGIN,
unless PLUGIN dropped a quantizer of the member in some configuration,
then DRIVER (`scripts/headline.py`, `experiments/p7/headline.json` key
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

| Member | PLUGIN passes | DRIVER passes | Dropped under DRIVER |
|---|---|---|---|
| `efficientnet_b0` | 4 of 8 | 6 of 8 | `node_mean_1` at `mse-asymmetric`, `node_mean_11` at `entropy-asymmetric` |
| `mobilenet_v3_small` | 7 of 8 | 7 of 8 | `node_relu_6` at `minmax-symmetric`, the same pair PLUGIN drops |

DRIVER is no cure. It drops pairs as well, in different configurations,
and the guard is what keeps a dropped pair out of every INT8 number. For
`efficientnet_b0` DRIVER leaves more configurations to choose from. For
`mobilenet_v3_small` the two compiler types tie, and the rule picks
DRIVER.

## Consequences

- DRIVER compiles on the device, so these members' builds need the NPU
  present; PLUGIN's offline build stays for everything else.
- NNCF's models are compiled by PLUGIN (ADR 0052).
- If a later driver or OpenVINO fixes D-0093, the rule picks PLUGIN again
  with no change of code; the guard decides.
