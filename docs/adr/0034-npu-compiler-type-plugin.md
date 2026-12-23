<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 34. npu-compile pins NPU_COMPILER_TYPE=PLUGIN and platform 5010

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P4, release 3.0.0
- **Diataxis type:** explanation

## Context

OpenVINO's NPU plugin can compile an IR with two compilers
(`NPU_COMPILER_TYPE`): **PLUGIN**, the compiler library shipped in the
openvino wheel (`openvino_intel_npu_compiler`), and **DRIVER**, the
compiler inside the installed NPU driver. The default, `PREFER_PLUGIN`,
picks one at run time. A blob is the compiler's work, not this project's
(law 4), so which compiler made it has to be fixed and recorded, and the
brief asks for the choice to rest on the P0 and P1 evidence plus a
measurement.

P0 and P1 (ADR 0016, `experiments/p1`) found: with PLUGIN the offline
blob (`NPU_PLATFORM=5010`, no device needed) is byte identical to the
on-device blob; DRIVER refuses an offline compile without a device; the
two compilers give different blobs for the same model; and offline
compilation works on Windows CI runners with the pip wheel, not on Linux,
whose wheel ships no NPU compiler (D-0075).

## Measurement (2026-12-23, OpenVINO 2026.5.1, driver 32.0.100.4841)

Every part A member (the four P1 reference shapes, `lenet`,
`conv_bn_relu_stack`, `mb_conv_c64_h56_k3_f32`), compiled from the same
f16 IR by both compilers on the device (`experiments/p4/part-a.json`,
`driver_compiler`):

- **Blobs differ, outputs do not.** The DRIVER blob differs from the
  PLUGIN blob for all seven, with the same size, and the outputs of the two
  blobs on the NPU are bitwise equal for all seven.
- **Versions.** The plugin compiler reports `NPU_COMPILER_VERSION` 524293
  (8.5); the driver's reports 8.2, with `max_ov_opset_version` 11
  (`npu-run --info`). Both compiled the ScaledDotProductAttention-13 of
  the `attention` mapping case.
- **The driver caches.** With the driver's cache bypassed
  (`NPU_BYPASS_UMD_CACHING=YES`) a DRIVER compile takes 100 to 140 ms. As
  the driver comes (`NPU_BYPASS_UMD_CACHING` false by default) it took 1.8
  to 4.3 ms, cold or warm, because each IR had been compiled before and
  the driver served it from its own cache. Every PLUGIN compile compiles:
  76 to 178 ms, with no `CACHE_DIR` set. (These are the numbers at
  56a8f76; `part-a.json` was regenerated in part B, at 8eb9414, with 99 to
  142 ms, 2.6 to 8.2 ms and 72 to 172 ms, and the same conclusions.)
- **Offline.** PLUGIN's offline blob equals its on-device blob for all
  seven members. DRIVER with `NPU_PLATFORM=5010` compiles only because the
  device is present (ADR 0016).

## Decision

**npu-compile pins `NPU_COMPILER_TYPE=PLUGIN`**, with `NPU_PLATFORM=5010`
for offline compiles, `INFERENCE_PRECISION_HINT=f16` and
`PERFORMANCE_HINT=LATENCY` (`python/npu_compile/pins.py`), because:

1. **It is reproducible from the lock.** The compiler is the wheel's, so
   the commit and `requirements.txt` say which compiler made a blob. With
   DRIVER the answer would depend on whatever driver a machine has.
2. **It compiles without a device**, which is how CI proves on every push
   that the compiler accepts this project's IR (windows-latest), and the
   offline blob is the on-device blob, so the proof is about the real
   artifact.
3. **No hidden cache.** A PLUGIN compile always compiles, so its time is a
   compile time and its blob is this IR's; the driver's cache would make
   both depend on history.
4. **It is the newer compiler** (8.5 against 8.2).

DRIVER stays available as `npu-compile --compiler-type DRIVER` for
comparison, and every manifest records the compiler type and version, the
driver version and both cache settings (`CACHE_DIR`,
`NPU_BYPASS_UMD_CACHING`).

## Consequences

- A blob from npu-compile and a blob from an application that leaves
  OpenVINO at `PREFER_PLUGIN` on this laptop are the same, since the
  plugin compiler loads; on a machine without it they would differ, which
  the manifest shows.
- If Intel's plugin compiler miscompiles a model that the driver's
  compiles, the two can be compared with one flag, and the finding goes to
  the DEFECT_LOG with both blobs' hashes.
