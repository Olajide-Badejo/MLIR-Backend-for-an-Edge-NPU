# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""What npu-compile asks of OpenVINO's NPU plugin, pinned (ADR 0033, 0034).

Each value is the one a measurement chose, and each is written into every
compile manifest, so a blob says how it was made.
"""

from __future__ import annotations

from typing import Final

#: The compiler inside the openvino wheel (``openvino_intel_npu_compiler``),
#: not the one inside the NPU driver. ADR 0034: it compiles with no device
#: (CI's offline proof), it is pinned by the wheel's version in the lock
#: rather than by whatever driver a machine has, and its offline blob is byte
#: identical to its on-device blob (ADR 0016, re-measured at P4).
COMPILER_TYPE: Final[str] = "PLUGIN"

#: The NPU platform of the target, the Intel NPU 5010 (Panther Lake).
PLATFORM: Final[str] = "5010"

#: INFERENCE_PRECISION_HINT. The plugin accepts f16 and i8 only and refuses
#: f32 by name, and f16 is its default; the value is pinned so the manifest
#: states it rather than inheriting it (ADR 0033).
INFERENCE_PRECISION: Final[str] = "f16"

#: PERFORMANCE_HINT. LATENCY is the plugin's default and gives the same blob
#: as leaving it unset; THROUGHPUT gives a different one. One inference at a
#: time is what this project measures, so LATENCY, pinned.
PERFORMANCE_HINT: Final[str] = "LATENCY"


def compile_config(
    *, offline: bool, compiler_type: str = COMPILER_TYPE
) -> dict[str, str]:
    """The properties passed to ``compile_model`` for the NPU.

    Offline adds ``NPU_PLATFORM``, which lets the plugin compile with no NPU
    present. On the device the platform comes from the device itself, and
    the manifest records the device's architecture beside the blob.
    """
    config = {
        "NPU_COMPILER_TYPE": compiler_type,
        "INFERENCE_PRECISION_HINT": INFERENCE_PRECISION,
        "PERFORMANCE_HINT": PERFORMANCE_HINT,
    }
    if offline:
        config["NPU_PLATFORM"] = PLATFORM
    return config
