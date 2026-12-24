# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""INT8 post training quantization owned by this project (spec Section 14).

- `methods`: the four calibration methods on activation histograms, and the
  scale and zero point a clipping range gives (ADR 0048).
- `calibration`: the statistics of a float `npu` module's activations on
  calibration inputs, collected by the reference interpreter and written to
  the committed statistics file the quantization pass reads (ADR 0048).
- `guard`: the D-0080 guard, which shows on the device that a model's
  quantizers were applied before any of its numbers is reported (ADR 0050).
- `accuracy`: top-1 and top-5 with intervals, and paired differences.

The pass itself is C++ (`npu-opt --npu-quantize`, ADR 0049).
"""
