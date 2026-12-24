# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The per layer cost model of the Intel NPU 5010 (spec Section 15, phase P6).

It models the blob Intel's compiler made from this project's IR at ``-O0``;
it does not describe anything this project's passes did (law 4).

- `sweep`: the deterministic generator of single op models it is fitted on;
- `inventory`: what a profiled layer is, and how it maps back to the IR;
- `model`: the analytic form, roofline per layer type;
- `calibrate`: the fit of the constants, on the sweeps only;
- `validate`: the error against the suite's profiles, never fitted;
- ``python -m npu_cost``: the command line.
"""
