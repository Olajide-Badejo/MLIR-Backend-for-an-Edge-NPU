# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Measurement on the NPU (spec Section 15, P5).

- `stats`: medians, interquartile ranges, bootstrap intervals, bimodality;
- `environment`: what the manifest records about the machine: power source,
  power mode, the vendor's performance profile, CPU load, thermal readings;
- `results`: the result schema, the manifest and the content hash;
- `predictions`: predictions committed before the measurement they predict;
- `bands`: the performance bands of the regression baseline.
"""
