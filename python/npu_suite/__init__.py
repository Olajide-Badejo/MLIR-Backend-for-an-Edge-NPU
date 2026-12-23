# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The model suite of 3.0.0: its manifest, its generators and its exports.

`models/suite.json` is the manifest (ADR 0030). `microbenchmarks` needs onnx
only; `synthetic` and `trained` need the export stack of
`requirements-suite.txt` (torch, torchvision, timm) and are imported only by
the tools that export.
"""
