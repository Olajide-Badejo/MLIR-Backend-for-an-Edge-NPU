# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The five trained models: build, load verified weights, export.

Needs the export stack of `requirements-suite.txt`. The weights are untrusted
downloads: `scripts/fetch_suite.py` checks each file's sha256 against the
manifest before this module reads it, and reads it without executing code
(`torch.load(weights_only=True)`, which unpickles tensors and containers
only, or safetensors, which has no code path at all).

**The architecture comes from the pinned library and the weights from the
pinned file, separately.** A model is built with `weights=None` (torchvision)
or `pretrained=False` (timm) and the downloaded state dict is loaded into it
strictly, so no library downloads anything on its own, and a missing or
unexpected tensor is an error rather than a silently random layer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

#: Every export uses this, one seed for the example input the exporter
#: traces with. The example input does not reach the graph's values.
EXPORT_SEED = 20261223


def build(entry: dict[str, Any], weights: Path) -> nn.Module:
    """The manifest entry's model with `weights` loaded, in eval mode."""
    source = entry["source"]
    if source == "torchvision":
        import torchvision

        module: nn.Module = getattr(torchvision.models, entry["builder"])(weights=None)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
    elif source == "timm":
        import timm
        from safetensors.torch import load_file

        module = timm.create_model(entry["builder"], pretrained=False)
        state = load_file(str(weights), device="cpu")
    else:
        raise ValueError(f"unknown model source {source!r}")
    module.load_state_dict(state, strict=True)
    return module.eval()


def export(module: nn.Module, input_shape: list[int], path: Path, opset: int) -> None:
    """The dynamo export of `module`, written to `path` as one file."""
    example = torch.randn(
        *input_shape, generator=torch.Generator().manual_seed(EXPORT_SEED)
    )
    with torch.no_grad():
        torch.onnx.export(
            module,
            (example,),
            str(path),
            dynamo=True,
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            external_data=False,
        )
