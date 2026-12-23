# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The variance study's per layer pooling (scripts/variance_study.py).

D-0086: the driver lists a run's layers in an order that changes between
runs, so layers are pooled by name, and samples an npu-run built by
position are not pooled at all.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    path = REPO / "scripts" / "variance_study.py"
    spec = importlib.util.spec_from_file_location("variance_study", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load()

FAST = [6_000 + 10 * i for i in range(40)]
SLOW = [30_000 + 10 * i for i in range(40)]
STEADY = [20_000 + 10 * i for i in range(40)]


def _layer(name: str, exec_type: str, samples: list[int]) -> dict[str, Any]:
    return {
        "name": name,
        "layer_type": "Multiply",
        "exec_type": exec_type,
        "samples_duration_ns": samples,
    }


def _session(layers: list[dict[str, Any]], aligned_by: str) -> dict[str, Any]:
    return {"profile": {"layers_aligned_by": aligned_by, "layers": layers}}


def test_layers_are_pooled_by_name_whatever_the_order() -> None:
    first = [_layer("a", "Shave", FAST + SLOW), _layer("b", "DPU", STEADY)]
    second = [_layer("b", "DPU", STEADY), _layer("a", "Shave", SLOW + FAST)]
    out = study.layer_modes([_session(first, "name"), _session(second, "name")])
    by_name = {layer["name"]: layer for layer in out}
    assert by_name["a"]["modes"]["bimodal"] is True
    assert by_name["a"]["modes"]["high_share_per_session"] == [0.5, 0.5]
    assert by_name["b"]["modes"]["bimodal"] is False
    assert by_name["b"]["duration_us_pooled"]["n"] == 80


def test_samples_built_by_position_are_not_pooled() -> None:
    sessions = [
        _session([_layer("a", "Shave", FAST)], "name"),
        _session([_layer("a", "Shave", FAST)], "position"),
    ]
    assert study.layer_modes(sessions) is None
    assert "D-0086" in study.LAYERS_BY_POSITION


def test_different_sets_of_layers_are_refused() -> None:
    sessions = [
        _session([_layer("a", "Shave", FAST)], "name"),
        _session([_layer("b", "Shave", FAST)], "name"),
    ]
    with pytest.raises(ValueError, match="different sets of layers"):
        study.layer_modes(sessions)
