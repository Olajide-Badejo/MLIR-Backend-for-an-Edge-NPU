# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Shared pytest configuration.

Tests marked ``npu`` need an Intel NPU visible to OpenVINO. Where there is
none they are skipped with a reason that names the devices OpenVINO did see,
and pyproject's ``-ra`` prints that reason in every run. A hardware test must
never pass quietly by not running.
"""

from __future__ import annotations

import pytest


def _available_devices() -> list[str] | str:
    """OpenVINO's device list, or the reason it could not be read."""
    try:
        import openvino as ov
    except ImportError as exc:
        return f"openvino cannot be imported: {exc}"
    return list(ov.Core().available_devices)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    npu_items = [item for item in items if "npu" in item.keywords]
    if not npu_items:
        return
    devices = _available_devices()
    if isinstance(devices, list) and "NPU" in devices:
        return
    if isinstance(devices, list):
        reason = f"no Intel NPU visible to OpenVINO (available devices: {devices})"
    else:
        reason = f"cannot check for an Intel NPU: {devices}"
    for item in npu_items:
        item.add_marker(pytest.mark.skip(reason=reason))
