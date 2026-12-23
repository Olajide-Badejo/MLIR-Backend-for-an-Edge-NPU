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

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def find_tool(name: str) -> Path:
    """The built C++ tool ``name``, or a skip (or failure) saying why not.

    The tool is taken from ``NPU_TOOLS_DIR`` when set, else from
    ``build/bin`` in the repository. Where it is absent the test is skipped
    with the path looked at, unless ``NPU_REQUIRE_TOOLS=1``, which CI's
    build-and-test job sets after building them: there a missing tool fails
    the test instead of skipping it, so the tests cannot pass by not running.
    """
    exe = name + (".exe" if sys.platform == "win32" else "")
    tools_dir = Path(os.environ.get("NPU_TOOLS_DIR", REPO / "build" / "bin"))
    path = tools_dir / exe
    if path.is_file():
        return path.resolve()
    reason = f"{name} is not built: {path} does not exist (set NPU_TOOLS_DIR)"
    if os.environ.get("NPU_REQUIRE_TOOLS") == "1":
        pytest.fail(reason + "; NPU_REQUIRE_TOOLS=1 requires it")
    pytest.skip(reason)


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
