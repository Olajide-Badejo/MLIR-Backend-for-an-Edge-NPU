# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""D-0101: `scripts/npu_agreement.py` runs npu-compile in `python/`, so a
relative `--work` or model path must reach it absolute, or npu-compile
writes under `python/` and the script reads from the directory it was
started in. Found by the P9 fresh clone run of the README quickstart.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    path = REPO / "scripts" / "npu_agreement.py"
    spec = importlib.util.spec_from_file_location("npu_agreement_paths", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_npu_compile_gets_absolute_paths_from_relative_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    agreement = _load()
    monkeypatch.chdir(tmp_path)
    seen: dict[str, Any] = {}

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen["args"] = args
        seen["cwd"] = kwargs["cwd"]
        out = Path(args[args.index("--out-dir") + 1])
        # npu-compile resolves --out-dir against its own working directory.
        target = out if out.is_absolute() else Path(kwargs["cwd"]) / out
        target.mkdir(parents=True, exist_ok=True)
        (target / "m.manifest.json").write_text(json.dumps({"ok": 1}))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(agreement.subprocess, "run", run)
    manifest = agreement.npu_compile(Path("model.onnx"), Path("work/m"), "m")
    assert manifest == {"ok": 1}
    model = Path(seen["args"][3])
    out = Path(seen["args"][seen["args"].index("--out-dir") + 1])
    assert model.is_absolute() and model == tmp_path / "model.onnx"
    assert out.is_absolute() and out == tmp_path / "work" / "m"
    assert not (REPO / "python" / "work").exists()
