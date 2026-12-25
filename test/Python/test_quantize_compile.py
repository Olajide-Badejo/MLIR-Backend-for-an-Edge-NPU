# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The quantization pass reached from the compile path (ADR 0049):
``npu-compile --quantize CALIBRATION --quantize-config CONFIG``.

The tiny model and its statistics come from the calibration tests; the
pass's own rules are lit tests under test/Transforms.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import REPO, find_tool
from npu_compile import CompileError
from npu_compile.pipeline import Quantization, build_ir
from test_npu_compile import offline_or_skip, write_model
from test_quantization_calibration import tiny_model, tiny_statistics


@pytest.fixture(autouse=True)
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    monkeypatch.setenv("NPU_TRANSLATE", str(find_tool("npu-translate")))


def test_build_ir_quantizes_before_lowering(tmp_path: Path) -> None:
    _, statistics = tiny_statistics(tmp_path)
    ir = build_ir(
        tiny_model(),
        tmp_path / "ir",
        "tiny",
        quantization=Quantization(statistics, "mse-asymmetric"),
    )
    npu = ir.npu.read_text(encoding="utf-8")
    ovir = ir.ovir.read_text(encoding="utf-8")
    assert npu.count("npu.quantize") == 2
    assert ovir.count("ovir.FakeQuantize") == 2
    assert "tensor<4x2x3x3xi8>" in ovir


def test_the_weights_only_model_has_no_activation_quantizer(tmp_path: Path) -> None:
    _, statistics = tiny_statistics(tmp_path)
    ir = build_ir(
        tiny_model(),
        tmp_path / "ir",
        "tiny",
        quantization=Quantization(statistics, "mse-asymmetric", activations=False),
    )
    assert "npu.quantize" not in ir.npu.read_text(encoding="utf-8")
    assert "ovir.FakeQuantize" not in ir.ovir.read_text(encoding="utf-8")
    assert "tensor<4x2x3x3xi8>" in ir.ovir.read_text(encoding="utf-8")


def test_a_wrong_configuration_names_the_stage(tmp_path: Path) -> None:
    _, statistics = tiny_statistics(tmp_path)
    with pytest.raises(CompileError, match="quantize: npu-opt failed"):
        build_ir(
            tiny_model(),
            tmp_path / "ir",
            "tiny",
            quantization=Quantization(statistics, "median-symmetric"),
        )


def test_compile_records_the_quantization(tmp_path: Path) -> None:
    _, statistics = tiny_statistics(tmp_path)
    path = write_model(tiny_model(), tmp_path / "tiny.onnx")
    manifest = offline_or_skip(
        path,
        tmp_path / "out",
        "tiny",
        mode="offline",
        repeats=0,
        quantization=Quantization(statistics, "entropy-symmetric"),
    )
    assert manifest["quantization"] == {
        "calibration_file": "tiny.json",
        "calibration_sha256": manifest["quantization"]["calibration_sha256"],
        "config": "entropy-symmetric",
        "activations": True,
        "keep_float": [],
    }
    assert len(manifest["quantization"]["calibration_sha256"]) == 64
    assert "Users" not in json.dumps(manifest)


def test_the_command_line_quantizes(tmp_path: Path) -> None:
    _, statistics = tiny_statistics(tmp_path)
    path = write_model(tiny_model(), tmp_path / "tiny.onnx")
    command = [
        sys.executable,
        "-m",
        "npu_compile",
        str(path),
        "--out-dir",
        str(tmp_path / "out"),
        "--repeats",
        "0",
        "--quantize",
        str(statistics),
        "--quantize-config",
        "minmax-asymmetric",
    ]
    completed = subprocess.run(
        command, cwd=REPO / "python", capture_output=True, text=True, check=False
    )
    if completed.returncode == 3 and sys.platform != "win32":
        pytest.skip(f"no NPU compiler here: {completed.stderr.strip()}")
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((tmp_path / "out" / "tiny.manifest.json").read_text())
    assert manifest["quantization"]["config"] == "minmax-asymmetric"


def test_the_command_line_wants_both_quantize_options(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "npu_compile",
            "x.onnx",
            "--out-dir",
            str(tmp_path),
            "--quantize",
            "c.json",
        ],
        cwd=REPO / "python",
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "go together" in completed.stderr
