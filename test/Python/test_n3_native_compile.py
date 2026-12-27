# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N3's native backend through npu-compile (ADR 0066).

``--backend native`` runs the default front half at -O0 and then this
project's own emitter, ``npu-translate --ovir-to-native``. The tests build a
small FP16 convolution in ONNX, compile it with no OpenVINO compiler and no
device, and check the manifest, the blob's ELF and its determinism; then the
refusals of the command line and of the emitter, by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import find_tool
from onnx import TensorProto, helper, numpy_helper


def conv_model(path: Path, *, channels: int = 16, size: int = 8) -> Path:
    """Conv(input, weight, bias) in FP16, 3x3, pad 1: the reference layer's
    shape at a smaller size."""
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((16, channels, 3, 3)).astype(np.float16)
    bias = rng.standard_normal((16,)).astype(np.float16)
    node = helper.make_node(
        "Conv",
        ["input", "weight", "bias"],
        ["output"],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
        group=1,
    )
    graph = helper.make_graph(
        [node],
        "conv",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT16, [1, channels, size, size]
            )
        ],
        [
            helper.make_tensor_value_info(
                "output", TensorProto.FLOAT16, [1, 16, size, size]
            )
        ],
        [
            numpy_helper.from_array(weight, "weight"),
            numpy_helper.from_array(bias, "bias"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    path.write_bytes(model.SerializeToString())
    return path


def test_native_compile_writes_the_blob_trace_and_manifest(tmp_path: Path) -> None:
    from npu_compile.pipeline import NATIVE_SCHEMA, compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = conv_model(tmp_path / "small_conv.onnx")
    manifest = compile_onnx(model, tmp_path, backend="native")
    assert manifest["schema"] == NATIVE_SCHEMA
    assert manifest["backend"] == "native"
    assert manifest["native"]["tiles"] == 1
    assert manifest["environment"]["device_queried"] is False
    record = manifest["compiles"]["native"]
    assert record["deterministic"] is True
    blob = (tmp_path / "small_conv.blob").read_bytes()
    assert record["blob_bytes"] == len(blob)
    assert len(blob) % 4096 == 0
    assert blob[:4] == b"\x7fELF"
    trace = (tmp_path / "small_conv.native.trace.tsv").read_text(encoding="utf-8")
    lines = trace.splitlines()
    assert lines
    assert all(len(line.split("\t")) == 3 for line in lines)
    on_disk = json.loads((tmp_path / "small_conv.manifest.json").read_text("utf-8"))
    assert on_disk["blob"]["sha256"] == record["blob_sha256"]
    assert not list(tmp_path.glob("*.again.*"))


def test_the_command_line_prints_the_native_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from npu_compile.__main__ import main

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = conv_model(tmp_path / "c.onnx")
    code = main([str(model), "--out-dir", str(tmp_path), "--backend", "native"])
    assert code == 0
    out = capsys.readouterr().out
    assert out.startswith("c: native blob on 1 tile(s) ")
    assert "deterministic True" in out


def test_the_emitter_refuses_an_uncovered_layer_by_name(tmp_path: Path) -> None:
    from npu_compile import CompileError
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = conv_model(tmp_path / "c8.onnx", channels=8)
    with pytest.raises(CompileError, match="input channels 8 are not a multiple of 16"):
        compile_onnx(model, tmp_path, backend="native")
    assert not (tmp_path / "c8.blob").exists()


def test_the_native_backend_refuses_other_modes_and_levels(tmp_path: Path) -> None:
    from npu_compile import CompileError
    from npu_compile.pipeline import Optimization, Quantization, compile_onnx

    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    with pytest.raises(CompileError, match="offline only"):
        compile_onnx(model, tmp_path, backend="native", mode="device")
    with pytest.raises(CompileError, match="FP16 at -O0 only, not -O2"):
        compile_onnx(
            model, tmp_path, backend="native", optimization=Optimization("O2", None)
        )
    q = Quantization(tmp_path / "c.json", "cfg")
    with pytest.raises(CompileError, match="not with --quantize"):
        compile_onnx(model, tmp_path, backend="native", quantization=q)
    with pytest.raises(CompileError, match="repeats must be at least 1"):
        compile_onnx(model, tmp_path, backend="native", repeats=0)
    with pytest.raises(CompileError, match="openvino, hybrid or native"):
        compile_onnx(model, tmp_path, backend="nope")


def test_the_command_line_refuses_native_options_out_of_place(tmp_path: Path) -> None:
    from npu_compile.__main__ import main

    model = str(tmp_path / "m.onnx")
    base = [model, "--out-dir", str(tmp_path), "--backend", "native"]
    for extra in (["--mode", "both"], ["--level", "O1"], ["--intel-tools", "x"]):
        with pytest.raises(SystemExit) as raised:
            main(base + extra)
        assert raised.value.code == 2
