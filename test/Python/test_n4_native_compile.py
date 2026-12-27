# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4's program writer through npu-compile (ADR 0067).

``--backend native --tiles N`` runs the default front half at -O0 and then
``npu-translate --ovir-to-native --native-tiles=N``. The tests check that
N3's blob of the reference layer is unchanged byte for byte, that the
suite's ``resnet_block`` on one tile is still the blob that ran in N4-C,
that the layer and ``resnet_block`` on three tiles are the blobs recorded
in ``experiments/n4/comparison-n4c.json`` (the blobs after D-0113's fix,
awaiting the owner's approval for the device), that a residual block
built here compiles on every tile count, and the refusals, by name. No
OpenVINO compiler and no device is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO, find_tool
from onnx import NodeProto, TensorProto, helper, numpy_helper

# N3's blob of mb_conv_c64_h56_k3_f16 (experiments/n3/comparison.json).
N3_BLOB_SHA256 = "5e0263b99e7df9f0deb1202bde1631209a32abe5040e4cfb80af86a8078c4436"
# The writer's resnet_block on one tile, which ran in N4-C (12 calls, all
# within tolerance) and which D-0113's fix leaves byte for byte.
RAN_IN_N4C_SHA256 = "2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca"
# The comparison of the blobs after D-0113's fix; N4's comparison.json holds
# the three-tile blobs it replaces, one of which lost the device.
COMPARISON = REPO / "experiments" / "n4" / "comparison-n4c.json"


def recorded(name: str) -> str:
    """The sha256 N4-C's comparison recorded for one of the writer's blobs."""
    if not COMPARISON.is_file():
        pytest.skip("experiments/n4/comparison-n4c.json is not written yet")
    record = json.loads(COMPARISON.read_text("utf-8"))
    sha: str = record["blobs"][name]["sha256"]
    return sha


def block_model(path: Path, *, size: int = 8, channels: int = 8) -> Path:
    """The shape of the suite's resnet_block in FP32: Conv with a bias,
    Relu, Conv with a bias, Mul by a per channel constant, Add of the input,
    Relu."""
    rng = np.random.default_rng(4)

    def conv(i: int, src: str, dst: str) -> tuple[NodeProto, list[TensorProto]]:
        w = (rng.standard_normal((channels, channels, 3, 3)) * 0.1).astype(np.float32)
        b = (rng.standard_normal((channels,)) * 0.1).astype(np.float32)
        node = helper.make_node(
            "Conv",
            [src, f"w{i}", f"b{i}"],
            [dst],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            strides=[1, 1],
            group=1,
        )
        return node, [
            numpy_helper.from_array(w, f"w{i}"),
            numpy_helper.from_array(b, f"b{i}"),
        ]

    c0 = conv(0, "input", "c0")
    c1 = conv(1, "r0", "c1")
    scale = (1.0 + rng.random((1, channels, 1, 1)) * 0.5).astype(np.float32)
    nodes = [
        c0[0],
        helper.make_node("Relu", ["c0"], ["r0"]),
        c1[0],
        helper.make_node("Mul", ["c1", "scale"], ["m"]),
        helper.make_node("Add", ["input", "m"], ["sum"]),
        helper.make_node("Relu", ["sum"], ["output"]),
    ]
    shape = [1, channels, size, size]
    graph = helper.make_graph(
        nodes,
        "block",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        [*c0[1], *c1[1], numpy_helper.from_array(scale, "scale")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    path.write_bytes(model.SerializeToString())
    return path


def layer_model(path: Path) -> Path:
    from npu_suite.microbenchmarks import MICROBENCHMARKS

    member = MICROBENCHMARKS["mb_conv_c64_h56_k3_f16"]
    path.write_bytes(member.build().SerializeToString())
    return path


def suite_onnx(member: str) -> Path:
    from npu_suite import manifest as suite

    found = sorted(suite.cache_root().glob(f"onnx/*/{member}.onnx"))
    if len(found) != 1:
        pytest.skip(f"the suite cache has no ONNX for {member}")
    return found[0]


def test_n3_blob_is_unchanged_byte_for_byte(tmp_path: Path) -> None:
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = layer_model(tmp_path / "mb_conv_c64_h56_k3_f16.onnx")
    for tiles in (None, 1):
        out = tmp_path / f"t{tiles}"
        out.mkdir()
        manifest = compile_onnx(model, out, backend="native", tiles=tiles, repeats=1)
        assert manifest["blob"]["sha256"] == N3_BLOB_SHA256
        assert manifest["native"]["tiles"] == 1
        assert "--native-tiles" not in manifest["native"]["command"]


def test_the_layer_on_three_tiles_is_the_recorded_blob(tmp_path: Path) -> None:
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = layer_model(tmp_path / "mb_conv_c64_h56_k3_f16.onnx")
    manifest = compile_onnx(model, tmp_path, backend="native", tiles=3, repeats=2)
    assert manifest["native"]["tiles"] == 3
    assert manifest["native"]["command"].endswith(
        "--ovir-to-native --native-tiles=3 -o mb_conv_c64_h56_k3_f16.blob"
    )
    assert manifest["compiles"]["native"]["deterministic"] is True
    assert manifest["blob"]["sha256"] == recorded("mb_conv_c64_h56_k3_f16.t3")


@pytest.mark.parametrize("tiles", [1, 3])
def test_resnet_block_is_the_recorded_blob(tmp_path: Path, tiles: int) -> None:
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = suite_onnx("resnet_block")
    manifest = compile_onnx(
        model, tmp_path, name="resnet_block", backend="native", tiles=tiles, repeats=1
    )
    if tiles == 1:
        assert manifest["blob"]["sha256"] == RAN_IN_N4C_SHA256
    else:
        assert manifest["blob"]["sha256"] == recorded(f"resnet_block.t{tiles}")


@pytest.mark.parametrize("tiles", [1, 2, 3])
def test_a_residual_block_compiles_on_every_tile_count(
    tmp_path: Path, tiles: int
) -> None:
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = block_model(tmp_path / "block.onnx")
    manifest = compile_onnx(model, tmp_path, backend="native", tiles=tiles)
    assert manifest["native"]["tiles"] == tiles
    assert manifest["compiles"]["native"]["deterministic"] is True
    blob = (tmp_path / "block.blob").read_bytes()
    assert blob[:4] == b"\x7fELF"
    assert len(blob) % 4096 == 0
    assert f"npu=5010;t={tiles};".encode() in blob
    trace = (tmp_path / "block.native.trace.tsv").read_text(encoding="utf-8")
    assert all(len(line.split("\t")) == 3 for line in trace.splitlines())
    assert all(line.split("\t")[2] for line in trace.splitlines())


def test_the_program_writer_refuses_an_uncovered_network_by_name(
    tmp_path: Path,
) -> None:
    from npu_compile import CompileError
    from npu_compile.pipeline import compile_onnx

    find_tool("npu-opt")
    find_tool("npu-translate")
    model = block_model(tmp_path / "flat.onnx", size=2)
    with pytest.raises(CompileError, match="2 rows cannot be split over 3 tiles"):
        compile_onnx(model, tmp_path, backend="native", tiles=3)
    assert not (tmp_path / "flat.blob").exists()


def test_tiles_are_refused_out_of_range_or_place(tmp_path: Path) -> None:
    from npu_compile import CompileError
    from npu_compile.pipeline import compile_onnx

    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    with pytest.raises(CompileError, match="1 to 3 tiles"):
        compile_onnx(model, tmp_path, backend="native", tiles=4)
    with pytest.raises(CompileError, match="1 to 3 tiles"):
        compile_onnx(model, tmp_path, backend="native", tiles=0)
    with pytest.raises(CompileError, match="--tiles goes with the native backend"):
        compile_onnx(model, tmp_path, backend="hybrid", tiles=3)


def test_the_command_line_takes_tiles_with_native_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from npu_compile.__main__ import main

    model = str(tmp_path / "m.onnx")
    base = [model, "--out-dir", str(tmp_path)]
    for extra in (["--tiles", "3"], ["--backend", "native", "--tiles", "4"]):
        with pytest.raises(SystemExit) as raised:
            main(base + extra)
        assert raised.value.code == 2
    find_tool("npu-opt")
    find_tool("npu-translate")
    block = block_model(tmp_path / "b.onnx")
    code = main(
        [str(block), "--out-dir", str(tmp_path), "--backend", "native", "--tiles", "3"]
    )
    assert code == 0
    assert capsys.readouterr().out.startswith("b: native blob on 3 tile(s) ")
