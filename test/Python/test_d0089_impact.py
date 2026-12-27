# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The D-0089 impact study, ``scripts/d0089_impact.py``.

The pure parts run everywhere: the reading of Intel's printed modules (a
weight FakeQuantize followed by name to what ``split-fake-quant`` made of
it, the DPU weight types), OpenVINO's view of an IR, the blob comparison,
the reported builds collected from the committed records and the committed
record's own consistency. One test compiles a minimal graph with the
self-built compiler and is skipped where N0's tools are absent; it hides
the NPU and runs nothing on it.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import REPO
from npu_bench import predictions


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


di = _load("d0089_impact")

# A dump as vpux-opt prints it with --mlir-print-ir-module-scope and
# --mlir-print-debuginfo: two weight FakeQuantize ops, one on a float
# constant with limits per channel (the legacy branch replaces it with its
# constant) and one on an i8 constant (quantized), then the DPU ops.
_HEAD = (
    "// -----// IR Dump {when} {name} ({arg}) ('func.func' operation: @main) //----- //"
)
_BEFORE = """
module @m {
  func.func @main(%arg0: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
    %cst = const.Declare tensor<16x1x3x3xf16> = dense_resource<__elided__> : tensor<16x1x1x3x3xf32>, [#const.Reshape<[16, 1, 3, 3]>, #const.CastElemType<f16>] loc(#loc1)
    %cst_0 = const.Declare tensor<16x1x1x1xf16> = dense_resource<__elided__> : tensor<16x1x1x1x1xf32> loc(#loc1)
    %cst_1 = const.Declare tensor<16x16x1x1xf16> = dense_resource<__elided__> : tensor<16x16x1x1xsi8>, [#const.CastElemType<f16>] loc(#loc1)
    %0 = IE.FakeQuantize(%cst, %cst_0, %cst_0, %cst_0, %cst_0) {levels_or_low_fp_type = 255 : i64} : tensor<16x1x3x3xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16> -> tensor<16x1x3x3xf16> loc(#loc10)
    %1 = IE.FakeQuantize(%cst_1, %cst_0, %cst_0, %cst_0, %cst_0) {levels_or_low_fp_type = 255 : i64} : tensor<16x16x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16> -> tensor<16x16x1x1xf16> loc(#loc11)
    %2 = IE.FakeQuantize(%arg0, %cst_0, %cst_0, %cst_0, %cst_0) {levels_or_low_fp_type = 256 : i64} : tensor<1x16x8x8xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16>, tensor<16x1x1x1xf16> -> tensor<1x16x8x8xf16> loc(#loc12)
    return %2 : tensor<1x16x8x8xf16> loc(#loc1)
  } loc(#loc1)
} loc(#loc1)
#loc1 = loc(unknown)
#loc2 = loc("dw/fq_weights")
#loc3 = loc("pw/fq_weights")
#loc4 = loc("act/fq")
#loc10 = loc(fused<{name = "dw/fq_weights", type = "FakeQuantize"}>[#loc2])
#loc11 = loc(fused<{name = "pw/fq_weights", type = "FakeQuantize"}>[#loc3])
#loc12 = loc(fused<{name = "act/fq", type = "FakeQuantize"}>[#loc4])
"""
_AFTER = """
!qElemType = !quant.uniform<i8:f16:0, {0.1,0.2}>
module @m {
  func.func @main(%arg0: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
    %cst_4 = const.Declare tensor<16x1x3x3xf16> = dense_resource<__elided__> : tensor<16x1x1x3x3xf32>, [#const.Reshape<[16, 1, 3, 3]>, #const.CastElemType<f16>] loc(#loc20)
    %cst_5 = const.Declare tensor<16x16x1x1xsi8> = dense_resource<__elided__> : tensor<16x16x1x1xsi8> loc(#loc21)
    %0 = IE.Dequantize(%cst_5) {dstElemType = f16} : tensor<16x16x1x1x!qElemType> -> tensor<16x16x1x1xf16> loc(#loc22)
    %1 = IE.Quantize(%arg0) {dstElemType = !qElemType} : tensor<1x16x8x8xf16> -> tensor<1x16x8x8x!qElemType> loc(#loc23)
    return %1 : tensor<1x16x8x8xf16> loc(#loc1)
  } loc(#loc1)
} loc(#loc1)
#loc1 = loc(unknown)
#loc2 = loc("dw/fq_weights")
#loc3 = loc("pw/fq_weights")
#loc4 = loc("act/fq")
#loc5 = loc("const_no_rescale")
#loc6 = loc("const_quantized")
#loc7 = loc("dequant_out")
#loc8 = loc("quant_in")
#loc20 = loc(fused<{name = "dw/fq_weights", type = "FakeQuantize"}>[#loc2, #loc5])
#loc21 = loc(fused<{name = "pw/fq_weights", type = "FakeQuantize"}>[#loc3, #loc6])
#loc22 = loc(fused<{name = "pw/fq_weights", type = "FakeQuantize"}>[#loc3, #loc7])
#loc23 = loc(fused<{name = "act/fq", type = "FakeQuantize"}>[#loc4, #loc8])
"""
_NCE = """
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<u8:f16:0, {0.1,0.2}:128>
module @m {
  func.func @main(%arg0: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
    %cst = const.Declare tensor<16x16x1x1xf16, {order = #NHWC}> = dense_resource<__elided__> : tensor<16x1x1x3x3xf32>, [#const.Reshape<[16, 1, 3, 3]>] loc(#loc20)
    %cst_0 = const.Declare tensor<16x1x1x4xsi32> = dense<1> : tensor<16x1x1x4xsi32> loc(#loc1)
    %cst_1 = const.Declare tensor<16x16x1x1x!qElemType, {order = #NHWC}> = dense_resource<__elided__> : tensor<16x16x1x1xsi8>, [#const.CastElemType<!qElemType>] loc(#loc21)
    %0 = VPU.NCE.DepthConvolution(%arg0, %cst, %cst_0) rawFilterShape [16, 1, 3, 3] {pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>} -> tensor<1x16x8x8xf16, {order = #NHWC}> loc(#loc30)
    %1 = VPU.NCE.Convolution(%0, %cst_1, %cst_0) {rawFilterShape = [16, 16, 1, 1]} -> tensor<1x16x8x8xf16, {order = #NHWC}> loc(#loc31)
    return %1 : tensor<1x16x8x8xf16> loc(#loc1)
  } loc(#loc1)
} loc(#loc1)
#loc1 = loc(unknown)
#loc2 = loc("dw")
#loc3 = loc("pw")
#loc20 = loc(fused<{name = "dw/fq_weights", type = "FakeQuantize"}>[#loc2])
#loc21 = loc(fused<{name = "pw/fq_weights", type = "FakeQuantize"}>[#loc3])
#loc30 = loc(fused<{name = "dw", type = "GroupConvolution"}>[#loc2])
#loc31 = loc(fused<{name = "pw", type = "Convolution"}>[#loc3])
"""


def _dump() -> str:
    return "\n".join(
        [
            _HEAD.format(when="Before", name="SplitFakeQuant", arg="split-fake-quant"),
            _BEFORE,
            _HEAD.format(when="After", name="SplitFakeQuant", arg="split-fake-quant"),
            _AFTER,
            _HEAD.format(
                when="After", name="ConvertIEToVPUNCE", arg="convert-IE-to-VPU-NCE"
            ),
            _NCE,
        ]
    )


def test_the_dumps_are_split_by_pass() -> None:
    dumps = di.split_dumps(_dump())
    assert [(d.when, d.pass_argument) for d in dumps] == [
        ("Before", "split-fake-quant"),
        ("After", "split-fake-quant"),
        ("After", "convert-IE-to-VPU-NCE"),
    ]


def test_types_are_read_with_their_encodings() -> None:
    t = "tensor<16x16x1x1x!qElemType, {order = #NHWC}>"
    assert di.tensor_types(f"a {t} = b : tensor<2xf32>") == [t, "tensor<2xf32>"]
    assert di.element_type(t) == "!qElemType"
    assert di.element_type("tensor<64x3x7x7xsi8>") == "si8"
    assert di.element_type("tensor<f32>") == "f32"
    assert di.shape_of("tensor<16x1x1x3xf16>") == [16, 1, 1, 3]
    aliases = {"!qElemType": "!quant.uniform<u8:f16, 0.5:128>"}
    assert di.quantized_storage("!qElemType", aliases) == "u8"
    assert di.quantized_storage("f16", aliases) is None
    assert di.is_integer_element("si8") and not di.is_integer_element("f16")


def test_a_declare_whose_type_holds_an_equals_sign() -> None:
    """The NHWC encoding ``{order = #NHWC}`` holds `` = ``; the declared type
    and the stored type are still read right."""
    module = di.Module.parse(_NCE)
    op = module.defs["%cst_1"]
    assert di.declared_type(op) == "tensor<16x16x1x1x!qElemType, {order = #NHWC}>"
    assert di.base_type(op) == "tensor<16x16x1x1xsi8>"


def test_each_weight_quantizer_is_followed_to_what_the_pass_made_of_it() -> None:
    view = di.compiler_view(_dump())
    assert view["before_split"] == {
        "fake_quantize": 3,
        "on_constant": 2,
        "on_float_constant": 1,
        "on_integer_constant": 1,
        "stored_elements": {"f32": 1, "si8": 1},
    }
    outcomes = {row["name"]: row["outcome"] for row in view["weight_fq"]}
    assert outcomes == {
        "dw/fq_weights": "legacy_dropped",
        "pw/fq_weights": "quantized_constant",
    }
    assert view["legacy_branch_fired_names"] == ["dw/fq_weights"]
    assert view["after_split"]["legacy_constants"] == 1
    assert view["after_split"]["fake_quantize"] == 0


def test_the_dpu_weights_types_are_read() -> None:
    dpu = di.compiler_view(_dump())["dpu"]
    assert dpu["contractions"] == 2
    assert dpu["quantized_weights"] == 1
    assert dpu["float_weights"] == 1
    rows = {r["layer"]: r for r in dpu["rows"]}
    assert rows["dw"]["weight_element"] == "f16"
    assert rows["pw"]["quantized_storage"] == "u8"


def test_a_kept_quantizer_is_not_counted_as_fired() -> None:
    after = _AFTER.replace(
        "%cst_4 = const.Declare",
        "%cst_9 = const.Declare tensor<16x1x1x1xf16> = dense<1.0> : "
        "tensor<16x1x1x1xf16> loc(#loc1)\n    %9 = IE.FakeQuantize(%cst_4, %cst_9, "
        "%cst_9, %cst_9, %cst_9) {levels_or_low_fp_type = 255 : i64} : "
        "tensor<16x1x3x3xf16> -> tensor<16x1x3x3xf16> loc(#loc24)\n    %cst_4 = "
        "const.Declare",
    ).replace("[#loc2, #loc5]", "[#loc2]")
    after += (
        '#loc24 = loc(fused<{name = "dw/fq_weights", type = "FakeQuantize"}>[#loc2])\n'
    )
    text = _dump().replace(_AFTER, after)
    view = di.compiler_view(text)
    assert view["legacy_branch_fired_names"] == []
    assert view["weight_fq_outcomes"]["kept_fakequantize"] == 1


def test_the_dpu_check_names_a_quantized_layer_with_float_weights() -> None:
    view = di.compiler_view(_dump())
    ov = {
        "contraction_rows": {
            "dw": {"type": "GroupConvolution", "weights": "fq_on_float_constant"},
            "pw": {"type": "Convolution", "weights": "integer_constant"},
            "gone": {"type": "MatMul", "weights": "integer_constant"},
        }
    }
    check = di.dpu_check(ov, view)
    assert check["reach_dpu_with_float_weights"] == ["dw"]
    assert check["reach_dpu_quantized"] == 1
    assert check["no_dpu_op_of_that_name"] == ["gone"]
    assert not check["not_found_covered_by_other_quantized"]


def _elf(sections: list[tuple[str, bytes]]) -> bytes:
    """A minimal ELF64: a header, the sections' bytes, then the table."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    body = bytearray(64)
    offsets = []
    for _, data in sections:
        offsets.append(len(body))
        body += data
    strtab_offset = len(body)
    body += names
    shoff = len(body)
    table = bytearray(64)  # the NULL section
    at = 1
    for (name, data), offset in zip(sections, offsets, strict=True):
        table += struct.pack("<IIQQQQIIQQ", at, 1, 0, 0, offset, len(data), 0, 0, 1, 0)
        at += len(name) + 1
    table += struct.pack(
        "<IIQQQQIIQQ", at, 3, 0, 0, strtab_offset, len(names), 0, 0, 1, 0
    )
    body += table
    body[:4] = b"\x7fELF"
    body[4] = 2
    struct.pack_into("<Q", body, 0x28, shoff)
    struct.pack_into("<HHH", body, 0x3A, 64, len(sections) + 2, len(sections) + 1)
    return bytes(body)


def _installed(elf: bytes) -> bytes:
    padded = (len(elf) + 4095) // 4096 * 4096
    return elf + bytes(padded - len(elf)) + struct.pack("<Q", padded) + b"OVNPU"


def test_a_blob_differing_only_in_the_compiler_hash_is_equal() -> None:
    ours = _elf([("info.compiler.hash", b"aaaa"), ("data", b"\x01\x02\x03")])
    theirs = _elf([("info.compiler.hash", b"bbbb"), ("data", b"\x01\x02\x03")])
    result = di.compare_blobs(_installed(ours), theirs)
    assert result["equal_apart_from_compiler_hash"]
    assert result["differing_bytes"] == 4
    assert result["differing_outside_compiler_hash"] == 0


def test_a_blob_differing_elsewhere_is_not() -> None:
    ours = _elf([("info.compiler.hash", b"aaaa"), ("data", b"\x01\x02\x03")])
    theirs = _elf([("info.compiler.hash", b"aaaa"), ("data", b"\x01\x09\x03")])
    result = di.compare_blobs(_installed(ours), theirs)
    assert not result["equal_apart_from_compiler_hash"]
    assert result["differing_outside_compiler_hash"] == 1
    assert result["differing_sections"] == [
        {"index": 2, "name": "data", "content_differs": True, "bytes": 3}
    ]


def test_two_whole_blobs_are_compared_in_full() -> None:
    ours = _elf([("info.compiler.hash", b"aaaa"), ("data", b"\x01\x02\x03")])
    theirs = _elf([("info.compiler.hash", b"bbbb"), ("data", b"\x01\x02\x03")])
    result = di.compare_blobs(_installed(ours), _installed(theirs), packaged=True)
    assert result["equal_apart_from_compiler_hash"]
    shorter = _elf([("info.compiler.hash", b"bbbb"), ("data", b"\x01\x02")])
    result = di.compare_blobs(_installed(ours), _installed(shorter), packaged=True)
    assert not result["equal_apart_from_compiler_hash"]


def test_the_reported_builds_are_collected_from_the_records() -> None:
    builds = di.collect()
    nncf = builds["nncf"]
    report = json.loads(
        (REPO / "experiments/p7/nncf/resnet18-PLUGIN.json").read_text("utf-8")
    )
    assert nncf["expected"]["blob"] == [report["blob"]["sha256"]]
    assert nncf["compiler_types"] == ["PLUGIN"]
    headline = json.loads((REPO / "experiments/p7/headline.json").read_text("utf-8"))
    for member, config in headline["headline"].items():
        assert f"{member}/O0-int8/{config}" in builds, member
    for key, entry in builds.items():
        assert len(entry["compiler_types"]) == 1, key
        assert all(len(v) <= 1 for v in entry["expected"].values()), key
    assert "mobilenet_v3_small/variant/O2" in builds


def test_the_build_of_a_record() -> None:
    assert di.accuracy_build({"variant": "fp16", "member": "x"}) is None
    assert di.accuracy_build({"variant": "nncf", "member": "x"}) == "nncf"
    assert di.accuracy_build({"variant": "int8-mse-symmetric", "member": "x"}) == (
        di.Build("x", "O0-int8", "mse-symmetric")
    )
    assert di.accuracy_build({"variant": "O2-no-quantize", "member": "x"}) is None
    cell = {"cell": {"member": "q", "opt_level": "O1", "precision": "int8-qdq"}}
    assert di.bench_build(cell, "O1") == di.Build("q", "qdq", "O1")


def test_openvinos_view_of_nncf_depthwise_weights() -> None:
    """NNCF's depthwise weights: an f16 constant, Convert, a Reshape whose
    shape is computed, a FakeQuantize per output channel; and a convolution
    with i8 weights, Convert, Multiply."""
    ops = pytest.importorskip("openvino.opset13")
    ov = pytest.importorskip("openvino")
    x = ops.parameter([1, 2, 4, 4], np.float32, name="x")
    weights = ops.convert(ops.constant(np.ones((2, 1, 3, 3), np.float16)), "f32")
    shape = ops.concat(
        [ops.constant(np.array([2, 1], np.int64)), ops.constant(np.array([1, 3, 3]))],
        0,
    )
    shaped = ops.reshape(weights, shape, False)
    lo = ops.constant(np.full((2, 1, 1, 1, 1), -1.0, np.float32))
    hi = ops.constant(np.full((2, 1, 1, 1, 1), 1.0, np.float32))
    wq = ops.fake_quantize(shaped, lo, hi, lo, hi, 255)
    dw = ops.group_convolution(x, wq, [1, 1], [1, 1], [1, 1], [1, 1])
    i8 = ops.convert(ops.constant(np.ones((2, 2, 1, 1), np.int8)), "f32")
    scaled = ops.multiply(i8, ops.constant(np.full((2, 1, 1, 1), 0.5, np.float32)))
    y = ops.convolution(dw, scaled, [1, 1], [0, 0], [0, 0], [1, 1])
    view = di.ov_view(ov.Model([y], [x], "m"))
    assert view["weight_fake_quantize"] == 1
    assert view["weight_fq_on_float_constant"] == 1
    assert view["weight_fq"][0]["input_and_output_ranges_equal"]
    assert view["weight_fq"][0]["limits_shape"] == [2, 1, 1, 1, 1]
    assert view["contraction_weights"] == {
        "fq_on_float_constant": 1,
        "integer_constant": 1,
    }


RECORD = REPO / "experiments" / "p7" / "nncf" / "d0089-impact.json"


def test_the_record_was_measured_after_its_prediction() -> None:
    if not RECORD.is_file():
        pytest.skip("the study has not been recorded")
    document = json.loads(RECORD.read_text("utf-8"))
    landed = predictions.landing_sha(di.PREDICTION_ID)
    assert landed is not None and document["prediction_sha"] == landed
    measured = document["measured_at"]
    assert measured["git_dirty"] is False
    assert predictions.is_ancestor(landed, measured["git_sha"])


def test_the_records_verdicts_follow_from_its_entries() -> None:
    if not RECORD.is_file():
        pytest.skip("the study has not been recorded")
    document = json.loads(RECORD.read_text("utf-8"))
    irs = document["irs"]
    prefixes = {
        "nncf_resnet18": "nncf/",
        "project_int8": None,
        "nncf_reduced_limits": "nncf_reduced/",
        "nncf_as_built": "nncf_as_built/",
        "minimal_graphs": "minimal/",
    }
    for group, prefix in prefixes.items():
        if prefix is None:
            members = {
                k: e for k, e in irs.items() if not k.startswith(("nncf", "minimal/"))
            }
        else:
            members = {k: e for k, e in irs.items() if k.startswith(prefix)}
        assert di.group_verdict(group, members) == document["groups"][group], group
    for key, entry in irs.items():
        assert entry["numbers"] == di.ir_numbers(entry), key


def test_the_self_built_compiler_drops_a_per_channel_weight_quantizer(
    tmp_path: Path,
) -> None:
    """The legacy branch on the minimal graph of the upstream trace: a 3x3
    depthwise convolution whose f32 weights have a FakeQuantize with one
    range per output channel. Compile only, the NPU hidden."""
    if not (di.N0_BIN / "vpux-opt.exe").is_file():
        pytest.skip(f"N0's self-built compiler is not at {di.N0_BIN}")
    if Path(di.NO_DRIVER).exists():
        pytest.fail(f"{di.NO_DRIVER} must not exist")
    ov = pytest.importorskip("openvino")
    ops = pytest.importorskip("openvino.opset13")
    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 1, 1, 3, 3)).astype(np.float32)
    hi = np.abs(w).max(axis=(1, 2, 3, 4), keepdims=True)
    lo = -hi
    x = ops.parameter([1, 16, 28, 28], np.float32, name="input")
    wq = ops.fake_quantize(
        ops.constant(w),
        ops.constant(lo),
        ops.constant(hi),
        ops.constant(lo),
        ops.constant(hi),
        255,
    )
    y = ops.group_convolution(x, wq, [1, 1], [1, 1], [1, 1], [1, 1])
    xml = tmp_path / "gc.xml"
    ov.save_model(ov.Model([y], [x], "gc"), str(xml), compress_to_fp16=False)
    routed = di.route(xml, tmp_path / "route")
    assert all(s["returncode"] == 0 for s in routed["steps"]), routed["steps"]
    view = routed["view"]
    assert view["before_split"]["on_float_constant"] == 1
    assert len(view["legacy_branch_fired_names"]) == 1
    assert view["weight_fq_outcomes"] == {"legacy_dropped": 1}
    assert view["dpu"]["float_weights"] == 1
