# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N2's hybrid path: ``scripts/n2_hybrid.py`` and npu-compile's hybrid backend.

What needs no Intel tool runs everywhere (CI included): the plugin
container and its packaging on the committed fixture blob, the comparisons,
the IR normalisation, the lazy constant evaluator behind the Stage C
explanation, the command lines, the refusals of ``--backend hybrid``, and
the committed records. What runs Intel's self-built ``vpux-opt`` is
skipped where ``C:/dev/n0`` is absent. Nothing here touches the NPU.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool

FIXTURE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"
N0_TOOLS = Path("C:/dev/n0/src/openvino/bin/intel64/Release")
HAVE_N0 = (N0_TOOLS / "vpux-opt.exe").is_file()


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


h = _load("n2_hybrid")


# =============================================================================
# The plugin container.
# =============================================================================


def test_the_fixture_container_is_read_as_the_plugin_writes_it() -> None:
    blob = FIXTURE.read_bytes()
    frame = h.container(blob)
    assert frame["payload_bytes"] % h.PAGE == 0
    assert frame["payload_bytes"] == h.padded(frame["elf_bytes"])
    assert frame["record_bytes"] == len(blob) - frame["payload_bytes"]
    assert h.elf_length(blob) == frame["elf_bytes"]
    (named,) = struct.unpack_from("<Q", blob, len(blob) - 13)
    assert named == frame["payload_bytes"]


def test_packaging_the_fixture_elf_gives_the_fixture_back() -> None:
    blob = FIXTURE.read_bytes()
    elf = blob[: h.container(blob)["elf_bytes"]]
    assert h.package(elf, blob) == blob
    assert h.compare_elf(blob, elf)["differing_bytes_in_common_length"] == 0
    assert h.compare_elf(blob, elf)["size_equal"]


def test_an_elf_that_pads_to_another_size_is_not_packaged() -> None:
    blob = FIXTURE.read_bytes()
    elf = bytearray(blob[: h.container(blob)["elf_bytes"]])
    # A file longer than its ELF (trailing bytes) is not an ELF to package.
    assert h.package(bytes(elf) + b"\0" * h.PAGE, blob) is None


def test_a_container_that_does_not_add_up_is_refused() -> None:
    blob = bytearray(FIXTURE.read_bytes())
    with pytest.raises(ValueError, match="OVNPU"):
        h.container(bytes(blob[:-1]))
    frame = h.container(bytes(blob))
    blob[frame["elf_bytes"] + 1] = 1
    with pytest.raises(ValueError, match="padding"):
        h.container(bytes(blob))
    with pytest.raises(ValueError, match="ELF64"):
        h.elf_length(b"not an elf" * 10)


# =============================================================================
# The comparisons.
# =============================================================================


def comparison(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "size_equal": True,
        "differing_bytes": 38,
        "differing_bytes_by_region": {h.HASH_SECTION: 38},
        "sections": [45, 45],
        "differing_sections": [
            {"index": 40, "name": h.HASH_SECTION, "differs_in": ["content"]}
        ],
    }
    base.update(overrides)
    return base


def test_only_compiler_hash() -> None:
    assert h.only_compiler_hash(comparison())
    assert h.only_compiler_hash(
        comparison(
            differing_bytes=0, differing_bytes_by_region={}, differing_sections=[]
        )
    )
    assert not h.only_compiler_hash(comparison(size_equal=False))
    assert not h.only_compiler_hash(
        comparison(differing_bytes_by_region={h.HASH_SECTION: 38, "text": 1})
    )
    assert not h.only_compiler_hash(comparison(sections=[45, 46]))
    assert not h.only_compiler_hash(
        comparison(
            differing_sections=[
                {"index": 40, "name": h.HASH_SECTION, "differs_in": ["size"]}
            ]
        )
    )


def test_verdict_follows_the_packaged_comparison() -> None:
    elf = {"size_equal": True}
    assert h.verdict(elf, {"equal_apart_from_compiler_hash": True})[
        "code_identical_to_installed"
    ]
    assert not h.verdict(elf, None)["equal_apart_from_compiler_hash"]


def test_decode_differences() -> None:
    a = {"descriptors": [{"fields": {"x": 1, "y": 2}}], "applied": True}
    assert h.decode_differences(a, json.loads(json.dumps(a)))["equal"]
    b = {"descriptors": [{"fields": {"x": 1, "y": 3}}], "applied": True}
    found = h.decode_differences(a, b)
    assert not found["equal"]
    assert found["differing"] == [
        {"field": "descriptors[0].fields.y", "installed": 2, "hybrid": 3}
    ]


def test_known_good_is_p4s_blob() -> None:
    good = h.known_good("lenet")
    assert good is not None
    assert good["sha256"].startswith("32ea2db6eebe71c6")
    assert h.known_good("no_such_member") is None


# =============================================================================
# The IR text.
# =============================================================================

GENERIC = (
    '    %0 = "const.Declare"() <{content = #const.Contentdense<[1.0, 2.0]> : '
    "tensor<2xf16>}> : () -> tensor<2xf16> loc(#loc1)\n"
)


def test_generic_constants_are_rewritten_into_the_custom_form() -> None:
    text, count = h.generic_with_custom_constants(GENERIC)
    assert count == 1
    assert "const.Declare tensor<2xf16> = dense<[1.0, 2.0]> : tensor<2xf16>" in text


def test_the_network_info_op_is_removed_whole() -> None:
    module = (
        "module @main {\n"
        "  net.NetworkInfo entryPoint : @main inputsInfo : {\n"
        '    DataInfo "a" : tensor<1xf16>\n'
        "  } outputsInfo : {\n"
        '    DataInfo "b" : tensor<1xf16>\n'
        "  } loc(#loc1)\n"
        "  func.func @main() {\n"
        "  }\n"
        "}\n"
    )
    text, count = h.without_network_info(module)
    assert count == 1
    assert "DataInfo" not in text and "func.func @main" in text


def test_normalize_and_diff_ignore_locations() -> None:
    a = '%0 = IE.ReLU(%arg0) : tensor<1xf16> -> tensor<1xf16> loc(fused<{name = "a"}>["a"])\n'
    b = '%0 = IE.ReLU(%arg0) : tensor<1xf16> -> tensor<1xf16> loc(#loc3)\n#loc3 = loc("x")\n'
    assert h.normalize_ir(a) == h.normalize_ir(b)
    assert h.ir_diff(a, b)["equal"]
    c = a.replace("ReLU", "Sigmoid")
    found = h.ir_diff(a, c)
    assert not found["equal"] and found["diff_lines"] == 2


def test_printed_module_is_the_text_after_the_dump_banner() -> None:
    log = (
        "warning: something\n"
        "// -----// IR Dump Before ConvertDynamicQuantToVPUNCE "
        "(convert-dynamic-quant-to-VPU-NCE) //----- //\n"
        "func.func @main() {\n}\n"
    )
    assert h.printed_module(log) == "func.func @main() {\n}\n"
    assert h.printed_module("no dump") == ""


# =============================================================================
# The lazy constants behind the Stage C explanation.
# =============================================================================


def test_base_array_reads_hex_decimal_and_splat() -> None:
    hexed = h.base_array('dense<"0x003C0040">', "tensor<2xf16>")
    assert hexed.tolist() == [1.0, 2.0]
    decimal = h.base_array("dense<[[1.000000e+00, -2.500000e-01]]>", "tensor<1x2xf16>")
    assert decimal.shape == (1, 2) and decimal.tolist() == [[1.0, -0.25]]
    splat = h.base_array("dense<3.000000e+00>", "tensor<2x2xf32>")
    assert splat.shape == (2, 2) and float(splat[1, 1]) == 3.0
    with pytest.raises(ValueError):
        h.base_array("dense<1>", "tensor<2xsi64>")


def test_transformations_are_split_and_applied() -> None:
    text = (
        "#const.Transpose<affine_map<(d0, d1) -> (d1, d0)>>, "
        "#const.Reshape<[3, 2, 1, 1]>, "
        "#const.PadWithZero<[0, 0, 0, 0], [5, 0, 0, 0]>"
    )
    steps = h.split_transformations(text)
    assert [kind for kind, _ in steps] == ["Transpose", "Reshape", "PadWithZero"]
    array = np.arange(6, dtype=np.float16).reshape(2, 3)
    out = h.apply_transformations(array, steps[:2])
    assert out.shape == (3, 2, 1, 1)
    assert out.reshape(3, 2).tolist() == array.T.tolist()
    with pytest.raises(ValueError, match="PadWithZero"):
        h.apply_transformations(array, steps[2:])


def _declare(ssa: str, final: str, values: np.ndarray, base_type: str, tr: str) -> str:
    data = values.astype("<f2").tobytes().hex().upper()
    suffix = f", [{tr}]" if tr else ""
    return (
        f'  {ssa} = const.Declare {final} = dense<"0x{data}"> : {base_type}{suffix}\n'
    )


def test_a_transposed_base_with_a_transpose_is_the_same_constant() -> None:
    weights = np.arange(12, dtype=np.float16).reshape(3, 4)
    common = "#const.Reshape<[4, 3, 1, 1]>"
    imported = _declare(
        "%cst", "tensor<4x3x1x1xf16>", weights.T, "tensor<4x3xf16>", common
    )
    emitted = _declare(
        "%cst",
        "tensor<4x3x1x1xf16>",
        weights,
        "tensor<3x4xf16>",
        f"#const.Transpose<affine_map<(d0, d1) -> (d1, d0)>>, {common}",
    )
    other = "  %0 = IE.ReLU(%arg0) : tensor<1xf16> -> tensor<1xf16>\n"
    found = h.constant_differences(other + imported, other + emitted)
    assert found["other_lines_equal"]
    assert found["only_constant_bases_and_transformations_differ"]
    assert found["every_differing_constant_holds_the_same_value"]
    pair = found["differing_constants"][0]
    assert pair["same_value"]["common_suffix"] == 1
    # A different value is caught.
    wrong = _declare(
        "%cst",
        "tensor<4x3x1x1xf16>",
        weights + 1,
        "tensor<3x4xf16>",
        f"#const.Transpose<affine_map<(d0, d1) -> (d1, d0)>>, {common}",
    )
    assert not h.constant_differences(other + imported, other + wrong)[
        "every_differing_constant_holds_the_same_value"
    ]
    # A differing op is not a constant difference.
    assert not h.constant_differences(
        other + imported, other.replace("ReLU", "Sigmoid") + emitted
    )["only_constant_bases_and_transformations_differ"]


# =============================================================================
# The commands and the backend's refusals (no tool runs).
# =============================================================================


def test_the_backend_commands_start_at_the_ie_level(tmp_path: Path) -> None:
    from npu_compile import hybrid

    tools = hybrid.IntelTools(tmp_path / "bin", tmp_path / "tbb")
    opt, export = hybrid.backend_commands(
        tools, tmp_path / "m.ie.mlir", tmp_path / "m.elf.mlir", tmp_path / "m.blob"
    )
    assert opt[1:4] == [
        "--platform=NPU5010",
        "--default-hw-mode",
        f"--lower-VPUIP-to-ELF={hybrid.ELF_OPTIONS}",
    ]
    assert export[1:3] == ["--platform=NPU5010", "--export-ELF"]
    assert hybrid.display(opt) == [
        "vpux-opt.exe",
        "--platform=NPU5010",
        "--default-hw-mode",
        f"--lower-VPUIP-to-ELF={hybrid.ELF_OPTIONS}",
        "m.ie.mlir",
        "-o",
        "m.elf.mlir",
    ]
    # The script's own commands are the same route.
    assert h.vpux_opt_command(Path("a"), Path("b"))[1:4] == opt[1:4]
    assert h.ELF_OPTIONS == hybrid.ELF_OPTIONS


def test_the_tools_environment_hides_the_npu(tmp_path: Path) -> None:
    from npu_compile import hybrid

    tools = hybrid.IntelTools(tmp_path / "bin", tmp_path / "tbb")
    env = tools.env({"PATH": "rest"})
    assert env["ZE_ENABLE_ALT_DRIVERS"] == hybrid.NO_DRIVER
    assert not Path(hybrid.NO_DRIVER).exists()
    assert env["PATH"].split(";" if sys.platform == "win32" else ":")[:2] == [
        str(tmp_path / "tbb"),
        str(tmp_path / "bin"),
    ]
    assert h.hidden_env()["ZE_ENABLE_ALT_DRIVERS"] == h.NO_DRIVER


def test_missing_intel_tools_are_named(tmp_path: Path) -> None:
    from npu_compile import hybrid

    with pytest.raises(hybrid.HybridUnavailableError, match="vpux-opt.exe"):
        hybrid.IntelTools.locate(tmp_path)
    with pytest.raises(hybrid.HybridUnavailableError, match="NPU_INTEL_TOOLS_DIR"):
        hybrid.IntelTools.locate(environ={hybrid.TOOLS_ENV: str(tmp_path)})


def test_compile_onnx_refuses_an_unknown_backend_and_missing_tools(
    tmp_path: Path,
) -> None:
    from npu_compile import CompileError, CompilerUnavailableError
    from npu_compile.pipeline import compile_onnx

    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    with pytest.raises(CompileError, match="backend must be"):
        compile_onnx(model, tmp_path, backend="nope")
    with pytest.raises(CompilerUnavailableError, match="vpux-opt.exe"):
        compile_onnx(model, tmp_path, backend="hybrid", intel_tools=tmp_path)
    with pytest.raises(CompileError, match="offline only"):
        compile_onnx(model, tmp_path, backend="hybrid", mode="device")


def test_the_command_line_refuses_hybrid_options_out_of_place(tmp_path: Path) -> None:
    from npu_compile.__main__ import main

    model = str(tmp_path / "m.onnx")
    with pytest.raises(SystemExit) as raised:
        main([model, "--out-dir", str(tmp_path), "--intel-tools", str(tmp_path)])
    assert raised.value.code == 2
    with pytest.raises(SystemExit) as raised:
        main(
            [model, "--out-dir", str(tmp_path), "--backend", "hybrid", "--mode", "both"]
        )
    assert raised.value.code == 2
    (tmp_path / "m.onnx").write_bytes(b"")
    code = main(
        [model, "--out-dir", str(tmp_path), "--backend", "hybrid"]
        + ["--intel-tools", str(tmp_path)]
    )
    assert code == 3


# =============================================================================
# The emitter through npu-translate (needs the built tools only).
# =============================================================================

SMALL = """
func.func @main(%x: tensor<1x4xf32> {ovir.name = "x"}) -> (tensor<1x4xf32> {ovir.name = "y"}) {
  %h = ovir.Convert %x {destination_type = f16} : (tensor<1x4xf32>) -> tensor<1x4xf16> loc("to_f16")
  %r = ovir.Relu %h : (tensor<1x4xf16>) -> tensor<1x4xf16> loc("relu")
  %f = ovir.Convert %r {destination_type = f32} : (tensor<1x4xf16>) -> tensor<1x4xf32> loc("to_f32")
  return %f : tensor<1x4xf32>
}
"""


def test_emit_ie_writes_the_module_and_refuses_by_name(tmp_path: Path) -> None:
    from npu_compile import hybrid

    find_tool("npu-translate")
    ovir = tmp_path / "m.ovir.mlir"
    ovir.write_text(SMALL, encoding="utf-8")
    ie = tmp_path / "m.ie.mlir"
    hybrid.emit_ie(ovir, ie)
    text = ie.read_text(encoding="utf-8")
    assert text.startswith("module @main {\n  net.NetworkInfo entryPoint : @main")
    assert "IE.ReLU(%0)" in text
    ovir.write_text(SMALL.replace("ovir.Relu", "ovir.Sigmoid"), encoding="utf-8")
    with pytest.raises(
        hybrid.HybridError, match="is not covered by the Intel IE emitter"
    ):
        hybrid.emit_ie(ovir, ie)
    assert not ie.exists()


# =============================================================================
# With Intel's self-built tools (C:/dev/n0).
# =============================================================================


@pytest.mark.skipif(not HAVE_N0, reason=f"{N0_TOOLS} has no vpux-opt.exe (N0 build)")
def test_vpux_opt_accepts_the_emitters_text_down_to_the_elf(tmp_path: Path) -> None:
    from npu_compile import hybrid

    find_tool("npu-translate")
    ovir = tmp_path / "m.ovir.mlir"
    ovir.write_text(SMALL, encoding="utf-8")
    ie = tmp_path / "m.ie.mlir"
    hybrid.emit_ie(ovir, ie)
    produced = hybrid.compile_ie(
        hybrid.IntelTools.locate(), ie, tmp_path, "m", repeats=1
    )
    assert produced.data[:4] == b"\x7fELF"
    assert produced.deterministic
    assert h.elf_length(produced.data) == len(produced.data)


@pytest.mark.skipif(not HAVE_N0, reason=f"{N0_TOOLS} has no vpux-opt.exe (N0 build)")
def test_the_hybrid_backend_reproduces_the_recorded_conv_elf(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from npu_compile.pipeline import compile_onnx

    recorded = REPO / "experiments" / "n2" / "hybrid.json"
    if not recorded.is_file():
        pytest.skip("experiments/n2/hybrid.json is not written yet")
    record = json.loads(recorded.read_text("utf-8"))
    member = "mb_conv_c64_h56_k3_f16"
    try:
        model = h.onnx_path(member)
    except SystemExit:
        pytest.skip("the suite cache has no ONNX for the member")
    find_tool("npu-opt")
    manifest = compile_onnx(model, tmp_path, name=member, backend="hybrid", repeats=0)
    assert manifest["backend"] == "hybrid"
    assert manifest["environment"]["device_queried"] is False
    assert (
        manifest["blob"]["sha256"] == record["members"][member]["hybrid"]["elf_sha256"]
    )
