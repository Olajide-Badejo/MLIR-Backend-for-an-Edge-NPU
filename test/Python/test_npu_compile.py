# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""npu-compile: the serializer's output read back by OpenVINO, and compiled.

For every mapping case of the frontend (each reaches its npu ops) and the
four P1 reference shapes:

- **read_model accepts** the serialized IR, and a **structural comparison**
  finds in OpenVINO's model exactly the layers the ovir module holds: the
  same op types and counts, and per layer the same output shape and element
  type;
- the serializer is **deterministic**: two runs give byte identical .xml and
  .bin files;
- the IR **computes the model**: OpenVINO's CPU plugin, asked for f32, runs
  the IR within the reference interpreter's tolerance, at compute precision
  f32 and at f16 (with the tolerance of an f16 evaluation). A FakeQuantize
  output is held to one quantization step instead: its grid is computed in
  floating point from the limits, so it may round a value near a tie the
  other way (part B models it).

Then the NPU: an **offline compile** for platform 5010 of the reference
shapes and ``mb_conv_c64_h56_k3_f32``, with the manifest checked, and, marked
``npu``, a device compile whose blob must equal the offline one and run
bitwise alike through npu-run and OpenVINO.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool
from npu_compile import CompileError, CompilerUnavailableError, pins
from npu_compile.pipeline import IR, build_ir, compile_onnx, mlir_string, name_signature
from npu_compile.references import REFERENCES
from npu_compile.references import inputs as reference_inputs
from npu_frontend import import_model, refexec, tolerances
from npu_frontend.mapping_cases import CASES, seeded_inputs
from npu_frontend.mlir_reader import read_function
from onnx import ModelProto

ov = pytest.importorskip("openvino")

QDQ_CASES = {"quantize_per_tensor", "quantize_per_axis"}
PRECISION = {
    "FP32": "f32",
    "FP16": "f16",
    "I8": "i8",
    "U8": "u8",
    "I32": "i32",
    "I64": "i64",
}


@pytest.fixture(autouse=True)
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the pipeline at the tools the other tool tests use."""
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    monkeypatch.setenv("NPU_TRANSLATE", str(find_tool("npu-translate")))


@pytest.fixture(scope="module")
def core() -> Any:
    return ov.Core()


class IRCache:
    """Each model's IR, built once per compute precision for the module."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.built: dict[tuple[str, str], IR] = {}

    def get(self, name: str, model: ModelProto, precision: str = "f16") -> IR:
        key = (name, precision)
        if key not in self.built:
            self.built[key] = build_ir(
                model, self.root / precision / name, name, compute_precision=precision
            )
        return self.built[key]


@pytest.fixture(scope="module")
def irs(tmp_path_factory: pytest.TempPathFactory) -> IRCache:
    return IRCache(tmp_path_factory.mktemp("ir"))


def models() -> list[tuple[str, ModelProto, dict[str, np.ndarray]]]:
    cases = [(c.name, c.build()) for c in CASES]
    out = [(name, model, seeded_inputs(model)) for name, model in cases]
    out += [
        (f"ref_{n}", build(), reference_inputs(n)) for n, build in REFERENCES.items()
    ]
    return out


MODELS = models()
IDS = [name for name, _, _ in MODELS]


# =============================================================================
# Naming the interface.
# =============================================================================


def test_mlir_string_escapes_what_mlir_needs() -> None:
    assert mlir_string("x") == '"x"'
    assert mlir_string('a"b\\c') == '"a\\22b\\5Cc"'
    assert mlir_string("é") == '"\\C3\\A9"'


def test_name_signature_names_arguments_and_results() -> None:
    text = (
        "module {\n"
        "  func.func @main(%arg0: tensor<1x2xf32> loc(#loc1), %arg1: tensor<2xf32> loc(#loc2)) "
        "-> (tensor<1x2xf32>, tensor<2xf32>) {\n"
    )
    named = name_signature(text, ["a", "b"], ["y", 'z"'])
    assert (
        '%arg0: tensor<1x2xf32> {ovir.name = "a"} loc(#loc1), '
        '%arg1: tensor<2xf32> {ovir.name = "b"} loc(#loc2)) -> '
        '(tensor<1x2xf32> {ovir.name = "y"}, tensor<2xf32> {ovir.name = "z\\22"}) {'
    ) in named


def test_name_signature_refuses_a_mismatch() -> None:
    text = "  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n"
    with pytest.raises(CompileError, match="1 arguments and the model 2"):
        name_signature(text, ["a", "b"], ["y"])


# =============================================================================
# The serialized IR, read back.
# =============================================================================


def ovir_layer_types(ir: IR) -> Counter[str]:
    """The OpenVINO layer types the ovir module should become."""
    text = ir.ovir.read_text(encoding="utf-8")
    names = Counter(
        line.split("ovir.", 1)[1].split()[0]
        for line in text.splitlines()
        if "= ovir." in line
    )
    types = Counter({("Const" if k == "Constant" else k): v for k, v in names.items()})
    types["Parameter"] = len(ir.argument_names)
    types["Result"] = len(ir.result_names)
    return types


def _implicit_slice_axes(node: Any) -> bool:
    """A Constant OpenVINO adds itself: Slice-8 read with no axes input gets
    one (0 to rank - 1), which is not a layer of the file (ADR 0035)."""
    if node.get_type_name() != "Constant":
        return False
    targets = list(node.output(0).get_target_inputs())
    return len(targets) == 1 and (
        targets[0].get_node().get_type_name() == "Slice" and targets[0].get_index() == 4
    )


def structural_differences(ir: IR, model: Any) -> list[str]:
    layers = ET.parse(ir.xml).getroot().find("layers")
    assert layers is not None
    xml_types = Counter(layer.get("type", "") for layer in layers)
    problems = []
    if xml_types != ovir_layer_types(ir):
        problems.append(
            f"XML layer types {dict(xml_types)} != ovir {dict(ovir_layer_types(ir))}"
        )
    nodes = {
        node.get_friendly_name(): node
        for node in model.get_ops()
        if not _implicit_slice_axes(node)
    }
    read_types = Counter(
        "Const" if n.get_type_name() == "Constant" else n.get_type_name()
        for n in nodes.values()
    )
    if read_types != xml_types:
        problems.append(f"read_model types {dict(read_types)} != XML {dict(xml_types)}")
    for layer in layers:
        name, kind = layer.get("name", ""), layer.get("type", "")
        node = nodes.get(name)
        if node is None:
            problems.append(f"layer {name} ({kind}) is not in the model OpenVINO read")
            continue
        expected = "Constant" if kind == "Const" else kind
        if node.get_type_name() != expected:
            problems.append(f"{name}: type {node.get_type_name()} != {kind}")
        output = layer.find("output")
        if output is None:
            continue
        for index, port in enumerate(output):
            dims = [int(d.text or "") for d in port.findall("dim")]
            precision = PRECISION[port.get("precision", "")]
            shape = [int(d) for d in node.get_output_partial_shape(index).to_shape()]
            element = node.get_output_element_type(index).get_type_name()
            if shape != dims or element != precision:
                problems.append(
                    f"{name}: output {shape} {element} != {dims} {precision}"
                )
    return problems


@pytest.mark.parametrize(("name", "model", "inputs"), MODELS, ids=IDS)
def test_read_model_accepts_the_ir_and_it_matches(
    name: str,
    model: ModelProto,
    inputs: dict[str, np.ndarray],
    core: Any,
    irs: IRCache,
) -> None:
    ir = irs.get(name, model)
    read = core.read_model(str(ir.xml))
    assert structural_differences(ir, read) == []
    assert [p.get_any_name() for p in read.inputs] == list(ir.argument_names)
    assert [r.get_any_name() for r in read.outputs] == list(ir.result_names)


@pytest.mark.parametrize(("name", "model", "inputs"), MODELS, ids=IDS)
def test_the_serializer_is_deterministic(
    name: str,
    model: ModelProto,
    inputs: dict[str, np.ndarray],
    irs: IRCache,
    tmp_path: Path,
) -> None:
    first = irs.get(name, model)
    second = build_ir(model, tmp_path, name)
    assert first.ovir.read_bytes() == second.ovir.read_bytes()
    assert first.xml.read_bytes() == second.xml.read_bytes()
    assert first.bin.read_bytes() == second.bin.read_bytes()


def test_the_structural_comparison_can_fail(core: Any, tmp_path: Path) -> None:
    name, model, _ = MODELS[IDS.index("ref_conv")]
    ir = build_ir(model, tmp_path, name)
    read = core.read_model(str(ir.xml))
    ir.ovir.write_text(
        ir.ovir.read_text(encoding="utf-8").replace("= ovir.Relu", "= ovir.Sigmoid"),
        encoding="utf-8",
    )
    assert any("ovir" in p for p in structural_differences(ir, read))


@pytest.mark.parametrize("precision", ["f32", "f16"])
@pytest.mark.parametrize(("name", "model", "inputs"), MODELS, ids=IDS)
def test_the_ir_computes_the_model_on_cpu(
    name: str,
    model: ModelProto,
    inputs: dict[str, np.ndarray],
    precision: str,
    core: Any,
    irs: IRCache,
) -> None:
    ir = irs.get(name, model, precision)
    compiled = core.compile_model(
        core.read_model(str(ir.xml)), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
    )
    request = compiled.create_infer_request()
    request.infer([inputs[n] for n in ir.argument_names])
    imported = import_model(model)
    bounded = refexec.execute(
        read_function(imported.generic),
        [inputs[n] for n in imported.argument_names],
        precision=None if precision == "f32" else precision,
    )
    for index, reference in enumerate(bounded):
        actual = request.get_output_tensor(index).data.astype(np.float64)
        if name in QDQ_CASES:
            step = max(float(s) for s in _dequantize_scales(imported.text))
            limit = step * 1.001 + 8 * tolerances.unit_roundoff(precision) * float(
                np.abs(reference.value).max()
            )
            assert float(np.abs(actual - reference.value).max()) <= limit
        else:
            measured = tolerances.compare(actual, reference.value, reference.error)
            assert measured["passed"], measured


def _dequantize_scales(npu_text: str) -> list[str]:
    line = next(line for line in npu_text.splitlines() if "npu.dequantize" in line)
    return line.split("scales = array<f32: ", 1)[1].split(">", 1)[0].split(", ")


# =============================================================================
# The NPU compiler.
# =============================================================================


def offline_or_skip(path: Path, out: Path, name: str, **kwargs: Any) -> dict[str, Any]:
    try:
        return compile_onnx(path, out, name=name, **kwargs)
    except CompilerUnavailableError as exc:
        # Windows is the target and its wheel ships the compiler, so there a
        # missing compiler fails; elsewhere it may be absent (D-0075).
        if sys.platform == "win32":
            raise
        pytest.skip(f"the OpenVINO wheel here has no NPU compiler: {exc}")


def write_model(model: ModelProto, path: Path) -> Path:
    path.write_bytes(model.SerializeToString())
    return path


def offline_members() -> list[tuple[str, ModelProto]]:
    from npu_suite.microbenchmarks import MICROBENCHMARKS

    members = [(f"ref_{n}", build()) for n, build in REFERENCES.items()]
    members.append(
        ("mb_conv_c64_h56_k3_f32", MICROBENCHMARKS["mb_conv_c64_h56_k3_f32"].build())
    )
    return members


@pytest.mark.parametrize(
    ("name", "model"), offline_members(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_offline_compile_for_platform_5010(
    name: str, model: ModelProto, tmp_path: Path
) -> None:
    path = write_model(model, tmp_path / f"{name}.onnx")
    manifest = offline_or_skip(path, tmp_path / "out", name, mode="offline", repeats=1)
    blob = (tmp_path / "out" / f"{name}.blob").read_bytes()
    assert blob[:4] == b"\x7fELF"
    record = manifest["compiles"]["offline"]
    assert record["config"]["NPU_PLATFORM"] == pins.PLATFORM
    assert record["config"]["NPU_COMPILER_TYPE"] == "PLUGIN"
    assert record[
        "deterministic"
    ], "two offline compiles of one IR gave different blobs"
    assert manifest["blob"]["sha256"] == record["blob_sha256"]
    for key in ("npu_mlir_sha256", "ovir_mlir_sha256", "xml_sha256", "bin_sha256"):
        assert len(manifest["ir"][key]) == 64
    assert manifest["environment"]["compile_cache"]["cache_dir"] == ""
    assert "Users" not in json.dumps(manifest), "a manifest must hold no local paths"


def test_the_command_line_compiles_offline(tmp_path: Path) -> None:
    path = write_model(REFERENCES["conv"](), tmp_path / "conv.onnx")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "npu_compile",
            str(path),
            "--out-dir",
            str(tmp_path / "out"),
            "--repeats",
            "0",
        ],
        cwd=REPO / "python",
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 3 and sys.platform != "win32":
        pytest.skip(f"no NPU compiler here: {completed.stderr.strip()}")
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "out" / "conv.manifest.json").is_file()
    assert "offline blob" in completed.stdout


def test_the_command_line_names_a_failed_stage(tmp_path: Path) -> None:
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "npu_compile",
            str(broken),
            "--out-dir",
            str(tmp_path / "out"),
        ],
        cwd=REPO / "python",
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0


@pytest.mark.npu
def test_device_blob_equals_offline_and_runs_bitwise(core: Any, tmp_path: Path) -> None:
    path = write_model(REFERENCES["conv"](), tmp_path / "conv.onnx")
    out = tmp_path / "out"
    manifest = compile_onnx(path, out, name="conv", mode="both", repeats=0)
    assert manifest["offline_equals_device"] is True
    x = reference_inputs("conv")["x"]
    np.save(tmp_path / "x.npy", x)
    completed = subprocess.run(
        [
            str(find_tool("npu-run")), str(out / "conv.blob"), "--input", f"x={tmp_path / 'x.npy'}",
            "--output", f"0={tmp_path / 'y.npy'}", "--warmup", "0", "--iterations", "1",
            "--timeout-ms", "10000", "--setup-timeout-ms", "120000", "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )  # fmt: skip
    assert completed.returncode == 0, completed.stderr
    request = core.import_model(
        io.BytesIO((out / "conv.blob").read_bytes()), "NPU"
    ).create_infer_request()
    request.set_input_tensor(0, ov.Tensor(x))
    request.start_async()
    assert request.wait_for(10_000), "OpenVINO inference did not finish within 10 s"
    expected = request.get_output_tensor(0).data
    assert np.load(tmp_path / "y.npy").tobytes() == expected.tobytes()
