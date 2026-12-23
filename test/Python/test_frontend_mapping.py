# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Every mapping of the ONNX importer, on its minimal model.

For each case of `npu_frontend.mapping_cases`: the model imports, the module
passes the real `npu-opt` verifiers (the importer cannot return anything
else), it holds exactly the expected `npu` ops, every op carries the ONNX
node's name as its location, and the reference interpreter agrees with
onnxruntime within the derived tolerance.

`npu-opt` is found by `conftest.find_tool`, so without a build these tests
skip with the path looked at, and with ``NPU_REQUIRE_TOOLS=1`` (CI) they fail.
"""

from __future__ import annotations

import json
import re

import pytest
from conftest import REPO, find_tool
from npu_frontend import agreement, import_model, op_mapping
from npu_frontend.mapping_cases import CASES, MappingCase, seeded_inputs
from npu_frontend.mlir_reader import read_function

NPU_OPS_TD = REPO / "include" / "NPU" / "Dialect" / "NPU" / "IR" / "NPUOps.td"
CENSUS = REPO / "experiments" / "p2" / "op_census.json"


@pytest.fixture(autouse=True)
def npu_opt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the importer at the same npu-opt the other tool tests use."""
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))


def dialect_ops() -> set[str]:
    text = NPU_OPS_TD.read_text(encoding="utf-8")
    return set(re.findall(r'^def NPU_\w+Op\s*:\s*NPU_\w+<"([a-z_0-9]+)"', text, re.M))


def test_the_converters_are_the_census() -> None:
    """The importer maps exactly the census op types, as ADR 0022 planned."""
    census = set(json.loads(CENSUS.read_text(encoding="utf-8"))["summary"])
    assert set(op_mapping.CONVERTERS) == census


def test_the_docstring_lists_every_converter() -> None:
    assert sorted(op_mapping.documented_converters()) == sorted(op_mapping.CONVERTERS)


def test_every_converter_has_a_case() -> None:
    assert {case.onnx_op for case in CASES} == set(op_mapping.CONVERTERS)


def test_the_cases_reach_every_dialect_op() -> None:
    reached = {op for case in CASES for op in case.expected_ops}
    assert reached == dialect_ops()


def test_case_names_are_unique() -> None:
    names = [case.name for case in CASES]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_mapping(case: MappingCase) -> None:
    model = case.build()
    imported = import_model(model)

    counts = {name.removeprefix("npu."): n for name, n in imported.op_counts().items()}
    assert counts == case.expected_ops

    # Structural check: every npu op carries a NameLoc naming the ONNX node
    # (or initializer) it came from, and every node that emits an op is named
    # by one. The reader resolves the printer's `#loc` aliases.
    operations = read_function(imported.generic).operations
    names = {node.name for node in model.graph.node}
    names |= {initializer.name for initializer in model.graph.initializer}
    for operation in operations:
        assert operation.location in names, (operation.name, operation.location)
    emitting = {node.name for node in model.graph.node if node.op_type != "Identity"}
    assert emitting <= {operation.location for operation in operations}

    inputs = seeded_inputs(model)
    for result in agreement.compare(model, imported, inputs):
        assert result.passed, result


def test_frontend_md_lists_every_converter() -> None:
    text = (REPO / "docs" / "FRONTEND.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `([A-Za-z]+)` \| ", text, re.M))
    assert listed == set(op_mapping.CONVERTERS)


def test_a_rank_0_initializer_imports_as_rank_0() -> None:
    """D-0078: a scalar initializer was written as tensor<1x...> and refused."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "c"], ["y"], name="add")],
        "scalar",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializer=[numpy_helper.from_array(np.array(-0.25, np.float32), "c")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    imported = import_model(model)
    assert "dense<-2.500000e-01> : tensor<f32>" in imported.text
    for result in agreement.compare(model, imported, seeded_inputs(model)):
        assert result.passed, result
