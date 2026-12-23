# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The four P1 reference shapes, as ONNX models this compiler imports.

P1's oracle (scripts/oracle_run.py) built its reference models with the
OpenVINO API, so they never passed through this project. P4 runs the same
shapes through npu-compile, built in ONNX from the same seeds. Where P1 used
an op the npu dialect does not have (the census decides the op set, ADR
0022), the shape keeps its structure with the nearest op the dialect has,
and each such change is listed in the model's ``doc_string`` and here:

- ``eltwise``: P1's ``sigmoid(tanh(x * a + b) * x - c)``. The dialect has no
  Tanh and no Sub, so it is ``sigmoid(sigmoid(x * a + b) * x + (-c))``.
- ``cnn``: P1 ended in a Softmax, which the dialect does not have (no suite
  model needs one outside attention); the model ends at the logits.
- ``conv`` and ``matmul`` are P1's exactly: the same shapes, seeds and
  weight draws.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper, numpy_helper

OPSET: Final[int] = 23
_IR_VERSION: Final[int] = 10
F32 = TensorProto.FLOAT

#: The seed of P1's probe convolution (scripts/probe_npu.py).
PROBE_SEED: Final[int] = 20261222


def _model(
    name: str,
    doc: str,
    nodes: list[onnx.NodeProto],
    inputs: list[tuple[str, tuple[int, ...]]],
    outputs: list[tuple[str, tuple[int, ...]]],
    initializers: dict[str, np.ndarray],
) -> ModelProto:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, F32, list(s)) for n, s in inputs],
        [helper.make_tensor_value_info(n, F32, list(s)) for n, s in outputs],
        initializer=[numpy_helper.from_array(a, n) for n, a in initializers.items()],
    )
    graph.doc_string = doc
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="npu-mlir P4 references",
    )
    model.ir_version = _IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def conv() -> ModelProto:
    """P1's probe: 1x8x32x32, 16 3x3 filters, pad 1, bias, ReLU."""
    rng = np.random.default_rng(PROBE_SEED)
    rng.standard_normal((1, 8, 32, 32))  # the input draw, made by the caller
    w = (rng.standard_normal((16, 8, 3, 3)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((1, 16, 1, 1)) * 0.1).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["c", "b"], ["s"], name="bias"),
        helper.make_node("Relu", ["s"], ["y"], name="relu"),
    ]
    return _model(
        "ref_conv",
        "P1's probe convolution.",
        nodes,
        [("x", (1, 8, 32, 32))],
        [("y", (1, 16, 32, 32))],
        {"w": w, "b": b},
    )


def matmul() -> ModelProto:
    """P1's fully connected layer: [16, 64] x [64, 32] plus bias."""
    rng = np.random.default_rng(20261223)
    rng.standard_normal((16, 64))
    w = (rng.standard_normal((64, 32)) * 0.125).astype(np.float32)
    b = (rng.standard_normal((1, 32)) * 0.1).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["m"], name="matmul"),
        helper.make_node("Add", ["m", "b"], ["y"], name="bias"),
    ]
    return _model(
        "ref_matmul",
        "P1's fully connected layer.",
        nodes,
        [("x", (16, 64))],
        [("y", (16, 32))],
        {"w": w, "b": b},
    )


def eltwise() -> ModelProto:
    """P1's elementwise chain, Tanh and Sub replaced (module docstring)."""
    rng = np.random.default_rng(20261224)
    rng.standard_normal((1, 16, 16, 16))
    a = (rng.standard_normal((1, 16, 1, 1)) * 0.5).astype(np.float32)
    b = (rng.standard_normal((1, 16, 1, 1)) * 0.5).astype(np.float32)
    minus_c = np.array(-0.25, np.float32)
    nodes = [
        helper.make_node("Mul", ["x", "a"], ["xa"], name="scale"),
        helper.make_node("Add", ["xa", "b"], ["xab"], name="shift"),
        helper.make_node("Sigmoid", ["xab"], ["t"], name="squash"),
        helper.make_node("Mul", ["t", "x"], ["tx"], name="gate"),
        helper.make_node("Add", ["tx", "minus_c"], ["d"], name="offset"),
        helper.make_node("Sigmoid", ["d"], ["y"], name="sigmoid"),
    ]
    return _model(
        "ref_eltwise",
        "P1's eltwise chain with Tanh as Sigmoid and x - c as x + (-c): the "
        "npu dialect has neither Tanh nor Sub.",
        nodes,
        [("x", (1, 16, 16, 16))],
        [("y", (1, 16, 16, 16))],
        {"a": a, "b": b, "minus_c": minus_c},
    )


def cnn() -> ModelProto:
    """P1's small network without its final Softmax (module docstring)."""
    rng = np.random.default_rng(20261225)
    rng.standard_normal((1, 3, 32, 32))
    w1 = (rng.standard_normal((8, 3, 3, 3)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal((1, 8, 1, 1)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((16, 8, 3, 3)) * 0.1).astype(np.float32)
    b2 = (rng.standard_normal((1, 16, 1, 1)) * 0.1).astype(np.float32)
    wf = (rng.standard_normal((16 * 8 * 8, 10)) * 0.02).astype(np.float32)
    bf = (rng.standard_normal((1, 10)) * 0.1).astype(np.float32)
    nodes = []
    for i, (inp, out) in enumerate((("x", "p1"), ("p1", "p2")), start=1):
        nodes += [
            helper.make_node(
                "Conv", [inp, f"w{i}"], [f"c{i}"], name=f"conv{i}", pads=[1, 1, 1, 1]
            ),
            helper.make_node("Add", [f"c{i}", f"b{i}"], [f"s{i}"], name=f"bias{i}"),
            helper.make_node("Relu", [f"s{i}"], [f"r{i}"], name=f"relu{i}"),
            helper.make_node(
                "MaxPool",
                [f"r{i}"],
                [out],
                name=f"pool{i}",
                kernel_shape=[2, 2],
                strides=[2, 2],
            ),
        ]
    nodes += [
        helper.make_node("Flatten", ["p2"], ["flat"], name="flatten", axis=1),
        helper.make_node("MatMul", ["flat", "wf"], ["m"], name="fc"),
        helper.make_node("Add", ["m", "bf"], ["y"], name="fc_bias"),
    ]
    return _model(
        "ref_cnn",
        "P1's conv-relu-pool x2 and fully connected network, ending at the "
        "logits: the npu dialect has no Softmax.",
        nodes,
        [("x", (1, 3, 32, 32))],
        [("y", (1, 10))],
        {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "wf": wf, "bf": bf},
    )


def inputs(name: str) -> dict[str, np.ndarray]:
    """P1's seeded input of reference ``name``: the first draw of its seed."""
    seed, shape = {
        "conv": (PROBE_SEED, (1, 8, 32, 32)),
        "matmul": (20261223, (16, 64)),
        "eltwise": (20261224, (1, 16, 16, 16)),
        "cnn": (20261225, (1, 3, 32, 32)),
    }[name]
    return {"x": np.random.default_rng(seed).standard_normal(shape).astype(np.float32)}


REFERENCES: Final[dict[str, Callable[[], ModelProto]]] = {
    "conv": conv,
    "matmul": matmul,
    "eltwise": eltwise,
    "cnn": cnn,
}
