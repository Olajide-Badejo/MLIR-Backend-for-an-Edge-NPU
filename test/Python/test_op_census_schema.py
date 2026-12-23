# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The schema of the committed op census, experiments/p2/op_census.json.

The census is produced by scripts/op_census.py, which needs torch and runs
outside the project lock. These tests need neither: they read the committed
JSON and check the shape every consumer relies on (the dialect coverage
check reads ``summary``; ADR 0022 cites the per model counts and variants),
and the internal consistency a hand edit would break: the summary is exactly
the union of the per model op counts, the microbenchmarks and the
quantization entry.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from conftest import REPO

CENSUS = REPO / "experiments" / "p2" / "op_census.json"

TRAINED = {
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
    "vit_tiny_patch16_224",
}
SYNTHETIC = {
    "lenet",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
    "lenet_batched",
}
MICROBENCHMARKS = {"conv", "depthwise", "matmul", "elementwise", "pooling"}
MODEL_KEYS = {
    "opset_imports",
    "ir_version",
    "producer",
    "node_count",
    "initializer_count",
    "op_counts",
    "batch_normalization_survives",
    "variants",
    "input_shape",
    "source",
}


@pytest.fixture(scope="module")
def census() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(CENSUS.read_text(encoding="utf-8"))
    return data


def test_top_level(census: dict[str, Any]) -> None:
    assert census["schema"] == "npu-op-census/1"
    assert set(census) == {
        "schema",
        "manifest",
        "trained",
        "synthetic",
        "microbenchmarks",
        "quantization",
        "summary",
    }


def test_manifest_pins_the_run(census: dict[str, Any]) -> None:
    manifest = census["manifest"]
    assert re.fullmatch(r"[0-9a-f]{7,40}", manifest["git_sha"])
    assert manifest["opset"] == 23
    assert isinstance(manifest["seed"], int)
    assert manifest["command"].startswith("python scripts/op_census.py")
    for package in ("torch", "torchvision", "timm", "onnx", "onnxruntime"):
        assert manifest["versions"][package], package
    # No local profile path may be committed (ground rule 0.3).
    assert not re.search(r"[A-Za-z]:\\Users\\", json.dumps(census))


def test_every_suite_model_is_recorded(census: dict[str, Any]) -> None:
    assert set(census["trained"]) == TRAINED
    assert set(census["synthetic"]) == SYNTHETIC
    for name, model in {**census["trained"], **census["synthetic"]}.items():
        assert MODEL_KEYS <= set(model), name
        assert model["opset_imports"]["ai.onnx"] == 23, name
        counts = model["op_counts"]
        assert counts and all(
            isinstance(count, int) and count > 0 for count in counts.values()
        ), name
        assert sum(counts.values()) == model["node_count"], name
        assert set(model["variants"]) == set(counts), name
        for op, variants in model["variants"].items():
            assert sum(variant["count"] for variant in variants) == counts[op], (
                name,
                op,
            )


def test_trained_exports_agree_with_torch(census: dict[str, Any]) -> None:
    # The census exports are only evidence if they compute what the model
    # computes; the census records onnxruntime against torch for each.
    for name, model in census["trained"].items():
        assert model["onnxruntime_max_abs_diff_vs_torch"] < 1e-3, name
        assert model["batch_normalization_survives"] is False, name


def test_synthetic_models_match_v2(census: dict[str, Any]) -> None:
    for name, model in census["synthetic"].items():
        assert model["matches_v2_expected_nodes"] is True, name


def test_summary_is_the_union(census: dict[str, Any]) -> None:
    expected: dict[str, set[str]] = {}
    for name, model in {**census["trained"], **census["synthetic"]}.items():
        for op in model["op_counts"]:
            expected.setdefault(op, set()).add(name)
    assert set(census["microbenchmarks"]) == MICROBENCHMARKS
    for kind, entry in census["microbenchmarks"].items():
        for op in entry["onnx_ops"]:
            expected.setdefault(op, set()).add(f"microbenchmark:{kind}")
    for op in census["quantization"]["onnx_ops"]:
        expected.setdefault(op, set()).add("spec:quantization")
    assert {op: set(users) for op, users in census["summary"].items()} == expected
    for users in census["summary"].values():
        assert users == sorted(users)
