# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""`models/suite.json` pins everything it should, and the generators agree.

Runs everywhere: needs onnx only, no cache, no torch, no `npu-opt`.
"""

from __future__ import annotations

import re

import pytest
from npu_frontend.onnx_importer import PINNED_OPSET
from npu_suite import manifest as suite
from npu_suite.microbenchmarks import MICROBENCHMARKS
from npu_suite.microbenchmarks import OPSET as MICROBENCHMARK_OPSET

DATA = suite.load_manifest()
SHA256 = re.compile(r"^[0-9a-f]{64}$")
CENSUS_TRAINED = {
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
    "vit_tiny_patch16_224",
}
V2_SYNTHETIC = {
    "lenet",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
    "lenet_batched",
}


def test_the_opsets_agree() -> None:
    assert DATA["opset"] == PINNED_OPSET == MICROBENCHMARK_OPSET


def test_the_members_are_the_brief_s() -> None:
    assert set(DATA["trained"]) == CENSUS_TRAINED
    assert set(DATA["synthetic"]) == V2_SYNTHETIC
    assert set(DATA["microbenchmarks"]) == set(MICROBENCHMARKS)


@pytest.mark.parametrize("member", list(suite.members(DATA)), ids=lambda m: m.name)
def test_every_export_is_pinned(member: suite.Member) -> None:
    assert member.export_sha256 is not None
    assert SHA256.match(member.export_sha256)
    assert member.entry["licence"]["weights"]


@pytest.mark.parametrize("name", sorted(CENSUS_TRAINED))
def test_every_trained_weight_is_pinned_with_its_licence(name: str) -> None:
    entry = DATA["trained"][name]
    weights = entry["weights"]
    assert SHA256.match(weights["sha256"])
    assert weights["url"].startswith("https://")
    assert weights["sha256_cross_check"]
    licence = entry["licence"]
    for key in ("statement_source", "code_source", "dataset_source"):
        assert licence[key].startswith("https://"), key
    if entry["source"] == "torchvision":
        # torchvision names each file by its hash's first 8 hex digits.
        assert weights["sha256"][:8] in weights["url"]


def test_the_microbenchmarks_regenerate_to_their_pins() -> None:
    """The generator is deterministic and the manifest is current."""
    import hashlib

    for name, benchmark in MICROBENCHMARKS.items():
        model = suite.canonicalize(benchmark.build())
        digest = hashlib.sha256(model.SerializeToString()).hexdigest()
        assert digest == DATA["microbenchmarks"][name]["export_sha256"], name


def test_the_sweep_covers_every_kind_at_both_precisions() -> None:
    covered = {(m.kind, m.precision) for m in MICROBENCHMARKS.values()}
    for kind in ("conv", "depthwise", "matmul", "elementwise", "pooling"):
        assert {(kind, "f32"), (kind, "f16")} <= covered, kind


def test_the_qdq_set_is_present() -> None:
    quantized = {m.name for m in MICROBENCHMARKS.values() if m.kind.startswith("qdq")}
    assert quantized == {
        "mb_qdq_conv_per_tensor_i8",
        "mb_qdq_conv_per_channel_i8",
        "mb_qdq_matmul_per_tensor_i8",
        "mb_qdq_matmul_per_channel_i8",
    }
