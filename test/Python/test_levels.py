# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The optimization levels from the compile path (spec Section 13, ADRs
0056 to 0059): what each member runs at each level, the leave one out
variant names, and the staged Python route against npu-opt's one shot
``--npu-o2`` pipeline. The passes' own rules are lit tests under
test/Transforms."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from conftest import find_tool
from npu_compile import CompileError, levels
from npu_compile.pipeline import (
    Optimization,
    Quantization,
    lower,
    optimize,
)
from test_quantization_calibration import tiny_statistics


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    monkeypatch.setenv("NPU_TRANSLATE", str(find_tool("npu-translate")))


def test_variant_names_round_trip() -> None:
    assert levels.variant("O1") == "O1"
    assert levels.variant("O2", ["quantize"]) == "O2-no-quantize"
    assert (
        levels.variant("O2", ["mixed_precision", "fold_hard_sigmoid"])
        == "O2-no-fold-hard-sigmoid-no-mixed-precision"
    )
    for name in ("O0", "O2", "O2-no-mixed-precision", "O2-no-fold-hard-sigmoid"):
        level, off = levels.parse_variant(name)
        assert levels.variant(level, off) == name


@pytest.mark.parametrize(
    ("level", "without"),
    [("O2", ["inline"]), ("O1", ["quantize"]), ("O0", ["fold_hard_sigmoid"])],
)
def test_a_variant_that_does_not_exist_is_refused(
    level: str, without: list[str]
) -> None:
    with pytest.raises(CompileError):
        levels.variant(level, without)


def test_a_misspelt_variant_name_is_refused() -> None:
    with pytest.raises(CompileError):
        levels.parse_variant("O2-no-quantise")


def test_a_level_holds_only_its_own_pieces(tmp_path: Path) -> None:
    calibration = tmp_path / "c.json"
    calibration.write_text("{}", encoding="utf-8")
    q = Quantization(calibration, "minmax-symmetric")
    with pytest.raises(CompileError, match="hygiene only"):
        Optimization("O1", q)
    with pytest.raises(CompileError, match="hygiene only"):
        Optimization("O1", fold_hard_sigmoid=True)
    with pytest.raises(CompileError, match="no rewrite"):
        Optimization("O0", fold_hard_sigmoid=True)
    with pytest.raises(CompileError, match="level must be"):
        Optimization("O3")
    assert Optimization("O0").lowering == "--npu-o0"
    assert Optimization("O1").lowering == "--npu-o1"
    assert Optimization("O2", q, fold_hard_sigmoid=True).lowering == "--npu-o1"


def test_o2_is_the_headline_with_the_fold() -> None:
    headline = levels.headline()
    o2 = levels.optimization("resnet18", "O2")
    assert o2.fold_hard_sigmoid
    assert o2.quantization is not None
    assert o2.quantization.config == headline["resnet18"] == "mse-symmetric"
    assert o2.quantization.calibration.name == "resnet18.json"
    off = levels.optimization("resnet18", "O2", ["quantize"])
    assert off.quantization is None and off.fold_hard_sigmoid
    nofold = levels.optimization("resnet18", "O2", ["fold_hard_sigmoid"])
    assert not nofold.fold_hard_sigmoid and nofold.quantization is not None
    assert levels.optimization("resnet18", "O1") == Optimization("O1")


def test_a_member_without_calibration_is_not_quantized_at_o2() -> None:
    for member in ("vit_tiny_patch16_224", "mb_matmul_m197_k192_n576_f16"):
        assert levels.optimization(member, "O2").quantization is None


def test_the_compiler_type_is_the_headline_one() -> None:
    assert levels.compiler_type("mobilenet_v3_small") == "DRIVER"
    assert levels.compiler_type("efficientnet_b0") == "DRIVER"
    assert levels.compiler_type("resnet18") == "PLUGIN"
    assert levels.compiler_type("vit_tiny_patch16_224") == "PLUGIN"


def test_the_policy_reaches_the_pass_option(tmp_path: Path) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({"members": {"resnet18": {"keep_float": ["a", "b"]}}}),
        encoding="utf-8",
    )
    o2 = levels.optimization("resnet18", "O2", policy=policy)
    assert o2.quantization is not None
    assert o2.quantization.keep_float == ("a", "b")
    assert "keep-float=a,b" in o2.quantization.option()
    assert levels.precision("resnet18", o2, "") == "int8-mse-symmetric-mp"
    plain = levels.optimization("resnet18", "O2", ["mixed_precision"], policy)
    assert plain.quantization is not None and plain.quantization.keep_float == ()
    assert levels.precision("resnet18", plain, "") == "int8-mse-symmetric"
    assert levels.keep_float("lenet", policy) == ()
    assert levels.keep_float("resnet18", tmp_path / "absent.json") == ()


def test_a_name_that_cannot_be_passed_is_refused(tmp_path: Path) -> None:
    calibration = tmp_path / "c.json"
    calibration.write_text("{}", encoding="utf-8")
    with pytest.raises(CompileError, match="keep-float"):
        Quantization(calibration, "minmax-symmetric", True, ("a,b",)).option()


def test_the_precision_of_an_unquantized_member() -> None:
    o2 = Optimization("O2", None, fold_hard_sigmoid=True)
    assert levels.precision("x", o2, "npu.conv2d") == "fp16"
    assert levels.precision("x", o2, "npu.quantize") == "int8-qdq"


def test_the_staged_route_is_the_one_shot_pipeline(tools: None, tmp_path: Path) -> None:
    """``optimize`` then ``lower(level='O2')`` must produce what
    ``npu-opt --npu-o2`` produces in one run, so that the module the
    reference interpreter checks is the one the device runs."""
    npu_text, statistics = tiny_statistics(tmp_path)
    q = Quantization(statistics, "minmax-asymmetric")
    staged = lower(
        optimize(npu_text, Optimization("O2", q, fold_hard_sigmoid=True)), level="O2"
    )
    path = statistics.resolve().as_posix()
    one_shot = subprocess.run(
        [
            str(find_tool("npu-opt")),
            "-",
            f"--npu-o2=calibration={path} config=minmax-asymmetric",
            "--mlir-print-debuginfo",
        ],
        input=npu_text.encode("utf-8"),
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    assert staged == one_shot.replace("\r\n", "\n")
    assert "ovir.FakeQuantize" in staged


def test_the_staged_route_goes_red_without_the_hygiene(
    tools: None, tmp_path: Path
) -> None:
    """The equality above can fail: -O0's lowering of the same module is
    not the -O2 pipeline's output once the hygiene has anything to do."""
    npu_text, statistics = tiny_statistics(tmp_path)
    q = Quantization(statistics, "minmax-asymmetric")
    quantized = optimize(npu_text, Optimization("O2", q, fold_hard_sigmoid=True))
    assert lower(quantized, level="O0") != lower(quantized, level="O2")
