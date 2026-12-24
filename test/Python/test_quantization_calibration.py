# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The calibration methods against hand computed cases, and the statistics
file's determinism (ADR 0048).

Every expected number below is worked out in the comment beside it from the
definitions in `npu_quant.methods`, not read back from the code.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import pytest
from conftest import REPO, find_tool
from npu_quant import calibration, methods
from onnx import TensorProto, helper, numpy_helper


def hist(lo: float, hi: float, counts: list[int]) -> methods.Histogram:
    return methods.Histogram(lo, hi, np.asarray(counts, dtype=np.int64))


# =============================================================================
# Histograms and quantiles.
# =============================================================================


def test_histogram_bins() -> None:
    # Over [0, 1] in 4 bins of 0.25: 0 -> bin 0, 0.5 -> bin 2, 1.0 -> bin 4,
    # which is the top edge and so the last bin, 3.
    counts = methods.histogram(np.array([0.0, 0.5, 1.0]), 0.0, 1.0, bins=4)
    assert counts.tolist() == [1, 0, 1, 1]


def test_histogram_refuses_values_outside_its_range() -> None:
    with pytest.raises(methods.CalibrationError, match="outside"):
        methods.histogram(np.array([2.0]), 0.0, 1.0, bins=4)


def test_quantile_interpolates_inside_a_bin() -> None:
    h = hist(0.0, 4.0, [1, 1, 1, 1])
    # Half the mass (2 of 4) is reached at the top of bin 1: 2.0.
    assert methods.quantile(h, 0.5) == 2.0
    # A quarter of the way into bin 2 (mass 2.25 of 4): 2.25.
    assert methods.quantile(h, 2.25 / 4) == 2.25
    assert methods.quantile(h, 1.0) == 4.0


# =============================================================================
# Parameters from a range.
# =============================================================================


def test_symmetric_unsigned_parameters() -> None:
    # Never negative, symmetric: ui8, zero point 0, scale a / 255 = 0.01.
    p = methods.parameters(0.0, 2.55, symmetric=True, nonnegative=True)
    assert (p.storage, p.zero_point) == ("ui8", 0)
    assert p.scale == float(np.float32(0.01))


def test_symmetric_signed_parameters() -> None:
    # Signed, symmetric: i8, zero point 0, scale max(|lo|, |hi|) / 127.
    p = methods.parameters(-1.27, 0.5, symmetric=True, nonnegative=False)
    assert (p.storage, p.zero_point) == ("i8", 0)
    assert p.scale == float(np.float32(0.01))


def test_asymmetric_parameters() -> None:
    # [-1, 1.55]: scale 2.55 / 255 = 0.01, zero point round(1 / 0.01) = 100.
    p = methods.parameters(-1.0, 1.55, symmetric=False, nonnegative=False)
    assert (p.storage, p.zero_point) == ("ui8", 100)
    assert math.isclose(p.scale, 0.01, rel_tol=1e-6)


def test_an_asymmetric_range_is_widened_to_contain_zero() -> None:
    # [0.5, 2.55] becomes [0, 2.55]: zero point 0.
    p = methods.parameters(0.5, 2.55, symmetric=False, nonnegative=True)
    assert p.zero_point == 0 and p.lo == 0.0


def test_a_tiny_range_is_widened_to_the_floor() -> None:
    p = methods.parameters(0.0, 1e-9, symmetric=False, nonnegative=True)
    assert math.isclose(p.hi - p.lo, methods.MIN_RANGE)
    s = methods.parameters(0.0, 1e-9, symmetric=True, nonnegative=True)
    assert math.isclose(s.scale, methods.MIN_RANGE / 255, rel_tol=1e-6)


# =============================================================================
# MSE.
# =============================================================================


def test_mse_symmetric_hand_case() -> None:
    # |x| over [0, 4], 4 bins, centres 0.5, 1.5, 2.5, 3.5, counts 100, 0, 0, 1.
    # With 2 levels the step is a, so E(a) = clip + a^2 / 12 * inside:
    #   a=1: (3.5-1)^2 + 100/12          = 6.25 + 8.333 = 14.58
    #   a=2: (3.5-2)^2 + 4*100/12        = 2.25 + 33.33 = 35.58
    #   a=3: (3.5-3)^2 + 9*100/12        = 0.25 + 75.00 = 75.25
    #   a=4: 0         + 16*101/12                      = 134.67
    h = hist(0.0, 4.0, [100, 0, 0, 1])
    assert methods.mse_symmetric(h, levels=2, steps=4) == 1.0
    errors = methods._expected_error(
        h, np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0]), levels=2
    )
    assert np.allclose(
        errors, [6.25 + 100 / 12, 2.25 + 400 / 12, 0.25 + 900 / 12, 16 * 101 / 12]
    )


def test_mse_with_fine_levels_keeps_the_outlier() -> None:
    # With 256 levels rounding costs almost nothing, so clipping the outlier
    # at 3.5 is the larger error and the full range wins.
    h = hist(0.0, 4.0, [100, 0, 0, 1])
    assert methods.mse_symmetric(h, levels=256, steps=4) == 4.0


def test_mse_asymmetric_hand_case() -> None:
    # Signed over [-2, 2], centres -1.5, -0.5, 0.5, 1.5, counts 1, 50, 50, 1;
    # 2 levels (step hi - lo), grid lo in {-2, -1, 0}, hi in {1, 2}:
    #   [-1, 1]: clip 2 * 0.5^2 = 0.5,  rounding 4/12 * 100 = 33.33 -> 33.83
    #   [-2, 1]: clip 0.25,             rounding 9/12 * 101 = 75.75 -> 76.0
    #   [-2, 2]: clip 0,                rounding 16/12 * 102        -> 136
    #   [0, 1]:  clip 1.5^2 + 50*0.5^2 + 0.25 = 15.0, rounding 51/12 -> 19.25
    # so [0, 1] wins.
    h = hist(-2.0, 2.0, [1, 50, 50, 1])
    assert methods.mse_asymmetric(h, levels=2, steps=2) == (0.0, 1.0)


# =============================================================================
# Entropy.
# =============================================================================


def test_kl_of_a_window_that_needs_no_merging_is_zero() -> None:
    assert methods._kl(np.array([1, 1, 1, 1]), 0.0, 0.0, 2) == 0.0
    # [2, 0 | 1, 1]: chunk one spreads 2 over its one nonempty bin, so Q = P.
    assert methods._kl(np.array([2, 0, 1, 1]), 0.0, 0.0, 2) == 0.0


def test_kl_hand_case() -> None:
    # One level over [3, 1]: Q spreads 4 over 2 bins, Q = [0.5, 0.5],
    # P = [0.75, 0.25]: KL = 0.75 ln 1.5 + 0.25 ln 0.5 = 0.130812.
    value = methods._kl(np.array([3, 1]), 0.0, 0.0, 1)
    assert math.isclose(value, 0.75 * math.log(1.5) + 0.25 * math.log(0.5))


def test_kl_counts_the_clipped_mass_in_the_end_bins() -> None:
    # [1, 1] with 2 clipped on the right: P = [1, 3] / 4; one level spreads
    # the window's own mass, Q = [0.5, 0.5]:
    # KL = 0.25 ln 0.5 + 0.75 ln 1.5.
    value = methods._kl(np.array([1, 1]), 0.0, 2.0, 1)
    assert math.isclose(value, 0.25 * math.log(0.5) + 0.75 * math.log(1.5))


def test_entropy_symmetric_stops_where_the_mass_ends() -> None:
    # 8 bins of width 0.5 over [0, 4], 4 levels; all the mass in the first 4
    # bins: the window of 4 bins has one bin per level, Q = P, KL = 0, and it
    # is the first candidate, so a = 4 * 0.5 = 2.
    h = hist(0.0, 4.0, [5, 3, 2, 1, 0, 0, 0, 0])
    assert methods.entropy_symmetric(h, levels=4) == 2.0


def test_entropy_asymmetric_finds_the_occupied_window() -> None:
    # 16 bins of 0.5 over [-4, 4], the bin holding 0 is bin 8; mass only in
    # bins 6 to 9, i.e. [-1, 1); 4 levels, 4 steps: starts {0, 2, 4, 6, 8},
    # stops {9, 10, 12, 14, 16}. Every window holding bins 6 to 9 with its
    # chunks lined up has KL 0 (empty edge bins change nothing); the
    # narrowest of them is [6, 10), so the range is [-1, 1].
    counts = [0] * 16
    counts[6:10] = [2, 5, 5, 2]
    h = hist(-4.0, 4.0, counts)
    assert methods.entropy_asymmetric(h, levels=4, steps=4) == (-1.0, 1.0)


# =============================================================================
# Methods on statistics.
# =============================================================================


def stats_of(values: np.ndarray) -> methods.Statistics:
    lo, hi = float(values.min()), float(values.max())
    top = max(abs(lo), abs(hi))
    return methods.Statistics(
        lo,
        hi,
        methods.Histogram(lo, hi, methods.histogram(values, lo, hi)),
        methods.Histogram(0.0, top, methods.histogram(np.abs(values), 0.0, top)),
    )


def test_minmax_is_the_observed_range() -> None:
    values = np.array([-1.0, 0.25, 3.0])
    s = stats_of(values)
    assert methods.clipping_range(s, "minmax", symmetric=False) == (-1.0, 3.0)
    assert methods.clipping_range(s, "minmax", symmetric=True) == (-3.0, 3.0)


def test_every_method_clips_a_lone_outlier_but_minmax() -> None:
    rng = np.random.default_rng(0)
    # A million values in [0, 1) and one at 50. Percentile and entropy see
    # the outlier as noise. MSE trades the outlier's clipping error against
    # the rounding error of a wide step and settles between the two: at
    # a = 50 rounding costs (50/255)^2 / 12 * 1e6 = 3204, at a = 25 it costs
    # 801 plus 625 of clipping, so it clips, but not down to 1.
    values = np.concatenate([rng.uniform(0.0, 1.0, 1_000_000), [50.0]])
    s = stats_of(values)
    assert s.nonnegative
    assert methods.clipping_range(s, "percentile", symmetric=True)[1] < 1.01
    # Entropy's narrowest window is `levels` bins: 256 of 50 / 2048, 6.25.
    assert methods.clipping_range(s, "entropy", symmetric=True) == (0.0, 6.25)
    lo, hi = methods.clipping_range(s, "mse", symmetric=True)
    assert lo == 0.0 and 5.0 < hi < 40.0
    assert methods.clipping_range(s, "minmax", symmetric=True) == (0.0, 50.0)


def test_every_configuration_gives_valid_parameters() -> None:
    rng = np.random.default_rng(1)
    s = stats_of(rng.normal(0.3, 1.0, 50_000))
    for config in methods.CONFIGS:
        p = methods.configure(s, config)
        assert p.scale > 0
        low, high = (0, 255) if p.storage == "ui8" else (-128, 127)
        assert low <= p.zero_point <= high


def test_a_constant_tensor_gets_the_floor_range() -> None:
    """A value that is 0 on every calibration input (mobilenet_v3_small has
    one) gets a valid quantizer of width `MIN_RANGE` from every method."""
    s = stats_of(np.zeros(1000))
    for config in methods.CONFIGS:
        p = methods.configure(s, config)
        assert math.isclose(p.hi - p.lo, methods.MIN_RANGE), config
        assert p.zero_point == 0 and p.storage == "ui8", config


def test_an_unknown_configuration_is_refused() -> None:
    s = stats_of(np.array([0.0, 1.0]))
    with pytest.raises(methods.CalibrationError, match="unknown configuration"):
        methods.configure(s, "median-symmetric")


# =============================================================================
# The statistics file.
# =============================================================================


def tiny_model() -> onnx.ModelProto:
    """A convolution, a ReLU and a fully connected layer: three quantizable
    values (the input, the ReLU's output after a flatten, and nothing else)."""
    rng = np.random.default_rng(3)
    w = numpy_helper.from_array(rng.normal(size=(4, 2, 3, 3)).astype(np.float32), "w")
    b = numpy_helper.from_array(rng.normal(size=(4,)).astype(np.float32), "b")
    fc = numpy_helper.from_array(rng.normal(size=(5, 64)).astype(np.float32), "fc")
    nodes = [
        helper.make_node(
            "Conv", ["x", "w", "b"], ["c"], name="conv", pads=[1, 1, 1, 1]
        ),
        helper.make_node("Relu", ["c"], ["r"], name="relu"),
        helper.make_node("Flatten", ["r"], ["f"], name="flatten"),
        helper.make_node("Gemm", ["f", "fc"], ["y"], name="fc", transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5])],
        [w, b, fc],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 11
    return model


def tiny_statistics(tmp: Path) -> tuple[str, Path]:
    from npu_frontend import import_model
    from npu_frontend.mlir_reader import read_function

    imported = import_model(tiny_model())
    function = read_function(imported.generic)
    rng = np.random.default_rng(9)
    feeds = [rng.normal(size=(1, 2, 4, 4)).astype(np.float32) for _ in range(5)]
    stats = calibration.collect(function, lambda: ([x] for x in feeds))
    doc = calibration.document(
        "tiny", function, imported.generic, stats, {"inputs": "seeded normal"}
    )
    path = tmp / "tiny.json"
    calibration.write(path, doc)
    return imported.text, path


def test_the_statistics_file_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, first = tiny_statistics(tmp_path / "a")
    _, second = tiny_statistics(tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    doc = calibration.load(first)
    assert [v["key"] for v in doc["values"]] == ["arg0", "op:4"]
    assert calibration.recompute(doc) == {
        v["key"]: v["parameters"] for v in doc["values"]
    }


def test_a_changed_histogram_changes_the_recomputed_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The committed parameters are checked against their histograms, and
    the check sees a histogram edited by one count."""
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    _, path = tiny_statistics(tmp_path)
    doc = calibration.load(path)
    value = doc["values"][0]
    counts = value["absolute_histogram"]
    top = max(i for i, c in enumerate(counts) if c)
    counts[top] -= 1
    counts[top // 2] += 1
    stated = value["parameters"]["minmax-symmetric"]
    recomputed = calibration.recompute(doc)[value["key"]]
    assert recomputed["minmax-symmetric"] == stated  # minmax reads min and max
    assert any(recomputed[c] != value["parameters"][c] for c in methods.CONFIGS)


def test_the_committed_statistics_files_match_their_histograms() -> None:
    """Every committed statistics file states the parameters its own
    histograms give, so a parameter edited by hand fails here."""
    files = sorted((REPO / "experiments" / "p7" / "calibration").glob("*.json"))
    if not files:
        pytest.skip("no statistics file is committed yet")
    for path in files:
        doc = calibration.load(path)
        stated = {v["key"]: v["parameters"] for v in doc["values"]}
        assert calibration.recompute(doc) == stated, path.name


def test_the_determinism_check_sees_one_changed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The byte comparison above is not vacuous: calibrating on inputs that
    differ in one element gives a different file."""
    from npu_frontend import import_model
    from npu_frontend.mlir_reader import read_function

    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))
    imported = import_model(tiny_model())
    function = read_function(imported.generic)
    rng = np.random.default_rng(9)
    feeds = [rng.normal(size=(1, 2, 4, 4)).astype(np.float32) for _ in range(5)]
    changed = [f.copy() for f in feeds]
    changed[2][0, 1, 2, 3] += 0.5
    texts = []
    for inputs in (feeds, changed):

        def source(i: list[np.ndarray] = inputs) -> Iterator[list[np.ndarray]]:
            return ([x] for x in i)

        stats = calibration.collect(function, source)
        doc = calibration.document("tiny", function, imported.generic, stats, {})
        texts.append(calibration.dumps(doc))
    assert texts[0] != texts[1]
