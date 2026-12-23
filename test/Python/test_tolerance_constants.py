# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The measured constants of the FP16 tolerance model (ADR 0037).

Everywhere (CI included): each NPU constant in `tolerances.py` is the one
the committed measurement derives by ADR 0029's rule (the maximum, doubled,
rounded up to a power of two), the measurement is within it, and the model's
structural choices (the contraction accumulator, the quantizer's grid) are
what the committed studies found. With the NPU (`npu` marker): the kernels
are measured again and must still be within the constants.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import Any

import pytest
from conftest import REPO, find_tool
from npu_frontend import tolerances

KERNELS = REPO / "experiments" / "p4" / "kernel_error.json"
ACCUMULATION = REPO / "experiments" / "p4" / "accumulation.json"


def derived(measured: float) -> float:
    return 2.0 ** math.ceil(math.log2(2.0 * measured))


@pytest.fixture(scope="module")
def kernels() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(KERNELS.read_text(encoding="utf-8"))
    return data


def test_the_elementary_constant_is_derived_from_the_measurement(
    kernels: dict[str, Any],
) -> None:
    measured = kernels["elementary"]["max_units"]
    assert measured <= tolerances.NPU_ELEMENTARY_ERROR
    assert tolerances.NPU_ELEMENTARY_ERROR == derived(measured)


def test_the_softmax_constants_are_derived_from_the_measurement(
    kernels: dict[str, Any],
) -> None:
    measured = kernels["softmax"]["max_units_normal"]
    assert measured <= tolerances.NPU_SOFTMAX_ERROR
    assert tolerances.NPU_SOFTMAX_ERROR == derived(measured)
    # The floor: every weight below f16's normal range is within it, and it
    # is f16's smallest normal number (a flush to zero), not gradual underflow.
    assert (
        kernels["softmax"]["max_abs_error_below_normal"] <= tolerances.NPU_SOFTMAX_FLOOR
    )
    assert tolerances.NPU_SOFTMAX_FLOOR == 2.0**-14
    assert (
        kernels["softmax"]["max_abs_error_below_normal"] > tolerances.UNDERFLOW["f16"]
    )


def test_the_entry_flush_is_the_measured_one(kernels: dict[str, Any]) -> None:
    """The NPU's f32 to f16 entry conversion flushes f16 subnormals (every
    one of them, losing up to 2^-14); given as f16 none is flushed, and
    products in the subnormal range round with gradual underflow."""
    underflow = kernels["underflow"]
    assert tolerances.NPU_ENTRY_FLUSH == 2.0**-14
    assert (
        underflow["f32"]["subnormal_inputs_flushed"]
        == underflow["f32"]["subnormal_inputs"]
    )
    assert underflow["f32"]["max_abs_input_lost"] <= tolerances.NPU_ENTRY_FLUSH
    assert underflow["f16"]["subnormal_inputs_flushed"] == 0
    for element in ("f32", "f16"):
        assert underflow[element]["subnormal_products_flushed"] == 0
        assert (
            underflow[element]["max_abs_product_error"] <= tolerances.UNDERFLOW["f16"]
        )
    assert tolerances.NPU_O0.entry_flush == tolerances.NPU_ENTRY_FLUSH


def test_the_layer_norm_is_within_the_model(kernels: dict[str, Any]) -> None:
    assert kernels["layer_norm"]["vs_npu_tolerance"]["passed"]


def test_the_quantizer_grid_is_the_f16_limit_grid(kernels: dict[str, Any]) -> None:
    """refexec's discrete bound quantizes on the f16 limit grid; the NPU's
    levels inside the range were exactly that grid's, apart from position
    ties, which the bound covers by allowing either tie rule."""
    for case in kernels["fake_quantize"].values():
        for channel in case["channels"]:
            assert channel["measured_differs_from_f16_grid_inside_except_ties"] == 0


def test_the_accumulator_is_the_measured_one() -> None:
    result = json.loads(ACCUMULATION.read_text(encoding="utf-8"))
    assert result["f16_accumulation_refuted_for_every_contraction"]
    assert tolerances.CONTRACTION_ACCUMULATOR == "f32"


def test_the_measurements_come_from_a_clean_tree(kernels: dict[str, Any]) -> None:
    assert not kernels["git_dirty"]
    assert kernels["within_constants"]
    assert all(kernels["bitwise"].values())


@pytest.mark.npu
def test_the_npu_kernels_are_still_within_the_constants() -> None:
    for tool in ("npu-opt", "npu-translate", "npu-run"):
        find_tool(tool)
    completed = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "npu_kernel_error.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
