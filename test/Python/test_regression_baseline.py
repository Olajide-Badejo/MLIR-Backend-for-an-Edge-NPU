# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The regression baseline: exact correctness per blob, timing in bands.

The band arithmetic and the comparison rules run everywhere, CI included,
and each is shown failing: a band violation, a changed output hash, a
changed blob for an unchanged input. The committed baseline must be what
the committed second variance study gives (``regression_baseline.py
verify``).
The check against the device is local (``-m npu``).
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import find_tool
from npu_bench import bands

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "regression_baseline.py"
BASELINE = REPO / "experiments" / "baseline" / "baseline.json"


def an_entry() -> dict[str, Any]:
    return {
        "cell": "m-O0-fp16-latency",
        "model_sha256": "a" * 64,
        "xml_sha256": "b" * 64,
        "bin_sha256": "c" * 64,
        "blob_sha256": "d" * 64,
        "inputs": {"input": "e" * 64},
        "output_sha256": ["f" * 64],
        "toolchain": {
            "driver_version": 1004841,
            "compiler_type": "PLUGIN",
            "compiler_version": 524293,
            "openvino_version": "2026.5.1",
            "device_architecture": "5010",
        },
        "runs": 200,
        "warmup": 20,
        "warmup_ms": 2000,
        "bands": {
            "device_us": bands.derive_band(
                [100.0, 101.0, 99.0, 100.5, 100.2, 99.8], "device_us"
            ),
            "host_us": bands.derive_band(
                [200.0, 230.0, 210.0, 190.0, 205.0, 220.0], "host_us"
            ),
        },
    }


def observed_like(entry: dict[str, Any]) -> dict[str, Any]:
    observed = copy.deepcopy(entry)
    observed["device_us"] = entry["bands"]["device_us"]["centre"]
    observed["host_us"] = entry["bands"]["host_us"]["centre"]
    return observed


def kinds(findings: list[bands.Finding]) -> list[str]:
    return [f.kind for f in findings]


# =============================================================================
# The band arithmetic.
# =============================================================================


def test_a_band_is_twice_the_largest_session_deviation() -> None:
    band = bands.derive_band([200.0, 230.0, 210.0, 190.0, 205.0, 220.0], "host_us")
    assert band["centre"] == 207.5
    assert band["max_session_deviation"] == 22.5
    assert band["half_width"] == 45.0
    assert band["set_by"] == "widened_deviation"
    assert (band["low"], band["high"]) == (162.5, 252.5)


def test_a_steady_member_gets_the_floors() -> None:
    relative = bands.derive_band([1000.0, 1000.1, 999.9], "device_us")
    assert relative["set_by"] == "relative_floor"
    assert relative["half_width"] == pytest.approx(bands.RELATIVE_FLOOR * 1000.0)
    absolute = bands.derive_band([10.0, 10.0, 10.0], "device_us")
    assert absolute["set_by"] == "absolute_floor"
    assert absolute["half_width"] == bands.ABSOLUTE_FLOOR_US["device_us"]


def test_every_session_median_is_inside_its_own_band() -> None:
    medians = [100.0, 101.0, 99.0, 100.5, 100.2, 140.0]
    band = bands.derive_band(medians, "device_us")
    assert all(bands.in_band(band, m) for m in medians)


def test_a_band_needs_two_sessions_and_a_known_metric() -> None:
    with pytest.raises(ValueError):
        bands.derive_band([1.0], "device_us")
    with pytest.raises(ValueError):
        bands.derive_band([1.0, 2.0], "energy")


# =============================================================================
# The comparison, passing and failing.
# =============================================================================


def test_an_unchanged_member_passes() -> None:
    entry = an_entry()
    assert kinds(bands.compare("m", entry, observed_like(entry))) == ["pass"]


def test_a_band_violation_fails_in_either_direction() -> None:
    entry = an_entry()
    for value in (
        entry["bands"]["device_us"]["high"] + 0.01,
        entry["bands"]["device_us"]["low"] - 0.01,
    ):
        observed = observed_like(entry)
        observed["device_us"] = value
        findings = bands.compare("m", entry, observed)
        assert kinds(findings) == ["regression"]
        assert "device_us" in findings[0].what


def test_a_lower_limit_below_zero_prints_as_slowdown_only() -> None:
    band = bands.derive_band([10.0, 30.0, 12.0, 11.0], "host_us")
    assert band["low"] < 0
    assert bands.describe(band) == f"[0 (slowdown only), {band['high']:.2f}]"
    assert bands.describe({"low": 1.0, "high": 2.0}) == "[1.00, 2.00]"
    assert bands.in_band(band, 0.0)


def test_a_changed_output_hash_fails() -> None:
    entry = an_entry()
    observed = observed_like(entry)
    observed["output_sha256"] = ["0" * 64]
    findings = bands.compare("m", entry, observed)
    assert kinds(findings) == ["regression"]
    assert "unchanged blob" in findings[0].what


def test_a_changed_blob_for_an_unchanged_input_fails() -> None:
    entry = an_entry()
    observed = observed_like(entry)
    observed["blob_sha256"] = "0" * 64
    assert kinds(bands.compare("m", entry, observed)) == ["regression"]


def test_a_changed_input_or_toolchain_asks_for_a_rebaseline() -> None:
    entry = an_entry()
    observed = observed_like(entry)
    observed["xml_sha256"] = "0" * 64
    observed["blob_sha256"] = "1" * 64
    observed["device_us"] *= 3
    assert kinds(bands.compare("m", entry, observed)) == ["rebaseline"]
    observed = observed_like(entry)
    observed["toolchain"]["driver_version"] = 1009999
    findings = bands.compare("m", entry, observed)
    assert kinds(findings) == ["rebaseline"]
    assert "BREAKING_CHANGES" in findings[0].what


def slow(entry: dict[str, Any], metric: str) -> dict[str, Any]:
    observed = observed_like(entry)
    observed[metric] = entry["bands"][metric]["high"] * 1.5
    return observed


def test_a_timing_regression_that_repeats_stands() -> None:
    entry = an_entry()
    first = bands.compare("m", entry, slow(entry, "device_us"))
    assert bands.needs_confirming(first)
    second = bands.compare("m", entry, slow(entry, "device_us"))
    assert kinds(bands.confirm(first, second)) == ["regression"]


def test_a_timing_regression_that_does_not_repeat_is_cleared() -> None:
    entry = an_entry()
    first = bands.compare("m", entry, slow(entry, "device_us"))
    # The second session is slow on the other metric only: not a repeat.
    second = bands.compare("m", entry, slow(entry, "host_us"))
    confirmed = bands.confirm(first, second)
    assert kinds(confirmed) == ["pass"]
    assert "not in the confirming session" in confirmed[0].what


def test_a_correctness_regression_is_never_left_to_a_second_session() -> None:
    entry = an_entry()
    observed = slow(entry, "device_us")
    observed["output_sha256"] = ["0" * 64]
    assert not bands.needs_confirming(bands.compare("m", entry, observed))


# =============================================================================
# The committed baseline.
# =============================================================================


def committed() -> dict[str, Any]:
    if not BASELINE.is_file():
        pytest.fail(f"{BASELINE} is not committed")
    document: dict[str, Any] = json.loads(BASELINE.read_text(encoding="utf-8"))
    return document


def test_the_baseline_covers_the_suite() -> None:
    suite = json.loads((REPO / "models" / "suite.json").read_text(encoding="utf-8"))
    names = {
        n for group in ("trained", "synthetic", "microbenchmarks") for n in suite[group]
    }
    assert set(committed()["members"]) == names


def test_the_baseline_is_what_the_variance_study_gives() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "verify"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_verify_goes_red_on_an_edited_baseline(tmp_path: Path) -> None:
    document = committed()
    name = next(iter(document["members"]))
    document["members"][name]["bands"]["device_us"]["high"] += 1.0
    edited = tmp_path / "baseline.json"
    edited.write_text(json.dumps(document), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "verify", "--baseline", str(edited)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 1


# =============================================================================
# On the device.
# =============================================================================

DEVICE_MEMBER = "lenet"


def run_check(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(SCRIPT), "check", "--work", str(tmp_path),
            "--members", DEVICE_MEMBER, *extra,
        ],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )  # fmt: skip


@pytest.mark.npu
def test_the_device_check_passes_and_goes_red(tmp_path: Path) -> None:
    for tool in ("npu-run", "npu-opt", "npu-translate"):
        find_tool(tool)
    if not (REPO / ".suite-cache" / "onnx").is_dir():
        pytest.skip("the suite cache is not fetched (scripts/fetch_suite.py)")
    passed = run_check(tmp_path / "pass")
    assert passed.returncode == 0, passed.stdout + passed.stderr
    for fault in ("hash", "slow"):
        red = run_check(tmp_path / fault, "--inject", fault)
        assert red.returncode == 1, f"--inject {fault}: {red.stdout}{red.stderr}"
        assert "regression" in red.stdout
