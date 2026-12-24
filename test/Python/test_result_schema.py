# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The result schema (npu_bench.results), its statistics and its manifest.

Every committed result file under ``experiments/`` is validated, and every
rule of the validator is shown refusing a file that breaks it. Needs no
device and no built tool, so it runs in every CI job.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from npu_bench import environment, results, stats

REPO = Path(__file__).resolve().parents[2]


def a_summary(values: list[float]) -> dict[str, Any]:
    return stats.summary(values)


def a_latency_result() -> dict[str, Any]:
    """A small, valid latency cell, built the way the harness builds one."""
    host = [120.0, 121.5, 119.0, 125.0, 122.0]
    device = [60.0, 61.0, 60.5, 62.0, 60.2]
    state = {
        "power_source": {"source": "ac", "battery_percent": 80, "api": "test"},
        "power_mode": {"scheme": "Balanced"},
        "vendor_profile": None,
        "vendor_profile_null_reason": "not an ASUS machine",
        "cpu_load": {"busy_fraction": 0.05},
        "thermal": None,
        "thermal_null_reason": "not read in the test",
    }
    npu = {
        "driver_version": 1004841,
        "compiler_type": "PLUGIN",
        "compiler_version": 524293,
        "openvino_version": "2026.5.1",
        "device_architecture": "5010",
        "full_device_name": "Intel(R) AI Boost",
    }
    manifest = results.manifest(
        npu=npu,
        state=state,
        tools={"npu-run": {"name": "npu-run.exe", "sha256": "0" * 64}},
        blob={"file": "m.blob", "sha256": "1" * 64, "bytes": 10},
        pins={"compiler_type": "PLUGIN"},
        session="s1",
        run_order_position=0,
        cooldown_s=2.0,
    )
    return {
        "schema": results.SCHEMA,
        "schema_version": results.SCHEMA_VERSION,
        "kind": "latency",
        "cell": results.cell("m", "synthetic", "fp16", "latency"),
        "content_hash": "2" * 64,
        "manifest": manifest,
        "metrics": {
            "warmup": 2,
            "warmup_ms": 0,
            "warmup_done": {"runs": 2, "elapsed_ms": 0.2},
            "runs": 5,
            "device_us": a_summary(device),
            "host_us": a_summary(host),
            "host_overhead_us": a_summary(
                [h - d for h, d in zip(host, device, strict=True)]
            ),
            "samples_device_ns": [v * 1e3 for v in device],
            "samples_host_ns": [v * 1e3 for v in host],
            "device_time_source": "global timestamps",
            "host_latency_what": "submit to wait",
            "output_sha256": ["3" * 64],
            **results.null("profile"),
        },
        "energy": results.energy_block(),
        "prediction_id": None,
        "prediction_sha": None,
    }


# =============================================================================
# The committed files.
# =============================================================================


def test_every_committed_result_validates() -> None:
    paths = results.committed_results(REPO)
    for path in paths:
        results.load_result(path)


def test_the_committed_results_come_from_clean_commits() -> None:
    # Evidence comes from committed, clean code: a result measured on a
    # dirty tree cannot be reproduced from any commit.
    for path in results.committed_results(REPO):
        document = results.load_result(path)
        manifests = (
            [s["manifest"] for s in document["metrics"]["sessions"]]
            if document["kind"] == "variance"
            else [document["manifest"]]
        )
        for manifest in manifests:
            assert manifest["git_dirty"] is False, f"{path.name} was measured dirty"
            assert manifest["git_sha"], path.name


def test_the_harness_writes_what_validates() -> None:
    results.validate_result(a_latency_result())


# =============================================================================
# Every rule, refusing.
# =============================================================================


def refuses(result: dict[str, Any], words: str) -> None:
    with pytest.raises(results.ResultSchemaError, match=words):
        results.validate_result(result)


def test_an_unknown_schema_version_is_refused() -> None:
    result = a_latency_result()
    result["schema_version"] = 99
    refuses(result, "refuses to guess")


def test_a_missing_key_is_refused() -> None:
    result = a_latency_result()
    del result["energy"]
    refuses(result, "missing")
    result = a_latency_result()
    del result["manifest"]["power_mode"]
    refuses(result, "manifest is missing")
    result = a_latency_result()
    del result["metrics"]["samples_host_ns"]
    refuses(result, "metrics is missing")


def test_a_null_without_a_reason_is_refused() -> None:
    result = a_latency_result()
    del result["manifest"]["thermal_at_start_null_reason"]
    refuses(result, "carries no thermal_at_start_null_reason")


def test_a_value_with_a_reason_is_refused() -> None:
    result = a_latency_result()
    result["manifest"]["power_mode_null_reason"] = "left over"
    refuses(result, "both present and absent")


def test_a_reason_for_an_absent_field_is_refused() -> None:
    result = a_latency_result()
    result["metrics"]["ghost_null_reason"] = "nothing"
    refuses(result, "absent")


def test_a_performance_cell_off_ac_power_is_refused() -> None:
    result = a_latency_result()
    result["manifest"]["power_source"]["source"] = "battery"
    refuses(result, "requires AC")


def test_a_recorded_condition_validates_and_an_unknown_one_is_refused() -> None:
    result = a_latency_result()
    result["manifest"]["condition"] = {"label": "warm", "detail": "after a build"}
    results.validate_result(result)
    result["manifest"]["condition"] = {"label": "tepid", "detail": ""}
    refuses(result, "manifest.condition")
    result["manifest"]["condition"] = {"label": "cold"}
    refuses(result, "manifest.condition")


def test_a_summary_out_of_order_is_refused() -> None:
    result = a_latency_result()
    result["metrics"]["device_us"]["median"] = 1e9
    refuses(result, "out of order")


def test_samples_that_disagree_with_the_run_count_are_refused() -> None:
    result = a_latency_result()
    result["metrics"]["samples_host_ns"].append(1.0)
    refuses(result, "differs")


def test_a_half_named_prediction_is_refused() -> None:
    result = a_latency_result()
    result["prediction_id"] = "p5-session-spread"
    refuses(result, "set together")


def test_an_unknown_kind_is_refused() -> None:
    result = a_latency_result()
    result["kind"] = "energy"
    refuses(result, "kind")


def test_a_null_reason_must_be_written_once() -> None:
    with pytest.raises(results.ResultSchemaError, match="no recorded reason"):
        results.null("an_unexplained_field")


# =============================================================================
# Writing, reading, and never reading a null as a zero.
# =============================================================================


def test_write_then_load_round_trips(tmp_path: Path) -> None:
    result = a_latency_result()
    path = results.write_result(result, tmp_path)
    assert path.name == "m-O0-fp16-latency.json"
    assert not list(tmp_path.glob("*.tmp"))
    assert results.load_result(path) == json.loads(json.dumps(result))


def test_write_refuses_an_invalid_result(tmp_path: Path) -> None:
    result = a_latency_result()
    del result["cell"]
    with pytest.raises(results.ResultSchemaError):
        results.write_result(result, tmp_path)
    assert not list(tmp_path.iterdir())


def test_values_of_refuses_a_null() -> None:
    good = a_latency_result()
    bad = copy.deepcopy(good)
    bad["metrics"].update(results.null("device_us"))
    assert results.values_of([good], "metrics.runs") == [5.0]
    with pytest.raises(results.ResultSchemaError, match="cannot go into an aggregate"):
        results.values_of([good, bad], "metrics.device_us.median")
    assert results.values_of([good], "metrics.device_us.median") == [60.5]


def test_a_path_not_in_the_file_raises() -> None:
    with pytest.raises(results.ResultSchemaError, match="not a field"):
        results.field_at(a_latency_result(), "metrics.device_ms")


def test_dumps_is_json_with_inline_lists() -> None:
    value = {"b": [1, 2.5, None, "x"], "a": {"c": [{"d": 1}], "e": {}}}
    text = results.dumps(value)
    assert json.loads(text) == value
    assert '[1, 2.5, null, "x"]' in text


# =============================================================================
# The content hash and the git state.
# =============================================================================


def test_the_content_hash_follows_the_sources(tmp_path: Path) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "a.cpp").write_bytes(b"int a;\n")
    first = results.content_hash(tmp_path)
    assert results.content_hash(tmp_path) == first
    (tmp_path / "lib" / "a.cpp").write_bytes(b"int a;\r\n")
    assert results.content_hash(tmp_path) == first, "CRLF must hash as LF"
    (tmp_path / "lib" / "a.cpp").write_bytes(b"int b;\n")
    assert results.content_hash(tmp_path) != first
    (tmp_path / "lib" / "notes.md").write_bytes(b"not a source")
    second = results.content_hash(tmp_path)
    (tmp_path / "lib" / "notes.md").write_bytes(b"still not a source")
    assert results.content_hash(tmp_path) == second


# =============================================================================
# The statistics.
# =============================================================================


def test_summary_is_numpys_linear_percentiles() -> None:
    data = [5.0, 1.0, 3.0, 2.0, 4.0, 100.0]
    s = stats.summary(data)
    assert s["n"] == 6
    assert s["median"] == float(np.median(data))
    assert s["p25"] == float(np.percentile(data, 25))
    assert s["iqr"] == pytest.approx(s["p75"] - s["p25"])
    assert s["ci95_low"] <= s["median"] <= s["ci95_high"]
    assert stats.summary(data) == s, "the bootstrap is seeded"
    assert stats.summary([1000.0, 2000.0], scale=1e-3)["median"] == 1.5


def test_the_bootstrap_interval_narrows_with_more_runs() -> None:
    rng = np.random.default_rng(1)
    small = rng.normal(100, 5, 20)
    large = rng.normal(100, 5, 2000)
    s, big = stats.summary(small), stats.summary(large)
    assert big["ci95_high"] - big["ci95_low"] < s["ci95_high"] - s["ci95_low"]


def test_bimodality_finds_two_modes_and_not_one() -> None:
    rng = np.random.default_rng(2)
    two = np.concatenate([rng.normal(6, 0.3, 80), rng.normal(30, 2, 20)])
    verdict = stats.bimodality(two)
    assert verdict["bimodal"]
    assert verdict["low_median"] == pytest.approx(6, abs=0.5)
    assert verdict["high_median"] == pytest.approx(30, abs=2)
    assert verdict["high_share"] == pytest.approx(0.2)
    assert not stats.bimodality(rng.normal(6, 0.3, 100))["bimodal"]
    outliers = np.concatenate([rng.normal(6, 0.3, 99), [40.0]])
    assert stats.bimodality(outliers)["verdict"] == "unimodal with outliers"
    assert stats.bimodality([1.0, 2.0])["verdict"] == "too few samples"


# =============================================================================
# The environment readers.
# =============================================================================


def test_off_windows_every_reader_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(environment, "ON_WINDOWS", False)
    state = environment.snapshot(cpu_interval_s=0.0)
    for name in ("power_source", "power_mode", "vendor_profile", "cpu_load", "thermal"):
        assert state[name] is None
        assert state[f"{name}_null_reason"] == environment.NOT_WINDOWS
    assert not environment.on_ac(state)


@pytest.mark.skipif(not environment.ON_WINDOWS, reason="the readers are Windows APIs")
def test_on_windows_the_readers_answer() -> None:
    state = environment.snapshot(cpu_interval_s=0.1)
    source = state["power_source"]
    assert source is None or source["source"] in ("ac", "battery", "unknown")
    load = state["cpu_load"]
    assert load is not None and 0.0 <= load["busy_fraction"] <= 1.0
    mode = state["power_mode"]
    assert mode is not None and len(mode["scheme_guid"]) == 36
