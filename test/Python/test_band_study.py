# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The band robustness study's conditions and excursions
(scripts/band_study.py, ADR 0041). No device: the conditions run a stand in
command, and the excursions read a baseline and variance results written
here."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    path = REPO / "scripts" / "band_study.py"
    spec = importlib.util.spec_from_file_location("band_study", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = _load()


def test_a_cold_condition_appends_its_label_and_detail(tmp_path: Path) -> None:
    out = tmp_path / "argv.json"
    code = study.main(
        [
            "condition", "cold", "--load-build", str(tmp_path),
            "--cold-idle-min", "0", "--",
            sys.executable, "-c",
            f"import json, sys; json.dump(sys.argv[1:], open({str(out)!r}, 'w'))",
        ]
    )  # fmt: skip
    assert code == 0
    argv = json.loads(out.read_text(encoding="utf-8"))
    assert argv[:2] == ["--condition", "cold"]
    assert argv[2] == "--condition-detail"
    assert "no NPU work" in argv[3]


def test_a_failing_load_stops_before_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(build: Path, load_min: float) -> str:
        raise RuntimeError("the load's rebuild exited 1")

    monkeypatch.setattr(study, "load", broken)
    marker = tmp_path / "ran"
    code = study.main(
        [
            "condition", "warm", "--load-build", str(tmp_path), "--",
            sys.executable, "-c", f"open({str(marker)!r}, 'w')",
        ]
    )  # fmt: skip
    assert code == 1
    assert not marker.exists()


def test_an_unknown_schedule_entry_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        study.main(
            [
                "run", "--load-build", str(tmp_path), "--work", str(tmp_path),
                "--raw", str(tmp_path), "--schedule", "cold,tepid",
            ]
        )  # fmt: skip


def _band(low: float, high: float) -> dict[str, Any]:
    return {"low": low, "high": high}


def _session(label: str, condition: str, device: float, host: float) -> dict[str, Any]:
    return {
        "label": label,
        "manifest": {
            "condition": {"label": condition, "detail": ""},
            "thermal_at_start": {"zones_celsius": {"TZ": 40.0}},
        },
        "device_us": {"median": device},
        "host_us": {"median": host},
    }


def test_excursions_count_every_session_outside_a_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {
        "members": {
            "m": {"bands": {"device_us": _band(9, 11), "host_us": _band(15, 25)}}
        }
    }
    monkeypatch.setattr(study, "baseline_at", lambda rev: (baseline, "0" * 64))
    document = {
        "cell": {"member": "m"},
        "metrics": {
            "sessions": [
                _session("s1", "cold", 10.0, 20.0),
                _session("s2", "warm", 12.0, 20.0),
                _session("s3", "warm", 8.5, 30.0),
            ]
        },
    }
    variance = REPO / "build-test-band-study"
    monkeypatch.setattr(study.results, "load_result", lambda path: document)
    monkeypatch.setattr(
        study.Path, "glob", lambda self, pattern: [tmp_path / "m-variance.json"]
    )
    monkeypatch.setattr(
        study.subprocess,
        "run",
        lambda *a, **k: type("R", (), {"stdout": "abc1234\n", "returncode": 0})(),
    )
    out = tmp_path / "excursions.json"
    assert (
        study.main(
            ["excursions", "--variance", str(variance), "--baseline-rev", "HEAD",
             "--out", str(out)]
        )  # fmt: skip
        == 0
    )
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["pairs"] == 6
    assert written["excursions"] == 3
    assert written["by_condition"] == {"warm": 3}
    assert written["by_direction"] == {"slower": 2, "faster": 1}
    assert written["by_metric"] == {"device_us": 2, "host_us": 1}
    assert written["sessions"]["s1"]["excursions"] == 0
