# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""P8's rules and summaries without a device: the mixed precision rule
(ADR 0057), the ablation verdict (ADR 0060), and the recomputation of every
committed P8 summary from the files it summarizes (law 3)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mixed = _load("mixed_precision")
ablation = _load("ablation")


def _sensitivity(
    alone: dict[str, float | None], consumers: dict[str, list[str]], contractions: int
) -> dict[str, Any]:
    return {
        "quantized_contractions": [f"c{i}" for i in range(contractions)],
        "quantizers": [
            {"name": n, "alone_db": db, "consumers": consumers[n]}
            for n, db in alone.items()
        ],
    }


def test_the_rule_takes_the_worst_quantizers_within_the_budget() -> None:
    document = _sensitivity(
        {"a": 3.0, "b": 12.0, "c": 19.9, "d": 20.0, "e": None},
        {"a": ["c1"], "b": ["c2", "c3"], "c": ["c4"], "d": ["c5"], "e": ["c6"]},
        contractions=30,
    )
    out = mixed.candidates_of(document)
    assert out["budget"] == 3
    assert out["below_threshold"] == ["a", "b", "c"]
    # a (1 contraction) and b (2 more) fill the budget of 3; c does not fit.
    assert out["quantizers_removed"] == ["a", "b"]
    assert out["keep_float"] == ["c1", "c2", "c3"]


def test_the_budget_is_at_least_one_contraction() -> None:
    document = _sensitivity({"a": 1.0}, {"a": ["c0"]}, contractions=4)
    assert mixed.candidates_of(document)["keep_float"] == ["c0"]


def test_a_quantizer_too_big_for_the_budget_is_skipped_not_split() -> None:
    document = _sensitivity(
        {"a": 1.0, "b": 2.0}, {"a": ["c0", "c1"], "b": ["c2"]}, contractions=10
    )
    out = mixed.candidates_of(document)
    assert out["quantizers_removed"] == ["b"]
    assert out["keep_float"] == ["c2"]


def test_no_quantizer_below_the_threshold_means_no_candidate() -> None:
    document = _sensitivity({"a": 25.0}, {"a": ["c0"]}, contractions=10)
    assert mixed.candidates_of(document)["keep_float"] == []


def test_the_acceptance_step_keeps_only_a_gain(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = {
        ("resnet18", "O2"): 380,
        ("resnet18", "O2-no-mixed-precision"): 380,
        ("mobilenet_v3_small", "O2"): 300,
        ("mobilenet_v3_small", "O2-no-mixed-precision"): 100,
    }
    monkeypatch.setattr(mixed, "selection_correct", lambda m, v: counts[(m, v)])
    candidates = {
        "stage": "candidates",
        "members": {
            "resnet18": {"keep_float": ["x"], "status": "candidate"},
            "mobilenet_v3_small": {"keep_float": ["y"], "status": "candidate"},
            "lenet": {"keep_float": [], "status": "candidate"},
        },
    }
    final = mixed.policy_document(candidates)
    assert final["stage"] == "final"
    assert final["members"]["resnet18"]["keep_float"] == []
    assert final["members"]["resnet18"]["status"].startswith("rejected")
    assert final["members"]["mobilenet_v3_small"]["keep_float"] == ["y"]
    assert final["members"]["mobilenet_v3_small"]["status"].startswith("accepted")
    assert final["members"]["lenet"]["status"].startswith("empty")


def test_the_acceptance_step_refuses_without_measurements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mixed, "selection_correct", lambda m, v: None)
    candidates = {"members": {"resnet18": {"keep_float": ["x"]}}}
    with pytest.raises(SystemExit):
        mixed.policy_document(candidates)


def _metric(medians: dict[str, float], half: float) -> dict[str, Any]:
    by_session = {
        s: {
            "metrics": {
                "device_us": {
                    "median": m,
                    "ci95_low": m - half,
                    "ci95_high": m + half,
                    "iqr": half,
                }
            }
        }
        for s, m in medians.items()
    }
    return ablation.metric_entry(by_session, "device_us")


def test_a_gain_needs_separate_envelopes_and_both_sessions() -> None:
    base = _metric({"s1": 100.0, "s2": 101.0}, 1.0)
    faster = _metric({"s1": 80.0, "s2": 81.0}, 1.0)
    assert ablation.compare(faster, base)["verdict"] == "gain"
    assert ablation.compare(base, faster)["verdict"] == "loss"


def test_overlapping_envelopes_are_no_change() -> None:
    base = _metric({"s1": 100.0, "s2": 101.0}, 3.0)
    close = _metric({"s1": 97.0, "s2": 99.0}, 3.0)
    verdict = ablation.compare(close, base)
    assert verdict["envelopes_overlap"]
    assert verdict["verdict"] == "no change beyond the overlap"


def test_sessions_that_disagree_are_no_change() -> None:
    base = _metric({"s1": 100.0, "s2": 100.0}, 0.1)
    mixed_sessions = _metric({"s1": 90.0, "s2": 110.0}, 0.1)
    assert ablation.compare(mixed_sessions, base)["verdict"] == (
        "no change beyond the overlap"
    )


def _recompute(module: ModuleType, path: Path, build: str) -> None:
    if not path.is_file():
        pytest.skip(f"{path.relative_to(REPO)} is not committed yet")
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert getattr(module, build)() == committed


def test_the_mixed_precision_policy_recomputes() -> None:
    path = mixed.POLICY
    if not path.is_file():
        pytest.skip("the policy is not committed yet")
    committed = json.loads(path.read_text(encoding="utf-8"))
    candidates = mixed.candidates_document()
    expected = (
        candidates
        if committed["stage"] == "candidates"
        else mixed.policy_document(candidates)
    )
    assert expected == committed


def test_the_ablation_summary_recomputes() -> None:
    _recompute(ablation, ablation.OUT, "document")


def test_the_levels_summary_recomputes() -> None:
    levels_agreement = _load("levels_agreement")
    _recompute(
        levels_agreement, levels_agreement.OUT / "summary.json", "summary_document"
    )


def test_the_cpu_summary_recomputes() -> None:
    cpu = _load("cpu_partition")
    _recompute(cpu, cpu.OUT / "summary.json", "summary_document")


def test_a_failed_guard_without_the_policy_falls_back_to_the_p7_headline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-0099: the -O2 build without the policy may fail its guard; the
    acceptance step then compares against the P7 headline build."""
    monkeypatch.setattr(mixed, "selection_correct", lambda m, v: 366)
    monkeypatch.setattr(mixed, "guard_passed", lambda m, v: False)
    monkeypatch.setattr(mixed, "p7_headline_correct", lambda m: 93)
    final = mixed.policy_document(
        {"members": {"mobilenet_v3_small": {"keep_float": ["y"]}}}
    )
    entry = final["members"]["mobilenet_v3_small"]
    assert entry["selection_correct"] == {"with": 366, "without": 93}
    assert entry["status"].startswith("accepted")
    assert "P7 headline" in entry["without_is"]
    monkeypatch.setattr(mixed, "guard_passed", lambda m, v: True)
    monkeypatch.setattr(mixed, "selection_correct", lambda m, v: 366)
    final = mixed.policy_document(
        {"members": {"mobilenet_v3_small": {"keep_float": ["y"]}}}
    )
    assert final["members"]["mobilenet_v3_small"]["status"].startswith("rejected")


def test_every_acceptance_run_names_a_passing_guard_of_its_blob() -> None:
    """The selection runs the policy was decided on were guarded: each names
    a passing report of its own blob, kept beside it if it was replaced."""
    checked = 0
    for path in sorted(mixed.SELECTION.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        guard = document["manifest"].get("guard")
        if guard is None:
            continue
        name = Path(guard["report"]).name
        kept = mixed.SELECTION / "guard" / name
        report_path = kept if kept.is_file() else REPO / guard["report"]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["passed"], path.name
        assert report["blob"]["sha256"] == guard["blob_sha256"], path.name
        checked += 1
    if not checked:
        pytest.skip("no acceptance run is committed yet")
