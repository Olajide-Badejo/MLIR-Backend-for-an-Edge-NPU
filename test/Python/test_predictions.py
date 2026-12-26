# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Predictions are committed before the measurement and never edited (law 4).

The ordering is a fact of the git graph: every committed result that names
a prediction carries the commit that added it, and that commit must be an
ancestor of (or the same as) the commit the result was measured at. An
entry touched by a second commit has been edited, and fails. These tests
need the repository's history; CI checks out with fetch-depth 0.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from npu_bench import predictions, results

REPO = Path(__file__).resolve().parents[2]

VALID = """# A prediction

- **id:** {id}
- **written:** 2026-12-23
- **result field:** `metrics.x`
- **direction:** up
- **magnitude bracket:** between 1 and 2
- **answered at:** P5

## Hypothesis

Something.

## What would falsify it

Anything outside the bracket.
"""


def test_every_entry_parses() -> None:
    entries = predictions.load_predictions()
    assert "p5-session-spread" in entries


def test_a_malformed_entry_is_refused(tmp_path: Path) -> None:
    good = tmp_path / "p9-good.md"
    good.write_text(VALID.format(id="p9-good"), encoding="utf-8")
    assert predictions.parse_prediction(good).identifier == "p9-good"
    no_bracket = tmp_path / "p9-bracket.md"
    no_bracket.write_text(
        VALID.format(id="p9-bracket").replace(
            "- **magnitude bracket:** between 1 and 2\n", ""
        ),
        encoding="utf-8",
    )
    with pytest.raises(predictions.PredictionError, match="magnitude bracket"):
        predictions.parse_prediction(no_bracket)
    wrong_id = tmp_path / "p9-name.md"
    wrong_id.write_text(VALID.format(id="p9-other"), encoding="utf-8")
    with pytest.raises(predictions.PredictionError, match="file stem"):
        predictions.parse_prediction(wrong_id)
    no_falsifier = tmp_path / "p9-fals.md"
    no_falsifier.write_text(
        VALID.format(id="p9-fals").replace("## What would falsify it", "## Then"),
        encoding="utf-8",
    )
    with pytest.raises(predictions.PredictionError, match="sections"):
        predictions.parse_prediction(no_falsifier)


def test_no_prediction_was_edited_after_it_landed() -> None:
    for identifier in predictions.load_predictions():
        assert predictions.revisions(identifier) == 1, (
            f"experiments/predictions/{identifier}.md was changed after the "
            "commit that added it; a prediction is never edited"
        )


def test_every_result_naming_a_prediction_was_measured_after_it() -> None:
    named = 0
    for path in results.committed_results(REPO):
        document = results.load_result(path)
        if document["prediction_id"] is None:
            continue
        named += 1
        landed = predictions.landing_sha(document["prediction_id"])
        assert landed is not None and landed == document["prediction_sha"], path.name
        manifests = (
            [s["manifest"] for s in document["metrics"]["sessions"]]
            if document["kind"] == "variance"
            else [document["manifest"]]
        )
        for manifest in manifests:
            assert predictions.is_ancestor(landed, manifest["git_sha"]), (
                f"{path.name} was measured at {manifest['git_sha'][:12]}, which "
                f"does not descend from the prediction's commit {landed[:12]}"
            )


def test_the_ancestor_check_goes_red(tmp_path: Path) -> None:
    """A prediction committed after its measurement fails the check."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    git("config", "commit.gpgsign", "false")
    (tmp_path / "measurement.json").write_text("{}", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "measurement")
    measured = git("rev-parse", "HEAD")
    entry = tmp_path / "experiments" / "predictions" / "p9-late.md"
    entry.parent.mkdir(parents=True)
    entry.write_text(VALID.format(id="p9-late"), encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "prediction")
    landed = predictions.landing_sha("p9-late", root=tmp_path)
    assert landed is not None
    assert not predictions.is_ancestor(landed, measured, root=tmp_path)
    assert predictions.is_ancestor(measured, landed, root=tmp_path)
    entry.write_text(VALID.format(id="p9-late") + "\nedited\n", encoding="utf-8")
    git("commit", "-q", "-am", "edit")
    assert predictions.revisions("p9-late", root=tmp_path) == 2


def test_a_git_failure_is_not_an_answer(tmp_path: Path) -> None:
    with pytest.raises(predictions.PredictionError):
        predictions.commit_exists("HEAD", root=tmp_path)


#: Files that are not result schema documents but carry the same
#: `prediction_id`, `prediction_sha` and manifest `git_sha`: P7's and P8's
#: accuracy runs, P8's CPU measurements and N0's blob comparison.
OTHER_MEASUREMENTS = (
    "experiments/p7/accuracy/*/*.json",
    "experiments/p8/accuracy/*/*.json",
    "experiments/p8/cpu/*.json",
    "experiments/n0/*.json",
    "experiments/n2/*.json",
)


def test_every_accuracy_result_naming_a_prediction_was_measured_after_it() -> None:
    paths = sorted(
        path
        for pattern in OTHER_MEASUREMENTS
        for path in REPO.glob(pattern)
        if path.name != "summary.json"
    )
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("prediction_id") is None:
            continue
        landed = predictions.landing_sha(document["prediction_id"])
        assert landed is not None and landed == document["prediction_sha"], path.name
        assert predictions.is_ancestor(landed, document["manifest"]["git_sha"]), (
            f"{path.name} was measured at {document['manifest']['git_sha'][:12]}, "
            f"which does not descend from the prediction's commit {landed[:12]}"
        )
