# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Predictions committed before the measurement they predict (law 4).

Ported from v2's ``python/npu_frontend/predictions.py`` at e1a94d3
(ADR 0039). A prediction is a Markdown file in ``experiments/predictions/``
with a machine read header; a result names it by ``prediction_id`` and by
``prediction_sha``, the commit that added it. The ordering is then a fact of
the git graph, not a date in a file: ``git merge-base --is-ancestor
<prediction_sha> <the result's git_sha>`` holds or it does not, and a
prediction written after its measurement cannot make it hold. A prediction
is never edited after it lands; `revisions` counts the commits that touched
it, and the tests require exactly one.

Two lessons of v2 come with it. A git exit code that is not an answer
(128: git could not look) raises instead of reading as "no" (v2's D-0042),
and a question that needs history is refused in a shallow checkout instead
of being answered wrongly (v2's D-0041); CI checks out full history.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO: Final[Path] = Path(__file__).resolve().parents[2]
PREDICTIONS_DIR: Final[Path] = REPO / "experiments" / "predictions"

#: The header every entry carries: what is predicted, about which result
#: field, in which direction, within which bracket, answered when.
REQUIRED_FIELDS: Final[tuple[str, ...]] = (
    "id",
    "written",
    "result field",
    "direction",
    "magnitude bracket",
    "answered at",
)
REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "## Hypothesis",
    "## What would falsify it",
)

_FIELD = re.compile(r"^- \*\*([^:*]+):\*\*\s+(.+?)\s*$", re.MULTILINE)
_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class PredictionError(Exception):
    """A prediction entry cannot be read, or a git question cannot be asked."""


@dataclass(frozen=True)
class Prediction:
    identifier: str
    path: Path
    fields: dict[str, str]
    body: str


def parse_prediction(path: Path) -> Prediction:
    text = path.read_text(encoding="utf-8")
    fields = {k.strip().lower(): v.strip() for k, v in _FIELD.findall(text)}
    missing = [name for name in REQUIRED_FIELDS if name not in fields]
    if missing:
        raise PredictionError(
            f"{path.name} is missing {missing}: a prediction without a "
            "direction and a magnitude bracket is one any outcome confirms"
        )
    absent = [s for s in REQUIRED_SECTIONS if s not in text]
    if absent:
        raise PredictionError(f"{path.name} is missing the sections {absent}")
    identifier = fields["id"]
    if not _ID.match(identifier) or identifier != path.stem:
        raise PredictionError(
            f"{path.name} declares the id {identifier!r}; it must be lower case "
            "words joined by hyphens and equal the file stem"
        )
    return Prediction(identifier, path, fields, text)


def load_predictions(directory: Path = PREDICTIONS_DIR) -> dict[str, Prediction]:
    entries = sorted(directory.glob("*.md"))
    if not entries:
        raise PredictionError(f"{directory} holds no predictions")
    return {p.identifier: p for p in (parse_prediction(e) for e in entries)}


def _git(
    args: list[str], *, root: Path = REPO, answers: tuple[int, ...] = (0,)
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode in answers:
        return completed
    raise PredictionError(
        f"`git {' '.join(args)}` exited {completed.returncode}, which is not an "
        f"answer here (answers: {list(answers)}). git said: "
        f"{completed.stderr.strip() or '(nothing)'}"
    )


def repository_is_shallow(*, root: Path = REPO) -> bool:
    return (
        _git(["rev-parse", "--is-shallow-repository"], root=root).stdout.strip()
        == "true"
    )


def require_full_history(what: str, *, root: Path = REPO) -> None:
    if repository_is_shallow(root=root):
        raise PredictionError(
            f"{what} needs the repository's history and this checkout is "
            "shallow; CI checks out with fetch-depth 0 for this, and locally "
            "`git fetch --unshallow` fixes it"
        )


def commit_exists(sha: str, *, root: Path = REPO) -> bool:
    """Whether ``sha`` names a commit here (``rev-parse --verify --quiet``:
    exit 1 is absence, 128 raises)."""
    return (
        _git(
            ["rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
            root=root,
            answers=(0, 1),
        ).returncode
        == 0
    )


def is_ancestor(earlier: str, later: str, *, root: Path = REPO) -> bool:
    """Whether ``earlier`` is ``later`` or an ancestor of it, as git decides."""
    for reference in (earlier, later):
        if not commit_exists(reference, root=root):
            require_full_history(
                f"deciding whether {earlier[:12]} precedes {later[:12]}", root=root
            )
            raise PredictionError(f"{reference} is not a commit in this repository")
    return (
        _git(
            ["merge-base", "--is-ancestor", earlier, later],
            root=root,
            answers=(0, 1),
        ).returncode
        == 0
    )


def _commits_touching(relative: str, *, root: Path = REPO) -> list[str]:
    require_full_history(f"finding the commits that touched {relative}", root=root)
    completed = _git(["log", "--format=%H", "--follow", "--", relative], root=root)
    return [line for line in completed.stdout.splitlines() if line]


def landing_sha(identifier: str, *, root: Path = REPO) -> str | None:
    """The commit that added ``experiments/predictions/<identifier>.md``."""
    commits = _commits_touching(f"experiments/predictions/{identifier}.md", root=root)
    return commits[-1] if commits else None


def revisions(identifier: str, *, root: Path = REPO) -> int:
    """How many commits touched the entry; 1 means never edited."""
    return len(_commits_touching(f"experiments/predictions/{identifier}.md", root=root))
