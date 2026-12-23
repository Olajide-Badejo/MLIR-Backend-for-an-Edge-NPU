# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The two lock files agree, and pyproject's pins are in both (ADR 0026).

requirements-lock.txt is what every CI job installs; requirements-suite.txt
is the same closure plus the export stack, with hashes, for the jobs that
export models. If they disagreed on a shared package, the importer would be
tested against one onnx in the python job and another in the suite job, and
a result would depend on which job wrote it.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s\\;]+)")


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = PIN.match(line.strip())
        if match:
            pins[_normalise(match.group(1))] = match.group(2)
    return pins


def _pyproject_pins() -> dict[str, str]:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    entries = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        entries.extend(extra)
    pins: dict[str, str] = {}
    for entry in entries:
        match = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==(\S+)$", entry)
        assert match, f"pyproject pin {entry!r} is not an exact pin"
        pins[_normalise(match.group(1))] = match.group(3)
    return pins


def test_every_main_pin_is_in_the_suite_lock_at_the_same_version() -> None:
    main = _pins(REPO / "requirements-lock.txt")
    suite = _pins(REPO / "requirements-suite.txt")
    assert main, "requirements-lock.txt has no pins"
    differing = {
        name: (version, suite.get(name))
        for name, version in main.items()
        if suite.get(name) != version
    }
    assert not differing, f"(main, suite) versions differ: {differing}"


def test_every_suite_pin_carries_a_hash() -> None:
    text = (REPO / "requirements-suite.txt").read_text(encoding="utf-8")
    entries = re.findall(
        r"^([A-Za-z0-9_.\-]+==\S+) \\\n\s+--hash=sha256:([0-9a-f]{64})$",
        text,
        re.MULTILINE,
    )
    assert len(entries) == len(_pins(REPO / "requirements-suite.txt"))


def test_pyproject_pins_are_locked() -> None:
    main = _pins(REPO / "requirements-lock.txt")
    suite = _pins(REPO / "requirements-suite.txt")
    for name, version in _pyproject_pins().items():
        locked = main.get(name, suite.get(name))
        assert locked == version, f"pyproject pins {name}=={version}, lock has {locked}"
