# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The guard and the checks of ``scripts/n2_device_run.py``, with no device.

The guard runs on copies of the committed fixture
``test/ObjDump/Inputs/probe_conv.blob`` in a temporary directory: it
accepts an approved, well-formed hybrid blob beside the known-good installed
one, and refuses a sha256 not in the approved list, an installed blob that
is not the known-good one, a missing blob and a blob npu-objdump cannot
read. It tells identical code (a change inside ``info.compiler.hash`` only)
from new code (a byte changed elsewhere), which decides whether the outputs
are checked bit for bit or against the reference interpreter. The output
checks run on made-up outputs. Nothing here touches the NPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool

FIXTURE = REPO / "test" / "ObjDump" / "Inputs" / "probe_conv.blob"


def _load() -> ModuleType:
    path = REPO / "scripts" / "n2_device_run.py"
    spec = importlib.util.spec_from_file_location("n2_device_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n2_device_run"] = module
    spec.loader.exec_module(module)
    return module


run = _load()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    installed = tmp_path / "installed.blob"
    hybrid = tmp_path / "hybrid.blob"
    installed.write_bytes(FIXTURE.read_bytes())
    hybrid.write_bytes(FIXTURE.read_bytes())
    return installed, hybrid


def hash_text_offset(objdump: Path, blob: Path) -> int:
    done = subprocess.run(
        [str(objdump), str(blob), "--json"], capture_output=True, text=True, check=True
    )
    sections = json.loads(done.stdout)["inventory"]["sections"]
    section = next(s for s in sections if s["name"] == run.n0_reproduce.HASH_SECTION)
    data = blob.read_bytes()[section["offset"] : section["offset"] + section["size"]]
    found = re.search(rb"[0-9a-f]{40}", data)
    assert found is not None
    return int(section["offset"]) + found.start()


def test_an_approved_well_formed_blob_passes(
    objdump: Path, pair: tuple[Path, Path]
) -> None:
    installed, hybrid = pair
    result = run.guard_member(
        "m", installed, hybrid, [sha(hybrid).upper()], sha(installed), objdump
    )
    assert result.passed, result.reasons
    assert result.code_identical


def test_a_change_inside_the_hash_is_identical_code(
    objdump: Path, pair: tuple[Path, Path]
) -> None:
    installed, hybrid = pair
    data = bytearray(hybrid.read_bytes())
    position = hash_text_offset(objdump, hybrid)
    data[position] = ord("0") if data[position] != ord("0") else ord("1")
    hybrid.write_bytes(bytes(data))
    result = run.guard_member(
        "m", installed, hybrid, [sha(hybrid)], sha(installed), objdump
    )
    assert result.passed, result.reasons
    assert result.code_identical


def test_a_change_outside_the_hash_is_new_code(
    objdump: Path, pair: tuple[Path, Path]
) -> None:
    installed, hybrid = pair
    data = bytearray(hybrid.read_bytes())
    position = hash_text_offset(objdump, hybrid) - 200
    data[position] ^= 0x01
    hybrid.write_bytes(bytes(data))
    result = run.guard_member(
        "m", installed, hybrid, [sha(hybrid)], sha(installed), objdump
    )
    assert result.passed, result.reasons
    assert not result.code_identical


def test_a_sha_not_approved_is_refused(objdump: Path, pair: tuple[Path, Path]) -> None:
    installed, hybrid = pair
    result = run.guard_member(
        "m", installed, hybrid, ["0" * 64], sha(installed), objdump
    )
    assert not result.passed
    assert not result.checks["hybrid_sha256_approved"]
    assert any("hybrid_sha256_approved" in r for r in result.reasons)


def test_an_installed_blob_that_is_not_known_good_is_refused(
    objdump: Path, pair: tuple[Path, Path]
) -> None:
    installed, hybrid = pair
    result = run.guard_member("m", installed, hybrid, [sha(hybrid)], "f" * 64, objdump)
    assert not result.passed
    assert not result.checks["installed_is_known_good"]
    result = run.guard_member("m", installed, hybrid, [sha(hybrid)], None, objdump)
    assert not result.checks["installed_is_known_good"]


def test_a_missing_or_malformed_blob_is_refused(
    objdump: Path, pair: tuple[Path, Path], tmp_path: Path
) -> None:
    installed, hybrid = pair
    result = run.guard_member(
        "m", installed, tmp_path / "absent.blob", [], sha(installed), objdump
    )
    assert not result.passed and not result.checks["blobs_exist"]
    hybrid.write_bytes(FIXTURE.read_bytes()[:4096])
    result = run.guard_member(
        "m", installed, hybrid, [sha(hybrid)], sha(installed), objdump
    )
    assert not result.passed
    assert not result.checks["hybrid_well_formed"]


def test_judge_objdump() -> None:
    good = {
        "inventory": {"sections": [{}]},
        "decode": {"applied": True, "refusal": None, "descriptors": [{}]},
    }
    assert run.judge_objdump(good)[0]
    assert not run.judge_objdump({"inventory": {"sections": []}})[0]
    assert not run.judge_objdump({"inventory": {"sections": [{}]}})[0]
    refused = json.loads(json.dumps(good))
    refused["decode"]["refusal"] = "not a 5010 blob"
    assert "refused" in run.judge_objdump(refused)[1]
    unapplied = json.loads(json.dumps(good))
    unapplied["decode"]["applied"] = False
    assert not run.judge_objdump(unapplied)[0]
    empty = json.loads(json.dumps(good))
    empty["decode"]["descriptors"] = []
    assert not run.judge_objdump(empty)[0]


def test_code_identical_needs_the_same_layout() -> None:
    base: dict[str, Any] = {
        "size_equal": True,
        "differing_bytes": 38,
        "differing_bytes_by_region": {run.n0_reproduce.HASH_SECTION: 38},
        "sections": [45, 45],
        "differing_sections": [
            {"name": run.n0_reproduce.HASH_SECTION, "differs_in": ["content"]}
        ],
    }
    assert run.code_identical(base)
    assert not run.code_identical({**base, "size_equal": False})
    assert not run.code_identical({**base, "differing_bytes": None})
    assert not run.code_identical(
        {
            **base,
            "differing_bytes_by_region": {"text": 1, run.n0_reproduce.HASH_SECTION: 38},
        }
    )


def test_default_blobs_prefer_the_packaged_hybrid(tmp_path: Path) -> None:
    installed, hybrid = run.default_blobs(tmp_path, "lenet")
    assert installed == tmp_path / "installed" / "lenet.blob"
    assert hybrid == tmp_path / "hybrid" / "lenet.blob"
    (tmp_path / "lenet.hybrid.blob").write_bytes(b"x")
    assert run.default_blobs(tmp_path, "lenet")[1] == tmp_path / "lenet.hybrid.blob"


def test_the_recovery_steps_are_printed() -> None:
    out = io.StringIO()
    run.print_recovery(out)
    text = out.getvalue()
    assert "Nothing was done to the device" in text
    assert "Device Manager" in text and "Reboot" in text
    assert len(run.RECOVERY_STEPS) == 6


def prepared(bound: np.ndarray) -> Any:
    bounds = {
        seed: [
            SimpleNamespace(value=bound, error=np.full_like(bound, 0.01), discrete=None)
        ]
        for seed in run.SEEDS
    }
    return run.n0_device_run.Prepared(["x"], {}, bounds, ["y"])


def outputs(installed: np.ndarray, hybrid: np.ndarray) -> dict[tuple[str, int], Any]:
    found: dict[tuple[str, int], Any] = {}
    for seed in run.SEEDS:
        found[("installed_before", seed)] = [installed]
        found[("installed_after", seed)] = [installed.copy()]
        found[("hybrid", seed)] = [hybrid]
    return found


def test_identical_code_is_checked_bit_for_bit() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    a = np.array([1.0, 2.0], dtype=np.float16)
    per_seed = run.evaluate_member(outputs(a, a.copy()), prepared(value), True)
    assert run.member_checks(per_seed) == {
        "hybrid_passed": True,
        "installed_runs_agree": True,
        "installed_within_tolerance": True,
    }
    near = np.array([1.0, 2.001], dtype=np.float16)
    per_seed = run.evaluate_member(outputs(a, near), prepared(value), True)
    assert not run.member_checks(per_seed)["hybrid_passed"]


def test_new_code_is_checked_against_the_reference() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    a = np.array([1.0, 2.0], dtype=np.float16)
    near = np.array([1.0, 2.001], dtype=np.float16)
    per_seed = run.evaluate_member(outputs(a, near), prepared(value), False)
    assert run.member_checks(per_seed)["hybrid_passed"]
    record = per_seed[str(run.SEEDS[0])]
    assert record["hybrid_check"] == "both within tolerance of the reference"
    assert record["hybrid_minus_installed_max_abs"][0] > 0
    far = np.array([1.0, 3.0], dtype=np.float16)
    per_seed = run.evaluate_member(outputs(a, far), prepared(value), False)
    assert not run.member_checks(per_seed)["hybrid_passed"]


def test_the_plan_runs_installed_hybrid_installed(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from npu_compile import device

    try:
        device.npu_run_command(tmp_path / "a.blob", {}, tmp_path)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"npu-run is not built: {exc}")
    guards = [
        run.MemberGuard(m, tmp_path / f"{m}.installed", tmp_path / f"{m}.hybrid")
        for m in ("a", "b")
    ]
    ready = {
        m: run.n0_device_run.Prepared(
            ["x"], {s: {"x": tmp_path / f"{s}.npy"} for s in run.SEEDS}, {}, ["y"]
        )
        for m in ("a", "b")
    }
    steps = run.plan(guards, ready, tmp_path)
    assert len(steps) == 2 * 3 * len(run.SEEDS)
    labels = [(member, label) for member, label, *_ in steps[:: len(run.SEEDS)]]
    assert labels == [
        ("a", "installed_before"),
        ("a", "hybrid"),
        ("a", "installed_after"),
        ("b", "installed_before"),
        ("b", "hybrid"),
        ("b", "installed_after"),
    ]
    for _, _, _, blob, _, command in steps:
        assert command[1] == str(blob)
        assert "--timeout-ms" in command and "--setup-timeout-ms" in command


def test_an_unapproved_blob_stops_main_before_the_device(
    objdump: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    find_tool("npu-run")
    (tmp_path / "installed").mkdir()
    (tmp_path / "installed" / "m.blob").write_bytes(FIXTURE.read_bytes())
    (tmp_path / "m.hybrid.blob").write_bytes(FIXTURE.read_bytes())
    code = run.main(
        [
            "--blobs",
            str(tmp_path),
            "--approved",
            "0" * 64,
            "--work",
            str(tmp_path / "work"),
            "--members",
            "m",
            "--objdump",
            str(objdump),
            "--dry-run",
        ]
    )
    assert code == run.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "nothing was run on the device" in err
    assert not (tmp_path / "work").exists()
