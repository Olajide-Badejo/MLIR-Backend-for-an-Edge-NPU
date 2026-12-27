# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The guard and the checks of ``scripts/n4c_device_run.py``, N4-C's second
attended run, with no device.

The guard runs on the native emitter's blob of
test/Target/NPUNative/conv.mlir in a temporary directory, standing for
all six blobs: the two that ran cleanly in N4-C need their own sha256 and
no approval, the two fixed ones need an approval. The partial record of
N4-C, as committed, shows both blobs that ran cleanly completing on every
seed; a record that does not is refused. The outputs of a call that also
ran in N4-C are compared with the partial record's. Nothing here touches
the NPU.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool

CONV = REPO / "test" / "Target" / "NPUNative" / "conv.mlir"


def _load() -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    path = REPO / "scripts" / "n4c_device_run.py"
    spec = importlib.util.spec_from_file_location("n4c_device_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n4c_device_run"] = module
    spec.loader.exec_module(module)
    return module


run = _load()
n4 = run.n4
SMALL = n4.n3_validate.Model(
    (n4.n3_validate.Port((1, 16, 8, 8), "f16", "input"),),
    (n4.n3_validate.Port((1, 16, 8, 8), "f16", "output"),),
)
MODELS = {n4.NETWORK: SMALL, n4.LAYER: SMALL}
FIXED = ["mb_conv_native_t3", "resnet_native_t3"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture(scope="module")
def emitted(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    out = tmp_path_factory.mktemp("n4c") / "conv.blob"
    done = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(CONV),
            "--ovir-to-native",
            "-o",
            str(out),
        ],
        capture_output=True,
        env=n4.n3_validate.hidden_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return out.read_bytes()


@pytest.fixture
def blobs(tmp_path: Path, emitted: bytes) -> dict[str, Path]:
    found = {}
    for name in run.DEFAULTS:
        found[name] = tmp_path / f"{name}.blob"
        found[name].write_bytes(emitted)
    return found


def guard(blobs: dict[str, Path], objdump: Path, **changes: Any) -> Any:
    one = sha(blobs["resnet_installed"])
    approved = changes.get("approved", [one.upper()])
    ran = changes.get("ran", {"resnet_one_tile": one, "resnet_native_t1": one})
    known = {m: one for m in (n4.NETWORK, n4.LAYER)}
    return n4.guard_blobs(blobs, approved, known, objdump, MODELS, ran_cleanly=ran)


def test_the_blobs_are_n4s_with_the_fixed_ones() -> None:
    assert set(run.DEFAULTS) == set(n4.BLOBS)
    assert set(run.RAN_CLEANLY) == {"resnet_one_tile", "resnet_native_t1"}
    for name in FIXED:
        assert run.DEFAULTS[name].is_relative_to(run.FIX)
    assert set(run.RATIOS) == set(n4.RATIOS)
    assert run.RATIOS["resnet_native_t1_over_installed"][2] == (0.7, 0.95)


def test_the_blobs_that_ran_need_no_approval(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    result = guard(blobs, objdump)
    assert result.passed, result.reasons
    assert "resnet_one_tile_is_the_blob_that_ran" in result.checks
    assert "resnet_one_tile_sha256_approved" not in result.checks
    assert "mb_conv_native_t3_sha256_approved" in result.checks


def test_a_blob_that_is_not_the_one_that_ran_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    result = guard(blobs, objdump, ran={"resnet_native_t1": "0" * 64})
    assert not result.passed
    assert not result.checks["resnet_native_t1_is_the_blob_that_ran"]


def test_a_fixed_blob_needs_its_approval(objdump: Path, blobs: dict[str, Path]) -> None:
    result = guard(blobs, objdump, approved=["0" * 64])
    assert not result.checks["mb_conv_native_t3_sha256_approved"]
    assert not result.checks["resnet_native_t3_sha256_approved"]


def test_the_partial_record_shows_both_blobs_ran_on_every_seed() -> None:
    partial = run.n4_partial_eval.load_partial(run.n4_partial_eval.PARTIAL)
    assert run.ran_cleanly_in_n4c(partial) == {
        "resnet_one_tile": [],
        "resnet_native_t1": [],
    }
    short = copy.deepcopy(partial)
    short["runs"] = [
        r
        for r in short["runs"]
        if not (r["blob"] == "resnet_native_t1" and r["seed"] == n4.SEEDS[2])
    ]
    short["manifest"]["blobs"]["resnet_one_tile"]["sha256"] = "0" * 64
    problems = run.ran_cleanly_in_n4c(short)
    assert any("not on all three" in p for p in problems["resnet_native_t1"])
    assert any("is " + "0" * 64 in p for p in problems["resnet_one_tile"])


def test_a_call_that_ran_in_n4c_is_compared_with_its_outputs() -> None:
    a = np.array([1.0, 2.0], dtype=np.float32)
    b = np.array([1.0, 2.5], dtype=np.float32)
    partial = {
        "runs": [
            {
                "label": "resnet_native_t1",
                "seed": n4.SEEDS[0],
                "ok": True,
                "outputs": n4.n0_device_run.output_record([a]),
            },
            {"label": "mb_conv_native_t3", "seed": n4.SEEDS[0]},
        ]
    }
    key = f"resnet_native_t1_{n4.SEEDS[0]}"
    same = run.reproduces(partial, {("resnet_native_t1", n4.SEEDS[0]): [a.copy()]})
    assert same == {key: True}
    other = run.reproduces(partial, {("resnet_native_t1", n4.SEEDS[0]): [b]})
    assert other == {key: False}
    assert run.reproduces(partial, {}) == {}


def test_timing_uses_this_runs_brackets() -> None:
    runs = [
        {"label": "resnet_installed_before", "device_us_median": 45.0},
        {"label": "resnet_installed_after", "device_us_median": 45.0},
        {"label": "resnet_native_t1", "device_us_median": 36.0},
    ]
    ratios = n4.timing(runs, run.RATIOS)["ratios"]
    t1 = ratios["resnet_native_t1_over_installed"]
    assert t1["value"] == pytest.approx(0.8) and t1["bracket"] == [0.7, 0.95]
    assert t1["in_bracket"] is True
    assert n4.timing(runs)["ratios"]["resnet_native_t1_over_installed"]["bracket"] == [
        0.7,
        2.0,
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="the device run is Windows only")
def test_an_unapproved_blob_stops_main_before_the_device(
    objdump: Path,
    blobs: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    find_tool("npu-run")
    argv = []
    for name, path in blobs.items():
        argv += ["--" + name.replace("_", "-"), str(path)]
    code = run.main(
        argv
        + [
            "--approved",
            "0" * 64,
            "--work",
            str(tmp_path / "work"),
            "--objdump",
            str(objdump),
            "--dry-run",
        ]
    )
    assert code == run.EXIT_REFUSED
    err = capsys.readouterr().err
    # The conv blob is neither P4's, nor a blob that ran, nor approved.
    assert "resnet_installed_is_known_good" in err
    assert "resnet_native_t1_is_the_blob_that_ran" in err
    assert "mb_conv_native_t3_sha256_approved" in err
    assert "nothing was run on the device" in err
    assert not (tmp_path / "work").exists()


def test_main_is_refused_off_windows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(n4.sys, "platform", "linux")
    code = run.main(["--approved", "0" * 64, "--work", "unused", "--dry-run"])
    assert code == run.EXIT_REFUSED
    assert "Windows only" in capsys.readouterr().err
