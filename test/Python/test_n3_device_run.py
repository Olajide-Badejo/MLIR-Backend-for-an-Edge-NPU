# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The guard and the checks of ``scripts/n3_device_run.py``, with no device.

The guard runs on the native emitter's blob of
test/Target/NPUNative/conv.mlir in a temporary directory, standing for all
three blobs (installed, one-tile reference, emitter): it accepts approved
blobs that decode whole and pass the validator beside the known-good
installed one, and refuses a sha256 not in the approved list, an installed
blob that is not the known-good one, a missing blob, a blob npu-objdump
cannot read and a blob the validator fails. The session conditions (clean
tree, AC power, no earlier outputs), the output checks and the timing
ratios run on made-up values. Nothing here touches the NPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from conftest import REPO, find_tool

CONV = REPO / "test" / "Target" / "NPUNative" / "conv.mlir"


def _load() -> ModuleType:
    sys.path.insert(0, str(REPO / "scripts"))
    path = REPO / "scripts" / "n3_device_run.py"
    spec = importlib.util.spec_from_file_location("n3_device_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n3_device_run"] = module
    spec.loader.exec_module(module)
    return module


run = _load()
SMALL = run.n3_validate.Model(
    (run.n3_validate.Port((1, 16, 8, 8), "f16", "input"),),
    (run.n3_validate.Port((1, 16, 8, 8), "f16", "output"),),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture(scope="module")
def emitted(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    out = tmp_path_factory.mktemp("n3d") / "conv.blob"
    done = subprocess.run(
        [
            str(find_tool("npu-translate")),
            str(CONV),
            "--ovir-to-native",
            "-o",
            str(out),
        ],
        capture_output=True,
        env=run.n3_validate.hidden_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return out.read_bytes()


@pytest.fixture
def blobs(tmp_path: Path, emitted: bytes) -> dict[str, Path]:
    found = {}
    for which in ("installed", "one_tile", "native"):
        found[which] = tmp_path / f"{which}.blob"
        found[which].write_bytes(emitted)
    return found


def guard(
    blobs: dict[str, Path],
    objdump: Path,
    approved: list[str] | None = None,
    known: str | None = "same",
) -> Any:
    if approved is None:
        approved = [sha(blobs["one_tile"]).upper(), sha(blobs["native"])]
    good = sha(blobs["installed"]) if known == "same" else known
    return run.guard_blobs(blobs, approved, good, objdump, SMALL)


def test_approved_valid_blobs_pass(objdump: Path, blobs: dict[str, Path]) -> None:
    result = guard(blobs, objdump)
    assert result.passed, result.reasons
    assert set(result.validation) == {"installed", "one_tile", "native"}
    assert all(e["ok"] for e in result.validation.values())


def test_an_unapproved_blob_is_refused(objdump: Path, blobs: dict[str, Path]) -> None:
    data = bytearray(blobs["native"].read_bytes())
    data[-1] ^= 0x01  # in the zero padding after the ELF: a different sha256
    blobs["native"].write_bytes(bytes(data))
    result = guard(blobs, objdump, approved=[sha(blobs["one_tile"])])
    assert not result.passed
    assert not result.checks["native_sha256_approved"]
    assert result.checks["one_tile_sha256_approved"]


def test_an_installed_blob_that_is_not_known_good_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    assert not guard(blobs, objdump, known="f" * 64).checks["installed_is_known_good"]
    assert not guard(blobs, objdump, known=None).checks["installed_is_known_good"]


def test_a_missing_blob_is_refused(
    objdump: Path, blobs: dict[str, Path], tmp_path: Path
) -> None:
    blobs["one_tile"] = tmp_path / "absent.blob"
    result = guard(blobs, objdump, approved=[])
    assert not result.passed and not result.checks["blobs_exist"]


def test_a_blob_that_does_not_decode_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    blobs["native"].write_bytes(blobs["native"].read_bytes()[:2048])
    result = guard(blobs, objdump)
    assert not result.passed
    assert not result.checks["native_decodes_whole"]


def test_a_blob_the_validator_fails_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    doc = run.n3_validate.decode(blobs["native"], objdump)
    barrier = next(
        s for s in doc["inventory"]["sections"] if s["name"] == "program.managedBarrier"
    )
    data = bytearray(blobs["native"].read_bytes())
    data[barrier["offset"] + 24 + 4] += 1  # barrier 1's producer count
    blobs["native"].write_bytes(bytes(data))
    result = guard(blobs, objdump)
    assert not result.passed
    assert result.checks["native_decodes_whole"]
    assert not result.checks["native_validator_passes"]
    assert any("barrier_counts" in r for r in result.reasons)


def test_the_session_conditions(tmp_path: Path) -> None:
    good = run.session_conditions(False, {"power_source": "ac"}, tmp_path, True)
    assert all(ok for ok, _ in good.values())
    (tmp_path / "runs").mkdir()
    bad = run.session_conditions(True, {"power_source": "battery"}, tmp_path, False)
    assert {name for name, (ok, _) in bad.items() if not ok} == {
        "tree_clean",
        "on_ac_power",
        "no_earlier_runs",
    }
    assert not run.session_conditions(None, {}, tmp_path / "x", True)["tree_clean"][0]


def prepared(bound: np.ndarray) -> Any:
    bounds = {
        seed: [
            SimpleNamespace(value=bound, error=np.full_like(bound, 0.01), discrete=None)
        ]
        for seed in run.SEEDS
    }
    return run.n0_device_run.Prepared(["x"], {}, bounds, ["y"])


def outputs(
    installed: np.ndarray, one_tile: np.ndarray, native: np.ndarray
) -> dict[Any, Any]:
    found: dict[tuple[str, int], Any] = {}
    for seed in run.SEEDS:
        found[("installed_before", seed)] = [installed]
        found[("installed_after", seed)] = [installed.copy()]
        found[("one_tile", seed)] = [one_tile]
        found[("native", seed)] = [native]
    return found


def test_the_native_blob_must_equal_the_one_tile_reference() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    a = np.array([1.0, 2.0], dtype=np.float16)
    near = np.array([1.0, 2.001], dtype=np.float16)
    required, recorded = run.checks_of(
        run.evaluate(outputs(a, near, near.copy()), prepared(value))
    )
    assert required == {
        "native_equals_one_tile": True,
        "all_within_tolerance": True,
        "installed_runs_agree": True,
    }
    assert recorded == {
        "native_equals_installed": False,
        "one_tile_equals_installed": False,
    }
    required, _ = run.checks_of(
        run.evaluate(outputs(a, a.copy(), near), prepared(value))
    )
    assert not required["native_equals_one_tile"]
    far = np.array([1.0, 3.0], dtype=np.float16)
    required, _ = run.checks_of(
        run.evaluate(outputs(a, far, far.copy()), prepared(value))
    )
    assert required["native_equals_one_tile"] and not required["all_within_tolerance"]


def test_timing_gives_the_two_ratios() -> None:
    runs = [
        {"label": "installed_before", "device_us_median": 150.0},
        {"label": "installed_after", "device_us_median": 154.0},
        {"label": "one_tile", "device_us_median": 228.0},
        {"label": "native", "device_us_median": 230.0},
    ]
    t = run.timing(runs)
    assert t["one_tile_over_installed"] == pytest.approx(228.0 / 152.0)
    assert t["native_over_one_tile"] == pytest.approx(230.0 / 228.0)
    assert run.timing([])["native_over_one_tile"] is None


def test_the_plan_runs_installed_one_tile_native_installed(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from npu_compile import device

    try:
        device.npu_run_command(tmp_path / "a.blob", {}, tmp_path)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"npu-run is not built: {exc}")
    blobs = {w: tmp_path / f"{w}.blob" for w in ("installed", "one_tile", "native")}
    ready = run.n0_device_run.Prepared(
        ["x"], {s: {"x": tmp_path / f"{s}.npy"} for s in run.SEEDS}, {}, ["y"]
    )
    steps = run.plan(blobs, ready, tmp_path)
    assert len(steps) == 4 * len(run.SEEDS)
    assert [label for label, *_ in steps[:: len(run.SEEDS)]] == [
        "installed_before",
        "one_tile",
        "native",
        "installed_after",
    ]
    for _, _, blob, _, command in steps:
        assert command[1] == str(blob)
        assert "--timeout-ms" in command and "--setup-timeout-ms" in command


def test_an_unapproved_blob_stops_main_before_the_device(
    objdump: Path,
    blobs: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    find_tool("npu-run")
    code = run.main(
        [
            "--installed",
            str(blobs["installed"]),
            "--one-tile",
            str(blobs["one_tile"]),
            "--native",
            str(blobs["native"]),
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
    assert "nothing was run on the device" in err
    assert not (tmp_path / "work").exists()


def test_the_defaults_name_the_n3_blobs() -> None:
    assert run.DEFAULT_REFERENCE.name == "conv.tiles1.blob"
    assert run.DEFAULT_NATIVE.name == f"{run.MEMBER}.blob"
    assert [label for label, _ in run.ORDER] == [
        "installed_before",
        "one_tile",
        "native",
        "installed_after",
    ]
