# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The guard and the checks of ``scripts/n4_device_run.py``, with no device.

The guard runs on the native emitter's blob of
test/Target/NPUNative/conv.mlir in a temporary directory, standing for all
six blobs (two installed, the one-tile reference, the program writer's
three): it accepts approved blobs that decode whole and pass N4's
validator beside the known-good installed ones, and refuses a sha256 not
in the approved list, an installed blob that is not the known-good one, a
missing blob, a blob npu-objdump cannot read and a blob N4's validator
fails. The output checks and the timing ratios run on made-up values.
Nothing here touches the NPU.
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
    path = REPO / "scripts" / "n4_device_run.py"
    spec = importlib.util.spec_from_file_location("n4_device_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["n4_device_run"] = module
    spec.loader.exec_module(module)
    return module


run = _load()
SMALL = run.n3_validate.Model(
    (run.n3_validate.Port((1, 16, 8, 8), "f16", "input"),),
    (run.n3_validate.Port((1, 16, 8, 8), "f16", "output"),),
)
MODELS = {run.NETWORK: SMALL, run.LAYER: SMALL}
INSTALLED = [n for n, b in run.BLOBS.items() if b.installed]
NEW = [n for n, b in run.BLOBS.items() if not b.installed]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def objdump() -> Path:
    return find_tool("npu-objdump")


@pytest.fixture(scope="module")
def emitted(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    out = tmp_path_factory.mktemp("n4d") / "conv.blob"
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
    for name in run.BLOBS:
        found[name] = tmp_path / f"{name}.blob"
        found[name].write_bytes(emitted)
    return found


def guard(
    blobs: dict[str, Path],
    objdump: Path,
    approved: list[str] | None = None,
    known: dict[str, str | None] | None = None,
) -> Any:
    if approved is None:
        approved = [sha(blobs[n]).upper() for n in NEW]
    if known is None:
        known = {m: sha(blobs[INSTALLED[0]]) for m in (run.NETWORK, run.LAYER)}
    return run.guard_blobs(blobs, approved, known, objdump, MODELS)


def test_the_blobs_and_the_order() -> None:
    assert INSTALLED == ["resnet_installed", "mb_conv_installed"]
    assert NEW == [
        "resnet_one_tile",
        "resnet_native_t1",
        "mb_conv_native_t3",
        "resnet_native_t3",
    ]
    # Installed, the reference, the program writer's least to most new,
    # installed again.
    assert [name for _, name in run.ORDER] == INSTALLED + NEW + INSTALLED
    assert run.ORDER[0][0].endswith("_before") and run.ORDER[-1][0].endswith("_after")
    assert len(run.SEEDS) >= 3
    assert run.BLOBS["resnet_one_tile"].default.name == "resnet_block.tiles1.blob"
    assert run.BLOBS["mb_conv_native_t3"].member == run.LAYER
    assert run.MODELS[run.NETWORK].inputs[0].element == "f32"


def test_approved_valid_blobs_pass(objdump: Path, blobs: dict[str, Path]) -> None:
    result = guard(blobs, objdump)
    assert result.passed, result.reasons
    assert set(result.validation) == set(run.BLOBS)
    assert all(e["ok"] for e in result.validation.values())
    # N4's validator: its checks are N3's and N4's.
    checks = next(iter(result.validation.values()))["checks"]
    assert {"barrier_order", "per_tile_tasks", "intermediates"} <= set(checks)


def test_an_unapproved_blob_is_refused(objdump: Path, blobs: dict[str, Path]) -> None:
    data = bytearray(blobs["resnet_native_t3"].read_bytes())
    data[-1] ^= 0x01  # in the zero padding after the ELF: a different sha256
    blobs["resnet_native_t3"].write_bytes(bytes(data))
    result = guard(blobs, objdump, approved=[sha(blobs["resnet_one_tile"])])
    assert not result.passed
    assert not result.checks["resnet_native_t3_sha256_approved"]
    assert result.checks["resnet_one_tile_sha256_approved"]


def test_an_installed_blob_that_is_not_known_good_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    good = sha(blobs["resnet_installed"])
    result = guard(blobs, objdump, known={run.NETWORK: good, run.LAYER: "f" * 64})
    assert result.checks["resnet_installed_is_known_good"]
    assert not result.checks["mb_conv_installed_is_known_good"]
    result = guard(blobs, objdump, known={run.NETWORK: None, run.LAYER: good})
    assert not result.checks["resnet_installed_is_known_good"]


def test_a_missing_blob_is_refused(
    objdump: Path, blobs: dict[str, Path], tmp_path: Path
) -> None:
    blobs["resnet_one_tile"] = tmp_path / "absent.blob"
    result = guard(blobs, objdump, approved=[])
    assert not result.passed and not result.checks["blobs_exist"]


def test_a_blob_that_does_not_decode_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    blobs["mb_conv_native_t3"].write_bytes(
        blobs["mb_conv_native_t3"].read_bytes()[:2048]
    )
    result = guard(blobs, objdump)
    assert not result.passed
    assert not result.checks["mb_conv_native_t3_decodes_whole"]


def test_a_blob_the_validator_fails_is_refused(
    objdump: Path, blobs: dict[str, Path]
) -> None:
    doc = run.n3_validate.decode(blobs["resnet_native_t1"], objdump)
    barrier = next(
        s for s in doc["inventory"]["sections"] if s["name"] == "program.managedBarrier"
    )
    data = bytearray(blobs["resnet_native_t1"].read_bytes())
    data[barrier["offset"] + 24 + 4] += 1  # barrier 1's producer count
    blobs["resnet_native_t1"].write_bytes(bytes(data))
    result = guard(blobs, objdump)
    assert not result.passed
    assert result.checks["resnet_native_t1_decodes_whole"]
    assert not result.checks["resnet_native_t1_validator_passes"]
    assert any("barrier_counts" in r for r in result.reasons)


def prepared(bound: np.ndarray) -> dict[str, Any]:
    bounds = {
        seed: [
            SimpleNamespace(value=bound, error=np.full_like(bound, 0.01), discrete=None)
        ]
        for seed in run.SEEDS
    }
    one = run.n0_device_run.Prepared(["x"], {}, bounds, ["y"])
    return {run.NETWORK: one, run.LAYER: one}


def outputs(**by_label: np.ndarray) -> dict[Any, Any]:
    """Every label's output, ``a`` unless named."""
    a = np.array([1.0, 2.0], dtype=np.float16)
    found: dict[tuple[str, int], Any] = {}
    for seed in run.SEEDS:
        for label, _ in run.ORDER:
            found[(label, seed)] = [by_label.get(label, a).copy()]
    return found


def test_the_checks_hold_on_equal_outputs() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    required, recorded = run.checks_of(run.evaluate(outputs(), prepared(value)))
    assert set(required) == {"all_within_tolerance", "installed_runs_agree"} | set(
        run.PREDICTED
    )
    assert set(recorded) == set(run.OBSERVED)
    assert all(required.values()) and all(recorded.values())


def test_the_prediction_is_the_pass_rule() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    near = np.array([1.0, 2.001], dtype=np.float16)
    per_seed = run.evaluate(
        outputs(resnet_native_t3=near, mb_conv_native_t3=near), prepared(value)
    )
    required, _ = run.checks_of(per_seed)
    assert required["all_within_tolerance"] and required["installed_runs_agree"]
    assert not required["mb_conv_native_t3_equals_installed"]
    assert not required["resnet_native_t3_equals_native_t1"]
    assert required["resnet_native_t3_and_installed_within_tolerance"]
    seed = per_seed[str(run.SEEDS[0])]
    assert seed["max_abs"]["mb_conv_native_t3_minus_installed"][0] > 0
    # Intel's one-tile reference may differ bit for bit: recorded only.
    required, recorded = run.checks_of(
        run.evaluate(outputs(resnet_one_tile=near), prepared(value))
    )
    assert all(required.values())
    assert not recorded["resnet_native_t1_equals_one_tile"]
    assert not recorded["resnet_one_tile_equals_installed"]


def test_an_output_outside_tolerance_and_installed_runs_that_differ_fail() -> None:
    pytest.importorskip("onnx")
    value = np.array([1.0, 2.0], dtype=np.float64)
    far = np.array([1.0, 3.0], dtype=np.float16)
    required, _ = run.checks_of(
        run.evaluate(outputs(resnet_native_t1=far), prepared(value))
    )
    assert not required["all_within_tolerance"]
    assert required["installed_runs_agree"]
    assert not required["resnet_native_t1_and_one_tile_within_tolerance"]
    near = np.array([1.0, 2.001], dtype=np.float16)
    required, _ = run.checks_of(
        run.evaluate(outputs(mb_conv_installed_after=near), prepared(value))
    )
    assert not required["installed_runs_agree"]


def test_timing_gives_the_three_ratios() -> None:
    runs = [
        {"label": "mb_conv_installed_before", "device_us_median": 150.0},
        {"label": "mb_conv_installed_after", "device_us_median": 154.0},
        {"label": "mb_conv_native_t3", "device_us_median": 304.0},
        {"label": "resnet_installed_before", "device_us_median": 44.0},
        {"label": "resnet_installed_after", "device_us_median": 46.0},
        {"label": "resnet_native_t1", "device_us_median": 50.0},
        {"label": "resnet_native_t3", "device_us_median": 55.0},
    ]
    ratios = run.timing(runs)["ratios"]
    mb = ratios["mb_conv_native_t3_over_installed"]
    assert mb["value"] == pytest.approx(2.0) and mb["in_bracket"] is False
    t1 = ratios["resnet_native_t1_over_installed"]
    assert t1["value"] == pytest.approx(50.0 / 45.0) and t1["in_bracket"] is True
    t3 = ratios["resnet_native_t3_over_native_t1"]
    assert t3["value"] == pytest.approx(1.1) and t3["bracket"] == [0.8, 1.5]
    assert run.timing([])["ratios"]["resnet_native_t3_over_native_t1"] == {
        "value": None,
        "bracket": [0.8, 1.5],
        "in_bracket": None,
    }


def test_the_plan_runs_in_the_order(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    from npu_compile import device

    try:
        device.npu_run_command(tmp_path / "a.blob", {}, tmp_path)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"npu-run is not built: {exc}")
    blobs = {name: tmp_path / f"{name}.blob" for name in run.BLOBS}
    ready = {
        member: run.n0_device_run.Prepared(
            ["x"],
            {s: {"x": tmp_path / f"{member}{s}.npy"} for s in run.SEEDS},
            {},
            ["y"],
        )
        for member in (run.NETWORK, run.LAYER)
    }
    steps = run.plan(blobs, ready, tmp_path)
    assert len(steps) == len(run.ORDER) * len(run.SEEDS)
    assert [label for label, *_ in steps[:: len(run.SEEDS)]] == [
        label for label, _ in run.ORDER
    ]
    for label, seed, blob, _, command in steps:
        name = dict(run.ORDER)[label]
        assert command[1] == str(blob) == str(blobs[name])
        member = run.BLOBS[name].member
        assert str(tmp_path / f"{member}{seed}.npy") in " ".join(command)
        assert "--timeout-ms" in command and "--setup-timeout-ms" in command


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
    # The installed blobs are not P4's either: the conv blob is N3's.
    assert "resnet_installed_is_known_good" in err
    assert "resnet_native_t3_sha256_approved" in err
    assert "nothing was run on the device" in err
    assert not (tmp_path / "work").exists()


def test_main_is_refused_off_windows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run.sys, "platform", "linux")
    with pytest.raises(OSError, match="Windows only"):
        run.require_windows()
    code = run.main(["--approved", "0" * 64, "--work", "unused", "--dry-run"])
    assert code == run.EXIT_REFUSED
    assert "Windows only" in capsys.readouterr().err
