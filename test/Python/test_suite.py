# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The model suite: every member imports, verifies and agrees (marked `suite`).

Each member of `models/suite.json` is read from the hash checked cache that
`scripts/fetch_suite.py` fills, imported (so verified through `npu-opt`),
and its reference result compared with onnxruntime's within the derived
tolerance. `scripts/suite_agreement.py` records the same comparison in
`experiments/p3/agreement.json`; this test keeps it true.

Every member is also compiled offline for the NPU 5010 by this project's
pipeline (import, `--npu-o0`, `npu-translate`, then the Intel compiler with
npu-compile's pins), which needs no NPU: the CI half of P4's whole suite run,
whose device half is `scripts/npu_agreement.py --suite`. Where the OpenVINO
wheel has no NPU compiler (Linux, D-0075) that test skips, naming the
library; a compiler that loads and refuses a member fails.

Skipped, with the reason, when the cache has not been fetched; failed when a
cached file's hash is not the manifest's. `npu-opt` and `npu-translate` are
found by `conftest.find_tool`, so ``NPU_REQUIRE_TOOLS=1`` turns a missing
build into a failure. CI's suite job fetches the cache and runs these.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import find_tool
from npu_frontend import agreement, import_model
from npu_frontend.mapping_cases import seeded_inputs
from npu_suite import manifest as suite

pytestmark = pytest.mark.suite

MEMBERS = list(suite.members(suite.load_manifest()))
INPUT_SEED = 20261223


@pytest.fixture(autouse=True)
def npu_opt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPU_OPT", str(find_tool("npu-opt")))


def _cached(member: suite.Member) -> Any:
    cache = suite.cache_root()
    path = member.onnx_path(cache)
    if not path.is_file():
        pytest.skip(
            f"the suite cache has no {path.name} (looked in {path.parent}); run "
            "python -I scripts/fetch_suite.py with requirements-suite.txt installed"
        )
    return suite.load_verified(member, cache)


@pytest.fixture(scope="module")
def openvino_core() -> Any:
    ov = pytest.importorskip("openvino")
    return ov.Core()


@pytest.mark.parametrize("member", MEMBERS, ids=lambda member: member.name)
def test_member_compiles_offline_for_5010(
    member: suite.Member,
    openvino_core: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("NPU_TRANSLATE", str(find_tool("npu-translate")))
    from npu_compile.pipeline import CompilerUnavailableError, build_ir, compile_blob

    model = _cached(member)
    ir = build_ir(model, tmp_path, member.name)
    # The IR is what OpenVINO reads before its compiler sees it.
    openvino_core.read_model(str(ir.xml))
    try:
        blob = compile_blob(openvino_core, ir.xml, offline=True, repeats=0)
    except CompilerUnavailableError as exc:
        if sys.platform == "win32":
            raise
        pytest.skip(f"this OpenVINO wheel has no NPU compiler (D-0075): {exc}")
    assert blob.data, f"{member.name}: the compiler returned an empty blob"


@pytest.mark.parametrize("member", MEMBERS, ids=lambda member: member.name)
def test_member_imports_and_agrees(member: suite.Member) -> None:
    model = _cached(member)
    imported = import_model(model)
    assert imported.op_counts()
    for result in agreement.compare(model, imported, seeded_inputs(model, INPUT_SEED)):
        assert result.passed, result


def test_synthetic_export_reproduces_the_manifest(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """One PyTorch export, redone here, gives the pinned hash: the export
    is deterministic on this toolchain, which the manifest's hashes assume."""
    pytest.importorskip(
        "torch", reason="the export stack of requirements-suite.txt is not installed"
    )
    from npu_suite import synthetic

    (member,) = [m for m in MEMBERS if m.name == "resnet_block"]
    directory = tmp_path_factory.mktemp("export")
    path = synthetic.generate_model("resnet_block", directory)
    import onnx

    digest = suite.save_canonical(onnx.load(str(path)), directory / "canonical.onnx")
    assert digest == member.export_sha256
