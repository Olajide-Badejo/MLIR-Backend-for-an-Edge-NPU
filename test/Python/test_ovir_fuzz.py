# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The serializer fuzz test (spec Section 7).

Random ovir modules from ``npu_compile.ovir_fuzz``, under fixed seeds, go
through ``npu-translate --ovir-to-ir``. Every one must either serialize to
IR that OpenVINO's ``read_model`` reads with the ports the function declares,
or be refused by the verifier or the serializer with a diagnostic, exit 1
and no files written. A crash, a hang, another exit code, a refusal with no
reason, IR that OpenVINO refuses or reads with other ports: each fails the
test with the seed that reproduces it.

``NPU_OVIR_FUZZ_CASES`` sets the number of seeds (default 300, CI's);
``NPU_OVIR_FUZZ_FIRST`` the first. A failing seed reproduces with
``python -c "from npu_compile import ovir_fuzz; print(ovir_fuzz.generate(N).text)"``.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO, find_tool

sys.path.insert(0, str(REPO / "python"))

from npu_compile import ovir_fuzz  # noqa: E402

CASES = int(os.environ.get("NPU_OVIR_FUZZ_CASES", "300"))
FIRST = int(os.environ.get("NPU_OVIR_FUZZ_FIRST", "0"))


@pytest.fixture(scope="module")
def translate() -> Path:
    return find_tool("npu-translate")


@pytest.fixture(scope="module")
def read_model() -> Any:
    ov = pytest.importorskip("openvino")
    core = ov.Core()

    def read(xml: Path, weights: Path) -> Any:
        return core.read_model(model=str(xml), weights=str(weights))

    return read


def test_the_generator_is_reproducible() -> None:
    for seed in range(50):
        assert ovir_fuzz.generate(seed).text == ovir_fuzz.generate(seed).text


def test_the_generator_reaches_every_op_and_every_breakage() -> None:
    ops: set[str] = set()
    mutations: set[str] = set()
    for seed in range(CASES):
        case = ovir_fuzz.generate(seed)
        ops.update(case.ops)
        if case.mutation:
            mutations.add(case.mutation.split()[0])
    assert ops == set(ovir_fuzz.OPS)
    assert mutations == set(ovir_fuzz.OP_MUTATIONS) | set(ovir_fuzz.MODULE_MUTATIONS)


def test_fuzz_the_serializer(translate: Path, read_model: Any, tmp_path: Path) -> None:
    outcomes: Counter[str] = Counter()
    serialized_ops: set[str] = set()
    failures: list[str] = []
    for seed in range(FIRST, FIRST + CASES):
        case = ovir_fuzz.generate(seed)
        outcome = ovir_fuzz.run(case, translate, tmp_path, read_model)
        if outcome.kind == "failed":
            failures.append(
                f"seed {seed} ({case.mutation or 'unbroken'}): {outcome.detail}\n"
                + outcome.stderr[-1500:]
            )
            continue
        if outcome.kind == "serialized":
            serialized_ops.update(case.ops)
            outcomes[
                "serialized" if case.mutation is None else "serialized broken"
            ] += 1
        else:
            outcomes["refused: " + outcome.detail] += 1
    refused = sum(v for k, v in outcomes.items() if k.startswith("refused"))
    print(
        f"{CASES} cases from seed {FIRST}: {outcomes['serialized']} serialized, "
        f"{outcomes['serialized broken']} broken and still serialized, {refused} refused"
    )
    for key, count in sorted(outcomes.items(), key=lambda kv: -kv[1]):
        print(f"  {count:5d}  {key}")
    assert not failures, f"{len(failures)} failures:\n" + "\n".join(failures[:10])
    # Both sides must be reached, and every op must serialize at least once.
    assert outcomes["serialized"] > CASES // 4
    assert refused > CASES // 10
    if CASES >= 300:
        assert serialized_ops == set(ovir_fuzz.OPS)
