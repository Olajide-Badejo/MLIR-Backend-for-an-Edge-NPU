# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Compiling and running P7's models on the NPU, every wait under a timeout.

A blob is compiled from this project's IR with npu-compile's pins and the
compiler type the caller names: PLUGIN offline for platform 5010 (ADR 0034)
or DRIVER on the device (it cannot compile offline). It runs through
OpenVINO's NPU plugin, whose outputs equal npu-run's bitwise (P1). Every
`wait_for` has `WAIT_MS`; a request that does not finish raises
`DeviceTimeout` and nothing is done to the device.
"""

from __future__ import annotations

import io
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from npu_compile import pins
from npu_compile.device import DeviceTimeout
from npu_compile.pipeline import Blob, compile_blob

WAIT_MS: Final[int] = 10_000
COMPILER_TYPES: Final[tuple[str, ...]] = ("PLUGIN", "DRIVER")


def compile_ir(
    core: Any, xml: Path, compiler_type: str, *, profiling: bool = False
) -> Blob:
    """One blob of the IR at `xml`, with the pins and `compiler_type`."""
    if compiler_type not in COMPILER_TYPES:
        raise ValueError(
            f"compiler type {compiler_type!r} is not one of {COMPILER_TYPES}"
        )
    extra = {"PERF_COUNT": "YES"} if profiling else None
    return compile_blob(
        core,
        xml,
        offline=compiler_type == "PLUGIN",
        compiler_type=compiler_type,
        repeats=0,
        extra_config=extra,
    )


def compiler_version(core: Any, compiler_type: str) -> Any:
    try:
        return core.get_property(
            "NPU", "NPU_COMPILER_VERSION", {"NPU_COMPILER_TYPE": compiler_type}
        )
    except Exception as exc:  # noqa: BLE001 - recorded, never hidden
        return {"unavailable": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"}


@dataclass
class Runner:
    """A blob imported on the NPU."""

    core: Any
    blob: bytes
    profiling: bool = False

    def __post_init__(self) -> None:
        config = {"PERF_COUNT": "YES"} if self.profiling else {}
        self.compiled = self.core.import_model(io.BytesIO(self.blob), "NPU", config)

    def _wait(self, request: Any) -> None:
        if not request.wait_for(WAIT_MS):
            raise DeviceTimeout(f"no answer from the NPU within {WAIT_MS} ms")

    @staticmethod
    def _outputs(request: Any, count: int) -> list[np.ndarray]:
        return [
            np.array(request.get_output_tensor(i).data, copy=True) for i in range(count)
        ]

    def run(self, feed: Sequence[np.ndarray]) -> list[np.ndarray]:
        request = self.compiled.create_infer_request()
        request.start_async(list(feed))
        self._wait(request)
        return self._outputs(request, len(self.compiled.outputs))

    def run_all(
        self, feeds: Iterable[Sequence[np.ndarray]], in_flight: int = 4
    ) -> Iterator[list[np.ndarray]]:
        """The outputs of every feed, in order, `in_flight` requests at a time."""
        count = len(self.compiled.outputs)
        free = deque(self.compiled.create_infer_request() for _ in range(in_flight))
        pending: deque[Any] = deque()
        for feed in feeds:
            if not free:
                request = pending.popleft()
                self._wait(request)
                yield self._outputs(request, count)
                free.append(request)
            request = free.popleft()
            request.start_async(list(feed))
            pending.append(request)
        while pending:
            request = pending.popleft()
            self._wait(request)
            yield self._outputs(request, count)

    def profile(
        self, feed: Sequence[np.ndarray], runs: int = 3
    ) -> list[dict[str, Any]]:
        """Each layer's name, type, unit and median time over `runs` fresh
        requests (a request repeats its first profile, D-0076)."""
        if not self.profiling:
            raise ValueError("profile() needs a blob compiled with PERF_COUNT=YES")
        samples = []
        for _ in range(runs):
            request = self.compiled.create_infer_request()
            request.start_async(list(feed))
            self._wait(request)
            samples.append({p.node_name: p for p in request.get_profiling_info()})
        layers = []
        for name, info in samples[0].items():
            times = [
                s[name].real_time.total_seconds() * 1e6 for s in samples if name in s
            ]
            layers.append(
                {
                    "name": name,
                    "layer_type": info.node_type,
                    "exec_type": info.exec_type,
                    "real_time_us_median": float(np.median(times)),
                }
            )
        return layers


def environment(core: Any, compiler_type: str) -> dict[str, Any]:
    """The versions every P7 result records, both compilers' included."""
    from npu_compile.pipeline import environment as compile_environment

    env = compile_environment(core, compiler_type)
    env["compiler_versions"] = {t: compiler_version(core, t) for t in COMPILER_TYPES}
    env["pins"] = {
        "compiler_type": compiler_type,
        "platform": pins.PLATFORM if compiler_type == "PLUGIN" else "the device",
        "inference_precision_hint": pins.INFERENCE_PRECISION,
        "performance_hint": pins.PERFORMANCE_HINT,
    }
    return env
