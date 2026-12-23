<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# MLIR Backend for an Edge NPU

**Release 3.0.0 is being rebuilt from scratch for a real target: the Intel NPU
(architecture 5010) in a Panther Lake laptop.** The project owns the ONNX
frontend, its own MLIR dialects and passes, a Level Zero runtime and the
measurement; Intel's NPU compiler generates the native code from OpenVINO IR. Nothing in this tree is finished yet, and no performance number
is claimed until it is measured and committed.

**Current phase: P4 is done, at its stop point: it works end to end on real
hardware.** All 38 models of the suite are imported from ONNX, lowered
through this project's `npu` and `ovir` dialects, serialized to OpenVINO IR,
compiled by Intel's compiler for the NPU 5010 and run on it, bitwise alike
through this project's Level Zero runtime and OpenVINO, within a tolerance
derived from the NPU's measured arithmetic (`experiments/p4/README.md`).
See [`docs/PHASE_STATE.md`](docs/PHASE_STATE.md) for where the work stands.

The repository was renamed from `MLIR-Backend-for-a-Simulated-Edge-NPU` to
`MLIR-Backend-for-an-Edge-NPU`. GitHub redirects the old address.

## Earlier releases

The simulated machine lines are complete and stay reachable:

- [`v1.0.0`](https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/tree/v1.0.0),
  the first simulated edge NPU backend (branch `v1`).
- [`v2.0.0`](https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/tree/v2.0.0),
  the rebuilt simulated NPU with its ISA, binary format, simulator and cycle
  cost model (branch `v2`, commit e1a94d3). P14, its unfinished INT8 phase, is
  on `phase/p14-int8` and is not part of the tag.

## Building

Native Windows, no WSL. The full instructions, with exact versions, are in
[`docs/BUILD.md`](docs/BUILD.md). In short, inside a Visual Studio 2022 x64
developer prompt, with LLVM and MLIR 23.1.8 built once at
`C:\dev\llvm-project\build`:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release ^
  -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir ^
  -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe ^
  -DPython_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build build --target check-npu
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\probe_npu.py
```

The repository must live at a path with no spaces (`C:\dev\npu-mlir`), because
lit and FileCheck do not support them.

## Licence

MIT, see [`LICENSE`](LICENSE). Files derived from the LLVM standalone example
keep their Apache-2.0 WITH LLVM-exception licence; every file carries SPDX tags
and `reuse lint` is clean.
