<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-23.

## Current phase

**P0, foundations, release 3.0.0.** Branch `phase/v3-p0-foundations`, cut from
`main` at e1a94d3; its first commit, 0f25cf1, removes the v2 tree. Nothing is
pushed until the phase is reviewed.

## Gate (spec Section 18, P0 row)

| Clause | Status |
|---|---|
| Toolchain installed and recorded | Done: versions in `docs/BUILD.md`. |
| LLVM pinned and built | Pinned at `llvmorg-23.1.8` (ADR 0015). Build in progress on the laptop at the time of writing. |
| `v2` branch; v2 tree removed | Done: `v2` and `v2.0.0` at e1a94d3; tree removed in 0f25cf1. |
| Scaffold | Done: `CMakeLists.txt`, `include/`, `lib/`, `tools/npu-opt`, `test/`, `unittests/`. |
| lit on Windows | Written; not yet run, because it needs the LLVM build. |
| CI skeleton | Written (`.github/workflows/ci.yml`); not yet run, because nothing is pushed. `build-and-test` needs the LLVM release asset. |
| The P0 ADRs, from 0015 | Done: 0015, 0016, 0017. |
| Verify offline NPU compile | Verified on the laptop (blob identical to the on-device compile). The proof on a machine with no NPU is the CI `python` job. |
| Verify the Python bindings | Test written (`test/Bindings/import-mlir.py`); runs in `check-npu` once LLVM is built. |
| `check-npu` green locally and in CI | Not yet. |
| Versions recorded | Done for the toolchain and the NPU; the probe writes them as JSON. |

## Open questions for the owner

1. Publish the LLVM package: run `scripts/package-llvm.ps1` after the build and
   create the release `toolchain-llvm-23.1.8-msvc` (`docs/BUILD.md`, step 6).
   Until then `build-and-test` is red by design.
2. The old `[Unreleased]` heading in `CHANGELOG.md` holds the v2 entries that
   shipped as `v2.0.0`. It was left as written; renaming it to a `[2.0.0]`
   heading is the owner's call.
3. Whether WSL2 can reach the NPU (spec Section 3) was not checked: WSL is not
   installed and the design does not need it.
4. The Level Zero header licences and versions (spec Section 3) belong to P1,
   which is the first phase to include them.

## Next command

When `C:\dev\llvm-build.done` exists, inside `vcvars64.bat`:

```
cmake -G Ninja -S C:/dev/npu-mlir -B C:/dev/npu-mlir/build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build C:/dev/npu-mlir/build --target check-npu
```
