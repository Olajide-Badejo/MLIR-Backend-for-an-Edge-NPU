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
`main` at e1a94d3; its first commit, 0f25cf1, removes the v2 tree. Pushed up to
857e261. The local half of the gate is met; the CI half waits on the commits
after 857e261 being pushed and run.

## Gate (spec Section 18, P0 row)

| Clause | Status |
|---|---|
| Toolchain installed and recorded | Done: versions in `docs/BUILD.md`. |
| LLVM pinned and built | Done: `llvmorg-23.1.8` (ADR 0015), built at `C:\dev\llvm-project\build` with the configure line in `docs/BUILD.md`. |
| `v2` branch; v2 tree removed | Done: `v2` and `v2.0.0` at e1a94d3; tree removed in 0f25cf1. |
| Scaffold | Done: `CMakeLists.txt`, `include/`, `lib/`, `tools/npu-opt`, `test/`, `unittests/`. |
| lit on Windows | **Verified.** `check-npu` against the LLVM build tree: 7 discovered, 7 passed, 0 failed, 0 unsupported. |
| GoogleTest | **Verified.** The 4 cases of `NPURegistrationTests` run inside `check-npu` through `test/Unit`. |
| Python bindings | **Verified.** `test/Bindings/import-mlir.py` imports `mlir.ir` from the LLVM tree's `python_packages/mlir_core` (the test checks the import path) and round trips a module. |
| CI skeleton | Pushed at 857e261 and run (51205942782, see below). The `build-and-test` steps were also replayed locally against the packaged LLVM and pass. |
| LLVM package for CI | **Published** as release `toolchain-llvm-23.1.8-msvc` (zip digest matches). `C:\dev\llvm-pkg\llvm-23.1.8-msvc-x64.zip`, 1,029,893,053 bytes (under the 2 GiB asset limit), sha256 `c2dea0fdde0385a33e7d1bef37e00522a3eb89370f5654646930f6f362768ced`, with the local profile path redacted from its manifest. Prefix `C:\dev\llvm-install`, 3.7 GB. |
| CI replay against the package | **Verified.** Extracted to `C:\dev\llvm-ci`, sha256 checked, MSVC environment imported through vswhere as `ci.yml` does (which picks the Build Tools' own CMake 3.31.6 and Ninja 1.12.1), `build-ci` configured against `C:/dev/llvm-ci/lib/cmake/mlir` with the packaged relocatable `llvm-lit.py`: 7 discovered, 7 passed, 0 failed, 0 unsupported. |
| The P0 ADRs, from 0015 | Done: 0015, 0016, 0017. |
| Verify offline NPU compile | **Verified on a machine with no NPU:** CI run 51205942782, `python (windows-latest)`, available devices `['CPU']`, offline probe pass. On Linux the openvino 2026.5.1 wheel ships no NPU compiler (D-0075); the probe now reports `compiler-unavailable` there and the test skips with the library named. Windows is CI's offline proof (ADR 0016). |
| `check-npu` green locally and in CI | Locally green in both build directories. CI run 51205942782: `lint` green, `python (windows-latest)` green, `python (ubuntu-latest)` red on D-0075 (fixed in fba1413, not yet pushed), `build-and-test` first red only because the release did not exist; the release now exists and that job was re-run by the owner. |
| Versions recorded | Done for the toolchain and the NPU; the probe writes them as JSON. |

Python gates at the current tip: dash lint clean, its self test 8 of 8,
`reuse lint` compliant, ruff and black clean, mypy clean, pytest 8 passed
(including the on-device probe test), `scripts/probe_npu.py` and `--offline`
both pass.

## Open questions for the owner

1. Push the commits after 857e261 (the D-0075 fix and the action bumps) and
   check that run is green on all four jobs, then open the P0 pull request.
2. Confirm the re-run of `build-and-test` in 51205942782 against the published
   release.
3. Whether WSL2 can reach the NPU (spec Section 3) was not checked: WSL is not
   installed and the design does not need it.
4. The Level Zero header licences and versions (spec Section 3) belong to P1,
   which is the first phase to include them.

## Next command

After the next push, watch the run:

```
gh run watch --repo Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU
```

Locally, inside `vcvars64.bat`:

```
cmake -G Ninja -S C:/dev/npu-mlir -B C:/dev/npu-mlir/build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe -DPython_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build C:/dev/npu-mlir/build --target check-npu
```
