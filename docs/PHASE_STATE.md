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
pushed. The local half of the gate is met; the CI half waits on publishing the
LLVM package and pushing the branch.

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
| CI skeleton | Written. The `build-and-test` steps were replayed locally against the packaged LLVM (below) and pass. Not yet run on GitHub: nothing is pushed and the release does not exist. |
| LLVM package for CI | **Built, not published.** `C:\dev\llvm-pkg\llvm-23.1.8-msvc-x64.zip`, 1,029,893,053 bytes (under the 2 GiB asset limit), sha256 `c2dea0fdde0385a33e7d1bef37e00522a3eb89370f5654646930f6f362768ced`, with the local profile path redacted from its manifest. Prefix `C:\dev\llvm-install`, 3.7 GB. |
| CI replay against the package | **Verified.** Extracted to `C:\dev\llvm-ci`, sha256 checked, MSVC environment imported through vswhere as `ci.yml` does (which picks the Build Tools' own CMake 3.31.6 and Ninja 1.12.1), `build-ci` configured against `C:/dev/llvm-ci/lib/cmake/mlir` with the packaged relocatable `llvm-lit.py`: 7 discovered, 7 passed, 0 failed, 0 unsupported. |
| The P0 ADRs, from 0015 | Done: 0015, 0016, 0017. |
| Verify offline NPU compile | Verified on the laptop (blob identical to the on-device compile). The proof on a machine with no NPU is the CI `python` job. |
| `check-npu` green locally and in CI | Locally green in both build directories. CI not yet run. |
| Versions recorded | Done for the toolchain and the NPU; the probe writes them as JSON. |

Python gates at the same tip: dash lint clean, its self test 8 of 8, `reuse
lint` compliant, ruff and black clean, mypy clean, pytest 6 passed (including
the on-device probe test), `scripts/probe_npu.py` and `--offline` both pass.

## Open questions for the owner

1. Publish the LLVM package:

   ```
   gh release create toolchain-llvm-23.1.8-msvc --title "LLVM 23.1.8, MSVC" ^
     --notes-file C:\dev\llvm-pkg\llvm-23.1.8-msvc-x64.zip.manifest.json ^
     C:\dev\llvm-pkg\llvm-23.1.8-msvc-x64.zip C:\dev\llvm-pkg\llvm-23.1.8-msvc-x64.zip.sha256
   ```

   Until then `build-and-test` is red by design.
2. Push the branch so the three CI jobs run, then open the P0 pull request.
3. Whether WSL2 can reach the NPU (spec Section 3) was not checked: WSL is not
   installed and the design does not need it.
4. The Level Zero header licences and versions (spec Section 3) belong to P1,
   which is the first phase to include them.

## Next command

After the release exists and the branch is pushed, watch the run:

```
gh run watch --repo Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU
```

Locally, inside `vcvars64.bat`:

```
cmake -G Ninja -S C:/dev/npu-mlir -B C:/dev/npu-mlir/build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe -DPython_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build C:/dev/npu-mlir/build --target check-npu
```
