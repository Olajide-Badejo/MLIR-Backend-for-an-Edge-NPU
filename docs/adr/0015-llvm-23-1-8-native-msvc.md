<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 15. Pin upstream LLVM `llvmorg-23.1.8`, built natively with MSVC, not Intel's LLVM fork

- **Status:** Accepted
- **Date:** 2026-12-22
- **Phase:** P0, release 3.0.0
- **Diataxis type:** explanation

## Context

Release 3.0.0 is an out of tree MLIR project that targets the Intel NPU 5010
in the owner's laptop (spec Sections 0.1 and 3). It links against a build of
LLVM and MLIR rather than vendoring one, so P0 has to choose which LLVM, how
it is built, and on what. ADRs 0001 to 0014 belong to v2, whose pin was
`llvmorg-22.1.8` on Linux; none of that carries over.

Three facts constrain the choice.

1. **The machine is native Windows.** The NPU is driven through the Windows
   driver (32.0.100.4841). WSL is not installed and the design does not need
   it (spec Section 3). A Linux LLVM would therefore be useless to the tools
   that have to run beside the device.
2. **Option 1 never links Intel's compiler.** The hand-off to Intel's NPU
   compiler is OpenVINO IR, a public, versioned file format (spec Section 4,
   choice 1). The compiler runs inside OpenVINO's NPU plugin or the driver,
   in another library, and is reached through the OpenVINO API.
3. **Option 2 does not link it either.** Section 19's native code generation
   exchanges MLIR with Intel's compiler as text or bytecode files; the two are
   never in one process.

Intel's NPU compiler (`openvinotoolkit/npu_compiler`) builds on its own fork of
LLVM, `intel/npu-plugin-llvm`, at a revision Intel chooses and moves on its own
schedule. Both repositories exist publicly as of 2026-12-22. Which upstream
revision the fork currently tracks was not established here and nothing below
depends on it.

On 2026-12-22 the newest stable upstream release was `llvmorg-23.1.8`, the
eighth patch release of the 23 line; the 24 line had only its `llvmorg-24-init`
tag, no release candidate (checked with `git ls-remote` that day).

## Decision

**Pin upstream `llvmorg-23.1.8`, built once on the laptop with MSVC**, Release
with assertions, MLIR enabled, host target only, MLIR Python bindings on, and
`LLVM_INSTALL_UTILS` and `LLVM_INSTALL_GTEST` on so that an install prefix can
serve CI (ADR 0016). The exact configure line is in [`docs/BUILD.md`](../BUILD.md):

```
cmake -G Ninja -S C:/dev/llvm-project/llvm -B C:/dev/llvm-project/build
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=host
  -DLLVM_INSTALL_UTILS=ON -DLLVM_INSTALL_GTEST=ON
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DPython3_EXECUTABLE=C:/dev/venvs/mlir-build/Scripts/python.exe
  -DPython_EXECUTABLE=C:/dev/venvs/mlir-build/Scripts/python.exe
  -DLLVM_PARALLEL_COMPILE_JOBS=12 -DLLVM_PARALLEL_LINK_JOBS=2
  -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DCMAKE_INSTALL_PREFIX=C:/dev/llvm-install
```

The choices inside it, each for a reason:

- **MSVC (Build Tools 2022, toolset 14.44), not clang-cl.** The Windows
  OpenVINO libraries this project will load are MSVC built (the NPU plugin
  imports `MSVCP140.dll` and `VCRUNTIME140.dll`), MSVC is what GitHub's
  Windows runners provide, and it needs nothing beyond the Build Tools
  install.
- **Release with assertions.** Assertions catch misuse of MLIR APIs during
  development at a modest speed cost. The project builds Release to match the
  C++ runtime (`docs/BUILD.md`).
- **Host target only.** This project emits no LLVM machine code; the native
  code comes from Intel's compiler. Building other backends would cost build
  time and disk for nothing.
- **Python bindings on.** The spec's P0 row asks for them to be verified, and
  the frontend work of P3 can use them. They are built for Python 3.12, which
  pins the project's Python to 3.12 too.
- **`LLVM_PARALLEL_LINK_JOBS=2`.** Static MLIR tool links take several
  gigabytes each and the laptop has 31.5 GB.
- **zlib, zstd and libxml2 off.** None is needed, and each would be a system
  dependency to find on Windows and to reproduce on a runner.

**Not Intel's fork.** It is rejected for 3.0.0 for these reasons:

1. Facts 2 and 3 mean there is no ABI to match: this project and Intel's
   compiler never share a process, so sharing an LLVM buys nothing.
2. An upstream release tag is reproducible, documented and supported by the
   standalone example this project's build follows. A fork revision moves when
   Intel moves it and carries patches this project would have to understand.
3. Upstream MLIR is what the rest of the ecosystem, and the reader of this
   project, knows. Intel's internal dialects (IE, VPU, VPUIP) are Option 2's
   concern and are reached as files, not as linked code.

## Consequences

- One LLVM build, hours long, on the laptop. CI never rebuilds it; it
  downloads an install prefix packaged from this build (ADR 0016).
- The project is pinned to Python 3.12 by the bindings.
- The bindings build is sensitive to which Python CMake finds. Both
  `Python3_EXECUTABLE` and `Python_EXECUTABLE` must name the 3.12 venv, or the
  `Python_` lookup can pick another installed Python and nanobind builds the
  extensions for it; `docs/BUILD.md` records the trap and the stale cache
  entries to delete.
- **Risk for Option 2:** MLIR text and bytecode written by upstream 23.1.8 may
  not parse in Intel's fork, or the reverse, if the two have drifted. That is
  a question for gate N0 of Section 19, to be answered by trying it, and a
  reason to prefer the textual format with explicit dialect versions when the
  time comes. It does not affect Option 1.
- Moving the pin later is a new ADR, a rebuild, and a republished CI package
  under a new release tag.
