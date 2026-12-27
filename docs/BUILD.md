<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Building on Windows

*Diataxis type: how-to.*

Release 3.1.0 builds natively on Windows with MSVC. There is no WSL step and
nothing here depends on it: the NPU is driven through the Windows driver. The
versions below are the ones this project was set up with on 2026-12-22.

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Windows | 11 Home, build 26300 | |
| Visual Studio Build Tools 2022 | 17.14 (Developer Command Prompt v17.14.47), MSVC toolset 14.44.35207, compiler 19.44.35230, Windows SDK 10.0.26100 | The "Desktop development with C++" workload. VS Code is an editor only; the compiler, linker and SDK come from the Build Tools. |
| CMake | 4.5.2 | 3.28 or newer is required. |
| Ninja | 1.13.2 | |
| Git | 2.56.1 | `core.autocrlf=false`; `.gitattributes` decides line endings. |
| GitHub CLI | 2.108.0 | Only for publishing the LLVM package. |
| Python | 3.12.10 | Exactly 3.12: the MLIR Python bindings are built for one minor version. |
| Intel NPU driver | 32.0.100.4841 | Only for running on the device; offline compilation needs none. |

**The repository must be at a path with no spaces.** lit and FileCheck do not
support them. This project uses `C:\dev\npu-mlir` and the LLVM tree at
`C:\dev\llvm-project`.

Every command below runs inside the MSVC x64 environment. Either open "x64
Native Tools Command Prompt for VS 2022", or call the environment script first:

```
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```

## 1. LLVM and MLIR 23.1.8

There are two routes. The quick one is the package CI uses, published as a
release asset (section 1a, minutes). The other builds LLVM from source
(section 1b, hours, once); it is the one the package was made from, and
the one that gives the MLIR Python bindings test a Python to run under.

### 1a. The published package

The release `toolchain-llvm-23.1.8-msvc` holds `llvm-23.1.8-msvc-x64.zip`
(about 1 GB) and its SHA-256. In a Command Prompt, with Git's `curl` or
the one in System32:

```
mkdir C:\dev\llvm-download
cd C:\dev\llvm-download
curl -sSL -O https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/releases/download/toolchain-llvm-23.1.8-msvc/llvm-23.1.8-msvc-x64.zip
curl -sSL -O https://github.com/Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU/releases/download/toolchain-llvm-23.1.8-msvc/llvm-23.1.8-msvc-x64.zip.sha256
certutil -hashfile llvm-23.1.8-msvc-x64.zip SHA256
type llvm-23.1.8-msvc-x64.zip.sha256
```

The two hashes must be the same; if they are not, delete the zip and do
not use it. (`gh release download toolchain-llvm-23.1.8-msvc --repo
Olajide-Badejo/MLIR-Backend-for-an-Edge-NPU --pattern
"llvm-23.1.8-msvc-x64.zip*"` fetches the same two files.) Then extract
it with the `tar` that ships with Windows, which reads zip files (Git
Bash's `tar` does not):

```
mkdir C:\dev\llvm-ci
C:\Windows\System32\tar.exe -x -f llvm-23.1.8-msvc-x64.zip -C C:\dev\llvm-ci
```

The archive has no top directory, so `C:\dev\llvm-ci\lib\cmake\mlir\
MLIRConfig.cmake` must now exist, and `C:\dev\llvm-ci\npu-mlir-toolchain.json`
says what was packaged. In section 3 pass
`-DMLIR_DIR=C:/dev/llvm-ci/lib/cmake/mlir`. lit comes from the package's
`bin\llvm-lit.py`. The package has no Python bindings for the project's
venv, so the bindings test in `test/Bindings` reports UNSUPPORTED, which
lit prints and does not count as a failure.

### 1b. Built from source, once

The pin and the reasons for it are in [ADR 0015](adr/0015-llvm-23-1-8-native-msvc.md).
The source is a shallow clone of the upstream tag:

```
git clone --depth 1 --branch llvmorg-23.1.8 https://github.com/llvm/llvm-project.git C:\dev\llvm-project
```

The MLIR Python bindings need a Python with their build requirements. A
separate venv keeps them apart from the project's:

```
py -3.12 -m venv C:\dev\venvs\mlir-build
C:\dev\venvs\mlir-build\Scripts\python -m pip install -r C:\dev\llvm-project\mlir\python\requirements.txt
```

The configure line used for this project, verbatim (the full script, which
also runs the build and writes `C:\dev\llvm-build.done` on success, is
`C:\dev\llvm-build.cmd`):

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

(In a `.cmd` file each line but the last ends in `^`.) Then:

```
ninja -C C:/dev/llvm-project/build
```

`LLVM_PARALLEL_LINK_JOBS=2` is there because a static MLIR tool link takes
several gigabytes, and the laptop has 31.5 GB. The build has about 6000 steps
and takes hours, once.

### Known issue: FindPython has two prefixes, and nanobind caches the wrong one

CMake's FindPython modules come in two spellings, `Python3_*` and `Python_*`,
and LLVM's configure uses both. Setting only `-DPython3_EXECUTABLE` left the
`Python_` lookup free, and on this laptop it found
`%LOCALAPPDATA%/Python/pythoncore-3.15-64`. nanobind then built
the MLIR Python extension modules for CPython 3.15 (`cp315`), and the stub
generation step failed when it tried to import them from the 3.12 venv.

The fix is to pass **both** variables, naming the same interpreter, as the
configure line above does. On a build directory that was already configured
with the wrong interpreter that is not enough: delete the cached `NB_SUFFIX`,
`NB_SUFFIX_S` and `_Python_RUNTIME_LIBRARY_RELEASE` entries from
`C:/dev/llvm-project/build/CMakeCache.txt` (or the whole cache) before
reconfiguring, because they keep the 3.15 values otherwise.

To check the result, `python -c "from mlir import ir"` with the venv's Python
and `PYTHONPATH=C:/dev/llvm-project/build/tools/mlir/python_packages/mlir_core`
must succeed.

## 2. The project's Python environment

```
cd C:\dev\npu-mlir
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
```

`.venv` is gitignored. `requirements-lock.txt` pins the whole closure of
the build, the tests, the linters and the measurement scripts.

Exporting the model suite needs PyTorch and the other export tools, which
`requirements-suite.txt` pins (with the CPU wheel index). They go into a
second venv, the suite venv, used only to fetch and export the suite
(section 7) and for the scripts that read the quantization images:

```
py -3.12 -m venv C:\dev\venvs\npu-suite
C:\dev\venvs\npu-suite\Scripts\python -m pip install -r requirements-suite.txt
```

## 3. Configure, build and test the project

With the source build of section 1b (with the package of section 1a,
`-DMLIR_DIR=C:/dev/llvm-ci/lib/cmake/mlir` instead). The two Python paths
name the venv of section 2 in this checkout; a checkout at another path
names its own:

```
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release ^
  -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir ^
  -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe ^
  -DPython_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe
cmake --build build
cmake --build build --target check-npu
```

- This project looks up only `Python3_EXECUTABLE`, for lit and the bindings
  test, and builds no Python extension, so the two prefix trap above cannot
  bite here. `Python_EXECUTABLE` is passed as well so that both lookups agree
  if a later phase adds one, and configure stops if the two name different
  interpreters.
- **Build type must be Release** to match the LLVM build. A Debug build of this
  project links the debug C++ runtime against an LLVM built with the release
  runtime, and MSVC refuses the mix (`_ITERATOR_DEBUG_LEVEL` and
  `RuntimeLibrary` mismatches).
- `check-npu` runs lit over `test/`. That covers the `npu-opt` smoke tests,
  the `npu-objdump` tests on the committed blob in `test/ObjDump`, the
  MLIR Python bindings test in `test/Bindings`, and, through the nested suite
  in `test/Unit`, every GoogleTest binary under `build/unittests`. lit comes
  from the LLVM build tree (`build/bin/llvm-lit.py`, or the package's
  `bin\llvm-lit.py`) and FileCheck from its `bin` directory.
- On Windows lit runs RUN lines with its internal shell, since there is no
  bash. Pipes, redirections, `not` and `env` work; shell builtins do not.
- Configure stops if the LLVM was built with the Python bindings and they
  cannot be found, and stops if no GoogleTest is found. Pass
  `-DNPU_ENABLE_UNITTESTS=OFF` to build without the unit tests on purpose.
- `compile_commands.json` is written to `build/` for editors and clangd.

A single GoogleTest binary can also be run directly:

```
build\unittests\Registration\NPURegistrationTests.exe
```

## 4. Python checks

```
.venv\Scripts\python -m pytest
bash scripts/dash-lint.sh
bash scripts/dash-lint.sh --self-test
.venv\Scripts\reuse lint
.venv\Scripts\ruff check .
.venv\Scripts\black --check .
.venv\Scripts\mypy
```

pytest prints every skip with its reason. Tests marked `npu` need the device
and are skipped, visibly, where OpenVINO sees no NPU. `bash` is Git Bash.
Two tests of `test_gates_red.py` skip until the dialect references have
been generated in the build tree, as CI does:
`cmake --build build --target npu-dialect-doc` (it rewrites
`docs/DIALECT_REFERENCE.md` and `docs/OVIR_REFERENCE.md`, which must come
out unchanged). The suite tests skip, each naming the member, until the
suite is fetched (section 7).

## 5. The NPU probe

```
.venv\Scripts\python scripts\probe_npu.py --json probe_npu.json
.venv\Scripts\python scripts\probe_npu.py --offline --json probe_offline.json
```

The first records the OpenVINO version, the NPU's properties and the OS,
compiles a small convolution for the NPU, checks it against the CPU under a
derived error bound, exports the blob and summarises its ELF sections. The
second compiles for NPU platform 5010 without using the device
(`NPU_PLATFORM=5010`, `NPU_COMPILER_TYPE=PLUGIN`); it is what CI runs. See
[ADR 0016](adr/0016-ci-prebuilt-llvm-and-offline-npu-compile.md).

## 6. The runtime tools, the oracle and the profile cross-check (P1)

The build in section 3 also produces `build/bin/npu-run.exe` and
`build/bin/npu-objdump.exe`. `docs/RUNTIME.md` has their command lines and
JSON schemas. Neither links a Level Zero library: npu-run loads
`ze_loader.dll` from System32 at run time (ADR 0018), so it builds on a
machine with no NPU and exits 2 there; npu-objdump needs no device at all.

```
build\bin\npu-run.exe --info
build\bin\npu-objdump.exe test\ObjDump\Inputs\probe_conv.blob
build\bin\npu-run.exe test\ObjDump\Inputs\probe_conv.blob --zero-inputs --iterations 20 --json run.json
```

The oracle compiles four reference models, runs each blob through OpenVINO
and through npu-run (5 sessions of 10 runs each by default), and compares
the outputs bit for bit and run to run (ADR 0021). The cross-check profiles
the same `PERF_COUNT` blob with both tools and compares layer by layer.
Both need the NPU; both exit 0 on agreement, 1 on disagreement and 2 when
the environment cannot run them.

```
.venv\Scripts\python scripts\oracle_run.py --json experiments\p1\oracle.json
.venv\Scripts\python scripts\profile_crosscheck.py --samples 20 --json experiments\p1\profile_crosscheck.json
```

`oracle_run.py --inject-flip` flips one bit of npu-run's output before the
comparison and must exit 1: it is how to see the gate go red. `--models`
selects models, `--work DIR` keeps the blobs and outputs.

The pytest suite finds the tools in `build/bin`, or in `NPU_TOOLS_DIR`.
Where they are not built their tests skip with the path looked at;
`NPU_REQUIRE_TOOLS=1`, which CI's build-and-test job sets, makes that a
failure. The npu-objdump fuzz test runs 400 cases per blob;
`NPU_FUZZ_CASES=5000` runs a longer campaign.

No device hang or timeout has happened in P1, so there is no recovery
procedure here yet. If npu-run ever exits 3 or 4, record the command, the
JSON report and the time, and do not reset or reconfigure the device from
a script; spec Section 9 says the procedure is written here the first time
it is needed.

## 7. npu-compile and the NPU agreement run (P4)

The build also produces `build/bin/npu-translate.exe`, the OpenVINO IR
serializer. `npu-compile` is the Python driver over the whole pipeline;
[PIPELINE.md](PIPELINE.md) has its options and its manifest.

```
cd python
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\lenet.onnx --out-dir %TEMP%\npu-compile-lenet --mode both
cd ..
.venv\Scripts\python scripts\npu_agreement.py
```

Both need the fetched suite: first, with the suite venv of section 2,

```
C:\dev\venvs\npu-suite\Scripts\python -I scripts\fetch_suite.py --group synthetic
```

which exports the synthetic members into `.suite-cache` (gitignored; set
`NPU_SUITE_CACHE` to put it elsewhere) and checks each against the hash
`models/suite.json` pins. `--only lenet` exports one member; with no
option it exports all 38, which downloads the trained members' weights.
The 26 microbenchmarks are generated with `onnx` alone, so
`.venv\Scripts\python -I scripts\fetch_suite.py --group microbenchmarks`
works from the project venv too; the synthetic and trained members need
the suite venv's PyTorch.

The npu-compile line compiles offline and on the device and says whether
the blobs are byte identical. The last runs P4 part A's members on the
NPU and writes `experiments/p4/part-a.json`. One member on its own, with
the result written where you name it:

```
.venv\Scripts\python scripts\npu_agreement.py --suite --members lenet --json out\lenet.json --work out\agree
```

Part B's runs, each on the NPU, each writing under `experiments/p4`:

```
.venv\Scripts\python scripts\accumulation_study.py
.venv\Scripts\python scripts\npu_kernel_error.py
.venv\Scripts\python scripts\npu_agreement.py --suite
.venv\Scripts\python scripts\qdq_profile.py
```

The suite run needs the whole fetched suite and takes about 10 minutes;
it also writes the law 2 evidence under `experiments/reachability`. Run
each from a clean tree: the files record the commit and whether the tree
was dirty, and the tests that read them refuse a dirty one. The serializer
fuzz test runs 300 seeds; `NPU_OVIR_FUZZ_CASES=10000` runs a longer
campaign. The suite tests (`pytest -m suite test/Python/test_suite.py`, in a
venv with `requirements-suite.txt`) also
compile every member offline for the NPU 5010 and need `npu-translate`
beside `npu-opt` in `NPU_TOOLS_DIR`.

## 8. Publishing the LLVM package for CI

CI does not build LLVM. It downloads the release asset
`llvm-23.1.8-msvc-x64.zip` from the GitHub release
`toolchain-llvm-23.1.8-msvc`. After the LLVM build in step 1 has finished:

```
powershell -ExecutionPolicy Bypass -File scripts\package-llvm.ps1
gh release create toolchain-llvm-23.1.8-msvc --title "LLVM 23.1.8, MSVC" ^
  --notes-file C:\dev\llvm-23.1.8-msvc-x64.zip.manifest.json ^
  C:\dev\llvm-23.1.8-msvc-x64.zip C:\dev\llvm-23.1.8-msvc-x64.zip.sha256
```

The script installs the build tree into `C:\dev\llvm-install`, adds a
relocatable `bin\llvm-lit.py`, checks the prefix holds what the project needs,
and writes the archive and its SHA-256. GitHub refuses assets of 2 GiB or
more, and the script fails if the archive is over that.

## 9. pre-commit (optional)

`.pre-commit-config.yaml` runs the same checks on commit. pre-commit is not in
the lock file; install it into the venv if wanted. The local hooks need Git
Bash and the venv's `reuse` on `PATH`.
