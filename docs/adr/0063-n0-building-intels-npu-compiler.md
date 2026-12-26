<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 63. N0: building Intel's NPU compiler from its public sources

- **Status:** Accepted (2026-12-25, after Stage C)
- **Date:** 2026-12-25
- **Phase:** N0, Option 2 (after release 3.0.0)
- **Diataxis type:** explanation

## Context

N0 is the first gate of Option 2 (spec Section 19): build Intel's NPU
compiler (`openvinotoolkit/npu_compiler`, Apache-2.0) from source on this
laptop, compile one convolution with it, and show that the result matches
what the installed compiler produces. The target is the PLUGIN compiler,
`openvino_intel_npu_compiler.dll` in the OpenVINO 2026.5.1 wheel (ADR
0034), which reports `NPU_COMPILER_VERSION` 524293.

Before anything is built, the brief asks for the exact source revisions
that produce that DLL, established with evidence, the build route, and
estimates of disk, time and memory.

## How the revisions were established

Intel publishes the installed DLL together with its PDB. OpenVINO's own
build downloads it: at tag `2026.5.1` (ab249a03430),
`src/plugins/intel_npu/cmake/download_compiler_libs.cmake` pins the
PLUGIN compiler as version 8.5.0, commit `a6ffbea`, package
`npu_compiler_vcl_windows_2026-8_5_0-a6ffbea.zip` from
`storage.openvinotoolkit.org`, sha256 `9f8f2a50...b085b1`. The download
matched that sha256. Its DLL is the installed DLL: the two files differ
only in their Authenticode signatures (both valid, Intel), the images
without the certificate table and checksum have the same sha256, and the
PDB's GUID, `{C9E1C43F-3A3A-4002-A284-9F64FEC1B28D}`, is the one the
installed DLL names.

The PDB was built with `/ZH:SHA_256`, so it records the SHA-256 of every
source file that went into the DLL: 9,744 files. Each public tree was
checked against those hashes file by file, with CRLF or LF line ends
(`scripts/n0_pin_evidence.py`, result `experiments/n0/pin-evidence.json`).
The PDB also records each compilation's command line, which is where the
compiler, the flags and the defines below come from.

| Component | Revision | How it was established | Files identical |
|---|---|---|---|
| The installed compiler | `npu_compiler` a6ffbeaded9b79319325eb920a191e3a044e1212, an Intel internal commit | the DLL's ProductVersion `2026.5.0-1-88f8c6bf7c4-a6ffbeaded9`; the full hash stored beside `add_compiler_hash.cpp` and written into every blob's `CompilerHash` section (it is in this project's blobs); the OpenVINO 2026.5.1 pin; the package's `build_manifest.json`. GitHub has no such commit in the public repository | not public |
| `openvinotoolkit/npu_compiler` | 2504676f126743605ce9551f23d108775e32e262 (`develop`, "2026.5.1 Update Content", PR #440, 2026-12-04) | the public content drop for 2026.5.1; the closest of every public revision by the file hashes | 3,314 of 3,350 |
| `intel-staging/npu-compiler-llvm` | 980c1ca33aad7bda278934cbb1e03268b92cf64e | `llvm_version` 23.0.0.980c1ca33aa in the manifest; the submodule pin of 2504676 | 1,856 of 1,856 |
| `openvinotoolkit/openvino` | 88f8c6bf7c46bb2e3b3fc6c6c357a030a43c780c (2026-09-30) | `openvino_sha` and version 2026.5.0.1 in the manifest; the OpenVINO version string inside the DLL; `validation/openvino_config.json` of 2504676 | 2,138 of 2,138 (521 absolute, 1,617 trimmed paths) |
| `openvinotoolkit/npu_compiler_elf` | 5f0cf383811c2481fac8799b31bbe88d83e1562d | the submodule pin of 2504676 | 24 of 53 |
| `intel/npu-nn-cost-model` | 0b0a40984147c15ed85fdc19d087f64afb9b176b ("UD44_v2", 2026-12-03) | the best of every public revision by the file hashes; the submodule pin of 2504676, 13b2a659a495, matches 35 of 271 | 265 of 271 |
| oneTBB | 2021.13.3 | `tbb_version` in the manifest; OpenVINO 88f8c6bf7c46 downloads `oneapi-tbb-2021.13.3-vs2022-win.zip` | not compared (Intel used an internal package of the same version) |
| OpenVINO submodules | the gitlinks of 88f8c6bf7c46 | every OpenVINO thirdparty file in the PDB (flatbuffers, nlohmann json, ittapi, pugixml, xbyak) is identical | included above |

The data the DLL embeds is public too: all 1,042 prebuilt SHAVE kernels
of 2504676 (Git LFS, 222 of them for `5000xx`) and every cost model and
strategy cache the public CMake embeds (`vpu_5_1.vpunn`,
`vpu_5_1.cachebin`, `npu50xx_precomputed_strategy.ptc` and 13 more) are
in the installed DLL byte for byte.

**The exact source of the installed compiler is not public.** The 36
npu_compiler files that differ from 2504676 match no public revision.
Twelve are cosmetic (another copyright year range, one more blank line).
Thirteen keep the public file's line structure, so whatever differs does
not move code between lines. Eleven differ in code: the PDB maps code to
lines that are blank or comments in the public file. They are
`compiler.cpp`, `dma.cpp` and `nce_cluster_task.cpp` (VPUIP ops),
`nce_invariant.cpp`, `sparsity.cpp`, VPUIP `utils.hpp`,
`performance_metrics_utils.hpp`, `model_preprocessor.cpp`,
`compilation_options.cpp`, `options_mapper.cpp` and `llvm_to_binary.cpp`.
Intel compiled every npu_compiler, cost model and ELF file with
`-DINTEL_EMBARGO_NPU5 -DINTEL_EMBARGO_NPU5020 -DINTEL_EMBARGO_NPU6`, and the
public tree contains no code that reads those macros. The likely reading
is that embargoed code was removed from the public drop; which platforms
the removed code serves cannot be seen. In the ELF library, many of the 29
differing files match a public revision from before a commit titled
"revert clang-format", which points to formatting; 16 match none. The six
cost model files that differ include the device type headers
(`types17.h`, `dpu_types.h`).

The compiler version 524293 is `ZE_MAKE_VERSION(8, 5)`, (8 << 16) | 5,
from `NPU_COMPILER_VERSION_MAJOR` and `_MINOR` in
`src/vpux_compiler/include/vpux/compiler/version.hpp`; the DRIVER
compiler's 524290 is 8.2.

## Decision

### What is built

- **Sources:** the revisions in the table, under `C:\dev\n0\src`, with
  CRLF line ends as Intel's checkout had (every hash above matches the
  CRLF form). npu_compiler at 2504676 with its submodules at their pins,
  except the cost model at 0b0a4098, which the file hashes show Intel
  used. The LFS objects under `sw_runtime_kernels` are fetched.
- **Route:** what Intel's build did. The PDB's object paths
  (`OpenVINO\build-R-OC\build-modules\NPU-Compiler\...`) and defines
  (`OPENVINO_STATIC_LIBRARY`) show npu_compiler built as an OpenVINO
  extra module (`OPENVINO_EXTRA_MODULES`) of a static OpenVINO
  (`BUILD_SHARED_LIBS=OFF`), with LLVM and MLIR built in the same tree
  (npu_compiler's `thirdparty/CMakeLists.txt` adds the fork with
  `add_subdirectory`). The configure line follows npu_compiler's own
  Windows workflow (`.github/workflows/job_build_cid.yml`) with
  `BUILD_COMPILER_FOR_DRIVER=OFF`, which is the CiP (compiler in plugin)
  build, and `ENABLE_INTEL_NPU_COMPILER=OFF` so that OpenVINO does not
  download the prebuilt compiler. Release, Ninja, static CRT (`/MT`,
  OpenVINO's `mt.runtime.win32.toolchain.cmake`), `/Qspectre` and
  `ENABLE_PDB_IN_RELEASE=ON`, because Intel's command lines carry
  `-MT -Qspectre -Zi`. `ENABLE_QSPECTRE=ON` alone adds nothing: OpenVINO's
  condition for it, `CMAKE_CXX_COMPILER_ID STREQUAL MSVC`, compares with
  the variable `MSVC`, whose value is `1`, and is false. The first LLVM
  build ran without the flag and was stopped and redone with `/Qspectre`
  in `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`. The LLVM targets build first,
  then OpenVINO and the compiler.
- **Products:** `openvino_intel_npu_compiler.dll` (the PLUGIN compiler),
  `openvino_intel_npu_compiler_loader.dll`,
  `openvino_intel_npu_vm_runtime.dll`, and the command line tools
  `vpux-opt` and `vpux-translate`. OpenVINO's `compile_tool` is not
  needed.
- **Not reproduced, recorded instead:** Intel built with Visual Studio 18
  Enterprise, MSVC 14.51.36231 (cl 19.51.36246), and the Windows SDK
  10.0.26100.0; this laptop has Visual Studio 2022 Build Tools, MSVC
  14.44.35207, and the same SDK. Installing Visual Studio 18 needs
  administrator rights, so it is not done. Intel linked through the
  OneCore toolchain (`onecoreuap.toolchain.cmake`, OneCoreUap.lib); this
  build uses the static CRT toolchain alone, which compiles with the same
  `/MT` and differs only in the import libraries. The embargo defines are
  not passed, since the public tree has no code that reads them.

### How the self-built compiler is used (Stage C)

The NPU plugin loads `openvino_intel_npu_compiler_loader.dll` from the
directory of `openvino.dll`, and the loader loads
`openvino_intel_npu_compiler.dll` from its own directory (OpenVINO
88f8c6bf7c46 `vcl_api.cpp`, npu_compiler `vcl_compiler_loader.cpp`). The
installed OpenVINO is never touched: a copy of the installed `openvino`
Python package goes under `C:\dev\n0`, its compiler DLL is replaced with
the self-built one, and Python is pointed at the copy with `PYTHONPATH`.
The runtime, the NPU plugin and the loader are then the installed files
byte for byte, so the compilation differs from the installed one only in
the compiler library. A control run of the same copy with the installed
DLL must reproduce the installed blob.

With the NPU present, the plugin hands every compiled blob to the driver
(`zeGraphCreate` in `PluginCompilerAdapter::compile`) and initializes the
graph on the device (`CompiledModel`, while `NPU_CREATE_EXECUTOR` is 1),
even for an offline compile. A self-built blob that is not byte identical
must not reach the device, so the copies run with the NPU hidden from the
process: `ZE_ENABLE_ALT_DRIVERS`, the Level Zero loader's development
switch (honoured by `ze_loader.dll` 1.29.0 in System32), names a driver
path that does not exist, the loader finds no driver, and the plugin
compiles with no device ("Only exports are available"). Each process
records the modules it loaded; `npu_level_zero_umd.dll` is loaded in the
normal process and absent from every hidden one. A fourth run, the
installed package with the NPU hidden, shows that hiding it does not
change the blob.

Every blob carries the compiler's git commit in its `CompilerHash`
section, so a blob from 2504676 cannot be byte identical to one from
a6ffbea: at least those 40 characters differ. Stage C predicts the
difference before comparing.

### Estimates (16 cores, 31.5 GB of RAM, a 2 GB page file)

| Quantity | Estimate | Basis |
|---|---|---|
| Disk | 60 to 120 GB peak, of which sources and downloads about 8 GB | about 2,100 npu_compiler, 1,900 LLVM and MLIR and 2,100 OpenVINO translation units with `/Zi`, the static libraries duplicating the objects, the 1.7 GB final PDB |
| Time | 5 to 9 hours | LLVM and MLIR at 8 jobs, then OpenVINO and npu_compiler at 6 jobs; npu_compiler's MLIR translation units take 30 s to several minutes each |
| Peak RAM | about 24 GB while compiling, 10 to 16 GB for the final link | 6 jobs of up to 4 GB each; the commit limit is 33.5 GB, so jobs drop if a compiler runs out of heap |

The brief's stop conditions do not hold: every revision is established,
with the gap between the public and the shipped source measured; nothing
needs a system-wide install or administrator rights (OpenVINO downloads
its TBB package into its own tree); and the disk estimate is under 200 GB.
The one judgment here is that a measured gap is not an unestablished
revision. N0 builds the closest public sources because N1 and N2 would
use those same sources, and only the blob comparison can say whether the
gap reaches a single convolution on the 5010.

## Result

**The route is viable.** The self-built PLUGIN compiler reproduces the
installed compiler's blob for `mb_conv_c64_h56_k3_f16` (IR from npu-compile
at `-O0`, offline for the 5010, the pinned configuration) apart from the
compiler's own commit id (`experiments/n0/reproduce.json`):

- Both blobs are 118,913 bytes with the same 45 sections. They differ in
  38 bytes, all in `info.compiler.hash`: `a6ffbeaded9b...` against
  `2504676f1267...`, two 40 character strings that differ in 38 places.
  Every other byte is identical.
- The control (the installed DLL from the copied package, the NPU hidden)
  and the installed package with the NPU hidden each give the installed
  blob byte for byte. Every compile was repeated three times and was
  deterministic.
- The prediction (`experiments/predictions/n0-blob-reproduction.md`,
  committed at 3dfc9eb before the comparison) said: control identical,
  same size, 1 to 40 differing bytes, all in `info.compiler.hash`. It is
  confirmed on every count.
- Nothing self-built ran on the NPU. The brief allows a self-built blob on
  the device only when it is byte identical to the installed compiler's;
  this one is not, by the 38 bytes. The self-built compiler's process
  never loaded the NPU driver (`npu_level_zero_umd.dll`).

So for this convolution neither the source gap (eleven npu_compiler files
whose code differs from Intel's, six cost model files, the ELF library)
nor the toolchain (MSVC 14.44 against 14.51, no OneCore toolchain) reaches
the blob. The difference is fully explained, which is the brief's
definition of a viable route.

### The build as it ran

| Quantity | Estimate | Measured (`experiments/n0/build.json`) |
|---|---|---|
| Disk | 60 to 120 GB | 44 GB under `C:\dev\n0`: build tree 29.1 GB, sources and products 10.3 GB, Stage A's download 2.1 GB |
| Time | 5 to 9 hours | about 75 minutes of building (configure 1 min, LLVM and MLIR 25 min at 8 jobs, the compiler about 50 min, the links and tools 1 min); 2 hours of wall clock with the dead ends below |
| Peak memory | about 24 GB compiling, 10 to 16 GB for the link | committed memory up to 33.4 GB of the 34.3 GB limit, of which about 21 GB is the rest of the laptop; one compiler process 9.2 GB; the full PDB link passed a 14.5 GB working set |

The estimate of time was too high and the one of memory too low. Three
things differ from the plan, none of them in code generation:

- **`/Qspectre`.** `ENABLE_QSPECTRE=ON` adds nothing (D-0102), so the first
  LLVM build (21 minutes) ran without it and was redone with the flag in
  `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`.
- **The cost model data units.** `cost_model_data_6_1.cpp` includes a
  generated 188 MB array and took 9.2 GB in one compiler process
  (D-0103). With other jobs beside it the build reached the commit limit
  at 8, 6, 4 and 3 jobs (a sampler named this unit at 3 jobs), so the four
  such units were built one at a time. A watchdog stopped Ninja whenever
  committed memory came within 2.5 GB of the limit, five times in all
  with the link below; Ninja resumed each time.
- **The final links.** The full PDB merge of the compiler DLL passed a
  14.5 GB working set with 2.4 GB of RAM left and was stopped (D-0103).
  The final links ran with `_LINK_=/DEBUG:FASTLINK` instead, which keeps
  `/OPT:REF /OPT:ICF` and the code and leaves the debug types in the
  object files. The DLL is 108,761,600 bytes against the installed one's
  100,927,240 (which includes its signature); the size gap is not
  explained here and did not reach the blob.

### The release line

Option 2 releases on the 3.x line, not as 4.0.0: the owner's decision at
N0 (2026-12-25), because the backend is additive and opt-in and nothing
in 3.0.0 breaks. The minor number is assigned when an N phase is
released.

## Consequences

- Option 2 rests on sources that are not exactly what Intel ships: the
  public tree lacks embargoed code in at least eleven files. For one
  FP16 convolution on the 5010 that gap does not reach the blob; for other
  models, platforms or options it is untested, and any finding of N1 or
  later that depends on those files has to be checked against blobs from
  the installed compiler.
- A self-built blob can never be byte identical to an installed one,
  because each carries its compiler's commit. Running one on the NPU needs
  a decision the brief leaves to the orchestrator and the owner, for
  example on the evidence that the driver does not read
  `info.compiler.hash`.
- N1 can read the self-built compiler's sources and run `vpux-opt` and
  `vpux-translate` knowing that, for this convolution, they are the code
  that produced the installed blob.
- The evidence script and the build record rerun from the clones, so the
  table and the build can be redone for a later OpenVINO release.

## Addendum (2026-12-26): Device run

The owner approved running the self-built blob for
`mb_conv_c64_h56_k3_f16` on the NPU once, attended, and it ran on
2026-12-26 (`scripts/n0_device_run.py` at de284d7,
`experiments/n0/device-run.json`). The prediction
(`experiments/predictions/n0-device-run.md`, committed at 3b14266 before
the run) is confirmed on every count:

- the guard passed before any device contact: the installed blob is the
  one of `experiments/p4/suite_o0.json`, the two blobs have the same size
  and section table, and the 38 differing bytes all lie in
  `info.compiler.hash`;
- npu-run ran the installed blob, the self-built blob and the installed
  blob again on three seeded inputs (seeds 20261223 to 20261225), nine
  calls with no timeout or failure;
- for every input the self-built output is byte equal to the installed
  output, the two installed runs agree byte for byte, and the installed
  output is within the derived FP16 tolerance of the reference
  interpreter (worst ratio 0.187).

So the driver does not treat a blob differently for the commit in
`info.compiler.hash`, at least for this blob and driver
(`npu_level_zero_umd.dll` 32.0.100.4841): the N0 gate, "a self-built
blob runs and matches the driver-built output", is met. The second
consequence above is answered for this blob only. The approval covered
this one blob; every later N phase blob needs its own approval before it
runs on the device.
