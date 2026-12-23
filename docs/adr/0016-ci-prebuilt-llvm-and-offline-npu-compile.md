<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 16. CI uses a prebuilt LLVM release asset and compiles NPU blobs offline

- **Status:** Accepted
- **Date:** 2026-12-22
- **Phase:** P0, release 3.0.0
- **Diataxis type:** explanation

## Context

Section 17 of the spec requires GitHub-hosted runners to build the compiler and
run every test that does not need an NPU, with LLVM built once and cached so CI
never rebuilds it, and asks P0 to verify whether NPU blobs can be compiled
offline. Hosted runners have no NPU.

v2 built LLVM into a container image on GHCR. That does not transfer: the 3.0.0
toolchain is native Windows and MSVC (ADR 0015), and Windows containers on
hosted runners are a poor fit for a multi-gigabyte toolchain. Building LLVM and
MLIR on a hosted Windows runner takes hours per run, which no cache makes
reliable.

## Decision

### LLVM comes from a release asset

The LLVM build on the laptop is installed into a prefix and published as the
asset `llvm-23.1.8-msvc-x64.zip`, with its `.sha256`, on the GitHub release
`toolchain-llvm-23.1.8-msvc` of this repository. `scripts/package-llvm.ps1`
produces both; the owner, or the orchestrating session, runs it and publishes.
The `build-and-test` job downloads the asset with `gh release download`,
checks the SHA-256, extracts it to `C:\llvm`, configures with
`MLIR_DIR=C:/llvm/lib/cmake/mlir`, builds, and runs `check-npu`.

Two details make an install prefix enough:

- `LLVM_INSTALL_UTILS` and `LLVM_INSTALL_GTEST` were on in the LLVM configure,
  so FileCheck, `not`, `count`, `llvm_gtest` and its headers are installed.
- An install prefix carries no `llvm-lit`: it lives in the build tree and hard
  codes the source tree's path. The packaging script copies lit's sources from
  the same LLVM checkout into `share/llvm-lit` and writes a relocatable
  `bin/llvm-lit.py`, which is the path `LLVMConfig.cmake` already names as the
  default external lit for such an install. The project then finds it without
  an extra flag.

**When the asset is missing, the job fails.** It is never turned into a skip,
because a green `build-and-test` that built nothing is the outcome this job
exists to rule out.

### NPU blobs are compiled offline in CI

The `python` job runs pytest on `windows-latest` and `ubuntu-latest`, and that
includes `test_offline_compile_for_platform_5010`, which runs
`scripts/probe_npu.py --offline`: compile a small convolution for the NPU with

| Property | Value |
|---|---|
| `NPU_PLATFORM` (`ov::intel_npu::platform`) | `5010` |
| `NPU_COMPILER_TYPE` (`ov::intel_npu::compiler_type`) | `PLUGIN` |

then export the blob and check its ELF header and section table.

What was measured on the laptop on 2026-12-22, OpenVINO 2026.5.1, NPU driver
32.0.100.4841, with a 3x3 convolution model:

- `NPU_PLATFORM` accepts both `5010` and `NPU5010`; the two give byte identical
  blobs. A bogus value fails compilation.
- With `NPU_COMPILER_TYPE=PLUGIN`, the compiler shipped in the openvino wheel
  (`openvino_intel_npu_compiler.dll`), the offline blob is **byte identical**
  to the blob a default on-device compile produces (default type
  `PREFER_PLUGIN`): the probe model's blob has the same SHA-256 both ways.
- `NPU_PLATFORM=4000` with `PLUGIN` also compiles, on a machine whose NPU is
  5010, and gives a different blob. So the plugin compiler honours the platform
  and does not consult the device to compile.
- With `NPU_COMPILER_TYPE=DRIVER`, the compiler inside the NPU driver, platforms
  4000 and 3720 fail with "Could not find a valid NPU device for the provided
  configuration". The driver compiler needs the device, which is why CI pins
  `PLUGIN`. For platform 5010 on this laptop the driver compiler works but its
  blob differs from the plugin compiler's (2203 of 41089 bytes differ).

That was strong evidence, not proof: the laptop has an NPU, so "does not need
the device" was inferred from the platform 4000 result. The proof had to come
from a hosted runner, which has none.

**Verified on windows-latest, CI run 51205942782 (2026-12-23).** The runner's
OpenVINO saw only `['CPU']`; the offline probe compiled for platform 5010,
exported the blob, and its checks `elf_magic` and `elf_parses` were true,
result pass. Offline compilation works with no NPU present, and Section 17's
offline clause is answered yes for Windows.

**Not possible on Linux with the pip wheel.** The same run failed on
ubuntu-latest: the openvino 2026.5.1 Linux x86_64 wheel
(`openvino-2026.5.1-23908-cp312-cp312-manylinux_2_28_x86_64.whl`, sha256
`e5861b1d6cc8ad19...`) ships `libopenvino_intel_npu_plugin.so` and no NPU
compiler or compiler loader, while the Windows wheel ships
`openvino_intel_npu_compiler.dll`, `openvino_intel_npu_compiler_loader.dll`
and `openvino_intel_npu_vm_runtime.dll` beside the plugin. That was confirmed
from the wheel's own file list and RECORD, not inferred from the error
(D-0075). The probe reports this case as `compiler-unavailable` with the
missing library named, and the offline pytest skips on it, with that reason
printed, on non-Windows platforms only. On Windows the same result fails the
test.

**CI's offline proof is therefore the Windows `python` job.** The Linux job
still runs every other test, and would start compiling for real, and must then
pass, if a later wheel ships the compiler.

### Hardware runs stay on the laptop

Nothing in CI runs on the NPU. The on-device pytest is marked `npu` and skipped
with a printed reason. A self-hosted runner on the laptop remains an owner
decision (spec Section 17).

## Consequences

- Offline NPU compilation is a Windows capability with the pip wheel as of
  OpenVINO 2026.5.1. Anything in CI that needs a compiled blob runs on
  windows-latest.

- CI needs the release asset to exist before `build-and-test` can be green.
  Until the owner publishes it, that job is red by design.
- The asset must stay under GitHub's 2 GiB limit per release asset. The
  packaging script fails if it is over. The first package, built on
  2026-12-23, is 1,029,893,053 bytes from a 3.7 GB prefix, so there is
  headroom but not a lot of it. If a future LLVM outgrows it, the
  options are splitting the archive or a smaller prefix, and either is a new
  ADR.
- The plugin and driver compilers give different blobs for the same model.
  Results must record which compiler produced a blob (already in the spec's
  manifest: compiler version and type), and a CI blob is evidence for the
  plugin compiler only.
- A new LLVM pin means a new release tag and asset name, changed together in
  `ci.yml` and the packaging script.
