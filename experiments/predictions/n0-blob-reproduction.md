<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the self-built PLUGIN compiler's blob differs only in its compiler hash

- **id:** n0-blob-reproduction
- **written:** 2026-12-25
- **result field:** `comparison.selfbuilt_vs_installed` (`identical`, `size_equal`, `differing_bytes`, `differing_sections`) and `comparison.control_vs_installed.identical` in `experiments/n0/reproduce.json`, for `mb_conv_c64_h56_k3_f16` at `-O0`, offline for platform 5010
- **direction:** none
- **magnitude bracket:** the control blob (the installed compiler DLL loaded from the copied package) byte identical to the installed blob. The self-built blob the same size as the installed blob, with between 1 and 40 differing bytes, every one of them inside the section `info.compiler.hash`, and none anywhere else
- **answered at:** N0

## Hypothesis

I am writing this before the self-built compiler exists; it is still
building. What I know (ADR 0063, `experiments/n0/pin-evidence.json`):

- The installed compiler is Intel's build of npu_compiler a6ffbeaded9b, an
  internal commit. Every blob it writes carries that commit, as 40 hex
  characters, in the section `info.compiler.hash`
  (`AddCompilerHashPass`, which takes `git rev-parse HEAD` at build time).
  The self-built compiler is built from 2504676f1267, so its blobs carry
  that commit instead. The two strings differ in 38 of their 40
  characters and have the same length, so the section keeps its size and
  nothing after it moves.
- Of the 3,350 npu_compiler files Intel compiled, 3,314 are identical in
  2504676, twelve differ cosmetically, thirteen keep the same line
  structure, and eleven differ in code. Intel built with three embargo
  defines (`INTEL_EMBARGO_NPU5`, `_NPU5020`, `_NPU6`) whose code the public
  tree does not have. My reading is that the removed code serves the
  embargoed platforms and options, not the 5010 compiling one f16
  convolution, so it does not reach this blob.
- The LLVM fork and OpenVINO are identical file for file, the SHAVE
  kernels, cost models and strategy caches the compiler embeds are the
  public ones byte for byte, and the cost model sources match at 0b0a4098
  in 265 of 271 files.
- The self-built compiler is compiled with MSVC 14.44, Intel's with MSVC
  14.51. The compiler is deterministic (ADR 0021: repeated compiles give
  the same blob), and I expect the compiler version that builds it not to
  change what it computes.

So the prediction is: the control is byte identical, and the self-built
blob differs from the installed blob in at most the 40 hash characters
(38 expected), all in `info.compiler.hash`.

I give this about a 60 percent chance. The likeliest way for it to fail
is the eleven files that differ in code: `nce_cluster_task.cpp`,
`dma.cpp`, `sparsity.cpp`, `nce_invariant.cpp` and the VPUIP `utils.hpp`
are on the path of a DPU convolution, and `options_mapper.cpp` holds a
per-platform policy. The next likeliest is the six cost model files that
still differ, which could change a tiling or scheduling choice.

## What would falsify it

Any of: the control blob differing from the installed blob; the self-built
blob a different size; a differing byte outside `info.compiler.hash`; more
than 40 differing bytes; or the self-built compiler failing to compile the
IR. If it is falsified, the self-built blob does not run on the NPU (the
brief's device rule), and the differing sections are reported.

## How this gets checked

`scripts/n0_reproduce.py` from a commit that descends from this one:
npu-compile at `-O0` offline for the member, then the same IR compiled
with identical configuration by the installed compiler, by a copy of the
installed OpenVINO package with the installed compiler DLL (the control),
and by the same copy with the self-built DLL, each in a fresh process that
records which compiler DLL it loaded. The copies run with the NPU hidden
from the process (the Level Zero loader is pointed at a driver path that
does not exist), so no blob they write reaches the driver; the process
records that no driver library was loaded. The answer goes in ADR 0063 and
the engineering log. This file is not edited after it lands.
