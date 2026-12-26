<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: the hybrid path gives the installed compiler's blob, apart from the hash, for both N2 models

- **id:** n2-hybrid-blobs
- **written:** 2026-12-27
- **result field:** per model, `members.<name>.verdict.equal_apart_from_compiler_hash` in `experiments/n2/hybrid.json`, for `mb_conv_c64_h56_k3_f16` and `lenet`, each at `-O0`, FP16, platform 5010: the hybrid ELF (this project's emitter, then the self-built `vpux-opt --default-hw-mode --lower-VPUIP-to-ELF` and `vpux-translate --export-ELF`) packaged in the installed blob's plugin container, against the installed PLUGIN compiler's blob from the default path
- **direction:** none
- **magnitude bracket:** 2 of 2 models equal apart from `info.compiler.hash`: same size, same section table, every differing byte inside `info.compiler.hash` (the 38 bytes N0 and N1 found)
- **answered at:** N2

## Hypothesis

I am writing this before the emitter exists and before any hybrid blob
has been compiled or compared. What I know:

- Stage A (`experiments/n2/stage-a.json`): Intel's own IE text for
  `mb_conv_c64_h56_k3_f16`, fed back to `vpux-opt` from the IE level,
  gives the installed blob apart from the hash, with or without
  locations and in the generic form with custom constants. So the
  hand-off itself loses nothing, and locations do not reach the blob.
- N1 showed the same route (`--import-IE` text into `vpux-opt`) holds for
  seven single-layer members, so what remains is whether this project's
  emitter writes IE that the IE pipeline turns into the same thing.
- The emitter will map each `ovir` op one to one onto the IE op Intel's
  importer creates for the same OpenVINO op, with the names the
  serializer gives the same layers, from the `ovir` module the OpenVINO
  IR route serializes (after ADR 0033's precision policy). It will not
  repeat the nGraph passes Intel's importer runs before it creates IE.

**`mb_conv_c64_h56_k3_f16`:** its OpenVINO IR is a convolution and a
bias Add with a `1x64x1x1` constant, and `--import-IE` gives exactly
those two IE ops and two constants. The emitter should write the same
module apart from SSA names and locations. I expect it to be equal apart
from the hash, about 85 percent; the failure I can imagine is a printing
detail of the weights or the network info that changes a name or a
constant in the blob's metadata.

**`lenet`:** two convolutions with bias, ReLU and max pooling, a
Reshape, three MatMuls with bias, and Converts at the boundary.
`--import-IE` of its XML differs from a one to one mapping in three
places, because Intel's importer runs OpenVINO's common optimizations
first: each MatMul's constant weights arrive transposed (`120x400` with
`transpose_b` instead of `400x120`); each MatMul's bias arrives as
`1x120` instead of `120`; and the Reshape's shape constant stays in the
module, unused, beside the `shape_value` attribute. The emitter will
write the untransposed weights, the rank 1 biases and no dead constant.
I expect the IE pipeline to bring both to the same IR before the VPU
dialect (a MatMul with constant weights becomes a convolution with the
weights transposed as a constant transformation; a rank 1 bias
broadcasts like the `1x120` one; a dead constant is erased), and the
blob to equal the installed one apart from the hash. I give this about
55 percent. If it fails, I expect the difference in the three fully
connected layers: the weight constants' bytes or order in the blob, the
weights table, or a bias Add left as a separate SHAVE or DPU task
instead of being fused.

## What would falsify it

Either model, for which: `vpux-opt` refuses the emitter's text after
the emitter's own defects are fixed (recorded as defects, not by editing
this entry); the hybrid ELF is a different size from the installed
blob's ELF; the section tables differ; or any byte differs outside
`info.compiler.hash`. A model that differs is reported with its
differing sections and decoded descriptors and every difference
explained, and its blob is listed for the owner's approval as new code.
