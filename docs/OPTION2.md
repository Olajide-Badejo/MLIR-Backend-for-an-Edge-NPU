<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Option 2: native code generation

*Diataxis type: how-to (with the N0 to N4 results as reference).*

## What Option 2 is

Release 3.0.0 compiles a model as far as OpenVINO IR and hands it to Intel's
NPU compiler, which does everything below that: tiling, scheduling, DMA,
barriers and the ELF blob the driver loads. Option 2 (spec Section 19) is
the line in which this project starts writing parts of that lower half
itself, using Intel's compiler as the reference. Intel's
compiler is public (`openvinotoolkit/npu_compiler`, Apache-2.0, MLIR), with
`NPU50XX` sources and register-level dialects, so it can be built, read and
compared against.

| Phase | Delivers | Gate |
|---|---|---|
| N0 | Intel's compiler built from source on this laptop; the installed compiler's blob reproduced for one convolution | the self-built blob matches the installed one, or the difference is fully explained |
| N1 | hardware notes from the Apache-2.0 sources only, for single-layer networks | reviewed against N0 blobs with `npu-objdump` |
| N2 | a hybrid path: this project's IR lowered into Intel's dialects and finished by their backend | one suite model runs through it |
| N3 | this project's own emitter for DMA plus one DPU convolution on one tile | output matches the reference |
| N4 | multiple tiles, barriers, a small network | a small network runs natively |

Two rules hold for every N phase: untested blobs never run unattended, and
every phase records the device recovery steps (below).

**Release line: 3.x, decided.** Option 2 releases on the 3.x line, not as
4.0.0. This was the owner's decision at N0 (2026-12-25), because the
backend is additive and opt-in and nothing in 3.0.0 breaks. The minor
number is assigned when an N phase is actually released.

**Released in 3.1.0** (the owner's decision of 2026-12-27): N0 to N4, as
opt-in, experimental backends beside the unchanged default path (ADR
0068). What "supported" means for them, the attended-run rule that ships
with the release and the licence reading are in ADR 0068; the gates with
their evidence and the offline regression check of the release candidate
are in [RELEASE.md](RELEASE.md).

## N0: the result

**The route is viable: the self-built compiler reproduces the installed
compiler's blob, apart from the compiler's own commit id, and that blob
computes on the NPU exactly what the installed one computes.**

- **Built:** Intel's compiler from its public sources at
  `npu_compiler` 2504676 (the 2026.5.1 content drop), its LLVM fork at
  980c1ca, OpenVINO 88f8c6bf7c46, with the cost model at 0b0a4098, on this
  laptop with no system install (ADR 0063 for how each revision was
  established). The products are `openvino_intel_npu_compiler.dll` (the
  PLUGIN compiler, version 8.5, 524293, ProductVersion
  `2026.5.0-1-88f8c6bf7c4-2504676f126`), its loader and VM runtime, and
  `vpux-opt` and `vpux-translate` (`experiments/n0/build.json`).
- **Compared:** `mb_conv_c64_h56_k3_f16` (a 3x3 convolution, 64 channels,
  56x56, FP16), IR from npu-compile at `-O0`, compiled offline for the 5010
  with the pinned configuration by the installed compiler and by the
  self-built one (`experiments/n0/reproduce.json`, prediction
  `experiments/predictions/n0-blob-reproduction.md`, committed first).
- **Result:** both blobs are 118,913 bytes with the same 45 sections. They
  differ in 38 bytes, all inside the section `info.compiler.hash`, which
  holds the compiler's git commit as text: `a6ffbeaded9b...` (Intel's
  internal commit) against `2504676f1267...` (the public commit). The two
  40 character strings differ in 38 places; characters 38 and 40 happen to
  match. Every other byte, including the code, the DMA and DPU task lists,
  the weights and the metadata, is identical. The control (the installed
  DLL loaded from the copied package, the NPU hidden) and the installed
  package with the NPU hidden both give the installed blob byte for byte,
  so neither the copy nor hiding the device changes anything. Both
  compilers are deterministic over three compiles each.
- **On the NPU:** the self-built blob ran once, on 2026-12-26, with the
  owner at the laptop and the owner's approval for this one blob
  (`scripts/n0_device_run.py`, `experiments/n0/device-run.json`,
  prediction `experiments/predictions/n0-device-run.md`, committed
  first). Before anything reached the device the script checked that the
  installed blob is the one P4 ran (`experiments/p4/suite_o0.json`), that
  the self-built blob has the same size and section table, and that every
  differing byte lies inside `info.compiler.hash`. Then npu-run ran the
  installed blob, the self-built blob and the installed blob again, each
  on the same three seeded inputs: nine calls, each under npu-run's
  timeouts, about six seconds in all. For every input the self-built
  blob's output is byte equal to the installed blob's, the two installed
  runs are byte equal, and the installed output is within the derived
  FP16 tolerance of the reference interpreter (worst ratios 0.187, 0.164
  and 0.186). Every call completed and was deterministic within itself.
  The driver (`npu_level_zero_umd.dll` 32.0.100.4841) ran a blob whose
  `info.compiler.hash` names a public commit exactly as it ran Intel's.
  The prediction is confirmed. The approval covered this blob only; any
  later self-built blob needs its own.
- **What it does not show:** one convolution at `-O0` on the 5010. The 11
  npu_compiler files whose code differs from Intel's (embargoed code, ADR
  0063) did not change this blob; whether they change another model,
  another platform or another option is not tested. The toolchain
  differs from Intel's (MSVC 14.44 against 14.51, no OneCore toolchain)
  and did not change this blob either.

## N1: the hardware notes and the decoder

**N1 wrote down how Intel's public compiler programs the NPU 5010 for
single-layer networks, from the Apache-2.0 sources only, taught
`npu-objdump` to decode those structures, and checked both against the
blobs of seven members. Every fact and every decoded field agrees. N1 ran
nothing on the NPU.**

- **The notes:** [HARDWARE_NOTES.md](HARDWARE_NOTES.md). 57 facts
  (platform, ELF sections, symbols and relocations, CMX layout, barriers,
  DPU invariants and variants, DMA), each citing the file and line at
  npu_compiler 2504676 or npu_compiler_elf 5f0cf38 it restates, and 454
  field rows for the four descriptors, generated from the register map by
  `scripts/n1_register_tables.py`. The notes were committed with every
  status `unchecked` before any cross-check ran (34d1446).
- **The members:** seven single-layer networks at `-O0`: the 3x3 and 1x1
  convolutions, depthwise, matmul, elementwise add, max pooling and the
  INT8 QDQ convolution. For each, the installed and the self-built
  compiler give the same blob apart from the 38 bytes of
  `info.compiler.hash` (`experiments/n1/reproduce.json`; the prediction,
  committed first, is confirmed 7 of 7), so the eleven files that differ
  from Intel's source (ADR 0063) did not reach these blobs.
- **The decoder:** `npu-objdump --decode` (ADR 0064, [RUNTIME.md](RUNTIME.md)).
- **The check:** `scripts/n1_crosscheck.py`, results in
  `experiments/n1/crosscheck.json`. Two facts were wrong as first written
  and were corrected in commits that name the evidence: ELF-02 (the ELF
  writer adds `SHF_INFO_LINK` to every relocation section) and VAR-02
  (`workload_odu_auto_upd` follows the IR's `isLastVariant` alone).

### How to produce the compiler's view

The view is what the self-built tools print while they compile a member
from the OpenVINO IR npu-compile handed to the installed compiler. It needs
the N0 build (above) and the IR in a work directory, and it hides the NPU
from every tool process as `n0_reproduce.py` does:

```
.venv\Scripts\python scripts\n1_compiler_view.py --ir-dir C:\dev\n0\work\n1\ir ^
  --work-dir C:\dev\n0\work\n1\view --names mb_conv_c64_h56_k3_f16 mb_conv_c24_h56_k1_f16 ^
  mb_depthwise_c144_h56_s2_f16 mb_matmul_m197_k192_n576_f16 mb_elementwise_add_c64_h56_f16 ^
  mb_pooling_max_c64_h112_k3s2_f16 mb_qdq_conv_per_channel_i8
```

For each member it runs `vpux-translate --platform=NPU5010 --import-IE`,
then `vpux-opt --platform=NPU5010 --default-hw-mode --lower-VPUIP-to-ELF`
with the family's workload management options (`FWLM_V1_PAGES`,
`ALL_BARRIER_DMAS_SCHEDULED`), printing the IR before
`convert-VPUASM-to-NPUReg50XX`, then `vpux-translate --export-ELF`. It
accepts the route for a member only if the exported ELF equals the
installed blob apart from the compiler hash and the plugin's trailer
(`experiments/n1/compiler-view.json`: all seven). The work directory gets,
per member, `<name>.asm.mlir` (the tasks still symbolic) and
`<name>.elf.mlir` (the final ELF-dialect IR, descriptors as hex).

The import here runs without `--mlir-print-debuginfo`, which holds for
these seven single-layer members only: for a network with more than one
layer, Intel's location verifier refuses the module without locations
(D-0106), so import it with `--mlir-print-debuginfo`, as
`scripts/n2_hybrid.py` does.

The descriptor hex is read field by field by `descriptor_view.exe`, built
against the N0 checkout into `C:\dev\n0\work\n1\viewtool` (outside the
repository) from a Developer Command Prompt or plain cmd:

```
scripts\n1_descriptor_view\build.cmd
```

The Stage B blobs come from the same IR with `n0_reproduce.py --names`
(the four arms of N0 for several members, one document).

### The decoder's use

```
build\bin\npu-objdump C:\dev\n0\work\n1\ir\mb_conv_c64_h56_k3_f16.blob --decode
build\bin\npu-objdump <blob> --decode --all-fields
build\bin\npu-objdump <blob> --json --decode
```

`--decode` prints the CMX layout, the symbols, the relocations (each with
the descriptor field it lands in) and every descriptor's nonzero fields;
`--all-fields` prints the zero fields too; `--json` puts the same under
the `decode` member. It decodes only a blob that says platform 5010,
ELF 2.0.0 and MI 11.13.0 in its compatibility string, and refuses anything
else with the reason rather than guess. A malformed descriptor section or
relocation is a named error, not a crash (`test/ObjDump/decode-errors.test`).

### What is checked and what is not

- **Checked, on all seven members:** all 57 facts, and 153 of the 454 field
  rows (a field row is checked when the field is nonzero in some member's
  descriptor and npu-objdump reads the value Intel's classes read). The
  offset and width of all 454 rows agree with Intel's classes. Every set
  bit of every descriptor lies in some field; nothing is recorded as not
  explained by the public sources.
- **Not exercised:** 301 field rows are zero in every descriptor of every
  member (for example `sp_base`, the palette registers `pallet0` to
  `pallet7` and the DPU hardware profiling registers `hwp_*`), so their positions are only as good as the tables generated
  from the register map, which the layout check confirms but no value
  distinguishes.
- **Outside the notes** (their section of that name): SHAVE kernel code
  and data, the driver and the firmware, which are opaque by rule; the
  weights; and the sections the spec's N1 list leaves out
  (`MetadataSection`, `program.mapped_inference`, `program.workItem`,
  `program.nnrt_config`, `meta.PlatformInfo`, `perf.metrics`,
  `info.compiler.hash`), whose contents `npu-objdump` lists as not
  decoded. Other platforms and versions are refused.
- **Only these blobs:** seven single-layer networks at `-O0`, compiler 8.5,
  register map 11.13.0. A larger network uses more of the same structures
  in ways these members do not (multi-variant groups appear only in the
  depthwise member, for instance).

## N2: the hybrid path

**N2 lowers this project's IR into Intel's IE dialect and lets Intel's
self-built backend finish the blob. For both N2 models the hybrid blob is
the installed compiler's blob apart from the 38 bytes of
`info.compiler.hash`, and on the NPU each computes exactly what the
installed blob computes. N2 itself ran nothing on the NPU; the attended
run followed the merge as N2-C, with the owner's approval of the two
blobs.**

- **The hand-off** (ADR 0065): IE dialect text, in the custom op form
  Intel's printer writes, with the `net.NetworkInfo` op and a unique fused
  location on every op. Stage A (`experiments/n2/stage-a.json`) fed
  Intel's own `--import-IE` text for `mb_conv_c64_h56_k3_f16` back to
  `vpux-opt`: the custom form with and without locations, and the generic
  op form with constants in custom form, each gave the installed blob
  apart from the hash. The fully generic form and Intel's own bytecode
  are refused (a constant in generic form does not read back), and a
  module without the network info crashes `vpux-opt`. A module without
  locations is not a valid hand-off in general: Intel's location
  verifier refuses `lenet`'s import text without them (D-0106).
- **The emitter:** `npu-translate --ovir-to-intel-ie` writes the `ovir`
  module (after ADR 0033's precision policy, the module the serializer
  reads) as IE text, one op per op: Constant, Convert, Convolution, Add,
  Relu, MaxPool, Reshape and MatMul. Any other op or type is refused by a
  named diagnostic. Names follow the serializer, so the network info and
  the layer names are those Intel's importer reads from the XML.
- **The models:** `mb_conv_c64_h56_k3_f16` (the stepping stone) and
  `lenet` (the gate), FP16, `-O0` (`experiments/n2/hybrid.json`; the
  prediction `experiments/predictions/n2-hybrid-blobs.md`, committed
  first, is confirmed 2 of 2).

| Model | Installed blob | Hybrid ELF | Packaged hybrid blob | Bytes differing | Decoded fields | IE at entry | After the IE passes |
|---|---|---|---|---|---|---|---|
| `mb_conv_c64_h56_k3_f16` | b4bea113..., 118,913 B | 115,632 B, = installed ELF apart from the hash | 000c7d6b..., 118,913 B | 38, all in `info.compiler.hash` | 9,732, all equal | equal | equal |
| `lenet` | 32ea2db6..., 213,121 B | 210,456 B, = installed ELF apart from the hash | f25b7aad..., 213,121 B | 38, all in `info.compiler.hash` | 19,254, all equal | 3 differences (below) | 6 constants written differently, same values |

  For `lenet`, Intel's importer runs OpenVINO's common optimizations
  before it creates IE, so its IE differs from the emitter's in three
  places: each MatMul's weights arrive transposed (`120x400` with
  `transpose_b`, against the emitter's `400x120`); each MatMul's bias
  arrives as `1xN`, against `N`; and the Reshape's shape constant stays,
  unused. After Intel's IE passes (the IR printed before
  `convert-dynamic-quant-to-VPU-NCE`, the first pass after IE) every line
  is equal except six fully connected constants, whose base array and
  lazy transformation list differ (the emitter's carry a leading
  `#const.Transpose`, its biases `#const.Reshape<[1, 1, 1, N]>` and a
  transpose). The final types are equal, and evaluating the
  transformations shows each pair holds the same values, so every pass
  below IE sees the same thing; the blobs confirm it. For the convolution
  the two IE modules are equal line for line apart from names. The
  importer route with locations gives the installed ELF apart from the
  hash for both models.
- **The default path is unchanged:** npu-compile's default backend gives
  P4's blobs byte for byte for `mb_conv_c64_h56_k3_f16`, `lenet`,
  `mb_conv_c24_h56_k1_f16`, `mb_pooling_max_c64_h112_k3s2_f16` and
  `resnet_block` (`experiments/n2/default-path.json`).
- **On the NPU (N2-C):** both hybrid blobs ran once, on 2026-12-27, with
  the owner at the laptop and the owner's approval for these two blobs
  (`scripts/n2_device_run.py` at 9c2d723, the N2 merge;
  `experiments/n2/device-run.json`; prediction
  `experiments/predictions/n2-device-run.md`, committed first). The guard
  passed for both members before anything reached the device. Then
  npu-run ran, per member, the installed blob, the hybrid blob and the
  installed blob again, each on the same three seeded inputs: 18 calls,
  each under npu-run's timeouts, none failing and each deterministic
  within itself. For every member and input the hybrid output is byte
  equal to the installed output (maximum absolute difference 0), the two
  installed runs are byte equal, and the installed output is within the
  derived FP16 tolerance of the reference interpreter (worst ratios 0.187,
  0.164 and 0.186 for the convolution, 0.193, 0.256 and 0.151 for
  `lenet`). The convolution's output hashes are N0-C's. The driver was
  `npu_level_zero_umd.dll` 32.0.100.4841. The prediction is confirmed.
  The approval covered these two blobs only; any later N phase blob needs
  its own.
- **What it does not show:** two models, FP16, `-O0`, the 5010. The eight
  ops are what these two need; a model with another op is refused, not
  compiled. INT8 and the `-O1` and `-O2` IR are not covered.

### How to compile through the hybrid path

It needs the N0 build (the build recipe, below). From `python/`:

```
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\lenet.onnx ^
  --out-dir C:\dev\n0\work\n2\try --mode offline --level O0 --backend hybrid
```

`--backend hybrid` works offline only. It lowers as the default backend
does, writes `NAME.ie.mlir` with `npu-translate --ovir-to-intel-ie`,
runs the self-built `vpux-opt --platform=NPU5010 --default-hw-mode
--lower-VPUIP-to-ELF="workload-management-mode=FWLM_V1_PAGES
workload-management-barrier-programming-mode=ALL_BARRIER_DMAS_SCHEDULED"`
and `vpux-translate --platform=NPU5010 --export-ELF` with the NPU hidden
from their process, and writes the bare ELF as `NAME.blob` and the
manifest (`npu-compile-manifest/1+hybrid`). The tools are found through
`NPU_INTEL_TOOLS_DIR` (default
`C:\dev\n0\src\openvino\bin\intel64\Release`) and TBB through
`NPU_INTEL_TBB_DIR`; without them it exits 3. `--intel-tools DIR` names
the tools' directory on the command line.

The comparison against the installed compiler, the IR level view and
the default path check:

```
.venv\Scripts\python scripts\n2_hybrid.py stage-a --work-dir C:\dev\n0\work\n2\stage-a
.venv\Scripts\python scripts\n2_hybrid.py compile --work-dir C:\dev\n0\work\n2\compile
.venv\Scripts\python scripts\n2_hybrid.py default-path --work-dir C:\dev\n0\work\n2\default
```

`compile` writes, per model, the installed blob, the hybrid ELF and the
packaged hybrid blob (the ELF in the installed blob's plugin container,
which is what npu-run loads) under `C:\dev\n0\work\n2\compile`, and the
record to `experiments/n2/hybrid.json`.

### The attended run (N2-C, done)

No run was needed to know what the blobs contain: both are code
identical to the installed blobs. The run confirmed on the device that
the hybrid path's blobs compute what the installed ones compute (above).
The blobs the owner approved:

| Member | File | sha256 | Bytes | Code equals installed |
|---|---|---|---|---|
| `mb_conv_c64_h56_k3_f16` | `C:\dev\n0\work\n2\compile\mb_conv_c64_h56_k3_f16.hybrid.blob` | `000c7d6b2c23db93a7edc77f14ef8d045d6408079eeeb1ce1819a9df2bf13c4e` | 118,913 | yes (it is the N0 blob that already ran) |
| `lenet` | `C:\dev\n0\work\n2\compile\lenet.hybrid.blob` | `f25b7aadba9dea33dd733e67beda539f9b45edc10dd59dd98740532c4796088b` | 213,121 | yes, apart from `info.compiler.hash` |

The dry run (no device; prints the guard and the 18 npu-run commands):

```
.venv\Scripts\python scripts\n2_device_run.py --blobs C:\dev\n0\work\n2\compile ^
  --work C:\dev\n0\work\n2\device ^
  --approved 000c7d6b2c23db93a7edc77f14ef8d045d6408079eeeb1ce1819a9df2bf13c4e f25b7aadba9dea33dd733e67beda539f9b45edc10dd59dd98740532c4796088b ^
  --dry-run
```

The real run was the same command without `--dry-run`, from a clean
tree at the N2 merge, on AC power, with the owner at the laptop. The guard refuses a member
unless the installed blob is P4's known-good blob at `-O0`, the hybrid
blob's sha256 is in `--approved`, and npu-objdump reads the hybrid blob
whole with its descriptors decoded. Then, per member, npu-run runs the
installed blob, the hybrid blob and the installed blob again, each on
three seeded inputs, every call under npu-run's timeouts and a process
timeout. Identical code is checked bit for bit (as here); new code
would be checked against the reference interpreter, with both blobs
within tolerance. It
stops at the first failure, prints the recovery steps below and writes
the partial record to `experiments/n2/device-run.json`. The prediction
is `experiments/predictions/n2-device-run.md`, committed first.

## N3: the native emitter

**N3 writes the blob itself: `npu-translate --ovir-to-native` (and the
opt-in `npu-compile --backend native`) writes one FP16 convolution for one
tile of the 5010 as the ELF the driver loads, every value from a cited
rule of Intel's public sources (ADR 0066). For `mb_conv_c64_h56_k3_f16`
its blob has Intel's one-tile reference's 37 sections and every decoded
field, symbol and relocation; the only differing bytes are the 50 bytes of
ticks and 3 of activity factor in `perf.metrics` and the 40 of
`info.compiler.hash`, which the emitter writes differently on purpose. On the NPU it computes
exactly what Intel's one-tile blob and the installed blob compute. N3
itself ran nothing on the NPU; the attended run followed the merge as
N3-C, with the owner's approval of the two blobs below.**

- **The reference** (Stage A, `experiments/n3/reference-compile.json`):
  Intel's default blob uses all three tiles, so the installed compiler
  compiled the layer offline with `NPU_TILES=1`, the documented property
  (110,721 bytes, sha256 `589dcca0...`, deterministic). The self-built
  compiler with `num-of-dpu-groups=1` gives the same ELF apart from the
  hash, and its IR before `convert-VPUASM-to-NPUReg50XX` is the plan the
  emitter follows: two DPU tasks (an NCE permute of the input, then the
  convolution), ten DMAs on two ports, five barriers, four work items.
- **The ELF writer** (Stage B): `lib/Target/NPUNative/Elf.cpp` writes an
  ELF by the rules of Intel's ELF library (ELFW-01 to ELFW-06); reading
  and writing back every Intel blob in the N0 to N3 work directories (86
  files) gives each byte for byte (`npu-objdump --round-trip`).
- **The prediction** (Stage C, `experiments/predictions/n3-native-emitter.md`)
  was committed before the emitter wrote its first blob: section table
  equal, bytes outside the hash and `perf.metrics` in [0, 2000] with point
  0, and for the device run outputs bitwise equal and the two time ratios
  bracketed. The closeness half is answered: section table equal, 0 bytes.
- **The emitter** (Stage D): `lib/Target/NPUNative/Emitter.cpp` computes
  every field by register and field name through the decoder's tables, so
  the two cannot disagree on a field's place, and records each value with
  its rule (`--ovir-to-native-trace`; 525 values for the reference layer).
  It refuses by name anything else: another op, a second convolution or
  bias add, non-FP16 or non-static boundaries, a dilation, a filter that is
  not a constant, the DPU's limits, a plan beyond one tile's CMX and a
  second tile (`--native-tiles`). Each refusal is a lit test.
- **The comparison** (Stage E, `experiments/n3/comparison.json`, made by
  `scripts/n3_compare.py`): ELF header and section header table equal; 35
  of 37 sections byte for byte equal; `perf.metrics` differs in ticks and
  activity factor only (Intel's come from its cost model; the emitter has
  none and writes no ticks and the default factor), `info.compiler.hash`
  holds the emitter's identity. After the ELF, Intel's file carries
  OpenVINO's container record; the emitter's is the ELF padded to 4096
  bytes, what OpenVINO hands the driver (ELFW-06).
- **Other layers:** three more convolutions (32 channels at 28x28 3x3, 16
  to 32 channels at 16x16 1x1, 32 to 16 channels at 32x32 3x3 stride 2)
  were emitted and compiled by Intel with one tile. Intel's plan differs
  from the emitter's there: it does not split the input and output DMAs
  across the two ports, a choice its cost model makes (PLAN-11), so the
  blobs differ in structure. The emitter's blobs for them pass the
  validator; they are not compared further and are not proposed for the
  device (D-0109).
- **The validator** (`scripts/n3_validate.py`,
  `experiments/n3/validator.json`): seven checks over `npu-objdump
  --decode --json` (decodes whole; CMX layout; DMA addresses over their
  whole extent; DPU CMX offsets; barrier counts against the tasks; linked
  and terminated DMA lists with the mapped inference's references; I/O
  against the model). It passes on the emitter's blob and on all 23 blobs
  Intel's compilers wrote in N1, N2 and N3, and fails on a blob broken
  against each check (`test/Python/test_n3_validate.py`).
- **The default path is unchanged:** P4's blobs byte for byte for the five
  members of N2's check (`experiments/n3/default-path.json`).
- **On the NPU (N3-C):** both blobs ran once, on 2026-12-27, with the
  owner at the laptop and the owner's approval for these two blobs
  (`scripts/n3_device_run.py` at 16b239b, the N3 merge;
  `experiments/n3/device-run.json`; prediction
  `experiments/predictions/n3-native-emitter.md`, committed first). The
  guard passed before anything reached the device. Then npu-run ran the
  installed blob, the one-tile reference, the emitter's blob and the
  installed blob again, each on the same three seeded inputs: 12 calls,
  each under npu-run's timeouts, none failing and each deterministic
  within itself. For every input the emitter's output is byte equal to
  the one-tile reference's and to the installed blob's (maximum absolute
  difference 0), with N0-C's and N2-C's output hashes; the installed runs
  agree, and every output is within the derived FP16 tolerance of the
  reference interpreter (worst ratios 0.187, 0.164 and 0.186). The driver
  was `npu_level_zero_umd.dll` 32.0.100.4841. Both timing brackets held
  (emitter over one-tile 0.995, one-tile over installed 1.14, below the
  point estimate of 1.5), but on 2 timed runs per call, with the installed
  blob moving from about 110 to about 140 microseconds between its passes
  and one one-tile call at 197.8, so the timing says little beyond the
  brackets. The prediction is answered in full. The approval covered these
  two blobs only; any later N phase blob needs its own.
- **What it does not show:** one layer, FP16, `-O0`, one tile. At other
  layers Intel plans the DMAs differently and the emitter's blobs for
  them have not run (D-0109). Several layers, several tiles, INT8 and
  SHAVE tasks are not covered.

### How to emit a blob

It needs only this repository's build (`docs/BUILD.md`), not the N0
build. From the repository root, in a Command Prompt, with the NPU hidden
as always for compiles (the native backend makes no device query, but
nothing here should reach the device): `ZE_ENABLE_ALT_DRIVERS` names a
driver path that does not exist. The layer's ONNX file comes from the
suite's generator; the microbenchmarks need only the project venv, not
the suite venv:

```
set ZE_ENABLE_ALT_DRIVERS=C:\dev\n0\no-driver\ze_no_driver.dll
.venv\Scripts\python -I scripts\fetch_suite.py --group microbenchmarks --only mb_conv_c64_h56_k3_f16
cd python
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\microbenchmarks\mb_conv_c64_h56_k3_f16.onnx ^
  --out-dir ..\out\n3\emit --backend native
cd ..
build\bin\npu-translate.exe out\n3\emit\mb_conv_c64_h56_k3_f16.ovir.mlir --ovir-to-native -o out\n3\conv.blob
```

Both write the blob that ran in N3-C, sha256 `5e0263b9...` (the table
below; `certutil -hashfile out\n3\conv.blob SHA256`). The work of N3
itself wrote into `C:\dev\n0\work\n3\emit`; any directory will do.

`--backend native` works offline and at `-O0` only, writes `NAME.blob`,
`NAME.native.trace.tsv`, the `ovir` module `NAME.ovir.mlir` that
`npu-translate --ovir-to-native` reads, and the manifest
(`npu-compile-manifest/1+native`), and exits 1 with the emitter's refusal
for any other model.

The comparison, the validator and the default path check:

```
.venv\Scripts\python scripts\n3_compare.py compare --native C:\dev\n0\work\n3\emit\mb_conv_c64_h56_k3_f16.blob ^
  --reference C:\dev\n0\work\n3\ref\conv.tiles1.blob
.venv\Scripts\python scripts\n3_validate.py C:\dev\n0\work\n3\emit\mb_conv_c64_h56_k3_f16.blob ^
  --input 1x64x56x56:f16:input --output 1x64x56x56:f16:output
.venv\Scripts\python scripts\n3_compare.py default-path --work-dir C:\dev\n0\work\n3\default
```

### The attended run (N3-C, done)

The blobs the owner approved, and that ran:

| Blob | File | sha256 | Bytes | What differs from an Intel-written blob |
|---|---|---|---|---|
| Intel's one-tile reference | `C:\dev\n0\work\n3\ref\conv.tiles1.blob` | `589dcca09742d032760d11168251f2ffc5eaf0c3ff2ed3ddc93b59dc8d5bb7fd` | 110,721 | nothing: Intel's installed compiler wrote it, asked for one tile instead of three |
| The emitter's blob | `C:\dev\n0\work\n3\emit\mb_conv_c64_h56_k3_f16.blob` | `5e0263b99e7df9f0deb1202bde1631209a32abe5040e4cfb80af86a8078c4436` | 110,592 | the performance hints (no ticks, default activity factor), the compiler identity, and no OpenVINO container after the ELF |

Neither had run on the device before. The one-tile reference is the
first blob this project ran that uses one tile; the emitter's is the
first not written by Intel's compiler and the first without the plugin's
container (npu-run hands the driver the whole file; through OpenVINO the
driver gets exactly the padded ELF).

The dry run (no device; prints the guard and the 12 npu-run commands):

```
.venv\Scripts\python scripts\n3_device_run.py --dry-run --work C:\dev\n0\work\n3\device-run ^
  --approved 589dcca09742d032760d11168251f2ffc5eaf0c3ff2ed3ddc93b59dc8d5bb7fd 5e0263b99e7df9f0deb1202bde1631209a32abe5040e4cfb80af86a8078c4436
```

The real run was the same command without `--dry-run`, from a clean
tree at the N3 merge, on AC power, with the owner at the laptop. The
guard refuses unless the
installed blob is P4's known-good blob at `-O0`, both other blobs' sha256
are in `--approved`, every blob decodes whole and passes the validator
with the layer's input and output, the tree is clean, the laptop is on AC
power and the work directory has no earlier `runs`. Then npu-run runs the
installed blob, the one-tile reference, the emitter's blob and the
installed blob again, each on three seeded inputs (12 calls), every call
under npu-run's timeouts and a process timeout. A pass needs the
emitter's outputs bit for bit equal to the one-tile reference's, every
output within the derived FP16 tolerance of the reference interpreter and
the two installed runs equal; the emitter against the installed blob and
the device times are recorded. It stops at the first failure, prints the
recovery steps below and writes the partial record to
`experiments/n3/device-run.json`.

## N4: a small network and the three tiles

**N4 extends the native backend from one layer on one tile to a small
network and to the 5010's three tiles: `npu-translate --ovir-to-native
--native-tiles=N` and `npu-compile --backend native --tiles N` write a
chain of FP16 convolutions (bias, channel scale, ReLU), an optional
residual add and FP32 at the boundary on one to three tiles, every value
from a cited rule (ADR 0067). The plans are the program writer's own, not
Intel's: each tile computes its own band of output rows from an
overlapping band of input rows. The structure of all three blobs matched
the prediction committed before the writer existed, and every difference
from Intel's blobs is explained. N4 ran nothing on the NPU: the four new
blobs wait for the owner's approval (below).**

- **The network and the references** (Stage A,
  `experiments/n4/reference.json`, `scripts/n4_reference.py`):
  `resnet_block` (1x8x8x8, FP32 at the boundary: two 3x3 convolutions,
  the first with ReLU, a channel multiply, a residual add and a ReLU),
  because of the suite's networks only it and `depthwise_separable` have
  no SHAVE kernels and its layers are N3's plus a ReLU, a scale and an
  add. Intel's references, made offline with the NPU hidden by the
  installed compiler: the network by default (909b8b43, P4's blob, three
  tiles), the network with `NPU_TILES=1` (12cba852, 36,993 bytes, four DPU
  tasks, ten DMAs, seven barriers), and `mb_conv_c64_h56_k3_f16` by
  default (b4bea113, the installed blob). The self-built compiler plans
  the one-tile network differently (five tasks), so unlike N3 there is no
  compiler IR to follow; the plan is the writer's.
- **The prediction** (Stage B,
  `experiments/predictions/n4-multi-tile-network.md`, b8477bf, committed
  2026-12-27 13:26:48 UTC, before the writer's first blob; the recorded
  comparison started at 14:02:31 UTC): sections 36, 45 and 44; DPU tasks per tile
  4, 2 and 4; DMAs 13, 24 and 29; barriers 8, 11 and 18 for Stages C, D
  and E; for the device run `mb_conv` on three tiles bit for bit equal to
  the installed blob, `resnet_block` within tolerance of Intel's one-tile
  reference and bit for bit equal between the writer's one-tile and
  three-tile blobs, and three time ratios bracketed. The structure half is
  answered: all twelve counts as predicted.
- **The program writer** (`lib/Target/NPUNative/Program.cpp`,
  `include/NPU/Target/NPUNative/Network.h`): a height split with each
  tile's input band widened by the convolutions' halos (PLAN-20; the band
  sizes are Intel's segmented split where the permute's and the add's
  views allow, else the writer's search), zero channels up to 16, N3's NCE
  permute, the convolutions with the multiply as the weight table's scale
  (PLAN-14), the add writing FP32 (PLAN-15), one conversion DMA for the
  FP32 input (PLAN-16), constants broadcast once, no barrier or CMX reuse.
  N3's single convolution keeps N3's emitter: its blob is still 5e0263b9.
- **Stage C, `resnet_block` on one tile** against Intel's `NPU_TILES=1`
  blob: 36 sections against 34, 4 DPU tasks each, 13 DMAs against 10, 8
  barriers against 7, 4 work items against 3. 1,668 decoded fields equal;
  the rest differ by the plan: Intel keeps eight channels in a compressed
  mode where the writer pads to sixteen, folds the multiply into the
  weights, uses `NTHW_16`, writes the output from one port; the CMX layout,
  extents and barriers follow.
- **Stage D, `mb_conv_c64_h56_k3_f16` on three tiles** against the
  installed blob: 45 sections each, 2 DPU tasks a tile each, 24 DMAs
  against 26, 11 barriers against 7. The weights are byte for byte equal
  and the weight table differs only in its weight pointers (one CMX
  offset); 2,371 fields equal. The bands are 19, 18 and 19 rows; Intel's
  plan splits the permute's flat view, spills to DDR and writes halo
  regions into the neighbouring tiles.
- **Stage E, `resnet_block` on three tiles** against the installed blob:
  44 sections each, 4 DPU tasks a tile each, 29 DMAs against 41, 18
  barriers against 11, 12 variants against 15 (Intel splits some tasks
  into several workloads). 2,564 fields equal. Against the writer's
  one-tile blob, every DPU task is the same task on a band of rows (2, 2
  and 4): only CMX addresses, barriers, extents and pads, and tile bits
  differ.
- **The validator** (`scripts/n4_validate.py`,
  `experiments/n4/validator.json`): N3's seven checks and five more
  (barrier order by simulation, per-tile task lists, CMX per tile, DMAs to
  and from every tile, intermediates). It passes on the writer's three
  blobs, N3's, and the 32 Intel blob files of N1 to N4 (blobs with SHAVE
  tasks skip the two checks that need every task decoded, with a note),
  and fails on a blob mutated against each new check
  (`test/Python/test_n4_validate.py`).
- **The default path is unchanged:** P4's blobs byte for byte for the five
  members (`experiments/n4/default-path.json`).
- **What it does not show:** whether the blobs run and compute the right
  outputs (the attended run); Intel's plans for several tiles (halo
  regions, DDR spills, workload splits, the cost model's DMA split,
  D-0109); INT8, SHAVE tasks, depthwise convolutions, pooling, strides
  above 1, barrier and CMX reuse.

### How to write the network's blobs

From the repository root, with the NPU hidden as always for compiles
(above). `resnet_block` is a synthetic member, so exporting it needs the
suite venv (`docs/BUILD.md`, section 2), once:
`C:\dev\venvs\npu-suite\Scripts\python -I scripts\fetch_suite.py --group synthetic --only resnet_block`.

```
cd python
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\resnet_block.onnx ^
  --out-dir C:\dev\n0\work\n4\emit\resnet_block.t3 --backend native --tiles 3
```

`scripts/n4_compare.py emit` writes all three into `C:\dev\n0\work\n4\emit`;
then the comparison, the validator and the default path check:

```
.venv\Scripts\python scripts\n4_compare.py compare
.venv\Scripts\python scripts\n4_validate.py C:\dev\n0\work\n4\emit\resnet_block.t3\resnet_block.blob ^
  --input 1x8x8x8:f32:input --output 1x8x8x8:f32:output
.venv\Scripts\python scripts\n4_compare.py default-path --work-dir C:\dev\n0\work\n4\default
```

### The attended run (N4-C, as proposed at N4)

The blobs that need the owner's approval by sha256 (none has run on the
device; all are in `C:\dev\n0\work\n4`, never committed):

| Blob | File | sha256 | Bytes | What differs from an Intel-written blob |
|---|---|---|---|---|
| Intel's one-tile network reference | `ref\resnet_block.tiles1.blob` | `12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d` | 36,993 | nothing: the installed compiler wrote it, asked for one tile instead of three |
| The writer's network on one tile | `emit\resnet_block.t1\resnet_block.blob` | `2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca` | 49,152 | the writer's plan: the input padded to sixteen channels with zeros where Intel keeps eight in a compressed mode, the multiply in the weight table's scale where Intel folds it into the weights, the output in two halves on both ports, three more DMAs and one more barrier; and N3's differences (no ticks and the default activity factor in the performance hints, the writer's compiler identity, no OpenVINO container after the ELF) |
| The writer's `mb_conv` on three tiles | `emit\mb_conv_c64_h56_k3_f16.t3\mb_conv_c64_h56_k3_f16.blob` | `189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8` | 118,784 | the same sections, weights and weight table values as the installed blob, but each tile computes its own band of 19, 18 or 19 rows from an overlapping input band, where Intel splits the permute's view, spills to DDR and writes halo regions to the neighbouring tiles; two DMAs fewer, four barriers more; and N3's differences |
| The writer's network on three tiles | `emit\resnet_block.t3\resnet_block.blob` | `7fc840d4345856b3f184b21f70552505039693cf805596510a4dbdc3994dc072` | 57,344 | the one-tile plan on bands of 2, 2 and 4 rows per tile, where Intel's plan has halo regions, DDR spills and several workloads per task: 29 DMAs against 41, 18 barriers against 11, 12 variants against 15; and N3's differences |

The installed blobs the run starts and ends with are P4's known-good
`resnet_block` (`909b8b4355e7f108f7f10571b8c69a1e5975d8dfcdd631b15693163af586e37c`,
here Intel's default compile, `ref\resnet_block.default.blob`) and
`mb_conv_c64_h56_k3_f16` (`b4bea113d5a923ab778ad1b112b04d176804d53e8415bd008757fe2f604f67b3`),
which have run before and need no new approval.

The dry run (no device; prints the guard and the 24 npu-run commands):

```
.venv\Scripts\python scripts\n4_device_run.py --dry-run --work C:\dev\n0\work\n4\device-run ^
  --approved 12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d 2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca 189463a60d52ab2d326156728a39f679396169a62b3058bcd434e00bc1eec0e8 7fc840d4345856b3f184b21f70552505039693cf805596510a4dbdc3994dc072
```

The real run is the same command without `--dry-run`, from a clean tree,
on AC power, with the owner at the laptop, and only after the owner has
approved the four sha256 values. The guard refuses unless both installed
blobs are P4's known-good blobs at `-O0`, the four other blobs' sha256
are in `--approved`, every blob decodes whole and passes N4's validator
with its member's input and output, the tree is clean, the laptop is on
AC power and the work directory has no `runs`. Then npu-run runs, on
three seeded inputs each, the two installed blobs, Intel's one-tile
reference, the writer's blobs from the least new to the most new (the
network on one tile, `mb_conv` on three, the network on three) and the
installed blobs again: 24 calls, each under npu-run's timeouts and a
process timeout. A pass needs every output within the derived FP16
tolerance of the reference interpreter, the installed runs equal, and the
prediction's rule: `mb_conv` on three tiles bit for bit equal to the
installed blob, the network on three tiles bit for bit equal to the
writer's one-tile blob, and the network's blobs within tolerance. The
comparisons with Intel's one-tile reference bit for bit and the device
times with the three ratios are recorded. It stops at the first failure,
prints the recovery steps below and writes the partial record to
`experiments/n4/device-run.json`. It did, at call 13 (next section).

## N4-C: the device lost on the first three-tile blob, and the fixed blobs run

**The owner approved the four sha256 values and was at the laptop. Calls
1 to 12 ran and passed; call 13, the writer's `mb_conv` on three tiles,
lost the device. The device came back on its own and the health check
passed. The fault was found offline in the public rules: the writer's
variants read their output's rows, not the input rows their output needs
(D-0113). With it fixed, the owner approved the two fixed three-tile
blobs, and the second attended run passed all 24 calls: the writer's
`mb_conv` on three tiles gives the installed blob's outputs bit for bit,
and its network on three tiles gives its one-tile network's. N4's gate,
a small network runs natively, is met (next sections).**

- **What ran** (`experiments/n4/device-run.json`, the partial record, sha256
  `f392fa3b497002176e22383973ed337595d15162d29d0c6faf48bfbf2310ccf2`,
  committed unedited): the installed `resnet_block` and `mb_conv` blobs,
  Intel's one-tile `resnet_block` and the writer's one-tile `resnet_block`,
  three seeds each, 12 calls. Evaluated offline from their run
  directories (`scripts/n4_partial_eval.py`,
  `experiments/n4/device-run-partial-eval.json`; nothing re-run): every
  output within the FP16 tolerance of the reference interpreter, every
  call's two timed runs equal; Intel's one-tile reference bit for bit the
  installed three-tile blob on all three seeds; the writer's one-tile blob
  within tolerance of both, at most 0.00048828125 apart. Device time
  medians: installed `resnet_block` 45.2 us, installed `mb_conv` 113.3 us,
  Intel's one-tile reference 36.4 us, the writer's one-tile blob 36.5 us;
  the writer's one-tile blob over the installed blob 0.807, inside the
  prediction's [0.7, 2.0] (on the runs before only).
- **What failed:** call 13, the writer's `mb_conv` on three tiles (189463a6),
  seed 20261223: `npu-run: error: zeEventHostSynchronize failed:
  ZE_RESULT_ERROR_DEVICE_LOST (0x70000001)`, exit 1. Graph creation and
  initialisation had completed (`init_path` `pfnGraphInitialize`); the
  error is the wait of the first execution (the warm-up) in
  `Graph::execute` (`lib/Runtime/Runtime.cpp`), which npu-run gives a 10 s
  timeout and turns `ZE_RESULT_NOT_READY` into a timeout (exit 3). The
  driver did not return `NOT_READY` at 10 s: it returned `DEVICE_LOST`
  about 61 s after the call started (its output directory was made at
  17:39:43.853 and its report written at 17:40:44.672, UTC+1). npu-run's
  source says nothing more; the Windows driver is not public. The
  likeliest reading, not shown: the driver's own job timeout detected the
  hung inference, reset the device and completed the wait with
  `DEVICE_LOST`. Nothing further ran; the script printed the recovery
  steps.
- **The device recovered without intervention.** Windows still listed the
  device as working; with the owner's approval, recovery step 3 (the health
  check, `lenet` through the installed compiler) passed. No device or
  driver action was needed.
- **The prediction** (`n4-multi-tile-network`) is falsified by the device
  failure on an emitter blob. Answered by the 12 calls: the one-tile
  network within tolerance of Intel's one-tile reference (yes) and the
  one-tile time ratio (0.807, inside). Unanswered in this run: `mb_conv`
  on three tiles against the installed blob, the three-tile network
  against the one-tile one, the installed runs after, the other two
  ratios. The second run answers all five, with the fixed blobs in place
  of the ones the prediction named (below).
- **The fault** (D-0113, `docs/DEFECT_LOG.md`): a variant's IDU workload is
  the input range its output needs, clipped to the input (Intel's
  `inputForOutputDim` through `computeInputWorkload`; HARDWARE_NOTES
  VAR-05, VAR-06, PLAN-22). The writer wrote the output band's rows: 19, 18
  and 19 where each tile's band needs 20. Every other mechanism of the
  blob was compared with Intel's three-tile blob and found equal or
  following the same rule. N3's emitter had the same pattern, harmless for
  its one same-padded layer and wrong at a stride above 1 or when input
  and output channels differ. Both writers now take the range from one
  rule (1ab2908), and N4's validator has `idu_workloads`, which fails on
  the blob that lost the device and passes on 32 Intel blob files.
- **The prediction of the second run** (`experiments/predictions/
  n4c-device-run.md`, 2ae11b1, committed 2026-12-27 17:19:24 UTC, before
  the fixed blobs were compared with anything; the fixed-blob comparison
  started at 17:20:03 UTC). Its structure half is answered
  (`experiments/n4/fixed-blobs.json`): the fixed `mb_conv` differs from
  189463a6 in exactly the three `workload_size_y` fields (19, 18, 19 to
  20, 20, 20), the fixed network from 7fc840d4 in exactly six, sizes
  unchanged; the one-tile blob is 2059872b and N3's 5e0263b9. Against
  Intel's references the verdict is still explained
  (`experiments/n4/comparison-n4c.json`); the default path gives P4's
  blobs (`experiments/n4/default-path-n4c.json`).

### The second attended run (done)

The blobs the owner approved by sha256 for the second run (neither had run
on the device; both in `C:\dev\n0\work\n4\fix\emit`, never committed):

| Blob | File | sha256 | Bytes | How it differs from Intel's three-tile blob | How it differs from the blob it replaces |
|---|---|---|---|---|---|
| The writer's `mb_conv` on three tiles, fixed | `mb_conv_c64_h56_k3_f16.t3\mb_conv_c64_h56_k3_f16.blob` | `ca7f3cfea904d3ebed6ce65db85bd19a56ab25a4ed57d2fdeb981298c8733d59` | 118,784 | as N4's (above): the same sections, weights and weight table values; each tile computes its band of 19, 18 or 19 output rows from its own 20 input rows, where Intel splits the permute's view, spills to DDR and writes halo regions; two DMAs fewer, four barriers more; N3's differences | from 189463a6, which lost the device: `workload_size_y` of each tile's convolution variant, 19, 18, 19 to 20, 20, 20; nothing else |
| The writer's network on three tiles, fixed | `resnet_block.t3\resnet_block.blob` | `716b4aa0fb7d48ead5319c96afe4789458929cbc0787387c8b7ec8b92bbc6bd0` | 57,344 | as N4's: the one-tile plan on bands of 2, 2 and 4 output rows, where Intel has halo regions, DDR spills and several workloads per task (29 DMAs against 41, 18 barriers against 11, 12 variants against 15); N3's differences | from 7fc840d4, which never ran: `workload_size_y` of both convolutions on each tile, 3 and 2 to 4 and 3, 4 and 2 to 6 and 4, 5 and 4 to 6 and 5; nothing else |

The blobs that ran cleanly in N4-C need no new approval; the guard
requires their sha256: Intel's one-tile network reference
(`12cba852089d1fe36d75c35bf3bee463ae80c847a87665c4203da4d68b43ed3d`,
`C:\dev\n0\work\n4\ref\resnet_block.tiles1.blob`) and the writer's
one-tile network (`2059872b068084080e955b7716d0d38b60e7826642db310833cfd9804b67bfca`,
unchanged by the fix, written again into `fix\emit\resnet_block.t1`). The
installed blobs are P4's, as before (909b8b43, b4bea113).

`scripts/n4c_device_run.py` repeats N4's run: the same order (the
installed blobs, the one-tile reference, the writer's one-tile blob, the
fixed `mb_conv` on three tiles, the fixed network on three tiles, the
installed blobs again), the same inputs, timeouts, checks and stop at the
first failure, the record in `experiments/n4/device-run-2.json`. It also
records whether the calls that ran in N4-C give the same outputs again.
The dry run (no device; it passed every guard check and printed the 24
commands):

```
.venv\Scripts\python scripts\n4c_device_run.py --dry-run --work C:\dev\n0\work\n4\device-run-2 ^
  --approved ca7f3cfea904d3ebed6ce65db85bd19a56ab25a4ed57d2fdeb981298c8733d59 716b4aa0fb7d48ead5319c96afe4789458929cbc0787387c8b7ec8b92bbc6bd0
```

The real run is the same command without `--dry-run`, from a clean tree,
on AC power, with the owner at the laptop, and only after the owner has
approved the two sha256 values. If the fixed `mb_conv` blob loses the
device again, D-0113 was not the whole cause; the run stops there as
before. It did not (next section).

## N4-C: the second attended run passed

**All 24 calls ran and passed, and every check the run requires held. The
fixed `mb_conv` blob, which differs from the blob that lost the device in
three `workload_size_y` fields only, ran on all three seeds, so D-0113's
three fields were the cause of N4-C's device loss. Blobs written by this
project's own code, from public rules alone, run a small network and a
layer split over the 5010's three tiles and compute what Intel's blobs
compute.**

- **The run** (`experiments/n4/device-run-2.json`, sha256
  `e4d02ab69ee6c1158e7ef7429c207f02c3425072a193a6e8bb4f4c681f30833a`,
  committed unedited): 2026-12-27 from 19:32:45 UTC,
  `scripts/n4c_device_run.py` at 40504c0 (PR #44), a clean tree, AC
  power, the owner present and the two fixed blobs approved. Before it no
  other process used the NPU, Windows listed `Intel(R) NPU` as working
  and the dry run passed its 23 guard checks. The 24 calls in N4's order,
  three seeds each, exit 0, no failure, each deterministic within itself,
  the driver 32.0.100.4841 in every call.
- **Outputs.** The writer's `mb_conv` on three tiles (ca7f3cfe) is bit for
  bit the installed blob on every seed (6fb5925bd643, 4a444240276b,
  f372cc757d72, the hashes of N0-C, N2-C and N3-C). The writer's network
  on three tiles (716b4aa0) is bit for bit its one-tile network (2059872b)
  on every seed (073d1ab252d0, 04f8adf45118, 1707b24b2de4). Every output is
  within the FP16 tolerance of the reference interpreter (worst ratio
  0.359, the installed and Intel's network blobs; the writer's network
  0.291). The writer's networks and Intel's are within tolerance of each
  other, at most 0.00048828125 apart, and not bit for bit, as predicted
  (Intel folds the channel multiply into FP16 weights; the writer applies
  it in the PPE's FP32 scale). Intel's one-tile reference is bit for bit
  the installed blob again, the installed runs before and after agree,
  and the 12 calls that ran in N4-C give the same outputs again.
- **Timing, as weak evidence.** Median device time in microseconds:
  installed `resnet_block` 44.5 before and 45.1 after, installed `mb_conv`
  112.2 before and 140.8 after, Intel's one-tile reference 35.8, the
  writer's one-tile network 36.9, the writer's `mb_conv` on three tiles
  86.6, the writer's network on three tiles 45.0. The three ratios are
  inside their brackets: `mb_conv` on three tiles over installed 0.684
  (in [0.6, 1.5], point 1.0; the installed figure is the median of the
  before and after medians, 126.5), the one-tile network over installed
  0.824 (in [0.7, 0.95], point 0.81), the three-tile network over the
  one-tile one 1.219 (in [0.9, 1.6], point 1.2). Each call timed 2 runs;
  the installed `mb_conv` moved from about 103 to 142 within the run (its
  calls after read 103.1, 142.2 and 140.8). The writer's `mb_conv` on three
  tiles was steady at 86.3 to 87.1 on all three seeds, below every
  installed reading in this run: it was faster in this run. Nothing more
  is claimed: not by how much, nor that it is faster in general.
- **The prediction** `n4c-device-run` (2ae11b1) is answered in full and
  holds: the structure before the run (above), and after it no device
  failure, the N4-C calls reproduced bit for bit, `mb_conv` bit for bit
  the installed blob, the three-tile network bit for bit the one-tile
  one, every output within tolerance, the installed runs agreeing, and
  all three ratios inside their brackets.
- **The prediction** `n4-multi-tile-network` (b8477bf) stays falsified by
  N4-C's device failure. Its five items left unanswered there are
  answered here with the fixed blobs (ca7f3cfe in place of 189463a6,
  716b4aa0 in place of 7fc840d4), and all hold: `mb_conv` on three tiles
  bit for bit the installed blob; the three-tile network bit for bit the
  one-tile one and within tolerance of the installed blob; the installed
  runs before and after agree; `mb_conv` over installed 0.684 in
  [0.6, 1.5]; the three-tile network over the one-tile one 1.219 in
  [0.8, 1.5]. Its one-tile items hold again (within tolerance; 0.824 in
  [0.7, 2.0]).

**N4's gate is met:** a small network (`resnet_block`) runs natively, on
one tile and on three, with the right outputs, from blobs this project
wrote. With it, Option 2's planned phases, N0 to N4, are done: Intel's
compiler built and its blob reproduced (N0), the hardware notes and the
decoder (N1), the hybrid path (N2), this project's own emitter for one
layer on one tile (N3) and its program writer for a small network and
the three tiles (N4), each with its attended device run. What stays
open: D-0109 (Intel's DMA split is not reproduced), why the driver's
wait in N4-C took 61 s, and everything N4 refuses by name (INT8, SHAVE
tasks, depthwise convolutions, pooling, a stride above 1,
barrier and CMX reuse). Every approval covered only the blobs it named.

## The build recipe

This is the sequence N0 ran, on Windows 11 with 16 logical processors,
31.5 GB of RAM and a 2 GB page file, with the dead ends taken out (they
are in `experiments/n0/build.json` and the engineering log). Nothing is
installed system-wide and nothing needs administrator rights; everything
lives under `C:\dev\n0`, outside the repository. Intel's sources are
Apache-2.0 and are never copied into this repository. The build scripts
are this project's own, in `experiments/n0/scripts/`.

### Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Visual Studio 2022 Build Tools | MSVC 14.44.35207, cl 19.44.35230, Windows SDK 10.0.26100.0 | the same install as [BUILD.md](BUILD.md); Intel built with Visual Studio 18, MSVC 14.51.36231 |
| CMake | 4.5.2 | in `C:\Program Files\CMake\bin` |
| Ninja | 1.13.2 | on `PATH` |
| Git | 2.56.1, with Git LFS 3.8.1 | the SHAVE kernels are LFS objects |
| Python | 3.12.10 | a venv under `C:\dev\n0\venv` with no packages; OpenVINO's CMake wants an interpreter |
| Disk | 44 GB | `C:\dev\n0` at the end: the build tree 29.1 GB, the sources and products 10.3 GB, Stage A's download 2.1 GB |

### 1. The sources (revisions and how they were established: ADR 0063)

| Repository | Commit |
|---|---|
| `openvinotoolkit/npu_compiler` | 2504676f126743605ce9551f23d108775e32e262 |
| its `thirdparty/llvm-project` (`intel-staging/npu-compiler-llvm`) | 980c1ca33aad7bda278934cbb1e03268b92cf64e (the pin) |
| its `thirdparty/elf` (`openvinotoolkit/npu_compiler_elf`) | 5f0cf383811c2481fac8799b31bbe88d83e1562d (the pin) |
| its `thirdparty/vpucostmodel` (`intel/npu-nn-cost-model`) | 0b0a40984147c15ed85fdc19d087f64afb9b176b (not the pin, 13b2a659; the file hashes show Intel used 0b0a4098) |
| `openvinotoolkit/openvino` | 88f8c6bf7c46bb2e3b3fc6c6c357a030a43c780c |

The checkouts use CRLF line ends, as Intel's did (every file hash in ADR
0063 matches the CRLF form). In Git Bash:

```
mkdir -p /c/dev/n0/src /c/dev/n0/logs /c/dev/n0/scripts /c/dev/n0/build
cp experiments/n0/scripts/* /c/dev/n0/scripts/
cd /c/dev/n0/src
git clone --filter=blob:none --no-checkout https://github.com/openvinotoolkit/npu_compiler.git
cd npu_compiler
git config core.autocrlf true
git config lfs.fetchinclude "sw_runtime_kernels/**"
GIT_LFS_SKIP_SMUDGE=1 git checkout -q --detach 2504676f126743605ce9551f23d108775e32e262
git lfs pull --include="sw_runtime_kernels/**"
git submodule update --init --depth 1 thirdparty/llvm-project thirdparty/elf thirdparty/vpucostmodel thirdparty/gtest-parallel
cd thirdparty/vpucostmodel
git fetch --unshallow origin
git checkout -q 0b0a40984147c15ed85fdc19d087f64afb9b176b
cd /c/dev/n0/src
git clone --filter=blob:none --no-checkout https://github.com/openvinotoolkit/openvino.git
cd openvino
git config core.autocrlf true
git checkout -q 88f8c6bf7c46bb2e3b3fc6c6c357a030a43c780c
git submodule update --init --recursive --depth 1 thirdparty/xbyak thirdparty/zlib/zlib \
  thirdparty/pugixml thirdparty/gflags/gflags thirdparty/gtest/gtest thirdparty/ittapi/ittapi \
  thirdparty/json/nlohmann_json thirdparty/flatbuffers/flatbuffers thirdparty/snappy \
  thirdparty/level_zero/level-zero src/plugins/intel_npu/thirdparty/level-zero-ext \
  src/plugins/intel_npu/thirdparty/yaml-cpp thirdparty/telemetry \
  cmake/developer_package/ncc_naming_style/ncc thirdparty/protobuf/protobuf thirdparty/onnx/onnx \
  src/bindings/python/thirdparty/pybind11 src/plugins/auto/thirdparty/ipf
py -3.12 -m venv /c/dev/n0/venv
```

The CPU, GPU and other plugins' submodules are not needed. The logged
steps took 1 min 44 s (npu_compiler's submodules), 2 min 28 s (OpenVINO's)
and 40 s (the LFS objects); the two trees are 3.0 GB (npu_compiler, mostly
the LLVM fork and the LFS kernels) and 0.9 GB (OpenVINO). OpenVINO's CMake downloads its oneTBB package (2021.13.3)
into its own `temp` directory during the configure.

### 2. Configure

From a Command Prompt:

```
C:\dev\n0\scripts\configure.cmd
```

`configure.cmd` calls `env.cmd` (vcvars64, CMake and Ninja) and then
CMake with every option written out. The ones that matter (ADR 0063):

- `-DOPENVINO_EXTRA_MODULES=C:/dev/n0/src/npu_compiler` with
  `-DBUILD_SHARED_LIBS=OFF`: npu_compiler built as an extra module of a
  static OpenVINO, LLVM and MLIR in the same tree, as Intel's PDB records;
- `-DBUILD_COMPILER_FOR_DRIVER=OFF`, the compiler-in-plugin build, and
  `-DENABLE_INTEL_NPU_COMPILER=OFF`, so OpenVINO does not download Intel's
  prebuilt compiler;
- OpenVINO's `mt.runtime.win32.toolchain.cmake` (static CRT, `/MT`) and
  `-DENABLE_PDB_IN_RELEASE=ON` (`/Zi`), as Intel's command lines carry;
- `/Qspectre` in `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`. `ENABLE_QSPECTRE=ON`
  alone adds nothing (D-0102);
- `CI_BUILD_NUMBER=2026.5.0-1-88f8c6bf7c4`, which gives the version Intel's
  build had (2026.5.0, build 1);
- tests, samples, Python, every frontend but IR, and every plugin but the
  NPU off.

The configure takes about a minute.

### 3. Build

From a Command Prompt. The memory watchdog (`watchdog.ps1`) is optional
but saves the laptop: about 21 GB of its 34.3 GB commit limit is taken by
everything else, and the watchdog stops Ninja when committed memory comes
within 2.5 GB of the limit, after which Ninja resumes where it stopped.

```
start /b powershell -NoProfile -ExecutionPolicy Bypass -File C:\dev\n0\scripts\watchdog.ps1
set N0_JOBS=8
C:\dev\n0\scripts\build-llvm.cmd
C:\dev\n0\scripts\build-costdata.cmd
set N0_JOBS=6
C:\dev\n0\scripts\build-npu.cmd
C:\dev\n0\scripts\build-npu-link.cmd
set N0_JOBS=4
C:\dev\n0\scripts\build-tools.cmd
```

| Step | What | Jobs | Time | Notes |
|---|---|---|---|---|
| `build-llvm.cmd` | the 311 LLVM and MLIR static libraries the compiler links, in six Ninja invocations | 8 | 25 min | peak committed about 27 GB |
| `build-costdata.cmd` | the four `cost_model_data_*.cpp` units, one at a time | 1 | about 2 min | each includes a generated array of the cost models; `cost_model_data_6_1.cpp` (188 MB of generated text) took 9.2 GB in one compiler process (D-0103) |
| `build-npu.cmd` | OpenVINO and the compiler, to the last link | 6 | about 50 min | N0 ran this in parts at 4 to 8 jobs while it found the two memory problems |
| `build-npu-link.cmd` | the final links, with `_LINK_=/DEBUG:FASTLINK` | 1 | 20 s | the full PDB merge of the compiler DLL passed a 14.5 GB working set and was stopped; FASTLINK keeps `/OPT:REF /OPT:ICF` and the code and leaves the debug types in the objects (D-0103) |
| `build-tools.cmd` | `vpux-opt` and `vpux-translate` | 4 | 33 s | FASTLINK too |

In all, about 75 minutes of building, and two hours of wall clock with
the dead ends. The products land in
`C:\dev\n0\src\openvino\bin\intel64\Release`; the tools need oneTBB's
`tbb12.dll` on `PATH` (`C:\dev\n0\src\openvino\temp\Windows_AMD64\tbb\bin`).
`experiments/n0/build.json` (written by `scripts/n0_build_record.py`) has
every step's times, the memory and disk figures, and the products'
sha256.

### 4. Using the self-built compiler with the installed OpenVINO

The installed OpenVINO in `.venv` is never modified. Copy the installed
`openvino` package to a directory of its own, replace only its
`libs\openvino_intel_npu_compiler.dll` with the self-built one, and put
that directory first on `PYTHONPATH`. The NPU plugin loads the compiler
loader from the directory of `openvino.dll`, and the loader loads the
compiler from its own directory, so the copy runs the self-built compiler
under the installed plugin. `scripts/n0_reproduce.py` does this, and hides
the NPU from the process while the self-built compiler is in use (the
Level Zero loader's `ZE_ENABLE_ALT_DRIVERS` pointed at a driver path that
does not exist), so a blob it writes cannot reach the driver:

```
.venv\Scripts\python scripts\n0_reproduce.py --ir-dir C:\dev\n0\work\ir ^
  --name mb_conv_c64_h56_k3_f16 ^
  --selfbuilt-dll C:\dev\n0\src\openvino\bin\intel64\Release\openvino_intel_npu_compiler.dll ^
  --work-dir C:\dev\n0\work\reproduce --copies C:\dev\n0\ovcopy
```

The IR comes from npu-compile at `-O0`, offline:

```
cd python
..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\microbenchmarks\mb_conv_c64_h56_k3_f16.onnx --out-dir C:\dev\n0\work\ir --mode offline --level O0
```

## Device recovery (for the owner)

Agents never attempt device or driver recovery: when the NPU stops
answering they stop, record the command, the report and the time, and
report. Every device wait in this project has a timeout (`npu-run`'s
`--timeout-ms` and `--setup-timeout-ms` under a process timeout,
OpenVINO's `wait_for`), so a hang shows up as a timeout or a driver
error, not as a stuck script. The driver's own wait can outlast
npu-run's: in N4-C a hung inference ended with `ZE_RESULT_ERROR_DEVICE_LOST`
after about 61 s, not with npu-run's timeout at 10 s, and the process
timeout (300 s) was not reached. The driver may reset the device on its
own; check Device Manager first (step 2): in N4-C the device was lost and
came back with no one touching it, and the health check (step 3) passed.
What the owner can do, in this order, stopping as soon as the NPU
answers again:

1. **Stop everything that uses the NPU.** Close any Python, npu-run or
   OpenVINO process still running (Task Manager, Details).
2. **See whether Windows still sees the device.** Device Manager, "Neural
   processors", "Intel(R) NPU" (called Intel(R) AI Boost by some driver
   versions). A yellow mark or "This device has stopped" (code 43) means
   the driver gave up on it. The driver may reset the device on its own;
   with no mark, go to step 3.
3. **Check it answers.** From the repository root, with the tools built:
   `.venv\Scripts\python scripts\npu_agreement.py --suite --members lenet --json %TEMP%\npu-check.json`
   compiles the smallest suite member with the installed compiler and
   runs it through npu-run and OpenVINO, every wait under a timeout
   (exit 3 is a timeout). If it passes, the NPU is back.
4. **Disable and re-enable the device**, with the owner's approval: in
   Device Manager, right-click "Intel(R) NPU", Disable device, then
   Enable device. This needs administrator rights, so only the owner
   does it. Repeat step 3.
5. **Reboot.** A restart reloads the driver and resets the NPU. Repeat
   step 3.
6. **If it still does not answer**, note the driver version (Device
   Manager, Driver tab; this project was measured with 32.0.100.4841) and
   do not reinstall or change the driver without deciding to: a different
   driver changes the DRIVER compiler and the device timings every
   committed measurement rests on.

N0-C ran one self-built blob on the NPU, attended and with the owner's
approval, and needed none of this. N1 and N2 ran nothing on the NPU: they
only compiled, and the self-built tools ran with the NPU hidden from their
process. N2-C ran the two hybrid blobs and N3-C the one-tile reference
and the emitter's blob, attended and with the owner's approval, and
needed none of this either; their scripts (`scripts/n2_device_run.py`,
`scripts/n3_device_run.py`) print these steps when they stop at a
failure. N4 ran nothing on the NPU. N4-C's attended run lost the device at
its 13th call; `scripts/n4_device_run.py` printed these steps, the device
came back without intervention, and step 3 passed with the owner's
approval; steps 4 to 6 were not needed. The second attended run
(`scripts/n4c_device_run.py`, which prints the same steps) ran all 24
calls and needed none of this. The steps above are current for the
driver 32.0.100.4841; N4-C added the note that the driver may reset the
device on its own.
