<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 66. N3: the project's own emitter writes one convolution for one tile

- **Status:** Accepted (2026-12-27)
- **Date:** 2026-12-27
- **Phase:** N3, Option 2 (3.x line)
- **Diataxis type:** explanation

## Context

N2 (ADR 0065) hands Intel's compiler IE dialect text and lets Intel's
backend write the blob. N3 is the first phase in which this project writes
the blob itself: the ELF the driver loads, for one DPU layer on one tile of
the NPU 5010, with every value taken from a rule in Intel's public
Apache-2.0 sources at the pinned revisions (npu_compiler 2504676,
npu_compiler_elf 5f0cf38) or from the self-built tools' own output.

Three constraints shape it. The owner ruled out reverse engineering, so a
blob may check a value but never supply one, and a value only a blob could
give stops that line of work. Nothing may run on the NPU without the
owner's approval of the exact blob. And the default compile path must stay
byte for byte as it is.

## Decision

### The layer and its plan

The covered layer is one FP16 convolution with an `ovir.Constant` filter
and an optional `ovir.Add` of a constant 1xKx1x1 bias, `-O0`, batch 1,
input and output channels multiples of 16, H*W a multiple of 16, kernel up
to 15, stride 1 to 8, pads up to half the kernel, no dilation, and a plan
that fits one tile's CMX. `mb_conv_c64_h56_k3_f16` (3x3, 64 to 64
channels, 56x56, with bias) is the layer the emitter is compared and run
on: N0-C and N2-C already ran it on the device, so its installed blob and
outputs are known.

The plan is the one Intel's compiler chooses for that layer on one tile,
read from the self-built compiler's own IR (the module printed before
`convert-VPUASM-to-NPUReg50XX` with `num-of-dpu-groups=1`; how the
reference was made is `experiments/n3/reference-compile.json`). The IR is
a plan: which tasks, in which order, with which barriers and buffers. No
byte of it or of a blob enters the emitter. Every register value is
computed by a cited rule, and the rules are traced value by value
(`npu-translate --ovir-to-native-trace`, and `NAME.native.trace.tsv` from
`npu-compile --backend native`).

The plan: the NCHW input comes into CMX in two halves, one per DMA port; a
DPU elementwise task turns it into NHWC (Intel's NCE permute: the input
viewed as a 16 channel tensor, added to itself with the scale halved); the
convolution runs as a second DPU task with the fused weight table and
weights; two DMAs return the NCHW output. Five barriers order the tasks;
the barrier configuration, the task descriptors and the DPU enqueue are
programmed by DMAs under FWLM (PLAT-03). The memory plan, the task slots
in the metadata range, the barrier configuration words, the weight table
and the relocation formulas each follow a cited source rule
(`docs/HARDWARE_NOTES.md`, "Program plan for one convolution on one tile").

### Where the emitter lives

- `lib/Target/NPUNative/Emitter.cpp` (`npu::native::emitConv`) takes a
  plain `ConvLayer` and returns the blob and the trace. Descriptor fields
  are written by register and field name through the decoder's own tables
  (`lib/ObjDump/NPU5010Registers.inc`, reused, not restated), so the
  encoder and the decoder cannot disagree on a field's place, and a value
  that does not fit its field is an error.
- `lib/Target/NPUNative/OVIRToNative.cpp` reads the layer from an `ovir`
  module and refuses everything else by name: another op, a second
  convolution or bias add, more than one input or output, a non-f16 or
  non-static boundary, a filter that is not a constant, a dilation, a
  second tile (`--native-tiles`), a plan beyond one tile's CMX and each of
  the DPU's limits. Each refusal has an expected-error under
  `test/Target/NPUNative`, enforced by `scripts/ovir_coverage.py`.
- The ELF is written by the native backend's writer (Stage B,
  `lib/Target/NPUNative/Elf.cpp`), whose round trip reproduces 86 Intel
  blobs byte for byte.
- `npu-translate --ovir-to-native` writes the blob; `npu-compile --backend
  native` runs the default front half at `-O0`, then the emitter, offline
  only. The default backend is untouched (`experiments/n3/default-path.json`:
  five members, P4's blobs byte for byte).

### What the emitter writes differently from Intel, on purpose

- `info.compiler.hash`: the emitter's identity string, not Intel's source
  revision, so a reader can tell who wrote a blob.
- `perf.metrics`: no ticks and the default activity factor. Intel fills
  them from its cost model's inference time and estimate; the emitter has
  no cost model. The frequency, bandwidth and scalability tables are the
  source's and equal Intel's.
- No OpenVINO container after the ELF: the blob is the ELF padded with
  zeros to 4096 bytes, which is what OpenVINO hands the driver (ELFW-06).
  The container's record is the plugin's, and copying it from an Intel
  blob would copy bytes.
- The compatibility string keeps Intel's ABI fields
  (`compiler=8.5;npu=5010;t=1;elf=2.0.0;mi=11.13.0`), because the loader
  reads them as the ABI the blob follows.

### Checks before the device

- **The comparison** (`scripts/n3_compare.py`,
  `experiments/n3/comparison.json`): against Intel's one-tile reference,
  byte, section and field, with every difference explained or the verdict
  fails.
- **The static validator** (`scripts/n3_validate.py`,
  `experiments/n3/validator.json`): over `npu-objdump --decode --json`,
  seven checks (decodes whole; CMX layout; DMA addresses over their whole
  extent within declared buffers, CMX tiles or the hardware FIFOs; DPU CMX
  offsets within the allocated CMX and variant pointers within the
  metadata range; barrier producer and consumer counts against the tasks;
  linked and terminated DMA lists with the mapped inference's references
  and counts; I/O against the model). It passes on all 23 N1, N2 and N3
  Intel blobs and fails on a blob mutated against each check, a test per
  check.
- **The attended run** (`scripts/n3_device_run.py`): guarded by the
  installed blob being P4's known-good blob, every other blob's sha256 in
  the owner's `--approved` list, the validator, a clean tree, AC power and
  no earlier outputs. Order: installed, one-tile reference, emitter,
  installed again, on three seeded inputs, stopping at the first failure
  with the owner's recovery steps. Only its dry run was run in N3.

### The licence reading

ADR 0064's reading applies unchanged, and N3 adds nothing that would
change it:

- What crosses into this repository is names and numbers: register and
  field identifiers, relocation type numbers, section type and flag
  values, register addresses (the FIFO addresses), structure sizes and
  member offsets, and the values the rules compute. They are restated in
  this project's own code and tables, each with its citation. The emitter
  reuses `lib/ObjDump/NPU5010Registers.inc` (Intel's notice and
  Apache-2.0, ADR 0064) for every descriptor field and restates nothing
  of it.
- No Intel code, comment, declaration or file is copied. The emitter's
  logic is this project's: it computes what the cited rule computes for
  the one layer it covers, in its own structure. Function names such as
  `getBarrierFifoAddr` appear in citations only, so a reader can find the
  rule.
- The emitter's output is a blob of the format Intel's sources define.
  Writing a file in a documented format is not a copy or a Derivative Work
  of the code that defines it.
- The one-tile reference, the self-built compiler's IR and every blob stay
  in the work directory (`C:\dev\n0\work\n3`) and are never committed.

## Consequences

- The emitter's blob for `mb_conv_c64_h56_k3_f16` has the reference's 37
  sections and every decoded field, symbol and relocation; 93 bytes
  differ, all in `perf.metrics` (50 bytes of ticks, 3 of the activity
  factor) and `info.compiler.hash` (40), and none outside them. The
  prediction (`experiments/predictions/n3-native-emitter.md`, committed
  before the emitter's first blob) bracketed the bytes outside those two
  sections at [0, 2000], point 0: the outcome is 0.
- Whether the blob runs and computes what the reference computes is not
  known until the attended run.
- The plan is the reference plan. At other layers the emitter applies the
  same rules, but Intel's compiler may choose another plan: it splits a
  DMA across the two ports only when its cost model (VPUNN, through
  `detect_dma_split_candidate.cpp`) finds idle time on the other port,
  which no public rule reproduces, and at the three other layers tried
  (`experiments/n3/comparison.json`, `other_layers`) it did not split. The
  emitter's blobs for such layers pass the validator but are not Intel's
  and have not run (D-0109).
- `perf.metrics` follows `performance_metrics_utils.hpp`, and the
  refusal limits follow `nce_invariant.cpp`: both are among ADR 0063's
  eleven files, so they describe the public code, which may not be what
  Intel shipped. For this layer the frequency, bandwidth and scalability
  tables equal the installed compiler's.

## Alternatives considered

- **Copy the reference's bytes and patch the weights.** Rejected: blobs
  check values and never supply them.
- **Lower through this project's own VPU-level IR.** Deferred: a dialect
  of tasks, buffers and barriers would carry several layers, but N3's
  question is whether the project can write one layer correctly at all;
  a plain encoder answers it with less to get wrong.
- **Write the OpenVINO container too.** Rejected for N3: the driver never
  sees it through OpenVINO (ELFW-06), and its record would have to be
  copied from an Intel blob or reconstructed from plugin code that is not
  in the pinned sources.
- **Cover several tiles.** Out of scope by the brief; refused by name
  (`--native-tiles`).

## Addendum (2026-12-27): Device run

The owner approved running the two N3 blobs on the NPU, Intel's one-tile
reference (sha256 589dcca0...) and the emitter's blob (sha256
5e0263b9...), attended, and they ran on 2026-12-27 as N3-C, after N3
merged (`scripts/n3_device_run.py` at 16b239b,
`experiments/n3/device-run.json`). The prediction
(`experiments/predictions/n3-native-emitter.md`, committed at d877ec0
before the emitter's first blob) is now answered in full: its closeness
half at N3 (above), its outputs and timing here.

- The guard passed before any device contact: the installed blob is P4's
  known-good blob, both sha256 values were on the command line, all three
  blobs decode whole and pass the validator with the layer's input and
  output, the tree was clean at 16b239b and the laptop on AC power.
- npu-run ran the installed blob, the one-tile reference, the emitter's
  blob and the installed blob again, each on seeds 20261223 to 20261225:
  12 calls with no timeout or failure, each deterministic within itself,
  the driver `npu_level_zero_umd.dll` 32.0.100.4841 in every call.
- **Outputs: confirmed.** For every seed the emitter's output is byte
  equal to the one-tile reference's, and both are byte equal to the
  installed blob's (maximum absolute difference 0). The output hashes
  (6fb5925bd643, 4a444240276b, f372cc757d72) are N0-C's and N2-C's. The
  two installed runs agree, and every output is within the derived FP16
  tolerance of the reference interpreter (worst ratios 0.187, 0.164 and
  0.186).
- **Timing: both brackets held, as weak evidence.** Median device time in
  microseconds: installed before 113.0, one-tile 143.7, emitter 142.9,
  installed after 139.5. Emitter over one-tile is 0.995, in [0.95, 1.05]
  (point 1.00). One-tile over installed (the installed figure is the
  median of the before and after medians, 126.2) is 1.14, in [1.0, 3.0]
  and below the point estimate of 1.5. Each call timed only 2 runs; the
  installed blob itself moved from about 110 to about 140 between and
  within its two passes, and one one-tile call (seed 20261224) took 197.8
  where the others took about 142. The brackets held; the numbers do not
  measure the cost of one tile against three, or of the emitter against
  Intel, more finely than that.

So a blob written by this project's own emitter, from public rules alone,
runs on the 5010 and computes exactly what Intel's compiler's blob for
the same layer computes: N3's gate is met on the device as well as in the
bytes. It says this for one layer; D-0109 (another plan at other layers)
is unchanged, since only the reference layer ran. The approval covered
these two blobs only; every later N phase blob needs the owner's own
approval before it runs on the device, and runs attended.
