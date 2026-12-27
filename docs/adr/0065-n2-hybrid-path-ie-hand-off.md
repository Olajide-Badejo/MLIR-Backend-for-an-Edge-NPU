<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 65. N2: the hybrid path hands Intel's compiler IE dialect text

- **Status:** Accepted (2026-12-27)
- **Date:** 2026-12-27
- **Phase:** N2, Option 2 (3.x line)
- **Diataxis type:** explanation

## Context

N2 (spec Section 19) lowers this project's IR into one of Intel's
dialects and lets Intel's backend finish the blob. Intel's pipeline for
the 5010 runs IE, then VPU, VPUIP and the ELF dialects
(`vpux-opt --default-hw-mode --lower-VPUIP-to-ELF`, then
`vpux-translate --export-ELF`, the N1 route). Two questions had to be
answered before any emitter was written: at which level the hand-off is
made, and in which form Intel's tools accept it. A third follows from the
licence reading of ADR 0064: what of Intel's crosses into this repository
when the project writes Intel's dialect.

The two compilers are built on different MLIR: this project on upstream
LLVM 23.1.8, Intel's on its LLVM fork at 980c1ca (its bytecode says
`MLIR23.0.0git`, bytecode version 6). Neither links the other's dialects.

## Decision

### The level: IE

The hand-off is at the IE level, the first of Intel's dialects and the
one its importer creates from OpenVINO IR. The `ovir` dialect maps onto
it one op to one op, because both model OpenVINO's opset; every level
below IE (VPU, VPUIP) needs decisions this project does not make yet
(tiling, memory, scheduling) and is N3's ground. IE also lets the result
be judged against something exact: Intel's importer reading the
OpenVINO IR the serializer writes from the same `ovir` module.

### The form: Intel's custom op syntax, as text

Stage A (`scripts/n2_hybrid.py stage-a`, `experiments/n2/stage-a.json`)
fed Intel's own IE text for `mb_conv_c64_h56_k3_f16`, from
`vpux-translate --import-IE`, back to `vpux-opt` in six forms. Three were
accepted and gave the installed blob apart from the 38 bytes of
`info.compiler.hash` (packaged, sha256 000c7d6b..., the N0 blob that ran
on the NPU): the custom form without locations, the custom form with
locations, and the generic op form with constants left in custom form.
Three were refused: the fully generic form and Intel's own bytecode, both
because a `const.Declare` constant in generic form names an attribute
(`#const.Contentdense`) Intel's parser does not read back; and a module
without the `net.NetworkInfo` op, on which `vpux-opt` stops with an
access violation (0xC0000005). So the hand-off is text, in the custom op
form, with the network info. Bytecode is not an option even in principle:
it would tie the emitter to the fork's MLIR version.

Two further requirements came out of compiling `lenet`:

- **Every op needs a unique fused location.** Intel's location verifier
  (run as a pass in the pipeline) requires each op not at a file location
  to carry a fused location with a name unique in the module. Intel's
  importer text for `lenet` without `--mlir-print-debuginfo` fails it with
  duplicated names (D-0106). The emitter writes
  `loc(fused<{name = "<layer>", type = "<OpenVINO type>"}>["<layer>"])` on
  every op, with the layer names the serializer writes.
- **Names follow the serializer.** The network info's names and the
  layer names are the ones Intel's importer would read from the OpenVINO
  IR the serializer writes for the same module (OVIRToIR.cpp's rules), so
  the blob's metadata names the same tensors on both routes.

### The emitter

`lib/Target/IntelIE/OVIRToIE.cpp`, registered in `npu-translate` as
`--ovir-to-intel-ie`, reads the `ovir` module after ADR 0033's precision
policy (the module the serializer reads) and writes one IE op or
`const.Declare` per `ovir` op: Constant, Convert, Convolution, Add, Relu,
MaxPool, Reshape and MatMul, at the boundary static shape f32 and f16
tensors. Anything else is refused by a named diagnostic, and nothing is
written for a refused module. It writes the ops as the `ovir` module has
them; it does not repeat the nGraph passes Intel's importer runs before it
creates IE (for `lenet`, the importer transposes each MatMul's weights and
reshapes each bias, and leaves a dead shape constant). Intel's IE passes
bring both forms to the same IR (below).

### The backend option

`npu-compile --backend hybrid` (offline only, opt in) runs the lowering
as before, then the emitter, then the self-built `vpux-opt` and
`vpux-translate` with the NPU hidden from their process (the Level Zero
loader pointed at a driver that does not exist), and writes the bare ELF
as `NAME.blob`, with `NAME.ie.mlir` and the manifest
(`npu-compile-manifest/1+hybrid`, with the tools' sha256 and every
command). The tools are found through `NPU_INTEL_TOOLS_DIR` (default the
N0 build) and TBB through `NPU_INTEL_TBB_DIR`. Without them it exits 3.
The default backend, `openvino`, is untouched: the same five members give
the same blobs, byte for byte, as before N2
(`experiments/n2/default-path.json`).

The bare ELF is what the driver loads; the OpenVINO plugin wraps it in a
container (padding to a 4096 byte page and a metadata record ending in
the payload size and `OVNPU`). For comparison and for the attended run,
`scripts/n2_hybrid.py` packages the hybrid ELF with the installed blob's
own record, which is valid when the padded sizes are equal, as they are
for both models.

### The result

Both N2 models compile through the hybrid path to the installed
compiler's blob apart from `info.compiler.hash`
(`experiments/n2/hybrid.json`; the prediction
`experiments/predictions/n2-hybrid-blobs.md`, committed first, is
confirmed 2 of 2). For `mb_conv_c64_h56_k3_f16` the emitter's IE equals
the importer's at the IE entry. For `lenet` it differs at the entry in
the three places the prediction named; after Intel's IE passes, six
constants still differ in how they are written (base array and lazy
transformation list), each holds the same values, and the final types are
equal, so everything below is the same.

### The licence reading

This follows ADR 0064's reading of the same repositories at the same
commits (npu_compiler 2504676, Apache-2.0, no NOTICE file), plus OpenVINO
88f8c6bf7c46 (Apache-2.0) for the container.

- What crosses into this repository is the input language of Intel's
  tools: op names (`IE.Convolution`, `const.Declare`, `net.NetworkInfo`),
  attribute names and their printed spelling (`dilations`, `pads_begin`,
  `#IE.auto_broadcast_type<NUMPY>`, `#const.Reshape<...>`), and the shape
  of the module Intel's importer prints. These are the interface a user of
  `vpux-opt` writes against, as the op names of OpenVINO IR are for the
  serializer (ADR 0035). They were taken from the self-built tools' own
  printed output and the public dialect definitions, and are restated in
  this project's own C++, which is written from scratch and links nothing
  of Intel's. No code, comment, declaration or file of Intel's is copied,
  so the emitter is this project's work under its MIT licence.
- The container facts (the page size 4096, the magic `OVNPU`, the record
  ending in a 64 bit size) are numbers restated from OpenVINO's plugin
  sources (`compiler_adapter`, `metadata.cpp`, `utils.hpp`) at the pinned
  commit, in this project's own Python.
- Intel's tools run on this laptop only, from the N0 build outside the
  repository; nothing of theirs is distributed. Intel's IE text, the
  hybrid blobs and the weights are written under `C:\dev\n0\work` and
  never committed; the records hold hashes, sizes and the differences.
- The tests under `test/Target/IntelIE` check this project's output with
  this project's expected text; they hold op and attribute names only.

## Consequences

- `npu-compile --backend hybrid` compiles both N2 models to a blob that is
  the installed blob apart from the hash. A model with an op outside the
  eight is refused by name.
- The hybrid backend needs the N0 build; CI has none, so CI runs the
  emitter's lit tests and the Python logic, and the tests that run
  `vpux-opt` skip there with the reason.
- The emitter tracks Intel's printed syntax at 2504676. A newer Intel
  compiler may change the IE dialect; the Stage A script and the
  `vpux-opt` tests are the check to rerun.
- A hybrid blob that is new code (any byte outside the hash) is never run
  on the device without the owner's approval of its sha256, and then only
  through `scripts/n2_device_run.py`, attended.

## Alternatives considered

- **Bytecode.** Refused by Intel's own reader for the same reason as the
  generic form, and tied to the fork's MLIR version.
- **Link Intel's dialects into this project.** Two MLIR versions in one
  process, and Apache-2.0 code and the whole npu_compiler build in this
  project's build and CI.
- **A lower level (VPU or VPUIP).** Needs tiling and memory decisions this
  project does not make yet; N3 is where they start.
- **Repeat the importer's nGraph passes in the emitter.** Not needed for
  the blob (Intel's IE passes do the same), and it would copy behaviour
  rather than write the ops as they are.

## Addendum (2026-12-27): Device run

The owner approved running the two hybrid blobs on the NPU,
`mb_conv_c64_h56_k3_f16` (sha256 000c7d6b...) and `lenet` (sha256
f25b7aad...), attended, and they ran on 2026-12-27 as N2-C, after N2
merged (`scripts/n2_device_run.py` at 9c2d723,
`experiments/n2/device-run.json`). The prediction
(`experiments/predictions/n2-device-run.md`, committed at df7237f before
the run) is confirmed on every count:

- the guard passed before any device contact: each installed blob is the
  known-good blob of `experiments/p4/suite_o0.json`, each hybrid sha256 was
  on the command line, npu-objdump read each hybrid blob whole, and the 38
  differing bytes all lie in `info.compiler.hash`, so the check was
  bitwise;
- npu-run ran, per member, the installed blob, the hybrid blob and the
  installed blob again on three seeded inputs (seeds 20261223 to
  20261225): 18 calls with no timeout or failure, each deterministic
  within itself, the driver `npu_level_zero_umd.dll` 32.0.100.4841 in
  every call;
- for every member and input the hybrid output is byte equal to the
  installed output (maximum absolute difference 0), the two installed
  runs agree byte for byte, and the installed output is within the
  derived FP16 tolerance of the reference interpreter (worst ratios
  0.187, 0.164 and 0.186 for the convolution, 0.193, 0.256 and 0.151 for
  `lenet`). The convolution's output hashes are N0-C's.

So the hybrid path's blobs compute on the device exactly what the
installed compiler's blobs compute, for these two models: N2's gate, one
suite model running through the hybrid path, is met. The approval
covered these two blobs only; every later N phase blob needs the owner's
own approval before it runs on the device, and runs attended.
