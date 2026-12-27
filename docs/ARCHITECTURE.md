<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Architecture

*Diataxis type: explanation.*

This document explains how release 3.1.0 is put together: the layers a
model passes through on its way from ONNX to the Intel NPU 5010, which of
them this project owns, and how its results are checked and measured. The
reference for each part is the document it links to; this one says why the
parts are where they are. The index of every document is
[README.md](README.md).

## What this project owns, and what Intel's compiler does

The default path, all of release 3.0.0, is the spec's **Option 1** (owner
decision of 2026-12-22). This project owns the ONNX frontend, its two MLIR dialects (`npu` and
`ovir`), the passes that run on them, the serializer to OpenVINO IR, a
Level Zero runtime (`npu-run`), a blob inspector (`npu-objdump`), the
references every device output is checked against, and the measurement
harness. **Intel's NPU compiler generates the native code.** It receives
OpenVINO IR through its public input contract and does everything a blob
contains below that: tiling, scheduling, layout, fusion, the choice of DPU
or SHAVE for each layer, and the DMA and barrier program.

That split is law 4 of the spec in practice: work Intel's compiler does is
never credited to this project. A gain is credited to one of this
project's passes only when a leave one out ablation shows it with the
compiler, its type, the driver and OpenVINO held fixed
([PASSES.md](PASSES.md), ADR 0060). Native code generation, the spec's
Option 2 (spec Section 19), ships in release 3.1.0 as opt-in,
experimental backends beside that path (ADR 0068; the hybrid, native and
program writer paragraphs below); the default path is unchanged.

## The layers, from ONNX to the device

```
ONNX model (opset 23)
  |  npu_frontend.import_model                 this project, Python
  v
npu dialect (tensor level, quantize and dequantize as ops)
  |  -O1 / -O2 passes, npu-opt                  this project, C++
  v
npu dialect, optimized (and quantized at -O2)
  |  convert-npu-to-ovir (npu-opt --npu-o0)     this project, C++
  v
ovir dialect (one op per OpenVINO opset op)
  |  npu-translate --ovir-to-ir                 this project, C++
  v
OpenVINO IR v11 (.xml, .bin)
  |  OpenVINO compile_model(..., "NPU")         Intel: PLUGIN or DRIVER compiler
  v
NPU blob (the driver's native graph format)
  |  npu-run (Level Zero) or OpenVINO           this project / Intel
  v
NPU 5010: DPU, SHAVE and DMA engines, 3 tiles
```

`npu-compile` (`python -m npu_compile`) drives the whole chain and writes
a manifest of everything that made the blob: the git sha, the sha256 of
every intermediate file and tool, the OpenVINO, compiler and driver
versions, and the compile pins ([PIPELINE.md](PIPELINE.md)).

### The frontend

The importer maps each ONNX node to `npu` ops through a mapping table and
refuses, by name, every attribute or form it does not implement, so a
model is either imported faithfully or not at all. It emits textual
generic MLIR that `npu-opt` verifies (ADR 0028). The numpy reference
interpreter (`npu_frontend.refexec`) executes the same `npu` module in
float64 and gives each output a tolerance derived for the precision the
device ran at (ADR 0029, ADR 0037). The importer core, the interpreter and
the seeded model generator are ported from v2 (ADR 0027). Reference:
[FRONTEND.md](FRONTEND.md).

The **suite** is 38 members: four trained CNNs (`resnet18`,
`mobilenet_v2`, `mobilenet_v3_small`, `efficientnet_b0`), ViT-Tiny, seven
seeded synthetic graphs, 22 float microbenchmarks and four QDQ
microbenchmarks that arrive quantized. `models/suite.json` pins every
weight and export by sha256 (ADR 0030); CI refetches and re-exports it
and fails on a hash mismatch.

### The dialects

- **`npu`** is the tensor level dialect: the ops the suite needs (ADR
  0022), with verifiers and folders, and quantization as explicit
  `npu.quantize` and `npu.dequantize` ops (ADR 0024). Reference:
  [DIALECT_REFERENCE.md](DIALECT_REFERENCE.md), generated from the ODS
  source and checked current in CI.
- **`ovir`** mirrors the OpenVINO opset ops the lowering emits, one op per
  OpenVINO op, with the opset pinned (ADR 0032). It exists so that the
  serializer is a printer with no decisions in it. Reference:
  [OVIR_REFERENCE.md](OVIR_REFERENCE.md).

Law 2 (reachability) ties them to the device: no `npu` op that represents
imported computation exists unless it is importable, lowerable,
serializable, accepted by Intel's compiler for NPU 5010, executed on the
NPU and used by a suite member. `scripts/check-reachability.py` checks the
evidence files in CI; [EXEMPTIONS.md](EXEMPTIONS.md) lists the dated
exemptions.

### The passes, per level

| Level | Passes, in order | What they decide |
|---|---|---|
| `-O0` | `convert-npu-to-ovir` | the precision policy: f16 compute, f32 at the boundary, quantize and dequantize pairs as FakeQuantize (ADR 0033, ADR 0038) |
| `-O1` | `canonicalize` (eight named patterns), `cse`, the lowering | hygiene, which Intel's compiler already does: 37 of 38 blobs are unchanged (ADR 0056) |
| `-O2` | `npu-fold-hard-sigmoid`, `npu-quantize` with the mixed precision policy, `canonicalize`, `cse`, the lowering | the decisions Intel's compiler does not make: INT8 from this project's calibration, which layers stay f16, one SHAVE to DPU rewrite (ADR 0057 to 0059) |

Reference: [PASSES.md](PASSES.md) for the passes and their ablations,
[QUANTIZATION.md](QUANTIZATION.md) for calibration, the INT8 lowering and
the D-0080 guard.

### Code generation through Intel's compiler

The serializer writes OpenVINO IR version 11 (ADR 0035). OpenVINO's NPU
plugin compiles it with pinned properties: compiler type PLUGIN (ADR
0034), `NPU_PLATFORM=5010` offline, `INFERENCE_PRECISION_HINT=f16` and
`PERFORMANCE_HINT=LATENCY`. The INT8 builds of `mobilenet_v3_small` and
`efficientnet_b0` use the DRIVER compiler type (ADR 0054). Offline
compilation needs no NPU, which is how CI compiles every member for the
5010 on a hosted runner (ADR 0016).

Two upstream defects shape this layer. Intel's compiler drops a
standalone per tensor FakeQuantize that no quantized op follows (D-0080,
openvinotoolkit/openvino#40750), which is why every INT8 build passes the
D-0080 guard before any number is reported for it (ADR 0050). NNCF's
depthwise weight quantizers with limits per kernel column compute wrong
outputs on the NPU (D-0089, openvinotoolkit/openvino#41576). P7 and P8
also logged D-0093 and D-0099 as quantizers the compiler drops; the P9
recheck showed those pairs are in their blobs, and only inert on the
device at the guard's inputs (D-0100).

**The hybrid backend** (Option 2, N2, ADR 0065) is an opt-in second
route: `npu-compile --backend hybrid` hands the same `ovir` module to
Intel's compiler one level lower, as IE dialect text written by
`lib/Target/IntelIE` (`npu-translate --ovir-to-intel-ie`), and Intel's
self-built backend (`vpux-opt`, `vpux-translate`, from the N0 build, with
the NPU hidden) finishes the ELF. The two MLIR builds never share a
process: the hand-off is text. For both N2 models the blob is the
installed compiler's apart from `info.compiler.hash`. The default route
above is unchanged.

**The native backend** (Option 2, N3, ADR 0066) is the third, also opt
in: `npu-compile --backend native` (`npu-translate --ovir-to-native`)
writes the blob itself, for one FP16 convolution on one tile.
`lib/Target/NPUNative/OVIRToNative.cpp` reads the layer from the `ovir`
module and refuses anything else by name; `Emitter.cpp` builds the plan
Intel's compiler uses for that layer (two DMA ports, an NCE permute, the
convolution, five barriers, FWLM), computes every descriptor field from a
cited rule and writes it by register and field name through
`npu-objdump`'s own register tables (`lib/ObjDump/NPU5010Registers.inc`);
`Elf.cpp` writes the ELF. No Intel tool and no blob is involved, and no
blob byte enters it: Intel's one-tile blob only checks it
(`scripts/n3_compare.py`), and `scripts/n3_validate.py` checks any 5010
blob statically before a device run.

**The program writer** (Option 2, N4, ADR 0067) extends the native
backend to a small network and to the 5010's three tiles:
`npu-compile --backend native --tiles N` (`npu-translate --ovir-to-native
--native-tiles=N`). `OVIRToNative.cpp` routes N3's one convolution on one
tile to N3's emitter, unchanged, and anything more to
`lib/Target/NPUNative/Program.cpp` (`Network.h`), which writes its own
plan: a height split in which each tile computes its band of output rows
from an overlapping band of input rows, alone; constants broadcast once;
one barrier per tensor, none reused; the shared encoder in `Encoding.h`.
`scripts/n4_compare.py` compares its blobs with Intel's by structure and
field, `scripts/n4_validate.py` adds five checks of programs over several
tiles (barrier order, per-tile tasks, CMX per tile, DMAs to and from
every tile, intermediates), and `scripts/n4_device_run.py` is the
guarded, attended device run. After D-0113 both writers take a variant's
input rows from one rule (`inputForOutput` in `Encoding.h`), and the
validator's `idu_workloads` checks it; the second attended run
(`scripts/n4c_device_run.py`) ran the fixed three-tile blobs. Release
3.1.0 ships the three as opt-in and experimental (ADR 0068).

## The runtime and the oracle

`npu-run` loads `ze_loader.dll`, creates the graph from a blob through the
Level Zero graph extension, binds one host buffer per argument, and times
each execution between two global timestamps on the device, with a
timeout on every wait (ADR 0019). `npu-objdump` lists a blob's ELF
sections, symbols and metadata (ADR 0020). Reference:
[RUNTIME.md](RUNTIME.md).

**The oracle** is OpenVINO's own runtime on the same blob: `npu-run` must
agree with it bitwise (ADR 0021). The device is deterministic: a blob run
twice on the same input gives the same bits, which is what makes a
bitwise oracle, a device differential (the D-0080 guard) and the D-0100
presence check possible.

**Law 1**: every device output of a suite member is checked against two
references, the numpy reference interpreter and onnxruntime on the CPU,
under a tolerance derived for its precision (FP16 from the measured
kernel error, INT8 with the quantizers' deterministic bound). A check that
cannot be made fails. `scripts/levels_agreement.py` runs the 38 members
at all three levels against both (`experiments/p8/levels/`).

## The measurement path

`scripts/run_benchmarks.py` measures a cell (member, level, compiler type)
by the P5 protocol: a fresh process per session, a warmup of 2000 ms
because the NPU's clock ramps from idle (ADR 0041,
`experiments/p5/clock_ramp.json`), then 200 timed runs, in six sessions.
Device time comes from the device's timestamps, host latency adds the
submission and the waits, and throughput uses four requests in flight
through OpenVINO (ADR 0040). Every result file carries the full version
manifest law 3 asks for: git sha, NPU driver, compiler version and type,
OpenVINO, device architecture, power source and power mode (ADR 0039).

`scripts/regression_baseline.py` checks a run against bands derived from
the variance study (ADR 0044); predictions are committed before the
measurement that answers them, and `test_predictions.py` checks the order
in git. The per layer profile comes from the driver's profiling query,
lined up by layer name (D-0086). The cost model (`npu_cost`) predicts each
layer's busy time from the IR, fitted on single op sweeps and validated on
the suite, with its error reported as measured (ADR 0045, ADR 0046).
Reference: [MEASUREMENT.md](MEASUREMENT.md), [COST_MODEL.md](COST_MODEL.md).

Every number in the README traces to a committed result
(`test/Python/test_traceability.py`), and every number in the report is a
macro generated from committed results (`report/scripts/results_to_tex.py`,
`test/Python/test_report_macros.py`).

## Where everything else is

| Document | Type | What it holds |
|---|---|---|
| [BUILD.md](BUILD.md) | how-to | building on Windows, from source or with the published LLVM package |
| [FRONTEND.md](FRONTEND.md) | reference | the importer, the mapping, the refusals, the reference interpreter |
| [DIALECT_REFERENCE.md](DIALECT_REFERENCE.md) | reference | every `npu` op, generated |
| [OVIR_REFERENCE.md](OVIR_REFERENCE.md) | reference | every `ovir` op, generated |
| [PIPELINE.md](PIPELINE.md) | reference | `npu-compile`, the lowering, the serializer, the agreement run |
| [PASSES.md](PASSES.md) | reference | the levels, each pass, its ablation |
| [QUANTIZATION.md](QUANTIZATION.md) | reference | calibration, INT8, the guard, accuracy, the audit |
| [COST_MODEL.md](COST_MODEL.md) | reference | the per layer cost model and its error |
| [MEASUREMENT.md](MEASUREMENT.md) | reference | the harness, the result schema, the bands, the predictions |
| [RUNTIME.md](RUNTIME.md) | reference | `npu-run`, `npu-objdump`, the oracle |
| [GATES.md](GATES.md) | reference | every gate and the proof that it can fail |
| [RELEASE.md](RELEASE.md) | reference | the definition of done and its evidence |
| [EXEMPTIONS.md](EXEMPTIONS.md) | reference | reachability exemptions |
| [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) | explanation | the index of the ADRs in [adr/](adr/) |
| [DEFECT_LOG.md](DEFECT_LOG.md) | log | every defect, with its reproduction |
| [ENGINEERING_LOG.md](ENGINEERING_LOG.md) | log | what each session did |
| [BREAKING_CHANGES.md](BREAKING_CHANGES.md) | reference | v2 to v3, and every break since |
| [PHASE_STATE.md](PHASE_STATE.md) | log | where the work stands, and the post-release list |
