<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The compile pipeline: npu-compile, the levels, the lowering and npu-translate

*Diataxis type: reference.*

`npu-compile` turns an ONNX model into an Intel NPU blob. The first three
stages are this project's; the last is OpenVINO's NPU plugin, whose
compiler does all the optimisation a blob contains (law 4).

| Stage | Tool | Output | Decided by |
|---|---|---|---|
| Import | `npu_frontend.import_model` | `NAME.npu.mlir`, verified by `npu-opt` | [FRONTEND.md](FRONTEND.md), ADR 0028 |
| Name | `npu_compile.name_signature` | `ovir.name` on arguments and results | the ONNX input and output names |
| Optimize (-O1, -O2) | `npu-opt`: the level's passes ([PASSES.md](PASSES.md)) | `NAME.npu.mlir` after them | ADRs 0049, 0056 to 0059 |
| Lower | `npu-opt --npu-o0`, or `--npu-o1` after the level's passes | `NAME.ovir.mlir` | ADR 0033 (precision policy) |
| Serialize | `npu-translate --ovir-to-ir` | `NAME.xml`, `NAME.bin` | ADR 0035 |
| Compile | OpenVINO `compile_model(..., "NPU")`, `export_model` | `NAME.blob` | ADR 0034 (pins) |

A manifest, `NAME.manifest.json`, records what made the blob.

## npu-compile

```
python -m npu_compile MODEL.onnx --out-dir DIR [--name NAME]
    [--mode offline|device|both] [--compiler-type PLUGIN|DRIVER]
    [--repeats N] [--level O0|O1|O2]
    [--quantize CALIBRATION.json --quantize-config CONFIG [--keep-float A,B]]
    [--no-fold-hard-sigmoid]
    [--backend openvino|hybrid [--intel-tools DIR]]
```

Run from `python/` (or with `python/` on `PYTHONPATH`); the C++ tools are
found as the frontend finds `npu-opt`: `$NPU_OPT` and `$NPU_TRANSLATE`,
then `$NPU_TOOLS_DIR`, then `build/bin`, then `PATH`.

| Option | Meaning |
|---|---|
| `--mode offline` | Compile with `NPU_PLATFORM=5010`; no NPU needed. The default. |
| `--mode device` | Compile on the NPU present; fails if there is none. |
| `--mode both` | Both; keeps the offline blob and records whether the device blob is byte identical (writing `NAME.device.blob` when it is not). |
| `--compiler-type` | `PLUGIN` (the pin) or `DRIVER` (for comparison). |
| `--repeats N` | Compiles after the first, in the same process (default 2): their times are the warm times, and their blobs must equal the first. |
| `--level` | The optimization level (spec Section 13, [PASSES.md](PASSES.md)): `O0` lowers (the default), `O1` adds the hygiene of ADR 0056, `O2` adds the hard sigmoid fold and, with `--quantize`, INT8. |
| `--quantize CALIBRATION.json` | Quantize to INT8 with the `npu-quantize` pass (ADR 0049) from this calibration statistics file; at `O0` it is P7's route, at `O2` the headline one. Not allowed at `O1`. A build counts as INT8 only with a passing D-0080 guard report ([QUANTIZATION.md](QUANTIZATION.md)). |
| `--quantize-config CONFIG` | The calibration configuration, `<method>-<symmetry>`; goes with `--quantize`. |
| `--keep-float A,B` | Ops the mixed precision policy keeps float (ADR 0057); needs `--quantize`. |
| `--no-fold-hard-sigmoid` | At `O2`, leave hard sigmoids alone (the leave one out ablation of ADR 0060). |
| `--backend` | `openvino` (the default): OpenVINO's NPU plugin compiles the IR, as below. `hybrid` (N2, ADR 0065, offline only): the IE emitter and Intel's self-built backend; see "The hybrid backend". `native` (N3 and N4, ADR 0066 and 0067, offline, `-O0`, no `--quantize`): this project's own emitter of one FP16 convolution for one tile (N3) and program writer of a chain of FP16 convolutions with an optional residual add on one to three tiles (N4, `--tiles 1|2|3`); see "The native backend". |
| `--intel-tools DIR` | With `--backend hybrid`: the directory of the self-built `vpux-opt` and `vpux-translate` (default `$NPU_INTEL_TOOLS_DIR`, then the N0 build). |

Exit status: 0 compiled; 1 a stage failed, and the message names the
stage (`name`, `lower`, `serialize`, `compile`); 2 a usage error (for
example `--intel-tools` without `--backend hybrid`, `hybrid` or `native`
with a mode other than `offline`, or `native` at a level other than
`O0`); 3 the OpenVINO install has no NPU compiler
that loads (the Linux wheel, D-0075), or, with `--backend hybrid`, the
self-built tools are not found.

### The hybrid backend

`--backend hybrid` lowers exactly as the default backend does, then,
instead of serializing to OpenVINO IR, writes the `ovir` module as Intel's
IE dialect text (`NAME.ie.mlir`, `npu-translate --ovir-to-intel-ie`) and
runs the self-built `vpux-opt --platform=NPU5010 --default-hw-mode
--lower-VPUIP-to-ELF` and `vpux-translate --export-ELF` on it, with the
NPU hidden from their process. `NAME.blob` is the bare ELF (the driver
loads it as it is; the OpenVINO plugin's container is not added), beside
`NAME.hybrid.elf.mlir`. The manifest's schema is
`npu-compile-manifest/1+hybrid`; it adds `backend`, the Intel tools'
sha256 and the commands, and records that no device was queried. It needs
the N0 build (`docs/OPTION2.md`); the emitter covers Constant, Convert,
Convolution, Add, Relu, MaxPool, Reshape and MatMul and refuses any other
op by name. The default backend is unchanged by it, byte for byte
(`experiments/n2/default-path.json`).

### The native backend

`--backend native` lowers exactly as the default backend does at `-O0`,
then writes the blob with this project's own emitter
(`npu-translate --ovir-to-native`, `lib/Target/NPUNative`): one FP16
convolution with a constant filter and an optional constant bias add, for
one tile of the 5010 (N3, ADR 0066), or, with N4's program writer (ADR
0067), a chain of FP16 convolutions from the network's input, each with
an optional constant bias, channel scale and ReLU, an optional residual
add of the input (with a ReLU, written FP16 or FP32) and an FP32 input,
split over height on `--tiles 1|2|3` of the 5010's tiles (each tile
computes its band of rows alone). `--tiles` defaults to 1, where N3's
command line is unchanged, and goes with the native backend only. `NAME.blob` is the ELF padded with zeros to 4096
bytes (what OpenVINO hands the driver; no plugin container), beside
`NAME.native.trace.tsv`, every value the emitter set with the source rule
it followed. The emitter runs `--repeats` times and the manifest records
whether every blob equals the first. The manifest's schema is
`npu-compile-manifest/1+native`; it adds `backend`, the trace's sha256,
the platform, the tile count (`native.tiles`), the emit time and the
command (with `--native-tiles=N` when N is above 1), and records
that no device was queried. Any other model is refused by the
emitter's named diagnostic and the compile exits 1 at the `native` stage.
It needs no Intel tools. The default backend is unchanged by it, byte for
byte (`experiments/n3/default-path.json`, `experiments/n4/default-path.json`).

### What OpenVINO is told

| Property | Value | Why |
|---|---|---|
| `NPU_COMPILER_TYPE` | `PLUGIN` | ADR 0034 |
| `NPU_PLATFORM` | `5010` (offline only) | the target; on the device, the device decides |
| `INFERENCE_PRECISION_HINT` | `f16` | the only float value the plugin accepts; the IR is already f16 (ADR 0033) |
| `PERFORMANCE_HINT` | `LATENCY` | the plugin's default, pinned; `THROUGHPUT` gives another blob |

No `CACHE_DIR` is set, so OpenVINO's model cache is off and every compile
compiles.

### The manifest

| Field | Content |
|---|---|
| `git_sha`, `git_dirty` | The commit of this repository, and whether tracked files differ from it. |
| `model` | File name and sha256 of the ONNX bytes. |
| `interface` | The ONNX input and output names, which are the IR's tensor names. |
| `ir` | sha256 of `NAME.npu.mlir`, `NAME.ovir.mlir`, `NAME.xml` and `NAME.bin`, and the weights size. |
| `tools` | Name and sha256 of the `npu-opt` and `npu-translate` that ran. |
| `pins` | Compiler type, platform, inference precision, performance hint. |
| `environment` | OpenVINO and ONNX versions, OS, whether an NPU is present, compiler type and version, driver version, device architecture and name (or why each could not be read), and the cache settings: `CACHE_DIR` and `NPU_BYPASS_UMD_CACHING`. |
| `optimization` | The level, the quantization (calibration file and its sha256, configuration, activations, ops kept float), and whether the hard sigmoid fold ran. |
| `compiles` | Per mode: the configuration, blob sha256 and size, cold and warm compile times in ms, and whether the repeats gave the same blob. |
| `offline_equals_device` | With `--mode both`. |
| `blob` | The kept blob's file, sha256 and size. |

No manifest holds an absolute path.

## The lowering

The level's own passes ([PASSES.md](PASSES.md)) run first; `NAME.npu.mlir`
is the module after them, the one the reference interpreter checks the
device against. Then `npu-opt --npu-o0` (for `-O1` and `-O2`, `--npu-o1`,
which puts the hygiene in front) runs the lowering, `--convert-npu-to-ovir`
(compute precision f16). The precision policy is ADR 0033: f32 arguments
and results get a Convert at the function boundary, f32 weights are
rounded once to f16 constants, integer values are untouched, quantize and
dequantize pairs become FakeQuantize, quantized weights become Convert,
Subtract and Multiply, and an i32 bias folds into one float constant.
What it cannot lower it refuses by name. `--convert-npu-to-ovir=
compute-precision=f32` keeps f32 for CPU semantic checks only.

The op by op mapping is in each `ovir` op's `Serves:` line in
[OVIR_REFERENCE.md](OVIR_REFERENCE.md).

## npu-translate

```
npu-translate --ovir-to-ir --ir-weights=NAME.bin NAME.ovir.mlir -o NAME.xml
```

Writes OpenVINO IR version 11 (ADR 0035). `--ir-weights` is required.
The output is deterministic: the same module gives the same two files.

```
npu-translate --ovir-to-intel-ie NAME.ovir.mlir -o NAME.ie.mlir
```

Writes the same module as Intel's IE dialect text for the hybrid backend
(ADR 0065): `module @main` with a `net.NetworkInfo` op and one IE op or
`const.Declare` per `ovir` op, with the serializer's layer names and a
unique fused location on each. A module it does not cover is refused by
a named diagnostic and nothing is written.

```
npu-translate --ovir-to-native NAME.ovir.mlir [--native-tiles=N] -o NAME.blob
npu-translate --ovir-to-native-trace NAME.ovir.mlir [--native-tiles=N] -o NAME.native.trace.tsv
```

Writes the module as an NPU 5010 blob with this project's own emitter:
N3's (ADR 0066) for one FP16 convolution on one tile, N4's program writer
(ADR 0067) for a chain of convolutions with an optional residual add, or
for more than one tile; the second form writes, instead of the blob,
every value set with the rule it followed. `--native-tiles=N` asks for N
tiles, 1 to 3 (the 5010 has 3). Anything else (another op, a value that
leaves the chain, a stride above 1, a dilation, a non-constant filter, a
split the views do not allow, more barriers than the tiles have, a band
beyond a tile's CMX, the DPU's limits) is refused by a named diagnostic
and nothing is written. The output is deterministic.

## Running a model on the NPU and checking it

`scripts/npu_agreement.py` runs models end to end. Per member it calls
npu-compile (`--mode both`, in a fresh process so the first compile is
cold), runs the blob through `npu-run` and through OpenVINO's
`import_model` and requires them to agree bitwise, and compares the NPU's
output with the reference interpreter and with onnxruntime (f32) under the
derived FP16 tolerance (ADR 0037): `CONFIDENCE` times the interpreter's
error scale for the NPU's arithmetic (`tolerances.NPU_O0`), plus the
deterministic bound of any INT8 quantizer; against onnxruntime the two
evaluations' scales combine. For a trained model it also reports top-1
agreement with onnxruntime over 16 seeded inputs, a sanity signal only.
Every device wait has a timeout; a timeout stops the run (exit 3) and
nothing is done to the device.

```
python scripts/npu_agreement.py [--suite] [--members conv,lenet] [--json PATH] [--work DIR] [--inject flip|offset]
```

`--suite` runs all 38 members of `models/suite.json` and writes
`experiments/p4/suite_o0.json` and the law 2 evidence of the lowering,
serialization, compiler and execution layers; without it the part A
members run and `experiments/p4/part-a.json` is written. `--inject`
proves the checks can fail (nothing is written). The results are
summarised in `experiments/p4/README.md`.

## The measurements behind the tolerance

| Script | Writes | What it settles |
|---|---|---|
| `scripts/accumulation_study.py` | `experiments/p4/accumulation.json` | f16 contractions sum in f32 (ADR 0036) |
| `scripts/npu_kernel_error.py` | `experiments/p4/kernel_error.json` | the NPU kernels' error constants, its flushes below f16's normal range, the FakeQuantize grid (ADR 0037, ADR 0038) |
| `scripts/qdq_profile.py` | `experiments/p4/qdq_profile.json` | the QDQ members' per layer profile (ADR 0038) |

Each needs the NPU. `test_accumulation.py` and `test_tolerance_constants.py`
check the committed results everywhere (CI included) and re-measure on a
machine with the NPU (`-m npu`).

## The serializer fuzz test

`test/Python/test_ovir_fuzz.py` (spec Section 7) generates random `ovir`
modules (`npu_compile.ovir_fuzz`) under fixed seeds and requires each to
serialize to IR that `read_model` reads with the declared ports, or to be
refused with a diagnostic, exit 1 and no files written. CI runs 300 seeds;
`NPU_OVIR_FUZZ_CASES=10000` runs a longer campaign, and
`NPU_OVIR_FUZZ_FIRST` moves the window.
