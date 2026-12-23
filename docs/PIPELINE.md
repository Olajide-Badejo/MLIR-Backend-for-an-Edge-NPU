<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The compile pipeline: npu-compile, the -O0 lowering and npu-translate

*Diataxis type: reference.*

`npu-compile` turns an ONNX model into an Intel NPU blob. The first three
stages are this project's; the last is OpenVINO's NPU plugin, whose
compiler does all the optimisation a blob contains (law 4).

| Stage | Tool | Output | Decided by |
|---|---|---|---|
| Import | `npu_frontend.import_model` | `NAME.npu.mlir`, verified by `npu-opt` | [FRONTEND.md](FRONTEND.md), ADR 0028 |
| Name | `npu_compile.name_signature` | `ovir.name` on arguments and results | the ONNX input and output names |
| Lower (-O0) | `npu-opt --npu-o0` | `NAME.ovir.mlir` | ADR 0033 (precision policy) |
| Serialize | `npu-translate --ovir-to-ir` | `NAME.xml`, `NAME.bin` | ADR 0035 |
| Compile | OpenVINO `compile_model(..., "NPU")`, `export_model` | `NAME.blob` | ADR 0034 (pins) |

A manifest, `NAME.manifest.json`, records what made the blob.

## npu-compile

```
python -m npu_compile MODEL.onnx --out-dir DIR [--name NAME]
    [--mode offline|device|both] [--compiler-type PLUGIN|DRIVER]
    [--repeats N]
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

Exit status: 0 compiled; 1 a stage failed, and the message names the
stage (`name`, `lower`, `serialize`, `compile`); 3 the OpenVINO install has
no NPU compiler that loads (the Linux wheel, D-0075).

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
| `compiles` | Per mode: the configuration, blob sha256 and size, cold and warm compile times in ms, and whether the repeats gave the same blob. |
| `offline_equals_device` | With `--mode both`. |
| `blob` | The kept blob's file, sha256 and size. |

No manifest holds an absolute path.

## The -O0 lowering

`npu-opt --npu-o0` runs one pass, `--convert-npu-to-ovir`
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

## Running a model on the NPU and checking it

`scripts/npu_agreement.py` is P4 part A's end to end run. Per member it
calls npu-compile (`--mode both`, in a fresh process so the first compile
is cold), runs the blob through `npu-run` and through OpenVINO's
`import_model` and requires them to agree bitwise, and compares the NPU's
output with onnxruntime (f32) and with the reference interpreter. The
tolerance is the reference interpreter's error scale for an f16
evaluation (`refexec.execute(precision="f16")`) times
`tolerances.CONFIDENCE`, and is **provisional** until part B measures the
NPU's own kernels. Every device wait has a timeout; a timeout stops the
run (exit 3) and nothing is done to the device.

```
python scripts/npu_agreement.py [--members conv,lenet] [--json PATH] [--work DIR]
```

The committed result is `experiments/p4/part-a.json`, summarised in
`experiments/p4/README.md`.
