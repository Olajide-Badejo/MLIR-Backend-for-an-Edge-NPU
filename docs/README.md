<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Documentation

*Diataxis type: reference (index).*

The documents of release 3.1.0, by the kind of question they answer. Start
with [ARCHITECTURE.md](ARCHITECTURE.md) for how the parts fit together.

## Explanation

| Document | What it explains |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the layers from ONNX to the NPU, what this project owns and what Intel's compiler does, the runtime, oracle and measurement paths |
| [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) | the index of the architecture decision records in [adr/](adr/), 0015 onwards |

## How-to

| Document | Task |
|---|---|
| [BUILD.md](BUILD.md) | build on Windows, from an LLVM built from source or from the published LLVM package; run the checks |
| [MEASUREMENT.md](MEASUREMENT.md) | run the benchmark harness and the regression check (with its reference sections) |
| [QUANTIZATION.md](QUANTIZATION.md) | calibrate, quantize, guard and evaluate an INT8 model (with its reference sections) |
| [COST_MODEL.md](COST_MODEL.md) | sweep, calibrate and validate the cost model (with its reference sections) |
| [OPTION2.md](OPTION2.md) | Option 2, released in 3.1.0 as opt-in, experimental backends: build Intel's NPU compiler from source and use it beside the installed OpenVINO; produce the compiler's view of a blob and decode it with `npu-objdump --decode`; compile through the hybrid path (`npu-compile --backend hybrid`) and prepare its attended device run; write a blob with this project's own emitter (`npu-compile --backend native`), on one to three tiles and for a small network (`--tiles`), compare and validate it, and prepare its attended device run; N0's to N4's results and the device recovery steps |

## Reference

| Document | What it describes |
|---|---|
| [FRONTEND.md](FRONTEND.md) | the ONNX importer, its mapping and refusals, the reference interpreter |
| [DIALECT_REFERENCE.md](DIALECT_REFERENCE.md) | every op of the `npu` dialect (generated from ODS) |
| [OVIR_REFERENCE.md](OVIR_REFERENCE.md) | every op of the `ovir` dialect (generated from ODS) |
| [PIPELINE.md](PIPELINE.md) | `npu-compile`, the lowering, the serializer, the agreement run |
| [PASSES.md](PASSES.md) | the optimization levels, every pass, its ablation |
| [RUNTIME.md](RUNTIME.md) | `npu-run`, `npu-objdump` (with `--decode`), the oracle |
| [HARDWARE_NOTES.md](HARDWARE_NOTES.md) | how Intel's public compiler programs the NPU 5010 for single-layer networks: ELF structure, CMX layout, barriers, DPU and DMA descriptors with every field, each fact cited and checked against seven blobs (N1); the program plan for one convolution on one tile (N3), and for a small network and a split over three tiles (N4) |
| [GATES.md](GATES.md) | every CI and local gate, and the proof that each can fail |
| [RELEASE.md](RELEASE.md) | the evidence for each release: Option 2's gates for 3.1.0 with the offline regression check, and the definition of done of 3.0.0 |
| [EXEMPTIONS.md](EXEMPTIONS.md) | the reachability exemptions |
| [BREAKING_CHANGES.md](BREAKING_CHANGES.md) | v2 to v3, and every deliberate break since |

## Logs

| Document | What it records |
|---|---|
| [PHASE_STATE.md](PHASE_STATE.md) | where the work stands, and the post-release list |
| [ENGINEERING_LOG.md](ENGINEERING_LOG.md) | what each session did, with commands and outcomes |
| [DEFECT_LOG.md](DEFECT_LOG.md) | every defect, with its reproduction and resolution |
| [../CHANGELOG.md](../CHANGELOG.md) | the changes per release and phase |

## Elsewhere in the tree

- `report/`: the LaTeX report of 3.1.0 (3.0.0's, with the section on
  native code generation); every number in it is a macro generated from
  committed results (`report/scripts/results_to_tex.py`).
- `experiments/`: every committed result, each with its version manifest.
- `experiments/p4/README.md`: the summary of the suite's first run on the
  NPU.
