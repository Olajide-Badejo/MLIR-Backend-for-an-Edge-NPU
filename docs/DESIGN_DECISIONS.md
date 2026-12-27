<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Design decisions

*Diataxis type: explanation (index).*

The index of the architecture decision records of release 3.0.0, in
[`docs/adr/`](adr/). Each record has a title, status, date, context, decision
and consequences. A decision that changes is not edited in place: the old
record is marked superseded and a new one is written.

Numbering starts at **0015**. Records 0001 to 0014 belong to v2 (0001 to 0010
on `main`, 0011 to 0014 on `phase/p14-int8`) and stay readable at tag
`v2.0.0`; none of them governs 3.0.0.

| Number | Title | Status | Date |
|---|---|---|---|
| 0015 | [Pin upstream LLVM `llvmorg-23.1.8`, built natively with MSVC, not Intel's LLVM fork](adr/0015-llvm-23-1-8-native-msvc.md) | Accepted | 2026-12-22 |
| 0016 | [CI uses a prebuilt LLVM release asset and compiles NPU blobs offline](adr/0016-ci-prebuilt-llvm-and-offline-npu-compile.md) | Accepted | 2026-12-22 |
| 0017 | [Tooling ported from v2 at e1a94d3](adr/0017-tooling-ported-from-v2.md) | Accepted | 2026-12-22 |
| 0018 | [Vendor the Level Zero and NPU extension headers; load `ze_loader.dll` at run time](adr/0018-level-zero-headers-and-runtime-loading.md) | Accepted | 2026-12-23 |
| 0019 | [npu-run: one blob, one graph, timeouts everywhere, numbers as distributions](adr/0019-npu-run-runtime-design.md) | Accepted | 2026-12-23 |
| 0020 | [npu-objdump parses blobs with llvm::object; npu_compiler_elf is not used](adr/0020-npu-objdump-parser.md) | Accepted | 2026-12-23 |
| 0021 | [The correctness baseline on the NPU is bitwise equality, per blob and driver](adr/0021-bitwise-oracle-and-determinism.md) | Accepted | 2026-12-23 |
| 0022 | [The `npu` op set is the suite census: value semantics, static shapes, no encoding](adr/0022-npu-op-set-from-the-suite-census.md) | Accepted | 2026-12-23 |
| 0023 | [ViT-Tiny is the suite's transformer, not a small BERT](adr/0023-vit-tiny-is-the-suite-transformer.md) | Accepted | 2026-12-23 |
| 0024 | [Quantization is explicit `npu.quantize` and `npu.dequantize` ops, not `!quant.uniform` types](adr/0024-quantization-as-explicit-quantize-dequantize-ops.md) | Accepted | 2026-12-23 |
| 0025 | [Dialect machinery ported from v2 at e1a94d3: the reference, reachability and shape arithmetic](adr/0025-dialect-machinery-ported-from-v2.md) | Accepted | 2026-12-23 |
| 0026 | [ONNX opset 23, and the pins of the frontend and of the suite's export stack](adr/0026-onnx-opset-23-and-the-frontend-pins.md) | Accepted | 2026-12-23 |
| 0027 | [The ONNX frontend and the synthetic models ported from v2 at e1a94d3](adr/0027-onnx-frontend-ported-from-v2.md) | Accepted | 2026-12-23 |
| 0028 | [The importer writes generic MLIR text with hexadecimal weights, verified by `npu-opt`](adr/0028-textual-generic-ir-emission-verified-by-npu-opt.md) | Accepted | 2026-12-23 |
| 0029 | [The reference interpreter runs the verified module, and its tolerance is Monte Carlo arithmetic](adr/0029-reference-interpreter-with-monte-carlo-tolerances.md) | Accepted | 2026-12-23 |
| 0030 | [The model suite is a manifest that pins every weight and every export by hash](adr/0030-suite-manifest-and-provenance.md) | Accepted | 2026-12-23 |
| 0031 | [The accuracy evaluation dataset: ImageNetV2, with Imagenette for calibration](adr/0031-evaluation-dataset.md) | Accepted | 2026-12-23 |
| 0032 | [The `ovir` dialect: one op per OpenVINO operation emitted, each pinned to an opset version](adr/0032-ovir-dialect-and-opset-pin.md) | Accepted | 2026-12-23 |
| 0033 | [The -O0 lowering computes in f16, with the precision decisions explicit in the IR](adr/0033-o0-lowering-and-precision-policy.md) | Accepted | 2026-12-23 |
| 0034 | [npu-compile pins NPU_COMPILER_TYPE=PLUGIN and platform 5010](adr/0034-npu-compiler-type-plugin.md) | Accepted | 2026-12-23 |
| 0035 | [The OpenVINO IR serializer: npu-translate --ovir-to-ir, IR version 11, deterministic](adr/0035-openvino-ir-serializer.md) | Accepted | 2026-12-23 |
| 0036 | [An f16 contraction forms its products exactly and sums them in f32](adr/0036-f16-contractions-accumulate-in-f32.md) | Accepted | 2026-12-23 |
| 0037 | [The FP16 tolerance model: the NPU's arithmetic in the reference interpreter](adr/0037-fp16-tolerance-model.md) | Accepted | 2026-12-23 |
| 0038 | [INT8 on the NPU as built: FakeQuantize with f16 limits, weights as Convert, Subtract and Multiply](adr/0038-int8-lowering-as-built.md) | Accepted | 2026-12-23 |
| 0039 | [The result schema, manifest, content hash, predictions and regression baseline, ported from v2 at e1a94d3](adr/0039-result-schema-ported-from-v2.md) | Accepted | 2026-12-23 |
| 0040 | [The benchmark harness, and throughput through OpenVINO's asynchronous API](adr/0040-benchmark-harness-and-throughput-route.md) | Accepted | 2026-12-23 |
| 0041 | [The variance studies: the NPU's clock ramps, cells warm up by time, and the runs per cell](adr/0041-variance-study-and-runs-per-cell.md) | Accepted | 2026-12-24 |
| 0042 | [Energy: no trustworthy NPU power source on Windows 11 Home, so energy is null](adr/0042-energy-measurement.md) | Accepted | 2026-12-24 |
| 0043 | [Coverage floors: a Python floor by coverage.py, and the C++ gap](adr/0043-coverage-floors.md) | Accepted | 2026-12-24 |
| 0044 | [Timing bands from cold and warm sessions, validated in fresh checks](adr/0044-band-robustness.md) | Accepted | 2026-12-24 |
| 0045 | [The cost model's form, its validation target, and the layer inventory](adr/0045-cost-model-form-and-layer-inventory.md) | Accepted | 2026-12-24 |
| 0046 | [The cost model's calibration on a sweep, and its validation on the suite](adr/0046-cost-model-calibration-and-validation.md) | Accepted | 2026-12-24 |
| 0047 | [The cross-check against Intel's VPUNN cost model](adr/0047-intel-cost-model-cross-check.md) | Accepted | 2026-12-24 |
| 0048 | [Calibration: the statistics route, the splits and the four methods](adr/0048-calibration-statistics-and-methods.md) | Accepted | 2026-12-24 |
| 0049 | [The quantization pass, `npu-quantize`, and what stays float](adr/0049-quantization-pass-and-float-policy.md) | Accepted | 2026-12-24 |
| 0050 | [The D-0080 guard: a model is INT8 only if the device shows it](adr/0050-the-d0080-guard.md) | Accepted | 2026-12-24 |
| 0051 | [ImageNetV2 as the evaluation set, and its label mapping](adr/0051-imagenetv2-backend-and-label-mapping.md) | Accepted | 2026-12-24 |
| 0052 | [The headline INT8 configuration, and NNCF as the comparator](adr/0052-headline-config-and-nncf.md) | Accepted | 2026-12-24 |
| 0053 | [FP8 on the NPU 5010: accepted as storage, dropped as arithmetic](adr/0053-fp8-on-the-npu-5010.md) | Accepted | 2026-12-24 |
| 0054 | [The compiler type of INT8 results: DRIVER where the guard failed PLUGIN](adr/0054-int8-compiler-type.md) | Accepted | 2026-12-24 |
| 0055 | [The INT8 accuracy audit: the collapses come from the policy and the method, and NNCF's failures from the compiler](adr/0055-int8-accuracy-audit.md) | Accepted | 2026-12-24 |
| 0056 | [-O1 is hygiene: canonicalization and CSE, with no gain expected on the device](adr/0056-o1-hygiene.md) | Accepted | 2026-12-25 |
| 0057 | [Mixed precision at -O2: the layers whose quantizer alone breaks the output stay float](adr/0057-mixed-precision-by-layer-sensitivity.md) | Accepted | 2026-12-25 |
| 0058 | [SHAVE to DPU at -O2: the hard sigmoid folds into its convolution; attention and normalization have no DPU route](adr/0058-shave-to-dpu-hard-sigmoid-fold.md) | Accepted | 2026-12-25 |
| 0059 | [What -O2 is, and what it does to a member without calibration data](adr/0059-o2-composition.md) | Accepted | 2026-12-25 |
| 0060 | [The P8 ablation: what counts as a gain, and what each pass gained](adr/0060-ablation-rule-and-results.md) | Accepted | 2026-12-25 |
| 0061 | [CPU partitioning: measured, and not built](adr/0061-cpu-partitioning.md) | Accepted | 2026-12-25 |
| 0062 | [The 3.0.0 report: v1's structure, every number a generated macro](adr/0062-the-report-ported-from-v1.md) | Accepted | 2026-12-25 |
| 0063 | [N0: building Intel's NPU compiler from its public sources](adr/0063-n0-building-intels-npu-compiler.md) | Accepted | 2026-12-25 |
| 0064 | [N1: decoding NPU 5010 descriptors in npu-objdump](adr/0064-n1-descriptor-decoder.md) | Accepted | 2026-12-26 |
| 0065 | [N2: the hybrid path hands Intel's compiler IE dialect text](adr/0065-n2-hybrid-path-ie-hand-off.md) | Accepted | 2026-12-27 |
| 0066 | [N3: the project's own emitter writes one convolution for one tile](adr/0066-n3-native-emitter.md) | Accepted | 2026-12-27 |
| 0067 | [N4: the program writer covers a small network and the 5010's three tiles](adr/0067-n4-program-writer-network-and-tiles.md) | Accepted | 2026-12-27 |
| 0068 | [Release 3.1.0: the native and hybrid backends are opt-in and experimental](adr/0068-release-3-1-0-native-backends-opt-in.md) | Accepted | 2026-12-27 |
