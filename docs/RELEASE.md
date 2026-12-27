<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Releases: the definition of done, with its evidence

*Diataxis type: reference.*

One section per release, the newest first. Each names its evidence and,
where there is one, the single command that re-verifies it from a
checkout with the project venv (`docs/BUILD.md`, section 2); none of these
commands needs the NPU, because they read the committed results the NPU
produced. The commands that measure again on the device are in each
row's doc.

## Release 3.1.0: Option 2, the native backend (N0 to N4)

3.1.0 is 3.0.0 plus Option 2's planned phases, N0 to N4 (spec Section
19), released on the 3.x line (the owner's decisions of 2026-12-25 and
2026-12-27). The native and hybrid backends are opt-in and experimental
([ADR 0068](adr/0068-release-3-1-0-native-backends-opt-in.md)); the
default path is 3.0.0's, unchanged. No new measurement was made for the
release and nothing ran on the NPU: every device result below was
committed by its phase. The full account is
[OPTION2.md](OPTION2.md) and the report's section "Native code
generation".

### The gates

One row per phase of spec Section 19, with the gate as the spec states
it. "Re-verify" reads the committed records (no device, no N0 build)
unless it says otherwise.

| Phase | Gate (spec Section 19) | Status | Evidence | Script | Re-verify | Merge |
|---|---|---|---|---|---|---|
| N0 | build Intel's compiler from source on this laptop; a self-built blob runs and matches the driver-built output | Met | `experiments/n0/build.json` (the build), `experiments/n0/reproduce.json` (the self-built blob is the installed one apart from the 38 bytes of `info.compiler.hash`; prediction `n0-blob-reproduction` confirmed), `experiments/n0/device-run.json` (N0-C: 9 calls, outputs bit for bit equal; prediction `n0-device-run` confirmed); ADR 0063 | `scripts/n0_reproduce.py`, `scripts/n0_device_run.py` | `python -m pytest test/Python/test_release.py::test_n0_gate_a_self_built_blob_runs_and_matches_the_installed_output test/Python/test_n0_device_run.py` | 113a8fb (#35), N0-C 6bbd720 (#36) |
| N1 | hardware notes from the Apache-2.0 sources only, reviewed against N0 blobs with `npu-objdump` | Met | [HARDWARE_NOTES.md](HARDWARE_NOTES.md) (57 facts, 454 field rows), `experiments/n1/crosscheck.json` (every fact and decoded field agrees on 7 members, 153 field rows checked by a nonzero value), `experiments/n1/reproduce.json` (7 of 7, prediction `n1-blob-agreement` confirmed); `npu-objdump --decode`, ADR 0064 | `scripts/n1_crosscheck.py`, `scripts/n1_register_tables.py --check` (needs the N0 checkout) | `python -m pytest test/Python/test_release.py::test_n1_gate_the_notes_agree_with_the_blobs_through_npu_objdump test/Python/test_n1_crosscheck.py`; lit `test/ObjDump/decode*.test` | f85aa02 (#37) |
| N2 | one suite model runs through the hybrid path | Met | `experiments/n2/stage-a.json`, `experiments/n2/hybrid.json` (`mb_conv_c64_h56_k3_f16` and `lenet`, each the installed blob apart from the compiler hash; prediction `n2-hybrid-blobs` confirmed), `experiments/n2/device-run.json` (N2-C: 18 calls, outputs bit for bit equal; prediction `n2-device-run` confirmed); ADR 0065 | `scripts/n2_hybrid.py`, `scripts/n2_device_run.py` | `python -m pytest test/Python/test_release.py::test_n2_gate_a_suite_model_runs_through_the_hybrid_path test/Python/test_n2_hybrid.py test/Python/test_n2_device_run.py`; lit `test/Target/IntelIE` | 9c2d723 (#38), N2-C 2fd65d3 (#39) |
| N3 | this project's own emitter for DMA plus one DPU convolution on one tile; output matches the reference; timing compared with Intel's blob | Met | `experiments/n3/reference-compile.json`, `experiments/n3/comparison.json` (37 sections equal, 0 differing bytes outside the hash and the performance hints), `experiments/n3/validator.json`, `experiments/n3/device-run.json` (N3-C: 12 calls, the emitter's outputs bit for bit Intel's one-tile blob's and the installed blob's; both timing brackets held; prediction `n3-native-emitter` answered in full); ADR 0066 | `scripts/n3_compare.py`, `scripts/n3_validate.py`, `scripts/n3_device_run.py` | `python -m pytest test/Python/test_release.py::test_n3_gate_the_emitters_output_matches_and_its_timing_is_compared test/Python/test_n3_native_compile.py test/Python/test_n3_validate.py test/Python/test_n3_compare.py`; lit `test/Target/NPUNative` | 16b239b (#40), N3-C f5c9b6f (#41) |
| N4 | multiple tiles, barriers, a small network; a small network runs natively | Met | `experiments/n4/reference.json`, `experiments/n4/comparison.json` (every predicted count matched; verdict explained), `experiments/n4/validator.json`, `experiments/n4/device-run.json` (N4-C's first run: calls 1 to 12 passed, call 13 lost the device; prediction `n4-multi-tile-network` falsified), `experiments/n4/device-run-partial-eval.json`, D-0113 and `experiments/n4/fixed-blobs.json`, `experiments/n4/comparison-n4c.json`, `experiments/n4/device-run-2.json` (the second run: 24 calls passed, `mb_conv` on three tiles bit for bit the installed blob, the network on three tiles bit for bit its one-tile network; prediction `n4c-device-run` holds); ADR 0067 | `scripts/n4_reference.py`, `scripts/n4_compare.py`, `scripts/n4_validate.py`, `scripts/n4_partial_eval.py`, `scripts/n4c_device_run.py` | `python -m pytest test/Python/test_release.py::test_n4_gate_a_small_network_runs_natively test/Python/test_n4_native_compile.py test/Python/test_n4_validate.py test/Python/test_n4_compare.py test/Python/test_n4c_device_run.py test/Python/test_n4_partial_eval.py` | 5aad3ae (#43), N4-C 40504c0 (#44) and a4180f8 (#45) |

The D-0089 record correction, also new since 3.0.0, merged at c053f4a
(#42); it changes no reported result (`experiments/p7/nncf/d0089-impact.json`).
Every prediction file is unedited since it landed
(`test/Python/test_predictions.py`), and every device record was
committed unedited before anything read it.

### What 3.1.0 adds, and how to use it

- **The native backend** (N3, N4): this project's own emitter and program
  writer write the blob for the NPU 5010 from cited public rules:

  ```
  cd python
  ..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\microbenchmarks\mb_conv_c64_h56_k3_f16.onnx --out-dir ..\out\native --backend native
  ..\.venv\Scripts\python -m npu_compile ..\.suite-cache\onnx\synthetic\resnet_block.onnx --out-dir ..\out\native-t3 --backend native --tiles 3
  ```

  or `build\bin\npu-translate.exe NAME.ovir.mlir --ovir-to-native
  [--native-tiles=N] -o NAME.blob` on the `ovir` module npu-compile
  writes. Offline and `-O0` only. Every value is traced
  (`NAME.native.trace.tsv`).
- **The hybrid path** (N2): `npu-compile --backend hybrid`, this
  project's IR as Intel's IE dialect, finished by Intel's self-built
  backend; it needs the N0 build ([OPTION2.md](OPTION2.md), the build
  recipe).
- **The decoder** (N1): `npu-objdump --decode` reads a 5010 blob's
  descriptors, symbols, relocations and CMX layout, described in
  [HARDWARE_NOTES.md](HARDWARE_NOTES.md).
- **The validators**: `scripts/n3_validate.py` and `scripts/n4_validate.py`
  check a 5010 blob statically.
- **The self-built Intel compiler recipe** (N0): [OPTION2.md](OPTION2.md),
  "The build recipe", and `experiments/n0/scripts/`.
- **The D-0089 correction**: [DEFECT_LOG.md](DEFECT_LOG.md), ADR 0055's
  addendum.

A blob either backend writes that has not run on the device before runs
only with the owner's approval of its sha256 and the owner present
(ADR 0068).

### What it does not cover

- **The native backend's subset is small.** FP16 only; convolutions with
  bias, channel scale and ReLU and a residual add; one to three tiles on
  the writer's own plan. INT8, SHAVE tasks, depthwise convolutions,
  pooling, matrix products, strides above one, barrier and CMX reuse are
  refused by name. Four blobs written by this project ran on the device
  (5e0263b9, ca7f3cfe, 2059872b, 716b4aa0); other blobs in the subset
  have been validated, not run.
- **D-0109**: Intel's split of the DMAs between its ports is not
  reproduced, so the emitter's blobs for other single convolutions differ
  from Intel's in structure and have not run.
- **The timing is thin**: 2 timed runs per call in every attended run,
  with the installed blob's time moving within a run. The writer's
  `mb_conv` on three tiles was faster than the installed blob in the
  second N4-C run, and nothing more is claimed.
- **Why the driver's wait** in N4-C's first run lasted about 61 s before
  `ZE_RESULT_ERROR_DEVICE_LOST` is not known; the driver is not public.
- **The hybrid path's code is Intel's**, and it needs Intel's compiler
  built from source, which the release does not ship.

### The default path is unchanged

- **The phases' own checks**: N2, N3, N4 and N4-C each compiled five
  members through the default path and got P4's blobs byte for byte
  (`experiments/n2/default-path.json`, `experiments/n3/default-path.json`,
  `experiments/n4/default-path.json`, `experiments/n4/default-path-n4c.json`).
- **The release candidate's offline regression check**
  (`scripts/r310_regression.py`, `experiments/r310/offline-regression.json`):
  at ea71572, from a clean tree, with the NPU hidden from every compile
  (`ZE_ENABLE_ALT_DRIVERS` pointed at a driver path that does not exist;
  every compile's manifest records no NPU present). Every suite member
  was compiled through the default path in a fresh process, each level as
  P8's levels run compiled it, and every blob compared by sha256 and size
  with the one 3.0.0 recorded:

  | Reference | Cells | Equal byte for byte |
  |---|---|---|
  | P4, `experiments/p4/suite_o0.json`, `-O0` | 38 | 38 |
  | P8, `experiments/p8/levels/<member>.json`, `-O0` (PLUGIN) | 36 | 36 |
  | P8, `-O1` (PLUGIN) | 36 | 36 |
  | P8, `-O2` (PLUGIN) | 36 | 36 |

  110 of 110 compiles unchanged, 146 of 146 comparisons equal. P8
  compiled `mobilenet_v3_small` and `efficientnet_b0` with DRIVER, the
  driver's compiler (ADR 0054), which compiles only with the device; those
  six cells were not checked, and are listed in the record with that
  reason. Their `-O0` blobs are among P4's 38, which are PLUGIN, and
  match. The documented native commands wrote the four blobs that ran on
  the device again, byte for byte: `mb_conv_c64_h56_k3_f16` on one tile
  (5e0263b9) and on three (ca7f3cfe), `resnet_block` on one tile
  (2059872b) and on three (716b4aa0), against the sha256 the device
  records hold (`experiments/n3/device-run.json`,
  `experiments/n4/device-run-2.json`). No blob differed, so nothing stops
  the release.

Re-verify (no device): `python scripts/r310_regression.py check` and
`python -m pytest test/Python/test_r310_regression.py
test/Python/test_release.py::test_the_default_path_is_unchanged_in_every_option2_phase`.
To compile again (no device; the NPU is hidden from every compile):
`python scripts/r310_regression.py run --work DIR`.

### The fresh clone

`main` at a4180f8 (the base of this release's branch) was cloned from
GitHub over https into a new directory and built by following
[BUILD.md](BUILD.md) literally with the published LLVM package
(downloaded again, its SHA-256 equal to the published one), with the NPU
hidden from every step: `check-npu` passed 196 of 196, and
`pytest -m "not npu"` passed 895, with 85 skips, each naming its reason
(the suite not fetched, the suite venv's PyTorch, the dialect
references not generated). After `npu-dialect-doc` the two dialect
reference tests passed and the tree stayed clean. `docs/OPTION2.md`'s
native commands, after fetching the microbenchmark with the project
venv, wrote `mb_conv_c64_h56_k3_f16`'s blob with sha256 5e0263b9..., the
blob that ran in N3-C, through `npu-compile --backend native` and through
`npu-translate --ovir-to-native`, and the validator passed it. No defect
was found. Four places where the docs were wrong or incomplete were
fixed: OPTION2's native commands read IR and wrote into N3's own work
directories that a fresh clone does not have, and did not say how to
fetch the layer or hide the NPU; BUILD.md did not say that the
microbenchmarks need only the project venv, that its configure line
names this checkout's venv, or how the two dialect reference tests stop
skipping. The run is in [ENGINEERING_LOG.md](ENGINEERING_LOG.md) (R310).
The self-built Intel compiler recipe was not rerun: it takes hours, and
N0 recorded it (`experiments/n0/build.json`).

### The tag

`v3.1.0` is the orchestrator's, after it has verified and merged this
work; the GitHub release carries the report PDF that `report.yml` builds.

## Release 3.0.0: the definition of done, with its evidence

One row per item of spec Section 21. Each names its evidence and, where
there is one, the single command that re-verifies it from a checkout with
the project venv (`docs/BUILD.md`, section 2); none of these commands needs
the NPU, because they read the committed results the NPU produced. The
commands that measure again on the device are in each row's doc.

| Item | Status | Evidence | Re-verify |
|---|---|---|---|
| 1. Every suite model runs on the NPU at `-O0`, `-O1` and `-O2`, checked against both references within its precision's tolerance | Met | `experiments/p8/levels/`: one file per member, each level with its blob, its manifest and its checks against the reference interpreter and onnxruntime under the derived tolerance (ADR 0037); `summary.json` counts 114 cells, 114 passed, 38 members by 3 levels. Every INT8 cell names a passing D-0080 guard report of its own blob. Measured by `scripts/levels_agreement.py run` (P8, [PASSES.md](PASSES.md)). | `python -m pytest test/Python/test_release.py::test_item_1_every_member_passes_both_references_at_every_level test/Python/test_optimization_summaries.py::test_the_levels_summary_recomputes` |
| 2. INT8 for every CNN, with dataset accuracy, SQNR, latency and throughput, and NNCF beside it | Met, with the scope below | `experiments/p7/summary.json` (`scripts/quant_summary.py`): all eleven CNNs quantized, each with a passing guard report, computed and device SQNR, device time, throughput and compile time; ImageNetV2 top-1 for the four trained networks, which are the ones with labels (the seven synthetic CNNs have no dataset, so SQNR is their accuracy measure, ADR 0048). NNCF is measured beside each trained network: `resnet18` with its numbers, the other three as failing the comparator's check because of an Intel compiler defect (D-0089, openvinotoolkit/openvino#41576). `-O2` adds `experiments/p8/accuracy/summary.json`. The four `mb_qdq_*` microbenchmarks, which arrive quantized, pass the guard too (`experiments/p9/mb-qdq-guard/`, P9). [QUANTIZATION.md](QUANTIZATION.md). | `python scripts/quant_summary.py --check` |
| 3. `npu-run` agrees with OpenVINO's runtime on every blob, or the documented reason holds | Met, no exception needed | Bit for bit on every blob: the P1 oracle (`experiments/p1/oracle.json`), the whole suite at `-O0` (`experiments/p4/suite_o0.json`, 38 of 38), and every cell of the levels check (`experiments/p8/levels/`, the check `npu_run_equals_openvino_bitwise` at every level). ADR 0021 is the agreement rule. | `python -m pytest test/Python/test_release.py::test_item_3_npu_run_agrees_with_openvino_on_every_committed_blob` |
| 4. The cost model's per layer error is reported against measured profiles | Met | `experiments/p6/validation_error.json`, recomputed in CI from the committed predictions and profiles of members no fit read; the README's cost model section and [COST_MODEL.md](COST_MODEL.md), ADR 0046. | `python -m pytest test/Python/test_cost_model.py` |
| 5. Every README and report number traces to a committed result with a full version manifest | Met | The README's four measured sections are generated (`scripts/readme_measured.py`) and traced (`test/Python/test_traceability.py`, which also refuses a number with a unit outside them). Every number in the report is a macro or table generated by `report/scripts/results_to_tex.py` from git tracked result files and traced by `test/Python/test_report_macros.py` (ADR 0062). `test_result_schema.py` checks that the committed results carry their manifests and come from clean commits. | `python -m pytest test/Python/test_traceability.py test/Python/test_report_macros.py test/Python/test_result_schema.py` |
| 6. CI is green on both triggers; every gate is proven able to fail | Gates: met. CI: the orchestrator's, after the push | [GATES.md](GATES.md): one row per gate with its red proof; P9 added the missing ones (`test/Python/test_gates_red.py`). CI runs on a push to `main` or `phase/**` and on a pull request to `main`; the P9 branch had not been pushed when this was written, so its runs are not recorded here. | `python -m pytest test/Python/test_gates_red.py` |
| 7. The docs set is complete: architecture, dialect reference, passes, frontend, runtime, measurement, build, ADRs and logs | Met | [README.md](README.md) indexes every doc: [ARCHITECTURE.md](ARCHITECTURE.md), [DIALECT_REFERENCE.md](DIALECT_REFERENCE.md) and [OVIR_REFERENCE.md](OVIR_REFERENCE.md) (generated from the ODS source, checked current in CI), [PASSES.md](PASSES.md), [FRONTEND.md](FRONTEND.md), [RUNTIME.md](RUNTIME.md), [MEASUREMENT.md](MEASUREMENT.md), [BUILD.md](BUILD.md) (followed literally from a fresh clone in P9), ADRs 0015 to 0062 ([DESIGN_DECISIONS.md](DESIGN_DECISIONS.md)), [ENGINEERING_LOG.md](ENGINEERING_LOG.md) and [DEFECT_LOG.md](DEFECT_LOG.md). | `python -m pytest test/Python/test_release.py::test_item_7_the_docs_set_is_complete` |
| 8. `v3.0.0` is tagged | The orchestrator's | Not done in this branch: the tag is made by the orchestrator after it has verified the work and merged it. | `git tag --list v3.0.0` |

### The release candidate against the regression baseline

On the branch head after the docs, at 6ed35fc with a clean tree, the P5
regression check (`scripts/regression_baseline.py check`) ran for all 38
members in one condition, warm: directly after 10.2 minutes of clean
rebuilds of the build tree (`scripts/band_study.py condition warm`, the
procedure of P8's bands on another day). Every member kept its blob and
its output hashes. Two had a host latency median outside its band in the
first session, `conv_bn_relu_stack` and `mb_matmul_m197_k192_n576_f32`;
the confirming session, which the check runs by itself, did not repeat
either, so both were cleared. No failure stood, so nothing stopped the
release. Evidence: `experiments/p9/regression-rc/` (`check.json`, the
session `check/` and the confirming session `check-confirm/`, each cell
with its manifest and its condition).

Re-verify, on the NPU: `python scripts/band_study.py condition warm
--load-build build-ci -- python scripts/regression_baseline.py check
--work DIR` ([MEASUREMENT.md](MEASUREMENT.md)).

### The fresh clone

`main` at 827ccfd was cloned into a new directory and built by following
[BUILD.md](BUILD.md) literally with the published LLVM package: `check-npu`
passed 129 of 129 and the non-device pytest passed. The README's
quickstart then ran on the NPU. It found one defect, D-0101, fixed with a
test, and two gaps in BUILD.md, both fixed; the run is in
[ENGINEERING_LOG.md](ENGINEERING_LOG.md) (P9).
