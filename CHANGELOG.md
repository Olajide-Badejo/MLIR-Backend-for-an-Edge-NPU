# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
Semantic Versioning once a release is tagged.

## [Unreleased]

## [3.1.0] - 2026-12-27

Release 3.1.0 is 3.0.0 plus Option 2 (spec Section 19), whose planned
phases, N0 to N4, are done, each with its attended device run. The native
and hybrid backends are opt-in and experimental (ADR 0068), and the
default path, 3.0.0's whole pipeline through Intel's compiler, is
unchanged: every blob 3.0.0 recorded offline compiles again byte for
byte. It releases on the 3.x line, the owner's decision at N0
(2026-12-25), because the backend is additive and opt-in and nothing in
3.0.0 breaks.

In brief:
- **N0**, Intel's NPU compiler built from its public sources; its blob is
  the installed compiler's apart from the compiler's commit id, and runs
  on the NPU with the same outputs. The build recipe is in
  `docs/OPTION2.md`.
- **N1**, the hardware notes (`docs/HARDWARE_NOTES.md`) from the
  Apache-2.0 sources only, and `npu-objdump --decode`, checked against
  seven members' blobs.
- **N2**, the hybrid path (`npu-compile --backend hybrid`): this
  project's IR as Intel's IE dialect, finished by Intel's backend.
- **N3**, the native emitter (`npu-compile --backend native`,
  `npu-translate --ovir-to-native`): one FP16 convolution on one tile,
  bit for bit Intel's outputs on the NPU.
- **N4**, the program writer (`--tiles N`): a small FP16 network and a
  split over the three tiles; after D-0113, found offline when the first
  three-tile blob lost the device, both run on the NPU with Intel's
  outputs.
- **The D-0089 correction** of the defect record after the upstream trace.

### Release 3.1.0

- **Version 3.1.0** in `CMakeLists.txt`, `pyproject.toml` and npu-run's
  report manifest (`tool_version`, which still said `3.0.0-dev`).
- **The offline regression check of the release candidate**
  (`scripts/r310_regression.py`, `experiments/r310/offline-regression.json`,
  `test/Python/test_r310_regression.py`): every suite member compiled
  through the default path with the NPU hidden, at `-O0` against P4's
  blobs and at every level P8 compiled offline against P8's, every blob
  byte for byte; the six DRIVER cells, which compile only on the device,
  are listed as not checked. The four native blobs that ran on the
  device are written again byte for byte by the documented commands.
- **ADR 0068**: what 3.1.0 promises for the native and hybrid backends
  (the covered subset, refusal by name, the attended-run rule for every
  new blob, the licence reading carried from ADRs 0064 and 0066).
- **The report** has a new section, "Native code generation"
  (`report/sections/option2.tex`), every number a macro from a committed
  record, with two generated tables (the attended runs, N4's structure)
  and two macro formats (`sha8`, `checked`); the title, abstract,
  introduction, conclusion and post-release section say 3.1.0 (ADR 0062
  addendum).
- **`docs/RELEASE.md`** has a 3.1.0 section: one row per Option 2 gate
  with its record, script, test and merge commit, what the release adds
  and does not cover, and the evidence that the default path is
  unchanged; `test/Python/test_release.py` checks each gate from the
  committed records.
- **The README** has a section on the native and hybrid backends, how to
  run them, what they cover, that they are experimental and the
  attended-run rule; it states release 3.1.0.
- **A fresh clone** of `main` was built and tested by `docs/BUILD.md`
  with the published LLVM package, and one native blob was compiled by
  `docs/OPTION2.md`'s command and matched its sha256 (the engineering
  log, R310).

### N4-C: the device lost, D-0113, and the fixed blobs run on the NPU

- **The second attended run passed** (owner's approval of the two fixed
  blobs, owner present; `experiments/n4/device-run-2.json`, sha256
  e4d02ab6..., committed unedited): all 24 calls. The writer's `mb_conv`
  on three tiles (ca7f3cfe) gives the installed blob's outputs bit for bit
  and its network on three tiles (716b4aa0) its one-tile network's, on
  all three seeds; every output is within tolerance; the calls that ran
  in N4-C give the same outputs again; the three time ratios are inside
  their brackets (0.684, 0.824, 1.219), and the writer's `mb_conv` on
  three tiles was faster than the installed blob in this run. N4's gate,
  a small network runs natively, is met. The prediction `n4c-device-run`
  is answered in full and holds; the items of `n4-multi-tile-network` left
  open by N4-C are answered with the fixed blobs and hold.
- **The first attended run** (owner's approval of four sha256 values, owner at
  the laptop): calls 1 to 12 passed (the installed blobs, Intel's one-tile
  network reference and the writer's one-tile network, three seeds each,
  every output within tolerance, the one-tile ratio 0.807 inside its
  bracket); call 13, the writer's `mb_conv` on three tiles, lost the
  device (`ZE_RESULT_ERROR_DEVICE_LOST` after about 61 s). The device came
  back without intervention and the health check passed. The partial
  record (`experiments/n4/device-run.json`, sha256 f392fa3b...) is
  committed unedited, and the 12 calls are evaluated offline
  (`scripts/n4_partial_eval.py`,
  `experiments/n4/device-run-partial-eval.json`). The prediction
  `n4-multi-tile-network` is falsified.
- **D-0113** (`docs/DEFECT_LOG.md`, HARDWARE_NOTES PLAN-22): a variant's
  IDU workload is the input range its output needs, clipped to the input;
  N4's writer and N3's emitter wrote the output's range. Both now take it
  from one rule (`inputForOutput` in `lib/Target/NPUNative/Encoding.h`),
  and N3's emitter writes the clipped pads. The one-tile blobs (2059872b,
  N3's 5e0263b9) and the default path are unchanged
  (`experiments/n4/default-path-n4c.json`); the three-tile blobs change in
  their `workload_size_y` fields only (`experiments/n4/fixed-blobs.json`).
  The fixed `mb_conv` blob, differing from the one that lost the device in
  those three fields only, ran cleanly: they were the cause.
- **The validator** gains a sixth check, `idu_workloads`: it fails on the
  blob that lost the device and passes on 32 Intel blob files, the fixed
  blobs and N3's (`experiments/n4/validator.json`); two mutation tests and
  one on the failed blob.
- **The second run's script** (`scripts/n4c_device_run.py`,
  prediction `experiments/predictions/n4c-device-run.md`, committed before
  the fixed blobs were compared): N4's order and checks with the two fixed
  three-tile blobs, the record in `experiments/n4/device-run-2.json`.
- **Device recovery** (`docs/OPTION2.md`, `scripts/n2_device_run.py`): the
  driver may reset the device on its own; check Device Manager first,
  where Windows lists the device as "Intel(R) NPU" (called Intel(R) AI
  Boost by some driver versions).

### Phase N4: the program writer, a small network and the three tiles

- **`npu-translate --ovir-to-native --native-tiles=N`** and
  **`npu-compile --backend native --tiles N`** (N from 1 to 3; ADR 0067):
  N4's program writer (`lib/Target/NPUNative/Program.cpp`,
  `include/NPU/Target/NPUNative/Network.h`) writes a chain of FP16
  convolutions with an optional constant bias, channel scale and ReLU, an
  optional residual add of the input with a ReLU, FP32 at the boundary,
  split over height on one to three tiles of the 5010, every value from a
  cited rule (PLAN-12 to PLAN-21 in `docs/HARDWARE_NOTES.md`) and traced.
  The plan is the writer's own: each tile computes its band of output rows
  from an overlapping band of input rows, alone. N3's one convolution on
  one tile keeps N3's emitter, and its blob is unchanged (5e0263b9, a
  test through `npu-compile`). Every refusal an `ovir` module can reach is
  a lit test; `--tiles` with another backend is refused. The shared
  encoder moved unchanged to `lib/Target/NPUNative/Encoding.h`.
- **Intel's references** (`scripts/n4_reference.py`,
  `experiments/n4/reference.json`): `resnet_block` by default and with
  `NPU_TILES=1`, and `mb_conv_c64_h56_k3_f16` by default, compiled offline
  with the NPU hidden; why `resnet_block` is the network.
- **The prediction** (`experiments/predictions/n4-multi-tile-network.md`),
  committed before the writer's first blob: the structure of all three
  blobs matched it (sections, DPU tasks per tile, DMAs and barriers).
- **The comparison** (`scripts/n4_compare.py`,
  `experiments/n4/comparison.json`): `resnet_block` on one tile against
  Intel's one-tile blob, `mb_conv` on three tiles and `resnet_block` on
  three tiles against the installed blobs; every difference falls in a
  named category of the plan, and the verdict is explained. For `mb_conv`
  the weights are equal byte for byte and the weight table apart from its
  weight pointers.
- **The validator** (`scripts/n4_validate.py`,
  `experiments/n4/validator.json`): five checks added to N3's seven
  (barrier order by simulation, per-tile tasks, CMX per tile, DMAs to and
  from every tile, intermediates); it passes on the writer's blobs, N3's
  and 32 Intel blob files, and fails on a blob mutated against each new
  check.
- **The default path is unchanged**: five members give P4's blobs byte for
  byte (`experiments/n4/default-path.json`).
- **The attended run, prepared** (`scripts/n4_device_run.py`): N3's guard
  with N4's validator; the installed blobs, Intel's one-tile network
  reference and the writer's three blobs, least new first, then the
  installed blobs again, on three seeded inputs, with the prediction's
  rule for the outputs. Only its dry run ran; the four new blobs wait for
  the owner's approval (`docs/PHASE_STATE.md`). N4 ran nothing on the NPU.
- **D-0110, D-0111, D-0112**: a refusal that could abort npu-translate
  through an unchecked `llvm::Expected`, and the validator's stack lookup
  and halo CMX bound in its first draft; all fixed before they were
  committed. **D-0109** stays open: the writer splits only the network's
  input and output DMAs, by its own rule.

### D-0089 corrected

- **D-0089's record** (`docs/DEFECT_LOG.md`) now says what the upstream
  trace found in Intel's source: with NNCF's per kernel column limits the
  per channel ranges are lost, and with one range per output channel on a
  float constant SplitFakeQuant's legacy branch drops the weight
  quantizer. The third column of the attribution study ran unquantized
  weights, not one range per channel. ADR 0055 has an addendum;
  `docs/QUANTIZATION.md`, the report's upstream section and the README's
  defect table say the same. The status is unchanged.
- **The impact study** (`scripts/d0089_impact.py`,
  `experiments/p7/nncf/d0089-impact.json`, prediction
  `experiments/predictions/d0089-impact.md`): compiled offline with the
  NPU hidden, it finds the legacy branch firing 17, 11 and 16 times in the
  reduced NNCF models and never in NNCF's `resnet18` or any of the 62
  INT8 IRs of this project's own, whose quantized contractions all reach
  the DPU with quantized weights. No reported result is affected, and no
  new defect is opened.
- A local path in `docs/ENGINEERING_LOG.md` now names `C:/dev/npu-mlir`,
  and no tracked file names a user directory.

### Phase N3: this project's own emitter, one convolution on one tile

- **`npu-translate --ovir-to-native`** (`lib/Target/NPUNative`, ADR 0066):
  writes one FP16 convolution with a constant filter and an optional
  constant bias add as an NPU 5010 blob for one tile, the ELF the driver
  loads, every value from a cited rule of Intel's public Apache-2.0
  sources. Descriptor fields are written by register and field name
  through `npu-objdump`'s own register tables. `--ovir-to-native-trace`
  writes every value with its rule. Anything else is refused by a named
  diagnostic (a lit test for each under `test/Target/NPUNative`), a
  second tile included (`--native-tiles`).
- **`npu-compile --backend native`** (opt in, offline, `-O0`): the default
  front half, then the emitter; writes `NAME.blob`,
  `NAME.native.trace.tsv` and a `npu-compile-manifest/1+native` manifest.
  The default backend is unchanged byte for byte for five members
  (`experiments/n3/default-path.json`).
- **The native ELF writer** (`lib/Target/NPUNative/Elf.cpp`) and
  `npu-objdump --round-trip`: reading and writing back every Intel blob in
  the N0 to N3 work directories (86 files) gives each byte for byte.
- **Intel's one-tile reference** (`scripts/n3_reference.py`,
  `experiments/n3/reference-compile.json`): the installed compiler with
  `NPU_TILES=1`, and the self-built compiler's IR as the plan.
- **The comparison** (`scripts/n3_compare.py`,
  `experiments/n3/comparison.json`): for `mb_conv_c64_h56_k3_f16` the
  emitter's blob has the reference's 37 sections and every decoded field;
  93 bytes differ, all explained (ticks and activity factor in
  `perf.metrics`, `info.compiler.hash`), none outside them. The
  prediction, committed before the emitter's first blob, is confirmed for
  the closeness half.
- **The static validator** (`scripts/n3_validate.py`,
  `experiments/n3/validator.json`): seven checks over `npu-objdump
  --decode --json`; passes on the emitter's blob and 23 Intel blobs, and
  fails on a blob broken against each check.
- **The attended run** (`scripts/n3_device_run.py`): guarded by the
  approved sha256 list, the validator, a clean tree, AC power and no
  earlier outputs; installed, one-tile reference, emitter, installed
  again, on three seeded inputs. N3 itself ran nothing on the NPU.
- **The one-tile reference and the emitter's blob on the NPU, once, with
  the owner's approval** (N3-C, `experiments/n3/device-run.json`): the
  emitter's output equals the one-tile reference's and the installed
  blob's byte for byte on three seeded inputs, every output passes the
  reference check, and none of the 12 calls failed. Both timing brackets
  held, on thin timing evidence. The prediction, committed first, is
  answered in full.
- **D-0107, D-0108**: the validator's barrier count and barrier FIFO
  window, both wrong in its first draft and fixed before it was committed.
  **D-0109** (open): at layers other than the reference, Intel's compiler
  plans the DMAs differently, by its cost model, and the emitter does not
  follow.

### Phase N2: the hybrid path, this project's IR finished by Intel's backend

- **`npu-translate --ovir-to-intel-ie`** (`lib/Target/IntelIE`, ADR 0065):
  writes the `ovir` module as Intel's IE dialect text in the custom op
  form, with the network info, the serializer's layer names and a unique
  fused location on every op. It covers Constant, Convert, Convolution,
  Add, Relu, MaxPool, Reshape and MatMul and refuses anything else by a
  named diagnostic (lit tests for every op and every refusal under
  `test/Target/IntelIE`).
- **`npu-compile --backend hybrid`** (opt in, offline only): the emitter,
  then the self-built `vpux-opt` and `vpux-translate` with the NPU hidden,
  writing the bare ELF and a `npu-compile-manifest/1+hybrid` manifest.
  `--intel-tools`, `NPU_INTEL_TOOLS_DIR` and `NPU_INTEL_TBB_DIR` locate
  the N0 build. The default backend is unchanged byte for byte for five
  members (`experiments/n2/default-path.json`).
- **The hand-off proved with Intel's own text first**
  (`scripts/n2_hybrid.py stage-a`, `experiments/n2/stage-a.json`): IE
  text in custom form, with or without locations, gives the installed
  blob apart from `info.compiler.hash`; the generic form and Intel's own
  bytecode are refused, and a module without network info crashes
  `vpux-opt`.
- **Both N2 models reproduced through the hybrid path**
  (`scripts/n2_hybrid.py compile`, `experiments/n2/hybrid.json`):
  `mb_conv_c64_h56_k3_f16` and `lenet` at `-O0` give the installed blob
  apart from the 38 bytes of `info.compiler.hash`, every decoded
  descriptor field equal; every IR difference from Intel's importer is
  explained. The prediction, committed first, is confirmed 2 of 2.
- **The attended run** (`scripts/n2_device_run.py`, prediction
  `experiments/predictions/n2-device-run.md`): guarded by the installed
  blob being known good, the hybrid sha256 being approved on the command
  line and npu-objdump reading the blob whole; installed, hybrid,
  installed again on three seeded inputs; it stops at the first failure
  and prints the recovery steps. N2 itself ran nothing on the NPU.
- **The two hybrid blobs on the NPU, once, with the owner's approval**
  (N2-C, `experiments/n2/device-run.json`): for `mb_conv_c64_h56_k3_f16`
  and `lenet` the hybrid blob's output equals the installed blob's byte
  for byte on three seeded inputs, the installed runs agree and pass the
  reference check, and none of the 18 calls failed. The prediction,
  committed first, is confirmed.
- **D-0106**: an IE module without locations is not a valid hand-off for
  a multi-layer network; the N1 route's note says so.

### Phase N1: hardware notes for the NPU 5010, and a descriptor decoder

- **`docs/HARDWARE_NOTES.md`**: how Intel's public compiler programs the
  NPU 5010 for single-layer networks, written from the Apache-2.0 sources
  only (npu_compiler 2504676, npu_compiler_elf 5f0cf38): 57 facts on the
  platform, the ELF sections, symbols and relocations, the CMX layout,
  barriers, DPU invariants and variants and DMA, each with its file and
  line, and 454 generated field rows for the four descriptors
  (`scripts/n1_register_tables.py`). Committed unchecked before any
  cross-check. The generated tables carry Intel's Apache-2.0 notice.
- **`npu-objdump --decode`** (and `--all-fields`, and under `--json` a
  `decode` member): the descriptors, symbols, relocations (with the field
  each lands in) and CMX layout of a 5010 blob at ELF 2.0.0 and MI
  11.13.0; anything else is refused with the reason, and malformed
  sections are named errors (ADR 0064, `docs/RUNTIME.md`).
- **The compiler's own view of a blob** from the self-built tools, with
  the NPU hidden (`scripts/n1_compiler_view.py`,
  `scripts/n1_descriptor_view/`, `experiments/n1/compiler-view.json`):
  for seven members the exported ELF equals the installed blob apart from
  the compiler hash and the plugin's trailer.
- **Seven members reproduced** by the self-built compiler apart from
  `info.compiler.hash` (`scripts/n0_reproduce.py --names`,
  `experiments/n1/reproduce.json`); the prediction, committed first, is
  confirmed 7 of 7.
- **The cross-check** (`scripts/n1_crosscheck.py`,
  `experiments/n1/crosscheck.json`, `test/Python/test_n1_crosscheck.py`):
  every decoded field of the seven blobs agrees with Intel's generated
  classes; every fact is checked on all seven, 153 field rows checked and
  301 not exercised. Two notes were corrected with their evidence (D-0104,
  D-0105). N1 ran nothing on the NPU.

### Phase N0: Intel's NPU compiler built from source

- **The sources of the installed PLUGIN compiler, pinned with evidence**
  (ADR 0063, `scripts/n0_pin_evidence.py`, `experiments/n0/pin-evidence.json`).
  The installed DLL is Intel's build of npu_compiler a6ffbea, an internal
  commit; its PDB's SHA-256 file hashes match the public 2504676 in 3,314
  of 3,350 files, its LLVM fork and OpenVINO in every file. Eleven files
  differ in code that the public tree does not have.
- **The compiler built on this laptop** with no system install, in about
  75 minutes of building (`docs/OPTION2.md` has the recipe;
  `experiments/n0/scripts/`, `scripts/n0_build_record.py`,
  `experiments/n0/build.json`).
- **The installed compiler's blob reproduced** for `mb_conv_c64_h56_k3_f16`
  at `-O0`: the self-built blob differs in 38 bytes, all in
  `info.compiler.hash`, the compiler's commit id. The prediction was
  committed first and is confirmed (`scripts/n0_reproduce.py`,
  `experiments/n0/reproduce.json`). The self-built compiler runs with the
  NPU hidden from its process.
- **The self-built blob on the NPU, once, with the owner's approval**
  (`scripts/n0_device_run.py`, `experiments/n0/device-run.json`): after a
  guard that allows only differences inside `info.compiler.hash`, its
  output equals the installed blob's byte for byte on three seeded
  inputs, and the prediction, committed first, is confirmed.
- **`docs/OPTION2.md`**: what Option 2 is, N0's result, the build recipe
  and the device recovery steps for the owner.
- **Upstream build defects**, worked around and not reported: D-0102
  (OpenVINO's `ENABLE_QSPECTRE` adds nothing with MSVC) and D-0103 (the
  cost model data units and the full PDB link need more memory than the
  laptop has free).
- `test_predictions.py` checks `experiments/n0/*.json` results against
  their predictions' commits.

## [3.0.0] - 2026-12-25

Release 3.0.0 rebuilds the compiler from scratch for the Intel NPU 5010 in
place of the simulated edge NPU. The repository is renamed
`MLIR-Backend-for-an-Edge-NPU`. The section headed `[2.0.0]` below holds the
v2 line's entries, which shipped as `v2.0.0` (tag at e1a94d3); they are left as
written.

In brief, per phase:
- **P0**, foundations: native Windows and MSVC, LLVM and MLIR 23.1.8 as a
  published package, CI with an offline compile for the NPU 5010.
- **P1**, the hardware walking skeleton: `npu-run` on Level Zero,
  `npu-objdump`, the oracle against OpenVINO and the profile cross-check.
- **P2**, the `npu` dialect, its verifiers and the census of the suite.
- **P3**, the ONNX frontend, the reference interpreter and the 38 member
  model suite.
- **P4**, the `ovir` dialect, the serializer to OpenVINO IR version 11,
  `npu-compile`, the derived FP16 tolerance, and the whole suite on the
  NPU.
- **P5**, measurement: the harness, the variance studies, the settled
  clock, and the regression baseline.
- **P6**, a cost model of Intel's compiler output, validated on members no
  fit read.
- **P7**, INT8 post-training quantization with this project's calibration
  and pass, the D-0080 guard, ImageNetV2 accuracy and NNCF beside it.
- **P8**, `-O1` and `-O2`, each pass credited only with what its leave one
  out ablation shows.
- **P9**, the release: the docs and the report, the gates' red proofs, the
  QDQ members' guard, the correction of D-0093 and D-0099, and the checks
  of the release candidate.

### Phase P9: the release

- **The definition of done, with evidence** (`docs/RELEASE.md`), one row
  per item of spec Section 21, each with the command that re-verifies it
  (`test/Python/test_release.py`).
- **Every gate proven able to fail** (`docs/GATES.md`). New red proofs in
  `test/Python/test_gates_red.py` for the linters, pytest, every summary
  `--check` tool and the README check, the levels check, check-npu, the
  dialect references' staleness step and the suite's hash check; the two
  that need the build run by name in CI's build-and-test job. A red test
  for the report's `--check`; a recorded red run of the PDF build.
- **The report** (`report/`, ADR 0062): ported in form from v1 (b276195),
  every number a macro generated from committed results by
  `report/scripts/results_to_tex.py` and traced by
  `test/Python/test_report_macros.py`; built with tectonic in
  `.github/workflows/report.yml` and kept as an artifact.
- **The docs set.** `docs/ARCHITECTURE.md` and an index of the docs,
  `docs/README.md`; BUILD with the published LLVM package and the suite
  venv; PIPELINE and MEASUREMENT with the levels; QUANTIZATION with P8's
  mixed precision; BREAKING_CHANGES states v2 to v3 plainly.
- **The README** written from the results: what the project owns and what
  is Intel's, the headline results, a one model quickstart, how to
  reproduce, the limitations, the upstream defects, the versions.
- **No en dash in the bibliography.** The dash lint flags a hyphen in a
  `.bib` `pages` field and a double hyphen in `.bib` field text; the
  report's page ranges are removed.
- **The QDQ members through the D-0080 guard.** `int8_guard.py` takes the
  quantizer pairs from the imported IR of a QDQ ONNX member; the four
  `mb_qdq_*` microbenchmarks pass with PLUGIN on the blobs P4, P5 and P8
  measured (`experiments/p9/mb-qdq-guard/`). PHASE_STATE's open question 9
  is closed.
- **D-0093 and D-0099 corrected (D-0100).** The guard's differential read
  "no device change at the four guard inputs" as "the compiler dropped
  the pair". The recheck (`experiments/p9/d0093-recheck/`) found every one
  of the nine pairs in its blob. The verdict is now "inert on the device
  at the guard's inputs", with a presence stage
  (`int8_guard.py --stage presence`); the gate is unchanged. ADRs 0050,
  0054, 0055 and 0057, QUANTIZATION and PASSES carry the correction.
  DRIVER stays for `efficientnet_b0` and `mobilenet_v3_small` in 3.0.0.
- **QA from a fresh clone** of `main` with the published LLVM package:
  `check-npu` and the non-device pytest pass, and the quickstart runs on
  the NPU. It found D-0101 (`npu_agreement.py` and a relative `--work`,
  fixed with a test) and the gaps in BUILD.md fixed above.
- **The regression check of the release candidate** at 6ed35fc, warm, 38
  of 38; two single session host latency excursions, both cleared by the
  confirming session (`experiments/p9/regression-rc/`).
- **Upstream:** D-0089 reported as openvinotoolkit/openvino#41576.
- **Version** 3.0.0 in `pyproject.toml`.

### Phase P8: -O1 and -O2, each pass by ablation

- **The bands on another day.** The regression check cold and warm on
  2026-12-25 UTC, 38 of 38 each; one single session excursion in each,
  cleared by its confirming session (`experiments/p8/band-other-day/`).
- **Optimization levels** (`npu-compile --level O0|O1|O2`,
  `npu-opt --npu-o0|--npu-o1|--npu-o2`, `docs/PASSES.md`).
- **-O1, hygiene** (ADR 0056). Canonicalization with eight named npu
  patterns (`lib/Dialect/NPU/IR/NPUCanonicalization.cpp`), among them the
  batch normalization fold, then CSE. Every pattern's lit test runs again
  with the pattern disabled and must fail.
- **-O2** (ADR 0059).
  - `npu-fold-hard-sigmoid` (ADR 0058): a hard sigmoid read from a
    convolution folds into it as a clamp, which moves
    `mobilenet_v3_small`'s nine `HSigmoid` layers off SHAVE.
  - `npu-quantize` at the P7 headline, with the `keep-float` option.
  - Mixed precision by layer sensitivity (ADR 0057,
    `scripts/mixed_precision.py`, `experiments/p8/mixed_precision/`):
    `efficientnet_b0` keeps 8 contractions in f16 and
    `mobilenet_v3_small` 5; `mobilenet_v2`'s candidates were rejected.
  - A member without a calibration file is not quantized.
- **Correctness at every level** (`scripts/levels_agreement.py`,
  `experiments/p8/levels/`): 38 members by 3 levels against both
  references, 114 of 114 cells.
- **The ablation** (`scripts/ablation.py`, ADR 0060,
  `experiments/p8/ablation/`): leave one out per -O2 pass and -O0
  against -O1 against -O2, two sessions, a fixed verdict rule and its
  null control.
- **Accuracy** (`experiments/p8/accuracy/`): ImageNetV2 top-1 of the -O2
  builds against FP32 and P7's headline, paired.
- **CPU partitioning, measured and not built** (ADR 0061,
  `scripts/cpu_partition.py`, `experiments/p8/cpu/`).
- **A traced README section** of -O0, -O1 and -O2 device time and
  accuracy for the trained CNNs.
- **Defects:** D-0099 (the guard fails `mobilenet_v3_small` with the
  fold and without the policy; logged as an upstream drop, which P9
  withdrew: the pair is in the blob, D-0100).
- **Predictions:** `p8-o1-hygiene`, `p8-o2-latency`, `p8-cpu-partition`
  and `p8-mixed-precision-accuracy`, each committed before its cells and
  answered in ADRs 0056 to 0061.

### Phase P7: INT8 post-training quantization

- **The evaluation and calibration datasets** (`npu_suite.dataset`,
  ADR 0051).
  - ImageNetV2 matched frequency as a second evaluation backend, pinned by
    size and sha256, with a committed listing of its 10000 files.
  - Imagenette calibration (300 images of its train folder) and selection
    (500 of its val folder) splits, listed and disjoint. By file name, 286
    of the 300 and 482 of the 500 are ImageNet training images, so
    selection top-1 is relative, not an estimate of accuracy on unseen
    images (ADR 0048).
  - The label mapping is checked against the FP32 models.
- **Calibration** (`npu_quant.calibration`, `npu_quant.methods`,
  `scripts/calibrate.py`, ADR 0048).
  - Activation statistics come from the reference interpreter, keyed to
    the values the pass sees.
  - Four methods: min-max, percentile, MSE and entropy. Activations are
    symmetric or asymmetric, per tensor.
  - Committed statistics files, deterministic byte for byte. CI
    recomputes the parameters from the histograms.
- **The `npu-quantize` pass** (`lib/Transforms/Quantize.cpp`, ADR 0049).
  - Every convolution and constant matmul runs in INT8, first and last
    layers included. Weights are per channel and symmetric, biases i32.
  - Calibration files are checked against the module before any rewrite.
  - Reachable from `npu-opt --npu-quantize` and `npu-compile --quantize`.
  - lit tests for every case and diagnostic.
- **The D-0080 guard** (`npu_quant.guard`, `scripts/int8_guard.py`,
  ADR 0050).
  - A device differential per activation quantizer, with a second look at
    four regular scales for quantizers inert at the stress scale.
  - A per model red proof, and the profile check.
  - Every INT8 accuracy, SQNR and latency number refuses a blob without a
    passing report. 104 reports, 96 passing.
- **The compiler type of INT8 results** (ADR 0054). The guard failed
  PLUGIN builds of `efficientnet_b0` and `mobilenet_v3_small` on a
  quantizer with no device change at its inputs, logged as the compiler
  dropping quantizers (D-0093; P9 showed the pairs are in their blobs,
  D-0100), so those two members use DRIVER, with FP16 measured under
  DRIVER too.
- **Accuracy** (`npu_quant.accuracy`, `scripts/evaluate.py`).
  - Top-1 and top-5 with Wilson intervals, and paired deltas, for FP32 on
    the CPU and FP16, eight INT8 configurations and NNCF on the NPU.
  - `experiments/p7/accuracy/summary.json`, recomputed in CI.
- **The headline configuration** (`scripts/headline.py`, ADR 0052). It is
  chosen on the Imagenette selection split and the computed SQNR, and was
  named in the prediction `p7-int8-accuracy` before any INT8 ImageNetV2
  run.
- **NNCF 3.5.0 at its defaults as the comparator** (`scripts/nncf_ptq.py`,
  ADR 0052). Its check covers the profile, and agreement with OpenVINO's
  CPU plugin at the stress and the regular scale (D-0095). Only
  `resnet18`'s model passes (D-0089).
- **SQNR, latency, throughput and compile time** (`scripts/sqnr.py`,
  `scripts/run_benchmarks.py prepare --quantize | --nncf | --compiler-type`).
  - Computed per layer SQNR, and device SQNR.
  - Two latency sessions answering `p7-int8-latency`, throughput at 1, 2
    and 4 in flight, and cold and warm compile, for FP16 against the
    headline INT8 of every CNN.
- **FP8** (`scripts/fp8_probe.py`, ADR 0053). FakeConvert to FP8 compiles
  and is silently dropped (D-0088). FP8 weights are converted at compile
  time and computed in f16.
- **One file of P7's numbers.** `scripts/quant_summary.py` writes
  `experiments/p7/summary.json`, recomputed in CI. The README gets a
  traced INT8 table generated from it.
- **Ties round half to even on the NPU**, the same as ONNX, under both
  compiler types (`scripts/rounding_probe.py`). This closes ADR 0024's
  TO VERIFY items.
- **The INT8 accuracy audit** (ADR 0055). It ran on the Imagenette
  selection split only, never on ImageNetV2.
  - A CPU cross-check (`scripts/crosscheck.py`):
    - onnxruntime 1.32.0 static quantization, set as close to this
      project's policy as it can express;
    - NNCF's models on OpenVINO's CPU plugin;
    - this project's own IR on the CPU, beside its NPU runs.

    `experiments/p7/crosscheck/summary.json` is recomputed in CI.
  - Localization by quantizer in the reference interpreter
    (`scripts/quant_audit.py`, `npu_quant.audit`). The
    `mobilenet_v3_small` and `efficientnet_b0` collapses each come from
    one activation quantizer: the stem's output, per tensor, into the
    first depthwise convolution. onnxruntime with the same policy
    collapses the same way.
  - Entropy, checked against TensorRT's search as published, NVIDIA's
    pytorch-quantization and onnxruntime. The `mobilenet_v2` collapse
    comes from TensorRT's method on a ReLU6 output, whose zero bin holds
    most of the mass. It is not a defect of this implementation.
  - NNCF on the NPU (`scripts/nncf_attribution.py`). The failures of
    D-0089 are Intel's compiler, which miscomputes a depthwise weight
    FakeQuantize with one range per kernel column. The same models are
    right on the CPU.
  - Three defects of this project, each fixed after a red test:
    - the NNCF check's bypassed model also removed the depthwise weight
      quantizers (D-0096);
    - the audit tool matched a float op by name alone and read a Gemm's
      bias as its weights (D-0097);
    - its per channel counterfactual clipped a pair stored `i8` (D-0098).

    No verdict or reported number changed. No INT8 model changed, so the
    policy and every result stay as they were.

### Phase P6: the cost model

- **The layer inventory** (`npu_cost.inventory`, ADR 0045): each profiled
  layer mapped to the IR by name, by type and order when the compiler
  renamed it, or reported as a compiler layer, never dropped; every other
  IR node joins a layer; the layer list of an IR predicted from fusion
  rules. Inventories of the sweep and the suite in
  `experiments/p6/inventory`.
- **The harness keeps each profiled layer's DPU, SHAVE and DMA busy
  times** (`dpu_us`, `sw_us`, `dma_us`), and `latency --prediction`
  records the committed prediction a cell answers.
- **The sweep** (`npu_cost.sweep`, `scripts/cost_sweep.py`, ADR 0046): 152
  deterministic single op models in FP16, INT8 through QDQ and FP16 with
  FP32 graph boundaries, each identified by its parameters and content
  hash, never in the suite; two sessions with the P5 protocol in
  `experiments/p6/sweep`.
- **The analytic model** (`npu_cost.model`, `python -m npu_cost`): per
  layer busy time on its own engine as a smooth roofline per class, DMA
  busy time with a spill past the scratchpad, wall time with each unit's
  effective parallelism, device time; every constant labelled in
  `python/npu_cost/constants_5010.json` as an assumption with its source,
  calibrated with its fit and result files, or inferred with its evidence.
- **Calibrated on the sweep only, validated on the suite** (ADR 0046):
  prediction `p6-cost-model-error` committed first; 11 of its 17 points
  met. Single op models and MatMul, Add, MVN, Convert and Transpose layers
  are predicted usefully; convolutions, depthwise convolutions, broadcast
  Multiplies, pools and SHAVE activations inside a network, and a
  network's device time, are not. `experiments/p6/validation_error.json`,
  recomputed in CI; a traced README section.
- **The cross-check against Intel's VPUNN cost model** (ADR 0047): Apache
  2.0, supports NPU 5, built locally with no install; per layer DPU
  predictions compared in `experiments/p6/intel_crosscheck.json`.

### Phase P5: measurement, the variance studies, the baselines

- **The result schema, manifest and content hash** (`npu_bench.results`,
  ADR 0039), ported from v2 at e1a94d3: every result file carries the git
  sha and dirty state, the content hash, the driver, compiler, OpenVINO and
  device versions, the power source and mode, background load and a
  thermal reading; performance cells refuse to run on battery.
- **The benchmark harness** (`scripts/run_benchmarks.py`, ADR 0040):
  latency cells through npu-run, device time kept apart from host latency,
  with a warmup measured in time; throughput with K of 1, 2 and 4 requests
  in flight through OpenVINO's asynchronous API; compile time cold (driver
  cache bypassed) and warm. Throughput and compile cells for all 38
  members are in `experiments/results`.
- **Two variance studies over all 38 members** (`experiments/p5/variance`,
  `experiments/p5/variance-steady`, ADR 0041), each answering a prediction
  committed before it. The first measured the NPU's clock ramp, which
  `experiments/p5/clock_ramp.json` then measured directly: device time
  halves within 300 to 700 ms of sustained work. At the settled clock the
  median within session device IQR is 2.3 percent and the median session
  range 10.8 percent. Cells run 200 timed runs after a 2000 ms warmup.
- **The layer mode survey** (`experiments/p5/shave_modes.json`): bimodal
  layer times follow the clock and the idle time between runs, on the DPU
  as much as on the SHAVE.
- **The regression baseline** (`scripts/regression_baseline.py`,
  `experiments/baseline/baseline.json`): exact per blob for correctness,
  bands from the session spread for timing (see below); a timing-only
  violation must repeat in a second session to stand. `--inject hash` and
  `--inject slow` prove it fails.
- **The band robustness study** (`scripts/band_study.py`,
  `experiments/p5/band-robustness`, ADR 0044): 8 more sessions over four
  hours, alternating cold (30 minutes idle) and warm (after 10 minutes of
  rebuilds), each condition recorded in the manifests. The bands are now
  derived from both studies, 14 sessions, with the rule unchanged, and a
  cold and a warm check in fresh sessions passed with zero confirmed
  failures (`experiments/p5/band-validation`). A band whose lower limit is
  below zero prints as `0 (slowdown only)`; `regression_baseline.py --out`
  is now `--baseline`.
- **Energy** (`experiments/p5/energy_sources.json`, ADR 0042): no NPU power
  source exists on Windows Home without elevation or an install; the
  package RAPL counter is read and recorded, and energy per inference stays
  null with that reason.
- **The README's measured section**, generated by
  `scripts/readme_measured.py` from the committed results, every number
  traced by `test/Python/test_traceability.py`.
- **Coverage** (ADR 0043): a Python line coverage floor of 39.0 percent
  (measured 40.8), enforced in CI; C++ measured on the unit test binaries
  only, with no floor, and the gap recorded.
- **CI:** the baseline's schema and band arithmetic, the README check and
  the Python coverage floor.
- **npu-run:** `--idle-us` and `--warmup-ms`; the layer profile is lined up
  by name (`aligned_by`, `runs_reordered`, `runs_without_layers`).
- **Fixed:** D-0086, npu-run summarised the per layer profile by position
  while the driver reorders branched layers between runs; D-0087, the
  first profiled run after a long warmup read no layers.

### Phase P4, part B: the whole suite on the NPU, the FP16 tolerance, law 2 closed

- **The accumulation study** (`scripts/accumulation_study.py`,
  `experiments/p4/accumulation.json`, ADR 0036): on the NPU, f16
  convolutions, matmuls and attention form products exactly and sum in
  f32; the dialect now says so, and the reference interpreter models it.
- **The FP16 tolerance model** (`tolerances.NPU_O0`, ADR 0037): the
  reference interpreter models the NPU at -O0, with its measured kernel
  error (`scripts/npu_kernel_error.py`, `experiments/p4/kernel_error.json`),
  its flushes of f16 subnormals (the softmax's weights and the entry
  Convert's arguments), and an INT8 aware deterministic bound for
  quantizers. It replaces part A's provisional tolerance.
- **The whole suite on the NPU** (`scripts/npu_agreement.py --suite`,
  `experiments/p4/suite_o0.json`): all 38 members compile offline and on the
  device to the same blob, run bitwise alike through npu-run and OpenVINO,
  and fall within the derived tolerance of the reference interpreter and of
  onnxruntime; top-1 agreement reported for the five trained models.
- **INT8 on the NPU** (ADR 0038): the four QDQ members pass; the
  FakeQuantize grid is measured to be the f16 limit grid, so the lowering
  stands; their per layer profile is in `experiments/p4/qdq_profile.json`.
- **Law 2 closed:** the lowering, serialization, compiler and execution
  evidence, written by the suite run, covers all 22 ops; the exemption block
  is empty and `check-reachability.py --due P4` passes.
- **The serializer fuzz test** (`test/Python/test_ovir_fuzz.py`, spec
  Section 7): random ovir modules serialize to IR OpenVINO reads with the
  declared ports, or are refused with a diagnostic.
- **CI:** the suite job compiles every member offline for the NPU 5010;
  build-and-test runs the fuzz test and the accumulation and tolerance
  constant checks.
- **Fixed:** D-0081 to D-0084, ovir verifier rules short of OpenVINO's
  (AvgPool exclude_pad padding, MVN repeated axes, Slice's negative step
  clamp, a negative FakeQuantize levels); D-0085, an empty weights file.
- **Recorded upstream:** D-0080, the Intel NPU compiler drops a standalone
  per tensor FakeQuantize (no suite member affected).

### Phase P4, part A: the ovir dialect, the serializer, npu-compile and the first NPU runs

- **The `ovir` dialect** (`include/NPU/Dialect/OVIR`, ADR 0032): 24 ops,
  one per OpenVINO operation the lowering emits, each pinned to its opset
  version (Const-1 to ScaledDotProductAttention-13), with the
  specification's attributes and 55 verifier rules that check what
  OpenVINO's shape inference checks. Generated reference
  `docs/OVIR_REFERENCE.md`.
- **The -O0 lowering** (`--convert-npu-to-ovir`, pipeline `--npu-o0`,
  ADR 0033): every npu op lowers or is refused by name. Compute in f16
  with Converts at the function boundary, f32 weights rounded once to
  nearest even, quantize and dequantize pairs as FakeQuantize, quantized
  weights as Convert, Subtract and Multiply, an i32 bias folded once.
- **The serializer** (`npu-translate --ovir-to-ir`, ADR 0035): OpenVINO IR
  version 11 XML and weights, deterministic; `read_model` accepts it and
  finds the same layers.
- **npu-compile** (`python -m npu_compile`, `docs/PIPELINE.md`, ADR 0034):
  ONNX to an NPU blob with the plugin compiler, platform 5010, f16 and
  LATENCY pinned, offline or on the device, with a manifest per compile.
- **First runs on the NPU** (`scripts/npu_agreement.py`,
  `experiments/p4/part-a.json`): the four P1 reference shapes, `lenet`,
  `conv_bn_relu_stack` and `mb_conv_c64_h56_k3_f32` compile offline and on
  the device to the same blob, run bitwise alike through npu-run and
  OpenVINO, and agree with onnxruntime and the reference interpreter within
  a provisional f16 tolerance.
- **Coverage:** `scripts/ovir_coverage.py` (ops, lowerings, every
  diagnostic of the three layers), in CI's lint job.
- **CI:** npu-translate built and tested, the ovir reference diffed,
  npu-compile's tests (read_model, structure, determinism, CPU runs,
  offline compiles for 5010) in build-and-test.
- **Fixed:** D-0078, a rank 0 ONNX initializer imported as rank 1;
  D-0079, constants serialized with a layer type OpenVINO reads as empty.

### Phase P3: the ONNX frontend and the model suite

- **ONNX importer** (`python/npu_frontend`, ported from v2 at e1a94d3,
  ADR 0027): the 28 census op types at opset 23 (ADR 0026) into the `npu`
  dialect, written as generic MLIR text with hexadecimal weights and
  returned only after `npu-opt` verifies it (ADR 0028). Every refusal names
  the node, its op type and one of 67 rules (`docs/FRONTEND.md`), and every
  rule has a test.
- **Reference interpreter** (`npu_frontend.refexec`): executes the verified
  module in float64, with a per element tolerance from Monte Carlo
  arithmetic, 16 perturbed evaluations at each op's own rounding scale
  (ADR 0029). Agrees with onnxruntime on every mapping case and every suite
  member; shown to fail on transposed pads, a wrong epsilon and an f16
  answer.
- **Model suite** (`models/suite.json`, ADR 0030): ResNet-18, MobileNetV2,
  MobileNetV3-Small and EfficientNet-B0 from torchvision and ViT-Tiny from
  timm, with weights pinned by URL and sha256 and licences recorded; v2's
  seven synthetic models; 22 microbenchmarks (conv, depthwise, matmul,
  elementwise, pooling at f32 and f16) and 4 INT8 QDQ microbenchmarks.
  `scripts/fetch_suite.py` downloads into a gitignored cache, checks every
  hash and exports deterministically.
- **Results:** `experiments/p3/agreement.json`: all 38 members import,
  verify and agree with onnxruntime (worst error 0.42 of the tolerance).
- **Law 2:** `experiments/reachability/import.json` and `model.json`,
  written by `scripts/write_import_evidence.py` and
  `scripts/suite_agreement.py`; every P3 exemption deleted, and the `model`
  entries of `npu.quantize` and `npu.dequantize` too.
- **Evaluation dataset** (proposed, ADR 0031): a loader interface and an
  Imagenette backend with the label mapping to ImageNet-1K indices.
- **Locks:** onnx 1.24.0 and onnxruntime 1.32.0 in the main lock; a hashed,
  Windows only `requirements-suite.txt` for the export stack.
- **CI:** clang-format 19.1.5 in the lint job; the frontend tests against
  the built `npu-opt`; a suite job with a cache keyed on the manifest.
- **Fixed:** the clang-format violation in
  `unittests/Registration/RegistrationTest.cpp`.

### Phase P2: the `npu` dialect

- **Op census:** `scripts/op_census.py` exports the four torchvision CNNs,
  ViT-Tiny (ADR 0023) and v2's seven synthetic models at ONNX opset 23 and
  records every op type, count and attribute variant, with the
  microbenchmark kinds and the quantization ops
  (`experiments/p2/op_census.json`, with a manifest). 28 ONNX op types.
- **The `npu` dialect:** 22 ops, exactly what the census needs (ADR 0022):
  `constant`, `add`, `mul`, `relu`, `clamp`, `sigmoid`, `hard_sigmoid`,
  `hard_swish`, `gelu`, `conv2d`, `max_pool2d`, `avg_pool2d`, `matmul`,
  `batch_norm`, `layer_norm`, `scaled_dot_product_attention`, `reshape`,
  `transpose`, `concat`, `slice`, `quantize` and `dequantize`. Value
  semantics, static shape tensors with no encoding, `f32` and `f16`
  compute, `i8`, `ui8` and `i32` storage. Hand written verifiers on shared
  shape arithmetic (`NPUShapeUtils`), folders for constants, reshape chains
  and identity transposes. Registered in `npu-opt`.
- **Quantization:** explicit `npu.quantize` and `npu.dequantize`, per
  tensor or per channel, lowering to FakeQuantize and to Convert,
  Subtract and Multiply at P4 (ADR 0024).
- **Dialect reference:** `docs/DIALECT_REFERENCE.md`, generated by the
  `npu-dialect-doc` target, written with LF on every platform.
- **Law 2:** `scripts/check-reachability.py` over the six 3.0.0 layers,
  met only by evidence files the producing phase writes; at P2 every op is
  held by dated exemptions in `docs/EXEMPTIONS.md`, resolving at P3 and P4.
  `--due PN` fails a phase's own entries at its gate (ADR 0025).
- **Coverage:** `scripts/dialect_coverage.py` lists every op and verifier
  rule with the lit file that exercises it, and checks the census lines
  against the census in both directions.
- **Tests:** 13 lit files for the dialect (round trip in custom and generic
  forms, a diagnostic per verifier rule, canonicalization), GoogleTest for
  the shape arithmetic, pytest for the census schema, the reachability
  checker and the coverage check.
- **CI:** reachability and coverage in lint; the reference staleness gate
  in build-and-test.

### Phase P1: hardware walking skeleton

- **npu-run:** executes an OpenVINO-compiled blob on the NPU through Level
  Zero and the NPU graph extension. `ze_loader.dll` is loaded from System32
  at run time and the Level Zero v1.29.0 and NPU extension headers are
  vendored, MIT, pinned by commit (ADR 0018). Inputs and outputs as `.npy`
  or raw, host latency, device time and host overhead as distributions,
  a per layer profile, per run output hashes, and a JSON report with a
  manifest (`docs/RUNTIME.md`, ADR 0019). Every device wait has a timeout
  and calls without one run under a watchdog.
- **npu-objdump:** an inventory of a blob from its public ELF structure,
  through `llvm::object` (ADR 0020): sections by kind, task sections per
  tile with inferred descriptor counts, barriers, CMX and DDR sizes, the
  metadata section, notes and the compatibility string, as text or JSON.
  Hostile input exits 1 with the reason.
- **Oracle and determinism:** `scripts/oracle_run.py`. Four reference
  models agree bitwise between npu-run and OpenVINO on the same blob, and
  both paths and the compile are deterministic over 50 runs, so the
  correctness baseline is exact equality per blob and driver (ADR 0021).
  `--inject-flip` shows the gate failing.
- **Profile cross-check:** `scripts/profile_crosscheck.py`. Names, order,
  types and execution units agree on every layer; DPU and DMA times agree
  to about 1 us; SHAVE layer times are bimodal and recorded as such.
- **Results:** `experiments/p1/oracle.json` and
  `experiments/p1/profile_crosscheck.json`, with manifests.
- **Fixed:** D-0076 (a profiling query reports only the first run it is
  attached to; npu-run takes a fresh one per run) and D-0077 (npu-objdump
  aborted on a section name that is not UTF-8, found by its fuzz test).
- **Tests:** GoogleTest for the `.npy` reader and writer, the statistics,
  the argument descriptors and the ELF inventory; lit tests for
  npu-objdump on a committed blob; pytest for npu-run, the oracle and the
  cross-check on the device (marked `npu`), and npu-objdump with a seeded
  mutation fuzz test on the committed blob and an offline compiled one.
- **CI:** build-and-test builds npu-run and npu-objdump and runs the tool
  tests with `NPU_REQUIRE_TOOLS=1`.

### Phase P0: foundations

- **Removed:** the v2 source tree (0f25cf1). v2 stays at tag `v2.0.0` and on
  the branch `v2`. See `docs/BREAKING_CHANGES.md`.
- **Build:** an out of tree MLIR project against upstream LLVM 23.1.8, built
  natively with MSVC (ADR 0015). C++20, MSVC conformance flags, compile
  commands exported.
- **Tools:** `npu-opt`, MlirOptMain over the upstream dialects, extensions and
  passes, registered through the `NPURegistration` library the unit tests
  share.
- **Tests:** `check-npu` runs lit on Windows (smoke tests through FileCheck, an
  MLIR Python bindings test) and the GoogleTest suite through a nested lit
  suite. pytest covers the NPU probe, offline and on device.
- **NPU probe:** `scripts/probe_npu.py` records the NPU's properties, checks a
  convolution on the NPU against the CPU under a derived error bound, and
  summarises the compiled blob's ELF sections. `--offline` compiles for
  platform 5010 without the device (`NPU_PLATFORM=5010`,
  `NPU_COMPILER_TYPE=PLUGIN`).
- **CI:** lint, pytest on Windows and Linux (including the offline compile),
  and build-and-test against a prebuilt LLVM release asset, which fails when
  the asset is missing (ADR 0016). `scripts/package-llvm.ps1` produces the
  asset.
- **Ported from v2 at e1a94d3:** the dash lint and its fixture, the REUSE
  setup, the pre-commit hooks and `.clang-format` (ADR 0017).

## [2.0.0] - 2026-12-22

The simulated edge NPU line, phases P0 to P13 and P13b of the v2 rebuild,
tagged at e1a94d3. Phase P14 (INT8) was not completed; its work stays on the
branch `phase/p14-int8` and is not part of this release.

### Interphase P13b: the nightly suite, red on main for twelve days

- **D-0064: the nightly benchmark suite measured every cell and then died on a
  tool its image has never had.** `run_benchmarks.py` built the Accelergy
  estimator without consulting `npu_frontend.external_tools`, and the nightly
  never passed `--skip-external`, so from 2026-09-04 every scheduled run measured
  the whole suite and failed on a `FileNotFoundError`. The harness now refuses
  before its first cell, naming each tool or clone it needs and cannot reach,
  and never skips on a caller's behalf. The nightly passes the flag, with the
  reason and the reversal beside the step, and a test holds the flag and
  `ci.yml`'s external step together. No recorded number moves.

### Phase P13: tiling, double buffering, layout

**Complete pending merge, and the gate is met on all seven clauses.** Section
13.3's three arms and the Section 16.5 ZigZag cross check both ran, are recorded
in `docs/NUMBERS.md` beside the predictions they answer, and both answer several
of their own clauses in the negative. **Two things are left and both are the
owner's**: the Section 2 carve out, which is a paragraph to apply with the
numbers measured, and the Section 5.5 contradiction, which is whether a pass that
is correct and can never move a cycle should be asked for as written. Both are
stated with their measurements in `docs/PHASE_STATE.md`.

**All three passes are in `-O2`**, the ablatable set is eleven, the suite is 217
cells, and the suite has been re-recorded **three times**: at the wiring commit,
at the tree where tiling reaches the suite, and at the tree where the prefetch
starts firing. Nothing after the third moved a counted field, which is why there
is no fourth: `regression-baseline --check` at the final tip reports no drift. **No golden tensor byte moved at
either.** At the wiring commit **not one counted field of the 175 pre-existing
cells moved**, so there was nothing to declare for it and a declaration of a
movement measured to be zero would have been a false one. At the second, **31
cells moved**, every one of them a tight budget cell, every one of them tiling's,
and all of them declared in `docs/BREAKING_CHANGES.md` before the commit that
caused them. The three passes touch no cost model file at all, and over the whole
branch the constants and their headers are untouched; what did change under
`lib/Simulator/` is the version 2 scatter path, which is declared under the
`kVersion` bump.

- **`-npu-assign-layout`, `-npu-tile-to-scratchpad` and `-npu-double-buffer`
  went into `-O2` in one commit**, in Section 12's own positions: layout and
  tiling as the last tensor level passes, double buffering after the conversion
  and before the allocator, because it rewrites transfer tokens that do not
  exist above it. The ablatable set went from 8 to 11 and the suite from 175
  cells to 217, so the **ablation half of Section 2's arithmetic now agrees
  exactly** at 154 cells. Nine hardcoded count sites moved together, three of
  which were tripwires that turned red exactly as their own docstrings said they
  would.
- **Section 13.3's three arms ran on all seven models**, spilling under both
  heuristics, tiling with and without `-npu-fuse-ops`, and the halo boolean
  either way, over each model's frozen budget, the swept ranges and a control
  budget at which nothing is over budget and all six configurations agree.
  Tiling wins on `inception_block` by 404 cycles and loses on `resnet_block` by
  642, and as the compiler stands it extends no model's budget range at all,
  because fusion hides thirty of the suite's forty four compute operations from
  it. `experiments/three_arms.py` is the script and
  `experiments/results-three-arms/arms.json` the record.
- **ADR 0008's tight budgets were re-measured at this tree and did not move.**
  At `-O2` every one of the seven floors is the frozen budget exactly, with the
  tiling pass in or out; four fall only with fusion ablated. The floor is **not
  monotone in the budget**, because the budget is an input to the tiling pass as
  well as to the allocator, so `experiments/tight_budget_floor.py` is a bisection
  followed by a window check and a patient descent rather than a bisection.
- **The ZigZag cross check ran under the mapping the pass chose**, per Section
  16.5, over 42 tiled layers in 59.1 seconds and 747 MiB. The ordering is
  asserted complete before each call and read back off ZigZag's own evaluation
  after it, so the comparison is one mapping and two cost models rather than two
  mappers' totals. Geometric mean 1.160. The mapping is exported in Timeloop
  form as well; no Timeloop is installed and no Timeloop number is claimed.
- **`--emit npu` was dropping `--budget`**, so the tensor level half a caller can
  read was not the half that runs. Fixed, D-0059, and no recorded number moves
  through that path.
- **The pipeline hands the tiling search two things the pass would otherwise
  guess**: the allocator's budget, because there is one budget on this machine,
  and whether `-npu-double-buffer` is in this pipeline, because Section 13.2
  makes the doubled working set the search's problem. **That couples two
  ablation rows** and `docs/PASSES.md` says so beside the row rather than
  leaving a reader to attribute the whole of it to the overlap.
- **D-0052: a tiled result assembled in DRAM cannot be read back**, which is
  D-0050's third part arriving through the wiring. The tiles are written one
  store each and the binary's `operand-defined` and `operand-extent` checks
  satisfy a read out of a single written span, so the first tiled program this
  suite produced did not encode. The pass declined that shape while the question
  was open, and the owner's answer is the region scoped coverage below, so
  **what it declines now is only a result that is both returned and read**,
  which is the one shape the binary still cannot express.
- **D-0054: `-npu-double-buffer` fires on nothing this compiler emits**, so its
  ablation row is a zero about the pair rather than about the pass. The entry
  first blamed the pass's own hoist walk for the programs its probe produced;
  measuring the divergence found none, and **the allocator was the one that
  believed an asynchronous transfer is finished at its issue**. It put a spill
  store between the two halves and it ended the buffer's live range there, so a
  reload and an in flight destination were placed at the same offset. Both are
  fixed and neither moves a number, because the pass still fires on nothing.
  Making it fire is held for a reason that is a measurement rather than a red: a
  prefetched weight stays resident across the computation it hides under, and
  **five of the seven models stop placing at their frozen tight budgets**.
- **`-npu-double-buffer` fires, and declines the prefetches that would not
  place.** It had been in `-O2` since the wiring commit without moving a single
  transfer, because the one transfer with a computation before it is a weight
  load whose `npuisa.const` the prologue would not carry. The constant is
  admitted now, and the pass hoists one to four transfers per model. It also
  asks what the doubled residency costs before it commits: the live intervals
  the allocator collects, with the moving definitions moved, through the
  allocator's own `assignOffsets` at the same budget, strategy and alignment. A
  set that does not place is declined and counted as `would-not-fit`. **ADR
  0008's tight budgets do not move**, which is the whole reason the rule exists:
  five of the seven models stop placing at them with the prefetches taken
  unconditionally. The sweep line peak was tried as the rule first and is a
  lower bound rather than an answer, by 56 bytes on `dilated_stack`, which is a
  cell that stops compiling. The liveness walk moved into
  `ScratchpadLiveness.h` so that the pass asks the allocator's question rather
  than a second copy of it.
- **Checks 8 and 9 gain region scoped coverage on the DRAM side**, which is the
  owner's answer to D-0052 and the other half of the version 2 declaration.
  Inside a declared spill slot the validator tracks exact byte coverage, strided
  writes run by run, and accepts a read when every byte it addresses lies inside
  that one slot and has been written; a read that reaches into the next slot is
  refused for leaving its region. **The scratchpad does not change**, because a
  buffer there has no declared extent and the no merge rule is the only thing
  that can catch an over read into the buffer next door. **No encoded byte
  moves**, so `Program::kVersion` stays 2 and the corpus is not reseeded; all 778
  seeds were run at the parent and here and not one changed verdict, because not
  one of them exercises a spill slot read.
- **D-0056: tiling is expressible now and is not always an improvement.** With
  the validator fixed, tiling compiles on 167 of the suite's 168 cells and
  improves four of them: `conv_bn_relu_stack` goes from a 6432 byte peak to
  **4640** with fusion ablated, `inception_block` loses **all three** of its
  spills, and `lenet` and `lenet_batched` each lose a few hundred bytes. It takes
  one cell away, `resnet_block` with fusion ablated, where the residual keeps the
  block's input resident while the tiles run. Two rules inside the tiling pass
  were tried against that and both are recorded because both failed. **The cause
  was not in the tiling pass at all**: the allocator refused to spill any buffer
  a view was taken of, and what a reload cannot serve is only a view that is
  written through. With the rule narrowed the cell places, with one spill, at a
  peak of 6144 bytes against the 6432 the untiled program needs, and tiling is in
  the suite. Thirty one cells move and **not one at a default budget**.
- **D-0051, D-0053 and D-0055** are the other three the wiring found: `-cse`
  merging every `tensor.empty` of a shape into one value, an argument whose every
  use is a whole value slice never being loaded, and a `--mlir-timing` bound of
  0.2000 that three handoffs carried and that is not in the source. **No bound
  moved.**

- **D-0048: D-0045 was not a defect in the cost model.** P13 was handed the
  charge to change and measured it first. The entry says `gemmCharge` amortises
  the sixteen cycle weight preload across a whole instruction "no matter how many
  times the array is actually refilled"; it does not, and the arithmetic is six
  lines. At the f32 peak the array's area and the peak are the same number, so a
  tile's charge reduces to `rows + WEIGHT_PRELOAD_CYCLES` whether the tile is
  whole or partial, and with `T` folds the fill is charged `T` times. **Applying
  the same fraction to every tile is not the same operation as counting the fill
  once**, and the entry moved from the first to the second in one sentence.
  Verified over 343 shape combinations. **The cost model is unchanged**, so the
  declare then re-record sequence that was to govern the change does not run.
- **D-0045's reproduction crossed two budgets.** It names
  `resnet_block-O2-default-n1`, layer `node_conv2d`, and quotes SCALE-Sim at 1465
  cycles; the committed result for that cell says 549 with no stall cycles, and
  1465 is the same layer at the **tight** budget where SCALE-Sim reports 916
  stall cycles. 1465 minus 916 is 549. Both pairs reconcile against the same MAC
  count, which is why the crossing was invisible. Of the 550 layer rows in the
  suite, 66 carry stall cycles and every one is a tight budget cell.
- **The frozen constants test could not have caught it, and now something can.**
  `FrozenConstants.TheCostModelsNumbers` pins `WEIGHT_PRELOAD_CYCLES` at 16.0 and
  says nothing about where the 16 is charged. `CostModel.TheWeightPreloadIsChargedOncePerFold`
  and `test_the_weight_preload_is_charged_once_per_fold` assert the per fold
  accounting **and assert it apart from** the once per instruction accounting,
  which is the half that matters: the two agree whenever there is exactly one
  fold, and every shape small enough to check by hand has exactly one fold.
- **`TilingInterface` generates tiles for the windowed operations now**, over the
  parallel dimensions only. P1 implemented the introspection half and declined
  the halo arithmetic by name, on the grounds that a wrong tile is worse than no
  tile; this is that arithmetic, for the convolution, both pools and the matmul,
  and it lands before the pass that will consume it. **A tile that splits the
  reduction is declined**, because under fp32 addition is not associative and
  Section 13.2 permits that only behind `allow-reduction-tiling` with its own
  golden set. Declining is a result rather than a failure and the fallback is the
  allocator's spilling.
- **The property that makes a parallel tile exact is asserted rather than
  described.** For every output position of every tile, the window touches the
  same input positions it touched untiled, and the positions lying outside the
  input are the same ones. The second half is what an average pool depends on,
  since it divides by the number of elements that actually contributed rather
  than by the window area. Checked over five window shapes, every tile size that
  divides the output, and every offset.
- **ZigZag is installed, pinned and wired into the external tools policy, and
  unused.** `zigzag-dse` 3.8.5, four seconds, nothing in the lock file moved. It
  joins `EXTERNAL_TOOLS` rather than sitting beside it, so every consumer follows
  with no further edits, and the CI step that asserts the tools are absent now
  asserts all three. The old step body was shown printing "confirmed absent" in
  an image that has ZigZag in it, which is the reason the widening is a change
  and not tidying.

- **`-npu-tile-to-scratchpad` was implemented and landed in no `-O` level.**
  Section 13.2's pass: it fires only when an operation's working set exceeds the
  budget, enumerates the mapping space exhaustively with capacity pruning, scores
  on Section 5.5's two port makespan through the simulator's own cost model,
  records the chosen mapping on every tile, and declines rather than splitting an
  fp32 reduction. It landed in no level because `-npu-lower-to-npuisa` could not
  lower a tiled function yet, so wiring it in would have taken every model in the
  suite from compiling to not compiling. **At that commit the ablatable set
  stayed at eight and the suite at 175 cells**; the wiring entry above is where
  both moved.
- **The cost model has its own library, `NPUCostModel`, and did not change.**
  Section 5.5 requires the tiling pass to score against the one home; reaching
  `gemmCharge` previously meant linking the whole simulator into `npu-opt`.
- **The tiles are emitted at constant offsets rather than as `scf` loops that are
  then unrolled**, because a convolution tile at a dynamic offset is not
  representable in this dialect: the per tile pads differ between the first, last
  and middle tiles of an axis and `pads` is a static attribute. The observable
  contract is unchanged and asserted twice, by the pass about its own function
  and by a lit test from outside: the tiles are fully unrolled and no `scf`
  operation survives.
- **D-0049, opened.** The flake this phase saw once is a bound whose precondition
  is not checked. `cross_check_against_mlir_timing`'s upper bound assumes the gap
  between MLIR's timer and this project's instrumentation is the instrumentation's
  own walk; on a loaded machine it is the walk plus whatever the scheduler did.
  Reproduced at one run in eight under load and none idle. **It is not D-0043's
  deficit bound**, which is the one whose margin P12 asked P13 to watch. Left
  open: the fix is a precondition, not a wider bound.

### Phase P12: performance

**Nothing in this phase changes a simulated number, and that is the phase's
claim rather than a side note.** Goldens are byte identical. Cycles, DRAM bytes
read and written, scratchpad element counts, instruction counts, MAC counts,
energy and area are unmoved in every recorded cell. **The only thing that
changes is host wall clock**, which is a measurement of the machine a run
happened on and never a property of the simulated design. A speedup reported
below is a statement about how long a developer waits, and it must not be read
as the modelled accelerator having become faster. Whatever this phase is worth,
it is worth nothing to the cycle counts, and the reason for saying so here is
that a reader coming to the numbers later has no way to tell those two kinds of
"faster" apart unless somebody writes it down.

- **D-0047: the convolution kernel had never been compiled with OpenMP, in any
  build, in any environment, since P7.** The OpenMP usage requirement was
  attached to the `NPUSimulator` target, and `add_mlir_library` compiles that
  library's sources in a separate object library which the requirement never
  reached. Every consumer of the simulator got `-fopenmp` and the kernels did
  not, so the `parallel for` of Section 10.3 was preprocessed away while the
  configure log said it was there. **The determinism test was the visible cost:**
  it links the simulator, so it had OpenMP, so it printed a thread count of 28,
  set the thread count twice, and compared two single threaded runs. It asserted
  nothing for three phases. `add_compile_options` at directory scope is the fix,
  and `Determinism.TheKernelsAgreeWithThisTestAboutOpenMP` is what makes the
  silence impossible to repeat: it asks the kernels rather than the preprocessor,
  and it is red at every commit from P7 to P12.
- **`npu-sim --kernel-info`** prints whether this build's kernels have OpenMP and
  how many threads they would use, read out of `Kernels.cpp` itself. It is the
  same question on a command line, for a harness or a person who has not got a
  compiler to hand.
- **The convolution now parallelises for real, over batch and output channel,
  with the team capped at the number of output tiles.** The reduction loops are
  untouched, sequential, and in their original order, which is what keeps the
  last bits stable. The cap carries no tuned constant: the collapsed loop has
  `batch * outputChannels` iterations and a thread past that count has no
  iteration to run while still paying for the region's barrier. Without it, five
  of the seven suite models ran **slower than serial** at 28 threads.
- **Measured on the seven models at 1, 2, 4, 8 and 28 threads: 0.86 to 3.17
  times, geometric mean 2.10, and byte identical output at every thread count on
  every model.** `experiments/kernel_threads.py` is the harness and it exits
  nonzero if any byte moves. The one row below 1.0 is `depthwise_separable`,
  whose entire simulation is a fraction of a millisecond inside a process that
  takes longer than that to start; it is reported rather than hidden.
- **The allocator's growth exponent is fitted rather than stepped, and it is
  measured at the four sizes Section 13.1 names.** The gate asks for 500, 1000,
  2000 and 5000 **buffers**; at P5 this benchmark read its sizes as operations
  and the chain allocates one buffer per two operations, so the committed P5
  curve was taken at 249, 499, 999 and 2499. `--size-unit operations` keeps the
  P5 table reproducible. The exponent is a least squares line through log time
  against log size over the whole curve, with the residual at each point beside
  it, and `--check` fails above a ceiling derived from the sizes rather than
  chosen.
- **`experiments/compile_time_benchmark.py --check` and
  `experiments/kernel_threads.py --check` both exit nonzero on a red result**,
  which is P11's rule about tools that must not exit zero on failure, applied to
  two more of them.

### Phase P11: external cross validation and the roofline

- **The roofline check of Section 16.6 lands, and it lands first.**
  `experiments/roofline.py` computes the bound per layer and per cell over the
  committed results and **fails the run** on any cell whose charge falls below
  it. The branch that bound each layer is recorded beside the verdict, because a
  memory bound violation and a compute bound one are not the same finding.
- **And the project says what the check is worth rather than only that it
  passed.** Under the cost model of Section 5.5 `effective_macs` is defined as
  `cycles * peak`, so the compute branch of the bound is identically the kernel's
  own cycle count; and a transfer is charged bytes over bandwidth plus a
  descriptor, so it always costs more than the memory branch its bytes produce.
  The roofline therefore cannot fail against this cost model as it stands. It is
  a regression bound against the phase that introduces a charge no longer built
  from the traffic it moves, which is P13, and both halves of that statement are
  asserted in `test/Python/test_roofline.py` so the day either stops holding a
  test says so. `docs/NUMBERS.md` carries the measurement.
- **`conv2d_charge` joins the Python mirror of `CostModel.h`.** The C++ has had
  it since P7 and the mirror did not, so the convolution charge was the one part
  of the cost model no test compared across the two languages. It now reproduces
  the recorded `effective_macs`, `utilization` and `delta` of four real cells
  exactly, and the depthwise composition, which is the case a wrong mirror would
  get wrong, has its own assertion.
- **SCALE-Sim v3 cross validation, with the gap decomposed into named terms.**
  `experiments/scalesim_export.py` emits a topology and an architecture
  configuration from the allocated IR and reports the divergence as a sum: the
  pooling and elementwise work the topology cannot represent, the DMA outside the
  covered layers, the dilation approximation measured by a second run at the true
  tap extent, the array fragmentation difference, and the memory time neither
  model hid. Coverage fractions are reported beside every agreement figure,
  because an agreement over a topology that silently dropped pooling is an
  agreement on an unstated subset.
- **The divergence prediction is answered as written, and it is largely wrong.**
  340 of 550 layers diverge by more than 25 percent, where the entry predicted
  none would; the direction is mixed rather than systematic; and Kendall tau is
  0.64 over cells against a predicted 0.8. The entry was not edited.
  `docs/NUMBERS.md` answers it claim by claim.
- **D-0044: the pinned SCALE-Sim does not run under numpy 2, and reports a
  missing input file by exiting zero.** Both are measured rather than assumed.
  `scripts/patch-scalesim.py` is the three expression compatibility fix, applied
  by hand and never as a side effect of running a benchmark, and every result
  manifest records the installed tree's sha256 beside the upstream git sha so a
  reader is told the tool was modified. The exporter never reads an exit status
  as an answer.
- **D-0045, found by the cross validation and deliberately not fixed here.** This
  project charges the array's weight preload once per instruction and SCALE-Sim
  charges it per fold, which is the dominant term in the fragmentation column and
  is worth roughly a factor of three on a narrow deep convolution. Retuning a
  cost model against an external tool would invalidate every ablation already
  recorded, so P13 gets a reproduction instead of P11 getting a silent change.
- **Energy and area per component, from Accelergy at a pinned 45 nm.** Every cell
  records `energy_pj`, `area_mm2`, both per component breakdowns,
  `energy_pj_per_inference`, `edp` and `technology_node`. The array's action
  count is the **raw** `macs` and a test builds a cell whose `effective_macs` is
  four times its `macs` to check which one the answer followed. `lenet` costs
  54.4 uJ per inference and `depthwise_separable` 1.7 uJ; the whole design is
  8.5 mm2, of which the 1 MB scratchpad is 6.4.
- **The energy numbers carry what they are worth on their face.** Only the per
  action coefficients are external, so a counting bug in the simulator would
  propagate straight into them. And the fp32 MAC coefficient **fails** Section
  16.4's order of magnitude sanity check at a factor of 10.7, because Aladdin's
  figure is a synthesised pipelined unit and the published one is a combinational
  datapath. The bound was not widened: the measured value is pinned instead, and
  `docs/NUMBERS.md` records that at the published coefficient the scratchpad
  would be the largest consumer on every model, so no conclusion in this project
  rests on the array being dominant.
- **Fusion is re-argued in energy terms and the answer is exactly zero.**
  `-npu-fuse-ops` moves no picojoule on any of the seven models, because an
  unfused chain on this machine already keeps its intermediate in the scratchpad.
  What it would be worth where the intermediate spilled is quantified beside it:
  up to 46 percent of `depthwise_separable`'s whole energy budget.
- **The result schema is at version 2 and the baseline at version 3**, both
  declared in `docs/BREAKING_CHANGES.md` before the commits that moved them and
  re-recorded in one run each afterwards. No golden tensor and no counted metric
  moved.
- **The external tools are pinned by git sha in `docs/adr/0003`** and cited the
  way each repository asks to be cited, in `report/references.bib`. Four of the
  six specify no citation form and their entries are constructed from their own
  packaging metadata, which the entry says.
- **D-0046: the suite was green only on the machine that had the external
  tools.** Found by the first CI run of this branch, in three clusters with one
  cause. Two tests that exercise the budget gate and rerun determinism were
  driving the whole harness and so invoking Accelergy; they pass
  `--skip-external` now, and what that gives up is recovered by a test running
  the same determinism check with the P11 fields where the tools exist. A line
  level `type: ignore` was correct where SCALE-Sim is installed and wrong twice
  where it is not, replaced by a per module override that moves no global
  strictness setting. `test/Python/tools.py` gains `NPU_EXTERNAL_TOOLS` and the
  policy D-0032 established: **skip when nobody promised the tool, fail when
  somebody did.** The project now has to stay green in two environments and both
  are rehearsed.
- **Python coverage is measured over three trees and gated per tree.**
  `python/npu_frontend` at 93, `scripts` at 16 and `experiments` at 58, each
  rounded down from what the CI image can execute, and never blended: a blend
  would let the frontend's size carry the scripts tree and hide a fall in either.
  The P8 rationale for measuring one package root is recorded in
  `scripts/coverage.sh` and superseded: `scripts/` is 974 statements and
  `experiments/` 1444, and both carry real logic now.
- **Subprocess coverage is wired**, worth 1.8 points on the frontend alone,
  because scripts and the benchmark harness are exercised as subprocesses that
  `pytest-cov` did not see. Stale coverage data is erased first, which is D-0037
  applied to the Python side. The coverage job's pytest phase is slower for it,
  248 seconds to 302.
- **Two modules were made environment independent so a coverage threshold could
  mean the same thing in both places.** CI found `python/npu_frontend` at 92.9004
  against a threshold of 93 that had been set before `external_tools.py` joined
  that tree; the module decides what an environment can reach, so half its
  branches cannot run in either environment. Re-measuring found a second cause:
  `pass_stats.interpreter_is_traced` answers on `sys.settrace` under the 3.12 the
  CI image ships and on `sys.monitoring` under the developer machine's 3.14.
  Both are covered by substitution now rather than by lowering the gate, so the
  frontend and `scripts` measure identically under both tool environments **and**
  both tracing backends. Two `# pragma: no cover` comments came off because the
  branches they excused are tested.
- **The regression baseline records which environment it was taken in**, and
  compares suite pass and skip counts only between environments that can run the
  same tests. `failed` is compared always, the test name lists are compared
  always, and within one environment the counts are still exact, so a test
  silently starting to skip is still drift. A difference between two
  environments is printed rather than discarded. Without this the baseline could
  not be green in both places at once: thirteen tests run where the external
  tools are installed and skip where they are not.
- **D-0046's second half: the rehearsal shim was wrong by exactly two tests.**
  `test_the_column_order_is_the_pinned_versions_own` and
  `test_the_layout_header_is_the_pinned_versions_own` read the example CSVs out
  of the pinned SCALE-Sim source clone and never import `scalesim`, so a shim
  that modelled the import and the binary left them running. The shim models the
  clone now and predicts CI's suite row exactly, the recipe is recorded in
  `docs/PHASE_STATE.md`, and those two tests use the same skip or fail policy as
  the rest of the suite instead of a bare file check.
- **The per pass timing gap bound does not run under a tracer, and says so.** Its
  premise is that the gap is the instrumentation's own operation walk; a tracer
  stretches everything else in that window too. Measured: untraced worst gaps
  0.0658, 0.0729 and 0.0690 ms, under `coverage` 0.2757, 0.0844 and 0.0769. The
  deficit bound and the totals still run, and `run_benchmarks.py` prints that the
  gap bound did not, because a check that is off must not look like one that
  passed.

### Phase P10: measurement

- **Every number this project publishes now comes from a recorded result file.**
  `experiments/run_benchmarks.py` writes one JSON per cell under
  `experiments/results/`, atomically, carrying every field of Section 16.1's
  schema. A field a later phase fills carries `null` **and a reason naming that
  phase**, so a reader is told which number is missing rather than left to read
  an absence as a zero. The counted metrics and the timed ones are kept apart:
  `instruction_count` is an exact integer, and every wall clock is an object with
  ten trials, a median and an interval, because a single wall clock sample sitting
  beside an exact count with nothing distinguishing them is how a reader is misled
  about which numbers carry uncertainty.
- **The 90 minute suite budget of Section 2 is enforced as a gate.** The run
  fails when the measured runtime exceeds it. Measured here: **175 cells in 1.76
  minutes, 0.60 seconds per cell.**
- **The README carries a results table, and a test refuses a number in it that
  is not in a committed result file.** `docs/NUMBERS.md` is the ledger behind it:
  every headline number with the file it comes from, the full ablation table, and
  the mechanism behind each of its six zero rows.
  `report/generated/macros.tex` is generated by `experiments/results_to_tex.py`
  and tracked rather than gitignored, so a second test can assert the commit it
  names is the commit the results were measured at. Both nets were proven red on
  a deliberate fault and restored.
- **Every pass in `docs/PASSES.md` now cites a measured ablation delta**, which
  Section 12 has required since P0 and no phase could supply until there was a
  harness. Two of the eight ablatable passes have a nonzero row.
- **Two CI steps switch on**: `pytest slow cells` in the main pipeline and the
  `full-matrix` job in the nightly, both at the phase the Section 19.0 activation
  table names. The nightly runs the whole benchmark suite against its budget into
  a scratch directory, never over the committed results.
- **D-0040: seven tests were marked `slow` when the model suite landed and CI has
  never run one of them**, because the only step that runs slow tests is the one
  the activation table kept off until now. They ran on the developer machine and
  nowhere else. Switching the step on is the fix, and it carries a guard that
  fails when the marker selects nothing, so the situation cannot recur quietly.
- **D-0041: the jobs that run this suite check out the full history now**, and
  the code refuses rather than guessing when they do not. P10 is the first phase
  whose tests ask questions about history, `actions/checkout` fetches one commit
  by default, and the first CI run of these tests produced eight failures that
  were all the same absent history. The more serious half was in this project's
  own code: `is_ancestor` answered "not an ancestor" where the honest answer was
  "cannot tell", and `landing_sha` returned the graft commit, a plausible looking
  sha that is not the answer and that would have been recorded as a result's
  `prediction_sha`. Both refuse now, naming the checkout and the fix, so a
  truncated history is one readable message rather than eight assertions about
  shas.
- **D-0042: a git fatal is never read as an answer.** The second CI run was red
  the same way with the evidence moved: the history was fetched, the commits
  existed, and the tests still called them absent. The workspace is owned by the
  runner user and the job runs as root in a container, so git refused the
  repository as dubiously owned and exited 128, and this project read any nonzero
  exit as "no". `git rev-parse --is-shallow-repository` prints its fatal to
  **stdout**, so even the guard added the day before passed and let everything
  downstream run. Every git call in `npu_frontend.predictions` now goes through
  one runner that raises, quoting git, unless the exit code is genuinely an
  answer. `commit_exists` moved to `rev-parse --verify --quiet`, because
  `cat-file -e` returns 128 for an absent object **and** for an unreadable
  repository and cannot tell them apart at all. `safe.directory` is set
  immediately after the checkout in all three container jobs that run the suite,
  one of which had never set it, and the two later settings that used to be the
  first are no longer what makes anything work.
- **D-0043: the cross check between the two clocks carries the precision of the
  coarser one.** `--mlir-timing` prints seconds to four decimals, so every figure
  read from it is a multiple of 0.1 ms standing for a number this project cannot
  see, while the instrumentation's own figures are microsecond resolution. The
  comparison treated both as exact, and a sum of eleven rounded values against an
  exact sum went red in CI's coverage job on a margin of 1.7 microseconds. The
  quantum is now derived from the text actually parsed, per report, and every
  bound is expressed in it: half a unit in the last place per pass, and that
  times the pass count for a sum. **The per pass bound got tighter, from a
  loosely chosen 0.15 ms to a derived 0.05 ms**, because the point of the clause
  is that the bound is principled rather than that the test is green.
- **The tight scratchpad budget does not cross the batch axis**, recorded in
  `docs/adr/0010`. Six of the seven models do not allocate at batch 4 under the
  tight budget measured for them at batch 1, because a tight budget is the
  smallest budget at which *that program* allocates and a model at batch 4 is a
  different program with a peak 2.9 to 4.0 times larger. Cells that name the
  tight budget therefore run at the model's declared batch. **No constant in ADR
  0008 moves**; extending them to a second batch is a re-measurement and belongs
  to P13, which is also the phase that makes a budget below the peak reachable at
  all.
- **The compiler measures itself, per pass, from inside the pipeline it runs.**
  A `PassInstrumentation` in `lib/Pipeline/PassStats.cpp` walks the operation
  each pass is handed in `runBeforePass`, walks it again in `runAfterPass`, and
  records the pair with a wall clock, as JSON. Two new flags surface it:
  `npu-compile --pass-stats-json PATH` and
  `npu-opt --npu-pass-stats-json=PATH`. `npu-compile --mlir-timing` passes
  MLIR's own timing output through as the independent cross check that the two
  clocks measured the same run. **No flag computes the counts**, which Section
  16.2 states as a correction of an earlier draft: `--print-op-stats` prints one
  summary for one invocation and cannot produce a before and after pair per pass
  inside a running pipeline.
- **Predictions are registered before the measurements they predict, and git
  proves the ordering.** `experiments/predictions/` carries one entry per
  prediction, each naming its hypothesis, its predicted direction, a magnitude
  bracket, the exact result field it concerns and what observation would falsify
  it. Result files carry `prediction_id` and `prediction_sha`, and a test asserts
  `git merge-base --is-ancestor` holds between the commit the prediction landed
  in and the commit the result was measured at. Section 17.8 calls this the
  software analogue of a registered report, and it lands here rather than at P11,
  where its first user is, because a mechanism that arrives with its first
  consumer has never been tested when it matters. Two entries land with it: P10's
  own ablation prediction, taken through the whole path, and P11's SCALE-Sim
  divergence prediction, written before any exporter exists to produce a number.
- **`npu-compile --ablate PASS` runs Section 16.2's leave one out ablation**
  through the level's own pipeline, with the pass left out by the pipeline's own
  `ablate` option rather than by a pass list assembled in Python. The ablatable
  set is read from the compiler at run time and a pass outside it is refused by
  name. `-canonicalize` has two positions at `-O2` and is one pass to ablate, so
  its row removes both.

### Interphase P9b: the open questions P9 handed on, decided

Four items the P9 handoff carried as open questions, taken deliberately between
P9 and P10 rather than folded into either. No new pass, no new phase gate.

- **`-npu-fuse-bias` fires on a model of the suite now.** `dilated_stack`'s
  `conv1` was biasless and followed directly by a `Relu`, and it now carries a
  separate channel shaped bias `Add` between them, which is the shape Section
  11's broadcast carve out exists for and which no exported graph produces. So
  the pass's Section 16.2 ablation row at P10 is a measurement rather than a row
  of zeros: `dilated_stack` is thirteen instructions at `-O0` and twelve at
  `-O2`, with the answer bit identical and the cycle count back to exactly what
  it was before the node existed. `GENERATOR_VERSION` moves from `1.0.0` to
  `1.1.0`, every `dilated_stack` cell of the baseline moves, and
  `docs/BREAKING_CHANGES.md` declared all of it before the commit that caused it.
- **The CI image carries `libomp-18-dev`, so two of its three jobs stop making
  a weaker claim than the third.** `build-and-test` and `sanitizers` configure
  with clang, which needs `libomp` and `omp.h`; the coverage job passes no
  compiler, gets gcc, and finds `libgomp` because `g++` brings it. So one image
  printed `OpenMP: not found` in two jobs and `found 4.5` in the third, and
  Section 10.3's determinism assertion, that one thread and the maximum produce
  bitwise equal buffers, was comparing a single threaded run against itself
  wherever OpenMP was absent. The image's own smoke test now compiles, links and
  runs an OpenMP program rather than testing for a header, which is the failure
  class D-0025 was. **This takes effect only once the image is republished**,
  which is a dispatch of `llvm-image.yml` and an hour of runner time.
- **CI has an NDEBUG build for the first time**, which is the release half of
  Section 9.3's "every build mode" clause. The new `ndebug` job configures
  `-DNPU_FORCE_NDEBUG=ON`, asserts in its own configure log that the option
  took, and builds and runs `NPUSimulatorTests` and `NPUEncodingTests`, which
  are the two binaries that link no MLIR and are therefore the two D-0031 allows
  that directory to build. **CI previously claimed this coverage and did not
  have it**, in a comment that said the sanitizers job's `RelWithDebInfo`
  implied `-DNDEBUG`; against an assertions LLVM it does not, which is D-0028
  and now D-0036. A second LLVM tree built without assertions is deliberately
  declined, in `docs/adr/0009`.
- **`scripts/regression-baseline.sh --check` is a CI step**, at the end of
  `build-and-test`, with the golden tolerance left at **zero**. P8 and P9 both
  left it out because a byte identical golden comparison bounds two runs of the
  same build and CI is a different compiler and a different libc; neither phase
  could answer whether that matters without a run. The step is the run. If the
  container reproduces the developer machine bit for bit, that is a property
  worth having proven. **It does.** Every cell's instruction, cycle, DMA and MAC
  field, all 21 golden tensors, the 4.470e-08 largest movement and every suite
  count reproduce bit for bit under clang in the container against a baseline
  recorded under gcc on WSL2, over four CI runs and at least two runner hardware
  generations. The tolerance stays at zero, now on evidence rather than on
  principle. Had it not, the drift report is the measurement, and the report was
  rewritten to carry it: a golden difference now names how many elements moved,
  at which index, from what to what, and how many units in the last place that
  is.
- **One baseline field is bounded rather than fixed, and it is the only one.**
  `max_abs_error_vs_onnxruntime` has two ends and only one is this project's:
  the goldens pin the compiler's end bit for bit, so a movement with green
  goldens is the *oracle* moving, and `onnxruntime` dispatches its CPU kernels on
  what the host supports. Two activation proof runs on different runner hardware
  moved eighteen cells by 1e-8 to 1e-7 **in both directions** with no golden and
  no cycle count moving at all. The field is checked against Section 17.4's end
  to end band now, imported from the new `npu_frontend.tolerances` module that
  `test_end_to_end.py` also reads rather than keeping its own copy; the recorded
  value stays as documentation of the recording host, the way `tool_versions`
  does; and a movement inside the band is printed with its magnitude and
  direction rather than passed over. `GOLDEN_TOLERANCE` and every other field
  keep their equality, which the same runs earned. D-0039.
- **The dash linter runs on the interpreter CI actually has.** Two
  unparenthesised `except A, B:` clauses were PEP 758 syntax, legal on Python
  3.14 and a `SyntaxError` on the 3.12 the CI image ships, so the linter failed
  to parse the first time anything ran it inside the container. The grammar
  target of black and ruff is `py311` now, which is what `requires-python`
  declares, so the floor is enforced by a tool rather than promised in a field
  nothing reads; mypy is at `3.12`, the lowest it can go while numpy's own
  shipped stubs need 3.12. And the baseline runner prints the child's output
  when a dash lint invocation fails, because that suite has no machine readable
  file and a count of zero says nothing a reader can act on. D-0038, found by
  the first CI run of the step above.
- **`scripts/coverage.sh` clears the previous run's execution counters**, so the
  number it reports describes the suite that just ran rather than the union of
  every suite the build directory has ever run. gcov accumulates, and nothing
  had ever deleted a `.gcda`; the visible symptom is a collection that aborts
  once a hot line's counter passes 2^32, and the quiet one is that a line
  covered by a deleted test stays covered. D-0037. The measured percentages do
  not move: C++ 86.5 and Python 90.50 either way.
- **`-sccp`'s ablation row stays zero, and the distinction is written down.**
  Constant propagation needs a call graph to cross and an imported model is one
  function, so no model change alters that row. Two zero rows, one a gap in the
  suite and closed, one a true property of the programs this compiler compiles
  and kept. `docs/PASSES.md` says which is which and
  `test_sccp_has_nothing_to_do_on_a_single_function` holds the second.

### Phase P9: optimization passes and optimization levels

Every user visible movement of this phase is named here, and the one that moves a
recorded number is declared in `docs/BREAKING_CHANGES.md` as well.

- **`-O1` and `-O2` exist and `npu-compile` builds them.** All three levels are
  registered as `npu-opt` pass pipelines and all three are implemented; until
  now the higher two were named and refused by name.

  ```
  scripts/npu-compile model.onnx -O 2 --emit nbin -o model.nbin
  npu-opt model.mlir --npu-O2
  npu-opt model.mlir --npu-O2=stop-after=npu
  ```

  `-O1` is `-npu-constant-fold` and `-canonicalize` on top of `-O0`. `-O2` adds
  `-npu-fuse-bias`, `-npu-fold-batchnorm`, `-npu-fuse-ops`, a second
  `-canonicalize`, `-cse`, `-sccp` and `-symbol-dce`. Layout assignment, tiling,
  double buffering and calibration are the four rows of Section 12's table this
  phase excludes by name; they arrive at P13 and P14 and no level claims them.
- **Four new passes in the `npu` dialect**, each with a positive lit test and at
  least one case proving it does not fire where it should not:
  `-npu-constant-fold`, `-npu-fuse-bias`, `-npu-fold-batchnorm` and
  `-npu-fuse-ops`. `docs/PASSES.md` carries before and after IR, the guards, and
  what each was measured to do on the model suite.
- **`npu.fused_op` and `npu.yield` have a producer**, so both reachability
  exemptions are deleted and `scripts/check-reachability.py` passes with an
  **empty** exemption block for the first time.
- **The answers move at `-O2` on one model, by 4.47e-08.**
  `conv_bn_relu_stack` is the only model in the suite carrying an unfolded batch
  norm; folding it changes the accumulation order, and it also takes that model
  from 23 instructions to 15 and from 1372.50 simulated cycles to 1160.50. Every
  other cell of the baseline is unchanged, `-O0` included and `-O1` included.
  `docs/BREAKING_CHANGES.md` declared it before the commit that caused it.
- **`--emit npu` now runs the level's tensor level passes** rather than
  returning the importer's text unchanged. At `-O0` there are none, so the stage
  parses, verifies and reprints, and it comes out byte identical to
  `--emit import`. At `-O1` and `-O2` it is the optimized IR, which is also what
  the reference interpreter is given, so `refexec` is an oracle for the passes
  and not only for the backend.
- **`npu_frontend.refgraph` executes `npu.fused_op`**, by binding the region's
  block arguments to its operands and walking the body.
- **The end to end matrix gained its level axis.** Seven models, three levels,
  two batch sizes, five input classes, two oracles: four hundred and twenty
  cells, up from a hundred and forty. The tolerances did not move.
- **The regression baseline records every level**, at `schema_version` 2. Forty
  two cells where there were fourteen, twenty one golden tensors where there
  were seven, a `levels` field, and a `max_abs_movement_vs_o0` on every cell.
  `per_level` has left `absent_fields`; `energy` is still there and still names
  P11.
- **`scripts/build-model-ir.py` sweeps every level the compiler builds**, so an
  operation that only a `-O2` pipeline creates has a model IR file to appear in.
  The filenames gained an `-O<level>` component.
- **`npu-opt --npu-describe-pipeline` reports a `stage` per pass**, `npu` or
  `npuisa`, which is how the driver asks for the tensor level half of a level
  without naming its passes.

#### Fixed at P9

- **`-sccp` did nothing at all on this dialect** and now does something: the
  `npu` dialect implements a constant materializer, without which MLIR's
  constant propagation reached the right answer and had nowhere to write it.
  D-0033.
- **Two operations that share a destination get two buffers.** `-cse` merges
  identical `tensor.empty` operations, which is correct on tensors, and the
  lowering used to turn one of them into one `memref.alloc`, which made two
  instructions write one buffer. D-0034.
- **A constant's transfer, and a destination's allocation, are emitted where the
  data is used** rather than where `-canonicalize` and `-npu-fuse-ops` hoisted
  them. Without this `-O1` was 37 percent slower than `-O0` on LeNet, because
  every transfer was serialised ahead of every computation, and `-O2` could not
  place LeNet's tight budget cell at all. D-0035.

### Phase P8: the walking skeleton and the safety net

- **`npu-compile` exists.** One entry point from an ONNX model at the pinned
  opset to a `.nbin`, at `-O0`, with staged output:

  ```
  scripts/npu-compile model.onnx -O 0 --emit nbin -o model.nbin
  scripts/npu-compile model.onnx --emit npuisa
  scripts/npu-compile model.onnx --emit npu --verbose
  scripts/npu-compile --describe-pipeline
  ```

  `--emit` stops after `import`, `npu`, `npuisa` or `nbin`. At `-O0` the first
  two are the same text, because `-O0` runs no `npu` level pass; a test asserts
  that, so the day `-O1` lands the assertion moves with it. `--budget` sets the
  scratchpad budget, `--strip-debug` writes an empty debug section, and
  `--verbose` prints the stage timings on stderr, where they do not land in the
  output somebody is piping. It is a Python driver at
  `python/npu_frontend/compile.py` with a thin launcher at `scripts/npu-compile`;
  there is no `tools/npu-compile` C++ tool, because the import step is Python by
  design.
- **Running the result stays `npu-sim`'s job.** The driver compiles, the way a
  compiler does. `npu_frontend.run_program` wraps the simulator for the test
  harnesses and returns the outputs as arrays and the statistics as a
  dictionary.
- **The end to end matrix runs.** Seven models, two batch sizes, five seeded
  input classes, at `-O0`, each cell checked against `onnxruntime` and against
  the reference interpreter, with the absolute and the relative bound asserted
  separately. `test/Python/test_end_to_end.py`.
- **`generate_model` takes a `batch`.** Section 17.4 sweeps the batch size over
  every model where Section 15 pins one per model, and the batch is now a
  parameter of an export rather than a second registry. The weights and the node
  counts do not move with it, and a batch equal to the registry's writes the
  registry's own file.
- **`npu_frontend.refgraph` executes an `npu` module with `refexec`**, which
  makes the reference interpreter an oracle for a whole model rather than for
  one operation.
- **The coverage thresholds are real, replacing the zeros of Section 19.0.**
  Measured on 2026-08-31: C++ lines 86.1 percent over `lib/Dialect`,
  `lib/Encoding` and `lib/Simulator`, C++ branches 77.3 percent, Python lines
  90.6 percent over `python/npu_frontend`. CI enforces 85 for C++, which is
  Section 17.7's floor, and 90 for Python, which is that section's rule of the
  measured value rounded down to a whole percent. `scripts/coverage.sh` takes
  the Python threshold as a second argument, measures with `pytest-cov` over the
  whole matrix rather than the fast subset, and reports branch coverage for the
  allocator and the decoder separately, where Section 17.7 says the error paths
  matter most: the allocator 97.8 percent of lines and 90.2 of branches, the
  decoder 94.6 and 91.4.
- **A Python threshold that cannot be measured is a failure, not a skip.** If
  the suite's dependencies are not importable and a nonzero Python threshold was
  asked for, `coverage.sh` fails rather than passing on a number nobody
  computed. At a threshold of 0 it prints an off line and continues.
- **`scripts/coverage.sh` tells the Python suite which build directory it
  built.** It exports `NPU_BUILD_DIR`, derives `MLIR_PYTHON_PACKAGES_DIR` from
  that directory's CMake cache when the caller has not set one, and refuses
  before running pytest if the binaries it just built are missing. Without this
  the suite looked for them in `build/`, which the coverage job does not have.
  D-0032, found by CI.
- **The test suite has one rule for finding a built binary**,
  `test/Python/tools.py`, replacing three that disagreed. A missing binary is a
  skip when nobody named a build directory and a **failure** when somebody did,
  because naming one asserts that the build is there.
  `test/Python/test_tool_discovery.py` makes a second copy of the rule a red
  test.
- **`scripts/check-reachability.py` runs in full and passes.** All five layers
  of law 2 are decided for every operation of the `npu` dialect, and the CI
  step is on. Every **imported computation** operation meets all five with no
  exemption of any kind; the two structural operations, `npu.fused_op` and
  `npu.yield`, carry dated exemptions from the model layer naming P9, because
  `-npu-fuse-ops` is the only thing that creates one and it lands at P9.
- **The simulation layer became mechanical**, which is what P7 left on this
  phase's desk. It used to be a substring search over
  `lib/Simulator/Simulator.cpp`'s operation table, which is a comment; it is now
  decided from `docs/ISA_OPCODES.json`, generated from the ISA description and
  kept honest by the staleness gate, the way P6 made the encoding layer
  decidable. The description gained a `needs_kernel` field per opcode for it.
- **`scripts/build-model-ir.py`** writes every model's `npu` and `npuisa` level
  IR into `experiments/models/`, at both batch sizes, which is what the model
  layer of Section 17.5 reads. It is a build artifact and nothing commits it.
- **`scripts/regression-baseline.sh` records the safety net of Section 17.6, and
  `--check` diffs against it.**

  ```
  bash scripts/regression-baseline.sh            build, measure, record
  bash scripts/regression-baseline.sh --check    build, measure, diff, fail on drift
  ```

  It records into `test/baseline/baseline.json` the pass, fail and skip counts
  and the test names of every suite plus the dash lint, the git sha, the tool
  versions, and one cell per model per level per budget carrying the instruction
  count, the cycles, the two DRAM byte counts, the MAC count and the largest
  absolute error against onnxruntime. The `-O0` output tensors go to
  `test/baseline/golden/` as `.npy`. Every number comes from a machine readable
  source: lit's `--output`, GoogleTest's `--gtest_output=json:`, pytest's
  `--junitxml` and the simulator's `--json-stats`. Nothing parses a log.
- **The baseline schema is versioned and does not claim what it cannot
  compute.** `schema_version` is 1, `--check` refuses a version it does not
  recognise rather than reading a later field as a regression from zero, and
  `absent_fields` names `energy` as arriving at P11 and the per level fields as
  arriving at P9.
- **Every model carries a tight scratchpad budget**, measured on 2026-08-31 and
  frozen as a required field of its `ModelSpec`, with `TIGHT_BUDGETS` derived
  from the registry. `docs/adr/0008-per-model-tight-scratchpad-budgets.md`
  records the measurement and two deliberate deviations from Section 15: the
  rounding quantum is the allocator's own 64 byte alignment rather than 4096,
  and the fixed fraction that section asks for is inoperative until tiling
  lands at P13, because on five of the seven models the smallest allocatable
  budget is the peak itself.
- **`npu_frontend.metamorphic`** holds four of Section 17.3a's five metamorphic
  relations and its dead subgraph injection. The fifth, pad then slice back,
  cannot be written: `Pad` is refused by this importer by name and `Slice` has
  no converter, and adding either so a test could use it would be growing the
  operator set to satisfy a test. It is recorded in `NOT_IMPLEMENTED` with that
  reason and a test asserts the reason is still true.
- **`npu-opt --npu-describe-pipeline` also reports `eliminates_dead_code` per
  pass**, which is how the dead subgraph check knows which levels its
  instruction count claim applies to. Both of `-O0`'s passes declare `false`.
- **`npu_frontend.input_classes`** holds the five classes of Section 17.4 with
  their seeds derived from the cell's own identity, so a failing cell's input
  is reconstructible from the cell's name with no run log.
- **`npu-opt` has optimization levels.** `--npu-O0` runs the `-O0` pipeline of
  Section 12, which is import and verify followed by `-npu-lower-to-npuisa` and
  `-npu-allocate-scratchpad`. The level's pass list lives in `lib/Pipeline/` in
  C++ rather than in the Python driver, because the `PassInstrumentation` of
  Section 16.2 has to sit on the `PassManager` that actually runs the passes.
  The allocator's options are forwarded, so `--npu-O0=budget=8192` reaches it.
- **`--npu-O1` and `--npu-O2` are not registered and asking for one is an
  unknown argument.** They arrive at P9. A level registered with an empty
  pipeline would run and produce `-O0`'s answer, which is worse than a refusal.
- **`npu-opt --npu-describe-pipeline`** prints every level as JSON with its
  passes and their `ablatable` properties. That is how a caller reads the
  ablatable set at run time instead of keeping a second copy of it.
- **`npu-sim --json-stats <path>`** writes the run's statistics as JSON, which
  is what a caller reads. Nothing scrapes them out of the human readable form,
  because the one number nothing may guess at is `stats.instructions` and it is
  exactly the number a text parser would guess at. The keys are the text labels
  with their spaces turned into underscores, plus `reached_halt` and
  `single_port`, and the file is written only when the run succeeded. The flag
  is not spelled `--stats-json`: LLVM's Support library registers that name for
  its own statistics counters and every tool linking Support inherits it.

### Phase P6: the binary format and the generated ISA

- **The instruction set is described once, in
  `include/NPU/Encoding/NPUISADescription.td`.** The `Opcode` enum, `kMaxOpcode`,
  the arity, field presence, memory space and element type rules the validator
  reads, the validation check names, the disassembler's format strings, the
  simulator's dispatch skeleton, the opcode table in `docs/ISA_MANUAL.md` and the
  opcode list `scripts/check-reachability.py` reads are all generated from it by
  `npu-isa-tblgen`. Before this they were four hand maintained places that
  nothing but discipline kept consistent.
- **`ninja -C build npu-isa-doc` regenerates `docs/ISA_MANUAL.md` and
  `docs/ISA_OPCODES.json`**, and `scripts/check-isa-staleness.sh` is the CI gate
  that fails when the committed artifacts drift from the description. It is the
  same shape as the `DIALECT_REFERENCE.md` gate that has run since P1, so there
  is one staleness mechanism in this project rather than two.
- **`scripts/check-reachability.py` decides the encoding layer from
  `docs/ISA_OPCODES.json`** rather than by searching a source file for the
  operation's mnemonic. This is a user visible change to what the check reports:
  the encoding layer becomes decidable from this phase, and the `--skip-models`
  run now says `layers checked: import, lowering, encoding`.
- **`docs/ISA_MANUAL.md` exists**, written like a small processor manual.
- **The `.nbin` binary format exists**, at `Program::kVersion = 1`. A fixed
  header, then input regions, output regions, constants with their data, the
  allocator's spill slots, the instructions, and an optional debug section, each
  length prefixed by a `u32` count and none of them tagged. The byte order is
  **host order**, so a `.nbin` is not portable across byte orders, and the
  manual says so plainly rather than claiming little endian.
- **`ElemType` is `{ F32 = 0, I8 = 1, I32 = 2 }` and every instruction carries a
  `scale`, a `zeroPoint`, a `requantMultiplier` and a `requantShift` from
  version 1.** Those fields, and nothing broader, are what let P14 land without
  a version bump.
- **`Program::kMaxCount` is `1 << 28`**, one constant applied to every `u32`
  count field, reported by the `count-cap` check. The decoder additionally
  refuses any count whose payload cannot fit in the bytes that remain, before
  anything is reserved.
- **`Program::validate()` implements all thirty three checks of Section 9.2**
  and returns a structured error naming the check and the instruction index.
  `Program::decodeUnvalidated()` exists for `npu-objdump`.
- **`-npu-lower-to-npuisa` writes `npuisa.arg` on every argument of the function
  it produces**, holding `"in"` or `"out"`. This is a user visible change to the
  IR the pass emits. The argument order is unchanged; what is new is that the
  input and output split is stated rather than counted, and the encoder refuses
  a function without it. `docs/ARCHITECTURE.md` records the decision and the
  alternatives, and `docs/PASSES.md` records the behaviour.
- **The encoder assigns the DRAM map**: inputs, then outputs, then constants,
  then the allocator's `npuisa.spill_slot` allocations, each aligned to 64
  bytes. That discharges the obligation P5 left on this phase.
- **`npu-translate` exists.** Allocated `npuisa` IR in, a `.nbin` out, with
  `--strip-debug` for an empty debug section. It fails and writes no output file
  on an operation it cannot encode, and the output file is not created before
  the encode result is known. A module holding more than one function is
  diagnosed rather than truncated.
- **`npu-objdump` exists.** It disassembles a `.nbin`, and it decodes without
  validating so that a suspect file can still be dumped, with a warning block
  naming the check that rejected it.
- **The debug section is populated from MLIR locations**, so a pipeline
  assembled with a pipe needs `npu-opt --mlir-print-debuginfo` for the ONNX node
  names to survive as far as the encoder. Without it the binary carries an empty
  debug section, which is legal.
- **`NPUEncodingTests` exists**, the fourth GoogleTest binary. It carries the
  round trips and the frozen constants, every named check of Section 9.2
  triggered once, the property test of Section 17.2 at 1000 iterations and a
  fixed seed, and the seed and regression corpus of Section 17.3 at 733 cases.
- **A `RESHAPE` whose result holds a different number of elements from its
  operand is now rejected**, by the `result-shape` check. The manual stated the
  rule and nothing enforced it.
- **`fuzz/nbin_decode_fuzzer` exists**, behind `-DNPU_ENABLE_FUZZERS=ON`, which
  needs a clang toolchain. It decodes, validates, and asserts two properties
  beyond crash freedom: a file it accepts re-encodes to exactly the bytes it
  came from, and a file it frames survives the disassembler. `fuzz/corpus/`
  carries eight seeds, every one produced by the tools rather than typed, and
  `fuzz/README.md` carries the recipe that regenerates them.
- **Four range diagnostics changed wording**, from "runs from A to B" to "runs
  from A for N bytes". This is a user visible change to error messages. The old
  form computed `A + N` for a range the check had just refused, which is signed
  overflow when the address is near the limit; the operand extent comparison had
  the same defect and was not only a message. Found by
  UndefinedBehaviorSanitizer over the corpus, recorded as D-0021.
- **`npu-objdump` prints an instruction whose mandatory operand is missing**,
  as `<missing operand N>`, where it used to print a blank line and drop the
  opcode with it. That is the tool failing at its only job on exactly the file
  it exists for. Recorded as D-0023.
- **The disassembler no longer overflows on an unvalidated shape.** Deciding
  whether to print an operand's strides walked the contiguous layout its shape
  implies, multiplying extents without a guard, on the one path in the project
  that runs before validation. Found by `nbin_decode_fuzzer`, minimized, and
  committed as a corpus seed. Recorded as D-0022.
- **Four CI activations**, per the table in Section 19.0: the
  `NPUEncodingTests` step, the ISA staleness step, the `sanitizers` job, which
  becomes a real clang build with `-fsanitize=address,undefined` plus a
  budgeted minute of the coverage guided target, and `nightly.yml`'s fuzz job,
  which runs for thirty minutes from the committed corpus and the exported
  seeds.
- **`scripts/check-isa-staleness.sh` compares against `HEAD` rather than the
  index.** A hand edit to the committed manual passed the gate, because
  regeneration overwrote it before the diff ran. Found while rehearsing the
  activation proof.

### Phase P5: scratchpad allocation

- **`-npu-allocate-scratchpad` exists.** Every `memref.alloc` in
  `#npu.scratchpad` is replaced by a `memref.view` at a constant byte offset
  over one flat `memref<Nxi8, #npu.scratchpad>`, which is Section 8's rule that
  an offset is an SSA operand and not a discardable attribute. This is a user
  visible change in the shape of the IR the pipeline produces: after this pass
  there are no typed scratchpad allocations left, and two buffers that are never
  live together share bytes.
- **Liveness follows views.** A use through a `memref.reinterpret_cast`,
  `memref.view`, `memref.subview` or `memref.cast` is a use of the buffer
  underneath, so the rank 1 scale buffer of ADR 0005 stays live for as long as
  the multiply reads it.
- **Both offset assignment strategies are selectable**, through
  `strategy=pack`, the greedy by size algorithm TFLite Micro's arena planner
  ships, and `strategy=interval`, the named baseline that places in definition
  order. They produce different placements on the same program: the
  fragmentation case in `test/Dialect/NPUISA/scratchpad-alloc.mlir` comes out at
  768 bytes under one and 1024 under the other, for a peak of 768.
- **Both spill heuristics are selectable**, through
  `spill-heuristic=longest-range` and `spill-heuristic=cost`. The default is
  `longest-range` and it is **provisional**: Section 13.1 requires the default to
  be chosen with ablation data, which lands at P13.
- **Spilling emits a `dma_store` after the definition and a `dma_load` before
  each later use**, which is the second of the three permitted DMA producers of
  Section 8. The count is recorded on the function so the sum over the three is
  checkable.
- **The allocator allocates DRAM, for spill slots only.** A spilled value lives
  in a `memref.alloc` in `#npu.dram` marked `npuisa.spill_slot`. This amends
  P4's statement that nothing below the tensor level allocates DRAM;
  `docs/ARCHITECTURE.md` records the amendment and the obligation it places on
  the encoder at P6.
- **Six new function attributes**, which the encoder and the simulator read:
  `npuisa.scratchpad_budget`, `npuisa.scratchpad_bytes`,
  `npuisa.scratchpad_peak_bytes`, `npuisa.fragmentation_ratio`,
  `npuisa.spill_count` and `npuisa.spill_dma_count`. The default budget is
  1048576 bytes when a function carries none.
- **New diagnostics.** A multi block function, a budget too small even after
  everything spillable has been spilled, an unknown `strategy` or
  `spill-heuristic` value, an alignment that is not a positive power of two, an
  allocation whose size cannot be computed, and a malformed
  `npuisa.scratchpad_budget` attribute are each refused by name. Every bad
  option is reported rather than only the first.
- **A memref's byte range is now measured from its strides.** This changes what
  `mlir::npuisa::overlaps` answers in two cases: a stride 0 broadcast view spans
  the C floats it addresses rather than the shape it is cast to, and a
  `memref.subview` spans the bytes it reaches across rather than the elements it
  holds. The second was unsound in the unsafe direction and is defect D-0018;
  the first is the question P4's handoff left open. No pass emits a subview yet,
  so nothing observable moves today.
- **An asymmetric `pads` array is accepted by the `npuisa` windowed verifier**,
  where it was rejected before. `npuisa.conv2d`, `npuisa.pool_max` and
  `npuisa.pool_avg` reordered their pads before computing the output extent, so
  every window with `padTop != padBottom` or `padLeft != padRight` was refused
  with a wrong implied extent. This is a user visible change: `dilated_stack`
  compiles for the first time, and it is the one model in the suite with
  asymmetric padding. Defect D-0019. No symmetric case moves, because under a
  symmetric pad the two orders agree, which is why it survived from P2.
- **`NPUAllocatorTests` exists** and its CI step is switched on, per the
  activation table. It carries Section 17.2's property test at 1000 randomized
  interval sets and a fixed seed.
- **`experiments/` exists**, with the compile time benchmark of Section 13.1 at
  four sizes and the per model fragmentation ratio report.

### Phase P4: lowering to `npuisa`

- **`-npu-lower-to-npuisa` exists.** It converts the `npu` tensor dialect to
  `npuisa` instructions on `memref`s in the two memory spaces of Section 8, and
  it is registered in and runnable from `npu-opt`. A function argument becomes a
  `#npu.dram` buffer with one `npuisa.dma_load` into the scratchpad if the body
  reads it, an `npu.constant` becomes an `npuisa.const` in DRAM with one load, a
  `tensor.empty` destination becomes a `memref.alloc` in the scratchpad, and a
  returned value becomes one `npuisa.dma_store`. Immediately after the pass, DMA
  appears only at those boundaries.
- **A lowered function returns nothing.** Its results become trailing
  `#npu.dram` arguments, appended after the inputs, and `func.return` carries no
  operands. This is a user visible change in the shape of the IR the pipeline
  produces: the encoder's input and output regions are read out of the argument
  list.
- **An unfolded batch norm compiles rather than failing.** It decomposes into a
  multiply and an add over per channel constants computed at rewrite time, with
  the evaluation order documented in `docs/PASSES.md` because it is observable.
  A parameter that is not an `npu.constant`, and a variance plus epsilon that is
  not positive, are refused with a diagnostic naming the operation.
- **A rank 1 right hand operand on `npu.add` or `npu.mul` lowers to a stride 0
  view**, which is the obligation `docs/adr/0005-channel-broadcast-on-add-and-mul.md`
  placed on this phase. No opcode was added: the view is a
  `memref.reinterpret_cast` at the destination's extents with strides
  `[0, 1, 0, 0]`, and it adds no transfer.
- **An `npu.fused_op` region is flattened** into its parent, so a fused
  convolution and its activation have no DMA between them.
- **A layout encoding becomes the memref's strided layout map.** An NHWC tensor
  lowers to a buffer with NCHW extents and the strides that permutation implies;
  an NCHW tensor gets no layout map.
- **New diagnostics.** An `scf` operation, a function with more than one block, a
  function declaration, a dynamic extent, an unsupported element type, a
  non constant batch norm parameter, a layout encoded constant and a layout
  changing transpose are each refused by name rather than as a generic
  legalization failure.
- **A dynamic extent is now refused by the `npu` dialect's type constraints**
  rather than reaching a verifier that aborted on it. `NPU_FloatTensor`,
  `NPU_QuantTensor` and `NPU_AnyTensor` are `StaticShapeTensorOf` instead of
  `RankedTensorOf`, which is what `NPUTypes.td` has claimed since P1. This
  narrows what the dialect accepts: `tensor<?x4xf32>` no longer parses on any
  `npu` operation, where before it parsed and then aborted the tool inside
  `npu.reshape`. Defect D-0015. `docs/DIALECT_REFERENCE.md` changes 46 operand
  rows from "ranked tensor of" to "statically shaped tensor of".
- **`docs/PASSES.md` exists**, per ground rule 12, with before and after IR for
  every pass that has landed. No ablation delta is quoted yet and each entry says
  so rather than leaving the field blank; the harness lands at P10.
- **`test/Dialect/NPUISA/dma-boundaries.mlir` exists**, deferred from P2 to the
  phase that has a lowering to assert against.

### Phase P3: the ONNX frontend and the model suite

- **`onnxscript` is a dependency now.** torch's dynamo exporter imports it at
  export time and nothing else in the environment pulled it in, so the model
  generator could not have run without it. `pyproject.toml` pins
  `onnxscript==0.7.1` and `requirements-lock.txt` carries it and the
  `onnx-ir==1.0.0` it resolved to.
- **The ONNX frontend exists.** `python/npu_frontend` imports an ONNX model at
  opset 23 to `npu` dialect IR on tensors, over sixteen converters: `Add`,
  `AveragePool`, `BatchNormalization`, `Clip`, `Concat`, `Conv`, `Flatten`,
  `Gemm`, `GlobalAveragePool`, `Identity`, `MatMul`, `MaxPool`, `Mul`, `Relu`,
  `Reshape` and `Transpose`. Anything else is refused by name, and
  `QuantizeLinear`, `DequantizeLinear` and `Pad` are refused with a reason
  rather than as merely unknown.
- **Nothing leaves the frontend unverified.** `import_model` returns the text
  `./build/bin/npu-opt` printed, so every module goes through the real parser,
  the real verifiers and the real printer, and any `npu` operation carrying a
  discardable attribute is rejected. `npu-opt` is a runtime dependency of the
  package rather than a test one; when it cannot be found the importer raises
  and names the three places it looked.
- **Every compute operation gets a `tensor.empty` destination**, materialised
  immediately before it, and every operation carries a `NameLoc` with its ONNX
  node name which the returned text prints.
- **`docs/ONNX_FRONTEND.md`** is the frontend's contract: the converter table,
  the broadcasting policy and its channel carve out, the `Clip` policy, the
  `AveragePool` and `Reshape` rules, and a how to section.
- **The seeded model suite exists**, seven structurally distinct models from one
  fixed seed: `lenet`, `depthwise_separable`, `resnet_block`,
  `inception_block`, `conv_bn_relu_stack`, `dilated_stack` and `lenet_batched`.
  Five are exported from PyTorch through the dynamo exporter at opset 23; the
  conv plus batch norm stack and the dilated stack are built with the ONNX
  construction API, for the two reasons Section 15 gives. `GENERATOR_VERSION` is
  `1.0.0`. No `.onnx` file is committed; they are regenerated from the seed.
- **`mypy` and `pytest` are on in CI.** `mypy` runs in the lint job over
  `python/npu_frontend` and `scripts`, with `numpy` installed beside it because
  it ships the type information the frontend is checked against. `pytest` runs
  in `build-and-test`, after the build because it needs a built `npu-opt`, with
  the Python dependencies installed from `requirements-lock.txt` and an
  `actions/cache` on the pip cache keyed on that file's hash. An exit code of 5
  is turned into a failure with a message: an empty collection is never read as
  a pass.
- **The depthwise block's global pooling exports as `AveragePool` with a full
  extent kernel, not as `GlobalAveragePool`.** The dynamo exporter lowers every
  spelling of adaptive average pooling in torch 2.13, including
  `x.mean(dim=(2, 3))`, to a `ReduceMean` node, which is not in this project's
  operator set. The two compute the same thing and import to the same
  `npu.avg_pool2d`. `GlobalAveragePool` gets its suite model in the conv plus
  batch norm stack instead.
- **`npu.add` and `npu.mul` accept a rank 1 channel broadcast on the rhs.** IR
  that `npu-opt` previously rejected now verifies: an addend or a scale of rank
  1, whose length is the result's channel extent read through its layout,
  against a rank 4 result. The lhs is still always the result shape and only the
  rhs may be rank 1, so a channel broadcast has exactly one spelling. Nothing
  that verified before is rejected now and no numerics move. This is Section
  11's carve out made representable: without it a per channel `Mul` has nowhere
  to go and `-npu-fuse-bias` has nothing to fuse. Reasoning in
  `docs/adr/0005-channel-broadcast-on-add-and-mul.md`, and D-0012.

### Phase P2: the `npuisa` dialect and the memory model

- **The `npuisa` dialect exists.** `npu-opt` now parses, verifies and prints the
  instruction level operations on memrefs in two memory spaces: `const`,
  `dma_load`, `dma_store`, `dma_load_async`, `dma_store_async`, `await`,
  `matmul`, `conv2d`, `add`, `mul`, `relu`, `pool_max`, `pool_avg`, `reshape`,
  `transpose` and `concat`. `NOP` and `HALT` are properties of the encoding
  rather than of the instruction stream and are not operations here; `QUANT` and
  `DEQUANT` arrive with their integer kernels at P14.
- **Every compute instruction is destination passing on memrefs** and has no
  results, with `ins` read and one trailing `outs` written, implementing
  `DestinationStyleOpInterface` and `MemoryEffectOpInterface`. The effects are
  declared per operand, so a consumer can ask which buffer is written rather than
  only whether memory is touched.
- **`!npuisa.token` and the asynchronous transfers.** A token is a scheduling
  handle with exactly one use, which must be an `npuisa.await` in the same block
  and after its producer. No operation between an asynchronous transfer and its
  await may access memory overlapping the destination, decided on declared memory
  effects plus byte range arithmetic over `memref.view` and `memref.subview`
  offsets, never on SSA identity. A non static offset is refused with a
  diagnostic rather than assumed disjoint.
- **An asynchronous transfer whose await is the very next operation canonicalizes
  to the synchronous form.** This is a new observable rewrite: IR that entered
  `-canonicalize` as `dma_load_async` plus `await` leaves it as `dma_load`.
- **A memref with no memory space is now rejected with a diagnostic** where it
  previously crashed `npu-opt` with no output at all (D-0008).
- **Two asynchronous transfers in flight at once now verify** where they were
  previously rejected (D-0009). This is the shape double buffering produces, so
  the change is what makes the asynchronous form usable at all.
- **`NPUInterfaceTests` is built and is on in CI**, covering the two interfaces
  and the overlap arithmetic. The unit test binaries now build against either an
  LLVM build tree's bundled gtest or a system GoogleTest package, so they build
  in CI as well as locally.
- **`scripts/coverage.sh`** measures C++ line and branch coverage in a separate
  build directory, writes a gcovr JSON summary, and exits nonzero below a
  threshold passed as its first argument, defaulting to 0.
- **The CI coverage job is on**, at a threshold of 0, and uploads the JSON and
  HTML summaries as an artifact. Real thresholds arrive at P8.
- **The LLVM image gains googletest, the MLIR Python bindings, and gcovr.** The
  bindings install to `/opt/llvm/python_packages/mlir_core`, which is on
  `PYTHONPATH` in the image. This requires republishing the image.
- **`docs/ARCHITECTURE.md`** records the memory model design and is binding on
  later phases.

### Phase P1: the `npu` dialect

- **The `npu` dialect exists.** `npu-opt` now parses, verifies and prints
  fourteen operations on tensors: `constant`, `conv2d`, `matmul`, `add`, `mul`,
  `relu`, `max_pool2d`, `avg_pool2d`, `reshape`, `transpose`, `concat`,
  `batch_norm`, `fused_op` and `yield`. `quantize` and `dequantize` are
  deliberately absent until the phase that brings their converters, kernels and
  models with them.
- **Two memory space attributes and one layout attribute.** `#npu.scratchpad`
  and `#npu.dram` are usable as `memref` memory spaces and print exactly as
  written. `#npu.layout<nchw>` and `#npu.layout<nhwc>` are the encoding of a
  rank 4 tensor, and an absent encoding means NCHW.
- **The compute operations are destination passing from the first commit.**
  `conv2d`, `matmul`, `add`, `mul`, `relu`, both pools, `transpose`, `concat`
  and `batch_norm` each take a destination tensor as their last operand and
  implement `DestinationStyleOpInterface`. Two rules are verified on every one
  of them: the destination type equals the result type exactly including any
  layout encoding, and `ins` and `outs` partition the operands exactly once.
- **Arithmetic shape verification**, resolved against the opset 19 pooling
  specification including the `ceil_mode = 1` rule that drops a window starting
  in the right padded region. One helper computes the output extent for all
  four windowed operations and is shared between `inferReturnTypes` and the
  verifiers, so the two paths cannot disagree.
- **`InferTypeOpInterface`** on `constant`, `conv2d`, `matmul` and both pools.
- **`TilingInterface` is implemented** on the ten compute operations, as
  external models registered by `registerNPUTilingInterfaceExternalModels` and
  promised by the dialect with `declarePromisedInterface`. No pass consumes it
  yet, deliberately: an interface bug and a policy bug are told apart by not
  writing them in the same session.
- **`docs/DIALECT_REFERENCE.md` is generated and committed**, by the new
  `npu-dialect-doc` build target. CI regenerates it and diffs, so the reference
  cannot drift from the dialect it documents.
- **`scripts/check-reachability.py`** enforces law 2 over the operation list,
  reading each operation's classification out of its ODS description rather
  than out of a table the script keeps. `--skip-models` runs the subset that
  needs no built model, and both modes report which layers they actually
  checked rather than reporting a bare pass.
- **Two CI steps switch on** per the activation table: the
  `check-reachability.py --skip-models` lint step and the
  `DIALECT_REFERENCE.md` staleness step.

### Headline change: the published instruction counts were wrong and are corrected

**The LeNet instruction counts in the README, the report, and the plots change
from 91 / 82 / 70 to 28 / 25 / 21 at `-O0` / `-O1` / `-O2`.** The tight budget
cells change from 91 / 94 / 86 to 28 / 31 / 29. Nothing about the compiler
changed; the old numbers were never the instruction count.

`run_benchmarks.py` computed `instruction_count` as
`sum(count_ops(ir, "npuisa").values())`, a regex over the final IR dump. That
regex matches inside type strings, so every `!npuisa.buffer<...>` was counted as
an occurrence of an op named `npuisa.buffer`, and it counts `npuisa.const`,
which the encoder emits as DRAM data and never as an instruction. The simulator
has reported the true count in `stats.instructions` all along and the harness
ignored it.

The repository committed both answers side by side: `experiments/results/*.json`
said 91 / 82 / 70 while `test/baseline/baseline.json` recorded 28 / 25 / 21 for
the same six cells, and the README's own disassembly excerpt said "21
instructions" three screens below a table claiming 70. All six cells now agree
with the recorded baseline exactly.

`count_ops` and `npuisa_op_counts` are kept: the per op histogram is real data
and is useful as a histogram. Only the scalar was wrong. A missing
`instructions` field now raises rather than falling back to the regex.

### Phase U3 summary: the user visible surface

Everything below is detailed in its own entry; this is what changed for someone
running the tools rather than reading the source.

- `Program::decode()` now means decode **and** validate. A `.nbin` that decodes
  but violates an invariant is refused, naming the rule and the offending
  construct, instead of being handed to the simulator. `npu-objdump` keeps the
  old permissive path through `decodeUnvalidated()` and warns.
- `npu-sim` takes one `--input` per declared input region, refuses a count that
  does not match the program, refuses an input file whose float count does not
  match its region, and writes every output rather than only the first.
- `npu-translate` refuses a multi function module instead of encoding the first
  function and dropping the rest, and refuses an op it cannot encode instead of
  printing an error, writing the `.nbin`, and exiting 0.
- `AllocateScratchpad` refuses a multi block function instead of silently
  allocating for the first block.
- The simulator sizes its scratchpad from the declared budget only, so a program
  writing outside it is refused rather than accommodated, and it refuses an out
  of bounds access gracefully in every build mode rather than aborting under
  asserts.
- `docs/ISA_MANUAL.md` documents the real format, the byte order, every
  validation rule by check name, and the version policy.

### Added

- Phase U4: `test/Python/test_end_to_end.py` is now a parametrized matrix of
  every model times three optimization levels times both scratchpad budgets
  times five input classes (`normal`, `zeros`, `large_pos`, `large_neg`,
  `relu_knee`), thirty cells, replacing two tests that ran one hardcoded pass
  list matching no `-O` level and validated against a single standard normal
  draw. Compilation goes through `compile_model(opt_level=...)`, so the tests
  exercise the pipelines that ship.

  Both bounds are asserted separately rather than through
  `np.testing.assert_allclose`, whose combined `atol + rtol * |b|` criterion lets
  an absolute allowance absorb a relative failure. The absolute bound is scale
  aware, expressed as float32 ulps at the magnitude of the output with `ATOL` as
  a floor: `large_pos` and `large_neg` produce outputs two orders of magnitude
  larger than `normal`, where a fixed `1e-6` is half an ulp and unsatisfiable by
  any correct implementation. Nothing that passed before is loosened, since the
  floor still dominates at the `normal` scale. Worst observed across the matrix:
  absolute 1.526e-5 (8 ulps at that scale), relative 4.848e-6 against a 1e-5
  bound.

  Cells outside the fast subset carry a `slow` marker and `pyproject.toml` sets
  `addopts = "-m 'not slow'"`, so the default run is one cell per level in about
  a second while CI runs the whole matrix.
- Phase U4: every result records `max_rel_error_vs_onnxruntime` alongside the
  absolute error. The absolute error alone cannot tell a small error on a small
  output from a small error on a large one.
- Phase U4: leave one out ablations. For every distinct pass in `-O2`, the
  harness compiles the model with that pass removed, encodes, simulates, and
  checks against onnxruntime exactly as a normal cell does, recording the result
  as `lenet_O2_ablate_<pass>_<budget>.json` with a `baseline_cell` naming the
  full `-O2` result it is a delta against, absolute values, and
  `delta_instruction_count`, `delta_simulated_cycles`, `delta_dram_bytes_total`,
  and `delta_compile_ms`. Run at both budgets, and generated into
  `report/generated/ablation_table.tex` and `docs/images/ablations.png`.

  Two results worth naming. At the 1 MB budget only `-npu-fuse-ops` buys
  anything (+4 instructions and +298 simulated cycles when removed); removing
  `-canonicalize` or `-symbol-dce` produces a byte identical program, because
  `-npu-fuse-ops` drives its patterns with `applyPatternsGreedily`, whose fixed
  point loop already folds and erases dead ops. Canonicalization is still
  responsible for the whole DRAM halving at `-O1`, where it is the only pass.

  And at the 140 KB budget `-npu-fuse-ops` is **counterproductive**: removing it
  saves 96 simulated cycles and 6.1 KB of DRAM traffic, because fusing an
  activation into its producer extends that value's live range and under a
  budget that already spills, a longer live range costs a spill and a reload. A
  table reporting only the generous budget would have missed it.

  An ablation whose numerics move beyond the end to end tolerance raises rather
  than being recorded, since that would mean the pass is load bearing for
  correctness rather than performance.
- Phase U4: every benchmark result carries a `passes` array, one entry per pass
  in that cell's pipeline, in order, recording the pass name, its zero based
  position, the op histogram before and after it, both totals, and its wall
  clock in milliseconds. The v2 specification called per pass measurement "the
  evaluation's backbone" and the harness recorded one total `compile_ms` and one
  post lowering histogram, so the report could say what `-O2` buys over `-O0`
  but not what canonicalization buys, or fusion, or symbol DCE.

  Op counts come from `npu-opt`'s own `print-op-stats` pass in JSON form, not
  from a regex over the printed IR. Wall clock comes from `--mlir-timing
  --mlir-output-format=json`, recorded in a `pass_timing_source` field so a
  reader can tell it was measured. A pass in the pipeline with no timing raises
  rather than recording zero, and a `print-op-stats` format shift raises rather
  than returning an empty histogram, which would record every pass as having
  changed nothing.

  The pipeline is read from `_passes_for_level` at run time, so a pass added to
  a level is instrumented without editing the harness, and `-O0` correctly
  records only the two lowering passes.
- Phase U4: the result manifest records `cpu_model` and a `wall_clock_note`.
  Per pass wall clock and `compile_ms` are real measurements rather than
  simulated estimates, so they mean nothing without the machine attached and
  must not be compared across machines.
- Phase U3: `npu-sim` accepts `--input` once per declared input region, in
  declaration order, and checks each file's float count against that region's
  shape. It used to keep a single input path, so a two input program ran with
  its second input left as zeros and said nothing, which is a confident wrong
  answer. A count that does not match the program is now refused with both
  numbers in the message (**behaviour change, deliberate**: a program with
  declared inputs run with no `--input` used to simulate them as zeros). The
  usage string and the Tools section of `docs/ISA_MANUAL.md` describe it, and
  the manual now documents `npu-sim` and the numbered multi output files at all.
- Phase U3: `Program::validate()`, a structured check of every invariant the
  simulator relies on, and `Program::decode()` now means decode plus validate.
  Before this, `decode()` checked the magic, capped a few vector lengths, and
  stopped; everything downstream trusted the result, so the simulator did raw
  pointer arithmetic on unchecked addresses, `Conv2D` indexed `operandAddrs[1]`
  whether or not it existed, and an out of range opcode fell through a `switch`
  as undefined behaviour. A `ValidationError` names the failing rule, the
  instruction index, and the offending construct.
- Phase U3: `Program::decodeUnvalidated()`, for `npu-objdump` alone. A
  disassembler has to be able to dump a suspect file, so it deliberately keeps
  the old permissive path and prefixes the dump with a warning.
- Phase U3: an always on bounds checked scratchpad accessor in the simulator,
  input size checking and multi output writing in `npu-sim`, a multi function
  diagnostic in `npu-translate`, and a multi block diagnostic in
  `AllocateScratchpad`.
- Phase U3: `unittests/Encoding/ValidationTest.cpp` (one test per validation
  rule, each asserting which rule caught it, not merely that something did),
  `PropertyTest.cpp` (a 1000 iteration encode and decode round trip), and
  `FuzzTest.cpp` (a 322 case corpus of malformed inputs, asserting that every
  one is refused or survived rather than crashing).
- Phase U2: CI that builds the compiler and runs every suite. `ci.yml` gains
  `build-and-test` (configure, build, lit, both GoogleTest binaries, pytest, the
  reachability check with its model layer, and the regression baseline),
  `sanitizers` (ASan and UBSan), and `coverage` (which fails below 85 percent
  line coverage). The `lint` job gains black, mypy, and the reachability check.
  Before this, CI ran dash-lint and ruff and nothing else, while the README
  carried a badge that reads as "the test suite passes on every push".
- Phase U2: `.github/workflows/report.yml` builds both PDFs and uploads them as
  artifacts, with a forced rebuild so a checkout's uniform timestamps cannot
  make it succeed having built nothing.
- Phase U2: `.github/workflows/llvm-image.yml` builds the pinned LLVM and MLIR
  base image and publishes it to GHCR. Manual only, and only when the tag
  changes.
- Phase U2: `scripts/check-reachability.py` enforces that every op in the `npu`
  dialect is importable, lowerable, encodable, simulatable, and exercised by a
  benchmark model, or carries a dated exemption in `docs/DESIGN_DECISIONS.md`.
  Its first run found six unreachable ops, three more than the audit had: `add`
  and `mul` have no ONNX converter at all, and `avg_pool2d` is wired end to end
  but exercised by no model.
- Phase U2: mypy over `python/npu_frontend`, configured in `pyproject.toml` and
  wired into pre-commit and CI. The package is now fully annotated, and the
  contract between the importer and its per op converters is expressed as an
  `ImportContext` Protocol instead of a comment.

- Phase U0: `scripts/regression-baseline.sh`, the safety net that gates every
  later upgrade phase. It builds the project, runs lit, both GoogleTest binaries,
  pytest, and dash-lint, then compiles and simulates LeNet at every combination
  of optimization level and scratchpad budget. Everything it measures is written
  to `test/baseline/baseline.json`, and the simulated output tensors are frozen
  as `.npy` golden files in `test/baseline/golden/`. The `--check` form
  re-measures and exits nonzero on drift, naming what moved and by how much.
  Also available as `ninja baseline-check`.
- `docs/BREAKING_CHANGES.md`, where any deliberate regression against that
  baseline has to be written down before the commit that causes it.

- Phase U1: `experiments/results/*.json` are tracked in git. They were excluded
  by a `.gitignore` line, so a fresh clone had no results and `results_to_tex.py`
  had nothing to read, even though every number in the README and both reports
  comes from them.
- Phase U1: `run_benchmarks.py --allow-stale`, for deliberately reusing results
  whose manifest no longer matches the tree.
- Phase U1: benchmark manifests now record the model generator seed and a
  `GENERATOR_VERSION`. The exported `.onnx` files stay untracked because they are
  regenerated from the seed, which is only reproducible if the seed travels with
  the result.

### Changed

- The six benchmark results are regenerated on the clean post U3 tree, so
  `experiments/results/*.json` traces to a commit that exists and matches HEAD.
  No measured number moved: `instruction_count`, `simulated_cycles`, the DRAM
  counters, and `max_abs_error_vs_onnxruntime` are identical across all six
  cells, and only `manifest.git_sha`, `manifest.timestamp`, and the wall clock
  `compile_ms` differ. That is the expected outcome, since U3 was validation and
  diagnostics and added no optimization.
- `test_no_result_traces_to_a_missing_commit` now asserts that every recorded
  `git_sha` resolves with `git cat-file -e`. The staleness guard compares the
  recorded sha against HEAD but never asked whether it was real, which is how
  results generated at `8095dbec`, a commit that has never existed in this
  repository, passed every check for a month.
- Phase U3 (**behaviour change, deliberate**): the simulator sizes its
  scratchpad strictly from the declared `scratchpadBytes`. It used to grow the
  scratchpad to cover every `resultAddr` it found in the instruction stream,
  which swallowed the U3 hardening whole: an out of range result address was
  quietly accommodated rather than refused, so the new result bounds check could
  only ever fire on a negative or misaligned address. The growing arithmetic
  also ran before any validation, computing `resultAddr + elements * 4` on
  hostile input at the exact entry point the check exists to defend. A program
  that writes outside its declared budget is now refused. Nothing in the
  compiler regressed: `-npu-allocate-scratchpad` records its high water mark in
  `npuisa.scratchpad_bytes` and the encoder emits that as `scratchpadBytes`, so
  every compiled program declares exactly what it uses. Only hand built
  `Program` values that declared no scratchpad at all relied on the expansion.
- Phase U3: every hand built `Program` in `unittests/Simulator/SimulatorTest.cpp`
  now sets `scratchpadBytes` explicitly, at the smallest size that covers its
  writes (32, 48, 80, 64, 20, and 32 bytes), with the arithmetic in a comment.
  They set `dramBytes` but never `scratchpadBytes`, so they ran only because the
  simulator grew the scratchpad to fit whatever the instructions referenced. A
  tight explicit size is what makes a future off by one visible.
- Phase U1 (**behaviour change, deliberate**): a batch size other than 1 is now
  rejected instead of silently computing wrong numbers. The simulator's
  convolution kernel hardcodes batch index 0 and its pooling kernel never sees
  the batch dimension, so N greater than 1 returned correct data for the first
  image and scratchpad residue for the rest, with no diagnostic anywhere in the
  pipeline. The refusal is enforced in the ONNX importer and again in the
  `conv2d`, `max_pool2d`, `avg_pool2d`, and `batch_norm` verifiers, and it names
  the offending tensor and its shape. This is a limitation with a tracked plan,
  not a permanent design choice: phase U6 adds real batch loops and removes the
  guard. No supported model changes behaviour, since everything in the suite is
  batch 1.
- Phase U1 (**behaviour change, deliberate**): `run_benchmarks.py` no longer
  reuses a recorded result just because it parses as JSON. A result is
  regenerated unless its cost model constants match and either its manifest sha
  is HEAD or nothing that can move a number has changed since that sha.
- Phase U1 (**tightened assertion**): the end to end tolerance goes from
  `rtol=1e-3, atol=1e-3` to `rtol=1e-5, atol=1e-6`. Observed error is 2.98e-8, so
  the old assertion was five orders of magnitude looser than reality and a four
  order of magnitude accuracy regression would have passed while invalidating the
  README. No current result moves; the assertion simply now means something.
- Phase U1: `op_mapping.py`'s module docstring said all 13 ONNX ops were
  supported and that the unimplemented ones raised a clear "not yet implemented".
  Seven are implemented and the other six were never mentioned in `CONVERTERS` at
  all. Corrected to say which is which.

### Fixed

- Phase U3: the `.nbin` format was documented as "a fixed header followed by
  tagged records, little endian" in `docs/ISA_MANUAL.md`, in the
  `include/NPU/Encoding/Program.h` header comment, and in a
  `docs/DESIGN_DECISIONS.md` heading. Both halves were false. There are no tags:
  every field sits at a position determined by the fields before it, so nothing
  can skip an unrecognised field, which is exactly why the version field exists.
  And the helpers copy the object representation in and out of the stream, so the
  encoding is host byte order, not a fixed little endian; a `.nbin` is not
  portable across byte orders. All three now say what is true, and the code
  comment claiming little endian helpers says so too. No byte swapping was added:
  that is a format change. `docs/ASSESSMENT.md` 13.4 item 7 had found two of the
  three places.
- Phase U3: `Fuzz.DecodeUnvalidatedNeverCrashesEither` accumulated the fields it
  touches into a signed `int64_t`, and the corpus holds a file declaring
  `INT64_MAX` bytes of scratchpad, which `decodeUnvalidated` returns by design.
  Adding to that was undefined behaviour in the test itself, reported by UBSan
  the first time the whole corpus was run under it. The accumulator is unsigned
  now. Constant regions are touched by shape length rather than `byteSize()`,
  which multiplies extents out and is only ever called by the encoder on shapes
  from the MLIR type system, never on decoded input.
- Phase U3: `encodeFunction`'s `.Default` case emitted `cannot encode unexpected
  op`, skipped the op, and returned the program anyway, so `npu-translate`
  printed an error, wrote the `.nbin`, and exited 0. Verified before the fix on
  an unlowered `npu.relu`: exit code 0 and a 150 byte output file. The file was
  the program with that work silently deleted from it, which is worse than no
  file because it looks like a successful compile. It now returns failure, after
  the loop rather than inside it so one run names every op it cannot encode.
  `npu-translate` already checked the result before opening the output stream,
  so it now exits nonzero and leaves no file.
- Phase U3: the decoder's `getCount()` capped element counts at 2^28 and stopped
  there, which bounds the number but not the work. At the cap a single shape
  vector is 2 GiB, and `getVec()` sized that vector from the count before
  reading a byte behind it, so a thirty byte file naming a count near the cap
  was a decompression bomb. Measured on the new probes: 2.0 GiB peak RSS and 43
  seconds to refuse 36 tiny files. `getCount()` now also takes the smallest
  space one element can occupy and refuses a count the remaining bytes cannot
  back, which is the truncation it always was. The same 36 files now cost 6 MB
  and no measurable time. A well formed file always carries those bytes, so
  nothing the format permits is rejected; the 1000 iteration round trip property
  test covers that.
- Phase U3: `Program::validate()` checked operand reads for membership only. Its
  written before read walk records an element count per result address, then
  asked whether the address had been written and never whether enough had been.
  A `DMA_STORE` reading 100 elements from a 4 element buffer passed validation
  and then trapped in the simulator, which contradicted the contract comment on
  `Program.h` saying validate checks every invariant the simulator relies on. An
  over read that stays inside the scratchpad was worse: it validated, ran, and
  silently folded stale memory into the result. A new `operand-extent` rule
  requires the recorded count to cover what the consumer reads, naming the
  instruction, the operand, elements needed, and elements written. `CONV2D` and
  `MATMUL` get the weaker rule of requiring a non zero recorded count, because
  their extents follow from tensor shapes and the walk tracks counts.
- Phase U3: the simulator's trap path called
  `assert(false && "simulator memory access out of bounds")`, so an assert
  enabled build aborted the process on exactly the input the bounds check was
  added to handle, while a release build returned a diagnostic. Graceful refusal
  is now the behaviour in every build mode: the first refusal is recorded in
  `SimResult.error`, `nullptr` is returned, and the caller skips the access. The
  comment above the accessor also claimed a failure "aborts in a debug build and
  clamps to a scratch cell in a release build"; neither half was ever true of
  the code below it, and it now describes what the code does.
- Phase U3: `Validation.RejectsRegionPastTheEndOfDram` named the
  `region-in-range` rule but set a DRAM offset of 8190, which is not 4 byte
  aligned, so `region-offset` claimed the program first and the rule the test
  exists for was never reached. The offset is now 8160, which is aligned and
  still runs the 10 element output past the end of an 8192 byte DRAM. Nothing in
  the decoder changed; the rule was correct and untested.
- Phase U3: `shapeElements()` tested its running product against the 2^40 element
  cap only after multiplying, so the multiply was itself the signed overflow the
  cap exists to prevent (UBSan reported it at `Program.cpp:197`). A shape such as
  `{2^40, 2^24}` wrapped to a small product, passed the cap, and was then
  compared against a region bound as if it were small, so the guard accepted
  exactly the input it was written to refuse. Each extent is now tested against
  the headroom that is left before it is multiplied in. `kLimit` and the
  function's signature are unchanged, so all three callers keep their contract.
- Phase U2: `docker/Dockerfile.llvm` kept the entire LLVM build tree *and* ran
  `ninja install` to place a second copy alongside it, which is tens of
  gigabytes and not realistically pushable to a registry. Rewritten as two
  stages: the builder compiles, and the shipped stage copies only the headers,
  static libraries, CMake package files, tools, and Python bindings that an out
  of tree project consumes, at the same absolute paths, since the build tree's
  CMake files hardcode them. It also self checks at build time so a broken image
  fails there rather than in somebody's CI run.
- Phase U2: `scripts/coverage.sh` deletes stale `.gcda` counters before running.
  The repository shipped a `build-cov` tree from an earlier run, and gcov refuses
  to merge a counter file whose checksum no longer matches its rebuilt object,
  so coverage for those translation units was whatever survived the collision.
- Phase U1: `scripts/coverage.sh` ran `ninja check-npu || true`, so it reported a
  coverage percentage whether or not the lit suite passed, and that percentage is
  what the README badge showed. The `|| true` is gone. The script also configured
  `build-coverage` while a stale `build-cov` tree sat in the repository; both are
  now `build-cov`.

### Notes

- The baseline records the instruction count from the simulator's own
  `stats.instructions`. For LeNet that is 28 / 25 / 21 at `-O0` / `-O1` / `-O2`,
  not the 91 / 82 / 70 in the README's headline table, which came from a regex
  over the IR dump that also counts `npuisa.const` and matches inside type
  strings. The README is not corrected here; that is Phase U4, which changes the
  published numbers deliberately and documents the correction.

## [1.0.0] - 2026-07-15

First release: a complete MLIR compiler backend and simulator for a simulated edge NPU,
taking a trained ONNX model to an executable instruction stream validated end to end against
onnxruntime.

### Added

- Phase 0 scaffold: out of tree CMake project, `npu-opt` driver skeleton, lit test harness
  with a smoke test, repository layout per the specification.
- `scripts/dash-lint.sh` enforcing the no em dash and no en dash rule, wired into
  pre-commit and CI.
- Documentation seed: README, BUILD, and an engineering log started at Phase 0.
- Pinned LLVM/MLIR toolchain at tag `llvmorg-22.1.8`, built once with a memory safe
  configuration for this machine's WSL2 budget.
- Phase 1: the `npu` tensor dialect. Ops constant, relu, add, mul, conv2d, matmul,
  max_pool2d, avg_pool2d, reshape, transpose, concat, and batch_norm, with Pure traits,
  a fused activation enum on conv2d and matmul, an optional bias operand for the fused
  ops, and ODS verifiers for shape and type constraints. Round trip and verifier failure
  lit tests, plus an autogenerated `docs/DIALECT_REFERENCE.md` (target `npu-dialect-doc`).
- Phase 2: constant folding for add, mul, and relu; canonicalization patterns (relu
  idempotence, reshape identity, reshape of reshape); and a dedicated `npu-fold-batchnorm`
  pass that folds batch normalization into a preceding convolution's weights and bias with
  real compile time tensor arithmetic. Canonicalize and fold lit tests.
- Phase 3: the `npu-fuse-ops` pass that folds a trailing `relu` into a producing `conv2d`
  or `matmul` (which already carries its bias operand) by setting the fused activation, so
  the intermediate stays in scratchpad instead of round tripping through DRAM.
- Phase 4: dead code elimination validated. Because every op carries the Pure trait, unused
  ops are removed by the upstream canonicalizer, and unused private functions by symbol-dce,
  so no custom DCE pass is needed. lit tests cover both.
- Phase 5: the ONNX frontend (`python/npu_frontend/`). A seeded LeNet style model generator
  exports to ONNX; the importer runs onnx.checker and shape inference, then builds npu dialect
  IR with the MLIR Python bindings, mapping Conv, Gemm, Relu, MaxPool, AveragePool, Reshape,
  and Flatten and failing loudly on anything else. pytest covers model structure, an imported
  LeNet verified through npu-opt, and the loud failure path. black and ruff configured.
- Phase 6: the npuisa instruction dialect (scratchpad buffer type, DMA, compute, and control
  instructions), the `npu-lower-to-npuisa` dialect conversion lowering (DRAM tensor to
  scratchpad buffer with DMA at the boundaries), and the `npu-allocate-scratchpad` linear scan
  allocator that assigns byte offsets and spills the longest lived buffer to DRAM when the
  working set exceeds the budget. lit covers round trip, lowering, and the fits and spill cases.
- Phase 7: the `.nbin` binary encoding with the InstructionEncoder, the npu-objdump
  disassembler, and a C++ simulator with fp32 kernels (conv2d, matmul, relu, add, mul, pooling,
  reshape, DMA) and an analytical cost model reporting simulated cycles and DRAM bytes. GoogleTest
  covers the format round trip, per instruction semantics, and cost arithmetic; a pytest end to
  end test compiles and simulates a LeNet and matches onnxruntime within tolerance. The tools are
  npu-translate, npu-objdump, and npu-sim. All performance numbers are simulated estimates.
- Phase 8: the `npu-compile` driver. One entry point from ONNX to .nbin with optimization levels
  (-O0 import and verify, -O1 canonicalize and fold, -O2 fuse and DCE) and staged output
  (--emit import, npu, npuisa, or nbin), plus --verbose stage timings. pytest covers the emit
  stages, that the opt levels change the IR, and that a driver produced nbin matches onnxruntime.
- Phase 9: the benchmark harness (`experiments/run_benchmarks.py`) sweeping models, optimization
  levels, and scratchpad budgets, writing one JSON per cell with op counts, simulated cycles, DRAM
  bytes, numerical error, and a manifest (git sha, LLVM tag, tool versions, cost constants). It is
  resumable and writes atomically. The harness caught a spill correctness bug: the encoder did not
  assign DRAM offsets to spill temporaries, so spills clobbered the input; fixed by giving each
  spill store its own DRAM region, with an end to end spilling test added.

- Phase 10: the documentation set. ARCHITECTURE, PASSES (each pass with before and after IR),
  DESIGN_DECISIONS, and CONTRIBUTING join the existing BUILD, ONNX_FRONTEND, ISA_MANUAL, the
  auto generated DIALECT_REFERENCE, the engineering log, and this changelog, indexed from the
  README.
- Phase 11: the two reports. The main report (report/) covers the architecture, dialects, passes,
  frontend, ISA, and an evaluation whose results table and inline numbers are generated from the
  benchmark JSON by results_to_tex.py, so nothing is hand copied. The debug report (report_debug/)
  is a first person postmortem grouped by theme. Both build with tectonic to zero errors.

### Fixed

- Encoder: spill `dma_store` temporaries now get their own DRAM regions instead of defaulting to
  offset 0, so scratchpad spilling preserves numerics (verified against onnxruntime).
- npu-compile: the library entry point no longer writes text stages to stdout as a side effect.
