<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Defect log

Every defect found in this project's own code gets an entry here, including a
defect found by a test that then passes. Entries are checked off with a dated
status marker and are never deleted, because this file is the audit trail and
it is the raw material the debug report is built from. A deleted entry is a
defect the report cannot talk about.

Each entry carries an identifier, the date it was found, how to reproduce it,
what was wrong, and how it was resolved. The reproduction is what makes an
entry worth having a year later.

This file starts at P0, in the v3 rebuild. It has no v1 entries because it did
not exist in v1; the v1 era defects are in `ENGINEERING_LOG.md`, which does go
back that far.

## Open

**D-0049**, the timing gap bound assumes the process had the CPU.
Reproduced under load, explained, and deliberately not fixed here, because
the fix is a change to a gate and a red at a gate is not answered by
widening it. The entry carries the reproduction and the proposed
precondition.

**D-0050**, the binary format cannot express a buffer written in pieces, so a
tiled program cannot be encoded. Escalated rather than fixed: the fix needs a
`Program::kVersion` bump, which P14's gate forbids by name and which the
format's own design claim says should never be needed. An owner level conflict
between three documents rather than a phase's call. **Its first two parts were
fixed later in P13**, the DRAM view chain walk and `resultStrides` at format
version 2; the third, the write model, is what is still open, and D-0052 is
what it costs now that the passes are in a level.

**D-0052 is owner decided and no longer open.** A tiled result assembled in
DRAM could not be read back; the decision is region scoped coverage on the DRAM
side of checks 8 and 9, with no `kVersion` bump, declared in
`docs/BREAKING_CHANGES.md` before the commit that causes it. **D-0050's third
part goes with it**: the write model now expresses a buffer written in pieces
inside a declared region, which is what its own version 2 declaration promised
and did not deliver.

**D-0054 is narrower and its diagnosis is in.** `-npu-double-buffer` still
fires on nothing this compiler emits, so its ablation row is zero for a reason
that is not the one `docs/PASSES.md` gives for the pass. What the entry guessed
was the cause, a hoist walk weaker than the verifier, is measured here and is
not: the pass's output verifies and **the allocator** was the one that believed
an asynchronous transfer is finished at its issue. That half is fixed. Making
the pass fire is still not done, and the reason is now a measurement: a
prefetched weight stays resident across the computation it hides under, and
five of the seven models stop placing at their ADR 0008 tight budgets.

**D-0056 is resolved**, and the answer was in the allocator: it was refusing a
legal spill, because its view rule was wider than its reason. Tiling is in the
suite now and the trade it makes is a table rather than an argument.

**D-0080 is upstream and open.** The Intel NPU compiler (OpenVINO 2026.5.1,
PLUGIN and DRIVER) drops a standalone per tensor FakeQuantize whose input and
output ranges match, and PLUGIN also drops one that feeds an int8
convolution. It is openvinotoolkit/openvino issue #40750, which predates the
finding. No suite member is affected; the entry has the reproducer.

**D-0093 and D-0099 are withdrawn as compiler defects (D-0100).** P7
and P8 logged nine guard failures as the compiler dropping activation
quantizers. The P9 recheck (`experiments/p9/d0093-recheck/`) found every
pair in its blob, inert on the device only at the guard's inputs. The
nine configurations stay excluded from 3.0.0, because the gate is
conservative. Revisiting the compiler type of `efficientnet_b0` and
`mobilenet_v3_small` is post-release work (ADR 0054).
**D-0088** (FakeConvert to FP8 dropped) is upstream and open, with no
issue recorded. **D-0089** (NNCF's `mobilenet_v2`, `mobilenet_v3_small`
and `efficientnet_b0` wrong on the NPU) is upstream and open, reported
as openvinotoolkit/openvino#41576. The P7 audit located it (ADR 0055).
The compiler miscomputes a depthwise convolution whose weight
FakeQuantize has one range per kernel column, which is how NNCF writes
it. The same models are right on the CPU. Corrected on 2026-12-27: with
one range per output channel the compiler does not compute the weight
quantizer either, it drops it (SplitFakeQuant's legacy branch), so the
entry's "f16 error" and "agree" were the quantizer missing. No reported
result went through that branch (`experiments/p7/nncf/d0089-impact.json`).

**D-0102 and D-0103 are upstream and open, worked around, not
reported.** Both are in Intel's build, found while N0 built the NPU
compiler from source: OpenVINO's `ENABLE_QSPECTRE` adds nothing with MSVC,
and the compiler's embedded cost model data and its full PDB link need
more memory than a 31.5 GB laptop has free. Neither touches code
generation; the orchestrator decides whether to report them.

**D-0109 is open, a known limit of the N3 emitter.** At layers other than
the reference, Intel's compiler does not split the input and output DMAs
across the two ports, a choice its cost model makes, and the emitter
always does. The emitter's blobs for those layers are well formed but not
Intel's, and only the reference layer's blob is proposed for the device.
N4's program writer keeps the same rule for the DMAs between a tile and
the network's input or output and splits no other DMA; it does not claim
Intel's split, so D-0109 stays open.

## Resolved

### D-0001 lit exits nonzero on a genuinely empty test suite

- **Found:** 2026-08-19, phase P0.
- **Status:** resolved 2026-08-19.
- **Reproduce:** configure the project with no `.mlir` file anywhere under
  `test/`, then run `ninja -C build check-npu`. llvm-lit prints `error: did not
  discover any tests for provided path(s)` and exits 2, so the build target
  fails.
- **What was wrong:** the build specification's P0 gate expects an empty suite
  to pass, and llvm-lit will not do that. Adding `--allow-empty-runs` does not
  help: `llvm/utils/lit/tests/selecting.py` in the pinned LLVM has a test
  asserting that the flag deliberately does not suppress this particular error.
  The flag covers a suite that discovered tests and then filtered all of them
  out, which is a different condition.
- **Resolution:** the suite carries one real test, `test/Smoke/
  npu-opt-roundtrip.mlir`, which round trips a two operation module through
  `npu-opt` and checks the result with FileCheck. That tests exactly what P0
  delivers, which is the build harness, so the gate is met by something that
  ran rather than by something that was skipped. `--allow-empty-runs` stays set
  because the filtered-to-empty case it does cover will come up once there are
  per directory suites.

### D-0002 the pytest PYTHONPATH wiring was configured in a key nothing reads

- **Found:** 2026-08-19, phase P0.
- **Status:** resolved 2026-08-19.
- **Reproduce:** put `env = ["PYTHONPATH=..."]` under
  `[tool.pytest.ini_options]` in `pyproject.toml` without installing
  `pytest-env`, then run `python -m pytest --collect-only`. pytest prints
  `PytestConfigWarning: Unknown config option: env` and carries on. Nothing
  sets PYTHONPATH.
- **What was wrong:** `env` belongs to the `pytest-env` plugin, which is not in
  this environment. pytest treats an unknown key as a warning rather than an
  error, so the wiring that Section 3.3 of the build specification calls not
  optional would have read as present in review and done nothing at run time.
  This is the exact failure the specification predicts, arriving one layer
  earlier than expected: not a missing path, but a path set somewhere nothing
  looks.
- **Resolution:** `test/Python/conftest.py` sets it instead, which needs no
  plugin. It resolves the path from `MLIR_PYTHON_PACKAGES_DIR` if that is set,
  then from this repository's own CMake cache, then from the default location,
  so pytest and lit agree on the path by construction rather than by two
  hardcoded strings staying in sync. `test/Python/test_bindings_wiring.py`
  imports `mlir.ir` and builds a module, so a future break in the wiring fails
  a test that names the wiring instead of failing whatever test ran first.
  Verified by running pytest with `PYTHONPATH` unset in the environment.

### D-0003 a clean install from the lock file could not resolve torch

- **Found:** 2026-08-19, phase P0.
- **Status:** resolved 2026-08-19.
- **Reproduce:** write `pip freeze` straight into `requirements-lock.txt`, then
  `python3 -m venv /tmp/check && /tmp/check/bin/pip install -r
  requirements-lock.txt`. pip reports `No matching distribution found for
  torch==2.13.0+cpu`.
- **What was wrong:** the installed torch is the CPU build and freezes as
  `2.13.0+cpu`. That local version exists only on the PyTorch CPU index and
  never on PyPI, so a lock file naming it with no index directive cannot be
  installed anywhere, which makes it a lock file that locks nothing.
- **Resolution:** `--extra-index-url https://download.pytorch.org/whl/cpu` is
  written into the lock file above the pins. The tempting alternative, dropping
  the `+cpu` suffix so PyPI resolves it, is worse than the broken state: it
  would silently install the CUDA build, change what reference generation runs
  on, and pull roughly two gigabytes of CUDA wheels onto a machine whose GPU
  this project does not use. Verified by installing into a clean venv and
  importing torch, onnx, onnxruntime and numpy there.

### D-0004 build-and-test failed inside the container because run steps fell back to sh

- **Found:** 2026-08-19, phase P0, by CI itself on the first run with the
  published image (run 32213043383).
- **Status:** resolved 2026-08-19.
- **Reproduce:** run the build-and-test job of ci.yml in the
  npu-mlir-llvm container without a shell default. The first step dies at
  `set: Illegal option -o pipefail` with exit code 2 before any real work.
- **What was wrong:** on a plain runner VM the default shell for run steps is
  bash, and every step in this job was written against bash. Inside a job
  container the runner instead invokes `sh -e {0}`, and sh on this image is
  dash, which does not implement `set -o pipefail`. The scripts were correct
  for the shell they assumed and never ran under it.
- **Resolution:** a job level `defaults.run.shell: bash` on build-and-test.
  bash is present in the image, it just has to be requested by name. The
  failing run is the before evidence and the next push run is the after
  evidence; both URLs are in the engineering log.

### D-0005 check-npu in CI asked for the build tree llvm-lit that an installed LLVM does not have

- **Found:** 2026-08-19, phase P0, by CI on the first run that got past D-0004
  (run 32213209291).
- **Status:** resolved 2026-08-19.
- **Reproduce:** configure this repository against an installed LLVM prefix
  (the /opt/llvm of the CI image) without LLVM_EXTERNAL_LIT and run
  `ninja -C build check-npu`. The lit target invokes
  `build/bin/llvm-lit`, which does not exist: that script is generated in an
  LLVM build tree and is not part of `ninja install`.
- **What was wrong:** the local build links against the LLVM build tree at
  `~/llvm-project/build`, which carries `llvm-lit`, so the default lit path
  works there and the omission was invisible. The CI image carries an install
  tree, where the default is wrong and the pip installed `lit` is the intended
  runner.
- **Resolution:** the CI configure step passes
  `-DLLVM_EXTERNAL_LIT="$(command -v lit)"`. The local configure stays as it
  is, because against a build tree the default is correct and pinning the pip
  lit there would add a dependency the local flow does not need.

### D-0006 the CI reachability guard named a path that never existed

- **Found:** 2026-08-19, phase P1, on switching the step on.
- **Status:** resolved 2026-08-19.
- **Reproduce:** check out the P0 tree and read the `check-reachability
  --skip-models` step of `.github/workflows/ci.yml`. Its guard is
  `[ -f include/npu/NPUOps.td ]`. No file has ever lived at that path: Section 6
  of the build specification puts the operation definitions at
  `include/NPU/Dialect/NPU/IR/NPUOps.td`, and the P0 scaffold created
  `include/NPU/` accordingly.
- **What was wrong:** the guard was written at P0 from the specification's prose
  rather than from its repository layout, and the two differ in case and in
  depth. Nothing caught it, because a guard that is never satisfied prints the
  "OFF until P1" line and the job stays green, which is indistinguishable from
  the intended behaviour right up until the phase that was supposed to switch it
  on. The step would have gone on reporting that it was waiting for P1 for the
  rest of the project.

  This is the exact failure mode the activation table exists to prevent, arriving
  through the table's own mechanism. A step that is off says so in the log, and
  this one did, truthfully and forever.
- **Resolution:** the guard now names the real path. It is also no longer a
  silent fallthrough: from P1 the step is on, so an unsatisfied guard exits 1
  with a message saying a file moved, rather than printing an off line for a
  phase that has already passed. The engineering log entry for 2026-08-19 notes
  the general lesson, which is that a guard whose condition can never be true is
  a check that has been deleted rather than deferred, and that the way to catch
  one is to prove it red on the day it activates.

### D-0007 a pooling shape diagnostic printed a rank where it meant an extent

- **Found:** 2026-08-19, phase P1, by reading the output of a verifier probe
  before writing the tests against it.
- **Status:** resolved 2026-08-19.
- **Reproduce:** at commit `a7fdbba`, run `npu-opt` over a `npu.max_pool2d`
  whose result spatial extents are wrong, for example an 8 by 8 input with a
  2 by 2 kernel and stride 2 declaring a 3 by 4 result. The diagnostic reads

      result spatial extents must be 4 by 4, computed from the input 2
      dimensional window arithmetic, but got 3 by 4

  The phrase "the input 2 dimensional window arithmetic" is not a description of
  anything. The 2 is `actual.size()`, the rank of the spatial extent vector,
  printed into a sentence that reads as though it were describing the input.
- **What was wrong:** a stray value in a format string. Nothing computed wrongly
  and no shape was accepted or refused incorrectly; the arithmetic behind the
  message was right, and only the message was wrong.

  It goes in this log anyway, and the reason is the standard this project holds
  diagnostics to. Every failure message names the operation and quotes the
  offending numbers, and a message that quotes a number which is not one of the
  offending numbers is worse than one that quotes none: a reader who tries to
  reconcile "2 dimensional" against the shapes in front of them is being sent to
  look for a problem that is not there.
- **Resolution:** the message now quotes the input extents, the kernel, the
  strides, the dilations, the pads and the ceil mode, which together are every
  input to the computation whose answer it is reporting. The two lit cases in
  `test/Dialect/NPU/invalid.mlir` that assert on this message quote it in full,
  so a future edit that drops a term fails a test rather than degrading quietly.

### D-0008 a null memory space crashed the operand type predicate

- **Found:** 2026-08-19, phase P2, by running the inherited and uncommitted
  `test/Dialect/NPUISA/invalid.mlir` for the first time.
- **Status:** resolved 2026-08-19.
- **Reproduce:** at commit `00cce3b`, write a memref with no memory space into a
  position the dialect constrains to one of the two named spaces:

      func.func @f(%src: memref<4x4xf32, #npu.dram>, %dst: memref<4x4xf32>) {
        npuisa.dma_load %src, %dst
          : memref<4x4xf32, #npu.dram> to memref<4x4xf32>
        return
      }

  `npu-opt` on that file dies with a segmentation fault inside
  `DmaLoadOp::verifyInvariants` and prints no diagnostic at all. Under lit it
  showed up as the whole `invalid.mlir` file failing, because the crash takes the
  process down partway through a `-split-input-file` run and the remaining
  sections never execute.
- **What was wrong:** the memory space predicate in `NPUISATypes.td` was written
  as

      ::llvm::isa<::mlir::npu::ScratchpadAttr>(
          ::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace())

  A memref written without a memory space has a **null** memory space attribute.
  `llvm::isa` on a null `Attribute` is undefined behaviour: it dereferences the
  attribute to reach its type id. In a build with assertions that trips one and
  names the problem. This project's default configuration sets no
  `CMAKE_BUILD_TYPE` and therefore builds without `NDEBUG` handling either way,
  and what happened here was a read through a null pointer.

  The general lesson, which is the reason this is in the log rather than fixed
  silently: `isa` is not a total function on MLIR's attribute and type handles.
  It is total on a *non null* one. Any predicate that reads an optional part of a
  type, and a memory space is optional by construction, has to use
  `isa_and_present`. The whole family of `NPUISA_MemRefInSpace` predicates had
  the same bug, generated once per space and per element type set, so a fix that
  reached only the one case the test happened to exercise would have left the
  others crashing.
- **Resolution:** every predicate now uses `isa_and_present`, which answers false
  for null and lets the ordinary operand type diagnostic report the wrong space.
  Five regression cases in `test/Dialect/NPUISA/invalid.mlir` cover it from both
  spaces and from three operation shapes: `@dma_load_into_the_default_space`,
  `@dma_store_from_the_default_space`, `@relu_in_the_default_space`,
  `@const_in_the_default_space`, and `@dma_load_with_a_dynamic_extent` for the
  static shape half of the same predicate. All five failed with a segmentation
  fault before the fix and produce their expected diagnostic after it.

### D-0009 the overlap scan made two transfers in flight unrepresentable

- **Found:** 2026-08-19, phase P2, by writing the canonicalization test for the
  case where the fold must *not* fire.
- **Status:** resolved 2026-08-19.
- **Reproduce:** at commit `00cce3b`, write the double buffering shape, two
  asynchronous loads to disjoint destinations with both awaits after both
  producers:

      %t1 = npuisa.dma_load_async %src1, %dst1 : ...
      %t2 = npuisa.dma_load_async %src2, %dst2 : ...
      npuisa.await %t1
      npuisa.await %t2

  `npu-opt` rejects it:

      'npuisa.dma_load_async' op the operation npuisa.await lies between this
      asynchronous transfer and its npuisa.await and does not implement
      MemoryEffectOpInterface, so it cannot be shown not to touch the destination
      buffer

  The destinations are two distinct function arguments and provably disjoint. The
  program is correct and the verifier refuses it.
- **What was wrong:** the intervening operation scan of rule 4 treats an
  operation that does not implement `MemoryEffectOpInterface` as a possible
  conflict, which is right in general: an operation that cannot say what it
  touches has not said it touches nothing. But `npuisa.await` declares no memory
  effect *by design*, per Section 8, because what it does is order an effect the
  asynchronous operation already declared. So the conservative branch caught the
  one operation that is guaranteed harmless, and it caught it in exactly the
  configuration asynchronous DMA exists for.

  That last part is what makes this worth a log entry rather than a one line fix.
  The rule was tested only in the shape where a compute instruction sits between
  a transfer and its await. Nothing exercised two transfers outstanding at once,
  and two transfers outstanding at once is not an edge case: it is the double
  buffering of Section 5.1, the whole reason the asynchronous form is in the
  dialect. A verifier can be wrong about its own reason for existing and still
  pass every test somebody thought to write, and the way this one surfaced was a
  test written for a different rule entirely.
- **Resolution:** the scan skips an intervening `npuisa.await` by name, with the
  soundness argument written at the skip: an await touches no memory, and the
  bytes the transfer it waits for implies are already accounted for by that
  transfer's own producer, which the same scan visits and checks. Counting them
  twice would reject correct programs without catching a single incorrect one.

  Both directions are pinned. `@two_transfers_in_flight` in
  `test/Dialect/NPUISA/canonicalize.mlir` is the legal shape and asserts that
  neither transfer folds; `@two_transfers_racing` in
  `test/Dialect/NPUISA/invalid.mlir` is two transfers whose destinations are
  views overlapping by 32 bytes over one flat buffer, and it is still rejected,
  caught through the *other* asynchronous operation's declared write rather than
  through the await. `NPUISAInterfaceTest.TheAwaitDeclaresNoEffectOfItsOwn`
  asserts that the await still declares no effects, so a later change that gives
  it one fails a test rather than silently making the skip unsound.

### D-0010 the bindings image rebuild died at configure for want of python3-dev

- **Found:** 2026-08-19, phase P2, by the llvm-image workflow on the first
  rebuild with MLIR_ENABLE_BINDINGS_PYTHON=ON (run 32222527819).
- **Status:** resolved 2026-08-19.
- **Reproduce:** build docker/Dockerfile.llvm at the P2 revision that turns the
  bindings on. CMake fails inside MLIRDetectPythonEnv at FindPython3, and the
  configure stops before a single source file compiles.
- **What was wrong:** the builder stage installed python3, python3-pip and
  python3-venv but not python3-dev. The bindings compile nanobind modules
  against the interpreter's development headers, and FindPython3's Development
  component refuses an interpreter that has none. The P0 image never noticed
  because the bindings were off, so the interpreter-only install was
  sufficient right up until the flag flipped.
- **Resolution:** python3-dev added to the builder stage's package list. The
  final stage is unchanged: it ships the built bindings, which need only the
  interpreter and numpy at run time, not the headers.

### D-0011 the coverage job flaked red on a gcov negative branch counter

- **Found:** 2026-08-19, phase P2, by the coverage job on a docs only commit
  (run 32290939959), two runs after the same code passed the same job.
- **Status:** resolved 2026-08-19.
- **Reproduce:** not deterministically. gcov's branch counters can go negative
  under counter merging (gcc bug 68080); when one does, the text report says
  "branch 2 taken -1" and gcovr's strict parser raises NegativeHits and exits
  64. The trigger run hit it in the report for NPUISAOps.cpp.
- **What was wrong:** nothing in this repository's code, which is the point of
  recording it: the failing commit touched two markdown files. The defect is in
  the gcov tool, and the coverage script's strictness turned a known upstream
  artifact into a job failure.
- **Resolution:** gcovr is invoked with
  --gcov-ignore-parse-errors=negative_hits.warn_once_per_file, the remedy
  gcovr's own error message names. The warn form keeps the artifact visible in
  the log; the threshold arm and rule 2 of Section 17.7 (no percentage from a
  failing suite) are unaffected.

### D-0012 the dialect's no broadcast rule made Section 11's carve out unrepresentable

- **Found:** 2026-08-19, phase P3, while writing the importer's broadcasting
  helper against Section 11.
- **Status:** resolved 2026-08-19.
- **Reproduce:** on `main` at `316f3b8`, ask `npu-opt` to verify the IR that
  Section 11's carve out and Section 15's ResNet block both describe:

  ```mlir
  func.func @f(%a: tensor<2x8x4x4xf32>, %s: tensor<8xf32>,
               %d: tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32> {
    %0 = npu.mul ins(%a, %s : tensor<2x8x4x4xf32>, tensor<8xf32>)
                 outs(%d : tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32>
    return %0 : tensor<2x8x4x4xf32>
  }
  ```

  It is rejected with `'npu.mul' op does not broadcast, so the rhs shape must
  equal the result shape`.
- **What was wrong:** two layers of the specification disagreed and the
  disagreement sat in the tree for two phases. Section 11 keeps a rank 1 channel
  shaped initializer unexpanded because `-npu-fuse-bias` guards on a channel
  shaped constant addend, and Section 15 puts the same carve out on a per
  channel `Mul` in the ResNet block. P1's `NPUOps.td` instead required both
  operands of `npu.add` and `npu.mul` to have the result shape exactly, and
  recorded that the carve out "is expressed as a bias operand on the consuming
  convolution". That reading fails twice. Folding a `Conv` plus rank 1 `Add`
  into the convolution's bias at import leaves `-npu-fuse-bias` nothing to fuse,
  which is exactly the failure the carve out exists to prevent; and a per
  channel scale has no bias operand anywhere to be folded into, so the rule had
  no answer for `Mul` except expansion, which Section 11 forbids in the same
  paragraph.

  Nothing was silently wrong at runtime, because nothing had run: there was no
  importer to emit the IR and no pass to consume it. What was wrong is that the
  earliest layer had closed off a shape two later layers require, and it would
  have surfaced at P6 as a fusion pass with a zero ablation row rather than as
  an error anybody could act on.
- **Resolution:** `npu.add` and `npu.mul` now accept a rank 1 rhs whose length
  equals the result's channel extent under its layout, against a rank 4 result,
  and refuse everything else. Only the rhs may be rank 1, which preserves P1's
  actual concern that one fact should not have two representations. The
  regression coverage is `@add_channel_broadcast`,
  `@add_channel_broadcast_nhwc` and `@mul_channel_broadcast` in
  `test/Dialect/NPU/ops.mlir`, which the previous verifier rejects and this one
  accepts, plus five negative cases in `test/Dialect/NPU/invalid.mlir` that
  bound the relaxation. Recorded as
  `docs/adr/0005-channel-broadcast-on-add-and-mul.md`.

### D-0013 a failed import left MLIR's insertion point stack unwound, and the process crashed at exit

- **Found:** 2026-08-19, phase P3, by the first full run of the new pytest
  suite.
- **Status:** resolved 2026-08-19.
- **Reproduce:** delete the `self._insertion.close()` line from
  `ModuleBuilder.__exit__` in `python/npu_frontend/builder.py`, then run
  `python -m pytest test/Python/test_onnx_importer.py -q`. The suite reports
  `74 passed` and the process then exits **139**, a segmentation fault, with no
  traceback and nothing naming a test.
- **What was wrong:** `ModuleBuilder` entered MLIR's `InsertionPoint` context in
  `begin_function` and left it in `end_function`, which is the happy path only.
  Every converter that raises, and about a third of this suite's tests exist to
  make one raise, unwound out of the builder without ever reaching
  `end_function`, so the insertion point stayed on MLIR's thread local stack
  pointing into a module that was then freed. Nothing failed at the time. The
  crash came at interpreter shutdown, long after the test that caused it had
  reported a clean expected failure, and the exit code was the only symptom.

  The shape of this is worse than the bug. A test suite that reports every test
  passing and then segfaults is one whose exit code is the only thing that
  disagrees, and a runner that checked only the summary line would have called
  it green.
- **Resolution:** the builder holds two `contextlib.ExitStack`s, an outer one
  for the context and the location and an inner one for the function's insertion
  point. `end_function` closes the inner one on the happy path and `__exit__`
  closes both unconditionally, which works because `ExitStack.close` is
  idempotent. Verified both ways: patched back to the old teardown the suite
  exits 139, and restored it exits 0 on the same 74 tests.

### D-0014 the broadcast carve out matched a rank 1 initializer, which ONNX broadcasts over the width

- **Found:** 2026-08-19, phase P3, while writing the fixtures for the
  broadcasting tests.
- **Status:** resolved 2026-08-19.
- **Reproduce:** put `(channels,)` back into the accepted set in
  `_channel_broadcast_length` in `python/npu_frontend/op_mapping.py`, then run
  `python -m pytest test/Python/test_onnx_importer.py -q -k literally_rank_one`.
  The test fails: an `Add` of a `1 x 4 x 3 x 4` activation and an initializer of
  dims `[4]` imports to `npu.add` with a rank 1 operand, where the operand is a
  per column vector and the rank 1 form means per channel.
- **What was wrong:** Section 11 describes the carve out as "a rank 1
  initializer of length C broadcasting against a rank 4 activation over the
  channel axis", and I implemented the first clause without checking that it
  implies the second. It does not. ONNX broadcasting aligns from the **trailing**
  axis, so an initializer of dims `[C]` against an `N x C x H x W` activation
  broadcasts over the width, not over the channels. The shapes that broadcast
  over the channel axis are `[C, 1, 1]` and `[1, C, 1, 1]`, and `[1, C, 1, 1]`
  is what the exporter actually writes.

  The consequence is a wrong answer that typechecks. On any model where the
  channel count and the width are equal, a per column constant would have been
  imported as a per channel one, and the emitted IR is legal, verifies, and
  computes something the model did not ask for. It would have been invisible
  until an end to end comparison against onnxruntime at P8, and on a model where
  the two extents differ it would have raised a shape error somewhere unrelated
  instead.
- **Resolution:** the accepted set is `{(C, 1, 1), (1, C, 1, 1)}` and a rank 1
  initializer is expanded like any other broadcast.
  `test_a_literally_rank_one_initializer_is_a_width_broadcast_not_a_channel_one`
  is the regression test, and it is deliberately written on a `1 x 4 x 3 x 4`
  activation, where the channel count and the width are both 4, so the two
  readings are distinguishable only by knowing the rule. It fails on the
  previous implementation and passes on this one.

### D-0015 a dynamic extent reached npu.reshape, which aborted instead of diagnosing

- **Found:** 2026-08-20, phase P4, while writing the lowering's refusal cases.
  The test that found it was asking a different question: it wanted an operation
  whose result type the lowering could not assign a memory space to, and a
  reshape of a `tensor<?x4xf32>` was the obvious way to build one.
- **Status:** resolved 2026-08-20.
- **Reproduce:** put `RankedTensorOf` back in place of `StaticShapeTensorOf` in
  `include/NPU/Dialect/NPU/IR/NPUTypes.td`, rebuild, and run

  ```
  npu-opt /dev/stdin <<< 'func.func @f(%x: tensor<?x4xf32>) -> tensor<4x4xf32> {
    %0 = npu.reshape %x : tensor<?x4xf32> to tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }'
  ```

  The tool aborts inside `ReshapeOp::verify` with
  `Assertion 'hasStaticShape() && "cannot get element count of dynamic shaped
  type"' failed`, an LLVM stack trace, and no diagnostic. In a build without
  assertions the same call returns a product over a dynamic extent instead.
- **What was wrong:** `NPUTypes.td` said, in a comment carried since P1, that
  "a dynamic dimension is refused at the type level rather than by a verifier,
  because nothing below this dialect can represent one". The three constraints
  under that comment were written with `RankedTensorOf`, which requires a static
  **rank** and says nothing about the extents. So the comment described a rule
  nothing enforced, and `ReshapeOp::verify` then read the element count of such a
  tensor through `getNumElements()`, which asserts rather than answering.

  The failure mode is the specific one every verifier in this dialect is written
  to avoid. It is not a wrong answer, which a test would catch, and it is not a
  diagnostic, which a reader could act on. It is an abort with a stack trace
  pointing into LLVM, from IR that parsed.

  It was never reachable from the frontend, which refuses a dynamic extent at
  import and has a pytest saying so. It was reachable from any hand written
  `.mlir`, which is most of this project's test surface.
- **Resolution:** the three constraints are `StaticShapeTensorOf` now, which is
  what the comment always claimed and what the `npuisa` side has done since P2,
  where every memref constraint ANDs `HasStaticShapePred` for the same reason.
  The two levels now say the same thing in the same place.

  Three regression cases in `test/Dialect/NPU/invalid.mlir`:
  `relu_with_a_dynamic_extent` proves the constraint fires on an ordinary
  compute operation, and `reshape_from_a_dynamic_extent` and
  `reshape_to_a_dynamic_extent` prove it fires on the operation that aborted,
  from each side of it, since a reshape can take its dynamic extent on either
  the operand or the result. All three abort against the old spelling and are
  refused with `operand #0 must be statically shaped tensor of ...` against this
  one.

  `docs/DIALECT_REFERENCE.md` is regenerated in the same commit, because the
  constraint description is part of it: 46 rows change from "ranked tensor of"
  to "statically shaped tensor of".

### D-0016 the batch norm decomposition left four constants behind, and each became a DRAM transfer

- **Found:** 2026-08-20, phase P4, by reading the lowering's own output on a
  batch norm rather than by a failing test. Nothing was failing: the program was
  correct and every test passed.
- **Status:** resolved 2026-08-20.
- **Reproduce:** delete the loop in `expand()` in
  `lib/Dialect/NPUISA/Transforms/LowerNPUToNPUISA.cpp` that erases an
  `npu.constant` with no uses, rebuild, and run
  `npu-opt test/Dialect/NPUISA/lowering.mlir --npu-lower-to-npuisa`. The
  function `an_unfolded_batch_norm_loads_two_constants_not_four` comes out with
  **seven** `npuisa.dma_load` operations instead of three: the argument, the four
  batch norm parameters, and the two constants the decomposition computed. Its
  `CHECK-COUNT-3` then fails.
- **What was wrong:** the decomposition consumes gamma, beta, mean and variance
  at rewrite time, computing the multiplier and the addend from their values, and
  it left the four `npu.constant` operations in the block with no uses. The
  conversion that follows does not care whether a constant is used: it is an
  illegal operation, so the pattern fires, and out comes an `npuisa.const` in
  DRAM and an `npuisa.dma_load` bringing it on chip.

  Nothing downstream would have removed them either, and that is the part worth
  recording. A transfer has memory effects, by design and for good reasons set
  out in this project's own architecture notes, so it is not dead code that a
  canonicalizer is entitled to delete. The four transfers would have survived to
  the encoder and been executed by the simulator.

  The consequence is not a wrong answer. It is four transfers per unfolded batch
  norm of data no instruction reads, which is DRAM traffic, which moves the byte
  counts and the energy numbers this project publishes. Section 8 is explicit
  that unexplained DRAM traffic is a defect rather than a style question, and it
  names exactly three permitted producers of DMA; this was a fourth, hiding
  inside the first.
- **Resolution:** `expand()` erases every `npu.constant` whose result has no uses
  before the conversion sees it. One pass suffices, because a constant has no
  operands and erasing one therefore cannot make another dead.

  `an_unfolded_batch_norm_loads_two_constants_not_four` in
  `test/Dialect/NPUISA/lowering.mlir` is the regression test. It asserts three
  loads and then `CHECK-NOT: npuisa.dma_load`, so it fails at seven and passes at
  three, and it is named after the claim rather than after the mechanism so that
  a later reader knows what it is defending.

### D-0017 an int64_t pass option printed into a diagnostic as a character

- **Found:** 2026-08-20, phase P5.
- **Status:** resolved 2026-08-20.
- **Reproduce:** on the parent of the fix, run

  ```
  npu-opt test/Dialect/NPUISA/scratchpad-alloc.mlir \
      --npu-allocate-scratchpad=alignment=48
  ```

  The diagnostic reads `the alignment must be a positive power of two, but it
  is 0`. The alignment given was 48. At 63 it reads `?`, at 96 a backtick, at
  100 the letter `d`. Every one of them is the ASCII character whose code is the
  number.
- **What was wrong:** an ODS pass option of C++ type `int64_t` is generated as
  an `llvm::cl::opt<int64_t>`, which converts to its data type through a user
  defined conversion operator. Streaming one straight into an
  `mlir::InFlightDiagnostic` picks the `char` overload of `Diagnostic::operator
  <<` rather than the integer one, and the value is printed as a character.

  Nothing about the allocation was wrong: the check itself read the right
  number and refused the right values. What was wrong was the message, which is
  the whole of what that code path exists to produce. A diagnostic that
  misreports the number it was given is worse than no diagnostic, because
  somebody acts on it: told the alignment is 0 when they passed 48, the obvious
  conclusion is that the option was not read at all, and the next thing they do
  is go looking in the pass manager rather than at their own value.

  It is worth naming the shape of this rather than only the instance. Every
  numeric pass option in this project is one `<<` away from the same bug, and
  nothing about the code looks wrong at the point of use.
- **Resolution:** the option is copied into a plain `const int64_t` before it is
  used or printed, in both `readOptions` and `readBudget`, with a comment saying
  why so that a later reader does not simplify it back. The regression test is
  `test/Dialect/NPUISA/alloc-unknown-option.mlir`, which asserts the exact text
  `but it is 48` under `-verify-diagnostics`. It fails against the character
  form and passes against the fix.
### D-0018 a subview's byte range was measured by the elements it holds, not the bytes it reaches

- **Found:** 2026-08-20, phase P5, while adding the `memref.reinterpret_cast`
  case that P4's handoff left open.
- **Status:** resolved 2026-08-20.
- **Reproduce:** take two `2 by 2` subviews of one `4 by 4` `f32` buffer, the
  first at `[0, 0]` and the second at `[1, 0]`. They share the whole of row 1,
  elements 4 and 5. On the parent of the fix, `mlir::npuisa::overlaps` on the
  two returns `Disjoint`. `unittests/Dialect/NPUISA/InterfaceTest.cpp`, test
  `OverlappingSubviewsAreNotReportedDisjoint`, is that case and it fails there.
- **What was wrong:** `byteSize` computed a memref's size as the product of its
  extents times its element width. For a contiguous buffer that is right. For a
  **subview** it is the number of elements the view holds, which is not the
  number of bytes it reaches across: a sub block of a larger buffer skips the
  remainder of every row, so its first and last elements are further apart than
  its element count suggests. The first subview above holds 4 elements and spans
  6; the analysis said 16 bytes where the truth is 24.

  The direction of the error is what makes it a defect rather than an
  imprecision. A range that is too **small** can be reported disjoint from a
  range it genuinely intersects, and the only consumer of this analysis is the
  rule that decides whether an operation between an asynchronous transfer and
  its `await` races with the destination. An under reported range there permits
  a real race, silently. `Unknown` would have been safe; a confident wrong
  answer is not.

  It had never fired because no pass in this project emits a `memref.subview`
  yet. The tiling pass of Section 13.2 is the one that will, at P13, and it
  would have inherited a memory model that quietly permitted the race it is most
  likely to create.
- **Resolution:** the size is computed from the strides rather than the extents,
  by `byteSpan`: `1 + sum((extent - 1) * stride)` elements when the type carries
  a layout map, and the product of the extents when it does not, which are the
  same number for a contiguous buffer. The same change is what makes a stride 0
  broadcast view span the C floats it addresses rather than the tensor it is
  shaped like, and `docs/ARCHITECTURE.md` records both halves as a marked P5
  extension.

  Three tests in `InterfaceTest.cpp` fail before the change and pass after:
  `AStrideZeroBroadcastSpansTheBufferItIsOver`, `TwoAdjacentBroadcastsAreDisjoint`
  and `OverlappingSubviewsAreNotReportedDisjoint`. Shown red by reverting
  `byteSpan` to the extent product and rerunning, then shown green again.

### D-0019 the npuisa windowed verifier reordered its pads and rejected every asymmetric one

- **Found:** 2026-08-20, phase P5, by running the model suite through the
  allocator to measure the fragmentation ratio Section 13.1 asks for.
- **Status:** resolved 2026-08-20.
- **Reproduce:** compile `dilated_stack`, which is the one model in the suite
  with asymmetric padding:

  ```
  python experiments/allocator_fragmentation.py --models dilated_stack
  ```

  On the parent of the fix the lowering's output does not verify:

  ```
  'npuisa.conv2d' op the destination width extent must be 5, the extent this
  window implies, but the destination is 'memref<1x5x3x6xf32, #npu.scratchpad>'
  ```

  The window is input 11 by 13, kernel 3 by 3, strides 2 by 2, dilations 3 by 2,
  pads `[0, 1, 0, 1]`. The width is `(13 + 1 + 1 - 5) / 2 + 1`, which is 6, and
  the lowering produced 6. The `npuisa` verifier computed 5.
- **What was wrong:** `computeWindowedShape` takes its pads in ONNX order, all
  begins then all ends, and reads `pads[axis]` and `pads[rank + axis]` itself.
  The `npu` verifier one level up passes them straight through, which is right.
  The `npuisa` verifier **reordered them into per axis pairs** before the call,
  `{pads[0], pads[2], pads[1], pads[3]}`, so the helper then read the first
  entry of each pair as a begin and the pair after it as the ends. Height was
  given `(padTop, padBottom)` interpreted as entries 0 and 2 of an ONNX array,
  which they are not.

  The code sat under a comment reading "Getting this reordering wrong is the
  single easiest mistake in the whole file and it is why it is written once here
  instead of at each call site". The comment was correct about the risk and the
  line under it was the mistake, which is worth recording exactly that way: a
  comment asserting that a thing is careful is not evidence that it is.

  It survived from P2 to P5 because **every pad in every test was symmetric**.
  Under a symmetric pad both orders produce the same numbers, so a test suite
  built from `pads = [1, 1, 1, 1]` and `pads = [0, 0, 0, 0]` cannot distinguish
  them. The suite model that carries asymmetric padding is `dilated_stack`, and
  Section 15 put it there precisely because it forces a case nothing else
  reaches; it did that, three phases after it was written, and the case it
  forced was in a verifier rather than in the importer.

  The consequence was a whole model that could not be lowered. It is not a
  numerics defect: the verifier refused, loudly, rather than accepting a wrong
  shape. That is the failure mode the shared helper was designed for, working
  in the direction of safety while still being wrong.
- **Resolution:** the pads are passed straight through, exactly as `NPUOps.cpp`
  does. `conv2d_asymmetric_pads` and `pool_max_asymmetric_pads` in
  `test/Dialect/NPUISA/ops.mlir` are the regression tests: a 4 by 8 input with
  `pads = [0, 1, 2, 0]`, whose correct destination is 4 by 7 and which the
  reordered form demands be 3 by 8. Both fail against the reordering and pass
  against the fix, shown both ways. The pooling case is there because the two
  operations share the verifier body and a fix that missed one would be
  invisible otherwise.

### D-0020 a reshape could lose elements and validate

- **Found:** 2026-08-20, phase P6.
- **Status:** resolved 2026-08-20.
- **Reproduce:** build a `Program` holding a `DMA_LOAD` of a 4 by 4 f32 buffer,
  then a `RESHAPE` reading that buffer and declaring a result shape of `{4}`,
  then a `DMA_STORE` of four elements, with an output region of four elements
  so that nothing downstream is out of range. Call `validate()`. Before the
  fix it returned nothing: sixteen elements went in, four came out, and the
  file was accepted. `Validation.ResultShapeCatchesAReshapeThatLosesElements`
  in `unittests/Encoding/ValidationTest.cpp` is that program.
- **What was wrong:** `docs/ISA_MANUAL.md` and the `shapeRule` field of the
  `RESHAPE` record in `include/NPU/Encoding/NPUISADescription.td` both state
  that a reshape's element counts agree in and out. Nothing enforced it.
  `Program::validate()` dispatched `RESHAPE` to the case that means "nothing
  semantic beyond the generated rules", which is true of `RELU` and was not
  true here.

  It is a documentation defect and a validation defect at the same time, and
  that pairing is what makes it worth an entry: the generated manual said a
  rule existed, so a reader had every reason to believe it did. Section 9.4's
  whole argument is that a description which cannot lie is better than four
  hand maintained places that agree by discipline, and this is the residue of
  that argument. The description carries the rule as prose in a `shapeRule`
  string, prose is not generated into code, and the gap between the two is
  exactly where this sat.

  The consequence was bounded rather than unbounded, which is worth being
  precise about. A short reshape does not read or write out of range: the
  operand extent check bounds what it reads and the result range check bounds
  what it writes. What it does is copy the wrong number of elements and leave
  the rest of the destination holding whatever was there, which is a silent
  wrong answer at P7 rather than a trap.
- **Why the first regression test proved nothing, which is the more useful
  half of this entry.** The case was found while writing the corpus of Section
  17.3, as `reshape that loses elements`, built by changing the opcode and the
  result shape of the base program's relu and nothing else. That case is
  rejected with or without the fix, because leaving the rest of the program
  alone leaves the following `DMA_STORE` reading sixty four bytes out of the
  sixteen the reshape wrote, and `operand-extent` refuses it one instruction
  later. The corpus test passed before the fix and after it.

  A regression test that passes before the fix is not a regression test. The
  one that counts had to be built so that the reshape's element count is the
  **only** rule the program breaks: the store reads exactly what the reshape
  wrote, and the output region is exactly what the store writes. It fails
  before and passes after, shown both ways.
- **Resolution:** `checkReshape` in `lib/Encoding/Validation.cpp`, dispatched
  from the per opcode semantic switch, reporting `result-shape`. That name
  rather than a new one because Section 9.2's list is what it is and inventing
  a name would be inventing a rule the specification does not have; and
  `result-shape` is what is wrong, since the operand is whatever it is and the
  result shape is the one field a reshape gets to choose. The check's
  description in the ISA description was extended to say so, which regenerates
  into the manual.

### D-0021 the validator's own range messages overflowed a signed integer

- **Found:** 2026-08-20, phase P6, by UndefinedBehaviorSanitizer on the first
  real run of the sanitizers job's build.
- **Status:** resolved 2026-08-20.
- **Reproduce:** build with clang and
  `-fsanitize=address,undefined -fno-omit-frame-pointer`, then run
  `NPUEncodingTests`. The corpus case `result address at the signed limit` sets
  a result address of `INT64_MAX` in a program whose result is sixty four
  bytes. `Program::validate()` rejects it, correctly, and then builds the
  message:

  ```
  lib/Encoding/Validation.cpp:734:65: runtime error: signed integer overflow:
  9223372036854775807 + 64 cannot be represented in type 'int64_t'
  ```

- **What was wrong:** four diagnostics said "the result runs from A to A plus
  N", computing the end of a range that the check immediately above had just
  established does not fit in memory. The addition is exactly the arithmetic
  the range check exists to refuse, performed one line after refusing it.

  A fifth site was not a message. `operand.address + span > *end` in the
  operand extent check is a **comparison**, and it overflows for the same
  reason: a file is free to declare a memory of nearly 2^64 bytes, so
  `fitsInMemory` can pass an address near the signed limit through to a
  comparison that adds a span to it.

  **The consequence is small in practice and the reason it is worth an entry is
  not the consequence.** On the machines this runs on the addition wraps, the
  message prints a negative number, and the file is still rejected by the check
  that already decided. What signed overflow actually is, though, is undefined
  behaviour, and a compiler is entitled to assume it cannot happen. The
  assumption it would draw from the comparison site is that
  `operand.address + span` does not overflow, which is to say that
  `operand.address` is small, which is a fact the compiler could then use to
  simplify the range check above it. That is how a bounds check disappears, and
  it is the shape of thing this project's whole validation layer exists to
  prevent.

  It is also a direct hit for the sanitizers job, which Section 19.0 activates
  at this phase. The job found a real defect in the code it was switched on to
  watch, on its first real run, in a path no hand written test reaches: nothing
  in `ValidationTest.cpp` uses an address near the signed limit, because a
  human writing a test picks a number like 4096.
- **Resolution:** the four messages say "runs from A for N bytes" instead of
  naming the end, which removes the arithmetic from the message entirely. The
  comparison is `span > *end - operand.address`, which cannot overflow: the end
  comes from a written span that contains the address, so the difference is at
  least one. The regression test is the corpus case above, which UBSan already
  fails against the old code and passes against the new, and the whole corpus
  now runs clean under both sanitizers.

### D-0022 the disassembler multiplied an unvalidated shape without a guard

- **Found:** 2026-08-20, phase P6, by `fuzz/nbin_decode_fuzzer` under
  UndefinedBehaviorSanitizer, on a run seeded from a corpus a previous run had
  grown.
- **Status:** resolved 2026-08-20.
- **Reproduce:** `fuzz/corpus/regression_d0022_stride_overflow.nbin`, the
  minimized crash input, 2580 bytes. Or directly:
  `Disassembly.AStrideProductThatOverflowsDoesNotUndefineTheListing` in
  `unittests/Encoding/EncodingTest.cpp`, which builds an operand with shape
  `{8935141660703064067, 3}` and strides `{3, 1}`.

  ```
  lib/Encoding/Disassembler.cpp:98:16: runtime error: signed integer overflow:
  3 * 8935141660703064067 cannot be represented in type 'long'
  ```

- **What was wrong:** `operandText` decides whether to print an operand's
  strides by walking them against the contiguous layout its shape implies,
  accumulating `expected *= operand.shape[index]`. Every other multiplication
  of an extent in this subsystem is guarded, because Section 9.2's first rule
  says to test before multiplying. This one was not, and the reason it was not
  is worth naming: the rest of the disassembler's inputs come from a program
  that validated, and it is easy to forget that this particular function does
  not.

  **`npu-objdump` decodes without validating.** That is the single reason
  `decodeUnvalidated` exists. So every extent this function sees is whatever
  the file claimed, and a claimed extent of nine quintillion is not an unlikely
  input, it is the ordinary case for the tool's whole purpose.

  The strides needed to be exactly the contiguous ones for the walk to reach
  the overflowing extent rather than break early, which is why no hand written
  test found it: a person writing a malformed operand writes a *wrong* stride
  vector, and this one is right.
- **Resolution:** the same overflow safe form the validator uses, testing
  `expected > Program::kShapeLimit / extent` before multiplying, with a
  non positive extent treated as not contiguous. The regression test is the
  named case above, plus `contiguous strides over an overflowing shape` in the
  corpus, which reaches it through the same unvalidated path the tool takes.
  The minimized input is committed as a seed, per Section 17.3.

### D-0023 an instruction with a missing operand disassembled to a blank line

- **Found:** 2026-08-20, phase P6, while reading the listing of the minimized
  crash input from D-0022.
- **Status:** resolved 2026-08-20.
- **Reproduce:**
  `Disassembly.AMissingMandatoryOperandStillPrintsTheInstruction` in
  `unittests/Encoding/EncodingTest.cpp`: a `DMA_LOAD` with no operands at all,
  which is what a corrupt file carries and what the `arity` check refuses.
  Before the fix its listing line was `0000  ` and nothing else.
- **What was wrong:** the format string renderer drops a brace group whose
  operand reference is absent, which is how an optional bias disappears without
  leaving an empty slot. `renderTokens` implemented that by building into a
  local string and returning false **before** appending anything, so the same
  early return at the **top level** discarded everything already rendered for
  that instruction, the opcode mnemonic included.

  The consequence is small and lands in the worst possible place. `npu-objdump`
  exists so that a file which does not validate can still be looked at, and the
  instruction somebody is looking for is the broken one. Printing a blank line
  for exactly that instruction is the tool failing at its only job, silently.

  It is also a good argument for reading a tool's output rather than only
  asserting on it. Every disassembly test in this phase was written against
  programs whose operands are present, because a test author writes the case
  they are thinking about. This turned up in three seconds of looking at a real
  listing.
- **Resolution:** `renderTokens` takes a `dropOnMissing` flag. Group contents
  keep the drop behaviour; the top level substitutes `<missing operand N>` and
  prints everything else. The regression test asserts both that the mnemonic
  appears and that the line is not blank.

### D-0024 a CHECK-NOT below the listing it was meant to guard

- **Found:** 2026-08-20, phase P6, while measuring how far the product side
  activation fault reached.
- **Status:** resolved 2026-08-20.
- **Reproduce:** swap the two adjacent `i32` writes in `Program::encode` so that
  `requantShift` is written before `requantMultiplier`, rebuild, and run
  `ninja -C build check-npu`. Before the fix the suite reported 18 of 18
  passing, against an encoder that produced a file failing its own validator.
- **What was wrong:** `test/Encoding/objdump.mlir` carried
  `// DUMP-NOT: WARNING` **after** the last `DUMP-NEXT`. A `CHECK-NOT` only
  covers the span between the directives around it, so that one covered the
  tail of the listing and nothing else, and the warning block it was written to
  forbid appears at the very top.

  The chain that made it invisible is worth writing out, because each link is
  reasonable on its own. `npu-translate` validates the `Program` **in memory**
  before it writes anything, which is the right thing to do and catches encoder
  defects that corrupt the record. It does not validate the bytes it then
  writes, so an encoder that serialises a correct record incorrectly gets past
  it. `npu-objdump` reads those bytes, fails validation, and prints its warning
  block above a listing whose every line still matched, because swapping two
  fields that both round trip through the same instruction does not move any
  address or shape. The suite scanned underneath the warning and saw nothing.
- **What the finding actually is.** The P5 handoff's lesson says a product side
  fault proves the whole net and usually lights the earliest gate, and this one
  lit nothing except the step it was aimed at. Section 19.1's rule is that a
  fault caught by a different job than expected is a finding to record rather
  than a fault to adjust, and the same applies with more force to a fault caught
  by no other job at all: the net in front of the encoder's *output* was one
  badly placed directive deep, and only the unit tests were holding it.
- **Resolution:** the `DUMP-NOT` moved above the first `DUMP`, where it covers
  the span from the start of the input to the first match, which is where the
  warning block is. Re-measured with the same fault: `check-npu` now reports 17
  of 18 with `NPU :: Encoding/objdump.mlir` red, and restoring returns 18 of 18.

### D-0025 the sanitizers job died at its first link for want of the clang runtime archives

- **Found:** 2026-08-20, phase P6, by the sanitizers job on its first ever CI
  run (run 32339476756), at the CMake compiler check, before any project file
  compiled.
- **Status:** resolved 2026-08-20.
- **Reproduce:** in the CI image, compile any file with
  `clang++ -fsanitize=address,undefined` and link it. The link fails with
  `cannot find libclang_rt.asan_static-x86_64.a`.
- **What was wrong:** Ubuntu ships clang and its sanitizer runtime archives in
  separate packages, and the image installed `clang` without
  `libclang-rt-18-dev`. The local rehearsal ran under WSL's clang 21, whose
  runtimes are installed, so the gap was invisible until the job ran where it
  ships. Compiling works; only the link fails; CMake's try-compile catches it
  at configure.
- **Resolution:** `libclang-rt-18-dev` baked into the image's final stage per
  the environment pinning rule (a job time apt install would resolve
  differently as mirrors move), image republished, dev image repinned to the
  new digest.

### D-0026 the simulator aborted on an instruction with no operands

- **Found:** 2026-08-31, phase P7, by an audit of the unvalidated execution
  path rather than by a failing test.
- **Status:** resolved 2026-08-31.
- **Reproduce:** build a `Program` whose single `RELU` carries no operands at
  all, hand it to `Simulator::runUnvalidated`, and run the binary. Before the fix
  the process aborted inside libstdc++, and gtest printed its crash handler's
  frame list, through `abort` and `pthread_kill`, instead of a result.
- **What was wrong:** every kernel indexes its operands positionally.
  `kernelRELU` reads `instruction.operands.front()`, the elementwise and windowed
  kernels read `operands[0]` and `operands[1]`, and none of them looked first. On
  the validated path that is correct and deliberate: `Program::validate()`
  refuses an instruction with too few operands and names the `arity` check, so
  the guarantee is already bought and re-checking it per element would be paying
  for it a second time in the inner loop.

  `Simulator::runUnvalidated` carries no such guarantee, and it is not a hole
  left by accident either. Section 9.3 requires the bounds checked accessors to
  refuse gracefully in every build mode and requires a test to prove it, and a
  program that has passed `validate()` cannot reach that path at all, so a test
  that could only submit validated programs would be asserting that a mechanism
  exists rather than that it works. That entry point exists to reach the last
  line of defence. It reached past it.

  **The failure is worse than a crash, which is why it is a defect and not a
  hardening task.** `_GLIBCXX_ASSERTIONS` is defined in the default build, so
  `vector::front()` on an empty vector aborts, and an abort is exactly the
  assertion Section 9.3 says the trap path must not have: graceful refusal is
  the contract in a release build and in an assertions build alike. In a build
  without that macro the same call is silent undefined behaviour, which is the
  version that would have reached a report.
- **Resolution:** `Simulator::execute` compares `instruction.operands.size()`
  against `opcodeInfo(opcode).minOperands` before dispatching and records a trap
  naming both numbers when it is short. The bound comes from the table generated
  out of `NPUISADescription.td`, which is the description `validate()` reads, so
  appending an opcode creates no second arity table to keep in agreement with the
  first. `Trap.AnInstructionWithTooFewOperandsTrapsGracefully` submits the case
  through `runUnvalidated` and
  `Trap.TheValidatorRefusesAnInstructionWithTooFewOperands` submits the same
  program through `run`, which is the pair the rest of that file is written in.

### D-0027 a docstring claimed a check that did not exist

- **Found:** 2026-08-31, phase P7, while auditing what the cost model mirror
  actually asserts.
- **Status:** resolved 2026-08-31.
- **Reproduce:** read the module docstring of
  `python/npu_frontend/cost_model.py` as it was first written. It said the
  charges below it are "checked against the simulator's own output on a real
  program, so a formula that drifted from the C++ would fail rather than quietly
  produce a second cost model". Then read
  `test/Python/test_cost_model_mirror.py`: it parsed the constants out of
  `CostModel.h` and compared them, and it checked the Python formulas against
  literals written beside them. Nothing ran the simulator.
- **What was wrong:** the constants were mechanically checked and the formulas
  were not. A mirror reproducing every constant and then charging with them
  differently would have passed every assertion in the file, which is the more
  expensive half of the drift the one home rule exists to prevent: the numbers
  agree, the answers do not, and the plots of the later phases are drawn from the
  answers.

  The docstring is the defect rather than a symptom of it. A file that describes
  a check it does not have is worse than a file with no check, because the next
  person reads the claim and stops looking.
- **Resolution:** `test_the_mirror_reproduces_the_machines_own_numbers` runs
  `npu-sim` over an exported differential case and reconstructs the statistics it
  prints from the Python mirror's own arithmetic: the raw MAC count exactly, and
  the occupancy terms and both timeline totals to the precision the tool prints
  at. The case is `matmul_narrow_bias`, and it is narrow on purpose: 5 by 19 by 3
  folds into two tiles and neither fills the array, so a mirror that had dropped
  the utilization or the preload term disagrees. Against a tile that fills the
  array both terms are 1 and a mirror without them would still have passed. The
  docstring now says what the file does, and names this defect for the half it
  did not.

### D-0028 the release build kept its assertions, and the gate's NDEBUG run proved nothing

- **Found:** 2026-08-31, phase P7, by reading the compile flags of a build whose
  tests had already passed.
- **Status:** resolved 2026-08-31.
- **Reproduce:** configure against the assertions LLVM at `~/llvm-project/build`
  with `-DCMAKE_BUILD_TYPE=Release`, then read the compile line for any object
  with `ninja -C build-ndebug -t commands
  lib/Simulator/CMakeFiles/obj.NPUSimulator.dir/Memory.cpp.o`. `-DNDEBUG` is
  there, and so are `-D_DEBUG`, `-D_GLIBCXX_ASSERTIONS` and a `-UNDEBUG` that
  comes **after** it. Compiling a file whose first lines are `#ifndef NDEBUG` and
  `#error` with those same flags fails.
- **What was wrong:** Section 9.3 requires the bounds checked accessors to hold
  in every build mode and the P7 gate asks for the trap tests in an assertions
  build and an NDEBUG build with all four runs shown. The first attempt at the
  NDEBUG half configured `-DCMAKE_BUILD_TYPE=Release`, built, ran the four tests,
  and watched them pass. They passed in an assertions build.

  `LLVMConfig.cmake` sets `LLVM_ENABLE_ASSERTIONS` as a plain variable from the
  LLVM tree this project is configured against, which shadows the cache value
  `-DLLVM_ENABLE_ASSERTIONS=OFF` sets, so the obvious override does not take
  either. `HandleLLVMOptions` then reads it, adds the two macros and the
  `-UNDEBUG`, and the last `-D` or `-U` on a command line wins. The project could
  not produce a build without assertions at all, and nothing said so.
- **What the finding actually is.** A proof that proved nothing, which is the
  same shape as P3's, P5's and two of P6's, caught by the same habit those
  recorded: read the thing the gate is about rather than the result it produced.
  A green test in the wrong build looks exactly like a green test in the right
  one, and the gate's wording is satisfied by either.
- **Resolution:** `NPU_FORCE_NDEBUG`, off by default, in the top level
  `CMakeLists.txt`. It sets `LLVM_ENABLE_ASSERTIONS` to `OFF` **before**
  `include(HandleLLVMOptions)`, which is where those flags are decided and which
  also rebuilds `LLVM_DEFINITIONS` from the same switch, and it defines `NDEBUG`
  explicitly so the option means what its name says under any build type. The
  configure log prints a line beginning `NDEBUG:` saying which way it went, and
  `docs/BUILD.md` carries the configure line and the reasoning, because the next
  person will otherwise reach for `-DCMAKE_BUILD_TYPE=Release` exactly as this
  one did.

  Two attempts in between are worth recording because each looked correct.
  Putting the block **after** `include(HandleLLVMOptions)` sets a variable
  nothing reads again. And rewriting `LLVM_DEFINITIONS` with `string(REPLACE)`
  does remove the macros, and then hands `add_definitions` one argument full of
  spaces, which CMake stops parsing at the first `=` and passes to the compiler
  as a definition of `_GLIBCXX_USE_CXX11_ABI` whose value is the rest of the
  line: twelve redefinition warnings out of a build that otherwise did exactly
  what was wanted. The forced path splits the string into a list itself for that
  reason, and the unforced path is left alone, because it works.

### D-0029 the differential oracle's random inputs were all negative

- **Found:** 2026-08-31, phase P7, while rehearsing the product side activation
  fault. It was not what the rehearsal was looking for.
- **Status:** resolved 2026-08-31.
- **Reproduce:** run the exporter with `NPU_DIFFERENTIAL_OUT` set and read any
  `.in0.bin` back as f32. Before the fix every value in every file was in
  `[-1, 0)`, against a comment that said `[-1, 1)`.
- **What was wrong:** one bit. The generator is a linear congruential step
  followed by

  ```
  const uint32_t bits = static_cast<uint32_t>(state >> 33);
  return static_cast<float>(bits) / 2147483648.0f - 1.0f;
  ```

  A shift of 33 leaves 31 significant bits, so `bits` is at most `2^31 - 1`, the
  division lands in `[0, 1)` and the subtraction in `[-1, 0)`. The intended
  shift is 32, which keeps all thirty two bits, divides into `[0, 2)` and
  subtracts into `[-1, 1)`. The same generator was copied into
  `DeterminismTest.cpp`, so both carried it.

  **Nothing about the output looked wrong**, which is the whole difficulty. The
  values were random, deterministic, reproducible from the seed, and inside the
  interval the comment named at one end. Every case still ran, every comparison
  still passed, and the suite reported twenty four cases agreeing.

  What it cost is specific. The `relu` case compared all zeros against all
  zeros: an input drawn entirely from `[-1, 0)` makes both the reference and the
  simulator produce a buffer of zeros, and the assertion that they agree is an
  assertion about nothing. The two `max_pool2d` cases never saw a window whose
  maximum was positive, which is precisely the case an accumulator initialised
  to zero rather than to negative infinity gets wrong. And the determinism test
  convolved negative inputs against negative weights, so every product in the
  reduction carried the same sign, which is the easiest possible case for a
  summation order to survive.
- **How it was found, because the route matters.** The product side activation
  fault for `NPUSimulatorTests` was chosen to be `POOL_MAX` starting its
  accumulator at zero, on the prediction that the hand computed tests would
  catch one case and the differential suite would catch the two pooling cases on
  randomized inputs. The differential did go red, and it reported **54 of 54**
  elements mismatched on `max_pool2d`. That number is wrong for the fault: with
  inputs spread over `[-1, 1)` and windows of four, about one window in sixteen
  has an all negative maximum, so the expected figure was three or four. A
  rehearsal is supposed to confirm a prediction, and the useful part of one is
  the number that does not match.
- **Resolution:** the shift is 32 in both files. Three guards, because the
  defect is invisible in the output and a comment is not a mechanism.
  `Differential.TheStreamSpansBothSigns` draws a hundred thousand values and
  asserts the extremes reach past 0.99 in both directions, so a range that
  narrowed rather than shifted is caught too.
  `test_the_exported_inputs_straddle_zero` makes the same check against the
  bytes that actually reached the files, pooled across the export and then per
  operand for the operands of sixteen elements or more, and it survives a
  rewrite of the C++ that keeps the comment and loses the property. The per
  operand rule is conditioned on size deliberately: the three element bias of
  `matmul_narrow_bias` is all positive in this export, which happens to a fair
  three element sample one time in four. And the same test asserts the `relu`
  case's reference output is not entirely zero, which is the case that goes
  vacuous first and the one a reader would least expect to.

### D-0030 a test's subprocess found the package only because the caller had exported it

- **Found:** 2026-08-31, phase P8, by `scripts/coverage.sh` on its first run
  with a Python threshold. Not by the test suite, which had been green.
- **Status:** resolved 2026-08-31.
- **Reproduce:** run `python -m pytest test/Python/test_input_classes.py` from a
  shell that has **not** exported `PYTHONPATH`.
  `test_the_seed_survives_a_new_process` fails with a `CalledProcessError`, and
  the child's stderr says `ModuleNotFoundError: No module named 'npu_frontend'`.
- **What was wrong:** the test spawns a second interpreter to prove the cell
  seed is stable across processes, which is the property `zlib.crc32` has and
  `hash` does not. It spawned it with the inherited environment. `pythonpath` in
  `pyproject.toml` puts this project's package root on **pytest's own**
  `sys.path` and exports nothing, so the child found `npu_frontend` only when
  the caller happened to have exported `PYTHONPATH` themselves. The developer
  wrapper used all through this phase does export it. `scripts/coverage.sh` does
  not, and neither does the CI coverage job.
- **Why it is worth an entry.** The failure mode is the one this project keeps
  finding: a test that passes for a reason that is not the reason it claims. It
  was green on every run anybody had done, it would have gone red in exactly one
  CI job, and the message there would have named a missing module rather than a
  missing variable. A test whose result depends on the shell that started it is
  not a test of the code, and the two other subprocess spawning tests added in
  this phase were checked for the same fault: `test_compile_driver.py` launches
  `scripts/npu-compile`, which puts the package root on `sys.path` itself, and
  `test_end_to_end.py` launches pytest, which reads `pythonpath` from
  `pyproject.toml`. Neither depends on the caller.
- **Resolution:** the child's `PYTHONPATH` is constructed from the repository
  layout rather than inherited, and the subprocess runs with `check=False` so a
  failure surfaces the child's stderr instead of a `CalledProcessError`
  traceback with the interesting half in a variable nobody prints. The docstring
  says why.

### D-0031 the NDEBUG and sanitizer directories cannot build anything that links MLIR

- **Found:** 2026-08-31, phase P8, on the first attempt to run the end to end
  pipeline against the `build-ndebug` binaries.
- **Status:** resolved 2026-08-31 as a documented limit, not as a code change.
  The real fix is out of scope and is named below.
- **Reproduce:**

  ```bash
  ninja -C build-ndebug -j6 npu-opt
  echo 'module {}' | ./build-ndebug/bin/npu-opt -
  # double free or corruption (!prev), exit 134
  ```

  And the mirror, under the sanitizers:

  ```bash
  ninja -C build-fuzz -j6 npu-opt
  echo 'module {}' | ./build-fuzz/bin/npu-opt -
  # AddressSanitizer: use-after-poison, inside mlir::BuiltinDialect::initialize
  ```

- **What was wrong, and it is not this project's code.** Both directories set a
  compile time option in **this project's** translation units that the prebuilt
  LLVM they link does not share.

  `build-ndebug` turns `_GLIBCXX_ASSERTIONS` off, which is exactly what
  `NPU_FORCE_NDEBUG` exists to do, while `~/llvm-project/build` is
  `LLVM_ENABLE_ASSERTIONS=ON` and its archives were compiled with the macro on.
  Mixing libstdc++ hardening across a link changes the definition of standard
  containers between translation units, which is an ODR violation and undefined
  however carefully the flags are written.

  `build-fuzz` has the mirror: AddressSanitizer's container annotations are on
  in this project's translation units and off in the LLVM archives, so an
  instrumented translation unit poisons a `SmallVector`'s unused capacity and
  uninstrumented MLIR code then writes into it.

- **The evidence that it is the directory and not the compiler**, because the
  distinction is the whole entry:
  1. `echo 'module {}' | build-ndebug/bin/npu-opt -` aborts. That input reaches
     no operation of this dialect, no pass, no pipeline and no tool code.
  2. The AddressSanitizer stack is `main`, `MlirOptMain`,
     `MLIRContext::MLIRContext`, `BuiltinDialect::initialize`,
     `addTypes<..., Float8E5M2Type, ...>`. Every frame is MLIR's, and it is
     reached before this project's code runs at all.
  3. The same sources built in `build` run both inputs at exit 0, and have done
     so several thousand times across this phase.
- **Why it went unnoticed for two phases.** `build-ndebug` was created at P7 to
  prove Section 9.3's "every build mode" claim about the simulator's bounds
  checked accessors, and the simulator links the format library and LLVM's
  `Support` and no MLIR at all. Nothing had ever built an MLIR linking target in
  it. P8 is the first phase whose end to end run wants `npu-opt`, so P8 is the
  first phase that could find this. The CI sanitizers job builds three targets
  by name and none of them links MLIR, which is why CI has never seen it either.
- **Resolution.** The limit is made loud rather than papered over. The
  `NPU_FORCE_NDEBUG` branch of the top level `CMakeLists.txt` emits a
  `message(WARNING)` naming the two sound targets and the failure mode,
  `docs/BUILD.md` carries the reproduction and the reasoning, and
  `docs/PHASE_STATE.md` records it as an open question.

  **The real fix is a second LLVM tree**, built with
  `-DLLVM_ENABLE_ASSERTIONS=OFF` for the NDEBUG half and with the sanitizers for
  the other. That is an hour of build time per tree and a decision with a cost,
  like the third CI build P7 left open, so it is left to be taken deliberately
  rather than taken at the end of a phase. Nothing any gate has asked for is
  blocked by it: Section 9.3's four runs are the simulator's, and the simulator
  is one of the two targets these directories build correctly.

- **2026-09-01, interphase P9b: the second LLVM tree is declined, and this entry
  stays open as a limit.** The decision and its argument are
  `docs/adr/0009-ndebug-coverage-without-a-second-llvm-tree.md`. In short:
  Section 9.3's contract lives entirely in `NPUSimulatorTests` and
  `NPUEncodingTests`, which are exactly the two targets this directory builds
  soundly, so a non-assertions LLVM would buy coverage of MLIR linking tools
  that no clause asks about, at an hour of runner time per build, a second
  published image to keep in step with the first, and a second `LLVM_IMAGE`
  reference for every future phase that moves the LLVM tag to move.

  **What changed in CI instead** is the `ndebug` job of
  `.github/workflows/ci.yml`, which configures `-DNPU_FORCE_NDEBUG=ON`, asserts
  in its own configure log that the option took, and builds and runs those two
  binaries and nothing else. The two release side runs of Section 9.3's four now
  happen on every push rather than on whichever developer remembered the second
  directory.

  **This entry is not resolved by that** and the status line above is unchanged.
  The MLIR linking tools still cannot be built here without assertions, and a
  later phase that writes a clause about those binaries in a non-assertions build
  should reopen ADR 0009 rather than work around this. The difference P9b makes
  is that the cost is now declined against a stated requirement instead of
  deferred against an unstated one.

### D-0032 three tool discoveries disagreed, and only one of them said so

- **Found:** 2026-08-31, phase P8, **by CI**, on the first run of the coverage
  job's new Python arm. Run 33367169622, job 99449908485. Every local run had
  been green, and no local run could have found it.
- **Status:** resolved 2026-08-31.
- **Reproduce:** in a checkout with **no** `build/` directory, which is what the
  coverage job has because it configures `build-coverage/` and nothing else:

  ```bash
  git worktree add --detach /tmp/p8cov HEAD
  cd /tmp/p8cov
  export MLIR_DIR=... LLVM_DIR=...      # what the container image supplies
  unset NPU_BUILD_DIR NPU_OPT PYTHONPATH
  bash scripts/coverage.sh 85 90
  ```

  The C++ half passes, then:

  ```
  ERROR collecting test/Python/test_metamorphic.py
  test/Python/test_metamorphic.py:248: in <module>
      @pytest.mark.parametrize("level", levels_that_eliminate_dead_code())
  python/npu_frontend/compile.py:156: in describe_pipeline
      tool = find_tool("npu-opt")
  E   VerificationError: npu-opt was not found ... Looked at $NPU_OPT (unset or
  E   not a file), /tmp/p8cov/build/bin/npu-opt , and PATH.
  Interrupted: 1 error during collection
  STEP EXIT=2
  ```

- **What was wrong.** `scripts/coverage.sh` builds into `build-coverage/` and
  never told the Python suite so. The suite looks for a binary at
  `$NPU_BUILD_DIR/bin`, then `<repo>/build/bin`, then `PATH`, and in that job
  none of the three held anything.

  **It worked on a developer machine only because `build/` happens to sit beside
  `build-coverage/` there.** That is the same failure class as D-0030 two entries
  up: a result that depended on what else was lying around rather than on what
  the command was given.

- **Why it surfaced at collection rather than as a failing test**, which is the
  detail that made it fatal instead of merely red. `test_metamorphic.py`
  parametrizes a test on `levels_that_eliminate_dead_code()`, which shells out
  to `npu-opt`. A parametrization is evaluated when the module is imported, so
  the tool lookup ran in the **collection** phase, where there is no test to
  attach a failure or a skip to. pytest exits 2 and the whole run stops. Reading
  the level set from the compiler is what makes the P9 check fill itself without
  an edit, so the parametrization stays; what changes is that the environment
  now supplies the tool.

- **The two instances hiding behind the loud one, which are the worse half.**
  Three places in this project knew how to find a built binary:
  `npu_frontend.find_tool`, and a hand written `build_directory()` in each of
  `test_refexec_differential.py` and `test_cost_model_mirror.py`. The copies
  looked at `$NPU_BUILD_DIR` and `<repo>/build` and nothing else, and they
  **skipped** rather than failing when they found neither.

  Measured, by naming `npu-opt` directly so collection survived and leaving
  everything else as the job leaves it:

  ```
  SKIPPED test/Python/test_cost_model_mirror.py:214
  SKIPPED test/Python/test_refexec_differential.py:134
  SKIPPED test/Python/test_refexec_differential.py:162
  SKIPPED test/Python/test_refexec_differential.py:223
  SKIPPED test/Python/test_refexec_differential.py:252
  484 passed, 12 skipped
  ```

  Five tests, including `test_every_case_agrees`, which is the Phase P7 gate
  item that the reference interpreter and the simulator agree on every
  operation. **The run would have reported success and attached a coverage
  number to it**, and that number would have described a suite in which the
  differential oracle and the cost model mirror did not execute. Section 17.7
  says coverage is only counted from a run where every test passed. Every test
  did pass, and five of them passed by not running.

- **Resolution, in two parts, because there are two faults.**

  The **environment**: `scripts/coverage.sh` exports `NPU_BUILD_DIR` set to its
  own build directory, derives `MLIR_PYTHON_PACKAGES_DIR` from that directory's
  CMake cache when the caller has not set one, and asserts that the four
  binaries it just built are present before it asks the suite to find them. A
  missing one is now this script having failed to build it, which is a better
  sentence than a lookup failure three layers down.

  The **duplication**: `test/Python/tools.py` is the one rule, wrapping
  `find_tool`, and both copies are deleted. It also carries the policy that
  closes the silent half: a missing binary is a **skip** when nobody named a
  build directory, which is a developer running the pure Python tests, and a
  **failure** when somebody did, because a caller that names a build directory
  is asserting that the build is there.

  `test/Python/test_tool_discovery.py` is the mechanism rather than the
  intention. It scans the test modules for a file locating a build directory for
  itself, and separately for a file constructing a path to a binary by hand, so
  a fourth copy is a red test. `scripts/` is out of scope and the test says why:
  `regression_baseline.py` needs a *configured* directory with a `CMakeCache.txt`
  and a `test/` subdirectory, which is a different question from where a binary
  is.

- **Verified under the job's own conditions**, in a worktree with no `build/`
  and with `MLIR_PYTHON_PACKAGES_DIR` unset as well, which is stricter than CI:

  ```
  coverage: PASS. C++ 86.1 percent is at or above the threshold of 85 percent.
  coverage: MLIR bindings from /tmp/p8cov/build-coverage/CMakeCache.txt
  495 passed, 7 skipped
  coverage: PASS. Python 90.60 percent is at or above the threshold of 90.
  STEP EXIT=0
  ```

  495 passed where the broken state gave 484, and the Python coverage headroom
  widened from 0.27 points to 0.61 for the plainest of reasons: the tests that
  had been skipping now run.

- **What this says about the phase's own claims.** `docs/PHASE_STATE.md` recorded
  the coverage arm's activation rehearsal as matching its prediction, and it did,
  on a machine where `build/` existed. The prediction was about the threshold
  arithmetic and it was right about that; it was never a test of the arm's
  environment, and the handoff has been corrected to say so. **The first run of a
  new CI step is the first time anybody learns what that step's environment
  actually is**, which is the argument for switching steps on one at a time and
  is why the activation table exists.

---

### D-0033 the dialect could not materialise a constant, so `-sccp` did nothing

- **Found:** 2026-09-01, phase P9, by measuring rather than by a failing test.
  `-sccp` is one of the four upstream passes Section 12 puts in `-O2`, and
  before writing its Section 12 negative test I ran it over a module of `npu`
  operations to see what its positive case looked like. There was not one: the
  output was byte identical to the input on every module I gave it, including
  one built specifically to have a constant to propagate.
- **Status:** resolved 2026-09-01.
- **Reproduce:** a private function whose only caller passes a constant.

  ```mlir
  func.func private @scaled(%x: tensor<2xf32>) -> tensor<2xf32> {
    %c = npu.constant dense<[2.0, 3.0]> : tensor<2xf32>
    %d = tensor.empty() : tensor<2xf32>
    %r = npu.mul ins(%x, %c : tensor<2xf32>, tensor<2xf32>)
                 outs(%d : tensor<2xf32>) -> tensor<2xf32>
    return %r : tensor<2xf32>
  }
  func.func @main() -> tensor<2xf32> {
    %c = npu.constant dense<[2.0, 3.0]> : tensor<2xf32>
    %r = call @scaled(%c) : (tensor<2xf32>) -> tensor<2xf32>
    return %r : tensor<2xf32>
  }
  ```

  `npu-opt --sccp` on that returned it unchanged. The argument should have
  become the constant, and the lattice said so.

- **Root cause.** `NPUDialect` implemented no `materializeConstant`. MLIR's
  constant propagation is two halves: a lattice that decides a value is a known
  constant, and a materialiser that builds an operation to hold it. The first
  half worked. The second had nowhere to go, so the solver asked the dialect for
  an operation, got null, and left the value alone. No diagnostic, no warning,
  and an exit code of zero: the pass reached the right answer and declined to
  write it down.

- **Why nothing caught it before.** `-sccp` was not in a pipeline until P9, so
  nothing ran it. That is the honest answer and it is also the uncomfortable
  one: the hook has been missing since P1 and would have stayed missing if P9's
  gate had not required a **positive** test per pass. A gate that asked only for
  the negative case would have been met by a pass that never fires, which is
  precisely why Section 12 asks for both.

- **Resolution.** `let hasConstantMaterializer = 1;` on the dialect and four
  lines in `NPUDialect.cpp`. The guard is narrow because `npu.constant`'s
  verifier requires the attribute's own type to equal the result type, so an
  attribute that is not an `ElementsAttr`, or one whose type is not the
  requested type, returns null rather than an operation that fails to verify.

- **What it would have cost.** `-sccp` is one of Section 16.2's ablatable
  passes, so at P10 it would have produced an ablation row of exactly zero on
  every cell. A reader would have concluded that constant propagation is worth
  nothing on this workload, which happens to be nearly true and would have been
  true for the wrong reason. `test/Transforms/level-passes.mlir` is the test
  that now separates the two.

---

### D-0034 two operations shared one destination and therefore one buffer

- **Found:** 2026-09-01, phase P9, by reading the `-O2` output of
  `test/Pipeline/opt-levels.mlir` while writing its CHECK lines. Not by a test:
  every test still passed, because the one shape that reaches it in the model
  suite computes the right answer anyway.
- **Status:** resolved 2026-09-01, before `-O2` was registered.
- **Reproduce:** two convolutions in a chain, at `-O2`.

  ```mlir
  %d0 = tensor.empty() : tensor<1x2x4x4xf32>
  %c0 = npu.conv2d ins(%x, %w : ...) outs(%d0 : ...) {...} -> tensor<1x2x4x4xf32>
  %d1 = tensor.empty() : tensor<1x2x4x4xf32>
  %c1 = npu.conv2d ins(%c0, %w : ...) outs(%d1 : ...) {...} -> tensor<1x2x4x4xf32>
  ```

  came out of `npu-opt --npu-O2` as

  ```mlir
  npuisa.conv2d ins(%view, %view_0 : ...) outs(%view_1 : ...)
  npuisa.conv2d ins(%view_1, %view_0 : ...) outs(%view_1 : ...)
  ```

  The second convolution reads that buffer through a three by three window and
  writes it at the same time.

- **Root cause, in two correct halves that are wrong together.** `-cse` merged
  the two `tensor.empty` operations, which is right: they are identical
  operations with no operands, `npu` operations are `Pure` and take their
  destination by value, and a destination has no contents, so two operations
  sharing one are two pure functions of the same meaningless input. Then
  `-npu-lower-to-npuisa` converted one `tensor.empty` into one `memref.alloc`,
  which had been right for four phases because the importer emits one
  `tensor.empty` per compute operation and nothing had ever merged them.

- **Why the tests did not catch it.** The shape that reaches this is a chain
  whose second operation reads its own output buffer, and for `npu.relu` that is
  elementwise and gives the right answer. Every model in the suite that fused
  produced the relu shape. The convolution shape above was written by hand while
  diagnosing something else.

- **Resolution.** In `-npu-lower-to-npuisa`'s pre conversion stage, every use of
  a `tensor.empty` after the first gets its own clone. The fix is in the
  lowering rather than in `-cse` for the same reason the aliasing rule is: this
  is the layer where a value becomes a buffer, and it is the layer that has to
  say one writer, one buffer. `test/Dialect/NPUISA/lowering.mlir` carries the
  convolution chain as its regression case.

- **The lesson, because it will recur.** Two passes each correct in isolation
  can be wrong in composition, and the composition only exists once a level runs
  both. Every pass P9 added is correct alone and had a lit test proving it; this
  defect is in the pipeline, and it was found by looking at what the pipeline
  produced rather than at what the passes did.

---

### D-0035 hoisted constants serialised every transfer ahead of every computation

- **Found:** 2026-09-01, phase P9, by measuring `-O1` against `-O0` on the seven
  model suite before recording the baseline. LeNet's cycles went from 17766.25
  to 24392.75, a 37 percent regression, from an optimization level.
- **Status:** resolved 2026-09-01, before `-O2` was registered.
- **Reproduce:** compile LeNet at `-O1` and read the statistics.

  ```
  O0 cycles 17766.25  dma_cycles 16441  compute_cycles 7955.75  overlap 0.8334
  O1 cycles 24392.75  dma_cycles 16441  compute_cycles 7955.75  overlap 0.0005
  ```

  The same twenty five instructions, the same transfer budget, the same compute
  budget, and none of it overlapping.

- **Root cause.** `-npu-lower-to-npuisa` emits one `npuisa.const` and one
  `npuisa.dma_load` at the position of each `npu.constant`, so where a constant
  sits in the block decides when its bytes are fetched. The two port cost model
  of Section 10.1 charges exactly that: a transfer overlaps a computation when
  the computation does not depend on it. MLIR's canonicalizer hoists every
  `ConstantLike` operation to the top of the block, which is right for an
  operation whose cost is zero and wrong for one that becomes a DRAM transfer.
  It moved all eleven of LeNet's constants above all of its compute, in an order
  that put the **last** layer's weights first, so the first convolution waited
  for essentially the whole transfer budget.

- **And the second half, found by the same measurement one step later.**
  `-npu-fuse-ops` takes every value its region reads as an operand, destinations
  included, so both destinations of a fused chain are defined above the region
  and the flattening leaves them there. Section 13.1's liveness runs from the
  allocation, so a destination defined earlier than it is written is a buffer
  held out of everyone's way for longer than the program needs it. On LeNet at
  `-O2` that raised the sweep line peak from 194624 bytes to 195040 and **the
  tight budget cell stopped compiling**: "the scratchpad budget of 194624 bytes
  is too small ... the requirement is therefore at least 195104". An
  optimization level that could not compile a program `-O0` compiled, at a
  budget Section 15 froze at P8.

- **Resolution, one rule for both.** In the same pre conversion stage, each
  `npu.constant` is moved back down above the run of constants and destinations
  that immediately precedes its first reader, and each `tensor.empty` is moved
  down to the operation that writes it. Both sink past **computation and nothing
  else**, which is why both are no operations at `-O0`, where the importer's
  placement is already this one, and why no `-O0` cell of the baseline moved.

  There is nothing to schedule here and no scheduling pass is implied: this pass
  chooses where to put a transfer and an allocation it is about to create, and
  the answer is where the data is used.

- **What it says about the phase.** Both halves are the same mistake seen twice:
  a pass moved an operation whose position was free at the level it was
  reasoning about and expensive one level down. Neither pass is wrong. What was
  missing is that the layer which turns a position into a cost had no opinion
  about position. It has one now, and `test/Dialect/NPUISA/lowering.mlir`
  carries the hoisted shape by hand so the rule is tested without needing a
  pipeline to produce it.

- **A note on where the tight budgets stand.** They are unchanged and still the
  numbers `docs/adr/0008-per-model-tight-scratchpad-budgets.md` froze at P8.
  This defect is the reason they did not have to move: the alternative to fixing
  the lowering would have been re measuring every tight budget against `-O2`,
  which would have moved every tight budget cell in the project's history to
  accommodate a placement artefact.

---

### D-0036 CI named an NDEBUG build it did not have, in a comment, for two phases

- **Found:** 2026-09-01, interphase P9b, while writing the `ndebug` job that
  replaces the claim. Not by a test, and no test could have found it: the fault
  was a sentence.
- **Status:** resolved 2026-09-01.
- **Reproduce:** configure this project the way the sanitizers job of
  `.github/workflows/ci.yml` does, against an assertions LLVM, and read the
  compile line rather than the result.

  ```bash
  cmake -G Ninja -S . -B /tmp/relwithdebinfo \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DMLIR_DIR=... -DLLVM_DIR=... \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
  ninja -C /tmp/relwithdebinfo -t commands \
        lib/Simulator/CMakeFiles/obj.NPUSimulator.dir/Memory.cpp.o \
    | tr ' ' '\n' | grep -E '^-(D|U)(NDEBUG|_DEBUG|_GLIBCXX_ASSERTIONS)'
  ```

  Measured on 2026-09-01, the flags end
  `-DNDEBUG -D_DEBUG -D_GLIBCXX_ASSERTIONS -UNDEBUG`, and the last `-D` or `-U`
  wins. The configure also prints `NDEBUG: not forced` in so many words, which is
  the line this project added at P7 and which nobody read against this job.

- **What was wrong.** Two comments in `ci.yml`, written at P7, said the
  sanitizers job was the NDEBUG half of Section 9.3's "every build mode" clause,
  "which configures RelWithDebInfo and therefore compiles with `-DNDEBUG`". The
  therefore does not hold against an assertions LLVM. It is exactly D-0028, which
  this project found, fixed and documented **in the same phase**, and which then
  survived in a workflow comment because a comment is not a mechanism and nothing
  checks one.

  So CI had no NDEBUG coverage at all. The trap tests ran three times in three
  jobs, all with assertions on, and an accessor that had quietly become
  assert-only would have been green in every one of them.

- **Why it is worth an entry.** The failure class is this project's most
  frequent one and this is its purest instance: a claim that reads as a
  measurement and is an assumption. D-0028 was a proof that proved nothing
  because it was made in the wrong build; this is the same wrong build,
  described in prose, sitting in the file that decides what CI does. The
  distance between the two is one phase and one comment.

  It also says something about where to look. The reasoning in the comment was
  sound for a project whose LLVM has no assertions, and it was written by
  somebody who had just fixed the defect that makes it unsound here. Correct
  general knowledge applied to a specific configuration is not a mistake anybody
  reviews out.

- **Resolution.** The `ndebug` job, which forces the option and greps its own
  configure log for the line beginning `NDEBUG:`, so the claim is now made by a
  build that either has assertions compiled out or fails. Both comments are
  rewritten to say what their jobs actually cover and to name this entry.
  `docs/adr/0009-ndebug-coverage-without-a-second-llvm-tree.md` is the decision
  behind the job, including why a second LLVM tree is declined.

- **Proven red before it was believed.** The product side rehearsal compiled the
  range trap's diagnostic out behind `#ifdef NDEBUG` in `readBytes`, leaving the
  check and the null return in place so every caller still behaves. The
  assertions build reported 55 tests, 54 passed, 1 skipped, exit 0, and the
  NDEBUG build reported one failure,
  `Trap.AnOutOfRangeOperandAddressTrapsGracefully`, exit 1. One fault, one net,
  and the net is the one that did not exist before this entry.

---

### D-0037 the local coverage number was the union of every run the directory had ever seen

- **Found:** 2026-09-01, interphase P9b, by `scripts/coverage.sh` aborting in the
  middle of the closing verification matrix. Not by CI, and CI could not have
  found it.
- **Status:** resolved 2026-09-01.
- **Reproduce:** run `bash scripts/coverage.sh 85 90` three or four times in the
  same checkout without deleting anything in between. Somewhere after the third
  the collection dies:

  ```
  gcovr.formats.gcov.parser.common.SuspiciousHits:
    lib/Simulator/Kernels.cpp:87 Got suspicious hit value in:
      for (size_t axis = 0; axis < strides.size(); ++axis)
  (ERROR) Error occurred while reading reports: Worker thread raised exception
  ```

  and the script exits 64 with no percentage. Asking gcov directly for that line
  gives the reason:

  ```
  Kernels.cpp:87 count = 5896524226
  ```

  which is past gcovr's suspicious hits threshold of 2^32.

- **What was wrong.** gcov **accumulates**. A `.gcda` left in the build directory
  is added to by the next run rather than replaced, and this script had never
  deleted them, so `build-coverage/` held the sum of every run since P8: the
  lit suite, five GoogleTest binaries and the whole pytest matrix, several times
  over, in one set of counters. `Kernels.cpp:87` is the stride loop inside the
  odometer, which is the hottest line in the project, and it got there first.

- **The crash is the harmless half.** The half worth the entry is that a
  percentage collected from accumulated counters is a percentage about the union
  of every suite the directory has ever run. **A line covered by a test that was
  later deleted stays covered**, because the count that covered it is still in
  the file. This phase deleted a test, which is what makes the point concrete
  rather than theoretical, and the counter for whatever it exercised would have
  gone on being counted for as long as the object was not recompiled. The
  measured evidence for that is small and real: 42 `.gcda` files before the
  deletion and 41 after a clean run, so one object had counters and no longer
  runs at all.

  Measured either way, the number did not actually move on this tree: C++ 86.5
  and Python 90.50 against a clean run, which are the P9 figures. So this is a
  defect in what the number **means** rather than in what it currently **says**,
  and that is exactly the kind that survives until it is looked for.

- **The mirror of D-0030 and D-0032, and worth naming as such.** Those were
  results that depended on what else was lying around in CI, invisible on a
  developer machine. This is a result that depends on what is lying around on a
  developer machine, invisible in CI: the coverage job checks out a fresh tree
  and has no previous run to inherit, so several phases of green CI said nothing
  about it and could not have. The class is the same and the direction is
  reversed, which is a useful thing to know about a class this project keeps
  meeting.

- **Resolution.** `scripts/coverage.sh` deletes every `.gcda` under its build
  directory after the build and before the suites run, so the number describes
  the run that produced it. **Not** a wider
  `--gcov-suspicious-hits-threshold`, which would have silenced the crash and
  left the meaning wrong; the existing
  `--gcov-ignore-parse-errors=negative_hits.warn_once_per_file` stays, because
  D-0011 is a genuine tool artifact and this was not.

  The deletion is after the build rather than before it because ninja may
  recompile a source and the tree has to be final first.

- **Verified:** with 42 accumulated `.gcda` present, exit 64 and no percentage.
  After the deletion, `coverage: PASS. C++ 86.5 percent`, `coverage: PASS.
  Python 90.50425671250818 percent`, exit 0, and the run leaves 41 files behind
  that the next run will clear.

---

### D-0038 the dash linter was written in a Python the CI container does not have

- **Found:** 2026-09-01, interphase P9b, **by CI**, on the first run of the
  `regression-baseline --check` step. Run 33458934438, job 99704772026. Every
  local run had been green, every `lint` job had been green, and the pre-commit
  hook had been green on every commit since P0.
- **Status:** resolved 2026-09-01.
- **Reproduce:** run the linter under the interpreter the CI image ships, which
  is Ubuntu 24.04's, on a box with no project venv:

  ```bash
  docker run --rm -v "$PWD:/work:ro" -w /work \
    ubuntu:24.04@sha256:1e0a86e5... bash -c \
    'apt-get update -qq && apt-get install -qq --yes python3 git &&
     bash scripts/dash-lint.sh'
  ```

  ```
  File "/work/scripts/dash_lint.py", line 235
      except subprocess.CalledProcessError, FileNotFoundError:
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  SyntaxError: multiple exception types must be parenthesized
  ```

  Exit 1 for both `dash-lint.sh` and `dash-lint.sh --self-test`, which is
  exactly the `0 passed 2 failed` the drift report named.

- **What was wrong.** Two `except A, B:` clauses without parentheses, at
  `dash_lint.py:235` and `:255`. PEP 758 made that spelling legal in **Python
  3.14**; it is a `SyntaxError` in every earlier version. The module did not
  parse, so the linter never ran, and both invocations failed for one reason.

- **What it is not**, because four plausible mechanisms were checked and
  discarded before the fifth was found. Not the locale: `LANG` is unset in the
  container and Python still reports `utf-8` for both the filesystem encoding
  and the preferred encoding, so the unicode scanning was never at risk. Not
  `PATH`, not the working directory, and not a GNU `grep -P` dependence, because
  the linter shells out to `git ls-files` and does its scanning in Python. There
  is no `grep` in it at all.

- **Why several phases of green said nothing.** Four places run this linter and
  the fault is invisible in three of them.

  | Where | Interpreter | Why |
  |---|---|---|
  | developer machine | 3.14 | `dash-lint.sh` prefers `$HOME/npu-venv/bin/python` |
  | pre-commit | 3.14 | the same venv |
  | the `lint` job | 3.14 | `actions/setup-python` at `3.14`, on a plain runner |
  | the `build-and-test` container | **3.12** | the image's `python3`, and the script falls back to it because there is no venv |

  **The container had never run the linter.** The `lint` job does not run in a
  container and nothing else in `build-and-test` invoked it, so the
  `regression-baseline --check` step is the first thing in this project's
  history to run `dash-lint.sh` inside the image. It found this on its first
  attempt.

- **Why no tool caught it, which is the half worth fixing.** `pyproject.toml`
  declared `requires-python = ">=3.11"` and then configured black, ruff and mypy
  alike at `py314`. The promise was in a field nothing reads and every checker
  was pointed at the developer's interpreter rather than at the floor. The
  comment beside `target-version` argued for py314 **deliberately**, against the
  v1 tree's py312, on the grounds that an older grammar target applied to code
  running on 3.14 shows up as a formatting argument rather than as an actionable
  error. That reasoning is sound and it looks in one direction only. **The
  interpreter that matters is the lowest one that runs the code, not the
  highest.**

- **Resolution, in three parts because there are three faults.**

  The **syntax**: both clauses are parenthesised, which is what
  `requires-python` already promised.

  The **mechanism**: `[tool.ruff]` and `[tool.black]` are at `py311`, so the
  declared floor is enforced by a tool instead of promised in a field. Measured
  before the fix, at py311 ruff reports exactly these two errors over the whole
  tree and nothing else, and `black --check --target-version py311` leaves all
  forty two files unchanged, so the formatting argument the old comment feared
  does not arise here. mypy goes to `3.12` and not `3.11`, because at 3.11 it
  stops inside **numpy's own shipped stubs**, `numpy/__init__.pyi:737: Type
  statement is only supported in Python 3.12 and greater`, and checks nothing
  further. 3.12 is clean and is exactly the interpreter the CI image ships.

  The **diagnosability**: `run_dash_lint` in `scripts/regression_baseline.py`
  prints the child's output when it fails. Every other suite the baseline runs
  writes a machine readable file, so a failing test reaches the drift report by
  name; this one contributes a count, and the CI log said `suite dash-lint:
  passed 2 -> 0` while the `SyntaxError` explaining it went to a pipe nobody
  read. That is the standard the golden drift lines were rewritten to meet
  earlier on this branch, applied to the one suite that had been missed.

- **The baseline is unchanged and deliberately not re-recorded.** The recorded
  `2 passed 0 failed` was always right and the container was wrong. Re-recording
  here would have written a broken environment into the file as if it were
  correct, which is the thing `regression-baseline.sh` warns about in its own
  words.

- **What it says about the step that found it.** The `--check` step was switched
  on to answer a question about floating point reproducibility across hosts. It
  answered that question, in the affirmative, on the same run, and then caught a
  defect with nothing to do with it in a script five phases old, because it is
  the first thing that ever ran that script in that environment. **A step that
  runs the whole suite somewhere new is worth more than the reason it was added
  for.** That is the third time on this branch that the environment rather than
  the code turned out to be the thing under test.

- **Verified** under the conditions that reproduced it: a container from the
  pinned base digest, Python 3.12.3, no venv. `dash-lint: clean` exit 0,
  `self-test: all 8 expectations met` exit 0, and the baseline runner's own
  invocation reporting `suite dash-lint  2 passed  0 failed`, which is the line
  the recorded baseline expects. Unchanged on 3.14 in the venv.

---

### D-0039 the baseline compared a field with one end outside this project

- **Found:** 2026-09-01, interphase P9b, **by CI**, by the two `pull_request`
  activation proof runs for the step that carries the field. Runs 33461200759
  (PR 15, the NDEBUG fault) and 33461203436 (PR 16, the golden ulp fault). Both
  intended faults fired exactly as predicted; this arrived beside them, in both
  runs, unpredicted.
- **Status:** resolved 2026-09-01.
- **Reproduce:** run `scripts/regression-baseline.sh --check` against a baseline
  recorded on different CPU hardware. Eighteen cells report a moved
  `max_abs_error_vs_onnxruntime`:

  ```
  cell conv_bn_relu_stack-O0-default: max_abs_error_vs_onnxruntime
      1.894070e-07 -> 8.940697e-08
  cell inception_block-O2-tight: max_abs_error_vs_onnxruntime
      5.160464e-07 -> 5.960464e-07
  ```

  Three models, `conv_bn_relu_stack`, `inception_block` and `resnet_block`, at
  every level and both budgets, which is three times three times two. The
  movement is between 1e-8 and 1e-7 and it goes in **both directions**:
  `inception_block` came out *closer* to the oracle on the other hardware.
  **No golden tensor drifted and no cycle count moved.**

- **What was wrong, and it is the step's design rather than a line of code.**
  `max_abs_error_vs_onnxruntime` is the distance between this compiler's answer
  and `onnxruntime`'s. It has two ends and only one of them belongs to this
  project. Comparing it for **equality** asserted that both ends hold still.

  **This compiler's end does hold still, and the same file proves it.** The
  golden tensors pin every default budget cell's output bit for bit at a
  tolerance of zero, and `test/Python/test_tight_budgets.py` pins each tight
  budget answer to its default budget one. So with green goldens this field
  **cannot** move because of anything the compiler did. Every difference it can
  still report is a change at the other end.

  **The other end is `onnxruntime`, which dispatches its CPU kernels on what the
  host supports**, and GitHub's hosted runners are not homogeneous. The two
  earlier push runs of this step happened to land on hardware matching the
  recording host, which is why the first CI run reported zero drift on every
  numeric field and the cross host question looked answered in full.

- **The knowledge already existed in this repository and the baseline did not
  inherit it.** `test/Python/test_end_to_end.py` set its tolerances at ten and
  six times the observed maxima and said why, at P8, in these words: "this suite
  runs on at least two hosts ... and `onnxruntime` chooses its own vectorisation
  per host. A bound two times the observed value on one machine is a bound that
  goes red on another for a reason that is not a defect." The regression
  baseline then recorded the same quantity and compared it at a bound of
  **zero**. One file argued for a wide band on a number and another asserted
  equality on it, two phases apart, and nothing connected them.

- **Why the activation proofs found it and the ordinary runs did not.** The
  first two runs were pushes and both landed on matching hardware. The proof
  runs are two more pull requests, so these were the third and fourth samples of
  a population nobody had noticed was a population. **Two green cross host runs
  are one sample and not a proof**, and a step that runs on a fleet of
  heterogeneous machines has a distribution rather than an answer.

- **Resolution, and what is deliberately not changed.**

  `GOLDEN_TOLERANCE` stays at **zero** and every other cell field stays compared
  for **equality**. Those proved themselves on the same runs and nothing here
  touches them.

  `ORACLE_FIELD` names the one exception. It is checked against Section 17.4's
  absolute end to end band instead, which is the only thing the number ever
  meant, and the band is `npu_frontend.tolerances.ABSOLUTE_TOLERANCE`,
  **imported** rather than restated. The constants moved out of
  `test/Python/test_end_to_end.py` into the package for exactly that reason: a
  script cannot import a test module, and a second copy of a tolerance is the
  duplication D-0032's fix built `test_tool_discovery.py` to hunt for. A
  tolerance is the worst thing in a project to have two of, because the copies
  agree until somebody widens one.

  The recorded value **stays in the baseline**, as documentation of what the
  recording host measured. That is the status `tool_versions` already has in
  this file and it is the same argument: recorded because a reader wants it, not
  compared because it describes the machine rather than the project.

  A movement inside the band is **printed** rather than passed over, with its
  magnitude and its direction. A check that was switched off has to say so in
  its own output, which is Section 19.0's rule about silence and success not
  looking alike, applied to a field rather than to a step.

- **What is lost, stated rather than glossed.** The field can no longer catch an
  `onnxruntime` upgrade that moved the oracle. Two things still can: the version
  is recorded in `tool_versions`, and an upgrade is a diff in
  `requirements-lock.txt`, which is reviewed and which the pip cache key hashes.
  Neither is as loud, and that is the price of the fix.

- **Verified**, three ways, under the step's own script.

  1. Unperturbed: the numeric half is unchanged and the field reports nothing.
  2. With the recorded values perturbed by the magnitudes CI reported, in both
     directions, on exactly the three models CI named: **eighteen notes and no
     drift**, each naming the direction and the magnitude.
  3. With the band tightened to 1e-9 so the real measured values fall outside
     it: every affected cell produces a drift line naming the value, the band
     and the recorded figure, and the step goes red. The field is bounded, not
     ignored.

  And in `test/Python/test_regression_baseline.py`, four tests: a move inside
  the band in **both** directions is not drift, a move is reported as a note, a
  value outside the band is drift and is not also a note, and the band is the
  same object the end to end matrix imports.

### D-0040 seven tests were marked slow at P3 and CI has never run one of them

- **Found:** 2026-09-01, phase P10, while rehearsing the `pytest slow cells` step
  the activation table turns on at this phase. Found by a **prediction that was
  wrong**: I predicted the step would report two slow tests, the two P10 adds,
  and it reported nine.
- **Status:** resolved 2026-09-01 by the step being switched on.
- **Reproduce:** at any commit from P3 to P9b, ask which tests carry the marker
  and then ask which step in CI would run them.

  ```
  $ python -m pytest test/Python -q --collect-only -m slow | grep ::
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[conv_bn_relu_stack]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[depthwise_separable]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[dilated_stack]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[inception_block]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[lenet]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[lenet_batched]
  test/Python/test_model_generator.py::test_every_model_imports_at_a_second_seed[resnet_block]
  ```

  `ci.yml`'s `pytest` step runs the default marker expression, which deselects
  `slow`. The only step that runs `-m 'slow or not slow'` is `pytest slow cells`,
  and the activation table of Section 19.0 has that step off until P10. So these
  seven tests have existed since the model suite landed and no CI run has ever
  executed one.

- **What was wrong, and it is worth being precise about.** Nothing lied. The
  activation table said the step was off, the step said in its own log that it
  was off, and Section 19.0's rule that a step which is off says so was honoured
  throughout. What nobody noticed is the **consequence**: marking a test `slow`
  before the step that runs slow tests exists is the same as deleting it from
  CI, and the marker gives no hint of that at the point of use.

  These seven are not trivial. `test_every_model_imports_at_a_second_seed`
  regenerates every model at a different seed and imports it, which is what
  catches an importer that works on the committed weights and not on the shape of
  the graph. They ran on the developer machine, where the closing verification
  matrix of every phase uses `-m 'slow or not slow'`, so they were not
  unexercised; they were unexercised **in the environment that differs**.

- **Why this is D-0037's mirror, and the set is now six.** D-0030 and D-0032 were
  results that depended on what else was lying around in CI and were invisible
  locally. D-0037 was the reverse, a result that depends on what is lying around
  locally and is invisible in CI. This one is the reverse of the reverse: a
  *test* that only ever ran locally, so any environment dependent failure in it
  had exactly one place to hide and that place was the only place nobody looked.

- **The fix, and what it is not.** The step is on, so the seven run in the
  container from this phase. That is the whole fix and it is one guard line more
  than switching the step on: the step counts the collected slow tests first and
  fails when the count is zero, because a step whose marker expression selected
  nothing would exit 0 having repeated the step above it, which is how this
  situation would recur silently after somebody removed the last marker.

  What the fix is **not** is a rule against the `slow` marker. Section 17.4 asks
  for it and P10 adds two more uses of it that are worth having. The lesson is
  narrower and it is about ordering: **a marker that excludes a test from a
  default run is only safe once something runs the excluded set**, and this
  project introduced the marker six phases before it introduced that something.

- **Verified.** Rehearsed under the step's own script. With the markers in place
  the step reports nine and the suite runs green at 954 passed, 18 skipped. With
  every `@pytest.mark.slow` removed, the count guard reports zero and the step
  exits 1 with the message naming why a zero count is a failure rather than a
  quiet pass. Restored, and `git status` clean.

### D-0041 the first CI run of P10's tests asked questions a shallow checkout cannot answer

- **Found:** 2026-09-02, phase P10, by **the first CI run of this phase's tests**,
  run 33559636835 on `phase/p10-measurement`. Eight unique failures across the
  `pytest` and `pytest slow cells` arms, every one of them in a P10 test file,
  every one of them green locally.
- **Status:** resolved 2026-09-02.
- **Reproduce:** a shallow clone is the whole of it. `actions/checkout` defaults
  to `fetch-depth: 1`.

  ```
  $ git clone --depth 1 file:///home/elijah/npu-mlir-v2 /tmp/p10-shallow
  $ cd /tmp/p10-shallow
  $ git rev-parse --is-shallow-repository
  true
  $ git rev-list --count HEAD
  1
  $ git cat-file -e d4210f352957b95e69185003bb1b960a2a3286be^{commit}
  fatal: Not a valid object name
  ```

  and the four failures fall straight out of it:

  ```
  FAILED test_predictions.py::test_every_result_that_names_a_prediction_predates_it
  FAILED test_predictions.py::test_the_ancestor_check_refuses_a_sha_that_is_not_an_ancestor
  FAILED test_traceability.py::test_the_macros_sha_resolves_to_a_real_commit
  FAILED test_result_schema.py::test_every_manifest_git_sha_resolves
  ```

- **What was wrong, and it is two things rather than one.**

  **The checkout.** P10 is the first phase whose artifacts and tests name
  historical commits. Law 3 of Section 0.2 asserts that every published number
  traces to a commit that resolves, and law 4's mechanism is `git merge-base
  --is-ancestor` between the commit a prediction landed in and the commit a
  result was measured at. Neither question has an answer in a checkout that
  fetched one commit. Nothing before this phase asked, which is why nine phases
  of green CI say nothing about it.

  **The code, and this half is the more serious.** Three functions were asked
  something the checkout could not answer and each answered anyway.

  - `commit_exists` returned False, which reads as "this commit does not exist"
    when the truth is "this commit is not here".
  - `is_ancestor` returned False. `git merge-base --is-ancestor` exits nonzero
    both for "no" and for "I have never heard of that commit", and collapsing
    those turned "unobservable" into "the prediction does not predate its
    measurement", which is a serious finding reported where there was none.
  - `landing_sha` **did not fail at all.** `git log --diff-filter=A` against a
    truncated history attributes every file to the graft commit, because that
    commit has no parent to have differed from. So it returned the checkout's own
    tip: a plausible looking sha that is not the answer. Measured on a
    `pull_request` merge ref at depth 1, it returned the merge commit for an entry
    that landed six commits earlier.

  That third one is the reason this is a defect in the project rather than a
  setting in a workflow file. **A `prediction_sha` of the graft commit would have
  satisfied the ancestor test while recording a provenance link to the wrong
  commit**, which is worse than the failure it replaced, and no checkout option
  prevents it. It is the fault this project forbids everywhere else, an absent
  measurement that cannot be told apart from a real one, in the one mechanism
  whose entire purpose is provenance.

- **Four checkout shapes were measured before the fix was chosen**, because the
  `pull_request` trigger checks out a synthetic merge commit whose parents are
  the base and the branch, and that is a different shape from a `push`.

  | Shape | depth | shallow | `landing_sha` | historical sha resolves |
  |---|---|---|---|---|
  | `push` | 1 | yes | the graft commit | no |
  | `push` | 0 | no | `f92de42`, correct | yes |
  | `pull_request` merge ref | 1 | yes | the merge commit | no |
  | `pull_request` merge ref | 0 | no | `f92de42`, correct | yes |

  The merge ref at full depth answers every question correctly, including
  `HEAD~1`, which on a merge commit is the base branch: a parent, and an
  ancestor, so the refusal test holds there too.

- **The fix, both halves.**

  **`fetch-depth: 0` on the three jobs that run the suite**: `build-and-test` and
  `coverage` in `ci.yml`, and `full-matrix` in `nightly.yml`. The other four
  checkouts are left at the default because no step in them asks about history.

  **Depth 0 rather than a narrower fetch**, and the reason is that a narrow fetch
  would have to name the commits to deepen to. Those commits are the shas
  recorded in result files and prediction entries, so the fetch would need
  updating every time a result is re-recorded, and would be wrong in exactly the
  situation it exists to serve. The repository is a few hundred commits.

  **`require_full_history`**, which refuses once, readably, naming the checkout
  and the fix, before any of the three functions answers. `is_ancestor` now
  raises rather than returning False for an unresolvable reference, and
  `landing_sha` refuses rather than returning the graft commit. A shallow
  checkout now produces one diagnosable message instead of eight assertions about
  shas, and the message says `fetch-depth: 0` and names this defect.

- **Why the ancestor refusal test failed, since it looked like a test design
  issue and partly was.** `test_the_ancestor_check_refuses_a_sha_that_is_not_an_
  ancestor` asserts that a parent is an ancestor of its child, using `HEAD~1`.
  In a one commit checkout `HEAD~1` does not resolve, so `is_ancestor` returned
  False and the test failed claiming a parent is not an ancestor of its child,
  which is nonsense on its face and was the clearest signal in the whole run that
  the environment rather than the logic was wrong. The test was not wrong to use
  `HEAD~1`; the function was wrong to conflate two answers. Both are fixed: the
  function raises, and the test guards first.

- **Verified**, under all four checkout shapes, built as real fetches from a bare
  mirror rather than as mocks, because what is under test is what git does.

  - At depth 0, `push` and `pull_request` alike: **43 passed, 0 failed**, and
    `run_benchmarks.py` completes and exits 0.
  - At depth 1, after the fix: the suite reports the shallow refusal by name
    rather than eight failures about shas, and the harness refuses before
    measuring anything instead of exiting 2 with a message about an uncommitted
    prediction.
  - `test_the_ancestor_check_refuses_to_guess_in_a_shallow_checkout` makes a real
    `--depth 1` clone inside the test and asserts all three refusals, so the
    guard is exercised by the suite on every run rather than only by this entry.

- **The set is now seven, and this one sits with D-0037 and D-0040.** D-0030 and
  D-0032 depended on what was lying around in CI and were invisible locally.
  D-0037 was the reverse. D-0040 was a test that only ever ran locally. This is
  the fourth in that family and the sharpest: code that is correct in every
  environment where the history is present, run for the first time in an
  environment where it is not. **In all four the code under test was fine and the
  environment differed**, which is the argument for CI existing at all, and for
  this project's habit of writing down what a red run actually measured.

### D-0042 a git fatal was read as an answer, and the probe could not have told anyway

- **Found:** 2026-09-02, phase P10, by **the second CI run**, 33571635111, on the
  commit that fixed D-0041. Same eight tests red, but the evidence had moved:
  `fetch-depth: 0` had taken, the commits existed on the remote and were
  ancestors of the pushed tip, and the tests were printing D-0041's **new**
  message, "not a commit in this repository. The repository is not shallow, so
  the commit is genuinely absent rather than merely unfetched." Every clause of
  that sentence was false.
- **Status:** resolved 2026-09-02.
- **Reproduce:** the runner's shape is a workspace owned by the runner user and a
  job running as root inside a container. In the pinned image
  `ghcr.io/olajide-badejo/npu-mlir-llvm:llvmorg-22.1.8`:

  ```
  $ docker run --rm -v /tmp/ws:/__w -w /__w/repo -u 0:0 $IMG bash -c '
      git cat-file -e f92de427d1f315d9d6621c44516e54f886f18a9c^{commit}; echo $?'
  fatal: detected dubious ownership in repository at '/__w/repo'
  128
  ```

  and every helper in `npu_frontend.predictions`, run against it:

  ```
  repository_is_shallow       -> False        (should have refused)
  commit_exists(present)      -> False        (the commit is there)
  is_ancestor(pred, harness)  -> "not a commit ... genuinely absent"
  head_sha                    -> ""           (empty string)
  landing_sha(p10)            -> None         (the assert None is not None)
  require_full_history        -> passed       (it could not even see the shallow flag)
  ```

- **Two faults, and the second is the one that made the first unfixable.**

  **git's exit code was read as an answer.** `git cat-file -e` and `git
  merge-base --is-ancestor` both exit nonzero for "no" and for "I could not
  look", and this module read any nonzero as "no". A repository git refused to
  open therefore reported: the commit does not exist, the prediction does not
  predate its measurement, the repository is not shallow. Three findings, none
  true, out of one unreadable repository. `git rev-parse
  --is-shallow-repository` was worse: it prints its fatal to **stdout**, so the
  comparison against `"true"` was False and `require_full_history`, the guard
  D-0041 had just added, passed and let everything downstream run.

  **The probe could not have made the distinction at all.** Measured on
  2026-09-02, in a readable repository and in an unreadable one:

  | invocation | present | absent | unreadable |
  |---|---|---|---|
  | `cat-file -e <sha>^{commit}` | 0 | **128** | **128** |
  | `cat-file -e <sha>` | 0 | 1 | 128 |
  | `rev-parse --verify --quiet <sha>^{commit}` | 0 | **1** | **128** |

  `cat-file -e` with a `^{commit}` peel returns 128 for a well formed but absent
  object, the same code an unreadable repository gives. **So the first attempt at
  this fix, which read exit 1 as absence and 128 as a refusal, still could not
  separate them**: the exit codes were being read correctly and the probe was the
  wrong tool. `git rev-parse --verify --quiet` separates them, and additionally
  answers 1 for a sha that resolves to something that is not a commit, which is
  the right answer to the question being asked and one more thing
  `cat-file -e <sha>` would have said yes to.

- **Why the log for the first run pointed away from this.** Two facts made it
  look like anything but a git refusal. `regression-baseline --check` runs git in
  the same job and printed shas happily, and the pytest failures named specific
  shas as absent, which reads as a data problem. Both have the same explanation
  and it is a step ordering: `git config --global --add safe.directory` was first
  set by the `DIALECT_REFERENCE.md staleness` step at line 577, and `pytest` and
  `pytest slow cells` are at 463 and 520. **Every step above line 577 had a
  repository git would not read, and every step below it was fine.** The suite was
  the only thing above that line that asked git anything.

- **The fix, three parts.**

  **`_git` refuses to read a fatal as an answer.** One runner for every git call
  in the module, taking the set of exit codes that are genuinely answers. Anything
  else raises with git's own stderr in the message, because git explains itself
  better than a paraphrase and its message carries the fix.

  **`commit_exists` uses `rev-parse --verify --quiet`**, per the table above.

  **`safe.directory` is set immediately after the checkout**, in all three
  container jobs that run the suite: `build-and-test` and `coverage` in `ci.yml`,
  `full-matrix` in `nightly.yml`. The `coverage` job had never set it at all. The
  two later settings are left in place, because `git config --global --add` of a
  value already present is a no operation and a step that reads on its own is
  worth more than one fewer line, but they are no longer what makes anything work.

  **`run_benchmarks.git_sha` raises rather than recording `unknown`**, which is
  the same fault in the harness: that string would have gone into the manifest of
  every committed cell, and law 3 is that every published number traces to a
  commit that resolves.

- **This is the second time this project folded a nonzero exit into a boolean**,
  and the first was two days ago. D-0041 fixed `is_ancestor` returning False for
  "cannot tell" in a shallow checkout; this is the same sentence with a different
  cause. The lesson is not about git: **a helper that returns a bool for a
  question with three answers will eventually be asked the third one**, and this
  project already knows that, because Section 16.1 spends a paragraph forbidding
  exactly it for result fields and `values_of` refuses to average a null. The
  discipline existed and had not been applied to a subprocess call.

- **Verified**, in the pinned image with the workspace owned by uid 1001 and the
  container running as root, which is the runner's actual shape.

  | | before the fix | after |
  |---|---|---|
  | `repository_is_shallow` | `False` | refuses, naming git's fatal |
  | `commit_exists(present)` | `False` | refuses, then `True` once trusted |
  | `is_ancestor` | "genuinely absent" | refuses, then `True` once trusted |
  | `head_sha` | `""` | refuses, then the sha |
  | `landing_sha` | `None` | refuses, then `f92de427d1f3` |

  `test_a_git_fatal_is_never_read_as_an_answer` exercises all five entry points
  against a directory that is not a repository, which produces the same class of
  fatal without needing ownership games, and asserts that a well formed absent
  sha still comes back as absent rather than as a refusal. That last assertion is
  what chose the probe.

### D-0043 a bound between two clocks that ignored the quantum of the coarser one

- **Found:** 2026-09-02, phase P10, by **the third CI run**, 33575891610. That run
  is the one where `build-and-test` went green including every D-0041 and D-0042
  test, so those two are proven; the coverage job was red on one test.
- **Status:** resolved 2026-09-02.
- **Reproduce:**

  ```
  test_pass_instrumentation.py:273: AssertionError: assert 5.3 >= 5.301691
  ```

  Read the two numbers. `5.3` has one decimal; `5.301691` has six. They are not
  two measurements that disagree, they are one measurement and one **rounding**
  of another, compared as though both were exact.

  Locally, against `build-coverage`, ten runs of the same cell:

  ```
  run 0: mlir  4.1000  instr 3.978771  shortfall -0.121229
  run 2: mlir  5.5000  instr 5.297579  shortfall -0.202421
  run 3: mlir  3.2000  instr 3.262634  shortfall +0.062634   <-- fails a strict >=
  run 7: mlir  3.0000  instr 2.859018  shortfall -0.140982
  ```

  One run in ten. The gcov instrumented build is slower and jitterier, which does
  not create the fault but moves the sum across the boundary often enough to be
  seen.

- **What was wrong.** `--mlir-timing` prints **seconds to four decimal places**,
  so every figure this project parses out of it is a multiple of 0.1 ms and
  stands within 0.05 ms of a number it cannot see. Measured, the eleven parsed
  values of an `-O2` run: `0.1, 0.2, 0.1, 0.1, 0.4, 0.4, 0.2, 0.3, 0.2, 0.5, 0.2`.
  Not one of them has a digit finer than the quantum.

  The instrumentation's own figures are `steady_clock` differences at
  microsecond resolution.

  The direction the cross check asserts is sound and is not what changed: MLIR's
  timer opens before this instrumentation is called and closes after it, so
  `true_mlir >= instrumented`. What was wrong is that the comparison was made
  against the **printed** figure as though it were the true one. For one pass the
  error is at most half a unit in the last place; for a sum of `n` passes it is
  at most `n` halves, which at `-O2` is 0.55 ms. The assertion allowed zero.

  Two bounds beside it were **magic numbers that happened to work**, which is the
  same fault in a milder form: `TIMING_RESOLUTION_MS = 0.15` and
  `TIMING_FLOOR_MS = 0.15` were chosen loosely at three times a quantum nobody
  had written down. They are gone.

- **The fix, and the shape of it is the point.** The quantum is **derived from
  the text that was parsed**, per report, rather than written into the module.
  `parse_mlir_timing` now returns a `TimingReport` carrying the rows, the number
  of decimals it actually read, and half a unit in the last place computed from
  it. Every bound in the cross check is expressed in those terms:

  | bound | before | after |
  |---|---|---|
  | per pass, MLIR below ours | `0.15` | `half_ulp` |
  | per pass, MLIR above ours | `0.15 + 0.5 * mlir` | `half_ulp + 0.5 * mlir` |
  | totals | strict `>=` | `>= instrumented - n * half_ulp` |

  Measured against those: the worst per pass deficit over ten coverage build runs
  is **0.039971 ms** against a bound of 0.05, and the worst total shortfall is
  **+0.062634 ms** against an allowance of 0.55.

  **Deriving it rather than fixing it at 0.05 is not ceremony.** A report printed
  to two decimals of seconds has a quantum of 10 ms, and a constant would have
  gone on asserting a precision the figures no longer had, which is this defect
  again rather than a smaller version of it.
  `test_the_print_precision_decides_the_bound_rather_than_a_constant` feeds the
  parser a two decimal report and asserts the half unit comes back as 5 ms.

- **What was deliberately not done.** The bound was not widened to a number that
  makes the observed failure pass. 0.05 ms per pass is not a tolerance chosen
  against data; it is the largest error a rounded figure can carry, and the
  containment argument makes it exact: `printed >= true - half_ulp >=
  instrumented - half_ulp`. A deficit larger than that still fails, and still
  means the two clocks are not measuring the same run. **The cross check clause
  of P10's gate is only worth having if its bound is principled**, and it is
  tighter now than it was: the per pass bound went from 0.15 to 0.05.

- **Why the coverage job and not `build-and-test`.** Nothing about gcov is
  special here. The instrumented build makes each pass slower and noisier, which
  moves the sum of eleven roundings across zero more often. `build-and-test` has
  been running the same flawed assertion since P10 landed and passing it by luck,
  which is the more uncomfortable half of this entry: **a bound that is wrong by
  construction can be green for days.**

- **Verified.** 27 tests in `test_pass_instrumentation.py`, including the two new
  ones; ten runs against `build-coverage` with no failure and the numbers above;
  the full suite at 957 passed, 18 skipped.

### D-0044 SCALE-Sim v3 does not run under numpy 2, and says so by exiting zero

- **Found:** 2026-09-02, phase P11, on the first attempt to run the pinned tool,
  before any export existed to blame.
- **Status:** worked around, upstream unfixed. The workaround is
  `scripts/patch-scalesim.py` and it is applied by hand rather than by anything
  automatic.
- **Reproduce.** The tool's own shipped example, at the pinned sha, in
  `~/npu-venv`:

  ```
  python -m scalesim.scale \
      -c configs/scale.cfg \
      -t topologies/conv_nets/Resnet_test.csv \
      -l layouts/conv_nets/test.csv -p /tmp/out

  File ".../scalesim/memory/double_buffered_scratchpad_mem.py", line 307,
      in service_memory_requests
    self.total_cycles = int(max(ofmap_serviced_cycles))
  TypeError: only 0-dimensional arrays can be converted to Python scalars
  ```

- **What is wrong.** Three expressions convert a numpy array to a Python integer
  with the builtin `int`. numpy 2.0 removed that conversion for arrays of rank
  one or more, and `~/npu-venv` has numpy 2.5.1. `read_buffer.py:423`,
  `double_buffered_scratchpad_mem.py:279` and `:307`. Both code paths reach one
  of them, so neither the estimate bandwidth mode nor the user bandwidth mode
  runs. Checked against every upstream branch at the pinned sha, including
  `origin/3.1`: none of them fixes it.

- **The second half, and it is the one worth remembering.** While measuring the
  above, the tool was also run with no layout file:

  ```
  ERROR: scalesim.scale.py: Layout file not found
  Input file:./layouts/conv_nets/test.csv
  Exiting
  ```

  Exit status **0**. `scale_sim.set_params` calls the builtin `exit()` on every
  input validation failure, and `exit()` with no argument is status zero. So this
  tool reports a hard input error the same way it reports a successful run. An
  uncaught exception does exit 1, which makes the two failure modes report
  differently from each other, which is worse than either.

  **This is D-0040 through D-0043's shape, arriving from outside.** A channel
  that loses information, read as though it had not. So
  `experiments/scalesim_export.py` never treats the exit status as an answer: it
  requires `COMPUTE_REPORT.csv` to exist, to carry the header the parser was
  written against, and to hold exactly one row per exported layer, and it raises
  with the tool's own stdout and stderr when any of the three fails.
  `test_a_zero_exit_with_no_report_is_not_an_answer` proves the refusal.

- **Why the environment was not changed instead.** numpy 2.5.1 is pinned in
  `requirements-lock.txt` and is recorded in the manifest of all 175 committed
  results. Moving it to satisfy an external tool would make every recorded number
  describe an environment that no longer exists. A second interpreter with numpy
  1.x was the other option and is not available: Ubuntu 26.04 ships CPython 3.14
  only, and no numpy 1.x wheel exists for 3.14. Running the tool in a container
  was possible and was rejected as a larger change than the two line one, for a
  dependency this project runs by hand rather than in CI.

- **How a reader knows what ran.** The upstream git sha alone would describe code
  that is not the code that produced the numbers. So every result manifest
  carries **both** `scalesim` at the upstream sha and
  `scalesim_installed_tree_sha256`, a hash over the installed package as it was
  when the run happened. A modified install is visible in the record rather than
  hidden behind a sha that is very nearly true.

- **Deviation from Section 16.3, recorded rather than absorbed.** That section
  says to read the example topologies from the **installed path** of the pinned
  version. The pinned version's wheel ships the package and not its
  `topologies/` or `layouts/` directories, so the examples are read from the
  pinned source clone instead. `test_the_column_order_is_the_pinned_versions_own`
  reads the real file and asserts the exporter's header still matches it, so the
  rule that matters, that the column order is copied and never remembered, is
  enforced from the pinned source rather than dropped.

### D-0045 the cost model charges the array's weight preload once per instruction, and SCALE-Sim charges it per fold

- **Found:** 2026-09-02, phase P11, by the SCALE-Sim cross validation. This is
  the defect that cross validation exists to find, and it was found by the tool
  rather than by reading the code.
- **Status:** **withdrawn 2026-09-04, phase P13. The cost model does not do what
  this entry says it does.** The heading and the body below are left exactly as
  P11 wrote them, because this file is an audit trail and an entry rewritten to
  be right is an entry that cannot be learned from. What was wrong with it, and
  how it was found, is **D-0048**. Read that entry with this one.

  It was open deliberately at P11, for the reason Section 16.5 states for the
  same situation with ZigZag: do not silently retune a model against an external
  tool, because it invalidates every ablation and every number already recorded.
  That restraint was right and it is the reason nothing was broken by this. P13
  was handed the charge to change and measured it before changing it, which is
  D-0047's practice applied to D-0047's own successor phase.
- **Reproduce.** `resnet_block-O2-default-n1-fp32-normal`, layer `node_conv2d`:

  ```
  macs 36864   ideal cycles 144.0 (36864 / 256)
  this project  478.0 cycles   utilization 0.47   delta 0.80
  SCALE-Sim    1465   cycles   overall utilization 0.098
  ```

  Both tools are charged the same 36864 multiply accumulates;
  `check_the_same_arithmetic` reconciles SCALE-Sim's own utilization figure
  against that count before any of this is compared.

- **What the difference is.** The convolution presents a `72 by 8` weight matrix
  to a 16 by 16 array, which folds into five row tiles each occupying half the
  columns. `gemmCharge` computes `delta = m / (m + kWeightPreloadCycles)` **once
  per instruction** and applies it to every tile, so the sixteen cycle pipeline
  fill is amortised across the whole layer no matter how many times the array is
  actually refilled. SCALE-Sim refills the array per fold and charges each fill.
  With five folds the two accounts differ by roughly a factor of three, and that
  is the dominant term in the `array_fragmentation` column of the decomposition:
  minus 435825 cycles summed over the suite.

- **Which one is right.** SCALE-Sim's, on the mechanism: a weight stationary
  array physically has to push a new tile in before it can stream against it, and
  five tiles means five pushes. This project's `delta` is defensible as an
  average over an instruction and is documented as an assumption in
  `CostModel.h`, but the assumption is visibly optimistic for narrow deep GEMMs,
  which is most of this suite.

- **What it does not affect.** Nothing about correctness, and nothing about the
  golden files: `delta` enters the cycle charge and never the arithmetic. It
  affects `simulated_cycles`, `effective_macs` and `utilization`, and therefore
  every performance claim taken from them, which is why the entry says so here
  rather than in a report footnote.

- **What was deliberately not done.** The charge was not changed, the band in
  `experiments/predictions/p11-scalesim-divergence.md` was not widened, and no
  cell was excluded from the comparison after the fact. The prediction is
  answered as it was written, including where it is wrong.

### D-0046 the suite was green only on the machine that had the external tools

- **Found:** 2026-09-03, phase P11, by **CI**, on this branch's first push: run
  33691128405 and the pull request shape 33691234670. Three red clusters, one
  cause.
- **Status:** resolved 2026-09-03.
- **Reproduce.** Not on the developer machine, which is the whole point. In an
  interpreter that cannot reach SCALE-Sim or Accelergy:

  ```
  FAILED test_benchmarks.py::test_a_rerun_is_byte_identical_apart_from_the_timestamp_and_the_timing
  FAILED test_benchmarks.py::test_the_run_fails_when_it_exceeds_its_budget
  FileNotFoundError: [Errno 2] No such file or directory: 'accelergy'

  scripts/patch-scalesim.py:73: error: Unused "type: ignore" comment  [unused-ignore]
  scripts/patch-scalesim.py:73: error: Cannot find implementation or library stub
      for module named "scalesim"  [import-not-found]
  ```

- **What was wrong, and it is one sentence three times.** P11 installed two
  external tools on the development machine and then wrote code that assumed
  their presence in three different ways, none of them deliberate.

  1. **Two tests that have nothing to do with energy drove the whole harness.**
     `test_the_run_fails_when_it_exceeds_its_budget` tests the Section 2 budget
     gate and `test_a_rerun_is_byte_identical...` tests determinism, and both ran
     `run_benchmarks.py` without `--skip-external`, so both invoked Accelergy.
     The harness failing loudly on a missing tool is correct, per Section 16.4;
     what was wrong was asking it to.
  2. **A line level `# type: ignore` was correct in one environment and wrong in
     the other, twice.** Where SCALE-Sim is installed the import resolves and
     ships no `py.typed`, so mypy reports `import-untyped` and the ignore is
     used. Where it is absent mypy reports `import-not-found`, which the ignore
     does not cover, **and** `warn_unused_ignores` then reports the ignore
     itself. Two errors on one line, neither visible locally.
  3. **The coverage job was the same two tests under the instrumented run.**
     Verified rather than assumed: Python line coverage in an environment
     without the tools is **91.5561 percent**, identical to the figure with them,
     because `--cov=python/npu_frontend` measures the frontend package and the
     tool driven code lives in `experiments/`. Nothing hid behind the two
     failures.

- **This is D-0032 and D-0040 happening again one layer out**, and that is the
  reason it gets an entry rather than three small fixes. D-0032 was three copies
  of a tool lookup that skipped where one failed, and its fix was one policy:
  **skip when nobody promised the tool, fail when somebody did.** D-0040 was a
  set of tests that only ever ran on the developer machine. This is both: a set
  of tests that could only pass where the author's machine was special, and no
  mechanism to say which environments are supposed to have the tools.

- **The fix, in three parts.**

  - `test/Python/tools.py` gains `require_external_tools()` and
    `NPU_EXTERNAL_TOOLS`, which is `BUILD_DIR_VARIABLE`'s policy applied to a
    second kind of tool. A tool counts as reachable only when the module imports
    **and** its binary is on `PATH`, because Accelergy is driven as a subprocess
    and an importable package with no binary is a tool this project cannot run.
  - The two harness tests pass `--skip-external`, and what that gives up is
    recovered by `test_a_rerun_reproduces_the_external_fields_too`, which runs
    the same determinism check with the P11 fields included and is guarded by the
    policy above. `test_the_opt_out_records_a_null_and_a_reason` checks the flag
    those two now depend on: the fields are present and null, each reason names
    the flag, and `values_of` still refuses them.
  - `pyproject.toml` carries a per module `ignore_missing_imports` override for
    `scalesim` and the line level ignore is gone. **No global strictness setting
    moved.** The override names exactly one module, because the first version
    also listed `scalesim.*`, `accelergy` and `accelergy.*` and
    `warn_unused_configs` reported all three as unused sections.

- **Rehearsed in the environment that found it**, which is now the second
  environment this project has to stay green in. A meta path finder refusing
  `scalesim` and `accelergy` plus a `PATH` without the venv's `bin` reproduces
  both observable facts of the CI image: the imports fail and the binary is not
  found. Before the fix: the same two failures and the same two mypy errors.
  After: **997 passed, 29 skipped, 0 failed**, mypy clean, coverage 91.5561.
  With the tools present and promised: **1008 passed, 18 skipped**. And the third
  branch is proven rather than argued: with `NPU_EXTERNAL_TOOLS=1` set in the
  tool free environment, the guard **fails** naming the variable instead of
  skipping.

- **What was deliberately not done.** The harness was not made to tolerate a
  missing tool silently. Section 16.4 says a missing external tool fails loudly
  naming the dependency, and it still does; the opt out is a flag a caller sets,
  recorded in the result as a null with a reason naming the flag, and never a
  fallback the code chooses on its own. A test that could not find a tool is a
  skip; a run that was not told to skip is a failure.

#### The second half, found by run 33707070166: the rehearsal was wrong by two tests

The fix above went green in CI for `lint`, `coverage`, `sanitizers` and `ndebug`.
`regression-baseline --check` stayed red, and the drift was confined to the
pytest suite row: **996 passed and 31 skipped in CI, against a rehearsal that
predicted 998 and 29.** A rehearsal wrong by two tests cannot be trusted about
the other thousand, so the two were found rather than absorbed.

- **The two tests are `test_the_column_order_is_the_pinned_versions_own` and
  `test_the_layout_header_is_the_pinned_versions_own`.**
- **The mechanism is that neither imports `scalesim`.** They read the example
  topology and layout CSVs out of the **pinned source clone**, because the
  pinned wheel ships the package without its `topologies/` and `layouts/`
  directories, which is D-0044's recorded deviation from Section 16.3. The shim
  modelled the two things this phase had been thinking about, the import and the
  binary; the clone is a third thing, and `~/npu-external/` is a developer
  machine artefact no CI image has. So the meta path finder never touched those
  two tests, they ran here and skipped there, and every tool guard in the suite
  agreed the environments matched.
- **The shim models the clone now**, by pointing `NPU_SCALESIM_SOURCE` at a path
  that does not exist, and its comments say what it models and what it
  deliberately does not. Corrected, it predicts **996 passed and 31 skipped**,
  which is CI's row exactly.
- **The guard was wrong as well as the shim.** Those two tests skipped on a bare
  `is_file()` check, so `NPU_EXTERNAL_TOOLS=1` could not turn the skip into a
  failure. `tools.require_source_tree()` applies the policy the rest of the suite
  uses: skip where nobody promised, fail where somebody did.

**And the deeper cause, of which the two tests were the visible part.** The
baseline records suite counts and is checked in both environments, so it could
never be green in both: thirteen tests run on a machine with the external tools
and skip on one without, and recording either shape makes the other red. Copying
CI's numbers in would have made the developer machine permanently red instead,
which is the same defect facing the other way.

So the baseline records **which environment it was taken in**, and `compare`
compares `passed` and `skipped` only between two environments that can run the
same tests. `failed` is compared always. The test **name lists** are compared
always, so a test disappearing is still drift; and within one environment the
counts are still exact, so a test silently starting to skip is still caught,
which is the D-0040 shape this must not give up. The difference between two
environments is printed by `suite_notes` rather than discarded, because a
comparison this script has stopped making is a check that was switched off and
this project's rule is that such a step says so in its own output. That is the
treatment `max_abs_error_vs_onnxruntime` has had since P9b, arriving at the
suite counts.

`python/npu_frontend/external_tools.py` is the one home for "can this
environment reach the tools", because `test/Python/tools.py` and
`scripts/regression_baseline.py` both need the answer and two copies of it would
be the duplication D-0032's fix built a test to hunt for.

- **Verified in both environments against one baseline.** Developer machine:
  1013 passed, 18 skipped, **no drift**, counts compared exactly. CI shape: 1000
  passed, **31 skipped**, **no drift**, with both environments named in a note
  and the count difference printed. The skip count matches CI's 31 exactly; the
  pass count is 1000 rather than 996 because this fix adds four tests.
- **Four tests cover the change itself**: an environment difference is not
  drift, the same environment still compares exactly, a failure is drift in any
  environment, and a baseline recorded before the field existed reads as the
  developer machine rather than as something that compares equal to everything.

#### The third half, found by run 33711091899: the fix made a tree environment dependent

`build-and-test` went green including `--check`, so the environment aware
baseline is proven. `coverage` stayed red: **`python/npu_frontend` at 92.9004 in
CI against a threshold of 93**, with `scripts` at 16.12 against 14 and
`experiments` at 58.45 against 58 both passing.

**The threshold was not wrong when it was set; the tree moved under it.** 93 came
from a measurement taken before `python/npu_frontend/external_tools.py` existed,
and the commit that fixed the second half added that module to the tree the
threshold gates. Its whole purpose is to decide what an environment can reach, so
its tools present branches cannot execute in CI and its tools absent branches
cannot execute here. The prose beside the threshold claimed the frontend measured
identically in both environments, which had been true and had quietly stopped
being true.

**And re-measuring found a second cause the first does not explain.** With
`external_tools.py` covered the local figure was 93.3333 against CI's 92.9004, a
gap of about six statements the module cannot account for.
`pass_stats.interpreter_is_traced` asks two questions because CPython has two
tracing mechanisms, and **which one is live depends on the interpreter version**:
`coverage` uses `sys.settrace` on the 3.12 the CI image ships and
`sys.monitoring` on the 3.14 this machine runs, so the function answers on the
first question there and reaches the second one here.

Measured rather than deduced: `COVERAGE_CORE=ctrace` on 3.14 moves
`pass_stats.py` from 16 missing lines to 20, and the four are exactly the
`sys.monitoring` block. Two `# pragma: no cover` comments came off in the same
change, because the branches they excused are tested now.

- **Both are fixed by covering the branches, not by moving the gate.**
  `test/Python/test_external_tools.py` substitutes `find_spec`, `which` and the
  environment; `test_every_way_an_interpreter_can_be_traced` substitutes both
  tracing mechanisms. Neither consults the real environment, so both run
  everywhere. A test that asserted "the tools are reachable here" would pass on
  this machine and fail in CI for a reason that is not a defect, which is the
  shape of the thing being fixed.
- **Measured at the tip, and equal across four combinations** rather than two:
  CI shape and developer shape, each under both tracing backends.

  | Tree | CI shape | Developer | Threshold |
  |---|---|---|---|
  | `python/npu_frontend` | 93.4313 | 93.4313 | **93** |
  | `scripts` | 16.1191 | 16.1191 | **16** |
  | `experiments` | 58.4488 | 73.1302 | **58** |

  `scripts` moves from 14 to 16 because the environment aware comparison added
  tested lines to `regression_baseline.py`. Only `experiments` is environment
  dependent, which is by design and is where the tool driven code lives.
- **`external_tools.py` stays in the measured frontend package**, and the reason
  is recorded where the thresholds are so it is not re-litigated: the import
  graph forces it, because `scripts/regression_baseline.py` needs the same answer
  and a script must not import from `test/`. Moving it to `scripts/` would
  satisfy the import graph and drop it from a tree gated at 93 into one gated at
  16, which is hiding a measurement rather than making it true.

**The lesson this adds to the two above.** The first half was a suite green only
where the machine was special. The second was a rehearsal that modelled two of
three differences. This one is the same failure applied to a **number**: a
threshold is a measurement of a tree, and a commit that adds environment
dependent code to that tree invalidates the measurement as surely as it would
invalidate a recorded cycle count. **The prose beside a threshold is part of the
threshold**, and when it claims a property the code no longer has it is wrong in
the way a stale comment is never merely cosmetic.

### D-0047 the convolution kernel was never compiled with OpenMP, and the test that proves it is bitwise stable was comparing two serial runs

- **Found:** 2026-09-04, phase P12, by measuring a speedup that was not there.
  The first `experiments/kernel_threads.py` run reported 0.98 to 1.03 times at
  twenty eight threads against one, on all seven models. The models are small
  and that is exactly what a small model looks like, which is why the next step
  was `nm` rather than a shrug.
- **Status:** resolved 2026-09-04.
- **Reproduce**, at any commit from `078b78d` to `d67bb3c`:

  ```
  $ grep -A4 'Kernels.cpp.o: CXX' build/build.ninja | grep -c fopenmp
  0
  $ nm -C build/lib/Simulator/CMakeFiles/obj.NPUSimulator.dir/Kernels.cpp.o \
      | grep -ci 'GOMP\|omp_'
  0
  $ ldd build/bin/npu-sim | grep -c gomp
  0
  $ cmake -S . -B build | grep OpenMP
  -- OpenMP: found 4.5. The convolution kernel parallelises over the batch and
     output channel dimensions; the reductions stay sequential ...
  $ ./build/bin/NPUSimulatorTests --gtest_filter='Determinism*'
  [          ] OpenMP is on and reports 28 threads available.
  [       OK ] Determinism.OneThreadAndMaxThreadsAgreeBitwise
  ```

  Five lines saying the kernel is parallel, and an object file with no OpenMP
  in it.

- **What was wrong.** `lib/Simulator/CMakeLists.txt` wired OpenMP with one line,
  `target_link_libraries(NPUSimulator PUBLIC OpenMP::OpenMP_CXX)`.
  `add_mlir_library` compiles the four sources of `lib/Simulator` in an object
  library named `obj.NPUSimulator` and then assembles `NPUSimulator` from the
  objects, so a usage requirement attached to `NPUSimulator` reaches **everything
  that links it** and does not reach **what it is made of**. The imported
  target's `-fopenmp` therefore landed on every consumer and on none of the
  kernels. `#ifdef _OPENMP` around the convolution's `parallel for` was false in
  every build in every environment from P7 to P12.

- **The half that makes it a defect worth an entry rather than a missing flag.**
  `unittests/Simulator/DeterminismTest.cpp` is Section 10.3's assertion that one
  thread and the maximum produce bitwise equal buffers. It links `NPUSimulator`,
  so it **did** receive `-fopenmp`, so its own `_OPENMP` was defined, so it took
  the branch that prints a thread count and calls `omp_set_num_threads(1)` and
  then `omp_set_num_threads(28)`. Both calls succeeded. Both runs were single
  threaded, because the kernel between them had no parallel region. The test
  passed for three phases while asserting nothing, and its comment header said in
  as many words that a test which silently becomes vacuous is worse than no test.

  Nothing local could see it. `_OPENMP` is a property of a translation unit, and
  every translation unit that asked the question was answering it correctly about
  itself. The two that disagreed never compared answers.

- **This is the fourth appearance of P10's shape and the first one inside the
  build.** D-0040 through D-0043 were each a value that arrived through a channel
  which loses information, treated as though it had not. Here the lost
  information is *which target a compile option reached*, the channel is CMake's
  distinction between a target and the object library it is built from, and the
  code that treated it as exact was a `#ifdef` in one file and an
  `omp_get_max_threads()` in another. `docs/PHASE_STATE.md` at P11 wrote that the
  determinism test "asserts at full strength everywhere now". It did not, and it
  never had.

- **The fix, in three parts, and the third is the one that matters.**

  1. `add_compile_options` at directory scope in `lib/Simulator/CMakeLists.txt`,
     which is where `-Werror=switch` already lives for the same reason: a
     directory scope option applies to every target created after it, including
     the object library. The `target_link_libraries` line stays, because putting
     the runtime on a consumer's link line is a different job and this project
     needed both all along.
  2. `nbin::kernelsUseOpenMP()` and `nbin::kernelThreadCount()`, defined in
     `Kernels.cpp` and declared in `NPU/Simulator/Simulator.h`. They answer for
     the translation unit that has the parallel region in it, which is the one
     question no caller could previously ask.
  3. `Determinism.TheKernelsAgreeWithThisTestAboutOpenMP`, which compares this
     test's `_OPENMP` against the kernels' answer and fails when they differ. It
     is red at every commit from P7 to P12 and green after the CMake fix, and it
     is the assertion that makes the two beneath it mean something.
     `npu-sim --kernel-info` is the same answer on a command line, so a harness
     or a person can ask it without linking anything.

- **What it did not move, which is the P12 claim.** With the parallel region
  compiled for the first time, `scripts/regression-baseline.sh --check` reports
  no drift across 42 cells and 21 golden tensors: not one cycle count, DRAM byte
  count, instruction count or golden byte. That is the inertness the phase is
  required to have, and it is now evidence rather than an expectation, because
  the thing it is evidence about finally happens.

- **A second, smaller fault the fix exposed**, and it is recorded here rather
  than as its own entry because it did not exist until the first one was fixed:
  an uncapped team made five of the seven suite models **slower than serial** at
  twenty eight threads, by as much as seven times on `depthwise_separable`, whose
  convolutions have eight and sixteen output channels and were being handed
  twenty eight threads each. The collapsed loop has `batch * outputChannels`
  iterations, so every thread past that count has no iteration to run and still
  pays for the region's entry and its closing barrier.
  `num_threads(min(tiles, max))` with `if (teamSize > 1)` is the fix and it
  carries no tuned constant: it is the number of independent output tiles the
  instruction has. Neither clause can move a bit, because neither changes which
  iterations exist, what one computes, or the order of the reductions inside it.

### D-0048 D-0045 named a mechanism the cost model does not have, and quoted a cell it does not match

- **Found:** 2026-09-04, phase P13, by measuring the charge before changing it.
  P13's brief was to fix D-0045 under the full declare then re-record
  governance, on the understanding that fixing it changes the cost model. It
  does not, because there is nothing there to fix.
- **Status:** resolved 2026-09-04. **The cost model is unchanged.** What was
  wrong was an entry in this file and the reading of the divergence
  decomposition that rested on it. D-0045 is marked withdrawn and its body is
  left exactly as P11 wrote it.

- **Reproduce, part one: the arithmetic.** D-0045 says `gemmCharge` "computes
  `delta = m / (m + kWeightPreloadCycles)` **once per instruction** and applies
  it to every tile, so the sixteen cycle pipeline fill is amortised across the
  whole layer no matter how many times the array is actually refilled". The
  premise is true and the conclusion does not follow from it.

  At the f32 peak the array's area and the peak are the same number, which
  `FrozenConstants.TheCostModelsNumbers` already asserts:
  `kPeakMacsPerCycleF32 == kArrayDim * kArrayDim`. So for any tile, whole or
  partial, `utilization * peak` is exactly `tileRows * tileColumns`, and the
  tile's charge reduces:

  ```
  tileMacs / (utilization * delta * peak)
      = (m * rows * columns) / (rows * columns * delta)
      = m / delta
      = m + kWeightPreloadCycles
  ```

  With `T` folds the instruction is charged `T * (m + kWeightPreloadCycles)`.
  That is the fill counted `T` times, once per refill, which is what a weight
  stationary array does and what SCALE-Sim charges. Applying the same
  **fraction** to every tile is not the same thing as counting the fill once,
  and the entry reasoned from the first to the second.

  Checked numerically as well as symbolically, over every combination of
  `m` in {1, 2, 7, 16, 64, 196, 1024}, `k` in {1, 8, 16, 17, 72, 144, 256} and
  `n` in {1, 6, 8, 16, 17, 120, 256}: **343 shapes, and the charge equals the
  explicit per fold accounting on all 343.** It differs from the once per
  instruction accounting on every shape with more than one fold, by exactly
  `(folds - 1) * kWeightPreloadCycles`. On D-0045's own `72 by 8` shape at
  `m = 64` that is 400 cycles against 336.

- **Reproduce, part two: the cell.** D-0045 names
  `resnet_block-O2-default-n1-fp32-normal`, layer `node_conv2d`, and quotes
  SCALE-Sim at **1465 cycles, overall utilization 0.098**. The committed result
  for that cell and that layer says something else, and has since P11:

  ```
                                          scalesim   utilization   stalls
  resnet_block-O2-default-n1  node_conv2d      549        0.2623        0
  resnet_block-O2-tight-n1    node_conv2d     1465        0.0983      916
  ```

  **1465 is the same layer at the tight budget, and 1465 minus 916 is 549.** The
  entry crossed a tight budget SCALE-Sim reading with a default budget
  analytical one. This project's 478 is the default budget figure, and it is a
  DMA bound charge rather than a compute one: the layer's
  `analytical_compute_cycles` is 404, of which 400 is the array and 4 is the
  issue overhead. So the entry compared 478 DMA bound cycles against 1465
  cycles of which 916 is SCALE-Sim waiting on memory, and attributed the whole
  difference to the weight preload.

  The 916 is not an anomaly of one layer. Across the 550 layer rows of the
  committed suite, **66 carry SCALE-Sim stall cycles and every one of the 66 is
  a tight budget cell**; the default budget cells carry none at all. Their
  median divergence is -72.42 percent against +11.59 percent for the 484 that
  do not stall.

- **Why neither the decomposition nor the headline moved because of it.** The
  stall term enters `decompose()` twice with opposite signs and cancels.
  `array_fragmentation` is `analytical_compute - (matched_total - stalls)`, so
  the stalls enter it positively; `double_buffering` is
  `max(0, dma - compute) - stalls`, so they enter it negatively. Summed over the
  suite the stalls are 107206 cycles against terms of plus 442289 and minus
  435825. That sign structure is a large part of why the two dominant terms are
  nearly equal and opposite, and it is worth stating beside the near
  cancellation rather than leaving the reader to find it: the cancellation is
  partly a property of how the terms are written and not only of the physics.
  The decomposition still sums to the total with a residual of zero, because it
  is a partition and the residual is defined as the remainder.

- **What the array fragmentation term actually is, restated.** With the stalls
  removed on SCALE-Sim's side the term is budget independent, which is what it
  was designed to be: `resnet_block`'s `node_conv2d` contributes 404 minus 549
  at both budgets. The two tools do disagree about the compute time of the same
  36864 multiply accumulates, by a factor of 1.36 on that layer and by as much
  as 8.65 on `dilated_stack`'s `conv1`. **That disagreement is real and it is
  unexplained.** What is now known is that the weight preload is not it, because
  both tools charge it once per fold. Naming the mechanism is left open below
  rather than guessed at, which is the state D-0045 should have been left in.

- **What was wrong, in one sentence.** An entry stated a mechanism that was
  inferred from reading one line of the code rather than from evaluating it, and
  supported it with a pair of numbers taken from two different cells.

- **It is the sixth appearance of P10's shape and the second in a claim rather
  than in code.** D-0040 through D-0043 were each a value that arrived through a
  channel which loses information, treated as though it had not. D-0047 was a
  build property that no reader could observe from inside the process that cared
  about it, and the test that asserted it had been vacuous for three phases.
  This one is nearer to D-0047 than to the other four: the claim was checkable
  from inside the artefact the whole time, in six lines of arithmetic, and
  nothing ever asked. **The frozen constants test could not have caught it**,
  and that is the part worth carrying: `FrozenConstants.TheCostModelsNumbers`
  pins `kWeightPreloadCycles` at 16.0 and says nothing about where the 16 is
  charged, so the accounting was never under any assertion at all.

- **The fix is a test, in the pattern P9 named.**
  `CostModel.TheWeightPreloadIsChargedOncePerFold` in
  `unittests/Simulator/CostModelTest.cpp` and
  `test_the_weight_preload_is_charged_once_per_fold` in
  `test/Python/test_cost_model_mirror.py` assert the per fold accounting **and
  assert it apart from the once per instruction accounting**, which is the half
  that matters: the two agree whenever there is exactly one fold, and every
  shape small enough to check by hand has exactly one fold. Both go red if a
  later phase changes the accounting, whether deliberately or by reverting to
  the model D-0045 described.

- **Rehearsed by injecting the defect D-0045 claimed was there.** The prediction
  was written first: pull `delta` out of the per tile divisor and add
  `kWeightPreloadCycles` once at the end of `gemmCharge`, and the new test goes
  red on the four multi fold cases while `FrozenConstants.TheCostModelsNumbers`
  stays **green**, because no constant moved. That is exactly what happened.
  The test named each shape and printed the difference: 16 cycles on `64 by 32
  by 16`, 64 on D-0045's `64 by 72 by 8`, and 2032 on the `16 by 256 by 120`
  tail of a fully connected layer, each of them `(folds - 1) * 16`. The two
  single fold cases stayed green, which is the reason the discriminating
  assertion is there. `test_the_mirror_reproduces_the_machines_own_numbers` went
  red in the same tree, because the machine moved and the Python mirror did not;
  the mirror's own copy of the per fold assertion stayed green, since it tests
  the mirror rather than the machine, and the mirror against machine test is
  what couples the two. Restored, tree clean.

- **What this changes about P13's brief.** P13 was handed a cost model change
  and the full declare then re-record sequence to run for it. **None of that
  sequence runs, because no charge moves.** No entry goes in
  `docs/BREAKING_CHANGES.md`, no baseline is re-recorded for this reason, and
  the pre-registered band of `p11-scalesim-divergence.md` is not re-versioned
  against new constants, because the constants and the accounting are both
  exactly what they were. Section 16.5's rule against retuning a model to match
  an external tool is what P11 obeyed when it left this open, and it is the same
  rule that says not to change the charge now on the strength of a diagnosis
  that does not survive being checked.

- **What is still open, and it is the real question D-0045 was reaching for.**
  The two tools disagree about the compute time of the same MAC count, widest on
  `dilated_stack` at 8.65 times and on `inception_block`'s 5 by 5 at 6.14, and
  in the other direction on the 1 by 1 convolutions where this project charges
  as much as 4.3 times what SCALE-Sim does. The dilation approximation already
  has its own term and its own second SCALE-Sim run, so it is accounted for
  separately and is not the answer. Whatever the mechanism is, it is not the
  weight preload, and the next phase to look at it should start by measuring the
  charge rather than by reading it.

### D-0049 the timing gap bound assumes the process had the CPU, and says so about a tracer but not about a busy machine

- **Found:** 2026-09-04, phase P13, by a single unexplained red in a full suite
  run, and then reproduced deliberately under load rather than left as a flake.
- **Status:** **open.** Reproduced, explained and **not fixed here**, because
  the fix is a change to a gate and the rule this project has about gates is
  that a red is not answered by widening the bound. The proposed fix is below
  and it is not a widening.

- **Reproduce.** Load the machine and run the test eight times:

  ```
  for i in $(seq 1 24); do ( while :; do :; done ) & done
  for run in $(seq 1 8); do
    python -m pytest \
      test/Python/test_benchmarks.py::test_the_opt_out_records_a_null_and_a_reason \
      -q -m 'slow or not slow'
  done
  ```

  **One red in eight under load; none in three on the idle machine**, and none
  in any of the four full suite runs this session took on an idle one. The
  failure:

  ```
  npu_frontend.pass_stats.PassStatisticsError: --mlir-timing reports
  Canonicalizer at 4.5000 ms and this project's instrumentation at 0.4496 ms, a
  gap of 4.0504 ms against a bound of 2.3000 ms, which is 0.0500 ms of display
  rounding plus 50% of MLIR's figure.
  ```

- **Which bound this is, because it is not the one P12 asked P13 to watch.**
  `cross_check_against_mlir_timing` has **two** bounds and they point in
  opposite directions. The **deficit** bound catches the instrumentation
  reading *above* MLIR, is derived from the print quantum, and is D-0043; that
  is the one whose margin narrowed across P11 and P12 at 0.1577, 0.1177 and
  0.1856 ms against 0.2000. **This is the other one**, the upper bound, which
  catches MLIR reading far *above* the instrumentation and is
  `half_ulp + 50 percent of MLIR's figure`. Nothing here is a fourth data point
  on D-0043's margin, and reading it as one would be reading the wrong number.

- **What is wrong, and the code already contains the argument.** The upper
  bound's premise is stated in its own message: the gap **is** the
  instrumentation's own operation walk, the one thing inside MLIR's window and
  outside this project's. `pass_stats.py` already knows that premise can fail
  and already refuses to check the bound when it does, for a tracer:

  > **It is not checked under a traced interpreter, and that is a precondition
  > rather than an exemption.** Under a tracer everything else in that window is
  > stretched too, so the gap becomes the walk plus whatever the tracer did, and
  > the bound stops measuring what it says.

  **A busy machine does the same thing for the same reason.** MLIR's timer is
  wall clock and brackets the whole pass, so when the process is descheduled
  mid pass that time lands inside MLIR's window; the instrumentation's own
  figure does not grow with it. The gap becomes the walk plus whatever the
  scheduler did, which is exactly the sentence above with one word changed.
  4.5000 ms for a canonicalization that this project measured at 0.4496 is not
  a canonicalization that took four milliseconds.

- **Where it matters, which is not this machine.** The test carries
  `@pytest.mark.slow` and CI's `pytest slow cells` step runs slow tests, on
  shared four vCPU runners. A developer machine with nothing on it is the least
  likely place for this to fire and CI is among the most likely, which is
  D-0037 and D-0040's shape again: a check whose behaviour depends on the
  machine, validated on the machine where it behaves.

- **The proposed fix, and it is a precondition rather than a wider bound.**
  Measure the compiling process's own CPU time against the wall clock across the
  invocation, and skip the **upper** bound when the ratio shows the process did
  not have the processor, exactly as it is already skipped under a tracer and
  with the same message. The deficit bound stays active in both cases, because
  its premise survives: MLIR's window contains this project's whatever the
  scheduler is doing in between. **What must not happen is
  `TIMING_GAP_FRACTION` moving from 0.5 to a number chosen to make this run
  green**, which would discard the only measurement the check exists to make.

- **What was done instead of fixing it.** It is recorded, reproduced with a
  written prediction, and handed to the flake governance of Section 17.9 at
  P15, which owns the quarantine marker with its owner and expiry fields. The
  one thing this entry adds beyond the reproduction is the discrimination: the
  test is not flaky, the bound is conditional, and the condition is not being
  checked.

- **A note on how it was nearly lost.** The first observation was a single red
  in a battery script that tailed three lines of output, so the message was
  gone before anybody read it and the session recorded it as unexplained.
  Capturing the whole failure is what turned a flake into an entry, and the
  cost of not doing it the first time was a second run of everything.

**A sixth observation, at P13's wiring commit, and it is on a different test.**
`test_the_run_fails_when_it_exceeds_its_budget` went red once in the CI shape
suite, on a machine whose one minute load average was above 3 from the runs
before it. **The same test passed in the `regression-baseline --check` sub run
minutes later on the same tree**, and passed five times out of five when the
load was allowed to fall to 0.34 first. It is `slow` marked, it drives a whole
model's cells through `run_benchmarks.main`, and each of those cells goes through
`cross_check_against_mlir_timing`, so it inherits this bound and the condition it
does not check.

**The failure text was lost to a script that tailed two lines**, which is the
same mistake this entry's own first paragraph records, made again by the session
that was writing the entry. The observation is recorded with that caveat rather
than with a message it does not have.

**What it adds to the entry**: the red is not a property of one test. Anything
that reaches this bound reaches it, and the population is every `slow` test that
runs a cell. That widens what a precondition at P15 has to cover and narrows
nothing.

**Two more, both on an idle machine, and they change the diagnosis.** The suite
re-record at the tree where tiling reaches it took three attempts, and the two
that failed were on a machine whose one minute load average was 0.01 and 0.03:

```
--mlir-timing reports CSE at 0.5000 ms and this project's instrumentation at
0.1896 ms, a gap of 0.3104 ms against a bound of 0.3000 ms
--mlir-timing reports SymbolDCE at 0.4000 ms and this project's instrumentation
at 0.1441 ms, a gap of 0.2559 ms against a bound of 0.2500 ms
```

**The busy machine explanation does not cover these.** Nothing was running, and
the same suite passed on the next attempt with a worst gap of 0.1041 ms. What
the two have in common is the **pass**: both are fast ones whose printed figure
is small, where the bound is small too, and both missed by a hair, 0.0104 and
0.0059 milliseconds.

**And there is an arithmetic observation that fits both exactly, recorded here
and deliberately not acted on.** The bound is `half_ulp + fraction * printed`,
which is 0.05 plus half of the figure MLIR **printed**. MLIR prints seconds to
four decimals, so a printed 0.4000 stands for a true value anywhere in
[0.3500, 0.4500), and the fraction is applied to the bottom of that interval
rather than to the top. The term the derivation drops is
`fraction * half_ulp`, which is **0.025 ms**, and **both idle machine reds are
inside it**: 0.0104 and 0.0059 are each less than 0.025.

**That is a candidate defect in the bound's derivation and not a licence to
widen it.** It is the same containment argument D-0043 used, applied to a term
that argument did not carry, and if it is right the bound should be
`half_ulp + fraction * (printed + half_ulp)`. **It is not changed here**, for
two reasons: a bound is a gate, and a phase that changed one while its own runs
were failing against it would be doing the thing this project's rules exist to
prevent, whatever the arithmetic said. It is an owner decision with the
arithmetic written down, and Section 17.9's flake governance at P15 is where it
belongs.

**Until then the practice is unchanged and it works**: run the measurement on a
machine that is idle, and if it goes red at this bound read the message, check
which of the two bounds fired, and run it again. Three attempts is what the P13
re-record took.

**Two more at the verification of the tiling checkpoint, and between them they
say the entry has a tooling problem as well as a bound problem.**

**The first** was a `bash scripts/regression-baseline.sh --check` started
immediately after a `build-ndebug` link, so the machine was draining rather than
idle. The pytest suite inside it reported **1084 passed and 1 failed** where the
tree has 1085 tests, and the check exited 1. Re-run once the machine was idle:
**1085 passed, no drift, exit 0**, and a standalone full pytest between the two
also reported 1085 passed. **Which test failed is not recoverable**, because
`--check` compares and prints suite *counts*: the drift line said
`suite pytest: passed 1085 -> 1084` and `failed 0 -> 1`, and the summary that
follows every red says an optimization that moves a cycle count must not move
silently, which is the wrong sentence for this red and names nothing that moved.

**The second** was a plain full pytest run at `364d803` on a machine whose one
minute load average was 0.16 and whose fifteen minute average was 2.86, so it was
draining in the same way. Same shape: **1084 passed, 1 failed**. This time the
name survived, because pytest prints a short summary:
`test_a_rerun_reproduces_the_external_fields_too`, which drives a whole model's
cells through `run_benchmarks.main` and therefore reaches this bound once per
cell. **The message did not survive**, because the battery tailed four lines of
`pytest -q`.

**Idle it does not reproduce, under load it does.** Three runs of that test alone
with the load at 0.58 and falling: green, 47 seconds each. Four runs under this
entry's own twenty four busy loops: **one red in four**, and it is this bound in
the upper direction:

```
--mlir-timing reports NPUFuseOps at 8.2000 ms and this project's instrumentation
at 3.8351 ms, a gap of 4.3649 ms against a bound of 4.1500 ms, which is 0.0500 ms
of display rounding plus 50% of MLIR's figure.
```

**So the population is confirmed again and the diagnosis is unchanged**: any
`slow` test that runs a cell reaches this bound, the condition the bound assumes
is not checked, and the fix is the precondition above rather than a wider number.

**What did change here is the tooling, and it is the third time this entry has
recorded a lost failure text.** The first observation lost its message to a
script that tailed three lines; the sixth lost its message to a script that
tailed two; this one lost its message to a battery that tailed four, and the
`--check` sighting lost the test's **name** as well, to a comparison that carries
only counts. Being careful has now failed four times, so
`scripts/regression_baseline.py` records the identifier of every test that failed
in each suite, prints them beside any suite count that moved, and ends a red run
by naming what moved rather than always naming a cycle count. **No bound, count
or comparison moved with it**; what changed is what a reader of the log is told.

**The change was rehearsed against a deliberately failing test before it was
committed, and the rehearsal found a fault in the change.** The prediction,
written first, was three drift lines and a final line naming a test suite. The
run wrote ten lines and ended with **"10 test suites moved"** where one had: the
summary was counting drift **lines**, and one red suite writes a line per moved
count, a line naming the tests that failed, and a line per test added. It counts
distinct subjects now, and
`test_the_summary_counts_subjects_and_not_lines` pins the case that was wrong.
Re-run after the fix, the same injection gives

```
regression-baseline: FAIL. one test suite moved. A suite that moved is a test
that changed its answer, and the identifiers printed above are which ones. Fix
the test or the code; a baseline is never re-recorded around a red suite.
```

with the failing test named a line above it, and exit 1. **The tree was restored
and `git status` is clean of it.**

**The first run of the new field caught a red nobody had aimed it at, and it was
one of this entry's own.** Beside the injected failure it named
`test_the_run_fails_when_it_exceeds_its_budget`, which is the test the sixth
observation above records and whose message was lost the first time it went red.
That is the field doing the one job it was added for, on its first run, before
anybody went looking.

**Four more inside the same checkpoint's verification, all of them inside full
suite runs on a machine still draining from the run before it, and none of them
reproducible alone.** Two were
`test_a_rerun_reproduces_the_external_fields_too` and two were
`test_the_run_fails_when_it_exceeds_its_budget`, which are the two tests this
entry already names. The first was run alone twice over, three times each, and
was green all six times at 47 seconds a run.

**The fourth is worth its own paragraph because of where it landed.** It went
red inside `bash scripts/regression-baseline.sh`, the **record** rather than the
check, and the script refused to call that baseline good:

```
regression-baseline: WARNING, the baseline was recorded with failing suites:
{'pytest': ['test.Python.test_benchmarks::test_the_run_fails_when_it_exceeds_its_budget']}
```

**That is the field this entry's tooling half added, printing a name in the one
place where not having it would have been worst.** A baseline recorded from a
red tree records what is broken as if it were correct, and before the change
that warning read `{'pytest': 1}`. The baseline was recorded again after waiting
for the one **and** five minute load averages to fall, and the second record is
the committed one.

**So the practice gets one more line, and it is about which average to read.**
The one minute figure fell below 0.3 within a minute of the suite finishing and
the machine was not idle: the five minute average was still above 2. Waiting on
the one minute number alone is what three of these four reds have in common.

### D-0056 tiling is expressible now and is not always an improvement, and no rule inside the pass separates the two

- **Found:** 2026-09-05, phase P13, immediately after the D-0052 fix, by
  compiling all 168 cells of the suite at the wired tree rather than by
  reasoning about one.
- **Status:** **resolved 2026-09-05, and the answer was in the allocator rather
  than in the tiling pass.** The cell that would not place is placed now, every
  one of the 168 compiles, and the compiler half of D-0052 is in. No
  discriminator was written, because there was nothing to discriminate: the
  allocator was refusing a legal spill.

- **The diagnosis, which is the part worth keeping.** The allocator's failure
  said "no buffer live across the pressure peak can be spilled" and stopped
  there, so the first thing this session did was make it say **why**, per
  candidate. `spillRefusal` now returns the rule that refused a buffer and the
  failure prints one line per candidate. On the cell in question:

  ```
  The peak is at operation 37 and the buffers live across it are:
    2048 bytes, live [0, 65], 1 uses after the peak: refused, a view is taken
      of it, and a reload cannot serve a view
    2048 bytes, live [19, 53], 0 uses after the peak: refused, a view is taken
      of it, and a reload cannot serve a view
    1024 bytes, live [34, 41], 1 uses after the peak: refused, it has already
      been spilled
    2304 bytes, live [35, 39], 1 uses after the peak: refused, it is itself a
      reload
    32 bytes, live [37, 39], 1 uses after the peak: refused, it is itself a
      reload
  ```

  **The first line is the residual and it does have a view user**, which is what
  the hypothesis that it had none got wrong. The residual is the block's input,
  and it is also the first convolution's input, so the tiling pass takes a
  `memref.subview` of it per tile. Under the per slice convention a slice of a
  **scratchpad** value is a view and no transfer, so the producer stays whole
  resident as the subview base, and being a subview base is exactly what the old
  spill rule refused.

  **So tiling pinned that buffer twice over**: whole resident because the slices
  are views of it, and unspillable because it has view users.

- **The fix is in the rule that was wider than its reason.** `spill` rewrites a
  buffer's later uses onto the reload with `replaceUsesOfWith`, and a view's use
  of the buffer is its source operand, so the same call re-bases a view without
  knowing it is one. What a reload genuinely cannot serve is a view that is
  **written through**: the write would land in the reload and be lost. So the
  rule is now that narrower one, a direct view of the allocation is recorded as
  a reader, and `viewWrittenThrough` replaces `hasViewUser`. The cell places
  with one spill at a peak of 6144 bytes, which is **lower than the 6432 the
  untiled program needs**.

- **What tiling then costs and buys, over the whole suite, at the tight
  budgets.** 31 cells move and **not one default budget cell moves**:

  | Cell | before | after |
  |---|---|---|
  | `inception_block` | 3799.0 cycles, 3 spills, 21936 DRAM bytes | **3395.0, 0 spills, 12720** |
  | `resnet_block` | 17 instructions, 2018.0 cycles, 14944 bytes | **21, 2660.0, 19040** |
  | `conv_bn_relu_stack` ablate `npu-fuse-ops` | 1160.5 cycles | 1572.5 |
  | `lenet` ablate `npu-fuse-ops` | 17766.25 cycles | 20617.25 |

  **Tiling helps one model and costs four**, and both directions are the
  measurement rather than a defect. `inception_block` loses all three spills and
  42 percent of its DRAM traffic; `resnet_block` gains four instructions and 642
  cycles for a peak it did not need to lower. That is the trade Section 13.3
  exists to quantify, arriving as a table rather than as an argument.

- **What the fix made possible.** With region scoped coverage on the DRAM side,
  `-npu-tile-to-scratchpad` can tile an operation whose result another operation
  reads: the tiles store into a spill slot, the lowering brings the assembly back
  on chip in one transfer, and checks 8 and 9 accept it. Every one of the 168
  cells encodes and runs except one.

- **What it costs, measured, at the tight budgets.** Peak scratchpad bytes and
  spill count, with the tiling pass present against ablated:

  | Cell | with tiling | tiling ablated |
  |---|---|---|
  | `lenet` ablate `npu-fuse-ops` | 194200, 0 spills | 194560, 0 spills |
  | `conv_bn_relu_stack` ablate `npu-fuse-ops` | **4640**, 0 spills | 6432, 0 spills |
  | `inception_block`, both | 6144, **0 spills** | 6144, 3 spills |
  | `lenet_batched` ablate `npu-fuse-ops` | 199840, 0 spills | 200800, 0 spills |
  | `resnet_block` ablate `npu-fuse-ops` | **does not allocate** | 6432, 1 spill |

  **Four wins and one program that stops existing.** The 28 percent peak
  reduction on `conv_bn_relu_stack` and the three spills tiling removes from
  `inception_block` are the first evidence in this project that tiling buys
  anything on a real model. The `resnet_block` row is the same change taking a
  cell away.

- **Why that one cell.** The residual keeps the block's input resident across
  both convolutions, so tiling the second one adds the tile buffers on top of a
  2048 byte activation it does not remove, and the assembly comes back whole on
  top of that. The allocator refuses at a sweep line peak of 7456 bytes against
  a budget of 6464:

  ```
  the scratchpad budget of 6464 bytes is too small: this buffer of 1024 bytes
  could not be placed below offset 6400 in @main, and no buffer live across the
  pressure peak can be spilled. The sweep line peak is 7456 bytes
  ```

- **Two rules were tried and measured, and neither separates the cases.**

  - **Charge the assembly's re-entry to the search's budget**, so a tile may
    spend `budget - wholeResult`. The search answered with smaller tiles rather
    than declining, and the same cell failed with a 256 byte buffer unplaced
    instead of a 1024 byte one.
  - **Require the tiling to be an improvement**, `tilePeak + reentry <=
    untiledWorkingSet`. It **declined `inception_block`**, which was one of the
    wins, and **still admitted the `resnet_block` case**, which was the loss. It
    is both too strict and too weak, which is what a wrong discriminator looks
    like.

- **Why no rule inside the pass can do it, which is the transferable part.** The
  quantity that decides is the **program's** sweep line peak, and the tiling
  pass sees one operation. On `resnet_block` the deciding byte is an activation
  that belongs to a different operation and is live for a reason, the residual,
  that the tiled operation has no view of. Section 13.2 sizes a tile's working
  set against the budget, which is the right unit for choosing **between**
  tilings and the wrong one for choosing **whether** to tile.

- **What P13 did instead.** Kept the validator fix, which is correct on its own
  and completes the version 2 declaration, and left `-npu-tile-to-scratchpad`
  declining unless the assembled result is only returned. That is the tree that
  compiles all 168 cells, and it leaves the four wins on the table, which is
  recorded here rather than quietly forgone.

- **The two rules this entry recorded as failures stay recorded**, and the
  reason they failed is now clear: both were trying to discriminate cases that
  did not need discriminating. Section 13.2's own trigger, tile when the working
  set exceeds the budget, is what the pass does, and the allocator decides what
  the program costs.

- **The mechanism, which is the transferable part.** Under the per slice
  convention a slice of a **DRAM** value becomes a transfer and a slice of a
  **scratchpad** value becomes a view. So tiling relieves the operand that lives
  in DRAM, an argument or a DRAM assembly, and does not relieve an on chip
  producer, which stays whole resident as the subview base. That is why
  `conv_bn_relu_stack` wins, where the tiled convolution reads an argument, and
  why `resnet_block`'s second convolution does not, where it reads the previous
  layer's activation. The sentence is in `docs/PASSES.md` beside the pass and in
  `docs/NUMBERS.md` beside the table.

- **Two follow ups, with this evidence behind them and out of P13's budget.** A
  tiling pass that consults the allocator, tiling and undoing the tiling when
  the placement does not improve; and a pass that tiles a **chain** rather than
  an operation, so the consumer reads slices and the assembly never comes back
  whole, which is the arrangement `docs/PHASE_STATE.md` measured at 4224 bytes
  against 1728.

- **What this says about Section 13.3.** The experiment's tiling arm has a
  subject now: these five cells are exactly the population where tiling changes
  something, and four of the five say it helps. The arm can be run over them
  with the pass forced on, and it has to report the fifth as a program the
  arrangement cannot place rather than as a slower one.

### D-0057 the roofline walk drops an operand whose type carries a strided offset, and shifts every operand after it

- **Found:** 2026-09-05, phase P13, by the first tiled program reaching
  `experiments/roofline.py`. It arrived as an `IndexError` and it could as
  easily have arrived as a wrong number.
- **Status:** **fixed**, in the commit that lands the compiler half of D-0052.

- **Reproduce.** Any tiled convolution whose second tile does not start at its
  parent's first byte:

  ```
  python experiments/run_benchmarks.py --models resnet_block --force
  ```

  ```
  File "python/npu_frontend/npuisa_walk.py", line 299, in _charge
    kernel_height = weights.shape[2]
  IndexError: tuple index out of range
  ```

- **The mechanism.** `npuisa_walk` reads operand types out of the printed IR
  with one regular expression, and its strided branch was
  `strided<\[(?P<strides>[^\]]*)\]>`, which requires the closing `>` right
  after the stride list. A view that starts at its parent's first byte prints as
  `strided<[512, 64, 8, 1]>` and matches; **a view that does not prints as
  `strided<[512, 64, 8, 1], offset: 24>` and does not**. A tiled operation
  produces one of each: the first tile starts at the base and every later tile
  does not.

- **And the pattern failing is not the defect. The silence is.** `finditer` does
  not raise on a type it cannot match, it yields one fewer, so the operand list
  came out one short and every operand after the unmatched one moved down a
  place. On a convolution that is an `IndexError`, because `weights.shape[2]`
  runs off a rank 1 bias. **On a matrix multiply it would have been a wrong
  reduction extent and a wrong charge, with nothing to say so**, and on an
  elementwise operation, which takes its extents from the result, nothing at all
  would have gone wrong until somebody read the per layer table.

- **The fix is two things and the second is the one that matters.** The pattern
  accepts an optional `offset:`, and `_checkOperandCount` asserts that the
  walker read one type per operand, comparing against the names on the left of
  the clause's colon. A type this walker cannot match is now a `WalkError`
  naming the operation rather than a list that quietly lost an entry.

- **The shape.** A parser whose failure mode is to return less rather than to
  refuse, feeding an index. It is D-0032's shape, a value arriving through a
  channel that loses information, and this project's most repeated one.

### D-0058 the walk does not know the asynchronous transfer forms, and asks which direction a transfer goes by comparing against one name

- **Found:** 2026-09-06, phase P13, by the first compiled program that contains
  an `npuisa.dma_load_async`, which is the first one `-npu-double-buffer` fired
  on. It arrived in four stages and the last one is the interesting one.
- **Status:** **fixed**, in the commit that makes the pass fire.

- **Reproduce.** Any model at `-O2` once the pass hoists a transfer:

  ```
  python experiments/run_benchmarks.py --models lenet --force
  ```

- **The four stages, because each one hid the next.**

  1. `TRANSFER_OPS` held `dma_load` and `dma_store` only, so the walk took the
     asynchronous form down the compute branch and refused it for having no
     `ins`/`outs` clause. That is the right shape of failure and it is where the
     entry would have ended if the walk had stopped there.
  2. `npuisa.await` is not an executed instruction, and the encoder says so by
     listing it among the operations that carry none. The walk had no such list
     entry for it, so it was refused as unknown. It is skipped now rather than
     charged zero, because **the walk's positions are the machine's instruction
     indices** and an operation charged zero still occupies one.
  3. The dataflow half reads a transfer's two values out of the printed text,
     and an asynchronous transfer prints a token result as well, so it counted
     three values where a transfer has two. The result is stripped by the
     assignment it is written with rather than by dropping the first value, so a
     transfer that genuinely gained an operand still reaches the count and is
     refused there.
  4. **And then the walk ran, agreed with nothing, and said so.** Four places
     asked which direction a transfer goes by comparing the mnemonic against the
     string `dma_load`, so every prefetch was counted as a store: its bytes
     landed in `dram_bytes_written` instead of `dram_bytes_read`, and its buffer
     went into the consumed side of the layer graph instead of the produced
     side.

- **The number, and the check that caught it.** `check_against_result` compares
  the walk's totals against the simulator's for the same cell and refuses a
  disagreement rather than reporting a per layer table derived from one:

  ```
  the walk of lenet-O2-default-n1-fp32-normal disagrees with the numbers the
  simulator recorded for the same cell:
    dram_bytes_read: the walk says 249040, the cell says 249960
  ```

  920 bytes, which is the four transfers `-npu-double-buffer` prefetches on that
  cell. **The simulator's figure did not move**, which is what the declaration in
  `docs/BREAKING_CHANGES.md` predicted; what moved was the walk's ability to
  read the program.

- **The shape, and it is a different one from D-0057's.** D-0057 was a parser
  that returned less rather than refusing. Stages 1 to 3 here are that shape
  again and each one refused loudly, which is the parser doing its job. **Stage 4
  is the one worth the entry**: nothing was missing, nothing was malformed, and
  four independent comparisons against a string literal agreed with each other
  and with nothing else. A set per direction is one place to add a form to, and
  `test_the_walker_reads_the_asynchronous_transfer_forms` is what makes the next
  form a red rather than a wrong number.

- **What it says about the totals check.** The comparison against the
  simulator's own figures is the only reason stage 4 was found at all: every
  stage before it was a refusal, and stage 4 was a plausible number. Section
  16.4's rule that an absent number must not look like a zero has a sibling here,
  which is that a derived number must be checked against the thing it is derived
  from.

### D-0050 the binary format cannot express a buffer written in pieces, so a tiled program cannot be encoded

- **Found:** 2026-09-05, phase P13, by trying to encode a tiled program rather
  than by reading the format. The four things it took are below and each was a
  separate refusal.
- **Status:** **open, and escalated rather than fixed.** The fix needs a
  `Program::kVersion` bump, which reseeds the fuzz corpus and re-records the
  binary stability test, in the phase immediately before the one whose gate is
  written around that constant not moving. That makes it an owner decision
  rather than a phase's call, and P13 stopped at it deliberately.

- **Reproduce, and the order matters because each refusal hides the next.**

  1. A `memref.subview` of a DRAM argument, as the source of a `dma_load`,
     **parses, verifies and allocates**. `npu-translate` then refuses it:

     ```
     error: this DRAM buffer has no address in the DRAM map. The map holds the
     function's arguments, the npuisa.const results, and the allocator's
     npuisa.spill_slot allocations, and nothing else may live off chip
     ```

     That one is small and is not the problem. `dramAddressOf` is a map lookup
     while `scratchpadAddressOf` walks the view chain through
     `npuisa::computeBufferRange` and returns a base and an offset. Teaching the
     DRAM side the same walk is the change that was authorised, and it needs no
     format change: `Operand` already carries `address`, `shape` **and a stride
     per dimension**, so a sub region is `base + byteOffset` with the parent's
     strides, and `addressedByteSpan` already computes the span of a
     non contiguous view.

  2. **A tile writes into a sub region of a larger buffer, and the result side
     of an instruction has no strides.** `Instruction` carries `resultSpace`,
     `resultElementType`, `resultAddress` and `resultShape`, and no
     `resultStrides`. `FunctionEncoder::setResult` builds a full `Operand`,
     strides included, and then copies four of its five fields. So a strided
     write is not representable, and every spatially tiled convolution needs
     one.

  3. **Deeper, and this is the finding: the validation model assumes a buffer is
     written whole by one instruction.** ISA checks 8 and 9,
     `operand-defined` and `operand-extent`, ask whether a consumer's need fits
     "the element count actually written to the buffer it reads". A tiled
     program writes one buffer in pieces by construction, so the count at the
     base address is one tile's and the consumer wants all of them:

     ```
     error: the encoder produced a program that does not validate:
     operand-extent: operand 0 reads 2048 bytes from 0 and the buffer written
     there ends at 512 (instruction 3)
     ```

  4. **It is not fixed by strides alone**, which is the measurement that settles
     the scope. Channel tiling at batch 1 produces a **contiguous** sub region,
     because the channel axis is dimension 1 and everything under it is whole,
     so the strides a tile carries differ from the contiguous ones only on a
     dimension of extent one. That case needs no `resultStrides` at all, and it
     is refused anyway, by the same check, at 1024 bytes written against 2048
     read. **So the blocking constraint is the write model and not the layout.**

- **What is right about the current behaviour, and it is worth saying.** Nothing
  miscompiles. The encoder's own validator catches the inconsistency and
  `npu-translate` prints `this is a defect in the encoder rather than in the
  input, and no file has been written`. A format that could not express this and
  emitted a wrong program quietly would be far worse than one that refuses.

- **Why it is an owner level conflict rather than a phase's decision.** Three
  documents disagree once this is known.

  - **The format's own claim is narrower than it first looks, and it is quoted
    rather than paraphrased here, because overstating a conflict is the exact
    mistake D-0048 was about.** `Program.h` says the element types are present
    from version one "together with `requantMultiplier` and `requantShift`, and
    those specific fields **and nothing broader** are what let Phase P14 land
    without bumping `kVersion`". So the format does **not** promise that version
    1 carries every field any later phase might need. It promises P14's fields
    specifically, and about those it is right.
  - **P14's gate requires `Program::kVersion` unmoved**, with
    `test_binary_stability` green to prove it, on the grounds that the
    requantization fields have been present since version 1. A P13 bump would
    not contradict that clause, because P14 would still move nothing. What it
    would do is change the baseline the clause is measured against, and reseed
    the fuzz corpus and re-record the binary stability test inside a phase whose
    own gate says the goldens are byte identical.
  - Checks 8 and 9 are **declared** ISA checks in
    `include/NPU/Encoding/NPUISADescription.td`, numbered, and mirrored into
    `docs/ISA_MANUAL.md` and `docs/ISA_OPCODES.json` with
    `scripts/check-isa-staleness.sh` keeping the three in step. Changing what
    they mean is changing the declared ISA, not an implementation detail, and
    the fuzz corpus is seeded against the current one.

- **What a fix would have to be**, recorded so the decision has something
  concrete to weigh rather than a direction.

  - `resultStrides` on `Instruction`, written and read symmetrically with the
    operand strides that already exist, and `setResult` keeping the fifth field
    it currently drops.
  - `operand-defined` and `operand-extent` tracking **written ranges** per
    buffer rather than a single count per address, so that N disjoint writes
    covering a buffer satisfy a consumer that reads all of it. That is strictly
    more precise than the present rule and would still refuse the reshape case
    this file already records, where a short reshape writes fewer elements than
    its consumer reads.
  - A `kVersion` bump, the fuzz corpus reseeded, and `test_binary_stability`
    re-recorded against the new version.

- **What P13 did instead.** Stopped. The tiling pass stays implemented and in no
  `-O` level, the lowering patterns are not written, and no `kVersion` moved.
  Writing the patterns without the write model would have produced a compiler
  that emits programs the encoder refuses, which is a worse state than one that
  does not emit them.
### D-0051 `-cse` merges the tiling destination with every other destination of its shape

- **Found:** 2026-09-05, phase P13, by wiring `-npu-tile-to-scratchpad` into
  `-O2` and running the suite, rather than by reading either pass.
- **Status:** **fixed**, in the same commit that wired the pass in.
  `applyTiling` builds the assembled result into a fresh `tensor.empty` rather
  than into the destination the untiled operation had.

- **The mechanism, which is two correct passes and one shared value.** At `-O2`
  the pipeline runs `-cse` before the tiling pass, and `tensor.empty` is pure
  with no operands, so CSE merges every `tensor.empty` of the same type in a
  function into one value. That is CSE doing its job. The lowering decides
  whether a `tensor.empty` is a **DRAM assembly buffer** by asking whether any
  tile is inserted into it, in `EmptyOpLowering::isAssemblyBuffer`, and that
  question is asked of the value. So a destination the tiling pass assembles
  into is also, in general, the destination of every other operation in the
  function with that result shape, and the answer reaches all of them.

- **What that produces.** Every operation sharing the value is given a DRAM
  destination instead of a scratchpad one, which is a compute instruction
  writing off chip. On `resnet_block` at its tight budget, in the first program
  of the suite where tiling fired, four unrelated operations shared the value.

- **The fix, and it restores rather than invents.** The assembled result is
  built into a `tensor.empty` this pass creates, at the same type. That is what
  the untiled program had before `-cse` merged the destinations, so the
  aliasing property the pass depends on is the one the program started with. The
  orphaned original is erased when the rewrite leaves it with no reader, because
  Section 12 puts the two canonicalizations around fusion and there is none
  between this pass and the lowering, so a dead `tensor.empty` reaching the
  conversion becomes a scratchpad allocation for a value nothing writes and
  nothing reads.

- **The reproduction is recorded as it was found and cannot be run at the
  current tip, and saying so is the point.** D-0052 landed in the same commit
  and makes the tiling pass decline any operation whose assembled result is read
  by another operation, which is exactly the shape `resnet_block` had. Nothing
  in the suite now reaches this path. A two operation program that shares a
  destination and tiles was written to reproduce it in the small, and it does
  **not** fail: `EmptyOpLowering`'s out parameter special case absorbs the
  shared value when the assembly is returned, which is the only shape D-0052
  leaves. So the guard below is kept without a live reproduction, and this entry
  says that rather than implying one exists.

  ```
  npu-opt <model>.mlir --pass-pipeline='builtin.module(npu-O2{budget=6464})'
  ```

- **Why it is kept anyway.** The classification is value based and `-cse` makes
  the value shared; the fix costs one `tensor.empty` that the conversion turns
  into the allocation the assembly needed regardless. An unguarded assumption
  here is worse than a guard whose failure the current suite cannot reach, which
  is the same reading `docs/PHASE_STATE.md` gives the two uncovered decline paths
  in the tiling interface.

- **The shape it shares with earlier entries.** D-0034 was two operations
  sharing one destination and therefore one buffer. This is that again, one
  level up: not two operations the frontend wrote against one destination, but
  every operation of a shape, merged by a pass whose merging is correct, read by
  a later pass that took the value's identity to mean something about its
  ownership.

### D-0052 a tiled result assembled in DRAM cannot be read back, so the tiling pass declines to produce one

- **Found:** 2026-09-05, phase P13, by wiring the three passes into `-O2` and
  running the suite. The first tiled program the suite produced did not encode.
- **Status:** **owner decided 2026-09-05, and the fix follows.** The decision is
  **region scoped coverage on the DRAM side, with no `kVersion` bump**, and
  `docs/BREAKING_CHANGES.md` carries the declaration written before the commit
  that causes it.

  The rule: checks 8 and 9 keep their present meaning on the scratchpad, where
  buffers have no identity and the no merge rule is the only way to catch an
  over read into the buffer next door. On the **DRAM** side, for a read whose
  address lies inside a **declared spill slot**, the validator tracks exact byte
  coverage of every write into that slot, strided writes run by run, and accepts
  the read when every byte it addresses lies inside that one slot and every one
  of those bytes has been written. A read that reaches into the next slot is
  refused for leaving its region; a read of interior bytes nothing wrote is
  refused for reading what nothing wrote. Inputs and constants stay defined
  whole; outputs stay never read.

  **That also closes the count against reach asymmetry this entry measured**, and
  it closes it **on the DRAM spill slot side only**: a strided write there is
  recorded by the bytes it actually touches rather than by its element count laid
  down as one contiguous run. The scratchpad side records what it always did.

  **No version bump**, because no encoded byte moves. Version 2 was declared so
  that a buffer could be written in pieces, and its own declaration promised
  checks 8 and 9 would move to written ranges per buffer; only the format half
  landed, and this is the other half of that decision rather than a new one.
  `test_binary_stability` is untouched and the corpus is not reseeded. Corpus
  seeds can change **verdict**, which is the declared effect and is listed seed
  by seed.

- **Reproduce.** At the tree where the three passes are in `-O2` and the pass
  did not yet decline:

  ```
  python experiments/run_benchmarks.py --models resnet_block --force
  ```

  ```
  npu-translate: error: the encoder produced a program that does not validate:
  operand-extent: operand 0 reads 2048 bytes from 10944 and the buffer written
  there ends at 11968 (instruction 14)
  ```

  Instruction 14 is the `npuisa.dma_load` that brings the assembled convolution
  result back on chip for the `npuisa.mul` that reads it. The assembly is 2048
  bytes and was written by two `npuisa.dma_store`s of 1024 bytes each.

- **Why it is not a bug in the assembly decision.** `docs/PHASE_STATE.md`
  records the choice to assemble a tiled result in DRAM rather than in the
  scratchpad, and gives as one reason that "nothing is ever written in pieces
  and read whole". **That sentence is true of the tiles and false of the
  consumer**, and the gap between the two is this entry. The decision assumed
  the next layer loads the slices it needs. The next layer is not tiled, so it
  loads the whole value, and `WrittenSpans` deliberately does not merge adjacent
  spans, so a read that spans two of the writes is refused by `operand-extent`.
  Merging them is precisely the relaxation D-0050 records and declines.

- **The measurement that settles the scope, and it is the useful part.** The
  refusal is not about DRAM against scratchpad and not about strides:

  - A **matching** tiled consumer does not help either. A tile of a `1x8x8x8`
    result over rows is `1x8x4x8` with the parent's strides, whose addressed
    span is 1920 bytes while the write recorded 1024, the element count. The
    write side records `resultByteSize`, the count, and the read side computes
    `addressedByteSpan`, the reach. For a contiguous buffer they agree and for a
    strided tile they do not.
  - A **scratchpad** assembly is refused by the same rule, which is what
    `test/Encoding/tiled-assembly-in-scratchpad.mlir` already records.
  - The **one** shape that encodes is an assembly nothing reads: a
    `tensor.empty` whose insert chain reaches `func.return` is mapped straight
    to the out parameter, the tiles are stored into the output region, and an
    output region is never read.
    **`test/Encoding/tiled-result-returned.mlir` is that case end to end**, from
    the tensor level through the level, the encoder and the disassembler, and it
    is the permission `tiled-assembly-in-scratchpad.mlir` is the refusal for. The
    disassembly is one load and one store per tile and **no load of the assembly
    back**, and the tiled program's scratchpad is 4608 bytes against an untiled
    working set of 6400.

- **So the rule the pass now applies is exactly the shape that is expressible**:
  tile an operation over budget when every user of its result is `func.return`,
  and otherwise decline with a remark naming this entry. Declining is Section
  13.2's own answer to a tile that is not expressible, and the allocator's
  spilling is the fallback. It is counted in `declined` rather than being
  silent.

- **What it costs, measured rather than estimated.** At `-O2` on this suite, at
  both budgets, on all seven models: **nothing tiles**. Before the decline rule,
  `resnet_block` tiled one convolution at its tight budget and `inception_block`
  tiled two, and all three of those programs were refused by the encoder. So the
  cost of the rule is not a slower compiler, it is that Section 13.3's tiling
  arm has no subject inside the suite at `-O2` until either a consumer chain
  tiles with its producer or the ISA can express the read.

- **What a fix would have to be**, which is D-0050's list unchanged, plus the
  observation this entry adds: the write side would also have to record the
  reach rather than the count for a strided result, or the read side the count,
  because today the two sides of the same buffer are measured differently.
  **Recording the reach as written would be a widening of a declared check** and
  is not something a phase may do.

- **What is right about the current behaviour.** Nothing miscompiles and nothing
  is silent. The encoder refused before the decline rule and the pass declines
  after it, with a remark that names the reason and the entry.

### D-0053 an argument whose every use is a whole value slice is never loaded, and the conversion then folds the slice away

- **Found:** 2026-09-05, phase P13, while building a reproduction for D-0051.
  Not by the suite, which does not reach it.
- **Status:** **fixed**, in the wiring commit.

- **The mechanism.** `FuncOpLowering` decides whether to load a function
  argument whole by asking whether every use of it is a slice, on the stated
  reasoning that an argument read only through slices should not also be
  transferred whole. `getTiledImplementation` slices **every** operand of the
  operation it tiles, including the ones the tiling did not split, so a
  convolution tiled over its output rows asks for a `tensor.extract_slice` of
  the whole filter at full extent. That is a slice by type and not by content,
  and the dialect conversion driver folds an identity `tensor.extract_slice`
  away before any pattern sees it. The argument is therefore never loaded and
  the folded slice hands the compute instruction the DRAM buffer directly.

- **Reproduce.** A convolution whose filter is a function argument rather than a
  constant, tiled:

  ```
  npu-opt shared-empty.mlir --pass-pipeline='builtin.module(npu-O2{budget=6464})'
  ```

  ```
  error: 'npuisa.conv2d' op operand #1 must be a statically shaped memref in the
  Scratchpad memory space, but got 'memref<8x8x3x3xf32, #npu.dram>'
  ```

- **Why the suite never saw it.** Every convolution filter and every matmul
  right hand side in the seven models is an `npu.constant`, and
  `ConstantOpLowering` gives a constant its own scratchpad buffer and one load.
  The hole is reachable only by a model whose weights arrive as arguments, which
  is a shape the ONNX importer can produce and this suite happens not to.

- **The fix.** A use is a slice use only when it is a **proper** sub region,
  which is asked by comparing the slice's type against the argument's. An
  identity slice is the whole value and counts as an ordinary read, so the
  argument is loaded and every consumer resolves to the resident copy, which is
  Section 8's one load per DRAM value entering the scratchpad unchanged.

- **The shape.** A predicate asked before a fold that changes the thing being
  predicated on. The answer was right about the IR in front of it and wrong
  about the IR the next stage would see, which is D-0035's shape from the other
  direction and is why the fix is a sharper question rather than a later one.

### D-0054 `-npu-double-buffer` fires on nothing this compiler emits, so its ablation row is a zero about the pair rather than about the pass

- **Found:** 2026-09-05, phase P13, by reading the pass statistics of the wired
  level rather than by a failure. `prefetched` is 0 and `not-hoisted` is every
  transfer, on all seven models at both budgets.
- **Status:** **fixed, in two commits and on both halves.** The allocator half,
  which is what actually produced the refused programs, went in first and moved
  nothing, because the pass fired on nothing at that tip. The pass half is the
  budget aware hoist below: `npuisa::ConstOp` joins the prologue and the pass
  declines a prefetch whose destination would not place, so the pass fires and
  the frozen tight budgets do not move.

- **The two reasons, and neither of them is the overlap being worthless.**

  1. **Every argument load is in the entry block, consecutively.**
     `FuncOpLowering` loads every argument it reads at the top of the function,
     so the transfers are adjacent and the hoist stops at another transfer. That
     stop is correct and the pass says why: both are charged to the same DMA
     port, so lifting a load above a load moves work along a saturated timeline
     and hides nothing.
  2. **A constant's load does have a computation before it, and is declined for
     a different reason.** `prologueOf` collects the operations a transfer may
     take with it and admits `memref::AllocOp` and `memref::SubViewOp` only, so
     an `npuisa.const` cannot move with the load that reads it, and
     `hoistIsDominanceSafe` then refuses a hoist that would leave the load's own
     source defined after it. A constant is the one transfer in these programs
     that sits behind a computation, and it is the one the prologue cannot
     carry.

- **Why this is worth an entry rather than a line in a table.** The ablation row
  for `-npu-double-buffer` is zero on every model at both budgets, and
  `docs/PASSES.md` already carries a measured reason for a zero: on a hand
  written tiled convolution the pass fires, the instruction stream genuinely
  changes, and no cycle moves, because a tiled program is DMA bound. **That
  reason is true and is not the reason the suite's row is zero.** The suite's
  row is zero because the pass fires on nothing at all. Two different zeros,
  reported identically, which is the P10 `-canonicalize` finding in a third
  place.

- **What is right about the current behaviour.** The statistic is the thing that
  makes this visible rather than silent: `not-hoisted` counts every transfer the
  pass looked at and declined, so a pass that ran and answered no reads
  differently from a pass that was not in the pipeline. Section 19.0 asks for
  exactly that separation, and it is the reason this was found by reading the
  numbers rather than by a fault.

- **What a fix would be, and it was tried on 2026-09-05.** Admitting
  `npuisa::ConstOp` to the prologue is the obvious change: a constant is a pure
  definition whose position carries no meaning beyond the live range it starts,
  exactly as an allocation's does. It was written, built and run, and it
  produced programs the `npuisa` verifier rejects:

  ```
  error: 'npuisa.dma_load_async' op the operation npuisa.dma_store lies between
  this asynchronous transfer and its npuisa.await and accesses memory
  overlapping the destination buffer, which is the race the token exists to
  prevent
  ```

  The entry then said the pass's hoist safety analysis must be weaker than the
  verifier that checks its output, and named measuring the divergence as the
  next thing to do.

- **The divergence was measured, and there is none. The pass was not the one at
  fault.** The probe was re-run on `lenet_batched-n1` at its tight budget of
  200832 with the IR dumped after `-npu-double-buffer`, and that IR verifies.
  The window between the asynchronous load of the second convolution's weight
  and its await holds an allocation, a convolution, an allocation, a relu, an
  allocation and a pooling, and **no transfer at all**. The walk stopped exactly
  where the verifier would have stopped it. Dumping the IR after
  `-npu-allocate-scratchpad` instead is where the refused program appears.

- **The allocator believed an asynchronous transfer is finished at its issue,
  and it said so in two places.** Both are in
  `lib/Dialect/NPUISA/Transforms/AllocateScratchpad.cpp` and both are fixed
  here:

  1. **Where the spill store goes.** `spill` inserted it
     `setInsertionPointAfter(writer)`, and the writer of a prefetched buffer is
     the `npuisa.dma_load_async`. The store therefore landed between the two
     halves and copied out a buffer the DMA engine was still filling. That is
     the diagnostic quoted above, and it is a race rather than a complaint: the
     spilled copy holds whatever part of the transfer had landed.
  2. **How long the buffer is live.** `collect` ends a range at the last
     operation that **names** the buffer, and nothing names an in flight
     destination between the two halves, because the await names the token. So
     the range ended at the issue and the sweep line handed those bytes to a
     buffer defined inside the window. In the same program the reload of one
     weight and the in flight destination of another were both placed at offset
     0, and the second message the verifier gives is about a `dma_load` rather
     than a `dma_store`.

  **They are one belief stated twice**, and `DoubleBuffer.cpp` had the correct
  statement all along, in its comment about the buffer the hardware owns for the
  whole window between the two halves. `completionOf` is that sentence in the
  allocator: the range reaches the await and the store goes after it.
  `test/Dialect/NPUISA/async-window-allocation.mlir` is the pair of programs,
  and against the allocator as it was they fail with exactly the two messages.

- **Nothing in the suite moves from the allocator fix**, because the pass fires
  on nothing at this tip. That is what makes it committable on its own, and it
  is the reason to do it before the pass half rather than with it.

- **Admitting `npuisa::ConstOp` is still not done, and the reason is now a
  measurement rather than a red.** With the allocator correct the change
  produces programs the verifier accepts and the pass fires: one to four
  transfers per model at `-O2`. It also stops **five of the seven models
  placing at their ADR 0008 tight budgets**, because a prefetched weight is
  resident across the computation it is hidden under and those budgets were
  measured without it:

  | model | tight budget | sweep line peak with the prefetch |
  | --- | --- | --- |
  | `conv_bn_relu_stack` | 6464 | 6560 |
  | `dilated_stack` | 8064 | 9268 |
  | `lenet` | 194624 | 234880 |
  | `lenet_batched` | 200832 | 246080 |
  | `resnet_block` | 6464 | 8736 |
  | `depthwise_separable` | 8192 | places |
  | `inception_block` | 6144 | places |

  **A prefetch that cannot be placed is not a prefetch**, and ADR 0008's budgets
  are frozen rather than available to move. What the change needed was a way for
  the pass to ask what the doubling costs before it commits to it, which is a
  design question with a measurement behind it rather than a line in a set.

- **The answer, and it is the allocator's own question asked earlier.** Before
  committing a hoist the pass takes the live intervals `collectScratchpadBuffers`
  produces, moves the definition of every allocation that would travel with the
  transfer to the point the transfer is going to, and runs
  `npuisa::assignOffsets` over the result at the same budget, the same strategy
  and the same alignment the allocator will use. A set that does not place is a
  decline, counted as `would-not-fit` beside `not-hoisted`, so a pass that
  answered no reads differently from one that never asked. Section 5.1's order is
  unchanged and was never what was missing: the pass still runs before
  allocation, and what it gained is the ability to ask the allocator's question
  from there.

- **The sweep line peak was tried as that rule first and it is not enough.**
  Section 13.1 says the peak is a lower bound on any placement and that the spill
  trigger is therefore "offset assignment failed" and never "peak exceeded
  budget". A rule built on the peak takes the first half of that and ignores the
  second, and the measurement is what settled it:

  ```
  the scratchpad budget of 8064 bytes is too small: this buffer of 20 bytes
  could not be placed below offset 8064 in @main ... The sweep line peak is 8028
  bytes, which is a lower bound on any placement; the requirement is therefore at
  least 8084 bytes against a budget of 8064
  ```

  That is `dilated_stack` at its tight budget, with a prefetch the peak rule
  accepted, and it is **a cell that stops compiling**. 56 bytes of alignment is
  the difference between a lower bound and an answer. Running the placement
  itself costs one call and gets the question right.

- **The liveness walk moved rather than being copied.** The pass needs the same
  live ranges the allocator computes, and a second walk beside the first would be
  two definitions of what a live range is, which is this entry's own shape one
  level up: the allocator believed an asynchronous transfer finishes at its issue
  and the pass that emits them believed otherwise, and the two agreed until they
  did not. `include/NPU/Dialect/NPUISA/Transforms/ScratchpadLiveness.h` is the
  one walk, and the allocator's 29 unit tests are what say the move changed
  nothing.

- **What it moves, declared before the commit.** `docs/BREAKING_CHANGES.md`
  carries the entry: `npuisa_op_counts` wherever a transfer is prefetched, the
  fragmentation ratio on six of the seven default budget baselines and on no
  tight budget one, and instructions, cycles, traffic, spills and every golden
  byte nowhere. **The tight budget prediction is the sharp one**: a tight budget
  is the smallest at which the program places, so a hoist that raises the peak
  does not place there and is declined, and only a hoist that costs nothing
  survives.

- **The shape, and it is worth naming because it is not this project's usual
  one.** The other entries of this phase are values arriving through channels
  that lose information. This one is a pass being asked to decide something with
  a quantity it could see, when the quantity that decides is one another pass
  owns. The fix is not more information inside the pass: it is calling the pass
  that owns the question.

### D-0055 the handoff quotes a `--mlir-timing` bound that is not in the code, and reads the wrong one of two bounds

- **Found:** 2026-09-05, phase P13, by reading the run's own output against the
  code that produces it while recording the fourth data point the handoff asked
  for.
- **Status:** **fixed here**, in `docs/PHASE_STATE.md` and `docs/NUMBERS.md`. No
  bound moved and no code changed.

- **What the code has.** `cross_check_against_mlir_timing` has two bounds
  pointing in opposite directions. The **deficit** bound catches the
  instrumentation reading above MLIR and is `report.half_ulp_ms`, which is
  `10 ** (3 - decimals) / 2` and is **0.0500 ms** at the four decimals MLIR
  prints seconds to. That is D-0043's, and D-0043's own entry says the bound
  went from 0.15 ms per pass to 0.05. The **upper** bound catches the gap the
  other way and is `half_ulp + TIMING_GAP_FRACTION * mlir_figure`, so it is a
  different number for every pass. There is no 0.2000 anywhere.

- **What the handoff said.** That "the worst `--mlir-timing` gap was 0.1856 ms
  against D-0043's 0.2000 bound", with 0.1577 and 0.1177 quoted the same way
  from P11, and a note that the margin was narrowing across the three. The
  figure `run_benchmarks.py` prints as "worst instrumentation against
  --mlir-timing gap" is `CrossCheck.worst_gap_ms`, which is the **upper**
  direction. So three readings of one bound were recorded as a trend in the
  other, and the bound they were compared against does not exist.

- **The reading corrected.** P13's quiet run measures a worst upper gap of
  **0.2430 ms**, at `NPULowerToNPUISA` in `lenet-O2-tight-n1-fp32-normal`, and
  it is green, because that pass's own allowance is 0.05 plus half of what MLIR
  timed it at. **The deficit bound had no red on any of the 217 cells**, which
  is the statement D-0043 wanted and the one nobody was making: every cell's
  worst deficit is at or under 0.0500 ms.

- **The shape, and it is this project's most repeated one.** A number that
  arrived through a channel which lost which of two quantities it was, and three
  successive handoffs that carried it forward without asking the code. It is
  D-0048's shape in a document rather than in an entry: checkable from inside
  the artefact the whole time, in one grep, and nothing ever asked.

- **What is not being changed.** `TIMING_GAP_FRACTION` stays at 0.5 and
  `half_ulp_ms` stays derived. A misread bound is corrected by reading it
  correctly.

### D-0059 `--emit npu` drops the budget, so the half a caller can read is not the half that runs

- **Found:** 2026-09-06, phase P13, while building the Section 16.5 export, which
  needs the tensor level IR at a tight budget and got the IR at the default one.
- **Status:** **fixed here**, in `python/npu_frontend/compile.py`. No recorded
  number moved, because no committed cell and no golden is produced through this
  path.

- **Reproduce, before the fix:**

  ```python
  onnx = generate_model("resnet_block", work, batch=1)
  compile_model(onnx, level=2, emit="npu", budget=6464).text.count("tiling_choice")
  # 0
  compile_model(onnx, level=2, emit="npuisa", budget=6464).text.count("subview")
  # not zero: the same level at the same budget did tile
  ```

  The same level, the same budget, at two stages, and the tensor level half has
  no tiling in it at all. It is not that the pass declined: it was told the
  default budget of 1048576 bytes, at which nothing in this suite is over budget,
  so it correctly answered no to a question nobody meant to ask. `npu-compile
  --emit npu --budget 6464` on the command line has the same hole, because the
  driver passes `--budget` straight into `compile_model`.

- **Root cause.** `compile_model` assembles the npu stage's options as
  `stop-after=npu` plus `ablate` plus `halo`, and the budget is added only to the
  npuisa stage. The file states the rule the omission breaks, two lines above the
  code that breaks it: an option belongs on a stage some pass of which can
  consume it. `-npu-tile-to-scratchpad` is a tensor level pass, it is in this
  half, and Section 13.2 has the pipeline hand it the allocator's budget
  precisely because there is one budget on this machine.

- **What it did and did not reach.** `--emit npu` and `--emit npuisa` are
  described as the same pipeline stopped at different points, and that claim was
  false for the budget from the moment the tiling pass entered `-O2`. Nothing
  measured is affected: `experiments/run_benchmarks.py`, the regression baseline
  and `scripts/build-model-ir.py` all compile to `nbin` or to the default budget,
  and `regression-baseline --check` reports no drift at the fixed tree. What it
  reached was every reader who asked the compiler to show its tensor level half
  at a tight budget, which at P13 is the export this defect was found by.

- **The fix.** Three lines, and `test_the_npu_stage_is_the_same_pipeline_at_the_
  same_budget` in `test/Python/test_zigzag_same_mapping.py` compiles
  `resnet_block` at 6464 through `--emit npu` and asserts a mapping attribute is
  there, which is the assertion nothing had.

### D-0060 ZigZag prefers a nest on `lenet_batched`'s matmul that this pass cannot emit

- **Found:** 2026-09-06, phase P13, by the second question of
  `experiments/zigzag_same_mapping.py --search`.
- **Status:** **open, and deliberately not acted on.** Section 16.5 forbids
  retuning this project's search to match an external tool, and this entry is
  what that rule produces instead of a change.

- **Reproduce:**

  ```
  python experiments/zigzag_same_mapping.py --models lenet_batched --search
  ```

  `node_linear` at 199872 bytes. This compiler's mapping, exported and scored by
  ZigZag, costs **15449** cycles. ZigZag's own `loma` engine, given the same
  spatial mapping and the same accelerator and no ordering, finds one it scores
  at **12680**, which is **17.9 percent better by its own model**. Every other
  layer of the 42 is inside ten percent, and 33 of them are inside two.

- **What the two nests are.** Innermost first, this compiler's is
  `[D 4] [K 4] [C 25] [K 2]`: the whole row block, then the column bands, then
  the reduction, then the tile loop. ZigZag's is
  `[D 2] [K 4] [K 2] [C 5] [D 2] [C 5]`, which **splits both the reduction and
  the row loop across two memory levels** and interleaves them.

- **Why the pass cannot emit it.** `-npu-tile-to-scratchpad` produces a tile grid
  with one whole operation inside each tile, so the loops inside a tile are the
  operation's own and the loops outside it are the grid. A nest that re-enters
  the row loop after part of the reduction is not a tile grid, it is a two level
  blocking of the reduction, and Section 13.2's tiling has no form for it.

- **What it is worth, and it is not 17.9 percent.** ZigZag's model has no per
  transfer descriptor and this one charges 64 cycles for each, so the two are
  optimising different objectives; the same comparison on this project's own
  model is not run here because running it would mean scoring ZigZag's nest with
  a cost model that cannot express it. The honest statement is the narrow one:
  **on one layer of 42 an external mapper, on its own terms, prefers a shape this
  pass has no way to produce.** That is a candidate for a reduction blocking
  follow up beside D-0056's two, and it is the only layer in the suite that asks
  for one.

### D-0061 `npu.tiling_choice.loop_order` names half a loop nest and reads as though it named all of it

- **Found:** 2026-09-06, phase P13, by getting the export wrong and having ZigZag
  say so.
- **Status:** **open**, with the resolution written down. No number moves either
  way; what moves is what a reader of the attribute is told.

- **What the field says.** `loop_order = "domain"`, beside `temporal_tiles`,
  `spatial_factors`, `tile_count`, `tile_bytes` and `makespan_cycles`. The
  attribute's own comment calls it "the mapping, as an attribute a reader and an
  exporter can both use", and Section 16.5's comparison is the exporter it was
  added for.

- **What it means.** The order of the **tile loops**, which is batch, group,
  channel, height, width. It says nothing about the loops inside a tile, and a
  tiled layer's cost is mostly made inside a tile.

- **What that cost.** The first version of `experiments/zigzag_same_mapping.py`
  read the field as the whole nest and put the reduction innermost, which
  describes an array that reloads its weights at every output position. ZigZag's
  own search then found a nest 57 percent cheaper, and the nest it found was the
  one `cost_model.gemm_charge` actually walks: the activation rows stream through
  a loaded array, so the output positions are innermost and the reduction bands
  are the outer loop. Correcting the export moved the geometric mean of the
  comparison from 0.880 to 1.160 and took the layers where ZigZag prefers its own
  mapping from 26 of 42 to 1.

- **Why it is a defect and not a note.** Nothing in the repository was wrong: the
  pass records what it decided and the cost model computes what the hardware
  does. But the record a cross check reads was **incomplete in a way that reads
  as complete**, and the only reason it did not publish a wrong number is that
  the tool it was checked against disagreed loudly enough to be investigated.

- **Resolution, not taken in this phase.** Either the field is renamed to
  `tile_loop_order`, or a second field records the within tile order that
  `gemm_charge` fixes. The first is honest and free; the second is honest and
  puts the same fact in two places, which is what Section 16.2 forbids for the
  ablatable set and for the same reason. The rename is the one to make, and it
  moves an attribute string in every tiled program's IR, so it belongs at the
  start of a phase rather than at the end of one.

### D-0062 `tiling_choices` is null on all 217 cells, with a reason that stopped being true at the wiring commit

- **Found:** 2026-09-06, phase P13, at the close, by checking the one page that
  claims to be a complete account of what has been measured against the cells it
  is an account of.
- **Status:** **open, carried into P14 with the reproduction.** Not fixed here,
  and the reason is a rule rather than a budget: filling it moves a recorded
  field on the cells where tiling fires, which is a declaration in
  `docs/BREAKING_CHANGES.md` followed by a re-record in its own commit, and this
  phase's close is explicitly not a re-record.

- **Reproduce:**

  ```
  python3 -c "
  import json, pathlib
  cells = list(pathlib.Path('experiments/results').glob('*.json'))
  print(len(cells), 'cells')
  print(sum(json.loads(c.read_text())['simulation']['tiling_choices'] is None
            for c in cells), 'null')
  print(json.loads(cells[0].read_text())['simulation']['tiling_choices_null_reason'])
  "
  ```

  217 cells, 217 null, and the reason reads

  > P13, with -npu-tile-to-scratchpad. No pass in any -O level tiles yet, so
  > there are no choices to record rather than an empty list of them.

- **Why that is wrong now.** `-npu-tile-to-scratchpad` went into `-O2` at
  `8f79972` and it tiles: `resnet_block` and `inception_block` at their tight
  budgets, and the tight budget rows of five more models wherever
  `-npu-fuse-ops` is ablated. **There are choices to record.**
  `docs/NUMBERS.md`'s "what is not here" table says the field arrives at P13, and
  P13 is closing without it.

- **And a re-record alone would not have filled it.** `run_benchmarks.py` writes
  `simulation.update(null("tiling_choices"))` unconditionally: there is no code
  that reads `npu.tiling_choice` off the compiled program and puts it in the
  cell. So this is a gap in the recorder rather than a stale file, which is worth
  separating, because "run it again" is the fix for a stale file and is not the
  fix for this.

- **What the fix is, in the order it has to happen.** Read the mapping attribute
  in `run_benchmarks.py`, the way `experiments/zigzag_same_mapping.py` already
  does at the npu stage, and record one entry per tiled layer. Remove the null
  reason from `NULL_REASONS` in the same commit, because a field carrying both a
  value and a reason is refused by the loader. Declare the movement, then
  re-record the 217 cells in its own commit on a quiet machine.

- **What it costs to leave.** Nothing that any published number depends on: no
  table in `docs/NUMBERS.md` reads the field, the mappings the Section 16.5
  comparison used come from the compiler directly and are committed under
  `experiments/results-zigzag/mappings/`, and the null is honest about being a
  null. What it costs is the claim that the results are a complete account of
  what has been measured, which is the claim `docs/NUMBERS.md` makes about
  itself, and that page now says so rather than implying otherwise.

- **The shape, and it is this phase's own.** A field whose reason was written
  when it was true, and which nothing re-read when the thing it described
  changed. It is D-0055's shape and D-0059's and D-0061's: checkable from inside
  the artefact the whole time, in one command, and nothing ever asked.

### D-0064 the nightly benchmark suite measured every cell and then died on a tool its image has never had

- **Found:** 2026-09-15, between P13 and P14, by reading the scheduled runs of
  `nightly.yml`, which no phase close had done. **Numbered past D-0063**, which
  is taken on `phase/p14-int8` and has not merged.
- **Status:** fixed on `phase/p13b-nightly`. The proof is `nightly.yml`
  dispatched on that branch, with its prediction written into
  `docs/ENGINEERING_LOG.md` before the run existed.
- **Reproduce.** At `e72f610`, anywhere the `accelergy` binary is not on `PATH`,
  which includes the CI shim of `docs/PHASE_STATE.md` section 0:

  ```
  python experiments/run_benchmarks.py --models conv_bn_relu_stack --results /tmp/cells
  ```

  Every cell is measured, and then:

  ```
  File "experiments/run_benchmarks.py", line 1269, in _run
    estimator = accelergy_energy.Estimator(Path(directory) / "accelergy")
  File "experiments/accelergy_energy.py", line 650, in __init__
    self._estimators = registered_estimators()
  File "experiments/accelergy_energy.py", line 375, in registered_estimators
    completed = subprocess.run(
  FileNotFoundError: [Errno 2] No such file or directory: 'accelergy'
  ```

- **What it cost.** `full-matrix` failed at "The full benchmark suite against its
  90 minute budget" on **twelve scheduled runs in a row**, from 33851741334 on
  `2f59429`, the P12 merge, to 34949062826 on `e72f610`, the P13 merge. The last
  green run is 33731922379 on `d4e19a2`, the P10 merge, which printed 175 cells in
  2.27 minutes at 0.78 seconds per cell; P11 and P12 both merged between it and
  the first red. The pytest step before the failing one was green, 1116 passed
  and 33 skipped on the latest. **The reds were full runs**: 34949062826's
  progress bar reached `217/217 [03:04<00:00]` at 08:59:26.928 and the traceback
  followed 11 milliseconds later. So every night paid for the whole measurement
  and threw it away, and what never ran on CI hardware is the half after the
  loop that checks anything: the deltas, the ablation numerics against the band,
  the budget verdict and the runtime line. **P13's 154 ablation cells have had
  their band checked on this machine and nowhere else.**
- **Introduced by** `17d63ed`, "feat(energy): Accelergy energy and area, and the
  schema movement declared", at P11. From that commit every run without
  `--skip-external` builds `accelergy_energy.Estimator` after its measurement
  loop, and the estimator's constructor runs `accelergy -l`.
- **Why nothing caught it, in four parts, and the fourth is mine.**
  1. **The image lacks the tools by design.** `ci.yml`'s external cross
     validation step is off and asserts all three absent, with the reason beside
     it: they install from source, Accelergy's plug ins need a CACTI build, and
     SCALE-Sim needs D-0044's patch.
  2. **The policy existed and the harness never asked it.**
     `python/npu_frontend/external_tools.py` has `missing_tools()`, both halves,
     and `tools_promised()` under `NPU_EXTERNAL_TOOLS`, and its docstring names
     this exact shape: D-0046 turning "a readable skip into a
     `FileNotFoundError` in the middle of a benchmark". `run_benchmarks.py` did
     not consult it, and the nightly step never passed `--skip-external`, which
     records the fields as null with a reason.
  3. **The tests covered the flag and not its absence.**
     `test_the_opt_out_records_a_null_and_a_reason` checks what the flag records.
     Nothing covered a tool being absent with the flag not passed, which is the
     only state the nightly is ever in.
  4. **The CI shim recipe modelled pytest and mypy and was never pointed at the
     harness, and I did not read a scheduled run.** Every phase close watched the
     push, pull request and post merge runs of `ci.yml`, and none looked at the
     nightly's schedule. That is why twelve reds went unread, and it was a habit
     rather than a mechanism.
- **The fix.**
  - **The harness refuses before it measures, by name.** Without
    `--skip-external`, `refuse_missing_external` runs before the first cell. It
    asks `external_tools.missing_tools` about SCALE-Sim and Accelergy and checks
    the six clones `external_tool_shas` reads under `NPU_EXTERNAL_DIR`, and
    anything missing is a `BenchmarkError`, which `main` already turns into exit
    2, the step's own "refusing to measure". The message names each missing
    thing, which half of a tool is absent, and the two ways forward: the flag, or
    a machine with the tools. **It never skips on a caller's behalf**, because a
    machine that lost its tools must not re-record 217 cells with null energy and
    call that a run. The check `external_tool_shas` makes after the loop stays,
    because a clone can go during a run.
  - **Two things are not asked for, deliberately.** ZigZag, which the harness
    never runs, and the SCALE-Sim example topologies, whose two headers are
    copied into `scalesim_export.py` at the pinned sha. A refusal for either would
    refuse a run over something it does not use. `missing_tools` takes an
    optional list of names for this, and a name it does not know is a `KeyError`
    rather than an empty answer.
  - **The nightly passes `--skip-external`**, with the reason beside the step
    and what reverses it: the day the image gains the tools, the flag comes off
    in the commit that turns `ci.yml`'s external step on.
    `test_the_nightly_suite_skips_external_while_the_image_has_no_tools` reads
    both workflows and is red while they disagree.
  - **The missing state has tests, and they mean the same thing in both
    shapes.** One takes every directory holding `accelergy` off `PATH`, asserts
    the absence took, and asserts exit 2, the tool and the flag named, and no file
    written. One substitutes `find_spec`, `which` and the environment and asserts
    every line of the refusal, including that ZigZag and the topologies are not
    in it.
- **The lesson.** This is D-0046's shape one layer up. D-0046 was tests that
  could only pass where the machine had the tools; this is a job that could only
  pass there, and the policy D-0046 wrote sat one import away from the code that
  needed it. **The CI shim recipe gains a harness row**, with a difference the
  suite never needed, the clones under `NPU_EXTERNAL_DIR`. And a scheduled
  workflow is part of CI: its runs are read at every phase close, the same as the
  push and pull request runs.

### D-0065 the nightly's benchmark artifact has never carried the runtime file, and each upload reported success

- **Found:** 2026-09-15, between P13 and P14, while adjudicating the prediction
  for run 35022460726, whose `nightly-benchmark-results` artifact was predicted
  to hold the 217 cells and `results-runtime.json` and held 217 files.
- **Status:** **open, with the fix deferred to P15**, which edits `nightly.yml`
  when it turns the mutation and flake jobs on. It waits for two reasons. **No
  gate is weaker for it**: the step's log carries every figure the runtime file
  carries, at the precision the harness prints them, which is the cells measured
  and reused, the minutes, the per cell cost, the budget, the seed and the worst
  `--mlir-timing` gap, and the budget verdict is the harness's exit status rather
  than the file. **And a fix is a workflow change whose proof is a dispatched run
  of its own**, which is a separate claim from D-0064's and should not ride on
  that run's evidence.
- **Reproduce, by artifact file count**, on the two runs whose benchmark step
  completed:

  | Run | Cells measured | Files uploaded | `results-runtime.json` |
  |---|---|---|---|
  | 33731922379, P10's last green night | 175 | 175 | absent |
  | 35022460726, dispatched on `phase/p13b-nightly` | 217 | 217 | absent |

  The harness wrote the file both times: it prints the per cell line and writes
  the file on the same branch, and both logs carry that line. Neither upload
  warned about it, and each reported the artifact "successfully uploaded", at
  775379 and 955976 bytes.
- **The step names two paths, and only one of them arrives in the container.**
  Every run logs the step's input as host paths:

  ```
  path: /home/runner/work/_temp/results
  /home/runner/work/_temp/results-runtime.json
  ```

  The red run 34949062826, whose benchmark step died before writing either,
  warned with the two paths it had actually searched:

  ```
  ##[warning]No files were found with the provided path: /__w/_temp/results
  /home/runner/work/_temp/results-runtime.json. No artifacts will be uploaded.
  ```

  One container path and one host path. The job runs inside the container, and
  the runtime file is written at `/__w/_temp/results-runtime.json`, not at the
  host path the step searched.
- **The likely mechanism, unverified.** Only the leading host prefix of a multi
  line `path` input is translated into the container, so the first line is
  rewritten and every later line is searched as the host path it was given. It
  fits all three runs, and it is inferred from their logs rather than read from
  the runner's source or tested by a run built to show it, so it is recorded as
  the likely mechanism and not as the mechanism.
- **Candidate fixes, for P15.**
  - **Write or copy the runtime file inside the directory the first path
    names.** Copying it into the results directory itself puts a JSON that is
    not a cell among the cells, which `run_benchmarks.py` rules out because
    every consumer globs that directory. The form that keeps the rule is a first
    path naming a parent of both: `--results "${RUNNER_TEMP}/nightly/results"`
    and an upload of `${{ runner.temp }}/nightly`, where the harness already
    writes the runtime file beside the results directory, so it lands inside the
    uploaded one with no copy at all.
  - **A second upload step** for the runtime file alone.
  - Either way the proof is a dispatched run whose upload reports one file more
    than it measured cells.
- **The shape, and it is the lossy channel again.** `if-no-files-found: warn` is
  the only thing in the step that can say a file is missing, and on the evidence
  of these three runs it is asked only when nothing at all matches: 34949062826,
  with neither file, warned, and the two green nights, with one path matching
  and one matching nothing, reported a successful upload and no warning. So a
  missing file looked like a successful upload on every night the harness
  completed. It is the shape of D-0040 to D-0043, a value through a lossy channel
  treated as exact, where the channel is a list of paths and the loss is every
  path after the first. **Silence and success looked alike**, which Section 19.0
  forbids for a step and which nobody had checked for an artifact.

## Release 3.0.0 (from 2026-12-22)

Entries from here on belong to release 3.0.0, the Intel NPU rebuild. They
start at **D-0073**, because D-0066 to D-0072 are taken on `phase/p14-int8`.
The Open and Resolved lists above are the v2 line's and stay as they were.

### D-0073 the probe's ELF reader rejected a real NPU blob

- **Found:** 2026-12-22, P0, by running `scripts/probe_npu.py` on the device.
- **Reproduce:** at the first version of the reader, compile the probe model
  for the NPU and summarise the exported blob; it failed with "section
  'program.metadata.cmx' lies outside the file".
- **What was wrong:** the reader bounds checked every section except NOBITS.
  The NPU compiler writes on-chip memory allocations as vendor section types
  (0x8aaaaaac, 0x8aaaaaad) with a size, no file bytes, and offset 0, so their
  sizes (51200, 135936, 133888) exceed the 45185 byte file.
- **Resolved:** 2026-12-22, before the probe was first committed (508da26). A
  section at offset 0, or of type NULL or NOBITS, is an allocation with no file
  bytes; every other section is still bounds checked.
  `test_elf_summary_reads_sections_and_allocations` and
  `test_elf_summary_refuses_a_section_past_the_end` pin both halves.

### D-0074 a backslashed Python path was written into lit's site config as a Python string

- **Found:** 2026-12-23, P0, by replaying the CI `build-and-test` steps locally
  against the packaged LLVM.
- **Reproduce:** at cfbe423, configure with
  `-DPython3_EXECUTABLE=C:\dev\npu-mlir\.venv\Scripts\python.exe` and run
  `check-npu`; lit prints `SyntaxWarning: invalid escape sequence '\d'` from
  `build/test/lit.site.cfg.py`.
- **What was wrong:** `test/lit.site.cfg.py.in` substituted
  `@Python3_EXECUTABLE@` and `@MLIR_PYTHON_PACKAGES_DIR@` as given into Python
  string literals. A backslashed path is read with escape sequences, and the
  path `actions/setup-python` reports on a hosted runner contains `\x64`, which
  becomes `d`: CI's lit would have run a nonexistent interpreter.
- **Resolved:** 2026-12-23, cab316a. Both paths are converted to CMake form
  (forward slashes) before substitution. The replay with backslashed input
  writes forward slashes and passes 7 of 7.

### D-0075 the offline compile test assumed every OpenVINO wheel ships the NPU compiler

- **Found:** 2026-12-23, P0, by CI run 51205942782, job `python
  (ubuntu-latest)`.
- **Reproduce:** at 857e261, run `python -m pytest` on Linux with the lock
  file installed. `test_offline_compile_for_platform_5010` fails with result
  `fail` and `Cannot load library
  ".../openvino/libs/libopenvino_intel_npu_compiler_loader.so": ... cannot open
  shared object file: No such file or directory`.
- **What was wrong:** the gap is in the dependency, and the defect is this
  project's assumption about it. The openvino 2026.5.1 Linux x86_64 wheel
  (manylinux_2_28, sha256 e5861b1d6cc8ad19..., the digest PyPI lists) has 979
  entries and exactly one NPU library, `openvino/libs/libopenvino_intel_npu_plugin.so`;
  its RECORD names no `npu_compiler` file. The Windows wheel installed in the
  project venv carries the plugin, `openvino_intel_npu_compiler.dll`,
  `openvino_intel_npu_compiler_loader.dll` and
  `openvino_intel_npu_vm_runtime.dll`. The probe reported the missing library
  as an ordinary failed compile, and the test had no way to tell the two
  apart.
- **Resolved:** 2026-12-23, fba1413. The probe classifies a load failure of an
  `npu_compiler` library as `compiler-unavailable` (exit status 3) and names
  the library. The offline test fails on Windows for any result but pass, and
  elsewhere skips, with the library quoted, only on that result. The same CI
  run verified offline compilation on windows-latest, which is now CI's
  offline proof (ADR 0016).

### D-0076 npu-run's per layer profile repeated the first run's numbers on every later run

- **Found:** 2026-12-23, P1, by checking that a distribution over 50
  profiled runs had any spread at all.
- **Reproduce:** at f5c46d5, compile the probe convolution with `PERF_COUNT=YES`, export the blob and
  run `npu-run <blob> --input x=<x.npy> --iterations 50 --profile`. Every
  layer's `duration_ns` has min equal to max (2656 and 5572 ns in one
  process, 3020 and 5676 ns in another), while the timestamp device time of
  the same runs spreads over tens of microseconds.
- **What was wrong:** the runtime attached one profiling query to the
  command list and read it after every run. The driver fills a query on the
  first execution it is attached to and returns that same record on every
  later read. Measured: with the query reused, 50 runs give one value per
  layer; with a fresh query from the pool before each run, the same 30 runs
  in one process give `x` 2552 to 3749 ns and `Convolution_4` 5520 to 6145
  ns. OpenVINO 2026.5.1 shows the same thing from the outside: 30 `infer`
  calls on one request return the identical profile (2 and 5 us real time)
  every time. So the summary's spread was not measured, it was one sample
  repeated.
- **Resolved:** 2026-12-23. After each profiled run, outside the timed
  region, npu-run destroys the query, takes a fresh one from the pool and
  rebuilds the command list around it (`Graph::renewProfilingQuery`). The
  profile cross-check (`scripts/profile_crosscheck.py`) creates a new
  OpenVINO infer request per sample for the same reason.

### D-0077 npu-objdump aborted on a section name that is not UTF-8

- **Found:** 2026-12-23, P1, by the mutation fuzz test of npu-objdump
  (`test/Python/test_npu_objdump.py`) at 5000 cases, before the tool was
  first committed with the fix.
- **Reproduce:** at ec43390, `NPU_FUZZ_CASES=5000 python -m pytest
  test/Python/test_npu_objdump.py -k fuzz_the_committed`. Seed 481 flips 16
  bits of `test/ObjDump/Inputs/probe_conv.blob`, one of them inside the
  section name table, and `npu-objdump --json` exits 0x80000003 on LLVM's
  assertion "Invalid UTF-8 in value used as JSON". The 400 case default run
  had not reached such a seed.
- **What was wrong:** section and note names were copied from the file into
  the inventory as they were, and `llvm::json` requires valid UTF-8. The
  reader bounds checked every offset and size but treated the bytes of a
  name as text.
- **Resolved:** 2026-12-23. Names read from the file are escaped as they
  are read: bytes outside printable ASCII, and the backslash, become
  `\xNN`, so text and JSON output are both safe. The GoogleTest
  `ElfInventory.UnprintableNamesAreEscaped` pins it, and the 5000 case
  campaign passes on both blobs.

### D-0078 the importer wrote a rank 0 initializer as a rank 1 constant, and npu-opt refused it

- **Found:** 2026-12-23, P4, by the first end to end run of the P1
  `eltwise` reference shape (`scripts/npu_agreement.py`), whose ONNX model
  has a scalar initializer, `minus_c`. No suite model has one, which is why
  P3 did not meet it.
- **Reproduce:** at abcee19, import any model with a rank 0 float
  initializer (`test_frontend_mapping.py::test_a_rank_0_initializer_imports_as_rank_0`
  builds one). `npu-opt` says: `'npu.constant' op expects the value's type to
  be the result type, but the value is 'tensor<1xf32>' and the result is
  'tensor<f32>'`.
- **What was wrong:** `emitter.dense_hex` made the array contiguous with
  `np.ascontiguousarray`, which returns at least one dimension, and took the
  attribute's type from that array's shape. The constant's result type came
  from the original rank 0 shape, so the two disagreed, and the verifier
  caught it, as ADR 0028 intends.
- **Resolved:** 2026-12-23. `dense_hex` copies with `np.asarray(...)
  .copy(order="C")`, which keeps the rank. The regression test fails with
  the old line and passes with the new one.

### D-0079 the serializer wrote constants as type Constant, which OpenVINO reads as a layer with no data

- **Found:** 2026-12-23, P4, by the first `read_model` and CPU compile of
  the serializer's output, before the serializer was committed.
- **Reproduce:** a layer `type="Constant" version="opset1"` with
  `element_type`, `shape`, `offset` and `size`: `read_model` succeeds, and
  `compile_model` fails with `Check 'size == 0 || data != nullptr' failed`.
- **What was wrong:** the operation is specified as Constant-1, and the
  serializer used that name. OpenVINO's reader loads weights only for the
  layer type `Const`, which is what its own serializer writes; the
  specification does not say so.
- **Resolved:** 2026-12-23. `ovir.Constant` is serialized as `Const`
  (its class argument and its `OpenVINO: Const-1.` line), recorded in ADR
  0035 as something the IR needs that the specification does not describe.

### D-0080 the NPU compiler drops a per tensor FakeQuantize that nothing quantized follows

- **Found:** 2026-12-23, P4, by the FakeQuantize grid probe of
  `scripts/npu_kernel_error.py`, while deciding the f16 grid question part A
  left open.
- **Reproduce:** at 6617170, `python scripts/npu_kernel_error.py --check` on
  the NPU 5010 (driver of `experiments/p4/kernel_error.json`). Its
  `fake_quantize_alone` probe is `kernel_error.standalone_quantizer_model()`:
  QuantizeLinear then DequantizeLinear at scale 4/127, zero point 0, on 13
  values from -10 to 10, through import, -O0 (an `ovir.FakeQuantize` with f16
  limits -4.03125 and 4.0), serialization and an offline compile. npu-run and
  OpenVINO agree bitwise, and both return the input exactly, -10 and 10
  included: the FakeQuantize, and even the Converts to and from f16, are
  gone. The OpenVINO CPU plugin applies it to the same IR. The second probe,
  `quantizer_probe(per_tensor_suite)`, puts the same quantizer before a 1x1
  convolution whose int8 weights are the identity at scale 1: inside the
  range the levels are exactly the f16 limit grid's, but the 248 inputs
  beyond it come back unchanged (`clamped_out_of_range` false, error up to
  0.5 against ONNX). Per channel quantizers are applied and clamped.
- **What was wrong:** not this project's code; recorded as the stop and
  report rule asks, because it is the Intel compiler's treatment of IR this
  project emits. The IR is what the specification describes, and the CPU
  plugin reads it so. The P4 search of the OpenVINO issue tracker and the
  Intel community forum missed the matching report below.
- **Upstream:** openvinotoolkit/openvino issue #40750, "[NPU] FakeQuantize
  with matching in/out ranges silently drops saturation and preceding
  Clamp/ReLU", opened 2026-12-08 on NPU 3720 with OpenVINO 2026.4.1, before
  this finding. An Intel support engineer reproduced it on NPU 3, 4 and 5
  and escalated it to the development team. The owner's account added this
  project's data on 2026-12-23:
  https://github.com/openvinotoolkit/openvino/issues/40750#issuecomment-8010752396
- **Measured again (2026-12-23):** on the NPU 5010 (OpenVINO 2026.5.1,
  driver 32.0.100.4841), with a reproducer written against the OpenVINO API
  alone, no code of this project:
  1. A FakeQuantize whose input range equals its output range, at 256
     levels, is removed entirely on the NPU, with no clamping and no
     rounding: the output equals the input. This holds with
     `NPU_COMPILER_TYPE=DRIVER` (`NPU_COMPILER_VERSION` 524290) and with
     `PLUGIN` (524293). The CPU plugin applies it.
  2. A FakeQuantize whose ranges differ (input -2 to 2, output -1 to 1) is
     applied correctly by both compilers.
  3. When the FakeQuantize feeds a 1x1 convolution with int8 weights (an i8
     Constant, Convert, Multiply), DRIVER applies it exactly and PLUGIN
     still drops it, deterministically over 3 compiles of each. The offline
     path of this project pins PLUGIN (ADR 0034), so this matters for P7.
  4. Relu then FakeQuantize with range 0 to 1, the case of #40750, also
     reproduces: the NPU returns negative values.
- **Effect:** none on the suite. The four QDQ members quantize a
  convolution's or a matmul's input with int8 weights, and on the NPU their
  out of range inputs are clamped (checked with inputs to plus and minus
  12 while deciding this); all four pass under the INT8 aware bound in
  `experiments/p4/suite_o0.json`. The tolerance does not cover a dropped
  quantizer, so a model in which one is dropped fails its check rather than
  passing silently.
- **Status:** open, upstream. `test_tolerance_constants.py` re-measures the
  probe on a machine with the NPU, so a compiler that starts applying the
  quantizer shows up as a changed measurement.

### D-0081 the ovir verifier accepted an AvgPool with exclude_pad and a pad as large as the kernel

- **Found:** 2026-12-23, P4, by the serializer fuzz test
  (`test/Python/test_ovir_fuzz.py`) at its first 100 seeds; seed 61, and 30
  of the first 2000.
- **Reproduce:** at c6d2860, `ovir.AvgPool` with `exclude_pad = true`,
  `kernel = array<i64: 2, 2>` and `pads_end = array<i64: 0, 2>` verifies and
  serializes, and `read_model` refuses the IR: "Kernel after dilation is
  sometimes entirely in the padding area for axis 1".
- **What was wrong:** OpenVINO's AvgPool shape inference requires every pad
  to be smaller than the kernel when padding is excluded, and the verifier,
  which claims to check what that shape inference checks, did not. The
  `npu.avg_pool2d` verifier already had the rule, so the lowering never
  produced such an op.
- **Resolved:** 2026-12-23. `AvgPoolOp::verify` refuses it, with a case in
  `test/Dialect/OVIR/invalid-windowed.mlir`.

### D-0082 the ovir verifier accepted an MVN axis named twice, which its description refuses

- **Found:** 2026-12-23, P4, by the serializer fuzz test; seeds 308 and 1143
  of the first 2000.
- **Reproduce:** at c6d2860, `ovir.MVN` on a rank 4 input with axes
  `[1, 2, 3, 1, 2, 3]` verifies and serializes, and `read_model` refuses it:
  "Expected rank for the 'data' input to be higher than axes shape".
- **What was wrong:** the op's description says no axis is repeated, and
  the verifier checked only the range. With repeats there can be more axes
  than the rank, which OpenVINO refuses.
- **Resolved:** 2026-12-23. The verifier refuses an axis named twice,
  counting `-1` and `rank - 1` as one axis, which also bounds the count by
  the rank; a case in `test/Dialect/OVIR/invalid-contraction.mlir`.

### D-0083 the ovir Slice verifier derived Python's slice, and OpenVINO's differs for a negative step

- **Found:** 2026-12-23, P4, by the serializer fuzz test; seeds 339 and
  1767 of the first 2000, where OpenVINO read a port the function did not
  declare.
- **Reproduce:** at c6d2860, `ovir.Slice` of a `tensor<10x5xf16>` with start
  -12, stop -13 and step -1 on axis 0 verifies with a `0x5` result (Python's
  `range(10)[-12:-13:-1]` is empty), and OpenVINO infers `1x5`.
- **What was wrong:** the verifier and the op's description followed
  Python's `slice.indices`. Slice-8 follows ONNX Slice: after adding the
  extent to a negative bound, a negative step clamps the start to
  `[0, n - 1]`, where Python makes it -1. The two agree everywhere else, and
  in particular on everything the lowering emits (unit steps inside the
  input). Checked on 3000 random bounds against OpenVINO's own shape
  inference: the ONNX rule matched all of them, Python's missed 233.
- **Resolved:** 2026-12-23. `sliceLength` is the ONNX rule, the description
  says so, and `test/Dialect/OVIR/ops.mlir` has the case where the two
  differ.

### D-0084 the ovir verifier read a negative FakeQuantize levels as a huge count

- **Found:** 2026-12-23, P4, by the serializer fuzz test at 3000 seeds;
  seed 2650.
- **Reproduce:** at c6d2860, `ovir.FakeQuantize` with `levels = -7 : i64`
  verifies, the serializer writes `levels="18446744073709551609"`, and
  `read_model` refuses to parse it.
- **What was wrong:** `I64Attr` is signless and its getter returns the
  value unsigned, so the `levels < 2` rule never saw a negative number.
  Concat's axis already had the cast; this attribute did not.
- **Resolved:** 2026-12-23. The verifier reads levels as signed, with a
  case in `test/Dialect/OVIR/invalid-quantization.mlir`.

### D-0085 a model whose only constant is empty serialized to IR that OpenVINO refuses

- **Found:** 2026-12-23, P4, by the serializer fuzz test; 8 of the first
  2000 seeds, first 203.
- **Reproduce:** at c6d2860, a function whose one constant is a Transpose's
  empty order, `ovir.Constant dense<> : tensor<0xi64>`. The Const layer has
  offset 0 and size 0, the weights file has no bytes, and `read_model`
  fails with "ptr is Null". With any other constant beside it the same
  layer reads.
- **What was wrong:** OpenVINO reads an empty weights file as no buffer,
  and then refuses a Const that points into it even for zero bytes. The
  serializer wrote what the format describes; the reader needs one more
  thing.
- **Resolved:** 2026-12-23. When constants were written and the weights are
  empty, the serializer writes one zero byte, which no Const covers;
  `test/Target/OpenVINOIR/empty-weights.mlir` checks the layer and the byte.

### D-0086 npu-run built each layer's profile samples by position, and the driver's order moves

- **Found:** 2026-12-23, P5, when the variance study's summary refused to
  pool the profiled layers of `efficientnet_b0` across sessions: the
  sessions listed `node_mul_8` and `node_mul_13` in opposite orders.
- **Reproduce:** at ea61679, `npu-run <member>.profile.blob --profile
  --warmup 20 --iterations 30` on `efficientnet_b0`, three processes. The
  layer listed at position 12 is `node_mul_14` in two of them and
  `node_Conv_780` in the third, and its 30 samples hold both layers'
  durations: median 27.6 us with a maximum of 778 us in one process,
  median 764.7 us with a minimum of 27.0 us in another. Four of the five
  trained models showed the same in the study; `lenet` and the
  microbenchmarks did not.
- **What was wrong:** npu-run summarised position `l` of every run's
  profile as one layer. The driver lists a run's layers in an order of its
  own that changes from run to run where branches can run side by side (a
  squeeze and excitation block, an attention block): with layers lined up
  by name, 20 to 28 of 30 runs of `mobilenet_v3_small`, `efficientnet_b0`
  and `vit_tiny_patch16_224` list them in another order than the last run,
  and 0 of 30 of `lenet`. The P1 cross-check used models whose order did
  not move, which is why it did not show there. Whole model device time
  is not affected.
- **Resolved:** 2026-12-24. `alignLayersByName` lines every run up with the
  last run's names and refuses a repeated or missing name (gtest
  `Profile.*`); npu-run reports `aligned_by`, `runs_reordered`, or the
  alignment error and no samples. The variance study's per layer modes,
  recorded by position, are null with this reason, and
  `scripts/shave_modes.py` measures them again by name. With alignment,
  `node_mul_14` is 754 to 779 us in all 30 runs.

### D-0087 npu-run's first profiled run read a query attached since the first warmup run

- **Found:** 2026-12-24, P5, when the second variance study's first session
  stopped at `mobilenet_v3_small`: with `--warmup-ms 2000` the first
  profiled run read back no layers.
- **Reproduce:** at 4b93f57, `npu-run mobilenet_v3_small.profile.blob
  --profile --warmup 20 --warmup-ms 2000 --iterations 30` reports
  `run 0 lists 0 layers, the reference 90`. The same build then aborted
  instead of reporting it, because the code tested the `Expected` holding
  the alignment again after taking its error, which marks it unchecked.
- **What was wrong:** the query attached when the graph loads is renewed
  after every timed run (D-0076) but not after the warmup, so the first
  timed run read a query that had been attached since the first warmup
  run. By D-0076's rule that reports the first warmup's execution; after
  thousands of warmup runs it reported nothing. With the query renewed
  after the warmup, a run occasionally still reads back no layers after a
  long warmup (run 4 of 30 for `efficientnet_b0`, runs 1 and 6 for
  `vit_tiny_patch16_224`); why is not known.
- **Resolved:** 2026-12-24. The query is renewed after the warmup; a run
  that reads back no layers gives no profile sample and is listed in
  `profile.runs_without_layers`; the alignment is taken out of its
  `Expected` at once.

### D-0088 the NPU compiler drops a FakeConvert to FP8 without a word

- **Found:** 2026-12-24, P7, by `scripts/fp8_probe.py` (ADR 0053).
- **Reproduce:** at the commit of `experiments/p7/fp8_probe.json`,
  `python scripts/fp8_probe.py`: a FakeConvert (opset 13) to `f8e4m3` or
  `f8e5m2` before a 3x3 convolution compiles with `NPU_COMPILER_TYPE`
  PLUGIN and DRIVER, and the NPU's output is the graph without it within
  f16 error (RMS 0.0012 to the float graph, 0.110 and 0.221 to the FP8
  graph on the CPU).
- **What is wrong:** upstream, not this project's code. The compiler
  removes the op instead of applying it or refusing the graph.
- **Status:** open, upstream (driver 32.0.100.4841, OpenVINO 2026.5.1).
  Nothing in this project emits FakeConvert.

### D-0089 NNCF's mobilenet_v2, mobilenet_v3_small and efficientnet_b0 compute wrong outputs on the NPU

- **Found:** 2026-12-24, P7, by `scripts/nncf_ptq.py check`.
- **Reproduce:** at e9bb5c3, quantize `mobilenet_v2`'s ONNX file with NNCF
  3.5.0 `nncf.quantize` at its defaults. Use OpenVINO's import of the file
  and the 300 Imagenette calibration images. Then run `scripts/nncf_ptq.py
  check --member mobilenet_v2`, which compiles with PLUGIN, the project's
  pin. On the guard's stress inputs, the NPU's output is 54.5 away from
  OpenVINO's CPU plugin running the same IR in f32. It is 52.5 away from
  the CPU's output with every activation FakeQuantize bypassed, and those
  two CPU outputs are 27.5 apart (`experiments/p7/nncf/mobilenet_v2-PLUGIN.json`).
  So the NPU agrees with neither. `mobilenet_v3_small` fails the same way:
  263.9 from the quantized output and 214.3 from the bypassed one, which
  are 198.2 apart. NNCF's `efficientnet_b0` agrees at the stress scale
  (ratio 0.011) but not at the regular scale (4.06, no top-1 class matching
  the CPU on the four images), and it scores chance on ImageNetV2 (D-0095).
  NNCF's `resnet18` agrees at both scales (0.024 and 0.52). The current
  reports are under `experiments/p7/nncf/`, rerun at 67df92a and, for the
  three depthwise members, at f15c195 after D-0096. Probes in
  scratch, which are not committed, found the same disagreement for
  `mobilenet_v2` with DRIVER and with OpenVINO's default compile
  settings.
- **What is wrong:** upstream. This entry first said "not located: either
  the Intel compiler's lowering of these two NNCF graphs or the device".
  The P7 audit located it (ADR 0055, `scripts/nncf_attribution.py`,
  `experiments/p7/nncf/attribution.json`). **It is Intel's NPU compiler,
  not NNCF.**
  - NNCF writes every depthwise convolution's weight quantizer with
    limits of shape (G, 1, 1, 1, kw), so each output channel has one
    range per kernel column.
  - The compiler, PLUGIN (524293) and DRIVER (524290) alike, computes such
    a convolution wrongly, without a word.
  - In a minimal graph, one depthwise 3x3 convolution with weights
    written that way, the NPU's output is 0.341 of the output's RMS away
    from the CPU's. The same weights with one range per output channel
    are 0.0038 away, f16 error. An activation FakeQuantize per channel,
    per tensor or absent changes nothing.
  - In NNCF's three models, reducing the depthwise weight limits to one
    per output channel, and changing nothing else, makes the NPU agree
    with the CPU on all four guard images:
    - `mobilenet_v2`: ratio 18.9 before, 1.44 after; top-1 0 of 4 before,
      4 of 4 after.
    - `mobilenet_v3_small`: 4.58 before, 0.83 after; 0 of 4, then 4 of 4.
    - `efficientnet_b0`: 4.05 before, 0.93 after; 0 of 4, then 4 of 4.

    Making NNCF's per channel activation quantizers per tensor does not
    help (`mobilenet_v2` 19.4, 0 of 4).
  - On OpenVINO's CPU plugin, NNCF's models are right for
    `mobilenet_v2`, `mobilenet_v3_small` and `resnet18`. Their Imagenette
    selection top-1 is within 1.6 points of FP32 or above it
    (`experiments/p7/crosscheck/summary.json`).
  - NNCF's `efficientnet_b0` loses 15.0 points on the CPU as well. That
    loss is NNCF's, at its defaults, on that network. The chance accuracy
    on the NPU is the compiler's (D-0095).
- **Status:** open, upstream (driver 32.0.100.4841, OpenVINO 2026.5.1),
  worth reporting with the minimal graph. The three NNCF models fail the
  comparator's check, and none of their accuracy or latency is reported.
  The check's bypassed reference had its own defect, D-0096, which did
  not change any verdict.
- **Reported:** 2026-12-25, upstream as openvinotoolkit/openvino issue
  #41576 (https://github.com/openvinotoolkit/openvino/issues/41576). The
  status above is otherwise unchanged: open, upstream.
- **Correction (2026-12-27, the upstream trace and the D-0089 impact
  study): one range per output channel is not computed correctly; the
  compiler drops that weight quantizer.** The entry above is kept as
  written. Two of its sentences are wrong. "The same weights with one
  range per output channel are 0.0038 away, f16 error": the 0.0038 is the
  weight quantizer's effect missing on the NPU. "Reducing the depthwise
  weight limits to one per output channel ... makes the NPU agree with
  the CPU": the NPU then computes those depthwise convolutions with
  unquantized weights. What is true, in Intel's public npu_compiler at
  2504676 built from source (N0, `C:\dev\n0`), whose blobs for these
  graphs equal the installed compiler's apart from `info.compiler.hash`:
  - **Limits of shape (G, 1, 1, 1, kw), NNCF's form.** UnrollGroupQuantize
    returns early when the FakeQuantize feeds a GroupConvolution
    ([`unroll_group_quantize.cpp` L104-L106](https://github.com/openvinotoolkit/npu_compiler/blob/2504676f126743605ce9551f23d108775e32e262/src/vpux_compiler/src/dialect/IE/transforms/passes/unroll_group_quantize.cpp#L104-L106)).
    SplitFakeQuant refuses limits that vary on two axes
    ([`split_fake_quant.cpp` L188-L194](https://github.com/openvinotoolkit/npu_compiler/blob/2504676f126743605ce9551f23d108775e32e262/src/vpux_compiler/src/dialect/IE/transforms/passes/split_fake_quant.cpp#L188-L194),
    [`quantization.cpp` L255-L264](https://github.com/openvinotoolkit/npu_compiler/blob/2504676f126743605ce9551f23d108775e32e262/src/vpux_compiler/src/dialect/IE/utils/quantization.cpp#L255-L264)).
    So the FakeQuantize runs as the prebuilt SHAVE `fake_quantize`
    kernel, which `tile-act-shave-kernel-task` splits into channel blocks
    (8 and 8 for 16 channels, 16 and 8 for 24, 16 and 16 for 32); the per
    channel limits are lost inside the prebuilt kernel. If each block
    applies its first row of limits to all its channels, numpy gives
    0.2542, the issue's number. The trace's work dir is
    `C:\dev\n0\work\upstream-41576` (`static_check.py`, `excerpts.txt`).
    This part of the entry stands: the compiler miscomputes it.
  - **Limits of shape (G, 1, 1, 1, 1).** SplitFakeQuant's "Legacy model"
    branch
    ([`split_fake_quant.cpp` L431-L457](https://github.com/openvinotoolkit/npu_compiler/blob/2504676f126743605ce9551f23d108775e32e262/src/vpux_compiler/src/dialect/IE/transforms/passes/split_fake_quant.cpp#L431-L457))
    replaces a FakeQuantize on a constant stored as a float, whose limits
    are not one value and whose input and output ranges are equal, with
    the unquantized constant (location `const_no_rescale`); with ranges
    that differ by one common ratio it rescales the constant instead
    (L458-L464, `const_rescaled`). On the trace's reproducer the
    FakeQuantize count goes from 1 to 0 at `split-fake-quant`, and
    unquantized weights give exactly the 0.0035 `static_check.py`
    computes.
  - **NNCF's three models with the reduced limits, measured**
    (`scripts/d0089_impact.py`, `experiments/p7/nncf/d0089-impact.json`,
    prediction `d0089-impact`). Every reduced depthwise weight quantizer
    takes the legacy branch: 17 of 17 in `mobilenet_v2`, 11 of 11 in
    `mobilenet_v3_small`, 16 of 16 in `efficientnet_b0`, each
    `const_no_rescale`, and those layers reach the DPU with f16 weights.
    The installed blobs are the probe's (the shas in
    `experiments/p7/nncf/attribution.json`), and the self-built
    compiler's equal them apart from the hash. As NNCF built them the same
    quantizers are kept (none fires) and run as the SHAVE kernel. So the
    probe showed that the per kernel column form is what makes the
    outputs wrong; it did not show that the compiler computes a per output
    channel weight quantizer.
  - **The probe's minimal graphs.** Rebuilt the same way, the "int8
    weights" graphs (an f16 constant, a Convert, a FakeQuantize per output
    channel) take the branch for the depthwise convolution with no
    activation quantizer (0.0038) and with one (0.0041), and for the dense
    convolution (0.0061). The per kernel column graph (0.341) keeps its
    FakeQuantize.
  - **No reported result is affected.** NNCF's `resnet18`, whose NPU
    top-1 (57.0) and device time (228 / 229) the README reports, reaches
    the compiler with every weight stored as i8 (NNCF's weight
    compression; no depthwise layer, so no Reshape blocks it): 21 weight
    quantizers on i8 constants, all quantized, none on a float constant,
    and all 21 contractions on the DPU with quantized weights. Its
    installed blob is the reported one (66df69f6...), and the self-built
    compiler's equals it apart from the hash. This project's own INT8
    builds lower weights as i8 constants (ADR 0038): all 62 IRs behind a
    committed INT8 result (P7 and P8 accuracy, latency and throughput,
    P8's levels and mixed precision, the QDQ microbenchmarks), rebuilt
    with the shas their records hold, have 1899 weight quantizers, every
    one on an i8 constant and quantized, and none on a float constant.
    The 18 contractions with float weights, in three `-O2` builds, are the
    layers the mixed precision policy keeps in FP16, with no weight
    quantizer. The branch fires in none, and every quantized contraction
    reaches the DPU with quantized weights; the 45 compiled by PLUGIN
    reproduce their reported blobs, and the self-built compiler's blobs
    equal them apart from the hash. The 17 reported with DRIVER can be
    shown only at the IR and through the self-built PLUGIN compiler: the
    DRIVER compiler is inside the NPU driver and does not run with the
    NPU hidden. No new defect was opened.
  - **Upstream:** issue #41576 was corrected on 2026-12-27, an edit of the
    body dated that day and comment
    https://github.com/openvinotoolkit/openvino/issues/41576#issuecomment-8111050441.

  The status is unchanged: open, upstream, reported.

### D-0090 calibration refused a tensor that is 0 on every image

- **Found:** 2026-12-24, P7, calibrating `mobilenet_v3_small`.
- **Reproduce:** at 700c04e, `scripts/calibrate.py --members
  mobilenet_v3_small` stops with `CalibrationError: no candidate range for
  the asymmetric MSE search`.
- **What was wrong:** a squeeze and excitation ReLU (`op:12`) is 0 on all
  300 calibration images; with `min == max` the asymmetric MSE grid had no
  range with `hi > lo`.
- **Resolved:** 2026-12-24, 5135012. Every method gives a constant tensor
  its single point, which `MIN_RANGE` widens; a test covers all eight
  configurations.

### D-0091 the guard's attribution fit called an applied quantizer dropped

- **Found:** 2026-12-24, P7, on `resnet18` at `entropy-symmetric`.
- **Reproduce:** the guard of f590303 (schema 1) failed the model with the
  classifier input quantizer's coefficient at 0.62 (standard error 0.027);
  compiling the model without that quantizer changes the device's output by
  0.95 of the reference's change, so it was applied. The same fit is
  singular on `mobilenet_v3_small`, which has four inert quantizers, and
  failed all eight of its configurations.
- **What was wrong:** the least squares fit treats the device's f16
  deviation as noise independent of the quantizers' effects; it is not,
  and a quantizer with a small effect absorbs it.
- **Resolved:** 2026-12-24, b069725 and 5a3fbbd: the gate is the device
  differential per quantizer, proven red per model by a planted quantizer
  the compiler drops (or the doctored model where the compiler keeps the
  planted one); attribution stays in the report as evidence (ADR 0050).

### D-0092 a listing header's SPDX strings made reuse lint fail

- **Found:** 2026-12-24, P7, running `reuse lint` before a commit.
- **Reproduce:** at 593f9bb, `reuse lint` reports an invalid SPDX license
  expression `MIT",` in `python/npu_suite/dataset.py`.
- **What was wrong:** `write_listing` holds the listing's own SPDX header
  as Python strings, which reuse parses as this file's.
- **Resolved:** 2026-12-24, cd92795: the lines sit between
  `REUSE-IgnoreStart` and `REUSE-IgnoreEnd`.

### D-0093 the NPU compiler drops activation quantizers of this project's own INT8 models (withdrawn, D-0100)

- **Found:** 2026-12-24, P7, by the D-0080 guard's device differential
  (schema 2, `scripts/int8_guard.py`, ADR 0050).
- **Reproduce:** at e9bb5c3, using the calibration files of 5135012, run
  `python scripts/int8_guard.py --work <dir> --members efficientnet_b0
  [--compiler-type DRIVER]`. Then read `differential.rows` of the failing
  reports in `experiments/p7/guard/`. In each of the following, removing
  the named pair changes the reference's output and leaves the device's
  unchanged (device effect exactly 0), so the compiled blob already lacked
  that pair:
  - PLUGIN drops `efficientnet_b0`'s `node_mean_11` (the input of a squeeze
    and excitation block's first 1x1 convolution) at `minmax-symmetric`,
    `minmax-asymmetric` and `percentile-symmetric`.
  - At `percentile-asymmetric`, PLUGIN gives `node_mean_11` a ratio of
    0.44, with a direction unrelated to the quantizer's.
  - DRIVER drops `node_mean_11` at `entropy-asymmetric` and `node_mean_1`
    at `mse-asymmetric`.
  - Both compiler types drop `mobilenet_v3_small`'s `node_relu_6` at
    `minmax-symmetric`. The effect there is 10.3 at the regular input
    scale and none at the stress scale.

  Every other configuration of these two members passes, as do all
  configurations of the other nine CNNs.
- **What is wrong:** upstream, not this project's code. Intel's NPU
  compiler removes a FakeQuantize that the IR asks for and that a
  quantized convolution consumes. Whether it does depends on the scale
  that the calibration gives the pair, and the two compiler types differ.
  The IR is the same for both.
- **Status:** open, upstream (driver 32.0.100.4841, OpenVINO 2026.5.1,
  compiler versions 524293 for PLUGIN and 524290 for DRIVER). It is
  related to D-0080 (openvinotoolkit/openvino #40750). The guard excludes
  every configuration that drops a pair. ADR 0054 moves both members to
  DRIVER, which the brief prescribes. For `efficientnet_b0`, 6 of 8
  configurations pass with DRIVER against 4 with PLUGIN. For
  `mobilenet_v3_small` it is 7 of 8 with either compiler.
- **Correction (2026-12-25, P9): not a compiler defect as far as shown;
  superseded by D-0100.** The entry above is kept as written. Its
  inference, "device effect exactly 0, so the compiled blob already lacked
  that pair", does not hold. The P9 recheck
  (`experiments/p9/d0093-recheck/`, 1550e99) rebuilt all eight
  configurations, with modules and blobs byte identical to the committed
  reports, and reproduced every ratio (0.000, and 0.442 at
  `percentile-asymmetric`). It then compiled each model with and without
  the named pair and ran both blobs on 28 inputs (the four guard images at
  gains 0.25, 0.5, 1, 2 and 4, and 8 seeded noise inputs): the NPU outputs
  differ on 4 to 19 of the 28 in every case (`presence.json`), so every
  pair is in its blob. The device is deterministic (`determinism.json`: 0
  differences over 4 runs of 28 inputs, two compiles, one blob), and
  `NPU_QDQ_OPTIMIZATION` NO and YES leave every blob byte identical
  (`reproduce.json`). The pair's effect at the guard's input is rounding,
  not its clamp, in every case but `node_mean_1` at `mse-asymmetric`
  (`clamp.json`), and rounding reaches the logits only where it tips a
  later quantizer: on some inputs and not others, and on different inputs
  in f16 on the device than in float64. Nothing here is an upstream bug,
  so nothing was reported. The eight configurations stay excluded from
  every 3.0.0 result: the gate is conservative and an excluded build never
  produced a wrong number.

### D-0094 the calibration tensor cache was keyed by the transform's name

- **Found:** 2026-12-24, P7, reading `experiments/p7/nncf/resnet18-PLUGIN.json`.
- **Reproduce:** at 5db9fa3, `scripts/nncf_ptq.py tensors --member
  resnet18` after the same for `mobilenet_v3_small`: the cache file is named
  by the transform's parameters, which the two models share, but its key
  held the transform's name, so the second call recomputed the file and
  the NNCF report of the first recorded the other model's transform.
- **What was wrong:** the tensors were the same, the parameters being
  equal; the record was wrong, and two processes evaluating such models at
  once could have rewritten the file under each other. Checked after the
  fix: `resnet18`'s and `mobilenet_v3_small`'s FP32 ImageNetV2 runs,
  repeated from freshly computed tensors in a clean worktree at e9bb5c3,
  give the same ranks and top-1 classes as the committed files, image for
  image.
- **Resolved:** 2026-12-24, e9bb5c3: the key is the parameters (resize,
  crop, interpolation, mean, std); `nncf_ptq.py check` records the member's
  own transform after checking the parameters match. The NNCF reports were
  rewritten by rerunning the script.

### D-0095 the NNCF check judged agreement at the stress scale only

- **Found:** 2026-12-24, P7, by the ImageNetV2 run of NNCF's
  `efficientnet_b0`, which had passed its check.
- **Reproduce:** at 4bbc92f, run `scripts/nncf_ptq.py check --member
  efficientnet_b0` on NNCF 3.5.0's default quantization. It passes, with
  an agreement ratio of 0.011 on the guard's stress inputs (four times the
  regular scale). `scripts/evaluate.py run --member efficientnet_b0
  --variant nncf --dataset imagenetv2` then gives top-1 0.09 percent,
  which is chance (`experiments/p7/d0095/efficientnet_b0-nncf.json`). It
  took 334 s against 9 s for this project's INT8 build. A probe in
  scratch, not committed, ran the same IR on OpenVINO's CPU plugin over
  the first 500 ImageNetV2 images: 68.2 percent top-1 there, against 0 on
  the NPU.
- **What was wrong:** at the stress scale nearly every activation clamps
  at its quantizer's limits. A device that computes the clamped graph
  agrees with the CPU there, whatever it does at the scale of real images.
  This project's own guard does not have the hole, because its bound
  check runs on the regular inputs.
- **Resolved:** 2026-12-24, in f918b08 and 67df92a. The check now also
  requires the NPU to be nearer the CPU's quantized output than the whole
  effect of quantization on the regular inputs, `|npu - q| < |q - r|`. It
  records how many of the four top-1 classes match the CPU. `evaluate.py`
  requires the whole report to pass, not only its profile. The first try
  asked for half the effect, as at the stress scale. NNCF's `resnet18` then
  failed at 0.52 with all four top-1 classes matching, because at the
  regular scale a quantizer's rounding is the size of the NPU's f16 error.
  The three wrong models are at 4.06 to 16.7 with no top-1 class matching.
  The threshold of 1.0 was set after seeing those numbers, and that is
  disclosed in the script. All four NNCF reports were rerun: only
  `resnet18` passes. The upstream part, NNCF's `efficientnet_b0` being
  wrong on the NPU, joins D-0089.
- **Attribution, corrected by the P7 audit (ADR 0055):** "NNCF's
  `efficientnet_b0` being wrong on the NPU" is the compiler's doing, not
  NNCF's. The model is wrong only on the NPU, through the depthwise weight
  quantizers of D-0089. On the CPU it computes NNCF's quantization
  faithfully, and on the Imagenette selection split it scores 72.0
  percent top-1 against FP32's 87.0. That 15.0 point loss is NNCF's. The
  ImageNetV2 probe above stays as it was written; the audit did not use
  ImageNetV2.

### D-0096 the NNCF check's bypassed reference also removed the depthwise weight quantizers

- **Found:** 2026-12-24, P7 audit (ADR 0055), by
  `scripts/nncf_attribution.py`. Its first variant made NNCF's per channel
  activation quantizers per tensor. It changed 34 FakeQuantize ops of
  `mobilenet_v2`, which has only 17 per channel activation quantizers.
- **Reproduce:** at 7046026, `bypassed()` in `scripts/nncf_ptq.py` on
  NNCF's `mobilenet_v2` removes 81 FakeQuantize ops and leaves none. NNCF
  3.5.0 writes a depthwise convolution's weights as an f16 Constant, a
  Convert, a Reshape to the 5D GroupConvolution layout and then a
  FakeQuantize. The check named a quantizer by the type of its input's
  producer, and a Reshape is not a Constant or a Convert, so it counted
  these 17 weight quantizers as activation quantizers. The same happened
  to 11 of `mobilenet_v3_small`'s 90 and 16 of `efficientnet_b0`'s 238.
  `resnet18` has no depthwise convolution and was not affected (30
  removed before and after, checked on the CPU).
- **Test:** `test_the_nncf_bypass_keeps_a_depthwise_weight_quantizer` in
  `test/Python/test_quantization_audit.py` builds one activation
  FakeQuantize and one weight chain Constant, Convert, Reshape,
  FakeQuantize, GroupConvolution. Before the fix it failed with
  `assert 2 == 1` (both removed).
- **What was wrong:** the bypassed model `r` of the NNCF check, and the
  doctored blob built from it, had the depthwise weights in float as well.
  So "the effect of bypassing every activation FakeQuantize" also held
  the depthwise weight quantization. The check's verdicts did not depend
  on it: all three models failed before and fail after.
- **Resolved:** 2026-12-24, 86dd974. A quantizer whose input reaches a
  Constant through Convert, Reshape, Unsqueeze, Squeeze or Transpose is a
  weight quantizer, and the bypass keeps it. The three reports were
  measured again at f15c195 (commit 9c622ab). Before and after:

  | Model | FakeQuantize removed | Stress ratio | Regular ratio | Doctored ratio | Passed |
  |---|---|---|---|---|---|
  | `mobilenet_v2` | 81, now 64 | 1.984, now 2.000 | 16.691, now 18.923 | 0.999, now 2.053 | no, still no |
  | `mobilenet_v3_small` | 90, now 79 | 1.332, now 1.341 | 4.158, now 4.579 | 0.999, now 1.604 | no, still no |
  | `efficientnet_b0` | 238, now 222 | 0.011, now 0.012 | 4.056, now 4.049 | 1.048, now 0.012 | no, still no |

  For `efficientnet_b0`, the doctored model with only its activation
  quantizers removed now agrees with the CPU at the stress scale, so that
  clause has no power on this model. The regular scale clause (D-0095)
  still rejects it. No accuracy or latency number depended on these
  reports, because the three models were already excluded.

### D-0097 the audit's culprit record read a Gemm's bias as its weights

- **Found:** 2026-12-24, P7 audit (ADR 0055). `scripts/quant_audit.py
  localize --member mobilenet_v2 --config entropy-symmetric` stopped with
  `numpy.exceptions.AxisError: source: axis 1 is out of bounds for array
  of dimension 1`. It had finished the sweep and was writing the record of
  a culprit that feeds the classifier.
- **Reproduce:** at b0bd63c, run that command. The classifier is an ONNX
  Gemm, which imports as an `npu.matmul` and an `npu.add` of its bias, both
  named `node_linear`. The script found a quantized op's float counterpart
  by name alone, and of the two ops with that name it took the last one,
  the add. It then read the add's 1-D bias as the matmul's weights.
  `high-sqnr` looked ops up the same way.
- **Test:** `test_the_float_counterpart_of_a_matmul_is_not_its_bias_add`
  in `test/Python/test_quantization_audit.py`. It was written against a
  helper that kept the old lookup, and failed with `assert
  Operation(result='%3', name='add', ...) is Operation(result='%1',
  name='matmul', ...)`.
- **What was wrong:** the audit tool, not the compiler. For a matmul the
  mistake raises rather than returns. For a convolution the bias is the
  conv's own operand and the name is unique. So none of the committed
  records relied on it:
  - every culprit in the committed `mobilenet_v3_small` localizations
    feeds a convolution;
  - the high SQNR file, regenerated after the fix, has the same layers to
    the digit (ccb2e59).
- **Resolved:** 2026-12-24, 4013a32. `npu_quant.audit.float_counterpart`
  matches the name and the op type, and refuses anything other than
  exactly one match. Both subcommands use it. The `mobilenet_v2` entropy
  localizations were run after the fix.

### D-0098 the audit's per channel counterfactual clipped a pair stored i8

- **Found:** 2026-12-24, P7 audit (ADR 0055). `scripts/quant_audit.py
  localize --member efficientnet_b0 --config minmax-symmetric --skip-weights`
  reported its culprits quantized per channel at 52 of 500 selection images
  and -3.35 dB. That is worse than with the culprits in float (420, 11.82
  dB) and worse than the model as built (-1.41 dB). The asymmetric runs had
  given the per channel and the float counterfactuals within a few images
  of each other.
- **Reproduce:** at b0bd63c, run that command. `per_channel_minmax` gives
  `ui8` zero points, 0 to 255. Symmetric quantization stores a SiLU's
  output, which dips below 0, as `i8`, and `per_channel` kept the pair's
  storage type. Every zero point above 127 then clipped the grid it
  defined.
- **Test:** `test_per_channel_zero_points_fit_the_pairs_storage` in
  `test/Python/test_quantization_audit.py`. Before the fix it failed with
  `Failed: DID NOT RAISE ValueError`.
- **What was wrong:** the audit tool, not the compiler. Only pairs stored
  `i8` were affected, and the first result from such a pair was the one
  above, which was never committed. Every culprit of the committed
  localizations is stored `ui8`: `mobilenet_v3_small` at
  `percentile-asymmetric` and `minmax-asymmetric`, `efficientnet_b0` at
  `minmax-asymmetric`, and `mobilenet_v2` at `entropy-symmetric`.
- **Resolved:** 2026-12-24, 9457bcd. `per_channel_minmax` takes the
  storage type, and for `i8` it lowers the zero points by 128, which is the
  same grid. `per_channel` refuses a zero point outside the pair's
  storage. The `efficientnet_b0` `minmax-symmetric` localization was run
  again after the fix.

### D-0099 with the hard sigmoid fold and no mixed precision, DRIVER drops a quantizer of mobilenet_v3_small (withdrawn, D-0100)

- **Found:** 2026-12-25, P8, by the D-0080 guard's device differential on
  the leave one out variant `O2-no-mixed-precision` of
  `mobilenet_v3_small` (`experiments/p8/guard/`).
- **Reproduce:** at f585604, run `python scripts/int8_guard.py --work
  <dir> --members mobilenet_v3_small --configs
  O2-no-mixed-precision,O2-no-fold-hard-sigmoid-no-mixed-precision
  --compiler-type member --out <dir>`. The first report fails: removing
  the pair `node_mean_4/dequantize` (the input of a squeeze and excitation
  block's first 1x1 convolution) changes the reference's output and leaves
  the device's unchanged (ratio 0.000), so the blob lacks that pair. The
  second report, the same build without the fold, passes, and its blob is
  byte identical to the P7 headline build's (d0fc1e1193f6). A second run
  of the first gave the same result.
- **What is wrong:** upstream, not this project's code: the same family
  as D-0093, a FakeQuantize at a squeeze and excitation input that Intel's
  compiler removes. The fold changes only the constants of the gate's
  convolution and turns the hard sigmoid into a clamp; the quantizer that
  is dropped sits in another block, before its first convolution. The IR
  asks for it, and the reference interpreter and onnxruntime compute with
  it.
- **Consequence:** `O2-no-mixed-precision` of `mobilenet_v3_small` is not
  INT8 as asked, so no accuracy or latency number of it exists. The -O2
  build itself (with the policy) and `O2-no-fold-hard-sigmoid` pass their
  guards. The acceptance step of ADR 0057 compares against the P7 headline
  build instead (byte identical to -O2 without the fold and the policy),
  and the ablation has no mixed precision comparison for this member.
- **Status:** open, upstream (driver 32.0.100.4841, OpenVINO 2026.5.1,
  DRIVER compiler 524290). The guard is what catches it, and it stays on
  every INT8 build.
- **Correction (2026-12-25, P9): not a compiler defect as far as shown;
  superseded by D-0100.** The entry above is kept as written; "so the blob
  lacks that pair" does not hold. The P9 recheck
  (`experiments/p9/d0093-recheck/`, case 8) reproduced the module, the
  blob (a6c7e71e4f11) and the ratio 0.000, then ran the blobs with and
  without `node_mean_4/dequantize` on 28 inputs: the NPU outputs differ on
  22 of them, so the pair is in the blob, inert on the device at the
  guard's inputs only. Its effect at the guard's input is rounding
  (`clamp.json`). The consequence above stands as a fact about 3.0.0: no
  number of `O2-no-mixed-precision` exists, so ADR 0057 has no mixed
  precision comparison for `mobilenet_v3_small`; but its reason was the
  guard's conservative verdict, not a compiler defect.

### D-0100 the guard's differential read "no device change at four inputs" as "the compiler dropped the pair"

- **Found:** 2026-12-25, P9, by the upstream double check before
  reporting D-0093 and D-0099, then reproduced in the repository
  (`experiments/p9/d0093-recheck/`).
- **Reproduce:** at 1550e99, with `NPU_SUITE_CACHE` and `NPU_TOOLS_DIR`
  set, run `python experiments/p9/d0093-recheck/recheck.py STAGE --work
  <dir>` for the stages `reproduce`, `presence`, `clamp` and
  `determinism`, in the suite venv (the guard images need Pillow). The
  nine cases of `cases.json` are the eight P7 exclusions (D-0093) and the
  P8 one (D-0099). `reproduce` gives the guard's verdict again on the
  committed blobs (ratio 0.000 in eight cases, 0.442 in one). `presence`
  compiles each model without its pair and finds the two blobs' outputs
  different on 4 to 22 of 28 inputs in all nine cases.
- **What was wrong:** this project's inference, in
  `npu_quant.guard.differential_check` and its docs. The differential
  compares the device's change with the reference's on the guard's four
  inputs at one scale, and wrote a ratio below 0.5 as `dropped`, "the
  compiled blob lacks the pair". That holds only if the pair's effect
  reaches the outputs on those inputs. A pair whose effect is sparse
  rounding reaches them only where it tips a later quantizer, which can
  happen on none of four inputs on the device and on some of them in
  float64. The gate itself was never wrong in the unsafe direction:
  excluding a configuration never produced a wrong number.
- **Resolved:** 2026-12-25, e6014d5. The verdict is now "inert on the
  device at the guard's inputs" (`device_inert`, a `verdict` per row);
  `device_inert()` reads the `dropped` key of the reports committed
  before; the gate (`passed`) is unchanged. A second stage,
  `int8_guard.py --stage presence` and `guard.presence_check`, separates a
  pair that is in the blob (outputs differ on some of 28 inputs) from one
  these inputs cannot distinguish, with a test each way. D-0093 and
  D-0099 carry a correction. **Consequences**, stated in ADRs 0054 and
  0057 and in QUANTIZATION.md: the nine configurations were excluded on a
  basis that does not hold; ADR 0054's reason for DRIVER on
  `efficientnet_b0` and `mobilenet_v3_small` does not hold either, and
  DRIVER stays for 3.0.0 because switching would change blobs that were
  measured; whether ADR 0052's rule would pick another headline with the
  configurations readmitted cannot be said, because no committed selection
  split run of them exists (ADR 0054). Revisiting the compiler type is
  post-release work. No ImageNetV2 run was made.


### D-0101 npu_agreement.py read npu-compile's outputs from the wrong directory when `--work` was relative

- **Found:** 2026-12-25, P9, by the fresh clone run of the quickstart
  (`docs/ENGINEERING_LOG.md`, P9).
- **Reproduce:** at 827ccfd, from the repository root,
  `python scripts/npu_agreement.py --suite --members lenet --json
  out/lenet.json --work out/agree` fails with `FileNotFoundError` on
  `out\agree\lenet\lenet.manifest.json`.
- **What was wrong:** this project's harness, `scripts/npu_agreement.py`.
  It runs npu-compile in a fresh process with its working directory set
  to `python/`, and passed it the model and output paths as given. A
  relative `--work` therefore made npu-compile write under
  `python/out/agree`, and the script then read the manifest from
  `out/agree` beside the root. Every committed run used an absolute or
  temporary work directory, so no result was affected.
- **Resolved:** 2026-12-25, 4c58f06. `npu_compile()` resolves both paths
  before it starts npu-compile. `test/Python/test_npu_agreement_paths.py` fails
  before the change and passes after it. No compiler code changed, so the
  levels check and the guard were not rerun (the brief's rule for a QA
  defect).

## Option 2 (from 2026-12-25)

Entries from here on were found in Option 2's N phases. Intel's build
problems are logged as upstream, with the evidence; nothing is reported
upstream from here (the orchestrator decides).

### D-0102 OpenVINO's ENABLE_QSPECTRE adds no /Qspectre with MSVC (upstream)

- **Found:** 2026-12-25, N0, comparing the self-built compiler's compile
  flags with the ones Intel's PDB records (`-Qspectre` on every unit).
- **Reproduce:** configure `openvinotoolkit/openvino` at 88f8c6bf7c46 with
  MSVC and `-DENABLE_QSPECTRE=ON` (the N0 configure,
  `experiments/n0/scripts/configure.cmd`, without the two
  `CMAKE_*_FLAGS` lines). The configure prints
  `ENABLE_QSPECTRE = OFF`, and no unit's `FLAGS` in `build.ninja` carry
  `/Qspectre` except a few third party targets that set it themselves.
- **What was wrong:** upstream, in OpenVINO's build. The option is
  `ov_dependent_option(ENABLE_QSPECTRE ... OFF "CMAKE_CXX_COMPILER_ID
  STREQUAL MSVC" OFF)` in `cmake/developer_package/features.cmake`. In a
  CMake condition the unquoted `MSVC` names a variable, which is `1` with
  MSVC, so the test compares `MSVC` with `1`, is false, and forces the
  option to its fallback, OFF, whatever the user passed. Later revisions
  were not checked.
- **Worked around:** `/Qspectre` in `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`.
  The first LLVM build, made before this was found, was redone with the
  flag. `/Qspectre` inserts speculation barriers and does not change what
  the program computes; the blob comparison was made with the flag on.

### D-0103 the compiler build needs more memory than a 31.5 GB laptop has free (upstream)

- **Found:** 2026-12-25, N0, when a commit limit watchdog stopped the
  compiler build five times (`experiments/n0/build.json`,
  `commit_watchdog`).
- **Reproduce:** build `openvino_intel_npu_compiler` from npu_compiler
  2504676 with MSVC 14.44 (`experiments/n0/scripts/`) on a machine
  with 31.5 GB of RAM, a 2 GB page file and about 21 GB already committed
  by other programs. At 3 jobs and more, committed memory reaches the
  limit; at 1 job, `cost_model_data_6_1.cpp` alone takes 9.2 GB of private
  memory in one `cl.exe`. The final link of the DLL with a full PDB
  (`/DEBUG`) passes a 14.5 GB working set with 2.4 GB of RAM left.
- **What was wrong:** upstream, a build requirement more than a fault.
  The four `cost_model_data_*.cpp` units include generated headers that
  hold the cost models as C++ arrays; for NPU60XX,
  `cost_model_cache_data_6_1.hpp.inc` is 188 MB of text. npu_compiler's
  requirements recommend 32 GB of RAM; at that size there is no room for
  a full PDB link beside anything else.
- **Worked around:** the four units built one at a time
  (`build-costdata.cmd`), the rest at 6 jobs, and the final links with
  `_LINK_=/DEBUG:FASTLINK` (`build-npu-link.cmd`), which keeps
  `/OPT:REF /OPT:ICF` and leaves the debug types in the object files.
  Nothing is compiled at link time (no `/LTCG`), so only the debug
  information should differ; that was not checked against a full PDB
  link. The blob comparison used that DLL.

### D-0104 HARDWARE_NOTES ELF-02 left out the flag the ELF writer adds to relocation sections

- **Found:** 2026-12-26, N1, by the cross-check (`scripts/n1_crosscheck.py`)
  the first time it ran against the notes as committed at 34d1446.
- **Reproduce:** at 34d1446 with the N1 work under `C:\dev\n0\work\n1`,
  run `scripts/n1_crosscheck.py --out <file>`: ELF-02 disagrees in 65 of
  290 sections, every one a `rela.*` section, whose flags in the blob
  (0x40, 0x300040, 0x500040) carry 0x40 beyond the flags in the
  ELF-dialect IR (none, or the JIT and USER flags).
- **What was wrong:** the note listed the vendor section flags and implied
  that a section's flags are the ones the compiler gives it. The ELF writer
  of npu_compiler_elf 5f0cf38 adds the standard `SHF_INFO_LINK` (0x40) to
  every relocation section when it finalizes the file
  (`core/src/writer/relocation_section.cpp`:54, `Section::maskFlags` in
  `core/src/writer/section.cpp`:75-77, the constant in
  `core/include/vpux_elf/types/section_header.hpp`:47). The note was
  written from the vendor flag table alone.
- **Resolved:** 2026-12-26, 39c7fe4. The note says what the writer adds and
  cites it; the cross-check expects the IR flags with 0x40 added for
  `SHT_RELA` sections and agrees on all 290 sections. The decoder prints
  flags as they are and did not change.

### D-0105 HARDWARE_NOTES VAR-02 said a group's last variant always has workload_odu_auto_upd set

- **Found:** 2026-12-26, N1, by the cross-check in the same first run.
- **Reproduce:** as D-0104: VAR-02 disagrees for 38 of the 44 DPU variants,
  each the only variant of its group, where `workload_odu_auto_upd` is 0
  and the note said 1.
- **What was wrong:** the NPUReg50XX lowering writes the field from the
  VPUIPDPU `DPUGroup` op's `isLastVariant` attribute alone (npu_compiler
  2504676, `VPUIPDPU2NPUReg50XX/dpu_variant_rewriter.cpp`:66), and the
  VPUIPDPU lowering sets that attribute only when the invariant has more
  than one variant (`VPUIPDPU/passes/rewriters/dpu_variant_rewriter.cpp`:69).
  The note followed the barrier rule (BAR-06), where a one-variant group's
  variant counts as last; the two rules differ.
- **Resolved:** 2026-12-26, 2d9bef3. The note says the field follows
  `isLastVariant` and cites both lines; the cross-check expects the
  attribute's value and agrees on all 44 variants, the set case on the
  three multi-variant groups of the depthwise member. The decoder reports
  the raw field and did not change.

### D-0106 An IE module without locations is not a valid hand-off: Intel's location verifier refuses lenet's

- **Found:** 2026-12-27, N2, in the first trial of the Stage C comparison,
  on the IR level route for `lenet`.
- **Reproduce:** with the N0 build and the NPU hidden, run
  `vpux-translate --platform=NPU5010 --import-IE lenet.xml -o lenet.ie.mlir`
  (no `--mlir-print-debuginfo`), then
  `vpux-opt --platform=NPU5010 --default-hw-mode --lower-VPUIP-to-ELF=...`
  on it: `vpux-opt` stops in the location verifier pass with "Found 2
  duplicated names after full verification". With
  `--mlir-print-debuginfo` on the import the same route passes and gives
  the installed ELF apart from the hash.
- **What was wrong:** the route N1 documented (`docs/OPTION2.md`, "How to
  produce the compiler's view", and `scripts/n1_compiler_view.py`) imports
  without locations, and Stage A of N2 recorded that the convolution
  member passes with or without them. That held for the single-layer
  networks it was checked on, not in general. Intel's location verifier, run as a pass inside the
  pipeline, accepts an op at a file location and otherwise requires a
  fused location with a name unique in the module; without debug info the
  printed module carries no layer names, and the full verification after
  the pipeline found two ops whose names clash. Which pass gives the
  clashing ops their names was not traced; the observed fact is enough to
  rule the form out. Ours: the N2 records and scripts took the
  single-layer result as general until `lenet` ran.
- **Resolved:** 2026-12-27, in N2. `scripts/n2_hybrid.py` imports with
  `--mlir-print-debuginfo`, and the emitter writes a unique fused location
  on every op (ADR 0065), so neither route depends on it. The N1 route is
  unchanged for its seven single-layer members, where it was checked; the
  OPTION2.md N1 section now notes that a multi-layer network needs the
  locations.

### D-0107 The N3 validator's first barrier check took one consumer off the final barrier

- **Found:** 2026-12-27, N3, Stage E, running the first draft of
  `scripts/n3_validate.py` over the Intel blobs of N1 and N2 before it was
  committed.
- **Reproduce:** in `check_barrier_counts`, subtract 1 from the declared
  consumer count of the configuration the managed mapped inference names
  as `MMI_final_barrier`, and run
  `scripts/n3_validate.py C:\dev\n0\work\n3\ref\conv.tiles1.blob`:
  the check reports the final barrier with one consumer fewer declared
  than the decoded tasks that wait on it, on an Intel blob.
- **What was wrong:** the draft took the extra consumer the final barrier
  carries for the runtime (`config_option_utils.cpp:284-292`) to be in the
  barrier configuration descriptor. It is added only to the words the
  barrier programming DMAs write to the FIFO; `program.managedBarrier`'s
  `tb_consumer_count` for the final barrier counts the tasks alone (0 in
  every blob checked). Ours: a rule applied to the wrong structure. The
  same corpus run found that `lenet`'s barriers count more tasks than the
  decoded ones: npu-objdump does not decode SHAVE invocations, so a blob
  with them cannot be counted exactly.
- **Resolved:** 2026-12-27, in N3, before the first commit of the
  validator (d8d82a6). The check compares the configurations with the
  decoded tasks per physical barrier as they are, and in a blob with SHAVE
  invocations allows up to that many tasks more than decoded, with a note.
  It passes on all 23 Intel blobs and fails on a blob whose barrier count
  is changed by one (`test_barrier_counts_fails_on_a_wrong_producer_count`).

### D-0108 The N3 validator's barrier FIFO window covered one tile's barriers

- **Found:** 2026-12-27, N3, Stage E, in the same corpus run as D-0107.
- **Reproduce:** set the barrier FIFO window in `REGISTER_WINDOWS` to
  `BARRIERS_PER_TILE * FIFO_WINDOW` (512 bytes) and run the validator on
  `C:\dev\n0\work\n3\ref\conv.default.blob`, Intel's three-tile blob:
  `dma_addresses` reports the destination of the barrier programming DMA,
  1,520 bytes from 0x2F010000, as in no declared buffer, CMX tile or
  hardware FIFO.
- **What was wrong:** the window assumed the barrier FIFO holds one tile's
  16 barriers. The 5010 has 16 barriers on each of 3 tiles
  (`attributes.cpp:55-56`, PLAT-04) behind one FIFO address, one 32 byte
  slot per physical barrier. Ours: one tile's figure used for the
  platform's. The one-tile blobs never reached past 512 bytes, so only the
  three-tile corpus showed it.
- **Resolved:** 2026-12-27, in N3, before d8d82a6: the window is
  `PLATFORM_TILES * BARRIERS_PER_TILE * FIFO_WINDOW`, with the citations
  beside it.

### D-0109 At layers other than the reference, the emitter's plan is not Intel's

- **Found:** 2026-12-27, N3, Stage E, compiling three more convolutions
  with the emitter and with the installed compiler at one tile
  (`experiments/n3/comparison.json`, `other_layers`).
- **Reproduce:** write an ONNX FP16 convolution with bias of 32 channels
  at 28x28 3x3 (or 16 to 32 channels at 16x16 1x1, or 32 to 16 channels at
  32x32 3x3 stride 2), compile it with `npu-compile --backend native` and
  with `scripts/n3_reference.py child --extra '{"NPU_TILES": "1"}'`, and
  compare with `scripts/n3_compare.py compare`: Intel's blob has three DMA
  lists, the emitter's four, and the sections differ in size.
- **What was wrong:** the emitter always splits the input and output DMAs
  across the two DMA ports, as Intel's compiler does for the reference
  layer. Intel splits a DMA only when its cost model (VPUNN, through
  `detect_dma_split_candidate.cpp:290-296`) predicts idle time on the other
  port, which no public rule reproduces without the cost model and its
  data. Ours: the plan of one layer applied to all layers the refusals let
  through. The emitter's blobs for the three layers pass the validator, so
  they are well formed, but they are not Intel's and have not run.
- **Status:** open, a known limit recorded in ADR 0066 and PLAN-11. Only
  the reference layer's blob is proposed for the device. Closing it needs
  either the split decision as a rule the emitter can compute or a device
  run showing the emitter's split plan computes correctly at those layers.

### D-0110 A refusal of the native backend's front could abort npu-translate instead of reporting it

- **Found:** 2026-12-27, N4, writing the routing between N3's emitter and
  the program writer, by the first run of
  `test/Target/NPUNative/invalid-network.mlir` before 5f893c4.
- **Reproduce:** in `emitModule` (`lib/Target/NPUNative/OVIRToNative.cpp`),
  hold the `llvm::Expected<NativeBlob>` of the emitter in a variable on a
  path that can still return `failure()` for a refusal before the value is
  checked, build with LLVM's assertions (the pinned LLVM build), and run
  `npu-translate --ovir-to-native --native-tiles=3 --split-input-file
  --verify-diagnostics` on the lit file: the first refused case ends the
  process with status 0x80000003 instead of the expected diagnostic.
- **What was wrong:** an `llvm::Expected` that is destroyed unchecked,
  success or error, aborts the process in a build with LLVM's ABI breaking
  checks. The draft left one path where a refusal returned while an
  unchecked `Expected` was alive. Ours: an LLVM error handling rule broken
  in new code.
- **Resolved:** 2026-12-27, in N4, before 5f893c4. The emitter call is a
  lambda returning `FailureOr<llvm::Expected<NativeBlob>>`: a refusal is a
  `failure()` with the diagnostic already emitted and no `Expected` made,
  and the one `Expected` there is is checked at once (an error past the
  refusals is a fault and stops the tool). Every case of
  `invalid-network.mlir`, `invalid.mlir` and `invalid-tiles*.mlir` reports
  its diagnostic.

### D-0111 The N4 validator's first draft read the NN runtime stacks from the wrong record

- **Found:** 2026-12-27, N4, Stage F, running the first draft of
  `scripts/n4_validate.py` over Intel's three-tile blobs before it was
  committed.
- **Reproduce:** in `check_cmx_per_tile`, read the `NNRTCfg_stack_i`
  fields from the `mapped_inference` record instead of `nnrt_config`, and
  run `scripts/n4_validate.py C:\dev\n0\work\n4\ref\resnet_block.default.blob`
  (or the installed `mb_conv_c64_h56_k3_f16` blob): `cmx_per_tile` reports
  a stack at 0x0 not below the workspace, on Intel's own blobs.
- **What was wrong:** the two stacks per tile are in two records under two
  names, `MiNNRTCfg_stack_i` in the mapped inference and
  `NNRTCfg_stack_i` in `program.nnrt_config` (PLAN-19); a field a record
  does not have reads as 0. Ours: a field looked up in the wrong
  structure.
- **Resolved:** 2026-12-27, in N4, before 78c7b93: each prefix is read from
  its own record, and the check fails on a blob whose stack is set to 0
  (`test_n4_validate.py`, the `cmx_per_tile` mutations).

### D-0112 The N4 validator's first CMX bound counted the tiles a halo region writes to

- **Found:** 2026-12-27, N4, Stage F, in the same corpus run as D-0111.
- **Reproduce:** in `check_cmx_per_tile`, bound each DPU task's output by
  the CMX of its own tile and of every tile its halo regions select
  (`for t in [task.fifo[1], *halo_tiles(task)]`), and run the validator
  on `C:\dev\n0\work\n4\ref\resnet_block.default.blob`: it reports
  `task.dpu.invariant.1.0[1]` writing CMX bytes 103040 to 103680 of tiles
  0 and 2, which allocate 103552 and 103424.
- **What was wrong:** a halo region writes only its part of the output
  into the neighbouring tile, at the same offsets as the tile's own
  tensor; the whole output tensor is bounded by the tile that computes it,
  and each tile's `buffer.CMX_NN.t` has its own size. Ours: the whole
  tensor's extent applied to a part of it.
- **Resolved:** 2026-12-27, in N4, before 78c7b93: the bound uses the
  task's own tile; the halo targets enter `dma_tiles` and the
  intermediates check, where a halo write counts as a write of the same
  range on the selected tile.

### D-0113 The program writer's variants read their output's rows, not the input rows the output needs; the NPU lost the device

- **Found:** 2026-12-27, N4-C, by the attended device run
  (`scripts/n4_device_run.py`, partial record
  `experiments/n4/device-run.json`, f392fa3b, committed unedited at
  25516b1). Calls 1 to 12 completed; call 13, the writer's
  `mb_conv_c64_h56_k3_f16` on three tiles (189463a6), seed 20261223, ended
  with `zeEventHostSynchronize failed: ZE_RESULT_ERROR_DEVICE_LOST`. The
  device came back without intervention and the health check passed with
  the owner's approval. The fault was then located offline, from the
  public sources, with the NPU hidden.
- **Reproduce:** decode the blob (`npu-objdump --decode`) and read each
  tile's convolution variant, `task.dpu.variant.t.0[1]`: tile 0 has
  `te_end_y` 18 (19 output rows), `pad_count_up` 1, `pad_count_down` 0
  and `workload_size_y` 19; tile 1 18 rows, no pads, `workload_size_y`
  18; tile 2 19 rows, `pad_count_down` 1, `workload_size_y` 19. With a 3x3
  kernel at stride 1 the 19 output rows of tile 0 read 19 - 1 + 3 - 1 =
  20 input rows, tile 1's 18 read 20, tile 2's 19 read 20. Or run
  `scripts/n4_validate.py` on the blob: `idu_workloads` fails on those
  three variants. The writer's `resnet_block` on three tiles (7fc840d4)
  fails on all six convolution variants.
- **What was wrong:** the variant's IDU workload (`workload_start` and
  `workload_size`) is the input the variant reads: Intel's
  `computeInputWorkload` (VC `src/dialect/VPU/transforms/passes/
  compute_nce_ops_input_workload.cpp`:252-318) takes the input rows and
  columns an output range needs by `inputForOutputDim`
  (`src/core/tiling.cpp`:2293-2330: from `out.begin * stride - padBefore`
  to `(out.end - 1) * stride + kernel - padBefore`, clipped to the input),
  and a convolution's channels are all its input channels (55-60); the
  workload's pads are what the clipping leaves (`backInferPadsTile`,
  `tiling.cpp`:1193-1215, used by `workload_split_utils.cpp`:233-236);
  the NPU50XX lowering builds the IDU workload set from the variant's
  input start and end (`expand_dpu_config_variant_idu.cpp`:118-124, and
  the NPU40XX helper 16-22) and writes it to the registers, z aligned to
  16 (`lower_to_registers.hpp`:799-809). The program writer
  (`lib/Target/NPUNative/Program.cpp`, `Writer::variant`) wrote the
  output band's width, rows and channels instead. Ours: two different
  tensors' sizes confused, carried from N3's emitter, where for N3's one
  same-padded layer on one tile input and output have the same size.
- **Which fault lost the device, and why it is that one:** the second
  attended run isolates it. The fixed `mb_conv` blob (ca7f3cfe) differs
  from 189463a6, which lost the device, in the three `workload_size_y`
  fields only (`experiments/n4/fixed-blobs.json`: 6 bytes, nothing
  else), and it ran cleanly on all three seeds with outputs bit for bit
  the installed blob's (`experiments/n4/device-run-2.json`); so the
  device loss was caused by those three fields. Before that run, the
  reasoning was this: the IDU workload is the only field found that
  breaks a public rule. Every other
  mechanism of the blob was compared with Intel's three-tile `mb_conv`
  blob (b4bea113), which ran in P4 and N4-C: per-tile CMX addresses, DMA
  destinations and tile bits, the broadcast DMA, the DPU tile fields, the
  task lists, fetch and enqueue DMAs and FIFO addresses, the metadata
  slots, the NN runtime stacks, `MMI_dpu_used`, `nn_slice_count_`, the DMA
  masks, the barrier ids, the programming DMA and the producer and
  consumer counts (the program runs to the end by the validator's
  simulation); all are equal to Intel's or follow the same rules. The
  blobs that ran cleanly in N4-C (Intel's, and the writer's one-tile
  blob, where input and output coincide) have no such variant. How the
  three fields lost the device is not shown, and the public sources do
  not say: the likely mechanism is that a convolution whose IDU supplies
  fewer input rows than its output subtensor needs never completes, so
  its barrier is never posted, the program never reaches its final
  barrier, and the driver, after its own timeout (about 61 s, not
  npu-run's 10 s), reset the device and completed the wait with
  `ZE_RESULT_ERROR_DEVICE_LOST`.
- **The same fault in N3's emitter:** `lib/Target/NPUNative/Emitter.cpp`
  wrote the output's size and the layer's pads; for N3's layer
  (`mb_conv_c64_h56_k3_f16`, same padding, stride 1, 64 to 64 channels)
  they equal the input range and its pads, so N3's blob (5e0263b9) and
  its device run are unaffected, but at a stride above 1 or with input
  and output channels that differ the emitter's blob was wrong. No such
  blob was proposed for the device.
- **How it escaped:** N4's comparison put the differing `workload_size`
  fields in its "extents" category, a difference of the plan's bands,
  without checking them against a rule; the validator had no check of
  the IDU workload; and the note VAR-05 said "the workload's start and
  size", which reads as the output's (N1 checked it against the
  compiler's own `IDUWorkloadSet`, which holds the input range, so its
  status stands). On one tile, the only case before N4, the two sizes
  coincide.
- **Resolved:** 2026-12-27, in N4-C, 1ab2908: both writers take the IDU
  workload from one rule, `inputForOutput` in
  `lib/Target/NPUNative/Encoding.h` (the range and the pads, cited as
  `kRuleIduWorkload` and `kRuleIduPads`); N4's validator has the check
  `idu_workloads` (size along x and y = `(o - 1) * s + k - p_before -
  p_after` for the variant's output extent, kernel, stride and pads, and
  the workload inside its input tensor), which fails on 189463a6 and
  7fc840d4 and passes on the fixed blobs, N3's blob and the 32 Intel blob
  files of N1 to N4, with mutation tests (`test_n4_validate.py`) and
  unit and lit tests of both writers (`EmitterTest.cpp`,
  `NetworkTest.cpp`, `network.mlir`). The writer's one-tile blob
  (2059872b) and N3's blob (5e0263b9) are unchanged byte for byte. VAR-05
  and VAR-06 are restated and PLAN-22 added in `docs/HARDWARE_NOTES.md`.
  Confirmed on the device in N4-C's second attended run (2026-12-27,
  `experiments/n4/device-run-2.json`, e4d02ab6, committed unedited), with
  the owner's approval of the fixed blobs: all 24 calls passed, the fixed
  `mb_conv` on three tiles (ca7f3cfe) bit for bit the installed blob and
  the fixed network on three tiles (716b4aa0) bit for bit the writer's
  one-tile network, on all three seeds.
