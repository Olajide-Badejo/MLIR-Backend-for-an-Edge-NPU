<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Phase state

*Diataxis type: reference.*

The session handoff. Updated at the end of every session, including one that
achieved nothing, with four things: the current phase, the status of its gate,
the open questions, and the exact next command.

**Last updated:** 2026-12-23.

## Current phase

**P2, the `npu` dialect, release 3.0.0.** Branch
`phase/v3-p2-npu-dialect`, cut from `main` at 15f8543 (P1 merged). Local
commits only; nothing pushed. The local gate is met; CI has not run on this
branch.

## Gate (spec Section 18, P2 row, and the P2 brief)

| Clause | Status |
|---|---|
| `check-npu` green in `build` and `build-ci` | **Verified:** 91 discovered, 91 passed in each (13 dialect lit files, 23 shape arithmetic GoogleTests, 5 registration, 2 smoke, and P1's 48). |
| pytest green | **45 passed, 0 skipped** on this laptop, `npu` tests included (24 new: 11 reachability, 7 coverage, 6 census schema). |
| Every op and verifier rule has lit coverage | **Verified mechanically** by `scripts/dialect_coverage.py`: 22 ops each with a custom form round trip, a generic form and a diagnostic; 45 verifier rules each matched to an expected-error; 4 type constraint summaries, a dynamic shape and an encoding refused. |
| Op set matches the committed census | **Verified** by the same script in both directions: 28 ONNX op types in `experiments/p2/op_census.json`, every one named by an op's `Census:` line or by `Census, no op: Identity.`, and no `Census:` name the census lacks. |
| Quantization ADR decided, implemented, tested | **Done:** ADR 0024, `npu.quantize` and `npu.dequantize` with verifiers and lit tests. |
| `DIALECT_REFERENCE.md` generated, staleness gate can fail | **Shown red twice:** an ODS edit not regenerated, and a hand edit of the committed file, each give `git diff --exit-code` exit 1 after `npu-dialect-doc`. |
| Reachability checker passes | **Passes:** 22 imported computation ops, no structural ones, 132 (op, layer) exemptions dated 2026-12-23, 42 resolving at P3 and 90 at P4. Shown red by removing one entry, and `--due P4` fails all 132. |
| Lints | dash lint clean and self test 8 of 8, `reuse lint` compliant, ruff, black and mypy clean, clang-format clean on the 11 new or changed C++ files. |
| ADRs | 0022 (op set and census), 0023 (ViT-Tiny), 0024 (quantization), 0025 (machinery ported from e1a94d3). |

## Open questions for the owner

1. Push `phase/v3-p2-npu-dialect` and check that CI is green, especially
   the new staleness step in build-and-test, which has only been replayed
   locally against `build`.
2. **The export opset.** The census used opset 23, where ViT's attention
   is one `Attention` node. P3 pins the importer's opset; below 23 the
   census is rerun and the op set revisited (ADR 0022).
3. **The P4 deadline and quantization.** `npu.quantize` and
   `npu.dequantize` can only leave the exemption block by P4 if P4 builds
   an INT8 QDQ microbenchmark, because no FP32 suite model contains them
   until P7. Their entries name P4 on that basis (ADR 0024,
   `docs/EXEMPTIONS.md`). Confirm, or accept dated P7 entries as the one
   exception to the deadline.
4. The ViT-Tiny pretrained weight licence is verified at P3 (ADR 0023).
5. `unittests/Registration/RegistrationTest.cpp` has a clang-format
   violation that predates P2 (it is on `main`); P2 left the lines alone.
6. Whether WSL2 can reach the NPU (spec Section 3) is still unchecked and
   still not needed.

## Next command

Locally, inside `vcvars64.bat`:

```
cmake --build C:/dev/npu-mlir/build --target check-npu
cmake --build C:/dev/npu-mlir/build --target npu-dialect-doc
git diff --exit-code docs/DIALECT_REFERENCE.md
.venv\Scripts\python -m pytest
python scripts\check-reachability.py
python scripts\dialect_coverage.py
```
