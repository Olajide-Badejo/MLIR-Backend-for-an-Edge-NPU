<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 26. ONNX opset 23, and the pins of the frontend and of the suite's export stack

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P3, release 3.0.0
- **Diataxis type:** explanation

## Context

P3 adds the ONNX frontend and the model suite. The frontend needs onnx
(the checker, shape inference, the protobufs) and onnxruntime (the second
reference of law 1). The suite needs an export stack: torch, torchvision,
timm and onnxscript, which the dynamo exporter uses. P2's census
(`experiments/p2/op_census.json`) already exported every model with that
stack at opset 23, and ADR 0022 sized the dialect from what came out.

Two questions: which opset the importer accepts, and how the two very
different dependency sets are locked.

## Decision

**The importer accepts the default ONNX domain at opset 23 and nothing
else** (`PINNED_OPSET`, rule `graph.opset`). Opset 23 is the census's opset,
so the 28 op types the converters implement are the 28 the suite exports. It
is also the opset that has `Attention` as one node, which is how ViT-Tiny's
attention exports (ADR 0022, ADR 0023); at an earlier opset the same model
exports as a MatMul, Softmax and Transpose chain with a different op set.
An op's semantics are versioned with the opset, so a converter written
against one revision must not read another: a model at any other opset is
refused, not converted on the hope that nothing changed.

**The main lock** (`requirements-lock.txt`, every platform) gains onnx
1.24.0 and onnxruntime 1.32.0, their dependencies protobuf 7.37.1,
ml_dtypes 0.7.0 and flatbuffers 26.12.11, and, in the `dev` extra,
clang-format 19.1.5, the pip wheel the lint job's new formatting check uses.

**The suite lock** (`requirements-suite.txt`, new) holds everything the
main lock pins, at the same versions, plus torch 2.16.0+cpu, torchvision
0.29.2+cpu, timm 1.0.32, onnxscript 0.7.2 and their dependencies: 59 wheels,
every one pinned by its sha256, for Windows x64 and CPython 3.12 only. The
hashes are those of the wheels downloaded on 2026-12-23, each checked
against its index's published sha256 (PyPI's JSON API, the PyTorch CPU
index). The +cpu builds exist only on the PyTorch index, which the file
names with `--extra-index-url`. `pyproject.toml` has the same four pins as
its `suite` extra.

`test/Python/test_locks.py` checks that every main pin is in the suite lock
at the same version, that every suite pin carries a hash, and that every
pin of `pyproject.toml` is locked.

## Alternatives

- **One lock for everything.** The CI python and lint jobs would download
  torch (about 200 MB) to run tests that never import it, on Linux too,
  where the CPU wheel is a different file with a different hash.
- **Accept a range of opsets and convert per version.** Every converter
  would need a test per opset it claims, for models the suite does not
  have. The importer would claim more than it checks.
- **onnxruntime in the suite lock only.** The mapping tests compare every
  converter's minimal model with onnxruntime, and those run in every job.

## Consequences

- A model at another opset has to be converted (`onnx.version_converter`)
  or re-exported before import. The refusal says so.
- The suite lock is Windows only, like the project's NPU path. A Linux
  suite job would need its own hashed lock.
- Raising the opset is a new ADR, a re-run of the census, and a re-pin of
  every export hash in `models/suite.json` (ADR 0030).
