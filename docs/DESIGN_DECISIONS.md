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
