<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 20. npu-objdump parses blobs with llvm::object; npu_compiler_elf is not used

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P1, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 10 asks for `npu-objdump`, an inventory of a compiled NPU blob
from its public ELF structure, and carries a **[TO VERIFY P1]** item: the
licence of `openvinotoolkit/npu_compiler_elf`, if it is used to parse. A
blob is ELF64 little endian, type REL, machine 0, with between 44 and 82
sections in the eight reference blobs (four models, each with and without
`PERF_COUNT`). Three properties of these files matter to a parser:

1. **Vendor allocation sections (D-0073).** `buffer.CMX_NN.N` (type
   0x8aaaaaad) and `program.metadata.cmx` (0x8aaaaaac) have offset 0 and a
   size far larger than the file (1,570,848 bytes in a 73,857 byte blob),
   because they describe on-chip memory, not file contents. `io.*` and
   `buffer.DDR.*` are NOBITS. A parser that bounds checks every section
   refuses every real blob.
2. **Header fields left zero.** `EI_VERSION` and `e_version` are 0. A
   parser that insists on `EV_CURRENT` refuses every real blob.
3. **Untrusted input.** The tool must survive any file: no crash, no read
   outside the buffer, a non-zero exit with a named reason.

## Decision

### Parser: llvm::object's ELFFile

`lib/ObjDump` uses `llvm::object::ELFFile<ELF64LE>` from the LLVM 23.1.8
build the project already links (`LLVMObject`, `LLVMBinaryFormat`):

- it is already a dependency, built and shipped in the CI package;
- it bounds checks the section header table, the name string table, names
  and note iteration, and it is fuzzed upstream as part of llvm-readobj and
  llvm-objdump;
- it does not insist on `EI_VERSION` or `e_version`, and reading a section
  header never reads the section's contents, so the allocation sections
  are no obstacle.

What it does not check is done in `ElfInventory.cpp`: the identification
bytes (`ELFFile::create` checks only that a header fits; magic, ELF64 and
little endian are checked first), and the extent of every section reported
as being in the file. A section of type NULL or NOBITS, or at offset 0, is
an allocation with no file bytes (D-0073); every other section must lie
inside the file, with an overflow safe comparison. Names read from the file
are escaped to printable ASCII (D-0077). Warnings LLVM could tolerate, such
as a bad `e_shstrndx`, are errors here.

### npu_compiler_elf: not used

`openvinotoolkit/npu_compiler_elf` is not vendored, linked or fetched, so
its licence does not bear on this repository and the **[TO VERIFY P1]**
item closes as "not applicable". Its value would be decoding the vendor
structures, which spec Section 10 puts out of scope (Option 2 work); for an
inventory of public structure, LLVM's reader is enough and is already here.
If a later phase decodes descriptors, that phase's ADR reads the licence
first.

### What is inventoried, and how counts are made without decoding

- Sections grouped by kind, from their names (`task.dpu.invariant`,
  `task.dma`, `buffer.cmx`, `program`, `note`, ...) with ELF type as the
  fallback (relocation, symbol table, string table), and per kind the
  bytes in the file and the bytes allocated.
- Task sections per tile: names of the form `<prefix>T.N`, grouped by `T`.
  For the DPU and SHAVE families `T` runs 0 to 2 on this 3 tile platform
  (`t=3` in the compatibility string). For DMA the first number is
  reported as written; whether it is a tile, an engine or a queue is not
  established from public structure alone.
- Task and barrier counts are section size divided by a descriptor stride,
  measured on the eight reference blobs (compiler 8.5, ELF 2.0.0,
  `npu=5010`): every section of each family was a whole multiple of it,
  and no larger common divisor held.

  | Family | Stride (bytes) | Sizes seen |
  |---|---|---|
  | `task.dpu.invariant` | 352 | 352, 704, 1408, 2112 |
  | `task.dpu.variant` | 224 | 224, 448, 1344, 1568 |
  | `task.dma` | 224 | 14 sizes from 224 to 9184 |
  | `task.shave.invocation` | 96 | 96 |
  | `task.shave.range` | 40 | 40 |
  | `program.managedBarrier` | 24 | 120, 216, 240, 336, 408, 504 |

  The counts are labelled inferred. They are computed only when the
  compatibility string says `npu=5010`; on any other platform, or for a
  section whose size is not a multiple, the count is left unknown with a
  warning, never guessed.
- CMX, DDR, constant and I/O buffer sizes, the CMX metadata allocation,
  `MetadataSection`'s size, the ELF notes (name, type, descriptor as hex),
  and the compatibility string with its `key=value` fields. Nothing inside
  a descriptor, a metadata section or a kernel is decoded.

### Tests

- GoogleTest (`NPUObjDumpTests`) builds every ELF image in memory, so each
  case shows its bytes: a representative blob, each refusal, and the
  escaping of D-0077.
- lit runs the tool on a committed blob, `test/ObjDump/Inputs/probe_conv.blob`
  (provenance and the reason it is committed are beside it), checking exact
  numbers in text and JSON and the named reasons for cut down copies.
- pytest inventories the fixture and a blob compiled offline at test time
  (on 2026-12-23 the offline compile of the probe model gave the fixture's
  exact bytes; a future compiler may not, which is the point of the test),
  and fuzzes both with seeded truncations, bit flips, section header field
  corruption and ELF header field corruption (400 cases each by default,
  `NPU_FUZZ_CASES` for more). Every case must exit 0 with valid JSON or
  exit 1 with `npu-objdump: error: <file>: <reason>`.

## Consequences

- The strides hold for the compiler and platform they were measured on. A
  new compiler that changes a descriptor size will show up as "not a
  multiple" warnings or, worse, as a size that happens to divide; the
  offline blob test runs the current compiler on every CI run, and the
  counts are documented as inferred.
- Nothing NPU specific is linked, so `npu-objdump` builds and runs on every
  runner, NPU or not.

## Alternatives considered

- **npu_compiler_elf.** Not needed for an inventory; would bring a licence
  question and a build dependency for no capability in scope.
- **A hand written reader, like the probe's.** The probe's Python reader
  stays as it is for the probe; a second hand written C++ reader would
  duplicate what LLVM already does, and fuzzed, better.
- **Counting descriptors through relocations or the mapped inference
  table.** That is decoding, out of scope.

## Addendum (N1, 2026-12-26)

N1 added a descriptor decoder behind `npu-objdump --decode`; its design,
field tables and the licence reading this ADR asked for are in
[ADR 0064](0064-n1-descriptor-decoder.md). The inventory described here is
unchanged. The open question about `task.dma.T.N` is answered from the
public sources: the first number is the DMA port and the second the list,
0 for a DMA that reads from DDR and 1 for one that reads from CMX
(`docs/HARDWARE_NOTES.md`, ELF-04). The inventory's column still says
"tile" for every family, as before; the notes and the decode say port.
