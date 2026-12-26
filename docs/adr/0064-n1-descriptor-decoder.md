<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 64. N1: decoding NPU 5010 descriptors in npu-objdump

- **Status:** Accepted (2026-12-26)
- **Date:** 2026-12-26
- **Phase:** N1, Option 2 (3.x line)
- **Diataxis type:** explanation

## Context

N1 (spec Section 19) writes down how Intel's public compiler programs the
NPU 5010, from the Apache-2.0 sources only, and checks the notes against
N0's blobs with `npu-objdump`. Until now `npu-objdump` inventoried a blob
without reading inside any vendor structure (ADR 0020), and ADR 0020 asked
that a phase which decodes descriptors read the licence first. This ADR
records the decoder's design, where its field tables come from, and that
licence reading.

## Decision

### Where the field tables come from

The four descriptors N1 covers (DPU invariant, DPU variant, DMA, managed
barrier) are declared in one public file, npu_compiler 2504676
`src/vpux_compiler/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td`:
each field with its name, width, bit position, data type and register map
version; each register with its name, byte size, byte offset and fields;
each descriptor with its registers in order. Intel's own build turns that
file into C++ classes with `npureg-tblgen`.

This project does not link those classes or copy that file.
`scripts/n1_register_tables.py` reads the declarations and writes the facts
out in this project's own shape, one row per (register, field): register
name, byte offset, byte size, field name, bit, width, type and the source
line. The rows go to `lib/ObjDump/NPU5010Registers.inc` (macro rows the
decoder expands into arrays) and to the generated tables of
`docs/HARDWARE_NOTES.md`, where each row has an id and a status. The script
refuses a checkout at any other commit, records the source file's sha256,
and has a `--check` mode that fails when either output would change. It
needs the N0 checkout, so CI does not regenerate; the committed rows are
what CI builds.

The relocation type names and numbers in the decoder are restated the same
way from npu_compiler_elf 5f0cf38
`core/include/vpux_elf/types/vpu_extensions.hpp` (note ELF-05).

### The decoder

`lib/ObjDump/Decoder.cpp` (`include/NPU/ObjDump/Decoder.h`), behind
`npu-objdump --decode`:

- **When it decodes.** Only when the compatibility string names `npu=5010`,
  `elf=2.0.0` and `mi=11.13.0`, the platform and versions the tables are
  for. Any other blob gets a refusal with the reason and nothing decoded,
  the policy the inventory already follows for its strides.
- **What it decodes.** Every descriptor in `task.dpu.invariant.*`,
  `task.dpu.variant.*`, `task.dma.*` and `program.managedBarrier`, every
  row of its table; the symbol tables; every relocation, with the
  descriptor and register it patches when the target is a descriptor
  section; and the CMX layout, each vendor CMX section with its section
  symbol's value and size.
- **Raw values only.** A field's value is its bits, read little endian
  from the register's offset, as the compiler's own accessor reads them.
  No enum is named and no meaning is attached; the meanings are notes, and
  notes carry their own status. Registers that share an offset (the source
  declares alternative views of the same bytes) are all decoded.
- **ADR 0020's rules.** The input is untrusted. ELFFile bounds checks the
  symbol and relocation arrays, their entry sizes and string table links;
  the decoder adds the checks only the NPU's conventions define. A
  descriptor section that is not a whole number of descriptors, a
  descriptor section without file bytes, a relocation section whose target
  or symbol table does not exist, a symbol index outside its table, and a
  relocation that would patch bytes outside its target are each an error
  with a named reason: exit 1, `npu-objdump: error: <file>: decode:
  <reason>`. A value the tables do not name (an unknown relocation type) is
  reported as unknown and decoding goes on. SHAVE kernels stay opaque;
  they, the weights and the sections the notes do not cover are listed
  under "not decoded" with the reason.
- **Output.** Text after the inventory (descriptor fields that are 0 are
  left out unless `--all-fields`), and in JSON a `decode` member at the
  root. The schema stays `npu-objdump/1`: the member is added only with
  `--decode`, so a reader of the inventory sees no change. `docs/RUNTIME.md`
  has the keys.

### How the decoder is checked

The reference is the compiler's own view of each blob (N1 Stage A,
`docs/OPTION2.md`): the self-built `vpux-opt` and `vpux-translate`, run
with the NPU hidden, reproduce each member's installed blob byte for byte
apart from the plugin's trailer and the compiler hash, and print every
descriptor of the final IR. A release build prints descriptors as hex, so
`scripts/n1_descriptor_view/` reads that hex through Intel's own generated
descriptor classes. It is built outside this repository against the N0
checkout and is never part of this project's build; only its source,
this project's own, is committed. The cross-check
(`scripts/n1_crosscheck.py`) compares every decoded field with the value
Intel's classes read from the same descriptor, and the relocations,
symbols and sections with the final IR, so the generated tables meet an
independent reader of the same source.

On the seven members of N1 the two readers agree on every field of every
descriptor, and on the offset and width of every field row
(`experiments/n1/crosscheck.json`).

### The licence reading

- npu_compiler (including its `thirdparty/elf`, npu_compiler_elf) is
  licensed under the Apache License 2.0: the `LICENSE` and `LICENCE` files
  at the pinned commits, and the Apache-2.0 SPDX license identifier in the
  headers of both cited files. Neither repository has a NOTICE file at
  those commits, so section 4(d) adds nothing to carry.
- What crosses into this repository is names and numbers: field and
  register identifiers, offsets, widths, bit positions, data type labels,
  relocation type numbers. They are restated in this project's own tables
  in this project's own format, produced by this project's own script. No
  code, comment, declaration or file of Intel's is copied, so nothing here
  is a copy or a Derivative Work of the files under the licence's section
  4, and the generated rows are this project's work under its MIT licence.
  The names are kept identical on purpose, so a reader can find each fact
  in the source; the brief allows that.
- Credit is given anyway: every row cites the repository, commit, path and
  line it restates (`docs/HARDWARE_NOTES.md`), and the generated file names
  its source and the source's sha256.
- The descriptor view tool compiles against Intel's headers and libraries
  on this laptop and is not distributed; this repository holds only its
  source, which contains no Intel text.
- The LLVM fork's sources are not read for N1.
- The remedy named under Consequences is applied (the orchestrator's
  decision, 2026-12-26, out of caution, for a public repository): the two
  generated outputs are a mechanical, complete extraction of the register
  map, so `lib/ObjDump/NPU5010Registers.inc` carries Intel's notice and
  Apache-2.0, and `docs/HARDWARE_NOTES.md` carries both notices and
  `MIT AND Apache-2.0` for its generated tables. Everything else stays MIT.

## Consequences

- `npu-objdump --decode` decodes every structure the notes describe for
  the 5010 at compiler 8.5, ELF 2.0.0, MI 11.13.0, and refuses anything
  else rather than guess. A new compiler or register map version needs the
  tables regenerated from its sources and the cross-check rerun.
- Every field row has a status set by the cross-check, so a field that the
  members never set is visibly unchecked by them.
- The generated `.inc` is committed and checked by
  `n1_register_tables.py --check` where the N0 checkout exists; CI cannot
  regenerate it.
- If the licence reading were ever judged too narrow, the remedy is to mark
  `NPU5010Registers.inc` Apache-2.0 with Intel's notice; the decoder's
  design does not depend on that choice.

## Alternatives considered

- **Link Intel's generated descriptor classes into npu-objdump.** Exact by
  construction, but it puts Apache-2.0 code and the whole npu_compiler
  build into this project's build and CI. Used only for the out-of-tree
  reference tool.
- **Transcribe the register map by hand.** Error prone, and closer to
  copying than a generated restatement with line citations.
- **Infer layouts from blobs.** Ruled out by the owner (no reverse
  engineering); blobs only check notes.
- **A new JSON schema version.** Not needed: the decode is an optional
  member, and readers of `npu-objdump/1` are unaffected.
