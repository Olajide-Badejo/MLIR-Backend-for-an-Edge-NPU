//===- Elf.h - The ELF writer of the native backend -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// N3, Stage B (ADR 0066): this project's own writer for the relocatable ELF
// the NPU driver loads, and a reader that turns such an ELF back into the
// same model, so that a byte identical round trip of an Intel written blob
// proves the writer's layout rules.
//
// The model holds what a section carries of its own: name, type, flags,
// alignment, entry size, link, info, and its bytes, symbols or relocations.
// Everything else is derived by the writer, from the layout rules of
// npu_compiler_elf 5f0cf38 (core/src/writer.cpp and src/writer/*.cpp;
// docs/HARDWARE_NOTES.md ELFW-01 to ELFW-06):
//
//  - the header: 64 bit, little endian, ET_REL, machine and version zero,
//    the section header string table at index 1;
//  - the section name string table: a NUL, then every non-empty section
//    name in section order, each with its NUL, without sharing;
//  - the symbol string table: a NUL, then the names of every symbol table's
//    symbols in section order, the same way;
//  - the section headers directly after the 64 byte ELF header, and the
//    section data after them, each section aligned up to its alignment in
//    section order; a section without file bytes (a logical section, or
//    one of size zero) has file offset zero but still moves the cursor to
//    its alignment.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_NPUNATIVE_ELF_H
#define NPU_TARGET_NPUNATIVE_ELF_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace npu::native {

/// One symbol of a symbol table, after the null symbol the writer adds.
struct ElfSymbol {
  std::string name;
  uint64_t value = 0;
  uint64_t size = 0;
  /// st_info: binding in the high four bits, type in the low four.
  uint8_t info = 0;
  uint8_t other = 0;
  uint16_t shndx = 0;
};

/// One entry of a SHT_RELA section.
struct ElfRela {
  uint64_t offset = 0;
  uint32_t symbol = 0;
  uint32_t type = 0;
  int64_t addend = 0;
};

struct ElfSection {
  std::string name;
  uint32_t type = 0;
  uint64_t flags = 0;
  uint64_t addr = 0;
  uint64_t addralign = 0;
  uint64_t entsize = 0;
  uint32_t link = 0;
  uint32_t info = 0;
  /// The file bytes of a section that has them. The writer fills the two
  /// string tables itself, and SHT_SYMTAB and SHT_RELA sections are
  /// written from `symbols` and `relocations`.
  std::vector<uint8_t> data;
  /// A logical section: one with a size and no bytes in the file
  /// (ELF.CreateLogicalSection, which npu_compiler 2504676 writes as an
  /// empty section: src/dialect/ELF/IR/ops/create_logical_section.cpp
  /// line 50). Every SHT_NOBITS section of the blobs is one, and so are the
  /// CMX metadata and workspace sections. `logicalSize` is its sh_size.
  bool logical = false;
  uint64_t logicalSize = 0;
  std::vector<ElfSymbol> symbols;
  std::vector<ElfRela> relocations;
};

/// The sections in index order; index 0 is the null section, index 1 the
/// section name string table and index 2 the symbol string table.
struct ElfImage {
  std::vector<ElfSection> sections;
};

/// The ELF bytes of `image` by the rules above.
llvm::Expected<std::vector<uint8_t>> writeElf(const ElfImage &image);

/// The model of an ELF the writer's rules could have produced. Fails when
/// the bytes are not a 64 bit little endian relocatable ELF with the two
/// string tables at indices 1 and 2.
llvm::Expected<ElfImage> readElf(llvm::ArrayRef<uint8_t> bytes);

/// The end of the ELF part of a blob: the furthest of the section header
/// table's end and every file-backed section's end. The bytes after it
/// (OpenVINO's padding and container record, when there is one) are not
/// part of the ELF.
llvm::Expected<uint64_t> elfLength(llvm::ArrayRef<uint8_t> bytes);

/// The outcome of a round trip: the blob's ELF part read and written
/// again, with the bytes after the ELF part appended unchanged.
struct RoundTrip {
  uint64_t elfBytes = 0;
  uint64_t trailingBytes = 0;
  std::vector<uint8_t> rewritten;
  /// The first offset where the rewritten bytes differ from the input, or
  /// -1 when they are identical.
  int64_t firstDifference = -1;
};

llvm::Expected<RoundTrip> roundTrip(llvm::ArrayRef<uint8_t> blob);

} // namespace npu::native

#endif // NPU_TARGET_NPUNATIVE_ELF_H
