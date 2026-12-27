//===- ElfWriterTest.cpp - The native backend's ELF writer ----------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Each rule of Elf.h on a small image: the header, the two string tables,
// the alignment of every section in order, logical sections, symbols and
// relocations, and the round trip.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/Elf.h"

#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <string>

using namespace npu::native;

namespace {

uint64_t get(const std::vector<uint8_t> &b, uint64_t at, unsigned n) {
  uint64_t v = 0;
  for (unsigned i = 0; i < n; ++i)
    v |= uint64_t(b[at + i]) << (8 * i);
  return v;
}

/// Field `at` of section header `index`.
uint64_t shdr(const std::vector<uint8_t> &b, unsigned index, unsigned at,
              unsigned n) {
  return get(b, 64 + 64 * index + at, n);
}

ElfSection strtab(const char *name) {
  ElfSection s;
  s.name = name;
  s.type = llvm::ELF::SHT_STRTAB;
  s.addralign = 4;
  return s;
}

/// NULL, .strtab, .symstrtab, a 5 byte section aligned to 64, a logical
/// section aligned to 64, a symbol table and its relocations.
ElfImage sample() {
  ElfImage img;
  ElfSection null;
  null.addralign = 4;
  img.sections.push_back(null);
  img.sections.push_back(strtab(".strtab"));
  img.sections.push_back(strtab(".symstrtab"));
  ElfSection data;
  data.name = "task.dma.0.0";
  data.type = llvm::ELF::SHT_PROGBITS;
  data.flags = llvm::ELF::SHF_ALLOC;
  data.addralign = 64;
  data.entsize = 1;
  data.data = {1, 2, 3, 4, 5};
  img.sections.push_back(data); // 3
  ElfSection logical;
  logical.name = "io.NetworkInput.0";
  logical.type = llvm::ELF::SHT_NOBITS;
  logical.addralign = 64;
  logical.logical = true;
  logical.logicalSize = 4096;
  img.sections.push_back(logical); // 4
  ElfSection sym;
  sym.name = "symtab";
  sym.type = llvm::ELF::SHT_SYMTAB;
  sym.addralign = 4;
  sym.entsize = 24;
  sym.link = 2;
  sym.info = 2;
  sym.symbols.push_back(
      {"elfsym.task.dma.0.0", 0, 0, llvm::ELF::STT_SECTION, 0, 3});
  img.sections.push_back(sym); // 5
  ElfSection rela;
  rela.name = "rela.task.dma.0.0.symtab";
  rela.type = llvm::ELF::SHT_RELA;
  rela.flags = llvm::ELF::SHF_INFO_LINK;
  rela.addralign = 4;
  rela.entsize = 24;
  rela.link = 5;
  rela.info = 3;
  rela.relocations.push_back({0, 1, 0, 224});
  img.sections.push_back(rela); // 6
  return img;
}

TEST(ElfWriter, WritesTheHeader) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  EXPECT_EQ((*b)[0], 0x7f);
  EXPECT_EQ((*b)[4], llvm::ELF::ELFCLASS64);
  EXPECT_EQ((*b)[5], llvm::ELF::ELFDATA2LSB);
  EXPECT_EQ((*b)[6], 0) << "EI_VERSION is EV_NONE";
  EXPECT_EQ(get(*b, 16, 2), llvm::ELF::ET_REL);
  EXPECT_EQ(get(*b, 18, 2), llvm::ELF::EM_NONE);
  EXPECT_EQ(get(*b, 20, 4), 0u);
  EXPECT_EQ(get(*b, 40, 8), 64u) << "section headers right after the header";
  EXPECT_EQ(get(*b, 60, 2), 7u);
  EXPECT_EQ(get(*b, 62, 2), 1u);
}

TEST(ElfWriter, BuildsTheStringTablesInSectionOrder) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  std::string names = std::string("\0.strtab\0.symstrtab\0task.dma.0.0\0", 33) +
                      std::string("io.NetworkInput.0\0symtab\0", 25) +
                      std::string("rela.task.dma.0.0.symtab\0", 25);
  uint64_t off = shdr(*b, 1, 24, 8), size = shdr(*b, 1, 32, 8);
  ASSERT_EQ(size, names.size());
  EXPECT_EQ(std::string(b->begin() + off, b->begin() + off + size), names);
  EXPECT_EQ(shdr(*b, 0, 0, 4), 0u) << "the null section's empty name";
  EXPECT_EQ(shdr(*b, 3, 0, 4), 20u);
  std::string syms("\0elfsym.task.dma.0.0\0", 21);
  off = shdr(*b, 2, 24, 8);
  size = shdr(*b, 2, 32, 8);
  ASSERT_EQ(size, syms.size());
  EXPECT_EQ(std::string(b->begin() + off, b->begin() + off + size), syms);
}

TEST(ElfWriter, AlignsEverySectionInOrder) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  // Data starts after 7 headers at 64 + 7 * 64 = 512; .strtab (83 bytes)
  // at 512, .symstrtab (21 bytes) aligned to 4 at 596, task.dma.0.0
  // aligned to 64 at 640 (5 bytes, to 645); the logical section has offset
  // 0 but moves the cursor to 704; the symbol table at 704 (48 bytes), the
  // relocations at 752 (24 bytes, to 776).
  EXPECT_EQ(shdr(*b, 1, 24, 8), 512u);
  EXPECT_EQ(shdr(*b, 2, 24, 8), 596u);
  EXPECT_EQ(shdr(*b, 3, 24, 8), 640u);
  EXPECT_EQ(shdr(*b, 4, 24, 8), 0u);
  EXPECT_EQ(shdr(*b, 4, 32, 8), 4096u);
  EXPECT_EQ(shdr(*b, 5, 24, 8), 704u);
  EXPECT_EQ(shdr(*b, 6, 24, 8), 752u);
  EXPECT_EQ(b->size(), 776u);
}

TEST(ElfWriter, WritesSymbolsAndRelocations) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  uint64_t sym = shdr(*b, 5, 24, 8);
  EXPECT_EQ(shdr(*b, 5, 32, 8), 48u) << "the null symbol and one more";
  EXPECT_EQ(get(*b, sym, 8), 0u);
  EXPECT_EQ(get(*b, sym + 24, 4), 1u) << "name offset in .symstrtab";
  EXPECT_EQ(get(*b, sym + 28, 1), llvm::ELF::STT_SECTION);
  EXPECT_EQ(get(*b, sym + 30, 2), 3u);
  uint64_t rela = shdr(*b, 6, 24, 8);
  EXPECT_EQ(get(*b, rela + 8, 8), uint64_t(1) << 32);
  EXPECT_EQ(get(*b, rela + 16, 8), 224u);
  EXPECT_EQ(shdr(*b, 6, 40, 4), 5u);
  EXPECT_EQ(shdr(*b, 6, 44, 4), 3u);
}

TEST(ElfWriter, ReadsBackWhatItWrote) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  llvm::Expected<ElfImage> img = readElf(*b);
  ASSERT_THAT_EXPECTED(img, llvm::Succeeded());
  ASSERT_EQ(img->sections.size(), 7u);
  EXPECT_EQ(img->sections[3].name, "task.dma.0.0");
  EXPECT_EQ(img->sections[3].data, (std::vector<uint8_t>{1, 2, 3, 4, 5}));
  EXPECT_TRUE(img->sections[4].logical);
  EXPECT_EQ(img->sections[4].logicalSize, 4096u);
  ASSERT_EQ(img->sections[5].symbols.size(), 1u);
  EXPECT_EQ(img->sections[5].symbols[0].name, "elfsym.task.dma.0.0");
  ASSERT_EQ(img->sections[6].relocations.size(), 1u);
  EXPECT_EQ(img->sections[6].relocations[0].addend, 224);
  llvm::Expected<std::vector<uint8_t>> again = writeElf(*img);
  ASSERT_THAT_EXPECTED(again, llvm::Succeeded());
  EXPECT_EQ(*again, *b);
}

TEST(ElfWriter, RoundTripKeepsTheBytesAfterTheElf) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  std::vector<uint8_t> blob = *b;
  blob.resize(4096, 0);
  for (char c : std::string("OVNPU"))
    blob.push_back(static_cast<uint8_t>(c));
  llvm::Expected<RoundTrip> rt = roundTrip(blob);
  ASSERT_THAT_EXPECTED(rt, llvm::Succeeded());
  EXPECT_EQ(rt->elfBytes, 776u);
  EXPECT_EQ(rt->trailingBytes, blob.size() - 776);
  EXPECT_EQ(rt->firstDifference, -1);
  EXPECT_EQ(rt->rewritten, blob);
}

TEST(ElfWriter, RoundTripReportsTheFirstDifference) {
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  std::vector<uint8_t> blob = *b;
  // A byte of padding between .symstrtab and task.dma.0.0 that the rules
  // would write as zero.
  blob[630] = 0xaa;
  llvm::Expected<RoundTrip> rt = roundTrip(blob);
  ASSERT_THAT_EXPECTED(rt, llvm::Succeeded());
  EXPECT_EQ(rt->firstDifference, 630);
}

TEST(ElfWriter, RefusesAnImageWithoutTheStringTables) {
  ElfImage img = sample();
  img.sections.erase(img.sections.begin() + 2);
  EXPECT_THAT_EXPECTED(writeElf(img), llvm::Failed());
}

TEST(ElfReader, RefusesWhatIsNotARelocatableElf) {
  std::vector<uint8_t> junk(128, 0);
  EXPECT_THAT_EXPECTED(readElf(junk), llvm::Failed());
  llvm::Expected<std::vector<uint8_t>> b = writeElf(sample());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  std::vector<uint8_t> exec = *b;
  exec[16] = llvm::ELF::ET_EXEC;
  EXPECT_THAT_EXPECTED(readElf(exec), llvm::Failed());
  std::vector<uint8_t> big = *b;
  big[5] = llvm::ELF::ELFDATA2MSB;
  EXPECT_THAT_EXPECTED(readElf(big), llvm::Failed());
  std::vector<uint8_t> cut(b->begin(), b->begin() + 300);
  EXPECT_THAT_EXPECTED(readElf(cut), llvm::Failed());
}

} // namespace
