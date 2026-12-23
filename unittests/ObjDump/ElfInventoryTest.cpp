//===- ElfInventoryTest.cpp - Tests for the NPU blob inventory ------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Every test builds its ELF image in memory with ElfBuilder, so the bytes
// under test are visible in the test, and the layout of a real blob (vendor
// allocation sections at offset 0, a NOBITS DDR buffer, task sections named
// <prefix>T.N) is reproduced without committing a binary here. The lit and
// pytest suites run the tool on real blobs.
//
//===----------------------------------------------------------------------===//

#include "NPU/ObjDump/ElfInventory.h"

#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Testing/Support/Error.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <cstring>
#include <string>
#include <vector>

using namespace npu::objdump;
using ::testing::HasSubstr;

namespace {

constexpr uint32_t kCmxSection = 0x8aaaaaad;  // as in D-0073
constexpr uint32_t kCmxMetadata = 0x8aaaaaac; // as in D-0073
constexpr uint32_t kMetadataType = 0x8aaaaaaa;

struct Section {
  std::string name;
  uint32_t type = llvm::ELF::SHT_PROGBITS;
  std::string data;
  /// For an allocation: the size recorded with offset 0 and no file bytes.
  uint64_t allocSize = 0;
  uint64_t align = 8;
};

/// A minimal ELF64 little endian relocatable image: header, section header
/// table right after it, the section name table, then each section's bytes.
class ElfBuilder {
public:
  ElfBuilder &add(Section s) {
    sections.push_back(std::move(s));
    return *this;
  }

  std::string build() const {
    const size_t n = sections.size() + 2; // NULL and .shstrtab
    std::string shstrtab(1, '\0');
    std::vector<uint32_t> nameOffsets;
    nameOffsets.push_back(static_cast<uint32_t>(shstrtab.size()));
    shstrtab += ".shstrtab";
    shstrtab.push_back('\0');
    for (const Section &s : sections) {
      nameOffsets.push_back(static_cast<uint32_t>(shstrtab.size()));
      shstrtab += s.name;
      shstrtab.push_back('\0');
    }

    std::string out(64 + 64 * n, '\0');
    auto align8 = [&] { out.resize((out.size() + 7) & ~size_t(7), '\0'); };
    struct Placed {
      uint64_t offset, size;
    };
    std::vector<Placed> placed;
    placed.push_back({out.size(), shstrtab.size()});
    out += shstrtab;
    for (const Section &s : sections) {
      if (s.allocSize != 0 || s.type == llvm::ELF::SHT_NOBITS) {
        placed.push_back({0, s.allocSize});
        continue;
      }
      align8();
      placed.push_back({out.size(), s.data.size()});
      out += s.data;
    }

    put<uint8_t>(out, 0, 0x7f);
    std::memcpy(&out[1], "ELF", 3);
    put<uint8_t>(out, llvm::ELF::EI_CLASS, llvm::ELF::ELFCLASS64);
    put<uint8_t>(out, llvm::ELF::EI_DATA, llvm::ELF::ELFDATA2LSB);
    put<uint16_t>(out, 16, llvm::ELF::ET_REL); // e_type
    put<uint64_t>(out, 40, 64);                // e_shoff
    put<uint16_t>(out, 52, 64);                // e_ehsize
    put<uint16_t>(out, 58, 64);                // e_shentsize
    put<uint16_t>(out, 60, static_cast<uint16_t>(n));
    put<uint16_t>(out, 62, 1); // e_shstrndx

    auto header = [&](size_t index, uint32_t name, uint32_t type, Placed where,
                      uint64_t align) {
      size_t at = 64 + 64 * index;
      put<uint32_t>(out, at + 0, name);
      put<uint32_t>(out, at + 4, type);
      put<uint64_t>(out, at + 24, where.offset);
      put<uint64_t>(out, at + 32, where.size);
      put<uint64_t>(out, at + 48, align);
    };
    header(1, nameOffsets[0], llvm::ELF::SHT_STRTAB, placed[0], 1);
    for (size_t i = 0; i < sections.size(); ++i)
      header(i + 2, nameOffsets[i + 1], sections[i].type, placed[i + 1],
             sections[i].align);
    return out;
  }

  template <typename T> static void put(std::string &out, size_t at, T value) {
    std::memcpy(&out[at], &value, sizeof(T));
  }

private:
  std::vector<Section> sections;
};

std::string note(llvm::StringRef name, uint32_t type, const std::string &desc) {
  std::string out(12, '\0');
  uint32_t namesz = static_cast<uint32_t>(name.size() + 1);
  uint32_t descsz = static_cast<uint32_t>(desc.size());
  ElfBuilder::put<uint32_t>(out, 0, namesz);
  ElfBuilder::put<uint32_t>(out, 4, descsz);
  ElfBuilder::put<uint32_t>(out, 8, type);
  out += name.str();
  out.push_back('\0');
  out.resize((out.size() + 3) & ~size_t(3), '\0');
  out += desc;
  out.resize((out.size() + 3) & ~size_t(3), '\0');
  return out;
}

const char *kCompat = "compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.13.0";

/// A blob shaped like the matmul reference blob, scaled down: two tiles.
ElfBuilder representative() {
  ElfBuilder b;
  b.add({"MetadataSection", kMetadataType, std::string(100, 'm')});
  b.add({"buffer.Constant.0.constant", llvm::ELF::SHT_PROGBITS,
         std::string(128, 'c')});
  b.add({"program.managedBarrier", llvm::ELF::SHT_PROGBITS,
         std::string(5 * kBarrierStride, 'b')});
  b.add({"task.dpu.invariant.0.0", llvm::ELF::SHT_PROGBITS,
         std::string(2 * 352, 'i')});
  b.add({"task.dpu.invariant.1.0", llvm::ELF::SHT_PROGBITS,
         std::string(352, 'i')});
  b.add({"task.dpu.variant.0.0", llvm::ELF::SHT_PROGBITS,
         std::string(3 * 224, 'v')});
  b.add({"task.dma.0.0", llvm::ELF::SHT_PROGBITS, std::string(4 * 224, 'd')});
  b.add({"task.dma.0.1", llvm::ELF::SHT_PROGBITS, std::string(224, 'd')});
  b.add({"task.shave.invocation.1.0", llvm::ELF::SHT_PROGBITS,
         std::string(96, 's')});
  b.add(
      {"task.shave.range.1.0", llvm::ELF::SHT_PROGBITS, std::string(40, 'r')});
  b.add({"note.MappedInferenceVersion", llvm::ELF::SHT_NOTE,
         note("MIV", 0xa000,
              std::string("\x00\x00\x00\x00\x0b\x00\x00\x00"
                          "\x0d\x00\x00\x00\x00\x00\x00\x00",
                          16)),
         0, 4});
  b.add({"compatibility_string", 0x8aaaaab2, std::string(kCompat) + '\0'});
  b.add({"io.NetworkInput.0", llvm::ELF::SHT_NOBITS, "", 4096});
  b.add({"buffer.DDR.0", llvm::ELF::SHT_NOBITS, "", 6144});
  // D-0073: allocations far larger than the file, at offset 0.
  b.add({"program.metadata.cmx", kCmxMetadata, "", 55552});
  b.add({"buffer.CMX_NN.0", kCmxSection, "", 1570848});
  b.add({"buffer.CMX_NN.1", kCmxSection, "", 1570848});
  b.add({"symtab", llvm::ELF::SHT_SYMTAB, std::string(48, '\0')});
  return b;
}

Inventory mustRead(const std::string &image) {
  llvm::Expected<Inventory> inv = buildInventory(image);
  EXPECT_THAT_EXPECTED(inv, llvm::Succeeded());
  if (!inv)
    return Inventory();
  return std::move(*inv);
}

std::string errorOf(const std::string &image) {
  llvm::Expected<Inventory> inv = buildInventory(image);
  if (inv)
    return "(no error)";
  return llvm::toString(inv.takeError());
}

TEST(ElfInventory, ReadsARepresentativeBlob) {
  std::string image = representative().build();
  Inventory inv = mustRead(image);

  EXPECT_EQ(inv.fileBytes, image.size());
  EXPECT_EQ(inv.sections.size(), 20u);
  EXPECT_TRUE(inv.stridesApplied);
  EXPECT_TRUE(inv.warnings.empty());

  ASSERT_TRUE(inv.compatibility);
  EXPECT_EQ(*inv.compatibility, kCompat);
  ASSERT_EQ(inv.compatibilityFields.size(), 5u);
  EXPECT_EQ(inv.compatibilityFields[1].first, "npu");
  EXPECT_EQ(inv.compatibilityFields[1].second, "5010");

  ASSERT_TRUE(inv.metadata);
  EXPECT_EQ(inv.metadata->size, 100u);

  ASSERT_EQ(inv.tiles.size(), 2u);
  auto at = [&](unsigned tile, TaskKind k) {
    return inv.tiles.at(tile).kinds[static_cast<unsigned>(k)];
  };
  EXPECT_EQ(at(0, TaskKind::DpuInvariant).tasks, 2u);
  EXPECT_EQ(at(1, TaskKind::DpuInvariant).tasks, 1u);
  EXPECT_EQ(at(0, TaskKind::DpuVariant).tasks, 3u);
  EXPECT_EQ(at(0, TaskKind::Dma).sections, 2u);
  EXPECT_EQ(at(0, TaskKind::Dma).tasks, 5u);
  EXPECT_EQ(at(1, TaskKind::ShaveInvocation).tasks, 1u);
  EXPECT_EQ(at(1, TaskKind::ShaveRange).tasks, 1u);
  EXPECT_EQ(at(1, TaskKind::Dma).sections, 0u);
  EXPECT_FALSE(at(1, TaskKind::Dma).tasks);
  EXPECT_EQ(inv.taskTotals[static_cast<unsigned>(TaskKind::DpuInvariant)].tasks,
            3u);
  EXPECT_EQ(inv.barriers.tasks, 5u);

  ASSERT_EQ(inv.cmx.size(), 2u);
  EXPECT_EQ(inv.cmx[0].size, 1570848u);
  EXPECT_EQ(inv.cmxMetadata, 55552u);
  ASSERT_EQ(inv.ddr.size(), 1u);
  EXPECT_EQ(inv.ddr[0].size, 6144u);
  ASSERT_EQ(inv.constants.size(), 1u);
  ASSERT_EQ(inv.io.size(), 1u);

  ASSERT_EQ(inv.notes.size(), 1u);
  EXPECT_EQ(inv.notes[0].name, "MIV");
  EXPECT_EQ(inv.notes[0].type, 0xa000u);
  EXPECT_EQ(inv.notes[0].descHex, "000000000b0000000d00000000000000");

  // The CMX allocations are counted as allocated bytes, never file bytes.
  const KindTotal &cmx = inv.byKind.at("buffer.cmx");
  EXPECT_EQ(cmx.sections, 2u);
  EXPECT_EQ(cmx.fileBytes, 0u);
  EXPECT_EQ(cmx.allocBytes, 2u * 1570848u);
  EXPECT_EQ(inv.byKind.at("task.dma").fileBytes, 5u * 224u);
  EXPECT_EQ(inv.byKind.at("symbol.table").sections, 1u);
  EXPECT_EQ(inv.byKind.at("string.table").sections, 1u);
  EXPECT_EQ(inv.byKind.at("null").sections, 1u);
}

TEST(ElfInventory, JsonCarriesEveryPart) {
  Inventory inv = mustRead(representative().build());
  llvm::json::Value v = toJSON(inv);
  const llvm::json::Object *o = v.getAsObject();
  ASSERT_TRUE(o);
  for (const char *key :
       {"elf", "sections_by_kind", "tasks", "barriers", "memory", "metadata",
        "compatibility", "notes", "sections", "warnings"})
    EXPECT_TRUE(o->get(key)) << key;
  EXPECT_EQ(o->getObject("barriers")->getInteger("tasks"), 5);
  EXPECT_EQ(
      o->getObject("compatibility")->getObject("fields")->getString("npu"),
      "5010");
  const llvm::json::Array *tiles = o->getObject("tasks")->getArray("per_tile");
  ASSERT_TRUE(tiles);
  EXPECT_EQ(tiles->size(), 2u);
}

TEST(ElfInventory, TextReportNamesTheParts) {
  Inventory inv = mustRead(representative().build());
  std::string text;
  llvm::raw_string_ostream os(text);
  printInventory(os, inv, /*listSections=*/true);
  EXPECT_THAT(text, HasSubstr("compatibility: compiler=8.5;npu=5010"));
  EXPECT_THAT(text, HasSubstr("barriers: 5 (120 B)"));
  EXPECT_THAT(text, HasSubstr("buffer.CMX_NN.0 1570848"));
  EXPECT_THAT(text, HasSubstr("(allocation)"));
}

TEST(ElfInventory, CountsAreNotInferredOffThePlatform) {
  ElfBuilder b;
  b.add({"task.dma.0.0", llvm::ELF::SHT_PROGBITS, std::string(224, 'd')});
  b.add({"compatibility_string", 0x8aaaaab2,
         std::string("compiler=8.5;npu=4000")});
  Inventory inv = mustRead(b.build());
  EXPECT_FALSE(inv.stridesApplied);
  EXPECT_FALSE(inv.taskTotals[static_cast<unsigned>(TaskKind::Dma)].tasks);
  ASSERT_EQ(inv.warnings.size(), 1u);
  EXPECT_THAT(inv.warnings[0], HasSubstr("not inferred"));
}

TEST(ElfInventory, AnUnevenSectionHasNoCount) {
  ElfBuilder b;
  b.add(
      {"task.dpu.variant.0.0", llvm::ELF::SHT_PROGBITS, std::string(225, 'v')});
  b.add({"compatibility_string", 0x8aaaaab2, std::string(kCompat)});
  Inventory inv = mustRead(b.build());
  EXPECT_TRUE(inv.stridesApplied);
  EXPECT_FALSE(inv.tiles.at(0).kinds[1].tasks);
  EXPECT_EQ(inv.tiles.at(0).kinds[1].bytes, 225u);
  EXPECT_FALSE(inv.warnings.empty());
  EXPECT_THAT(inv.warnings[0], HasSubstr("not a multiple"));
}

TEST(ElfInventory, AnOddlyNamedTaskSectionCountsInTheTotalsOnly) {
  ElfBuilder b;
  b.add({"task.dma.x", llvm::ELF::SHT_PROGBITS, std::string(224, 'd')});
  Inventory inv = mustRead(b.build());
  EXPECT_TRUE(inv.tiles.empty());
  EXPECT_EQ(inv.taskTotals[static_cast<unsigned>(TaskKind::Dma)].sections, 1u);
  ASSERT_FALSE(inv.warnings.empty());
  EXPECT_THAT(inv.warnings[0], HasSubstr("task.dma.x"));
}

TEST(ElfInventory, UnprintableCompatibilityIsNotReported) {
  ElfBuilder b;
  b.add({"compatibility_string", 0x8aaaaab2, std::string("npu=\x01\x02")});
  Inventory inv = mustRead(b.build());
  EXPECT_FALSE(inv.compatibility);
  ASSERT_FALSE(inv.warnings.empty());
  EXPECT_THAT(inv.warnings[0], HasSubstr("not printable"));
}

// D-0077: a fuzzed blob named a section with bytes that are not UTF-8, and
// llvm::json asserted when the inventory was written as JSON.
TEST(ElfInventory, UnprintableNamesAreEscaped) {
  ElfBuilder b;
  b.add({std::string("bad\xff\x01\\name", 10), llvm::ELF::SHT_PROGBITS,
         std::string(8, 'x')});
  Inventory inv = mustRead(b.build());
  ASSERT_EQ(inv.sections.size(), 3u);
  EXPECT_EQ(inv.sections[2].name, "bad\\xff\\x01\\x5cname");
  std::string json;
  llvm::raw_string_ostream os(json);
  os << toJSON(inv);
  EXPECT_THAT(json, HasSubstr("bad\\\\xff"));
}

TEST(ElfInventory, RefusesATruncatedHeader) {
  EXPECT_THAT(errorOf(std::string(10, '\0')), HasSubstr("truncated"));
  EXPECT_THAT(errorOf(""), HasSubstr("truncated"));
}

TEST(ElfInventory, RefusesBadIdentification) {
  std::string image = representative().build();
  std::string bad = image;
  bad[0] = 'X';
  EXPECT_THAT(errorOf(bad), HasSubstr("bad magic"));
  bad = image;
  bad[llvm::ELF::EI_CLASS] = llvm::ELF::ELFCLASS32;
  EXPECT_THAT(errorOf(bad), HasSubstr("not an ELF64 file"));
  bad = image;
  bad[llvm::ELF::EI_DATA] = llvm::ELF::ELFDATA2MSB;
  EXPECT_THAT(errorOf(bad), HasSubstr("not a little endian"));
}

TEST(ElfInventory, RefusesASectionPastTheEnd) {
  std::string image = representative().build();
  // Section 2 is MetadataSection; grow its size past the end of the file.
  ElfBuilder::put<uint64_t>(image, 64 + 64 * 2 + 32, image.size());
  EXPECT_THAT(errorOf(image), HasSubstr("'MetadataSection' lies outside"));
  // And an offset that wraps when the size is added.
  image = representative().build();
  ElfBuilder::put<uint64_t>(image, 64 + 64 * 2 + 24, ~uint64_t(0) - 4);
  EXPECT_THAT(errorOf(image), HasSubstr("lies outside the file"));
}

TEST(ElfInventory, RefusesASectionTablePastTheEnd) {
  std::string image = representative().build();
  ElfBuilder::put<uint64_t>(image, 40, image.size() + 64);
  EXPECT_THAT(errorOf(image), HasSubstr("invalid section header table"));
  image = representative().build();
  ElfBuilder::put<uint16_t>(image, 58, 40); // e_shentsize
  EXPECT_THAT(errorOf(image), HasSubstr("invalid section header table"));
}

TEST(ElfInventory, RefusesAMissingSectionTable) {
  std::string image = representative().build();
  ElfBuilder::put<uint64_t>(image, 40, 0);
  EXPECT_THAT(errorOf(image), HasSubstr("no section header table"));
}

TEST(ElfInventory, RefusesBadNames) {
  std::string image = representative().build();
  ElfBuilder::put<uint16_t>(image, 62, 200); // e_shstrndx out of range
  EXPECT_THAT(errorOf(image), HasSubstr("section name table"));
  image = representative().build();
  ElfBuilder::put<uint32_t>(image, 64 + 64 * 3, 0x7fffffff); // sh_name
  EXPECT_THAT(errorOf(image), HasSubstr("invalid name"));
}

TEST(ElfInventory, RefusesABadNote) {
  ElfBuilder b;
  std::string n = note("MIV", 1, std::string(16, '\0'));
  ElfBuilder::put<uint32_t>(n, 4, 0x10000); // descsz past the section
  b.add({"note.x", llvm::ELF::SHT_NOTE, n, 0, 4});
  EXPECT_THAT(errorOf(b.build()), HasSubstr("invalid note"));
}

} // namespace
