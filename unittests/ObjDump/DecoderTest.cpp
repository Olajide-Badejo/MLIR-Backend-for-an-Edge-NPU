//===- DecoderTest.cpp - Tests for the NPU 5010 descriptor decoder --------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The decoder (ADR 0064) on ELF images built in memory: a small blob with
// one DMA section, a barrier section, a CMX section, a symbol table and a
// relocation section, then one broken copy per named error. The lit and
// pytest suites run the tool on the committed fixture and on real blobs.
//
//===----------------------------------------------------------------------===//

#include "NPU/ObjDump/Decoder.h"
#include "NPU/ObjDump/ElfInventory.h"

#include "ElfBuilder.h"

#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Testing/Support/Error.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <cstring>
#include <string>

using namespace npu::objdump;
using namespace npu_objdump_test;
using ::testing::HasSubstr;

namespace {

constexpr uint32_t kCmxWorkspace = 0x8aaaaaad;
constexpr uint32_t kCompatType = 0x8aaaaab2;
constexpr uint32_t kMetadataType = 0x8aaaaaaa;

const char *kCompat5010 = "compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.13.0";

/// The index of a row of a table, by register and field name.
size_t row(DescriptorKind kind, llvm::StringRef reg, llvm::StringRef field) {
  const DescriptorTable &t = descriptorTable(kind);
  for (size_t i = 0; i < t.fields.size(); ++i)
    if (reg == t.fields[i].reg && field == t.fields[i].field)
      return i;
  ADD_FAILURE() << "no row " << reg.str() << "." << field.str();
  return 0;
}

std::string symbol(uint32_t name, uint8_t type, uint16_t shndx, uint64_t value,
                   uint64_t size) {
  std::string out(24, '\0');
  ElfBuilder::put<uint32_t>(out, 0, name);
  ElfBuilder::put<uint8_t>(out, 4, type);
  ElfBuilder::put<uint16_t>(out, 6, shndx);
  ElfBuilder::put<uint64_t>(out, 8, value);
  ElfBuilder::put<uint64_t>(out, 16, size);
  return out;
}

std::string rela(uint64_t offset, uint32_t sym, uint32_t type, int64_t addend) {
  std::string out(24, '\0');
  ElfBuilder::put<uint64_t>(out, 0, offset);
  ElfBuilder::put<uint64_t>(out, 8, (uint64_t(sym) << 32) | type);
  ElfBuilder::put<int64_t>(out, 16, addend);
  return out;
}

/// The parts of the small blob, so each test can break one of them.
struct Parts {
  std::string compat = std::string(kCompat5010) + '\0';
  std::string dma = std::string(2 * 224, '\0');
  std::string barriers = std::string(24, '\0');
  std::string relocs;
  uint32_t relaLink = 7;
  uint32_t relaInfo = 3;
  uint64_t relaEntsize = 24;
  uint32_t dmaType = llvm::ELF::SHT_PROGBITS;
  /// When not empty, a program.mapped_inference section (index 10).
  std::string mappedInference;

  Parts() {
    // DMA 1: barrier_en (bit 29) and atp_en (bit 31) of dma_cfg_fields at
    // byte 16, so byte 19 is 0xa0; dma_barrier_cons_mask_lower at 72 = 0x6.
    dma[224 + 19] = static_cast<char>(0xa0);
    dma[224 + 72] = 0x6;
    // Barrier 0: producer count 3 at byte 4, consumer count 2 at byte 6.
    barriers[4] = 3;
    barriers[6] = 2;
    relocs = rela(224 + 40, 1, 0, 64) + rela(0, 1, 0, 224);
  }

  std::string build() const {
    // Section indices: 0 NULL, 1 .shstrtab, then 2 onwards as added.
    std::string strtab("\0elfsym.task.dma.0.0\0elfsym.buffer.CMX_NN.0\0", 45);
    std::string symtab =
        symbol(0, 0, 0, 0, 0) + symbol(1, llvm::ELF::STT_SECTION, 3, 0, 0) +
        symbol(21, llvm::ELF::STT_SECTION, 5, 0x40200000, 1571840);
    ElfBuilder b;
    b.add({"compatibility_string", kCompatType, compat});                 // 2
    b.add({"task.dma.0.0", dmaType, dma});                                // 3
    b.add({"program.managedBarrier", llvm::ELF::SHT_PROGBITS, barriers}); // 4
    b.add({"buffer.CMX_NN.0", kCmxWorkspace, "", 4096});                  // 5
    b.add({".symstrtab", llvm::ELF::SHT_STRTAB, strtab, 0, 1});           // 6
    b.add({"symtab", llvm::ELF::SHT_SYMTAB, symtab, 0, 8, 6, 1, 24});     // 7
    b.add({"rela.task.dma.0.0.symtab", llvm::ELF::SHT_RELA, relocs, 0, 8,
           relaLink, relaInfo, relaEntsize});                        // 8
    b.add({"MetadataSection", kMetadataType, std::string(16, 'm')}); // 9
    if (!mappedInference.empty())
      b.add({"program.mapped_inference", llvm::ELF::SHT_PROGBITS,
             mappedInference}); // 10
    return b.build();
  }
};

llvm::Expected<Decode> decode(const std::string &image) {
  llvm::Expected<Inventory> inv = buildInventory(image);
  if (!inv)
    return inv.takeError();
  return decodeBlob(image, *inv);
}

std::string errorOf(const Parts &parts) {
  llvm::Expected<Decode> d = decode(parts.build());
  if (d)
    return "(no error)";
  return llvm::toString(d.takeError());
}

TEST(Decoder, TablesMatchTheirDescriptors) {
  struct Expect {
    DescriptorKind kind;
    uint32_t bytes;
    size_t rows;
  } expect[] = {{DescriptorKind::DpuInvariant, 352, 195},
                {DescriptorKind::DpuVariant, 224, 151},
                {DescriptorKind::Dma, 224, 100},
                {DescriptorKind::ManagedBarrier, 24, 8},
                {DescriptorKind::WorkItem, 64, 12},
                {DescriptorKind::MappedInference, 1728, 232},
                {DescriptorKind::ManagedMappedInference, 704, 100},
                {DescriptorKind::NnrtConfig, 112, 24}};
  for (const Expect &e : expect) {
    const DescriptorTable &t = descriptorTable(e.kind);
    EXPECT_EQ(t.kind, e.kind);
    EXPECT_EQ(t.bytes, e.bytes) << descriptorKindName(e.kind).str();
    EXPECT_EQ(t.fields.size(), e.rows) << descriptorKindName(e.kind).str();
    for (const FieldSpec &f : t.fields) {
      EXPECT_LE(f.regOffset + f.regSize, t.bytes) << f.reg;
      EXPECT_LE(f.bit + f.width, 8 * f.regSize) << f.reg << "." << f.field;
      EXPECT_GE(f.width, 1u);
      EXPECT_LE(f.width, 64u);
    }
  }
}

TEST(Decoder, ReadsFieldsLittleEndianAcrossBytes) {
  const uint8_t bytes[] = {0x00, 0xf0, 0x5a, 0x01};
  // Bits 12 to 19 of the 4 byte register at offset 0: 0xaf.
  FieldSpec f{"r", 0, 4, "f", 12, 8, "UINT", 1};
  EXPECT_EQ(readField(bytes, f), 0xafu);
  // A 1 bit field in the last byte.
  FieldSpec g{"r", 3, 1, "g", 0, 1, "UINT", 1};
  EXPECT_EQ(readField(bytes, g), 1u);
  // A field ending past the bytes is not read.
  FieldSpec h{"r", 2, 4, "h", 0, 32, "UINT", 1};
  EXPECT_EQ(readField(bytes, h), std::nullopt);
  FieldSpec wide{"r", 0, 4, "w", 0, 65, "UINT", 1};
  EXPECT_EQ(readField(bytes, wide), std::nullopt);
}

TEST(Decoder, NamesRelocationTypes) {
  EXPECT_EQ(relocationTypeName(0), "R_VPU_64");
  EXPECT_EQ(relocationTypeName(18), "R_VPU_64_BIT_OR_B21_B26_UNSET");
  EXPECT_EQ(relocationTypeName(1013), "R_VPU_64_MULT_SUB");
  EXPECT_TRUE(relocationTypeName(29).empty());
}

TEST(Decoder, DecodesASmallBlob) {
  llvm::Expected<Decode> d = decode(Parts().build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  EXPECT_TRUE(d->applied);
  EXPECT_TRUE(d->warnings.empty());

  ASSERT_EQ(d->descriptors.size(), 3u);
  const DecodedDescriptor &dma1 = d->descriptors[1];
  EXPECT_EQ(dma1.kind, DescriptorKind::Dma);
  EXPECT_EQ(dma1.section, "task.dma.0.0");
  EXPECT_EQ(dma1.index, 1u);
  EXPECT_EQ(dma1.offset, 224u);
  EXPECT_EQ(dma1.values[row(DescriptorKind::Dma, "dma_cfg_fields",
                            "dma_cfg_fields_barrier_en")],
            1u);
  EXPECT_EQ(dma1.values[row(DescriptorKind::Dma, "dma_cfg_fields",
                            "dma_cfg_fields_atp_en")],
            1u);
  EXPECT_EQ(dma1.values[row(DescriptorKind::Dma, "dma_cfg_fields",
                            "dma_cfg_fields_memset_en")],
            0u);
  EXPECT_EQ(dma1.values[row(DescriptorKind::Dma, "dma_barrier_cons_mask_lower",
                            "dma_barrier_cons_mask_lower")],
            6u);
  const DecodedDescriptor &bar = d->descriptors[2];
  EXPECT_EQ(bar.kind, DescriptorKind::ManagedBarrier);
  EXPECT_EQ(bar.values[row(DescriptorKind::ManagedBarrier, "tb_producer_count",
                           "tb_producer_count")],
            3u);
  EXPECT_EQ(bar.values[row(DescriptorKind::ManagedBarrier, "tb_consumer_count",
                           "tb_consumer_count")],
            2u);

  ASSERT_EQ(d->symbols.size(), 3u);
  EXPECT_EQ(d->symbols[2].name, "elfsym.buffer.CMX_NN.0");
  EXPECT_EQ(d->symbols[2].section, "buffer.CMX_NN.0");

  ASSERT_EQ(d->relocations.size(), 2u);
  const RelocationRecord &src = d->relocations[0];
  EXPECT_EQ(src.target, "task.dma.0.0");
  EXPECT_EQ(src.symbol, "elfsym.task.dma.0.0");
  EXPECT_EQ(src.addend, 64);
  EXPECT_EQ(src.descriptor, 1u);
  EXPECT_EQ(src.reg, "dma_src_addr");
  // Three registers start at byte 0; the 8 byte relocation patches the
  // first that is 8 bytes wide.
  EXPECT_EQ(d->relocations[1].reg, "dma_link_address");

  ASSERT_EQ(d->cmx.size(), 1u);
  EXPECT_EQ(d->cmx[0].tile, 0u);
  EXPECT_EQ(d->cmx[0].allocated, 4096u);
  EXPECT_EQ(d->cmx[0].symbolValue, 0x40200000u);
  EXPECT_EQ(d->cmx[0].symbolSize, 1571840u);

  ASSERT_EQ(d->notDecoded.size(), 2u);
  EXPECT_EQ(d->notDecoded[0].section, "compatibility_string");
  EXPECT_EQ(d->notDecoded[1].section, "MetadataSection");
}

TEST(Decoder, JsonAndTextCarryTheFields) {
  llvm::Expected<Decode> d = decode(Parts().build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  std::string json;
  llvm::raw_string_ostream js(json);
  js << toJSON(*d);
  EXPECT_THAT(json, HasSubstr("\"dma_cfg_fields.dma_cfg_fields_atp_en\":1"));
  EXPECT_THAT(json, HasSubstr("\"register\":\"dma_src_addr\""));
  EXPECT_THAT(json, HasSubstr("\"type_name\":\"R_VPU_64\""));
  EXPECT_THAT(json, HasSubstr("\"symbol_value\":1075838976"));

  std::string text;
  llvm::raw_string_ostream ts(text);
  printDecode(ts, *d, /*allFields=*/false);
  EXPECT_THAT(text, HasSubstr("task.dma.0.0 #1 (offset 224): dma"));
  EXPECT_THAT(text, HasSubstr("dma_cfg_fields.dma_cfg_fields_atp_en = 0x1"));
  EXPECT_THAT(text, ::testing::Not(HasSubstr("dma_cfg_fields_memset_en")));
  EXPECT_THAT(text, HasSubstr("(descriptor 1, dma_src_addr) R_VPU_64"));

  std::string all;
  llvm::raw_string_ostream as(all);
  printDecode(as, *d, /*allFields=*/true);
  EXPECT_THAT(all, HasSubstr("dma_cfg_fields.dma_cfg_fields_memset_en = 0x0"));
}

TEST(Decoder, RefusesAnotherPlatform) {
  Parts p;
  p.compat =
      std::string("compiler=8.5;npu=4000;t=6;elf=2.0.0;mi=11.13.0") + '\0';
  llvm::Expected<Decode> d = decode(p.build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  EXPECT_FALSE(d->applied);
  EXPECT_THAT(d->refusal, HasSubstr("npu=5010, elf=2.0.0 and mi=11.13.0"));
  EXPECT_TRUE(d->descriptors.empty());
  EXPECT_TRUE(d->relocations.empty());

  std::string text;
  llvm::raw_string_ostream ts(text);
  printDecode(ts, *d, false);
  EXPECT_THAT(text, HasSubstr("refused: the compatibility string"));
}

TEST(Decoder, RefusesAnotherMappedInferenceVersion) {
  Parts p;
  p.compat =
      std::string("compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.14.0") + '\0';
  llvm::Expected<Decode> d = decode(p.build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  EXPECT_FALSE(d->applied);
}

TEST(Decoder, ATruncatedDescriptorSectionIsANamedError) {
  Parts p;
  p.dma.resize(224 + 100);
  p.relocs = rela(40, 1, 0, 0);
  EXPECT_THAT(errorOf(p), HasSubstr("section 3 'task.dma.0.0': 324 bytes is "
                                    "not a whole number of 224 byte dma "
                                    "descriptors"));
}

TEST(Decoder, ADescriptorSectionWithoutBytesIsANamedError) {
  Parts p;
  p.dmaType = llvm::ELF::SHT_NOBITS;
  EXPECT_THAT(errorOf(p), HasSubstr("a dma descriptor section with no bytes"));
}

TEST(Decoder, ARelocationPastItsTargetIsANamedError) {
  Parts p;
  p.relocs = rela(2 * 224 - 4, 1, 0, 0);
  EXPECT_THAT(errorOf(p), HasSubstr("relocation 0: offset 444 and 8 bytes lie "
                                    "outside the target 'task.dma.0.0' (448 "
                                    "bytes)"));
}

TEST(Decoder, ASymbolIndexOutsideItsTableIsANamedError) {
  Parts p;
  p.relocs = rela(40, 9, 0, 0);
  EXPECT_THAT(errorOf(p), HasSubstr("relocation 0: symbol 9 is outside "
                                    "'symtab' (3 symbols)"));
}

TEST(Decoder, ARelocationSectionLinkedToANonSymbolTableIsANamedError) {
  Parts p;
  p.relaLink = 4;
  EXPECT_THAT(errorOf(p), HasSubstr("linked section 4 is not a symbol table"));
}

TEST(Decoder, AMissingRelocationTargetIsANamedError) {
  Parts p;
  p.relaInfo = 40;
  EXPECT_THAT(errorOf(p), HasSubstr("target section 40 does not exist"));
}

TEST(Decoder, ABadRelocationEntrySizeIsANamedError) {
  Parts p;
  p.relaEntsize = 16;
  EXPECT_THAT(errorOf(p), HasSubstr("invalid relocations:"));
}

TEST(Decoder, ATruncatedRelocationSectionIsANamedError) {
  Parts p;
  p.relocs.resize(30);
  EXPECT_THAT(errorOf(p), HasSubstr("invalid relocations:"));
}

TEST(Decoder, AnUnknownRelocationTypeIsReportedNotGuessed) {
  Parts p;
  p.relocs = rela(40, 1, 777, 0);
  llvm::Expected<Decode> d = decode(p.build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  ASSERT_EQ(d->warnings.size(), 1u);
  EXPECT_THAT(d->warnings[0], HasSubstr("type 777 is unknown to the tables"));
  std::string text;
  llvm::raw_string_ostream ts(text);
  printDecode(ts, *d, false);
  EXPECT_THAT(text, HasSubstr("unknown type 777"));
}

} // namespace

// N3 (ADR 0066): the mapped inference section holds the 1728 byte mapped
// inference and, when the blob has one, the 704 byte managed mapped
// inference right after it; any other size is listed, not decoded.
TEST(Decoder, SplitsTheMappedInferenceSection) {
  Parts p;
  p.mappedInference = std::string(1728 + 704, '\0');
  // miVpuNNRTApiVer at byte 0 of the mapped inference, MMI_final_barrier at
  // byte 4 of the managed one.
  p.mappedInference[0] = 0x0d;
  p.mappedInference[2] = 0x0b;
  p.mappedInference[1728 + 4] = 4;
  llvm::Expected<Decode> d = decode(p.build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  std::vector<const DecodedDescriptor *> found;
  for (const DecodedDescriptor &x : d->descriptors)
    if (x.section == "program.mapped_inference")
      found.push_back(&x);
  ASSERT_EQ(found.size(), 2u);
  EXPECT_EQ(found[0]->kind, DescriptorKind::MappedInference);
  EXPECT_EQ(found[0]->offset, 0u);
  EXPECT_EQ(found[0]->values[row(DescriptorKind::MappedInference,
                                 "miVpuNNRTApiVer", "miVpuNNRTApiVer")],
            0xb000du);
  EXPECT_EQ(found[1]->kind, DescriptorKind::ManagedMappedInference);
  EXPECT_EQ(found[1]->offset, 1728u);
  EXPECT_EQ(found[1]->index, 1u);
  EXPECT_EQ(found[1]->values[row(DescriptorKind::ManagedMappedInference,
                                 "MMI_final_barrier", "MMI_final_barrier")],
            4u);
}

TEST(Decoder, AnOddMappedInferenceSizeIsListedNotDecoded) {
  Parts p;
  p.mappedInference = std::string(1000, '\0');
  llvm::Expected<Decode> d = decode(p.build());
  ASSERT_THAT_EXPECTED(d, llvm::Succeeded());
  bool listed = false;
  for (const auto &nd : d->notDecoded)
    if (nd.section == "program.mapped_inference")
      listed = true;
  EXPECT_TRUE(listed);
  for (const DecodedDescriptor &x : d->descriptors)
    EXPECT_NE(x.section, "program.mapped_inference");
}
