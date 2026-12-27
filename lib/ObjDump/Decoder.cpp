//===- Decoder.cpp - Decode an NPU 5010 blob's descriptors ----------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The ELF structure is read with llvm::object's ELFFile, as in the
// inventory (ADR 0020): it bounds checks symbol and relocation arrays,
// their entry sizes and string table links. The checks left to this file
// are the ones only the NPU's conventions define: descriptor sections must
// hold whole descriptors, and a relocation must name a symbol of its table
// and patch bytes inside its target.
//
//===----------------------------------------------------------------------===//

#include "NPU/ObjDump/Decoder.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ELF.h"
#include "llvm/Object/ELFTypes.h"
#include "llvm/Support/FormatVariadic.h"

#include <map>

using namespace npu::objdump;
using llvm::Error;
using llvm::Expected;
using llvm::StringRef;
using llvm::Twine;

namespace json = llvm::json;
using ELFT = llvm::object::ELF64LE;

namespace {

// The field tables, one array per descriptor, expanded from the generated
// rows. The source line is kept for the JSON layout.
#define NPU_REG_TABLE(kind, bytes) constexpr FieldSpec kFields_##kind[] = {
#define NPU_REG_FIELD(reg, offset, size, field, bit, width, type, line)        \
  {#reg, offset, size, #field, bit, width, #type, line},
#define NPU_REG_TABLE_END(kind)                                                \
  }                                                                            \
  ;
#include "NPU5010Registers.inc"
#undef NPU_REG_TABLE
#undef NPU_REG_FIELD
#undef NPU_REG_TABLE_END

#define NPU_REG_TABLE(kind, bytes) constexpr uint32_t kBytes_##kind = bytes;
#define NPU_REG_FIELD(reg, offset, size, field, bit, width, type, line)
#define NPU_REG_TABLE_END(kind)
#include "NPU5010Registers.inc"
#undef NPU_REG_TABLE
#undef NPU_REG_FIELD
#undef NPU_REG_TABLE_END

const DescriptorTable kTables[kNumDescriptorKinds] = {
    {DescriptorKind::DpuInvariant, kBytes_dpu_invariant,
     llvm::ArrayRef<FieldSpec>(kFields_dpu_invariant)},
    {DescriptorKind::DpuVariant, kBytes_dpu_variant,
     llvm::ArrayRef<FieldSpec>(kFields_dpu_variant)},
    {DescriptorKind::Dma, kBytes_dma, llvm::ArrayRef<FieldSpec>(kFields_dma)},
    {DescriptorKind::ManagedBarrier, kBytes_managed_barrier,
     llvm::ArrayRef<FieldSpec>(kFields_managed_barrier)},
    {DescriptorKind::WorkItem, kBytes_work_item,
     llvm::ArrayRef<FieldSpec>(kFields_work_item)},
    {DescriptorKind::MappedInference, kBytes_mapped_inference,
     llvm::ArrayRef<FieldSpec>(kFields_mapped_inference)},
    {DescriptorKind::ManagedMappedInference, kBytes_managed_mapped_inference,
     llvm::ArrayRef<FieldSpec>(kFields_managed_mapped_inference)},
    {DescriptorKind::NnrtConfig, kBytes_nnrt_config,
     llvm::ArrayRef<FieldSpec>(kFields_nnrt_config)},
};

/// Relocation type numbers and names of npu_compiler_elf 5f0cf38,
/// core/include/vpux_elf/types/vpu_extensions.hpp (ELF-05 in the notes).
struct RelocName {
  uint32_t type;
  StringRef name;
};
constexpr RelocName kRelocNames[] = {
    {0, "R_VPU_64"},
    {1, "R_VPU_64_OR"},
    {2, "R_VPU_DISP40_RTM"},
    {3, "R_VPU_64_LSHIFT"},
    {4, "R_VPU_32"},
    {5, "R_VPU_32_RTM"},
    {6, "R_VPU_32_SUM"},
    {7, "R_VPU_32_MULTICAST_BASE"},
    {8, "R_VPU_32_MULTICAST_BASE_SUB"},
    {9, "R_VPU_DISP28_MULTICAST_OFFSET"},
    {10, "R_VPU_DISP4_MULTICAST_OFFSET_CMP"},
    {11, "R_VPU_LO_21"},
    {12, "R_VPU_LO_21_SUM"},
    {13, "R_VPU_LO_21_MULTICAST_BASE"},
    {14, "R_VPU_16_LSB_21_RSHIFT_5"},
    {15, "R_VPU_LO_21_RSHIFT_4"},
    {16, "R_VPU_CMX_LOCAL_RSHIFT_5"},
    {17, "R_VPU_32_BIT_OR_B21_B26_UNSET"},
    {18, "R_VPU_64_BIT_OR_B21_B26_UNSET"},
    {19, "R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_16"},
    {20, "R_VPU_16_LSB_21_RSHIFT_5_LSHIFT_CUSTOM"},
    {21, "R_VPU_32_BIT_OR_B21_B26_UNSET_HIGH_16"},
    {22, "R_VPU_32_BIT_OR_B21_B26_UNSET_LOW_16"},
    {23, "R_VPU_HIGH_27_BIT_OR"},
    {24, "R_VPU_32_OR_LO_19_LSB_21_RSHIFT_2"},
    {25, "R_VPU_DMA_TASK_INPUT"},
    {26, "R_VPU_DMA_TASK_OUTPUT"},
    {27, "R_VPU_DMA_TASK_INPUT_BIT"},
    {28, "R_VPU_DMA_TASK_OUTPUT_BIT"},
    {1011, "R_VPU_16_SUM"},
    {1012, "R_VPU_64_MULT"},
    {1013, "R_VPU_64_MULT_SUB"},
};

/// The bytes a relocation of this type may write at its offset. The 64 bit
/// types write 8; every other named type writes at most 4. An unknown type
/// is held to the 1 byte at its offset, the least that can be checked.
uint64_t relocationWidth(uint32_t type) {
  switch (type) {
  case 0:    // R_VPU_64
  case 1:    // R_VPU_64_OR
  case 2:    // R_VPU_DISP40_RTM
  case 3:    // R_VPU_64_LSHIFT
  case 18:   // R_VPU_64_BIT_OR_B21_B26_UNSET
  case 1012: // R_VPU_64_MULT
  case 1013: // R_VPU_64_MULT_SUB
    return 8;
  default:
    return relocationTypeName(type).empty() ? 1 : 4;
  }
}

Error fail(const Twine &msg) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), msg);
}

/// As in the inventory (D-0077): bytes outside printable ASCII become \xNN.
std::string printable(StringRef raw) {
  std::string out;
  for (unsigned char c : raw) {
    if (c >= 0x20 && c < 0x7f && c != '\\') {
      out.push_back(static_cast<char>(c));
    } else {
      out += "\\x";
      out += llvm::hexdigit(c >> 4, /*LowerCase=*/true);
      out += llvm::hexdigit(c & 0xf, /*LowerCase=*/true);
    }
  }
  return out;
}

/// One descriptor of a section: its kind and byte offset.
struct Slot {
  DescriptorKind kind;
  uint64_t offset;
};

/// The descriptor kind a section holds whole descriptors of, from its name
/// (ELF-03, PRG-01).
std::optional<DescriptorKind> sectionDescriptor(StringRef name) {
  if (name.starts_with("task.dpu.invariant."))
    return DescriptorKind::DpuInvariant;
  if (name.starts_with("task.dpu.variant."))
    return DescriptorKind::DpuVariant;
  if (name.starts_with("task.dma."))
    return DescriptorKind::Dma;
  if (name == "program.managedBarrier")
    return DescriptorKind::ManagedBarrier;
  if (name == "program.workItem")
    return DescriptorKind::WorkItem;
  if (name == "program.nnrt_config")
    return DescriptorKind::NnrtConfig;
  return std::nullopt;
}

/// The section that holds the mapped inference, followed by the managed
/// mapped inference when the blob has one (PRG-02).
constexpr StringRef kMappedInferenceSection = "program.mapped_inference";

/// Why a section in the file is listed and not decoded, or nullopt for a
/// section the decode reads or that carries no content of its own.
std::optional<StringRef> notDecodedReason(const SectionRecord &rec) {
  if (!rec.inFile)
    return std::nullopt;
  StringRef kind = rec.kind;
  if (kind.starts_with("task.shave") || kind == "shave.kernel")
    return StringRef("opaque: SHAVE kernel code or data is never decoded");
  if (kind == "buffer.constant")
    return StringRef("data: weights and constants");
  if (kind == "metadata" || kind == "program" || kind == "profiling" ||
      kind == "info" || kind == "other")
    return StringRef("not decoded in N1 (docs/HARDWARE_NOTES.md, Outside "
                     "these notes)");
  return std::nullopt;
}

constexpr uint32_t kShtCmxMetadata = 0x8aaaaaac;  // ELF-01
constexpr uint32_t kShtCmxWorkspace = 0x8aaaaaad; // ELF-01

} // namespace

StringRef npu::objdump::descriptorKindName(DescriptorKind kind) {
  switch (kind) {
  case DescriptorKind::DpuInvariant:
    return "dpu_invariant";
  case DescriptorKind::DpuVariant:
    return "dpu_variant";
  case DescriptorKind::Dma:
    return "dma";
  case DescriptorKind::ManagedBarrier:
    return "managed_barrier";
  case DescriptorKind::WorkItem:
    return "work_item";
  case DescriptorKind::MappedInference:
    return "mapped_inference";
  case DescriptorKind::ManagedMappedInference:
    return "managed_mapped_inference";
  case DescriptorKind::NnrtConfig:
    return "nnrt_config";
  }
  llvm_unreachable("unknown descriptor kind");
}

const DescriptorTable &npu::objdump::descriptorTable(DescriptorKind kind) {
  return kTables[static_cast<unsigned>(kind)];
}

std::optional<uint64_t> npu::objdump::readField(llvm::ArrayRef<uint8_t> desc,
                                                const FieldSpec &field) {
  if (field.width == 0 || field.width > 64)
    return std::nullopt;
  uint64_t first = uint64_t(field.regOffset) * 8 + field.bit;
  uint64_t end = first + field.width;
  if (end > uint64_t(desc.size()) * 8)
    return std::nullopt;
  uint64_t value = 0;
  for (uint64_t bit = first; bit < end; ++bit)
    if ((desc[bit / 8] >> (bit % 8)) & 1)
      value |= uint64_t(1) << (bit - first);
  return value;
}

StringRef npu::objdump::relocationTypeName(uint32_t type) {
  for (const RelocName &r : kRelocNames)
    if (r.type == type)
      return r.name;
  return StringRef();
}

Expected<Decode> npu::objdump::decodeBlob(StringRef bytes,
                                          const Inventory &inv) {
  Decode out;
  std::map<std::string, std::string> compat(inv.compatibilityFields.begin(),
                                            inv.compatibilityFields.end());
  if (compat["npu"] != kDecodePlatform || compat["elf"] != kDecodeElfVersion ||
      compat["mi"] != kDecodeMiVersion) {
    out.refusal =
        llvm::formatv("the compatibility string does not name "
                      "npu={0}, elf={1} and mi={2}, the platform "
                      "and versions the field tables are for; "
                      "nothing is decoded",
                      kDecodePlatform, kDecodeElfVersion, kDecodeMiVersion)
            .str();
    return out;
  }
  out.applied = true;

  // buildInventory has already checked the identification bytes, the
  // section header table and that every section in the file lies inside it.
  Expected<llvm::object::ELFFile<ELFT>> fileOrErr =
      llvm::object::ELFFile<ELFT>::create(bytes);
  if (!fileOrErr)
    return fail("invalid ELF: " + llvm::toString(fileOrErr.takeError()));
  const llvm::object::ELFFile<ELFT> &file = *fileOrErr;
  Expected<ELFT::ShdrRange> sectionsOrErr = file.sections();
  if (!sectionsOrErr)
    return fail("invalid section header table: " +
                llvm::toString(sectionsOrErr.takeError()));
  ELFT::ShdrRange sections = *sectionsOrErr;
  if (sections.size() != inv.sections.size())
    return fail("the section table changed between inventory and decode");
  const uint8_t *base = bytes.bytes_begin();
  auto where = [&](const SectionRecord &rec) {
    return llvm::formatv("section {0} '{1}'", rec.index, rec.name).str();
  };

  // Symbol tables. ELFFile checks the entry size, the extent and the
  // string table link; a symbol whose section index names no section is
  // reported, not fatal.
  std::map<unsigned, std::vector<SymbolRecord>> symtabs;
  for (const SectionRecord &rec : inv.sections) {
    if (rec.type != llvm::ELF::SHT_SYMTAB)
      continue;
    const ELFT::Shdr &sh = sections[rec.index];
    Expected<ELFT::SymRange> symsOrErr = file.symbols(&sh);
    if (!symsOrErr)
      return fail(where(rec) + ": invalid symbol table: " +
                  llvm::toString(symsOrErr.takeError()));
    Expected<StringRef> strtabOrErr =
        file.getStringTableForSymtab(sh, sections);
    if (!strtabOrErr)
      return fail(where(rec) + ": invalid symbol name table: " +
                  llvm::toString(strtabOrErr.takeError()));
    std::vector<SymbolRecord> &table = symtabs[rec.index];
    unsigned index = 0;
    for (const ELFT::Sym &sym : *symsOrErr) {
      SymbolRecord s;
      s.table = rec.name;
      s.index = index++;
      Expected<StringRef> nameOrErr = sym.getName(*strtabOrErr);
      if (!nameOrErr)
        return fail(where(rec) + ": symbol " + Twine(s.index) +
                    ": invalid name: " + llvm::toString(nameOrErr.takeError()));
      s.name = printable(*nameOrErr);
      s.value = sym.st_value;
      s.size = sym.st_size;
      s.type = sym.getType();
      s.bind = sym.getBinding();
      s.shndx = sym.st_shndx;
      if (s.shndx != llvm::ELF::SHN_UNDEF &&
          s.shndx < llvm::ELF::SHN_LORESERVE) {
        if (s.shndx < inv.sections.size())
          s.section = inv.sections[s.shndx].name;
        else
          out.warnings.push_back(llvm::formatv("{0}: symbol {1} '{2}' names "
                                               "section {3}, which does not "
                                               "exist",
                                               where(rec), s.index, s.name,
                                               s.shndx)
                                     .str());
      }
      table.push_back(s);
    }
    out.symbols.insert(out.symbols.end(), table.begin(), table.end());
  }

  // Descriptors: a descriptor section must hold whole descriptors.
  std::map<unsigned, std::vector<Slot>> descriptorSections;
  for (const SectionRecord &rec : inv.sections) {
    std::vector<Slot> slots;
    if (rec.name == kMappedInferenceSection) {
      uint32_t mi = descriptorTable(DescriptorKind::MappedInference).bytes;
      uint32_t mmi =
          descriptorTable(DescriptorKind::ManagedMappedInference).bytes;
      if (!rec.inFile || (rec.size != mi && rec.size != uint64_t(mi) + mmi)) {
        out.notDecoded.push_back(
            {rec.name, llvm::formatv("{0} bytes: neither a {1} byte mapped "
                                     "inference nor one followed by a {2} "
                                     "byte managed mapped inference",
                                     rec.size, mi, mmi)
                           .str()});
        continue;
      }
      slots.push_back({DescriptorKind::MappedInference, 0});
      if (rec.size != mi)
        slots.push_back({DescriptorKind::ManagedMappedInference, mi});
    } else {
      std::optional<DescriptorKind> kind = sectionDescriptor(rec.name);
      if (!kind) {
        if (std::optional<StringRef> why = notDecodedReason(rec))
          out.notDecoded.push_back({rec.name, why->str()});
        continue;
      }
      const DescriptorTable &table = descriptorTable(*kind);
      if (!rec.inFile)
        return fail(where(rec) + ": a " + descriptorKindName(*kind) +
                    " descriptor section with no bytes in the file");
      if (rec.size % table.bytes != 0)
        return fail(llvm::formatv("{0}: {1} bytes is not a whole number of "
                                  "{2} byte {3} descriptors",
                                  where(rec), rec.size, table.bytes,
                                  descriptorKindName(*kind))
                        .str());
      for (uint64_t at = 0; at < rec.size; at += table.bytes)
        slots.push_back({*kind, at});
    }
    for (unsigned i = 0; i < slots.size(); ++i) {
      const DescriptorTable &table = descriptorTable(slots[i].kind);
      DecodedDescriptor d;
      d.kind = slots[i].kind;
      d.section = rec.name;
      d.sectionIndex = rec.index;
      d.index = i;
      d.offset = slots[i].offset;
      llvm::ArrayRef<uint8_t> desc(base + rec.offset + d.offset, table.bytes);
      d.values.reserve(table.fields.size());
      for (const FieldSpec &f : table.fields) {
        std::optional<uint64_t> v = readField(desc, f);
        if (!v)
          return fail(llvm::formatv("{0}: field {1}.{2} lies outside the "
                                    "{3} byte descriptor",
                                    where(rec), f.reg, f.field, table.bytes)
                          .str());
        d.values.push_back(*v);
      }
      out.descriptors.push_back(std::move(d));
    }
    descriptorSections[rec.index] = std::move(slots);
  }

  // Relocations: the target and the symbol table must exist, every symbol
  // index must lie in its table and every patched byte inside the target.
  for (const SectionRecord &rec : inv.sections) {
    if (rec.type == llvm::ELF::SHT_REL)
      return fail(where(rec) + ": SHT_REL relocations; the NPU blobs use "
                               "SHT_RELA only");
    if (rec.type != llvm::ELF::SHT_RELA)
      continue;
    const ELFT::Shdr &sh = sections[rec.index];
    if (sh.sh_info == 0 || sh.sh_info >= inv.sections.size())
      return fail(where(rec) + ": target section " + Twine(sh.sh_info) +
                  " does not exist");
    if (sh.sh_link >= inv.sections.size() ||
        inv.sections[sh.sh_link].type != llvm::ELF::SHT_SYMTAB)
      return fail(where(rec) + ": linked section " + Twine(sh.sh_link) +
                  " is not a symbol table");
    const SectionRecord &target = inv.sections[sh.sh_info];
    const std::vector<SymbolRecord> &symtab = symtabs[sh.sh_link];
    Expected<ELFT::RelaRange> relasOrErr = file.relas(sh);
    if (!relasOrErr)
      return fail(where(rec) + ": invalid relocations: " +
                  llvm::toString(relasOrErr.takeError()));
    auto kindIt = descriptorSections.find(target.index);
    unsigned entry = 0;
    for (const ELFT::Rela &rela : *relasOrErr) {
      RelocationRecord r;
      r.section = rec.name;
      r.target = target.name;
      r.offset = rela.r_offset;
      r.type = rela.getType(/*IsMips64EL=*/false);
      r.symbolTable = inv.sections[sh.sh_link].name;
      r.symbolIndex = rela.getSymbol(/*IsMips64EL=*/false);
      r.addend = rela.r_addend;
      if (r.symbolIndex >= symtab.size())
        return fail(llvm::formatv("{0}: relocation {1}: symbol {2} is "
                                  "outside '{3}' ({4} symbols)",
                                  where(rec), entry, r.symbolIndex,
                                  r.symbolTable, symtab.size())
                        .str());
      r.symbol = symtab[r.symbolIndex].name;
      uint64_t width = relocationWidth(r.type);
      if (r.offset > target.size || width > target.size - r.offset)
        return fail(llvm::formatv("{0}: relocation {1}: offset {2} and {3} "
                                  "bytes lie outside the target '{4}' ({5} "
                                  "bytes)",
                                  where(rec), entry, r.offset, width,
                                  target.name, target.size)
                        .str());
      if (relocationTypeName(r.type).empty())
        out.warnings.push_back(llvm::formatv("{0}: relocation {1}: type {2} "
                                             "is unknown to the tables",
                                             where(rec), entry, r.type)
                                   .str());
      const Slot *slot = nullptr;
      if (kindIt != descriptorSections.end())
        for (unsigned i = 0; i < kindIt->second.size(); ++i) {
          const Slot &s = kindIt->second[i];
          if (s.offset <= r.offset &&
              r.offset < s.offset + descriptorTable(s.kind).bytes) {
            slot = &s;
            r.descriptor = i;
          }
        }
      if (slot) {
        const DescriptorTable &table = descriptorTable(slot->kind);
        uint64_t inner = r.offset - slot->offset;
        // The register that starts at the offset and is wide enough for
        // the relocation (registers can share an offset as alternative
        // views of the same bytes), else any that starts there, else the
        // one the offset falls in.
        for (const FieldSpec &f : table.fields)
          if (f.regOffset == inner && f.regSize >= width) {
            r.reg = f.reg;
            break;
          }
        if (r.reg.empty())
          for (const FieldSpec &f : table.fields)
            if (f.regOffset == inner) {
              r.reg = f.reg;
              break;
            }
        if (r.reg.empty())
          for (const FieldSpec &f : table.fields)
            if (f.regOffset < inner && inner < f.regOffset + f.regSize) {
              r.reg = f.reg;
              r.regDelta = inner - f.regOffset;
              break;
            }
      }
      out.relocations.push_back(std::move(r));
      ++entry;
    }
  }

  // The CMX layout: each vendor CMX section with its section symbol.
  for (const SectionRecord &rec : inv.sections) {
    if (rec.type != kShtCmxWorkspace && rec.type != kShtCmxMetadata)
      continue;
    CmxRecord c;
    c.section = rec.name;
    c.type = rec.type;
    c.allocated = rec.size;
    StringRef name = rec.name;
    unsigned tile = 0;
    if (name.consume_front("buffer.CMX_NN.") && !name.getAsInteger(10, tile))
      c.tile = tile;
    for (const SymbolRecord &s : out.symbols)
      if (s.shndx == rec.index && s.type == llvm::ELF::STT_SECTION) {
        c.symbolValue = s.value;
        c.symbolSize = s.size;
        break;
      }
    if (!c.symbolValue)
      out.warnings.push_back(where(rec) + ": no section symbol gives its "
                                          "address");
    out.cmx.push_back(std::move(c));
  }
  return out;
}

json::Value npu::objdump::toJSON(const Decode &decode) {
  json::Object root{{"applied", decode.applied}};
  root["refusal"] =
      decode.applied ? json::Value(nullptr) : json::Value(decode.refusal);

  json::Object layout;
  for (unsigned k = 0; k < kNumDescriptorKinds; ++k) {
    const DescriptorTable &table = descriptorTable(DescriptorKind(k));
    json::Array rows;
    for (const FieldSpec &f : table.fields)
      rows.push_back(json::Array{f.reg, f.regOffset, f.regSize, f.field, f.bit,
                                 f.width, f.type, f.line});
    layout[descriptorKindName(DescriptorKind(k))] =
        json::Object{{"bytes", table.bytes}, {"fields", std::move(rows)}};
  }
  root["tables"] = json::Object{
      {"source", "npu_compiler 2504676, NPUReg50XX types.td"},
      {"row", json::Array{"register", "register_offset", "register_bytes",
                          "field", "bit", "width", "type", "source_line"}},
      {"descriptors", std::move(layout)}};

  json::Array cmx;
  for (const CmxRecord &c : decode.cmx) {
    json::Object o{
        {"section", c.section}, {"type", c.type}, {"allocated", c.allocated}};
    o["tile"] = c.tile ? json::Value(*c.tile) : json::Value(nullptr);
    o["symbol_value"] =
        c.symbolValue ? json::Value(*c.symbolValue) : json::Value(nullptr);
    o["symbol_size"] =
        c.symbolSize ? json::Value(*c.symbolSize) : json::Value(nullptr);
    cmx.push_back(std::move(o));
  }

  json::Array symbols;
  for (const SymbolRecord &s : decode.symbols)
    symbols.push_back(json::Object{{"table", s.table},
                                   {"index", s.index},
                                   {"name", s.name},
                                   {"value", s.value},
                                   {"size", s.size},
                                   {"type", s.type},
                                   {"bind", s.bind},
                                   {"shndx", s.shndx},
                                   {"section", s.section}});

  json::Array relocations;
  for (const RelocationRecord &r : decode.relocations) {
    json::Object o{{"section", r.section},
                   {"target", r.target},
                   {"offset", r.offset},
                   {"type", r.type},
                   {"symbol_table", r.symbolTable},
                   {"symbol_index", r.symbolIndex},
                   {"symbol", r.symbol},
                   {"addend", r.addend}};
    StringRef name = relocationTypeName(r.type);
    o["type_name"] = name.empty() ? json::Value(nullptr) : json::Value(name);
    o["descriptor"] =
        r.descriptor ? json::Value(*r.descriptor) : json::Value(nullptr);
    o["register"] = r.reg.empty() ? json::Value(nullptr) : json::Value(r.reg);
    o["register_delta"] = r.regDelta;
    relocations.push_back(std::move(o));
  }

  json::Array descriptors;
  for (const DecodedDescriptor &d : decode.descriptors) {
    const DescriptorTable &table = descriptorTable(d.kind);
    json::Object fields;
    for (size_t i = 0; i < table.fields.size(); ++i)
      fields[(Twine(table.fields[i].reg) + "." + table.fields[i].field).str()] =
          d.values[i];
    descriptors.push_back(json::Object{{"kind", descriptorKindName(d.kind)},
                                       {"section", d.section},
                                       {"section_index", d.sectionIndex},
                                       {"index", d.index},
                                       {"offset", d.offset},
                                       {"fields", std::move(fields)}});
  }

  json::Array notDecoded;
  for (const NotDecoded &n : decode.notDecoded)
    notDecoded.push_back(
        json::Object{{"section", n.section}, {"reason", n.reason}});

  json::Array warnings;
  for (const std::string &w : decode.warnings)
    warnings.push_back(w);

  root["cmx"] = std::move(cmx);
  root["symbols"] = std::move(symbols);
  root["relocations"] = std::move(relocations);
  root["descriptors"] = std::move(descriptors);
  root["not_decoded"] = std::move(notDecoded);
  root["warnings"] = std::move(warnings);
  return root;
}

void npu::objdump::printDecode(llvm::raw_ostream &os, const Decode &decode,
                               bool allFields) {
  os << "\ndecode (field tables: npu_compiler 2504676 NPUReg50XX, "
        "docs/HARDWARE_NOTES.md):\n";
  if (!decode.applied) {
    os << "  refused: " << decode.refusal << "\n";
    return;
  }

  os << "\ncmx layout:\n";
  for (const CmxRecord &c : decode.cmx) {
    std::string tile = c.tile ? "tile " + std::to_string(*c.tile) : "-";
    std::string symbol =
        c.symbolValue ? llvm::formatv("symbol value {0:x8} size {1}",
                                      *c.symbolValue, c.symbolSize.value_or(0))
                            .str()
                      : std::string("no section symbol");
    os << llvm::formatv("  {0,-24} {1,-7} type {2:x8} allocated {3,8} B  "
                        "{4}\n",
                        c.section, tile, c.type, c.allocated, symbol);
  }

  os << "\nsymbols:\n";
  for (const SymbolRecord &s : decode.symbols)
    os << llvm::formatv(
        "  {0}[{1}] '{2}' value {3:x8} size {4} type {5} "
        "bind {6} section {7}\n",
        s.table, s.index, s.name, s.value, s.size, s.type, s.bind,
        s.section.empty() ? std::to_string(s.shndx) : "'" + s.section + "'");

  os << "\nrelocations:\n";
  for (const RelocationRecord &r : decode.relocations) {
    StringRef name = relocationTypeName(r.type);
    std::string type =
        name.empty() ? "unknown type " + std::to_string(r.type) : name.str();
    std::string at;
    if (r.descriptor) {
      at = llvm::formatv(" (descriptor {0}, {1}{2})", *r.descriptor,
                         r.reg.empty() ? std::string("no register") : r.reg,
                         r.regDelta ? " +" + std::to_string(r.regDelta)
                                    : std::string())
               .str();
    }
    os << llvm::formatv("  {0}: {1}+{2}{3} {4} '{5}' {6}{7}\n", r.section,
                        r.target, r.offset, at, type, r.symbol,
                        r.addend < 0 ? "- " : "+ ",
                        r.addend < 0 ? -static_cast<uint64_t>(r.addend)
                                     : static_cast<uint64_t>(r.addend));
  }

  os << "\ndescriptors" << (allFields ? "" : " (fields that are 0 left out)")
     << ":\n";
  for (const DecodedDescriptor &d : decode.descriptors) {
    const DescriptorTable &table = descriptorTable(d.kind);
    os << llvm::formatv("  {0} #{1} (offset {2}): {3}\n", d.section, d.index,
                        d.offset, descriptorKindName(d.kind));
    for (size_t i = 0; i < table.fields.size(); ++i) {
      if (!allFields && d.values[i] == 0)
        continue;
      os << "    " << table.fields[i].reg << "." << table.fields[i].field
         << " = 0x" << llvm::utohexstr(d.values[i], /*LowerCase=*/true) << "\n";
    }
  }

  if (!decode.notDecoded.empty()) {
    os << "\nnot decoded:\n";
    for (const NotDecoded &n : decode.notDecoded)
      os << "  " << n.section << ": " << n.reason << "\n";
  }
  for (const std::string &w : decode.warnings)
    os << "warning: decode: " << w << "\n";
}
