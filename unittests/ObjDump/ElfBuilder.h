//===- ElfBuilder.h - ELF images built in memory for the tests -*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The minimal ELF64 images the NPUObjDump tests feed the inventory and the
// decoder, built in memory so each test shows its bytes.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_UNITTESTS_OBJDUMP_ELFBUILDER_H
#define NPU_UNITTESTS_OBJDUMP_ELFBUILDER_H

#include "llvm/ADT/StringRef.h"
#include "llvm/BinaryFormat/ELF.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace npu_objdump_test {

struct Section {
  std::string name;
  uint32_t type = llvm::ELF::SHT_PROGBITS;
  std::string data;
  /// For an allocation: the size recorded with offset 0 and no file bytes.
  uint64_t allocSize = 0;
  uint64_t align = 8;
  /// sh_link, sh_info and sh_entsize; a section index counts the NULL
  /// section and .shstrtab, so the first added section is index 2.
  uint32_t link = 0;
  uint32_t info = 0;
  uint64_t entsize = 0;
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
    for (size_t i = 0; i < sections.size(); ++i) {
      header(i + 2, nameOffsets[i + 1], sections[i].type, placed[i + 1],
             sections[i].align);
      size_t at = 64 + 64 * (i + 2);
      put<uint32_t>(out, at + 40, sections[i].link);
      put<uint32_t>(out, at + 44, sections[i].info);
      put<uint64_t>(out, at + 56, sections[i].entsize);
    }
    return out;
  }

  template <typename T> static void put(std::string &out, size_t at, T value) {
    std::memcpy(&out[at], &value, sizeof(T));
  }

private:
  std::vector<Section> sections;
};

inline std::string note(llvm::StringRef name, uint32_t type,
                        const std::string &desc) {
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

} // namespace npu_objdump_test

#endif // NPU_UNITTESTS_OBJDUMP_ELFBUILDER_H
