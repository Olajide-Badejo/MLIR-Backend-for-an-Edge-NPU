//===- Elf.cpp - The ELF writer of the native backend ---------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The rules are stated in Elf.h. Every multi-byte value is little endian.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/Elf.h"

#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>

using namespace npu::native;
using llvm::ArrayRef;
using llvm::Expected;

namespace {

constexpr uint64_t kEhdrSize = 64;
constexpr uint64_t kShdrSize = 64;
constexpr uint64_t kSymSize = 24;
constexpr uint64_t kRelaSize = 24;

llvm::Error fail(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

uint64_t alignUp(uint64_t value, uint64_t align) {
  if (align <= 1)
    return value;
  return (value + align - 1) / align * align;
}

void put(std::vector<uint8_t> &out, uint64_t at, uint64_t value,
         unsigned bytes) {
  for (unsigned i = 0; i < bytes; ++i)
    out[at + i] = static_cast<uint8_t>(value >> (8 * i));
}

uint64_t get(ArrayRef<uint8_t> in, uint64_t at, unsigned bytes) {
  uint64_t value = 0;
  for (unsigned i = 0; i < bytes; ++i)
    value |= uint64_t(in[at + i]) << (8 * i);
  return value;
}

/// Appends `name` with its NUL and returns its offset; zero for an empty
/// name (the table's leading NUL).
uint32_t intern(std::vector<uint8_t> &table, llvm::StringRef name) {
  if (name.empty())
    return 0;
  uint32_t at = static_cast<uint32_t>(table.size());
  table.insert(table.end(), name.begin(), name.end());
  table.push_back(0);
  return at;
}

/// Whether a section header describes bytes in the file: a section of
/// size zero, the null section and a logical section (offset zero, or
/// SHT_NOBITS) do not.
bool hasFileBytes(uint32_t type, uint64_t offset, uint64_t size) {
  return type != llvm::ELF::SHT_NOBITS && type != llvm::ELF::SHT_NULL &&
         size != 0 && offset != 0;
}

struct Header {
  uint64_t offset = 0;
  uint64_t size = 0;
  uint32_t name = 0;
};

std::string cString(ArrayRef<uint8_t> table, uint64_t at) {
  std::string out;
  for (uint64_t i = at; i < table.size() && table[i] != 0; ++i)
    out.push_back(static_cast<char>(table[i]));
  return out;
}

} // namespace

Expected<std::vector<uint8_t>> npu::native::writeElf(const ElfImage &image) {
  const std::vector<ElfSection> &secs = image.sections;
  if (secs.size() < 3 || secs[0].type != llvm::ELF::SHT_NULL ||
      secs[1].type != llvm::ELF::SHT_STRTAB ||
      secs[2].type != llvm::ELF::SHT_STRTAB)
    return fail("the image must start with the null section and the two "
                "string tables");

  // The string tables, in section order.
  std::vector<uint8_t> shstr(1, 0), symstr(1, 0);
  std::vector<Header> headers(secs.size());
  std::vector<std::vector<uint8_t>> bodies(secs.size());
  for (size_t i = 0; i < secs.size(); ++i) {
    const ElfSection &s = secs[i];
    if (s.type == llvm::ELF::SHT_SYMTAB) {
      std::vector<uint8_t> &b = bodies[i];
      b.assign(kSymSize * (s.symbols.size() + 1), 0);
      for (size_t k = 0; k < s.symbols.size(); ++k) {
        const ElfSymbol &sym = s.symbols[k];
        uint64_t at = kSymSize * (k + 1);
        put(b, at, intern(symstr, sym.name), 4);
        put(b, at + 4, sym.info, 1);
        put(b, at + 5, sym.other, 1);
        put(b, at + 6, sym.shndx, 2);
        put(b, at + 8, sym.value, 8);
        put(b, at + 16, sym.size, 8);
      }
    } else if (s.type == llvm::ELF::SHT_RELA) {
      std::vector<uint8_t> &b = bodies[i];
      b.assign(kRelaSize * s.relocations.size(), 0);
      for (size_t k = 0; k < s.relocations.size(); ++k) {
        const ElfRela &r = s.relocations[k];
        uint64_t at = kRelaSize * k;
        put(b, at, r.offset, 8);
        put(b, at + 8, (uint64_t(r.symbol) << 32) | r.type, 8);
        put(b, at + 16, static_cast<uint64_t>(r.addend), 8);
      }
    } else if (i > 2) {
      bodies[i] = s.data;
    }
    headers[i].name = intern(shstr, s.name);
  }
  bodies[1] = shstr;
  bodies[2] = symstr;

  // The layout.
  uint64_t cursor = kEhdrSize + kShdrSize * secs.size();
  for (size_t i = 0; i < secs.size(); ++i) {
    const ElfSection &s = secs[i];
    uint64_t size = s.logical ? s.logicalSize : bodies[i].size();
    if (s.type == llvm::ELF::SHT_NULL)
      size = 0;
    headers[i].size = size;
    cursor = alignUp(cursor, s.addralign);
    if (!s.logical && s.type != llvm::ELF::SHT_NULL && size != 0) {
      headers[i].offset = cursor;
      cursor += size;
    }
  }

  std::vector<uint8_t> out(cursor, 0);
  // e_ident: magic, ELFCLASS64, ELFDATA2LSB, version and the rest zero.
  out[0] = 0x7f;
  out[1] = 'E';
  out[2] = 'L';
  out[3] = 'F';
  out[4] = llvm::ELF::ELFCLASS64;
  out[5] = llvm::ELF::ELFDATA2LSB;
  put(out, 16, llvm::ELF::ET_REL, 2);
  put(out, 18, llvm::ELF::EM_NONE, 2);
  put(out, 20, 0, 4);         // e_version
  put(out, 24, 0, 8);         // e_entry
  put(out, 32, 0, 8);         // e_phoff
  put(out, 40, kEhdrSize, 8); // e_shoff
  put(out, 48, 0, 4);         // e_flags
  put(out, 52, kEhdrSize, 2);
  put(out, 54, 0, 2); // e_phentsize
  put(out, 56, 0, 2); // e_phnum
  put(out, 58, kShdrSize, 2);
  put(out, 60, secs.size(), 2);
  put(out, 62, 1, 2); // e_shstrndx

  for (size_t i = 0; i < secs.size(); ++i) {
    const ElfSection &s = secs[i];
    uint64_t at = kEhdrSize + kShdrSize * i;
    uint64_t entsize = s.entsize;
    put(out, at, headers[i].name, 4);
    put(out, at + 4, s.type, 4);
    put(out, at + 8, s.flags, 8);
    put(out, at + 16, s.addr, 8);
    put(out, at + 24, headers[i].offset, 8);
    put(out, at + 32, headers[i].size, 8);
    put(out, at + 40, s.link, 4);
    put(out, at + 44, s.info, 4);
    put(out, at + 48, s.addralign, 8);
    put(out, at + 56, entsize, 8);
    if (headers[i].offset)
      std::copy(bodies[i].begin(), bodies[i].end(),
                out.begin() + headers[i].offset);
  }
  return out;
}

Expected<uint64_t> npu::native::elfLength(ArrayRef<uint8_t> bytes) {
  if (bytes.size() < kEhdrSize || bytes[0] != 0x7f || bytes[1] != 'E' ||
      bytes[2] != 'L' || bytes[3] != 'F')
    return fail("not an ELF file");
  if (bytes[4] != llvm::ELF::ELFCLASS64 || bytes[5] != llvm::ELF::ELFDATA2LSB)
    return fail("not a 64 bit little endian ELF file");
  uint64_t shoff = get(bytes, 40, 8);
  uint64_t shentsize = get(bytes, 58, 2);
  uint64_t shnum = get(bytes, 60, 2);
  if (shentsize != kShdrSize)
    return fail(llvm::formatv("section header size {0}, not 64", shentsize));
  uint64_t end = shoff + shnum * kShdrSize;
  if (shoff > bytes.size() || end > bytes.size())
    return fail("the section header table lies outside the file");
  for (uint64_t i = 0; i < shnum; ++i) {
    uint64_t at = shoff + i * kShdrSize;
    uint32_t type = static_cast<uint32_t>(get(bytes, at + 4, 4));
    uint64_t offset = get(bytes, at + 24, 8);
    uint64_t size = get(bytes, at + 32, 8);
    if (!hasFileBytes(type, offset, size))
      continue;
    if (offset > bytes.size() || size > bytes.size() - offset)
      return fail(llvm::formatv("section {0} lies outside the file", i));
    end = std::max(end, offset + size);
  }
  return end;
}

Expected<ElfImage> npu::native::readElf(ArrayRef<uint8_t> bytes) {
  Expected<uint64_t> len = elfLength(bytes);
  if (!len)
    return len.takeError();
  if (get(bytes, 16, 2) != llvm::ELF::ET_REL)
    return fail("not a relocatable ELF file");
  uint64_t shoff = get(bytes, 40, 8);
  uint64_t shnum = get(bytes, 60, 2);
  uint64_t shstrndx = get(bytes, 62, 2);
  if (shnum < 3 || shstrndx != 1)
    return fail("the section name string table is not section 1");

  auto bodyOf = [&](uint64_t i) -> ArrayRef<uint8_t> {
    uint64_t at = shoff + i * kShdrSize;
    uint32_t type = static_cast<uint32_t>(get(bytes, at + 4, 4));
    uint64_t offset = get(bytes, at + 24, 8);
    uint64_t size = get(bytes, at + 32, 8);
    if (!hasFileBytes(type, offset, size))
      return {};
    return bytes.slice(offset, size);
  };
  ArrayRef<uint8_t> shstr = bodyOf(1);

  ElfImage image;
  image.sections.resize(shnum);
  uint32_t symstrIndex = 0;
  for (uint64_t i = 0; i < shnum; ++i) {
    uint64_t at = shoff + i * kShdrSize;
    ElfSection &s = image.sections[i];
    s.name = cString(shstr, get(bytes, at, 4));
    s.type = static_cast<uint32_t>(get(bytes, at + 4, 4));
    s.flags = get(bytes, at + 8, 8);
    s.addr = get(bytes, at + 16, 8);
    uint64_t size = get(bytes, at + 32, 8);
    s.link = static_cast<uint32_t>(get(bytes, at + 40, 4));
    s.info = static_cast<uint32_t>(get(bytes, at + 44, 4));
    s.addralign = get(bytes, at + 48, 8);
    s.entsize = get(bytes, at + 56, 8);
    ArrayRef<uint8_t> body = bodyOf(i);
    uint64_t offset = get(bytes, at + 24, 8);
    if (i > 0 && size != 0 &&
        (s.type == llvm::ELF::SHT_NOBITS || offset == 0)) {
      s.logical = true;
      s.logicalSize = size;
    } else if (s.type == llvm::ELF::SHT_SYMTAB) {
      if (body.size() % kSymSize != 0 || body.empty())
        return fail(llvm::formatv("symbol table {0} is not a whole number of "
                                  "entries",
                                  i));
      if (symstrIndex == 0)
        symstrIndex = s.link;
      else if (symstrIndex != s.link)
        return fail("the symbol tables use different string tables");
    } else if (s.type == llvm::ELF::SHT_RELA) {
      if (body.size() % kRelaSize != 0)
        return fail(llvm::formatv("relocation section {0} is not a whole "
                                  "number of entries",
                                  i));
      for (uint64_t k = 0; k < body.size(); k += kRelaSize) {
        ElfRela r;
        r.offset = get(body, k, 8);
        uint64_t info = get(body, k + 8, 8);
        r.symbol = static_cast<uint32_t>(info >> 32);
        r.type = static_cast<uint32_t>(info);
        r.addend = static_cast<int64_t>(get(body, k + 16, 8));
        s.relocations.push_back(r);
      }
    } else if (i > 2) {
      s.data.assign(body.begin(), body.end());
    }
  }
  if (image.sections[0].type != llvm::ELF::SHT_NULL ||
      image.sections[1].type != llvm::ELF::SHT_STRTAB ||
      image.sections[2].type != llvm::ELF::SHT_STRTAB)
    return fail("sections 0 to 2 are not the null section and two string "
                "tables");
  if (symstrIndex != 0 && symstrIndex != 2)
    return fail("the symbol string table is not section 2");

  ArrayRef<uint8_t> symstr = bodyOf(2);
  for (uint64_t i = 0; i < shnum; ++i) {
    ElfSection &s = image.sections[i];
    if (s.type != llvm::ELF::SHT_SYMTAB)
      continue;
    ArrayRef<uint8_t> body = bodyOf(i);
    for (uint64_t k = kSymSize; k < body.size(); k += kSymSize) {
      ElfSymbol sym;
      sym.name = cString(symstr, get(body, k, 4));
      sym.info = static_cast<uint8_t>(get(body, k + 4, 1));
      sym.other = static_cast<uint8_t>(get(body, k + 5, 1));
      sym.shndx = static_cast<uint16_t>(get(body, k + 6, 2));
      sym.value = get(body, k + 8, 8);
      sym.size = get(body, k + 16, 8);
      s.symbols.push_back(sym);
    }
  }
  return image;
}

Expected<RoundTrip> npu::native::roundTrip(ArrayRef<uint8_t> blob) {
  Expected<uint64_t> len = elfLength(blob);
  if (!len)
    return len.takeError();
  Expected<ElfImage> image = readElf(blob.take_front(*len));
  if (!image)
    return image.takeError();
  Expected<std::vector<uint8_t>> bytes = writeElf(*image);
  if (!bytes)
    return bytes.takeError();
  RoundTrip out;
  out.elfBytes = *len;
  out.trailingBytes = blob.size() - *len;
  out.rewritten = std::move(*bytes);
  ArrayRef<uint8_t> tail = blob.drop_front(*len);
  out.rewritten.insert(out.rewritten.end(), tail.begin(), tail.end());
  size_t common = std::min(out.rewritten.size(), blob.size());
  for (size_t i = 0; i < common; ++i)
    if (out.rewritten[i] != blob[i]) {
      out.firstDifference = static_cast<int64_t>(i);
      break;
    }
  if (out.firstDifference < 0 && out.rewritten.size() != blob.size())
    out.firstDifference = static_cast<int64_t>(common);
  return out;
}
