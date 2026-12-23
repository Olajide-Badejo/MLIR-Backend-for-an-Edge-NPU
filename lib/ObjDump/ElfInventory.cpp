//===- ElfInventory.cpp - An inventory of an NPU blob's ELF sections ------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The parser is llvm::object's ELFFile (ADR 0020). It bounds checks the
// section header table, the section name string table and note iteration.
// What it does not check is left to this file: the identification bytes
// (ELFFile::create looks only at the size) and the extent of each section
// whose bytes are read or reported as being in the file.
//
//===----------------------------------------------------------------------===//

#include "NPU/ObjDump/ElfInventory.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ELF.h"
#include "llvm/Object/ELFTypes.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"

using namespace npu::objdump;
using llvm::Error;
using llvm::Expected;
using llvm::StringRef;
using llvm::Twine;

namespace json = llvm::json;
using ELFT = llvm::object::ELF64LE;
using Shdr = ELFT::Shdr;

namespace {

Error fail(const Twine &msg) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), msg);
}

/// A name read from the file, made safe to print and to put in JSON: bytes
/// outside printable ASCII become \xNN. A hostile file can name a section
/// with any bytes, and llvm::json asserts on invalid UTF-8 (D-0077).
std::string printable(StringRef raw) {
  std::string out;
  out.reserve(raw.size());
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

/// Name prefixes to kinds, in match order: the more specific prefixes come
/// first (program.managedBarrier and program.metadata.cmx before program.).
struct KindRule {
  StringRef prefix;
  StringRef kind;
};
constexpr KindRule kKindRules[] = {
    {"task.dpu.invariant.", "task.dpu.invariant"},
    {"task.dpu.variant.", "task.dpu.variant"},
    {"task.dma.", "task.dma"},
    {"task.shave.invocation.", "task.shave.invocation"},
    {"task.shave.range.", "task.shave.range"},
    {"program.managedBarrier", "barriers"},
    {"program.metadata.cmx", "cmx.metadata"},
    {"program.", "program"},
    {"buffer.CMX_NN.", "buffer.cmx"},
    {"buffer.DDR.", "buffer.ddr"},
    {"buffer.Constant.", "buffer.constant"},
    {"io.", "io"},
    {"shave.", "shave.kernel"},
    {"MetadataSection", "metadata"},
    {"meta.", "metadata"},
    {"note.", "note"},
    {".profiling", "profiling"},
    {"perf.", "profiling"},
    {"compatibility_string", "info"},
    {"info.", "info"},
};

std::string classify(StringRef name, uint32_t type) {
  for (const KindRule &rule : kKindRules)
    if (name.starts_with(rule.prefix))
      return rule.kind.str();
  switch (type) {
  case llvm::ELF::SHT_NULL:
    return "null";
  case llvm::ELF::SHT_RELA:
  case llvm::ELF::SHT_REL:
    return "relocation";
  case llvm::ELF::SHT_SYMTAB:
    return "symbol.table";
  case llvm::ELF::SHT_STRTAB:
    return "string.table";
  default:
    return "other";
  }
}

constexpr StringRef kTaskPrefixes[kNumTaskKinds] = {
    "task.dpu.invariant.", "task.dpu.variant.", "task.dma.",
    "task.shave.invocation.", "task.shave.range."};

/// The T of `<prefix>T.N`, when the rest of the name is two decimal numbers.
std::optional<unsigned> taskTile(StringRef rest) {
  auto [first, second] = rest.split('.');
  unsigned tile = 0, list = 0;
  if (first.empty() || second.empty() || first.getAsInteger(10, tile) ||
      second.getAsInteger(10, list))
    return std::nullopt;
  return tile;
}

/// The platform the strides were measured on, as the compatibility string
/// names it.
constexpr StringRef kStridePlatform = "5010";

std::optional<uint64_t> divide(uint64_t bytes, uint64_t stride) {
  if (bytes % stride != 0)
    return std::nullopt;
  return bytes / stride;
}

json::Value countJSON(const TaskCount &c) {
  json::Object o{{"sections", c.sections}, {"bytes", c.bytes}};
  o["tasks"] = c.tasks ? json::Value(*c.tasks) : json::Value(nullptr);
  return o;
}

json::Array namedSizesJSON(const std::vector<NamedSize> &v) {
  json::Array a;
  for (const NamedSize &n : v)
    a.push_back(json::Object{{"name", n.name}, {"size", n.size}});
  return a;
}

uint64_t total(const std::vector<NamedSize> &v) {
  uint64_t sum = 0;
  for (const NamedSize &n : v)
    sum += n.size;
  return sum;
}

std::string formatCount(const TaskCount &c) {
  if (c.sections == 0)
    return "-";
  std::string tasks = c.tasks ? std::to_string(*c.tasks) : "?";
  return llvm::formatv("{0} ({1} B)", tasks, c.bytes).str();
}

} // namespace

StringRef npu::objdump::taskKindName(TaskKind kind) {
  switch (kind) {
  case TaskKind::DpuInvariant:
    return "dpu_invariant";
  case TaskKind::DpuVariant:
    return "dpu_variant";
  case TaskKind::Dma:
    return "dma";
  case TaskKind::ShaveInvocation:
    return "shave_invocation";
  case TaskKind::ShaveRange:
    return "shave_range";
  }
  llvm_unreachable("unknown task kind");
}

uint64_t npu::objdump::taskStride(TaskKind kind) {
  switch (kind) {
  case TaskKind::DpuInvariant:
    return 352;
  case TaskKind::DpuVariant:
    return 224;
  case TaskKind::Dma:
    return 224;
  case TaskKind::ShaveInvocation:
    return 96;
  case TaskKind::ShaveRange:
    return 40;
  }
  llvm_unreachable("unknown task kind");
}

Expected<Inventory> npu::objdump::buildInventory(StringRef bytes) {
  // ELFFile::create checks only that a header fits, so the identification
  // bytes are checked here, before any field is read as ELF64 little endian.
  if (bytes.size() < sizeof(ELFT::Ehdr))
    return fail("truncated: " + Twine(bytes.size()) +
                " bytes is smaller than an ELF64 header (" +
                Twine(sizeof(ELFT::Ehdr)) + " bytes)");
  if (!bytes.starts_with(StringRef("\x7f"
                                   "ELF",
                                   4)))
    return fail("not an ELF file: bad magic");
  if (static_cast<uint8_t>(bytes[llvm::ELF::EI_CLASS]) != llvm::ELF::ELFCLASS64)
    return fail("not an ELF64 file: EI_CLASS is " +
                Twine(static_cast<unsigned>(
                    static_cast<uint8_t>(bytes[llvm::ELF::EI_CLASS]))));
  if (static_cast<uint8_t>(bytes[llvm::ELF::EI_DATA]) != llvm::ELF::ELFDATA2LSB)
    return fail("not a little endian ELF file: EI_DATA is " +
                Twine(static_cast<unsigned>(
                    static_cast<uint8_t>(bytes[llvm::ELF::EI_DATA]))));

  Expected<llvm::object::ELFFile<ELFT>> fileOrErr =
      llvm::object::ELFFile<ELFT>::create(bytes);
  if (!fileOrErr)
    return fail("invalid ELF: " + llvm::toString(fileOrErr.takeError()));
  const llvm::object::ELFFile<ELFT> &file = *fileOrErr;
  const ELFT::Ehdr &header = file.getHeader();

  Expected<ELFT::ShdrRange> sectionsOrErr = file.sections();
  if (!sectionsOrErr)
    return fail("invalid section header table: " +
                llvm::toString(sectionsOrErr.takeError()));
  ELFT::ShdrRange sections = *sectionsOrErr;
  if (sections.empty())
    return fail("no section header table");

  // The section name string table, fetched once. A warning from LLVM (for
  // example an out of range e_shstrndx that it can tolerate) is an error
  // here: a blob whose names cannot be trusted has no inventory.
  Expected<StringRef> shstrtabOrErr = file.getSectionStringTable(
      sections, [](const Twine &msg) { return fail(msg); });
  if (!shstrtabOrErr)
    return fail("invalid section name table: " +
                llvm::toString(shstrtabOrErr.takeError()));
  StringRef shstrtab = *shstrtabOrErr;

  Inventory inv;
  inv.fileBytes = bytes.size();
  inv.elfType = header.e_type;
  inv.machine = header.e_machine;
  inv.version = header.e_version;
  inv.flags = header.e_flags;

  const uint8_t *base = bytes.bytes_begin();
  auto contents = [&](const SectionRecord &rec) -> StringRef {
    return StringRef(reinterpret_cast<const char *>(base) + rec.offset,
                     rec.size);
  };

  unsigned index = 0;
  for (const Shdr &sh : sections) {
    SectionRecord rec;
    rec.index = index++;
    Expected<StringRef> nameOrErr = file.getSectionName(sh, shstrtab);
    if (!nameOrErr)
      return fail("section " + Twine(rec.index) +
                  ": invalid name: " + llvm::toString(nameOrErr.takeError()));
    rec.name = printable(*nameOrErr);
    rec.type = sh.sh_type;
    rec.flags = sh.sh_flags;
    rec.offset = sh.sh_offset;
    rec.size = sh.sh_size;
    rec.kind = classify(rec.name, rec.type);
    // D-0073: the NPU compiler writes on-chip allocations as vendor section
    // types with a size, offset 0 and no bytes in the file. A section at
    // offset 0, or of type NULL or NOBITS, is therefore an allocation; every
    // other section must lie inside the file.
    rec.inFile = rec.type != llvm::ELF::SHT_NULL &&
                 rec.type != llvm::ELF::SHT_NOBITS && rec.offset != 0;
    if (rec.inFile &&
        (rec.offset > bytes.size() || rec.size > bytes.size() - rec.offset))
      return fail(llvm::formatv("section {0} '{1}' lies outside the file: "
                                "offset {2}, size {3}, file {4} bytes",
                                rec.index, rec.name, rec.offset, rec.size,
                                bytes.size())
                      .str());

    KindTotal &kt = inv.byKind[rec.kind];
    ++kt.sections;
    (rec.inFile ? kt.fileBytes : kt.allocBytes) += rec.size;

    StringRef name = rec.name;
    for (unsigned k = 0; k < kNumTaskKinds; ++k) {
      if (!name.starts_with(kTaskPrefixes[k]))
        continue;
      TaskCount &totalCount = inv.taskTotals[k];
      ++totalCount.sections;
      totalCount.bytes += rec.size;
      if (std::optional<unsigned> tile =
              taskTile(name.drop_front(kTaskPrefixes[k].size()))) {
        TaskCount &c = inv.tiles[*tile].kinds[k];
        ++c.sections;
        c.bytes += rec.size;
      } else {
        inv.warnings.push_back("task section '" + rec.name +
                               "' is not named <prefix>T.N; counted in the "
                               "totals only");
      }
      break;
    }

    if (rec.kind == "barriers") {
      ++inv.barriers.sections;
      inv.barriers.bytes += rec.size;
    } else if (rec.kind == "cmx.metadata") {
      inv.cmxMetadata = inv.cmxMetadata.value_or(0) + rec.size;
    } else if (rec.kind == "buffer.cmx") {
      inv.cmx.push_back({rec.name, rec.size});
    } else if (rec.kind == "buffer.ddr") {
      inv.ddr.push_back({rec.name, rec.size});
    } else if (rec.kind == "buffer.constant") {
      inv.constants.push_back({rec.name, rec.size});
    } else if (rec.kind == "io") {
      inv.io.push_back({rec.name, rec.size});
    } else if (rec.name == "MetadataSection") {
      if (inv.metadata)
        inv.warnings.push_back("more than one MetadataSection; the first is "
                               "reported");
      else
        inv.metadata = NamedSize{rec.name, rec.size};
    } else if (rec.name == "compatibility_string") {
      if (inv.compatibility) {
        inv.warnings.push_back("more than one compatibility_string; the "
                               "first is reported");
      } else if (!rec.inFile) {
        inv.warnings.push_back("compatibility_string has no bytes in the "
                               "file");
      } else {
        StringRef text = contents(rec).rtrim('\0');
        bool printable =
            llvm::all_of(text, [](char c) { return c >= 0x20 && c < 0x7f; });
        if (!printable) {
          inv.warnings.push_back("compatibility_string is not printable "
                                 "ASCII; not reported");
        } else {
          inv.compatibility = text.str();
          llvm::SmallVector<StringRef> fields;
          text.split(fields, ';', -1, /*KeepEmpty=*/false);
          for (StringRef field : fields) {
            auto [key, value] = field.split('=');
            inv.compatibilityFields.emplace_back(key.str(), value.str());
          }
        }
      }
    }

    if (rec.type == llvm::ELF::SHT_NOTE && rec.inFile) {
      Error err = Error::success();
      for (const ELFT::Note &note : file.notes(sh, err)) {
        ElfNote n;
        n.section = rec.name;
        n.name = printable(note.getName());
        n.type = note.getType();
        n.descHex =
            llvm::toHex(note.getDesc(std::max<uint64_t>(sh.sh_addralign, 4)),
                        /*LowerCase=*/true);
        inv.notes.push_back(std::move(n));
      }
      if (err)
        return fail("section " + Twine(rec.index) + " '" + rec.name +
                    "': invalid note: " + llvm::toString(std::move(err)));
    }

    inv.sections.push_back(std::move(rec));
  }

  // The strides were measured on one platform. On any other the counts are
  // left unknown rather than computed with a stride that may not hold.
  StringRef platform;
  for (const auto &[key, value] : inv.compatibilityFields)
    if (key == "npu")
      platform = value;
  inv.stridesApplied = platform == kStridePlatform;
  bool anyCounted = inv.barriers.sections != 0 ||
                    llvm::any_of(inv.taskTotals, [](const TaskCount &c) {
                      return c.sections != 0;
                    });
  if (!inv.stridesApplied && anyCounted)
    inv.warnings.push_back(
        "the compatibility string does not name npu=" + kStridePlatform.str() +
        ", the platform the descriptor strides were measured on; task and "
        "barrier counts are not inferred");

  auto infer = [&](TaskCount &c, uint64_t stride, StringRef what) {
    if (!inv.stridesApplied || c.sections == 0)
      return;
    c.tasks = divide(c.bytes, stride);
    if (!c.tasks)
      inv.warnings.push_back(llvm::formatv("{0}: {1} bytes is not a multiple "
                                           "of the {2} byte stride; count "
                                           "not inferred",
                                           what, c.bytes, stride)
                                 .str());
  };
  for (unsigned k = 0; k < kNumTaskKinds; ++k) {
    TaskKind kind = static_cast<TaskKind>(k);
    infer(inv.taskTotals[k], taskStride(kind), taskKindName(kind));
    for (auto &[tile, tasks] : inv.tiles)
      infer(tasks.kinds[k], taskStride(kind),
            (taskKindName(kind) + " tile " + Twine(tile)).str());
  }
  infer(inv.barriers, kBarrierStride, "barriers");
  return inv;
}

json::Value npu::objdump::toJSON(const Inventory &inv) {
  json::Object elf{{"class", "ELF64"},
                   {"data", "little endian"},
                   {"type", inv.elfType},
                   {"machine", inv.machine},
                   {"version", inv.version},
                   {"flags", inv.flags},
                   {"section_count", inv.sections.size()}};

  json::Object kinds;
  for (const auto &[kind, t] : inv.byKind)
    kinds[kind] = json::Object{{"sections", t.sections},
                               {"file_bytes", t.fileBytes},
                               {"alloc_bytes", t.allocBytes}};

  json::Array tiles;
  for (const auto &[tile, tasks] : inv.tiles) {
    json::Object o{{"tile", tile}};
    for (unsigned k = 0; k < kNumTaskKinds; ++k)
      o[taskKindName(static_cast<TaskKind>(k))] = countJSON(tasks.kinds[k]);
    tiles.push_back(std::move(o));
  }
  json::Object totals;
  json::Object strides;
  for (unsigned k = 0; k < kNumTaskKinds; ++k) {
    TaskKind kind = static_cast<TaskKind>(k);
    totals[taskKindName(kind)] = countJSON(inv.taskTotals[k]);
    strides[taskKindName(kind)] = taskStride(kind);
  }
  strides["barrier"] = kBarrierStride;

  json::Object memory{
      {"cmx", namedSizesJSON(inv.cmx)},
      {"cmx_total", total(inv.cmx)},
      {"ddr", namedSizesJSON(inv.ddr)},
      {"ddr_total", total(inv.ddr)},
      {"constants", namedSizesJSON(inv.constants)},
      {"constants_total", total(inv.constants)},
      {"io", namedSizesJSON(inv.io)},
  };
  memory["cmx_metadata"] =
      inv.cmxMetadata ? json::Value(*inv.cmxMetadata) : json::Value(nullptr);

  json::Value metadata = nullptr;
  if (inv.metadata)
    metadata = json::Object{{"name", inv.metadata->name},
                            {"size", inv.metadata->size}};

  json::Value compat = nullptr;
  if (inv.compatibility) {
    json::Object fields;
    for (const auto &[key, value] : inv.compatibilityFields)
      fields[key] = value;
    compat = json::Object{{"string", *inv.compatibility},
                          {"fields", std::move(fields)}};
  }

  json::Array notes;
  for (const ElfNote &n : inv.notes)
    notes.push_back(json::Object{{"section", n.section},
                                 {"name", n.name},
                                 {"type", n.type},
                                 {"desc_hex", n.descHex}});

  json::Array sections;
  for (const SectionRecord &s : inv.sections)
    sections.push_back(json::Object{{"index", s.index},
                                    {"name", s.name},
                                    {"type", s.type},
                                    {"flags", s.flags},
                                    {"offset", s.offset},
                                    {"size", s.size},
                                    {"kind", s.kind},
                                    {"in_file", s.inFile}});

  json::Array warnings;
  for (const std::string &w : inv.warnings)
    warnings.push_back(w);

  return json::Object{
      {"elf", std::move(elf)},
      {"sections_by_kind", std::move(kinds)},
      {"tasks", json::Object{{"counts_inferred", inv.stridesApplied},
                             {"strides_bytes", std::move(strides)},
                             {"per_tile", std::move(tiles)},
                             {"totals", std::move(totals)}}},
      {"barriers", countJSON(inv.barriers)},
      {"memory", std::move(memory)},
      {"metadata", std::move(metadata)},
      {"compatibility", std::move(compat)},
      {"notes", std::move(notes)},
      {"sections", std::move(sections)},
      {"warnings", std::move(warnings)},
  };
}

void npu::objdump::printInventory(llvm::raw_ostream &os, const Inventory &inv,
                                  bool listSections) {
  os << llvm::formatv("ELF64 little endian, type {0}, machine {1}, version "
                      "{2}, flags {3:x}, {4} sections, {5} bytes\n",
                      inv.elfType, inv.machine, inv.version, inv.flags,
                      inv.sections.size(), inv.fileBytes);
  os << "compatibility: "
     << (inv.compatibility ? *inv.compatibility : std::string("(none)"))
     << "\n";
  if (inv.metadata)
    os << "metadata: " << inv.metadata->name << ", " << inv.metadata->size
       << " bytes\n";
  else
    os << "metadata: (none)\n";

  os << "\nsections by kind:\n";
  for (const auto &[kind, t] : inv.byKind)
    os << llvm::formatv("  {0,-22} {1,4} sections {2,10} B in file {3,10} B "
                        "allocated\n",
                        kind, t.sections, t.fileBytes, t.allocBytes);

  os << "\ntasks per tile ("
     << (inv.stridesApplied ? "counts inferred from section sizes"
                            : "counts not inferred")
     << "):\n";
  // Columns padded to a fixed width, then the row's trailing padding cut,
  // so the text has no trailing blanks for FileCheck or a diff to trip on.
  auto row = [&](StringRef label, auto cells) {
    std::string line = llvm::formatv("  {0,-6}", label).str();
    for (const std::string &cell : cells)
      line += llvm::formatv(" {0,-18}", cell).str();
    os << StringRef(line).rtrim() << "\n";
  };
  auto counts = [](const std::array<TaskCount, kNumTaskKinds> &kinds) {
    std::vector<std::string> cells;
    for (const TaskCount &c : kinds)
      cells.push_back(formatCount(c));
    return cells;
  };
  std::vector<std::string> names;
  for (unsigned k = 0; k < kNumTaskKinds; ++k)
    names.push_back(taskKindName(static_cast<TaskKind>(k)).str());
  row("tile", names);
  for (const auto &[tile, tasks] : inv.tiles)
    row(std::to_string(tile), counts(tasks.kinds));
  row("total", counts(inv.taskTotals));

  os << "\nbarriers: " << formatCount(inv.barriers) << "\n";

  os << "\nmemory:\n";
  auto list = [&](StringRef what, const std::vector<NamedSize> &v) {
    os << llvm::formatv("  {0,-10} {1,10} B", what, total(v));
    if (!v.empty()) {
      os << "  (";
      llvm::interleaveComma(
          v, os, [&](const NamedSize &n) { os << n.name << " " << n.size; });
      os << ")";
    }
    os << "\n";
  };
  list("CMX", inv.cmx);
  os << llvm::formatv("  {0,-10} {1,10} B\n", "CMX meta",
                      inv.cmxMetadata.value_or(0));
  list("DDR", inv.ddr);
  list("constants", inv.constants);
  list("io", inv.io);

  if (!inv.notes.empty()) {
    os << "\nnotes:\n";
    for (const ElfNote &n : inv.notes)
      os << llvm::formatv("  {0}: name '{1}' type {2:x} desc {3}\n", n.section,
                          n.name, n.type, n.descHex);
  }

  if (listSections) {
    os << "\nsections:\n";
    for (const SectionRecord &s : inv.sections)
      os << llvm::formatv("  {0,3} {1,-48} type {2:x8} flags {3:x8} offset "
                          "{4,8} size {5,8} {6}{7}\n",
                          s.index, s.name, s.type, s.flags, s.offset, s.size,
                          s.kind, s.inFile ? "" : " (allocation)");
  }

  for (const std::string &w : inv.warnings)
    os << "warning: " << w << "\n";
}
