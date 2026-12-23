//===- ElfInventory.h - An inventory of an NPU blob's ELF sections -*- C++ -*-//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// What npu-objdump prints (spec Section 10, ADR 0020): the sections of a
// blob grouped by kind, task sections per tile, barriers, CMX and DDR
// buffer sizes, the metadata section, the ELF notes and the compatibility
// string. Only the public ELF structure (headers, section headers, section
// names, notes) and two text sections are read. Descriptor contents are not
// decoded; task and barrier counts are section sizes divided by a stride
// measured on reference blobs, and are reported as inferred.
//
// The input is untrusted. Every offset and size is bounds checked, and a
// malformed file gives an llvm::Error naming the reason, never a crash or
// a read outside the buffer.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_OBJDUMP_ELFINVENTORY_H
#define NPU_OBJDUMP_ELFINVENTORY_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace npu::objdump {

/// The task section families, named after the section name prefixes
/// `task.dpu.invariant.T.N`, `task.dpu.variant.T.N`, `task.dma.T.N`,
/// `task.shave.invocation.T.N` and `task.shave.range.T.N`.
enum class TaskKind : unsigned {
  DpuInvariant,
  DpuVariant,
  Dma,
  ShaveInvocation,
  ShaveRange,
};
constexpr unsigned kNumTaskKinds = 5;

/// "dpu_invariant", "dpu_variant", "dma", "shave_invocation", "shave_range".
llvm::StringRef taskKindName(TaskKind kind);

/// The byte stride of one descriptor in a section of this family, measured
/// on the NPU 5010 reference blobs (compiler 8.5, ELF 2.0.0), where every
/// such section's size was a whole multiple of it. ADR 0020 has the data.
uint64_t taskStride(TaskKind kind);

/// The stride of one entry of `program.managedBarrier`, measured the same
/// way.
constexpr uint64_t kBarrierStride = 24;

struct SectionRecord {
  unsigned index = 0;
  std::string name;
  uint32_t type = 0;
  uint64_t flags = 0;
  uint64_t offset = 0;
  uint64_t size = 0;
  std::string kind;
  /// False for an allocation that has a size but no bytes in the file: type
  /// NULL or NOBITS, or offset 0 (the NPU compiler's vendor CMX sections,
  /// D-0073).
  bool inFile = false;
};

struct KindTotal {
  unsigned sections = 0;
  uint64_t fileBytes = 0;
  uint64_t allocBytes = 0;
};

/// Sections of one task family: how many, their bytes, and the inferred
/// descriptor count when the strides apply and the size divides evenly.
struct TaskCount {
  unsigned sections = 0;
  uint64_t bytes = 0;
  std::optional<uint64_t> tasks;
};

struct TileTasks {
  std::array<TaskCount, kNumTaskKinds> kinds;
};

struct NamedSize {
  std::string name;
  uint64_t size = 0;
};

struct ElfNote {
  std::string section;
  std::string name;
  uint32_t type = 0;
  /// The descriptor bytes as lower case hex, undecoded.
  std::string descHex;
};

struct Inventory {
  uint64_t fileBytes = 0;
  uint16_t elfType = 0;
  uint16_t machine = 0;
  uint32_t version = 0;
  uint32_t flags = 0;
  std::vector<SectionRecord> sections;
  std::map<std::string, KindTotal> byKind;
  /// Keyed by the first number in the task section name. For the DPU and
  /// SHAVE families that is the tile; for DMA it is whatever the compiler
  /// numbers first, reported as written (ADR 0020).
  std::map<unsigned, TileTasks> tiles;
  std::array<TaskCount, kNumTaskKinds> taskTotals;
  TaskCount barriers;
  std::vector<NamedSize> cmx;
  std::optional<uint64_t> cmxMetadata;
  std::vector<NamedSize> ddr;
  std::vector<NamedSize> constants;
  std::vector<NamedSize> io;
  std::optional<NamedSize> metadata;
  std::optional<std::string> compatibility;
  std::vector<std::pair<std::string, std::string>> compatibilityFields;
  std::vector<ElfNote> notes;
  /// Whether task and barrier counts were inferred: only when the
  /// compatibility string names the platform the strides were measured on.
  bool stridesApplied = false;
  std::vector<std::string> warnings;
};

/// Builds the inventory of `bytes`, or fails with the reason the file is not
/// a readable blob. The buffer must stay alive only for the call.
llvm::Expected<Inventory> buildInventory(llvm::StringRef bytes);

/// The inventory as the `inventory` member of npu-objdump's JSON.
llvm::json::Value toJSON(const Inventory &inv);

/// The text report. `listSections` adds one line per section.
void printInventory(llvm::raw_ostream &os, const Inventory &inv,
                    bool listSections);

} // namespace npu::objdump

#endif // NPU_OBJDUMP_ELFINVENTORY_H
