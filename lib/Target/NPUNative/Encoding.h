//===- Encoding.h - Shared rules of the native emitters ---------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The platform constants, the field encoder and the serial structure and
// section helpers that N3's one-layer emitter (Emitter.cpp, ADR 0066) and
// N4's program writer (Program.cpp, ADR 0067) share. Moved here from
// Emitter.cpp unchanged in N4; every value keeps the citation it had there.
// Internal to lib/Target/NPUNative.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_LIB_TARGET_NPUNATIVE_ENCODING_H
#define NPU_LIB_TARGET_NPUNATIVE_ENCODING_H

#include "NPU/ObjDump/Decoder.h"
#include "NPU/Target/NPUNative/Elf.h"
#include "NPU/Target/NPUNative/Emitter.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

namespace npu::native::detail {

using npu::objdump::DescriptorKind;
using npu::objdump::FieldSpec;

// Platform constants and the rules they come from.
//===----------------------------------------------------------------------===//

/// CMX-01, CMX-02: the workspace symbol's value.
constexpr uint64_t kCmxWorkspace = 0x40200000;
/// CMX-04: the CMX the compiler may use per tile.
constexpr uint64_t kCmxUsable = 1571840;
/// CMX-05: the SHAVE stack frames and the task metadata start each tile.
constexpr uint64_t kStackFrames = 15360;
constexpr uint64_t kMetadataBytes = 82944;
constexpr uint64_t kCmxFirstFree = kStackFrames + kMetadataBytes;
/// CMX-06: profiling reserves the top 1536 bytes; nothing is placed there.
constexpr uint64_t kCmxTop = kCmxUsable - 512 - 1024;
/// CMX-03: the metadata symbol.
constexpr uint64_t kCmxMetadata = kCmxWorkspace + kStackFrames;
/// VC include/vpux/compiler/utils/hw_settings.hpp:13.
constexpr uint64_t kCmxAlignment = 64;
/// CMX-07: tile 0's select bit.
constexpr uint64_t kTile0Mask = uint64_t(1) << 21;

/// The pipeline options of the 5010 (VC src/dialect/VPU/transforms/passes/
/// setup_npu_constraint.cpp, as the reference plan prints them).
constexpr uint64_t kInvariantBytes = 352;
constexpr uint64_t kVariantBytes = 224;
constexpr uint64_t kDmaBytes = 224;
constexpr uint64_t kMaxInvariants = 64;
constexpr uint64_t kMaxVariants = 128;
/// Tile 0's DPU FIFO and the barrier FIFO (VC src/NPU50XX/dialect/VPU/impl/
/// wlm_register_config.cpp:12, 24; the pipeline's DpuFIFOAddrs[0] and
/// BarrierFIFOAddr).
constexpr uint32_t kDpuFifo = 0x2F000000;
constexpr uint32_t kBarrierFifo = 0x2F010000;
/// The barrier FIFO depth the 5010 uses (wlm_register_config.cpp:13-15)
/// and its barriers per tile (VC src/dialect/VPU/IR/attributes.cpp:55-56).
constexpr uint64_t kBarrierFifoDepth = 4;
constexpr uint64_t kBarriersPerTile = 16;

/// NE core/include/vpux_elf/types/vpu_extensions.hpp.
constexpr uint32_t kShtNetDesc = 0x8aaaaaaa;
constexpr uint32_t kShtCmxMetadata = 0x8aaaaaac;
constexpr uint32_t kShtCmxWorkspace = 0x8aaaaaad;
constexpr uint32_t kShtPerfMetrics = 0x8aaaaaae;
constexpr uint32_t kShtPlatformInfo = 0x8aaaaaaf;
constexpr uint32_t kShtCompilerHash = 0x8aaaaab0;
constexpr uint32_t kShtCompatibility = 0x8aaaaab2;
constexpr uint64_t kShfJit = 0x100000;
constexpr uint64_t kShfUserInput = 0x200000;
constexpr uint64_t kShfUserOutput = 0x400000;
constexpr uint64_t kShfProcDma = 0x20000000;
constexpr uint8_t kSttEntry = 10;
constexpr uint32_t kNtNpuMpiVersion = 0xA000;
constexpr uint32_t kNtGnuAbiTag = 1;

constexpr uint32_t kRVpu64 = 0;
constexpr uint32_t kRVpuLo21 = 11;
constexpr uint32_t kRVpuLo21Sum = 12;
constexpr uint32_t kRVpu16Lsb21Rshift5 = 14;
constexpr uint32_t kRVpuLo21Rshift4 = 15;
constexpr uint32_t kRVpu64BitOrB21B26Unset = 18;
constexpr uint32_t kRVpu16Lsb21Rshift5Lshift16 = 19;
constexpr uint32_t kRVpu16Lsb21Rshift5LshiftCustom = 20;

/// The compiler version the compatibility string names (VC include/vpux/
/// compiler/version.hpp:12): the ABI the blob follows, kept so that the
/// loader treats it as it treats Intel's. Who wrote the blob is in the
/// compiler hash section instead.
constexpr const char *kCompatibility =
    "compiler=8.5;npu=5010;t=1;elf=2.0.0;mi=11.13.0";
constexpr const char *kCompilerIdentity =
    "npu-mlir native emitter N3 (ADR 0066)";

// Rules cited by more than one value.
constexpr const char *kRuleInvInit =
    "VC "
    "src/conversion/rewriters/VPUIPDPU2NPUReg50XX/"
    "dpu_invariant_rewriter.cpp:38-45";
constexpr const char *kRuleInvOdu =
    "VC "
    "src/conversion/rewriters/VPUIPDPU2NPUReg50XX/"
    "dpu_invariant_rewriter.cpp:231-241";
constexpr const char *kRuleInvPpeClamp =
    "VC "
    "src/conversion/rewriters/VPUIPDPU2NPUReg50XX/"
    "dpu_invariant_rewriter.cpp:170-171";
constexpr const char *kRuleLower40 =
    "VC include/vpux/compiler/NPU40XX/dialect/VPUIPDPU/lower_to_registers.hpp";
constexpr const char *kRuleVarInit =
    "VC "
    "src/conversion/rewriters/VPUIPDPU2NPUReg50XX/"
    "dpu_variant_rewriter.cpp:44-52";
constexpr const char *kRuleDpuRelocs =
    "VC src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp (relocations); applied at "
    "compile time because CMX symbols have values (VC src/dialect/ELF/utils/"
    "reloc_manager.cpp; formulas VC include/vpux/compiler/dialect/ELF/utils/"
    "relocation_functions.hpp)";
constexpr const char *kRuleDma =
    "VC src/NPU50XX/dialect/NPUReg50XX/composers/dma_composer.cpp";
constexpr const char *kRuleDmaRelocs =
    "VC src/NPU50XX/dialect/NPUReg50XX/ops/dma.cpp:78-127";
constexpr const char *kRuleBarrierMask = "BAR-03, BAR-04, BAR-05";
constexpr const char *kRuleSchedZero =
    "start_after and clean_after have no meaning under WLM (VC src/dialect/"
    "VPUMI40XX/passes/unroll_fetch_task_ops.cpp:104); 0 throughout the "
    "reference plan";
constexpr const char *kRuleTaskLocation =
    "VC src/dialect/VPUMI40XX/passes/resolve_WLM_task_locations.cpp";
constexpr const char *kRuleMappedInference =
    "VC "
    "src/conversion/rewriters/VPUASM2NPUReg50XX/mapped_inference_rewriter.cpp";
constexpr const char *kRuleManagedMi =
    "VC src/conversion/rewriters/VPUASM2NPUReg50XX/"
    "managed_mapped_inference_rewriter.cpp";
constexpr const char *kRuleNnrt =
    "VC include/vpux/compiler/NPU40XX/dialect/NPUReg40XX/utils.hpp:66-93 "
    "(fillNNrtConfig); stacks VC src/dialect/VPUASM/utils.cpp:149-197";

/// The IDU workload of a variant is the input it reads, not the output it
/// writes (D-0113): the range of input rows and columns its output range
/// needs, clipped to the input, with the pads the clipping leaves; the
/// channels of a convolution are all its input channels.
constexpr const char *kRuleIduWorkload =
    "D-0113: the input range the output needs, clipped to the input (VC "
    "src/core/tiling.cpp:2293-2330, inputForOutputDim; VC src/dialect/VPU/"
    "transforms/passes/compute_nce_ops_input_workload.cpp:55-60 and 278-312; "
    "VC src/NPU50XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/"
    "expand_dpu_config_variant_idu.cpp:118-124; VC src/NPU40XX/dialect/"
    "VPUIPDPU/transforms/passes/expand_dpu_config/"
    "expand_dpu_config_variant_idu.cpp:16-22; VC include/vpux/compiler/"
    "NPU40XX/dialect/VPUIPDPU/lower_to_registers.hpp:799-809, z aligned to "
    "16)";
constexpr const char *kRuleIduPads =
    "D-0113: the pads the input range's clipping leaves (VC "
    "src/core/tiling.cpp:1193-1215, backInferPadsTile; VC src/dialect/VPU/"
    "utils/workload_split_utils.cpp:233-236)";

/// One spatial dimension of a window operation's input range.
struct InputRange {
  int64_t begin = 0, size = 0;
  int64_t padBefore = 0, padAfter = 0;
};

/// The input rows (or columns) [begin, begin + size) of an input of
/// `inSize` that the output rows [outBegin, outEnd) read with this kernel,
/// stride and pads, and the pads they use (kRuleIduWorkload,
/// kRuleIduPads).
inline InputRange inputForOutput(int64_t outBegin, int64_t outEnd,
                                 int64_t kernel, int64_t stride, int64_t inSize,
                                 int64_t padBefore, int64_t padAfter) {
  InputRange r;
  int64_t begin = outBegin * stride - padBefore;
  if (begin < 0) {
    r.padBefore = std::min<int64_t>(-begin, padBefore);
    begin = 0;
  }
  int64_t end = (outEnd - 1) * stride + kernel - padBefore;
  if (end > inSize) {
    r.padAfter = std::min<int64_t>(end - inSize, padAfter);
    end = inSize;
  }
  r.begin = begin;
  r.size = end - begin;
  return r;
}

inline uint64_t alignUp(uint64_t value, uint64_t align) {
  return align ? (value + align - 1) / align * align : value;
}

inline uint32_t floatBits(float value) {
  return llvm::bit_cast<uint32_t>(value);
}

inline float halfToFloat(uint16_t bits) {
  llvm::APFloat value(llvm::APFloat::IEEEhalf(), llvm::APInt(16, bits));
  bool losesInfo = false;
  value.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
                &losesInfo);
  return value.convertToFloat();
}

inline void put(std::vector<uint8_t> &out, uint64_t at, uint64_t value,
                unsigned bytes) {
  if (out.size() < at + bytes)
    out.resize(at + bytes, 0);
  for (unsigned i = 0; i < bytes; ++i)
    out[at + i] = static_cast<uint8_t>(value >> (8 * i));
}

inline uint64_t get(const std::vector<uint8_t> &in, uint64_t at,
                    unsigned bytes) {
  uint64_t value = 0;
  for (unsigned i = 0; i < bytes; ++i)
    value |= uint64_t(in[at + i]) << (8 * i);
  return value;
}

inline void putString(std::vector<uint8_t> &out, uint64_t at,
                      llvm::StringRef text, size_t capacity) {
  for (size_t i = 0; i < text.size() && i + 1 < capacity; ++i)
    out[at + i] = static_cast<uint8_t>(text[i]);
}

//===----------------------------------------------------------------------===//
// Descriptors.
//===----------------------------------------------------------------------===//

struct Desc {
  DescriptorKind kind;
  std::string where;
  std::vector<uint8_t> bytes;
};

/// The DMA reference a relocation names: a section symbol of `symtab`.
struct Rela {
  /// 0 for the main symbol table, 1 the inputs', 2 the outputs'.
  unsigned symtab;
  uint32_t symbol;
  uint64_t offset;
  int64_t addend;
};

class Encoder {
public:
  explicit Encoder(std::vector<TraceEntry> &trace) : trace(trace) {}

  Desc make(DescriptorKind kind, std::string where) {
    const auto &table = npu::objdump::descriptorTable(kind);
    return Desc{kind, std::move(where), std::vector<uint8_t>(table.bytes, 0)};
  }

  const FieldSpec *find(const Desc &d, llvm::StringRef reg,
                        llvm::StringRef field) {
    for (const FieldSpec &f : npu::objdump::descriptorTable(d.kind).fields)
      if (reg == f.reg && field == f.field)
        return &f;
    note(llvm::formatv("{0}: no field {1}.{2} in the tables", d.where, reg,
                       field)
             .str());
    return nullptr;
  }

  /// The first row of register `reg`: its offset and size.
  const FieldSpec *findReg(const Desc &d, llvm::StringRef reg) {
    for (const FieldSpec &f : npu::objdump::descriptorTable(d.kind).fields)
      if (reg == f.reg)
        return &f;
    note(llvm::formatv("{0}: no register {1} in the tables", d.where, reg)
             .str());
    return nullptr;
  }

  void set(Desc &d, llvm::StringRef reg, llvm::StringRef field, uint64_t value,
           llvm::StringRef rule) {
    const FieldSpec *f = find(d, reg, field);
    if (!f)
      return;
    if (f->width < 64 && (value >> f->width) != 0) {
      note(llvm::formatv("{0}: {1} does not fit {2}.{3} ({4} bits)", d.where,
                         value, reg, field, f->width)
               .str());
      return;
    }
    const uint64_t first = uint64_t(f->regOffset) * 8 + f->bit;
    for (uint32_t i = 0; i < f->width; ++i) {
      const uint64_t bit = first + i;
      uint8_t &byte = d.bytes[bit / 8];
      const uint8_t mask = static_cast<uint8_t>(1u << (bit % 8));
      byte = ((value >> i) & 1) ? (byte | mask) : (byte & ~mask);
    }
    trace.push_back(
        {d.where + " " + reg.str() + "." + field.str(), value, rule.str()});
  }

  void set(Desc &d, llvm::StringRef reg, uint64_t value, llvm::StringRef rule) {
    set(d, reg, reg, value, rule);
  }

  void setFloat(Desc &d, llvm::StringRef reg, llvm::StringRef field,
                float value, llvm::StringRef rule) {
    set(d, reg, field, floatBits(value), rule);
  }

  /// Applies a relocation whose symbol has a value, as the compiler does
  /// before writing the ELF (the formulas of relocation_functions.hpp).
  void apply(Desc &d, llvm::StringRef reg, uint32_t type, uint64_t symbol,
             int64_t addend, llvm::StringRef rule) {
    const FieldSpec *f = findReg(d, reg);
    if (!f)
      return;
    const uint64_t at = f->regOffset;
    const uint32_t sa = static_cast<uint32_t>(symbol + addend);
    const uint32_t lo21 = 0x001FFFFF;
    const uint64_t b21b26 = 0x07E00000;
    switch (type) {
    case kRVpu64BitOrB21B26Unset: {
      uint64_t v = get(d.bytes, at, 8);
      v |= uint64_t(sa) & ~b21b26;
      put(d.bytes, at, v, 8);
      break;
    }
    case kRVpuLo21: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v = (v & ~lo21) | (sa & lo21);
      put(d.bytes, at, v, 4);
      break;
    }
    case kRVpuLo21Rshift4: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v = (v & ~lo21) | ((sa & lo21) >> 4);
      put(d.bytes, at, v, 4);
      break;
    }
    case kRVpuLo21Sum: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v += sa & lo21;
      put(d.bytes, at, v, 4);
      break;
    }
    case kRVpu16Lsb21Rshift5Lshift16: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v = (v & 0x0000FFFFu) | (((sa & lo21) >> 5) << 16);
      put(d.bytes, at, v, 4);
      break;
    }
    case kRVpu16Lsb21Rshift5: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v = (v & 0xFFFF0000u) | ((sa & lo21) >> 5);
      put(d.bytes, at, v, 4);
      break;
    }
    case kRVpu16Lsb21Rshift5LshiftCustom: {
      uint32_t v = static_cast<uint32_t>(get(d.bytes, at, 4));
      v &= ~0xFFFE4000u;
      const uint32_t src = (sa & lo21) >> 5;
      v |= ((src & ~1u) << 16) | ((src & 1u) << 14);
      put(d.bytes, at, v, 4);
      break;
    }
    default:
      note(llvm::formatv("{0}: relocation type {1} is not applied here",
                         d.where, type)
               .str());
      return;
    }
    trace.push_back({d.where + " " + reg.str() + " (relocation " +
                         std::string(npu::objdump::relocationTypeName(type)) +
                         ")",
                     get(d.bytes, at, f->regSize), rule.str()});
  }

  uint32_t regOffset(const Desc &d, llvm::StringRef reg) {
    const FieldSpec *f = findReg(d, reg);
    return f ? f->regOffset : 0;
  }

  void note(std::string message) {
    if (problem.empty())
      problem = std::move(message);
  }

  std::string problem;

private:
  std::vector<TraceEntry> &trace;
};

inline uint64_t maskOf(const std::vector<unsigned> &barriers) {
  uint64_t mask = 0;
  for (unsigned b : barriers)
    mask |= uint64_t(1) << b;
  return mask;
}

//===----------------------------------------------------------------------===//
// Serial structures (NE loader/include/vpux_headers/serial_struct_base.hpp).
//===----------------------------------------------------------------------===//

struct SerialElement {
  uint64_t size;
  std::vector<std::vector<uint8_t>> items;
};

inline std::vector<uint8_t>
serialize(const std::vector<SerialElement> &elements) {
  std::vector<uint8_t> out;
  uint64_t total = 0;
  for (const SerialElement &e : elements)
    total += alignUp(32 + e.size * e.items.size(), 8);
  out.assign(total, 0);
  uint64_t cursor = 0;
  int64_t previous = -1;
  for (const SerialElement &e : elements) {
    cursor = alignUp(cursor, 8);
    const uint64_t desc = cursor;
    if (previous >= 0)
      put(out, uint64_t(previous) + 8, desc, 8);
    cursor += 32;
    if (!e.items.empty()) {
      put(out, desc + 16, e.items.size(), 8);
      put(out, desc + 24, e.size, 8);
      put(out, desc, cursor, 8);
      for (const auto &item : e.items) {
        std::copy(item.begin(), item.end(), out.begin() + cursor);
        cursor += e.size;
      }
    }
    previous = static_cast<int64_t>(desc);
  }
  return out;
}

inline ElfSection progbits(std::string name, uint64_t flags,
                           std::vector<uint8_t> data, uint64_t align = 64) {
  ElfSection s;
  s.name = std::move(name);
  s.type = llvm::ELF::SHT_PROGBITS;
  s.flags = flags;
  s.addralign = align;
  s.entsize = 1;
  s.data = std::move(data);
  return s;
}

inline ElfSection logical(std::string name, uint32_t type, uint64_t flags,
                          uint64_t size, uint64_t align) {
  ElfSection s;
  s.name = std::move(name);
  s.type = type;
  s.flags = flags;
  s.addralign = align;
  s.logical = true;
  s.logicalSize = size;
  return s;
}

inline std::vector<uint8_t> note(llvm::StringRef name, uint32_t type,
                                 std::array<uint32_t, 4> desc) {
  std::vector<uint8_t> out(32, 0);
  put(out, 0, 4, 4);
  put(out, 4, 16, 4);
  put(out, 8, type, 4);
  putString(out, 12, name, 5);
  for (int i = 0; i < 4; ++i)
    put(out, 16 + 4 * i, desc[i], 4);
  return out;
}

} // namespace npu::native::detail

#endif // NPU_LIB_TARGET_NPUNATIVE_ENCODING_H
