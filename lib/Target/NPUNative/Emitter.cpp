//===- Emitter.cpp - The native emitter of N3 -------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The encoder behind npu-translate --ovir-to-native (N3, ADR 0066). The
// header says what it writes; this file says how, one rule at a time.
//
// Citations name Intel's public sources at the pinned revisions, the way
// docs/HARDWARE_NOTES.md does: "VC" is src/vpux_compiler of npu_compiler
// 2504676, "NE" is npu_compiler_elf 5f0cf38 (thirdparty/elf). "Reference
// plan" names a choice read from the self-built compiler's own output for
// the chosen layer on one tile (experiments/n3/reference-compile.json, the
// IR printed before convert-VPUASM-to-NPUReg50XX): a plan, never a byte.
//
// Descriptor fields are written by (register, field) name through the
// tables npu-objdump decodes with (lib/ObjDump/NPU5010Registers.inc, ADR
// 0064), so that the encoder and the decoder cannot disagree on a field's
// place. A value that does not fit its field is an error, never truncated.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/Emitter.h"
#include "NPU/ObjDump/Decoder.h"
#include "NPU/Target/NPUNative/Elf.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>

using namespace npu::native;
using npu::objdump::DescriptorKind;
using npu::objdump::FieldSpec;

namespace {

//===----------------------------------------------------------------------===//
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

uint64_t alignUp(uint64_t value, uint64_t align) {
  return align ? (value + align - 1) / align * align : value;
}

uint32_t floatBits(float value) { return llvm::bit_cast<uint32_t>(value); }

float halfToFloat(uint16_t bits) {
  llvm::APFloat value(llvm::APFloat::IEEEhalf(), llvm::APInt(16, bits));
  bool losesInfo = false;
  value.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
                &losesInfo);
  return value.convertToFloat();
}

void put(std::vector<uint8_t> &out, uint64_t at, uint64_t value,
         unsigned bytes) {
  if (out.size() < at + bytes)
    out.resize(at + bytes, 0);
  for (unsigned i = 0; i < bytes; ++i)
    out[at + i] = static_cast<uint8_t>(value >> (8 * i));
}

uint64_t get(const std::vector<uint8_t> &in, uint64_t at, unsigned bytes) {
  uint64_t value = 0;
  for (unsigned i = 0; i < bytes; ++i)
    value |= uint64_t(in[at + i]) << (8 * i);
  return value;
}

void putString(std::vector<uint8_t> &out, uint64_t at, llvm::StringRef text,
               size_t capacity) {
  for (size_t i = 0; i < text.size() && i + 1 < capacity; ++i)
    out[at + i] = static_cast<uint8_t>(text[i]);
}

//===----------------------------------------------------------------------===//
// The plan.
//===----------------------------------------------------------------------===//

struct Plan {
  int64_t C, H, W, K, OH, OW;
  uint64_t inBytes, outBytes;
  /// The NCE permute's view of the NCHW input (VC src/dialect/IE/
  /// transforms/passes/adjust_input_shape.cpp:1252-1282): x = H*W/16,
  /// y = C, z = 16.
  int64_t permX, permY, permZ;
  /// CMX offsets inside the tile.
  uint64_t inOff, permOff, tableOff, weightsOff, outOff, cmxEnd;
  uint64_t tableBytes, weightsBytes, stepBytes;
  /// The constant section: the enqueue payload, the barrier
  /// configuration, the fused weight table and weights.
  uint64_t enqConst = 0, barConst = 64, wtConst = 320, constBytes = 0;
  bool superdense = false;
  /// Task slots in the metadata range (resolve_WLM_task_locations.cpp):
  /// a group of the first half holds its tasks at its end.
  uint64_t invSlot0, varSlot0;
};

Plan makePlan(const ConvLayer &l) {
  Plan p{};
  p.C = l.inC;
  p.H = l.inH;
  p.W = l.inW;
  p.K = l.outC;
  p.OH = l.outH();
  p.OW = l.outW();
  p.inBytes = uint64_t(p.C * p.H * p.W) * 2;
  p.outBytes = uint64_t(p.K * p.OH * p.OW) * 2;
  p.permX = p.H * p.W / 16;
  p.permY = p.C;
  p.permZ = 16;
  p.inOff = kCmxFirstFree;
  p.permOff = alignUp(p.inOff + p.inBytes, kCmxAlignment);
  p.tableOff = alignUp(p.permOff + p.inBytes, kCmxAlignment);
  p.tableBytes = uint64_t(p.K) * 16;
  p.stepBytes = uint64_t(p.C * l.kernelH * l.kernelW) * 2;
  p.weightsBytes = uint64_t(p.K) * p.stepBytes;
  p.weightsOff = p.tableOff + p.tableBytes;
  uint64_t afterWeights = alignUp(p.weightsOff + p.weightsBytes, kCmxAlignment);
  // The input is dead once the permute has run, and the convolution runs
  // after it (barrier 2), so its output may reuse the input's range.
  if (p.outBytes <= p.inBytes) {
    p.outOff = p.inOff;
    p.cmxEnd = p.weightsOff + p.weightsBytes;
  } else {
    p.outOff = afterWeights;
    p.cmxEnd = p.outOff + p.outBytes;
  }
  p.constBytes = p.wtConst + p.tableBytes + p.weightsBytes;
  // VC src/dialect/VPU/utils/nce_sparsity.cpp:443-451: an NCHW output
  // whose innermost dimension is not a multiple of 16 needs super-dense.
  p.superdense = p.OW % 16 != 0;
  const uint64_t invGroup = kMaxInvariants / 2;
  const uint64_t varGroup = kMaxVariants / 2;
  p.invSlot0 = invGroup - 2;
  p.varSlot0 = varGroup - 2;
  return p;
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

//===----------------------------------------------------------------------===//
// The task graph: barriers and DMAs.
//===----------------------------------------------------------------------===//

/// The five barriers of the program (reference plan): 0 the descriptors
/// are in CMX, 1 the input is in CMX, 2 the permute is done, 3 the
/// convolution is done, 4 the output is in DDR (the final barrier).
constexpr unsigned kBarriers = 5;
constexpr unsigned kFinalBarrier = 4;

enum class Loc {
  Constant,
  TaskInvariants,
  TaskVariants,
  Ddr,
  Input,
  Output,
  Cmx,
  MetadataCmx,
  Register
};

struct Dma {
  std::string name;
  Loc src;
  uint64_t srcOffset;
  Loc dst;
  uint64_t dstOffset;
  /// A DMA described by a descriptor attribute (DMA-03) rather than a
  /// contiguous transaction of `len` bytes.
  bool descriptor = false;
  uint64_t len = 0, srcWidth = 0, srcStride = 0, dstWidth = 0, dstStride = 0;
  bool outOfOrder = false;
  bool msc = false;
  std::vector<unsigned> waits, updates;
};

struct DmaList {
  unsigned port, list;
  std::string section;
  std::vector<Dma> dmas;
};

uint64_t maskOf(const std::vector<unsigned> &barriers) {
  uint64_t mask = 0;
  for (unsigned b : barriers)
    mask |= uint64_t(1) << b;
  return mask;
}

/// The DMA lists (the reference plan; list 0 of a port holds the DMAs that
/// read DDR, list 1 those that read CMX, VC src/dialect/VPUMI40XX/utils).
std::vector<DmaList> makeDmaLists(const Plan &p) {
  const uint64_t halfIn = p.inBytes / 2;
  const uint64_t halfOut = p.outBytes / 2;
  std::vector<DmaList> lists(4);
  lists[0] = {0, 0, "task.dma.0.0", {}};
  lists[1] = {0, 1, "task.dma.0.1", {}};
  lists[2] = {1, 0, "task.dma.1.0", {}};
  lists[3] = {1, 1, "task.dma.1.1", {}};

  // The barrier programming DMA (VC src/dialect/VPUMI40XX/passes/
  // add_barrier_configuration_ops.cpp): 16 physical barriers of a tile, 4
  // FIFO entries each, 4 bytes an entry, written 16 bytes at a time with a
  // stride of 32.
  Dma barrierDma{"program barriers", Loc::Constant, p.barConst, Loc::Register,
                 kBarrierFifo};
  barrierDma.descriptor = true;
  barrierDma.len = kBarriersPerTile * kBarrierFifoDepth * 4;
  barrierDma.srcWidth = barrierDma.len;
  barrierDma.srcStride = 0;
  barrierDma.dstWidth = 16;
  barrierDma.dstStride = 32;
  lists[0].dmas.push_back(barrierDma);

  // The fetch DMAs (VC src/dialect/VPUMI40XX/passes/unroll_fetch_task_ops.cpp):
  // the descriptors of a task group, out of order.
  Dma fetchInv{"fetch invariants", Loc::TaskInvariants, 0, Loc::MetadataCmx,
               p.invSlot0 * kInvariantBytes};
  fetchInv.len = 2 * kInvariantBytes;
  fetchInv.outOfOrder = true;
  lists[0].dmas.push_back(fetchInv);
  Dma fetchVar{"fetch variants", Loc::TaskVariants, 0, Loc::MetadataCmx,
               kMaxInvariants * kInvariantBytes + p.varSlot0 * kVariantBytes};
  fetchVar.len = 2 * kVariantBytes;
  fetchVar.outOfOrder = true;
  lists[0].dmas.push_back(fetchVar);

  // The synchronisation DMA that moves nothing and signals barrier 0 when
  // the fetches are done (DMA-07).
  Dma sync{"synchronise", Loc::Ddr, 0, Loc::Ddr, 0};
  sync.len = 0;
  sync.outOfOrder = true;
  sync.updates = {0};
  lists[0].dmas.push_back(sync);

  // The enqueue DMA (VC src/dialect/VPUMI40XX/passes/
  // update_enqueue_dma_input_and_output.cpp): one word to the tile's DPU
  // FIFO.
  Dma enqueue{"enqueue DPU", Loc::Constant, p.enqConst, Loc::Register,
              kDpuFifo};
  enqueue.descriptor = true;
  enqueue.len = 4;
  enqueue.srcWidth = 4;
  enqueue.srcStride = 0;
  enqueue.dstWidth = 4;
  enqueue.dstStride = 0;
  enqueue.waits = {0};
  lists[0].dmas.push_back(enqueue);

  // The input, split in two along C, one half per DMA engine (VC src/
  // dialect/VPUIP/transforms/passes/split_dma_to_balance_load.cpp).
  Dma in0{"input half 0", Loc::Input, 0, Loc::Cmx, p.inOff};
  in0.len = halfIn;
  in0.outOfOrder = true;
  in0.updates = {1};
  lists[0].dmas.push_back(in0);

  Dma weights{"weights", Loc::Constant, p.wtConst, Loc::Cmx, p.tableOff};
  weights.len = p.tableBytes + p.weightsBytes;
  weights.waits = {0};
  lists[2].dmas.push_back(weights);
  Dma in1{"input half 1", Loc::Input, halfIn, Loc::Cmx, p.inOff + halfIn};
  in1.len = halfIn;
  in1.outOfOrder = true;
  in1.updates = {1};
  lists[2].dmas.push_back(in1);

  // The output, the same way; a DMA from CMX to DDR sets the AXI user
  // bits (enable_msc, VC src/NPU50XX/dialect/NPUReg50XX/composers/
  // dma_composer.cpp).
  Dma out0{"output half 0", Loc::Cmx, p.outOff, Loc::Output, 0};
  out0.len = halfOut;
  out0.msc = true;
  out0.waits = {3};
  out0.updates = {4};
  lists[1].dmas.push_back(out0);
  Dma out1{"output half 1", Loc::Cmx, p.outOff + halfOut, Loc::Output, halfOut};
  out1.len = halfOut;
  out1.msc = true;
  out1.waits = {3};
  out1.updates = {4};
  lists[3].dmas.push_back(out1);
  return lists;
}

//===----------------------------------------------------------------------===//
// Serial structures (NE loader/include/vpux_headers/serial_struct_base.hpp).
//===----------------------------------------------------------------------===//

struct SerialElement {
  uint64_t size;
  std::vector<std::vector<uint8_t>> items;
};

std::vector<uint8_t> serialize(const std::vector<SerialElement> &elements) {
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

//===----------------------------------------------------------------------===//
// The emitter.
//===----------------------------------------------------------------------===//

class Emitter {
public:
  Emitter(const ConvLayer &layer)
      : layer(layer), plan(makePlan(layer)), enc(trace) {}

  llvm::Expected<NativeBlob> run();

private:
  const ConvLayer &layer;
  Plan plan;
  std::vector<TraceEntry> trace;
  Encoder enc;

  void rule(std::string where, uint64_t value, std::string why) {
    trace.push_back({std::move(where), value, std::move(why)});
  }

  std::vector<uint8_t>
  constantSection(const std::vector<uint32_t> &barrierWords);
  std::vector<uint32_t> barrierWords();
  Desc permuteInvariant();
  Desc convInvariant();
  Desc variant(bool permute);
  void invariantCommon(Desc &d, unsigned index);
  void ppeTail(Desc &d);
  void barriers(Desc &d, llvm::StringRef waitReg, llvm::StringRef postReg,
                const std::vector<unsigned> &waits,
                const std::vector<unsigned> &updates);
  std::vector<uint8_t> metadata();
  std::vector<uint8_t> perfMetrics();
};

std::vector<uint32_t> Emitter::barrierWords() {
  // The producer and consumer counts of each barrier, from the tasks that
  // signal and wait on it (one DPU task each for the permute and the
  // convolution, one variant each).
  std::array<uint32_t, kBarriers> producers = {1, 2, 1, 1, 2};
  std::array<uint32_t, kBarriers> consumers = {2, 1, 1, 2, 0};
  std::vector<uint32_t> words(kBarriersPerTile * kBarrierFifoDepth, 0);
  for (unsigned b = 0; b < kBarriers; ++b) {
    uint32_t pCount = producers[b], pInt = 0, cCount = consumers[b], cInt = 0;
    if (b == kFinalBarrier) {
      // VC src/dialect/config/utils/config_option_utils.cpp:284-292 and
      // add_barrier_configuration_ops.cpp: the final barrier has one
      // consumer and a producer interrupt; with every barrier DMA
      // scheduled, no consumer interrupt.
      cCount = 1;
      pInt = 1;
    }
    words[b * kBarrierFifoDepth] =
        pCount | (pInt << 8) | (cCount << 16) | (cInt << 24);
    rule(llvm::formatv("buffer.Constant.0.constant barrier {0}", b).str(),
         words[b * kBarrierFifoDepth],
         "VC src/dialect/VPUMI40XX/passes/add_barrier_configuration_ops.cpp "
         "(combineDescValues; FIFO depth 4, dummy entry 0)");
  }
  return words;
}

std::vector<uint8_t>
Emitter::constantSection(const std::vector<uint32_t> &words) {
  std::vector<uint8_t> out(plan.constBytes, 0);
  // The enqueue payload: the variant list's CMX offset in 32 byte units.
  const uint64_t firstVariant =
      kMaxInvariants * kInvariantBytes + plan.varSlot0 * kVariantBytes;
  const uint64_t payload = (firstVariant + kStackFrames) >> 5;
  put(out, plan.enqConst, payload, 4);
  rule(
      "buffer.Constant.0.constant enqueue", payload,
      "VC src/dialect/VPUMI40XX/passes/update_enqueue_dma_input_and_output.cpp "
      "(descriptorOffsetInCMX)");
  for (size_t i = 0; i < words.size(); ++i)
    put(out, plan.barConst + 4 * i, words[i], 4);
  // The weight table, then the weights, fused (VC src/dialect/VPU/
  // transforms/passes/fuse_constants.cpp). An entry per output channel:
  // the weights' CMX address (VC src/dialect/const/attributes/
  // relocate_weights_table.cpp with VC src/dialect/VPUIP/transforms/
  // passes/patch_weights_table.cpp), the sparsity pointer of a dense
  // operation (VC include/vpux/compiler/dialect/VPU/utils/nce_sparsity.hpp:
  // 31), the scale 1.0 and the bias as floats (VC src/NPU50XX/dialect/VPU/
  // impl/nce_sparsity_converters.cpp).
  for (int64_t oc = 0; oc < plan.K; ++oc) {
    const uint64_t at = plan.wtConst + uint64_t(oc) * 16;
    const uint32_t weightPtr =
        static_cast<uint32_t>(plan.weightsOff + uint64_t(oc) * plan.stepBytes);
    const float bias = layer.bias.empty() ? 0.0f : halfToFloat(layer.bias[oc]);
    put(out, at, weightPtr, 4);
    put(out, at + 4, 0xFFFFFF, 4);
    put(out, at + 8, floatBits(1.0f), 4);
    put(out, at + 12, floatBits(bias), 4);
  }
  rule("buffer.Constant.0.constant weight table", plan.K,
       "weights pointer, 0xFFFFFF, 1.0f, bias per output channel");
  // The weights, OHWI (the filter's NHWC layout).
  const int64_t C = plan.C, KH = layer.kernelH, KW = layer.kernelW;
  uint64_t at = plan.wtConst + plan.tableBytes;
  for (int64_t o = 0; o < plan.K; ++o)
    for (int64_t y = 0; y < KH; ++y)
      for (int64_t x = 0; x < KW; ++x)
        for (int64_t c = 0; c < C; ++c) {
          put(out, at, layer.weights[((o * C + c) * KH + y) * KW + x], 2);
          at += 2;
        }
  rule("buffer.Constant.0.constant weights", plan.weightsBytes,
       "OHWI, the NHWC filter layout of the convolution's weights");
  return out;
}

void Emitter::barriers(Desc &d, llvm::StringRef waitReg,
                       llvm::StringRef postReg,
                       const std::vector<unsigned> &waits,
                       const std::vector<unsigned> &updates) {
  if (!waits.empty())
    enc.set(d, waitReg, maskOf(waits), kRuleBarrierMask);
  if (!updates.empty())
    enc.set(d, postReg, maskOf(updates), kRuleBarrierMask);
}

void Emitter::invariantCommon(Desc &d, unsigned index) {
  enc.set(d, "cmx_slice0_low_addr", 0x4000000, kRuleInvInit);
  enc.set(d, "cmx_slice1_low_addr", 0x4000000, kRuleInvInit);
  enc.set(d, "cmx_slice2_low_addr", 0x4000000, kRuleInvInit);
  enc.set(d, "cmx_slice3_low_addr", 0x4000000, kRuleInvInit);
  enc.set(d, "cmx_slice_size", 0x18000, kRuleInvInit);
  enc.set(d, "ppe_scale", "ppe_scale_round", 3, kRuleInvInit);
  enc.set(d, "ppe_prelu", "ppe_prelu_mult", 1, kRuleInvInit);
  enc.set(d, "ppe_fp_cfg", "ppe_fp_bypass", 1, kRuleInvInit);
  enc.set(d, "variant_count_", 1,
          "VC dpu_invariant_rewriter.cpp:74-77 (one variant per task)");
  enc.set(d, "nvar_tag", index + 1, "VC dpu_invariant_rewriter.cpp:79");
  // ODU defaults.
  enc.set(d, "odu_cfg", "wcb_bypass", 0, kRuleInvOdu);
  enc.set(d, "z_config", "addr_format_sel", 1, kRuleInvOdu);
  enc.set(d, "kernel_pad_cfg", "rst_ctxt", 1, kRuleInvOdu);
  enc.set(d, "base_offset_a", 0x200, kRuleInvOdu);
  // PPE clamps (the non-compatibility mode of the 5010).
  enc.setFloat(d, "ppe_scale_hclamp", "ppe_fp_scale_hclamp",
               std::numeric_limits<float>::max(), kRuleInvPpeClamp);
  enc.setFloat(d, "ppe_scale_lclamp", "ppe_fp_scale_lclamp",
               std::numeric_limits<float>::lowest(), kRuleInvPpeClamp);
}

void Emitter::ppeTail(Desc &d) {
  // PPEFpAddMultBypass OFF, PPEFpSprLUTMode OFF, PPEFpPreluMult 1.0,
  // PPEFpClamp at the float range, PPEFpConvert FP16 with clamp,
  // PPEIntZeroPointOffset 0: the PPE an FP16 task without activation gets
  // (reference plan; lowerings in lower_to_registers.hpp).
  enc.set(d, "ppe_fp_cfg", "ppe_fp_bypass", 0, kRuleLower40);
  enc.set(d, "ppe_misc", "ppe_mode", 1, kRuleLower40);
  enc.set(d, "ppe_misc", "ppe_sb_dtype", 2, kRuleLower40);
  enc.set(d, "ppe_lut_ptr", "ppe_lut_ptr_force", 0, kRuleLower40);
  enc.set(d, "ppe_fp_cfg", "ppe_fp_prelu_en", 1, kRuleLower40);
  enc.setFloat(d, "ppe_fp_prelu", "ppe_fp_prelu", 1.0f, kRuleLower40);
  enc.setFloat(d, "ppe_scale_hclamp", "ppe_fp_scale_hclamp",
               std::numeric_limits<float>::max(), kRuleLower40);
  enc.setFloat(d, "ppe_scale_lclamp", "ppe_fp_scale_lclamp",
               std::numeric_limits<float>::lowest(), kRuleLower40);
  enc.set(d, "ppe_fp_cfg", "ppe_fp_convert", 1, kRuleLower40);
  enc.set(d, "ppe_misc", "ppe_fp16_clamp", 1, kRuleLower40);
  enc.set(d, "ppe_cfg", "ppe_g8_bias_c", 0, kRuleLower40);
}

Desc Emitter::permuteInvariant() {
  Desc d = enc.make(DescriptorKind::DpuInvariant, "task.dpu.invariant.0.0[0]");
  invariantCommon(d, 0);
  // IDU: the input viewed as a 16 channel NHWC tensor (VC src/conversion/
  // passes/VPU2VPUIP/bufferize_vpu_nce_ops_interface.cpp:979-1059), FP16
  // activations and weights, dense; an elementwise add of the input with
  // itself.
  enc.set(d, "tensor_size0", "tensor_size_x", plan.permX, kRuleLower40);
  enc.set(d, "tensor_size0", "tensor_size_y", plan.permY, kRuleLower40);
  enc.set(d, "tensor_size1", "tensor_size_z", plan.permZ, kRuleLower40);
  enc.set(d, "tensor_mode", "amode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "act_dense", 1, kRuleLower40);
  enc.set(d, "tensor_mode", "wmode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_dense", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_plt_cfg", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "kernel_x", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "kernel_y", 1, kRuleLower40);
  enc.set(d, "tensor_mode", "stride", 0, kRuleLower40);
  enc.set(d, "tensor_mode", "workload_operation", 0, kRuleLower40);
  enc.set(d, "tensor_mode", "zm_input", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "dynamic_bw_en", 1, kRuleLower40);
  enc.set(d, "elops_wload", "elop_wload", 1, kRuleLower40);
  enc.set(d, "elop_scale", "elop_scale_a", 1, kRuleLower40);
  enc.set(d, "elop_scale", "elop_scale_b", 1, kRuleLower40);
  enc.set(d, "elops_wload", "elop_operation", 0,
          "VC include/vpux/compiler/NPU50XX/dialect/VPUIPDPU/"
          "lower_to_registers.hpp:239-241 writes the eltwise type; ADD is 0 "
          "(VC tblgen/vpux/compiler/dialect/VPU/attributes.td:161)");
  // PPE: the permute is an add of the input with itself, so its scale is
  // halved (VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:574-579);
  // static bias 0.
  enc.set(d, "ppe_scale_ctrl", "ppe_fp_scale_override", 1, kRuleLower40);
  enc.setFloat(d, "ppe_fp_bias", "ppe_fp_bias", 0.0f, kRuleLower40);
  enc.setFloat(d, "ppe_fp_scale", "ppe_fp_scale", 0.5f,
               "VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:574-579");
  ppeTail(d);
  // ODU: the NWCH output that is the NHWC layout of the real tensor
  // (VC src/NPU40XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/
  // expand_dpu_config_invariant_odu.cpp: an elementwise task uses
  // CUBOID_8x16, NTHW_8 = 2; NWCH is PERMUTE_YZX = 2).
  enc.set(d, "te_dim1", "te_dim_x", plan.permX - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_y", plan.permY - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_z", plan.permZ - 1, kRuleLower40);
  enc.set(d, "odu_cfg", "nthw", 2, kRuleLower40);
  enc.set(d, "odu_cfg", "permutation", 2, kRuleLower40);
  enc.set(d, "odu_cfg", "dtype", 4, kRuleLower40);
  enc.set(d, "odu_cfg", "write_ac", 1, kRuleLower40);
  // Barriers: wait for the input, signal the permute's end.
  barriers(d, "barriers_wait_mask_lo_", "barriers_post_mask_lo_", {1}, {2});
  enc.set(d, "barriers_group_mask_", "group_", 1,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_group_mask_", "mask_", maskOf({1}) & 0xFF,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_sched_", "start_after_", 0, kRuleSchedZero);
  enc.set(d, "barriers_sched_", "clean_after_", 0, kRuleSchedZero);
  // Relocations to CMX, applied.
  const uint64_t slot = kCmxMetadata + plan.invSlot0 * kInvariantBytes;
  enc.apply(d, "tensor_start", kRVpuLo21Rshift4, kCmxWorkspace, plan.inOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset1", kRVpuLo21, kCmxWorkspace, plan.inOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset2", kRVpuLo21, kCmxWorkspace, plan.inOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset3", kRVpuLo21, kCmxWorkspace, plan.inOff,
            kRuleDpuRelocs);
  enc.apply(d, "odu_ac_base", kRVpuLo21, kCmxWorkspace, plan.permOff,
            kRuleDpuRelocs);
  enc.apply(d, "tensor_mode", kRVpu16Lsb21Rshift5Lshift16, slot, 0,
            kRuleDpuRelocs);
  return d;
}

Desc Emitter::convInvariant() {
  Desc d = enc.make(DescriptorKind::DpuInvariant, "task.dpu.invariant.0.0[1]");
  invariantCommon(d, 1);
  enc.set(d, "tensor_size0", "tensor_size_x", plan.W, kRuleLower40);
  enc.set(d, "tensor_size0", "tensor_size_y", plan.H, kRuleLower40);
  enc.set(d, "tensor_size1", "tensor_size_z", plan.C, kRuleLower40);
  enc.set(d, "tensor_mode", "amode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "act_dense", 1, kRuleLower40);
  enc.set(d, "tensor_mode", "wmode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_dense", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_plt_cfg", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "kernel_x", layer.kernelW, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "kernel_y", layer.kernelH, kRuleLower40);
  // lower_to_registers.hpp:188-196: stride minus one; the y stride only
  // when it differs.
  enc.set(d, "tensor_mode", "stride", layer.strideW - 1, kRuleLower40);
  if (layer.strideH != layer.strideW) {
    enc.set(d, "kernel_pad_cfg", "stride_y", layer.strideH - 1, kRuleLower40);
    enc.set(d, "kernel_pad_cfg", "stride_y_en", 1, kRuleLower40);
  }
  enc.set(d, "tensor_mode", "workload_operation", 0, kRuleLower40);
  enc.set(d, "tensor_mode", "zm_input", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "dynamic_bw_en", 1, kRuleLower40);
  // PPE: scale and bias from the weight table.
  enc.set(d, "ppe_scale_ctrl", "ppe_fp_scale_override", 0, kRuleLower40);
  ppeTail(d);
  // ODU: NCHW output (PERMUTE_XYZ = 5), NTHW_8 (the MPE mode CUBOID_8x16
  // of the reference plan), super-dense when the innermost dimension is
  // not aligned (MODE_SUPERDENSE = 1).
  enc.set(d, "te_dim1", "te_dim_x", plan.OW - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_y", plan.OH - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_z", plan.K - 1, kRuleLower40);
  enc.set(d, "odu_cfg", "nthw", 2, kRuleLower40);
  enc.set(d, "odu_cfg", "permutation", 5, kRuleLower40);
  enc.set(d, "odu_cfg", "dtype", 4, kRuleLower40);
  enc.set(d, "odu_cfg", "write_ac", 1, kRuleLower40);
  if (plan.superdense)
    enc.set(d, "odu_cfg", "mode", 1,
            "VC src/dialect/VPU/utils/nce_sparsity.cpp:443-451");
  barriers(d, "barriers_wait_mask_lo_", "barriers_post_mask_lo_", {2}, {3});
  enc.set(d, "barriers_group_mask_", "group_", 1,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_group_mask_", "mask_", maskOf({2}) & 0xFF,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_sched_", "start_after_", 0, kRuleSchedZero);
  enc.set(d, "barriers_sched_", "clean_after_", 0, kRuleSchedZero);
  const uint64_t slot = kCmxMetadata + (plan.invSlot0 + 1) * kInvariantBytes;
  enc.apply(d, "act_offset0", kRVpuLo21, kCmxWorkspace, plan.permOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset1", kRVpuLo21, kCmxWorkspace, plan.permOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset2", kRVpuLo21, kCmxWorkspace, plan.permOff,
            kRuleDpuRelocs);
  enc.apply(d, "act_offset3", kRVpuLo21, kCmxWorkspace, plan.permOff,
            kRuleDpuRelocs);
  // wt_offset: the input's section with addend 0, the CMX base (the
  // weight table holds absolute weight addresses).
  enc.apply(d, "wt_offset", kRVpuLo21, kCmxWorkspace, 0, kRuleDpuRelocs);
  enc.apply(d, "odu_ac_base", kRVpuLo21, kCmxWorkspace, plan.outOff,
            kRuleDpuRelocs);
  enc.apply(d, "tensor_mode", kRVpu16Lsb21Rshift5Lshift16, slot, 0,
            kRuleDpuRelocs);
  return d;
}

Desc Emitter::variant(bool permute) {
  const unsigned index = permute ? 0 : 1;
  Desc d = enc.make(DescriptorKind::DpuVariant,
                    llvm::formatv("task.dpu.variant.0.0[{0}]", index).str());
  enc.set(d, "invar_ptr", "var_tag", index % 65535 + 1, kRuleVarInit);
  enc.set(d, "var_cfg", "invar_lptr_force", 1, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_start_odu", 1, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_start_idu", 1, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_prm_sel", 0, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_idu_auto_upd_0", 1, kRuleVarInit);
  enc.set(d, "offset_addr", "wt_swizzle_sel", 1, kRuleVarInit);
  enc.set(d, "offset_addr", "noc_clk_en", 1, kRuleVarInit);
  // The DPU group: its invariant, the tile select mask, a first variant
  // (VC dpu_variant_rewriter.cpp:63-70).
  enc.set(d, "invariant_index_", index, "VC dpu_variant_rewriter.cpp:63");
  enc.set(d, "invariant_", kTile0Mask,
          "VC dpu_variant_rewriter.cpp:64; CMX-07");
  enc.set(d, "dpu_cfg", "workload_odu_auto_upd", 0,
          "VC dpu_variant_rewriter.cpp:66 (the group marks its first variant "
          "only)");
  if (permute)
    enc.set(d, "var_cfg", "next_sram_job_valid", 1,
            "VC dpu_variant_rewriter.cpp:70");
  enc.set(d, "offset_addr", "dense_se", 1,
          "IDUSEDense, " + std::string(kRuleLower40));
  // Workload, padding, weights, output subtensor (lower_to_registers.hpp
  // 800-870; the weight set of VC src/NPU40XX/dialect/VPUIPDPU/transforms/
  // passes/expand_dpu_config/expand_dpu_config_variant_idu.cpp:24-75).
  const int64_t sx = permute ? plan.permX : plan.OW;
  const int64_t sy = permute ? plan.permY : plan.OH;
  const int64_t sz = permute ? plan.permZ : plan.K;
  enc.set(d, "workload_start0", "workload_start_x", 0, kRuleLower40);
  enc.set(d, "workload_start0", "workload_start_y", 0, kRuleLower40);
  enc.set(d, "workload_start1", "workload_start_z", 0, kRuleLower40);
  enc.set(d, "workload_size0", "workload_size_x", sx, kRuleLower40);
  enc.set(d, "workload_size0", "workload_size_y", sy, kRuleLower40);
  enc.set(d, "workload_size1", "workload_size_z", alignUp(sz, 16),
          kRuleLower40);
  if (!permute) {
    enc.set(d, "workload_size1", "pad_count_up", layer.padTop, kRuleLower40);
    enc.set(d, "workload_size1", "pad_count_left", layer.padLeft, kRuleLower40);
    enc.set(d, "workload_size1", "pad_count_down", layer.padBottom,
            kRuleLower40);
    enc.set(d, "workload_size1", "pad_count_right", layer.padRight,
            kRuleLower40);
  }
  const uint64_t weightSize =
      permute ? uint64_t(plan.permX * plan.permY * plan.permZ)
              : uint64_t(layer.kernelW * layer.kernelH *
                         std::max<int64_t>(plan.C, 16));
  enc.set(d, "weight_size", weightSize,
          "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "weight_num", alignUp(sz, 16),
          "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "weight_start", 0, "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "te_beg1", "te_beg_x", 0, kRuleLower40);
  enc.set(d, "te_beg0", "te_beg_y", 0, kRuleLower40);
  enc.set(d, "te_beg0", "te_beg_z", 0, kRuleLower40);
  enc.set(d, "te_end1", "te_end_x", sx - 1, kRuleLower40);
  enc.set(d, "te_end0", "te_end_y", sy - 1, kRuleLower40);
  enc.set(d, "te_end0", "te_end_z", sz - 1, kRuleLower40);
  // A single variant is its group's first and last: both masks (BAR-06).
  enc.set(d, "cbarrier_lo", maskOf({permute ? 1u : 2u}), "BAR-06");
  enc.set(d, "pbarrier_lo", maskOf({permute ? 2u : 3u}), "BAR-06");
  // Relocations, applied.
  const uint64_t invariant =
      kCmxMetadata + (plan.invSlot0 + index) * kInvariantBytes;
  const uint64_t self = kCmxMetadata + kMaxInvariants * kInvariantBytes +
                        (plan.varSlot0 + index) * kVariantBytes;
  if (permute)
    enc.apply(d, "weight_start", kRVpuLo21Rshift4, kCmxWorkspace, plan.inOff,
              kRuleDpuRelocs);
  else
    enc.apply(d, "weight_start", kRVpuLo21Sum, kCmxWorkspace, plan.tableOff,
              kRuleDpuRelocs);
  enc.apply(d, "invariant_", kRVpu64BitOrB21B26Unset, invariant, 0,
            kRuleDpuRelocs);
  enc.apply(d, "invar_ptr", kRVpu16Lsb21Rshift5, invariant, 0, kRuleDpuRelocs);
  enc.apply(d, "dpu_cfg", kRVpu16Lsb21Rshift5LshiftCustom, self, 0,
            kRuleDpuRelocs);
  if (permute)
    enc.apply(d, "var_cfg", kRVpu16Lsb21Rshift5Lshift16, self + kVariantBytes,
              0, kRuleDpuRelocs);
  return d;
}

std::vector<uint8_t> Emitter::metadata() {
  // NE loader/include/vpux_headers/metadata_primitives.hpp (packed) and
  // serial_metadata.hpp; the values of VC src/dialect/ELFNPU37XX/
  // metadata.cpp, constructMetadata and createTensorRef.
  std::vector<uint8_t> ident(512, 0);
  putString(ident, 0, "NPU5010", 256);
  putString(ident, 256, layer.networkName, 256);
  std::vector<uint8_t> resources(12, 0);
  // VC src/dialect/VPUASM/utils.cpp:136-147: the CMX of a tile, one tile.
  put(resources, 0, kCmxUsable, 4);
  put(resources, 10, kNativeTiles, 1);
  auto tensorRef = [&](llvm::StringRef name, int64_t c, int64_t h, int64_t w) {
    std::vector<uint8_t> t(384, 0);
    const uint64_t strides[5] = {16, uint64_t(c * h * w * 16),
                                 uint64_t(h * w * 16), uint64_t(w * 16), 16};
    for (int i = 0; i < 5; ++i)
      put(t, 8 * i, strides[i], 8);
    const uint32_t dims[4] = {1, uint32_t(c), uint32_t(h), uint32_t(w)};
    for (int i = 0; i < 4; ++i)
      put(t, 72 + 4 * i, dims[i], 4);
    putString(t, 104, name, 256);
    put(t, 360, 0x1234, 8); // DimsOrder NCHW
    put(t, 368, 3, 4);      // DType_FP16
    put(t, 372, 4, 4);
    put(t, 376, 4, 4);
    return t;
  };
  auto ovNode = [&](const std::vector<std::string> &tensorNames,
                    llvm::StringRef friendly, llvm::StringRef input, int64_t c,
                    int64_t h, int64_t w) {
    std::vector<uint8_t> n(8784, 0);
    for (size_t i = 0; i < tensorNames.size() && i < 32; ++i)
      putString(n, 256 * i, tensorNames[i], 256);
    const uint64_t shape[4] = {1, uint64_t(c), uint64_t(h), uint64_t(w)};
    for (int i = 0; i < 4; ++i)
      put(n, 8192 + 8 * i, shape[i], 8);
    putString(n, 8256, friendly, 256);
    putString(n, 8512, input, 256);
    put(n, 8768, 4, 4); // OVNodeType_F16
    put(n, 8772, 4, 4);
    put(n, 8776, std::min<size_t>(tensorNames.size(), 32), 4);
    return n;
  };
  auto in = tensorRef(layer.inputName, plan.C, plan.H, plan.W);
  auto out = tensorRef(layer.outputName, plan.K, plan.OH, plan.OW);
  std::vector<SerialElement> elements = {
      {512, {ident}},
      {12, {resources}},
      {384, {in}},
      {384, {out}},
      {384, {in}},
      {384, {out}},
      {384, {}},
      {268, {}},
      {8784,
       {ovNode(layer.inputTensorNames, layer.inputName, layer.inputName, plan.C,
               plan.H, plan.W)}},
      {8784,
       {ovNode(layer.outputTensorNames, layer.outputFriendlyName,
               layer.outputName, plan.K, plan.OH, plan.OW)}},
  };
  rule("MetadataSection", 0,
       "NE serial_metadata.hpp; VC src/dialect/ELFNPU37XX/metadata.cpp");
  return serialize(elements);
}

std::vector<uint8_t> Emitter::perfMetrics() {
  // VC include/vpux/compiler/dialect/VPUASM/performance_metrics_utils.hpp
  // and VC src/dialect/VPU/utils/performance_metrics.cpp: the 5010's
  // frequency table (VC include/vpux/compiler/NPU50XX/dialect/config/
  // constraints.hpp:15-17), the bandwidth table, no inference timing (so
  // no ticks) and the default activity factor.
  std::vector<uint8_t> out(320, 0);
  put(out, 0, 1000, 4);
  put(out, 4, 250, 4);
  put(out, 8, 2000, 4);
  put(out, 12, 100, 4);
  const float scales[5] = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f};
  for (int row = 0; row < 5; ++row)
    for (int col = 0; col < 5; ++col)
      put(out, 216 + 4 * (row * 5 + col), floatBits(scales[col]), 4);
  put(out, 316, floatBits(0.5f), 4);
  rule("perf.metrics", 0,
       "frequency 1000/250, bandwidth 2000/100, ticks 0, "
       "activity factor 0.5");
  return out;
}

ElfSection progbits(std::string name, uint64_t flags, std::vector<uint8_t> data,
                    uint64_t align = 64) {
  ElfSection s;
  s.name = std::move(name);
  s.type = llvm::ELF::SHT_PROGBITS;
  s.flags = flags;
  s.addralign = align;
  s.entsize = 1;
  s.data = std::move(data);
  return s;
}

ElfSection logical(std::string name, uint32_t type, uint64_t flags,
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

std::vector<uint8_t> note(llvm::StringRef name, uint32_t type,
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

llvm::Expected<NativeBlob> Emitter::run() {
  const std::vector<uint32_t> words = barrierWords();

  // Section indices, fixed by the program's shape (the section order rule
  // of VC src/dialect/ELF/IR/export.cpp: the metadata, the data sections
  // and then the logical sections in IR order, the symbol tables, the
  // relocation sections in order of first use).
  enum : uint16_t {
    kMeta = 3,
    kConst,
    kBarrier,
    kInv,
    kVar,
    kDma00,
    kDma01,
    kDma10,
    kDma11,
    kPlatform,
    kWorkItem,
    kMiv,
    kMi,
    kNnrt,
    kPerf,
    kAbi,
    kHash,
    kCompat,
    kIoIn,
    kIoOut,
    kMetaCmx,
    kDdr,
    kCmx,
    kSymIn,
    kSymOut,
    kSym,
    kFirstRela
  };
  // The main symbol table: one section symbol per section in IR order,
  // then the entry point (VC src/dialect/ELF/transforms/passes/
  // set_elf_entry_point.cpp: the mapped inference on the 5010).
  const std::vector<uint16_t> symbolSections = {
      kMetaCmx,  kConst, kDdr,   kCmx,   kBarrier, kInv,
      kVar,      kDma00, kDma01, kDma10, kDma11,   kPlatform,
      kWorkItem, kMiv,   kMi,    kNnrt,  kPerf,    kAbi};
  auto symbolOf = [&](uint16_t section) -> uint32_t {
    for (size_t i = 0; i < symbolSections.size(); ++i)
      if (symbolSections[i] == section)
        return static_cast<uint32_t>(i + 1);
    return 0;
  };

  // Relocation sections in order of first use.
  struct RelaSection {
    uint16_t target;
    unsigned symtab;
    std::vector<ElfRela> entries;
  };
  std::vector<RelaSection> relas;
  auto addRela = [&](uint16_t target, unsigned symtab, ElfRela r) {
    for (RelaSection &s : relas)
      if (s.target == target && s.symtab == symtab) {
        s.entries.push_back(r);
        return;
      }
    relas.push_back({target, symtab, {r}});
  };

  // DPU descriptors.
  Desc inv0 = permuteInvariant();
  Desc inv1 = convInvariant();
  Desc var0 = variant(true);
  Desc var1 = variant(false);

  // DMA descriptors.
  std::vector<DmaList> lists = makeDmaLists(plan);
  std::map<std::string, std::vector<uint8_t>> dmaData;
  const std::map<std::string, uint16_t> listSection = {
      {"task.dma.0.0", kDma00},
      {"task.dma.0.1", kDma01},
      {"task.dma.1.0", kDma10},
      {"task.dma.1.1", kDma11}};
  for (const DmaList &list : lists) {
    const uint16_t section = listSection.at(list.section);
    std::vector<uint8_t> data;
    for (size_t i = 0; i < list.dmas.size(); ++i) {
      const Dma &dma = list.dmas[i];
      Desc d = enc.make(
          DescriptorKind::Dma,
          llvm::formatv("{0}[{1}] ({2})", list.section, i, dma.name).str());
      // The transaction (DMA-03; VC src/dialect/VPUASM/dma_transaction.cpp).
      uint64_t numDims = 0, srcDim0 = dma.len, dstDim0 = dma.len;
      uint64_t srcDim1 = 0, dstDim1 = 0, srcStride1 = 0, dstStride1 = 0;
      if (dma.descriptor) {
        srcDim0 = dma.srcWidth;
        dstDim0 = dma.dstWidth;
        numDims =
            (dma.srcWidth == dma.srcStride && dma.dstWidth == dma.dstStride)
                ? 0
                : 1;
        if (numDims == 1) {
          srcDim1 = dma.srcWidth ? dma.len / dma.srcWidth - 1 : 0;
          dstDim1 = (dma.dstWidth && dma.len > dma.dstWidth)
                        ? dma.len / dma.dstWidth - 1
                        : 0;
          srcStride1 = dma.srcStride;
          dstStride1 = dma.dstStride;
        }
      }
      const char *txRule = "DMA-03; VC src/dialect/VPUASM/dma_transaction.cpp";
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_num_dim", numDims, txRule);
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_barrier_en", 1, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_atp_en", 1, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_src_burst_length", 15,
              "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_dst_burst_length", 15,
              "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_arb_qos", 255, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_ord", dma.outOfOrder ? 0 : 1,
              "DMA-02; VC "
              "src/dialect/VPUIP/transforms/passes/"
              "dma_out_of_order_optimization.cpp");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_id_en", 1, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_id", 0, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_skip", 1, "DMA-01");
      enc.set(d, "dma_cfg_fields", "dma_cfg_fields_conversion_cfg", 0,
              kRuleDma);
      if (srcDim0 == 0 && dstDim0 == 0)
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_memset_en", 1, "DMA-07");
      if (dma.msc) {
        enc.set(d, "dma_src_aub", 3, kRuleDma);
        enc.set(d, "dma_dst_aub", 3, kRuleDma);
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_axi_user_bits_cfg", 3,
                kRuleDma);
      }
      enc.set(d, "dma_width", "dma_width_src", srcDim0, txRule);
      enc.set(d, "dma_width", "dma_width_dst", dstDim0, txRule);
      enc.set(d, "dma_dim_size", "dma_dim_size_src_1", srcDim1, txRule);
      enc.set(d, "dma_dim_size", "dma_dim_size_dst_1", dstDim1, txRule);
      enc.set(d, "dma_stride_src_1", srcStride1, txRule);
      enc.set(d, "dma_stride_dst_1", dstStride1, txRule);
      if (!dma.updates.empty())
        enc.set(d, "dma_barrier_prod_mask_lower", maskOf(dma.updates),
                kRuleBarrierMask);
      if (!dma.waits.empty())
        enc.set(d, "dma_barrier_cons_mask_lower", maskOf(dma.waits),
                kRuleBarrierMask);
      enc.set(d, "dma_barriers_sched", "start_after_", 0, kRuleSchedZero);
      enc.set(d, "dma_barriers_sched", "clean_after_", 0, kRuleSchedZero);

      const uint64_t base = data.size();
      // Source (DMA-04): a CMX buffer gets its tile bits and the applied
      // address; any other buffer is relocated by the loader.
      if (dma.src == Loc::Cmx) {
        enc.set(d, "dma_src_addr", "dma_src", kTile0Mask, "DMA-04");
        enc.apply(d, "dma_src_addr", kRVpu64BitOrB21B26Unset, kCmxWorkspace,
                  dma.srcOffset, kRuleDmaRelocs);
      } else {
        uint16_t symSection = dma.src == Loc::Constant         ? kConst
                              : dma.src == Loc::TaskInvariants ? kInv
                              : dma.src == Loc::TaskVariants   ? kVar
                              : dma.src == Loc::Ddr            ? kDdr
                                                               : kIoIn;
        if (dma.src == Loc::Input)
          addRela(section, 1,
                  {base + enc.regOffset(d, "dma_src_addr"), 1, kRVpu64,
                   static_cast<int64_t>(dma.srcOffset)});
        else
          addRela(section, 0,
                  {base + enc.regOffset(d, "dma_src_addr"),
                   symbolOf(symSection), kRVpu64,
                   static_cast<int64_t>(dma.srcOffset)});
      }
      // Destination (DMA-05).
      if (dma.dst == Loc::Register) {
        enc.set(d, "dma_dst_addr", "dma_dst", dma.dstOffset, "DMA-05");
      } else if (dma.dst == Loc::Cmx || dma.dst == Loc::MetadataCmx) {
        enc.set(d, "dma_dst_addr", "dma_dst", kTile0Mask, "DMA-05");
        enc.apply(d, "dma_dst_addr", kRVpu64BitOrB21B26Unset,
                  dma.dst == Loc::Cmx ? kCmxWorkspace : kCmxMetadata,
                  dma.dstOffset, kRuleDmaRelocs);
      } else if (dma.dst == Loc::Output) {
        addRela(section, 2,
                {base + enc.regOffset(d, "dma_dst_addr"), 1, kRVpu64,
                 static_cast<int64_t>(dma.dstOffset)});
      } else {
        addRela(section, 0,
                {base + enc.regOffset(d, "dma_dst_addr"), symbolOf(kDdr),
                 kRVpu64, static_cast<int64_t>(dma.dstOffset)});
      }
      // The link to the next DMA of the list (DMA-06): its task buffer is in
      // DDR, so no tile bits.
      if (i + 1 < list.dmas.size()) {
        enc.set(d, "dma_link_address", 0, "DMA-06");
        addRela(section, 0,
                {base + enc.regOffset(d, "dma_link_address"), symbolOf(section),
                 kRVpu64, static_cast<int64_t>(base + kDmaBytes)});
      }
      data.insert(data.end(), d.bytes.begin(), d.bytes.end());
    }
    dmaData[list.section] = std::move(data);
  }

  // Managed barriers (BAR-01, BAR-02).
  std::vector<uint8_t> barrierData;
  {
    std::array<uint32_t, kBarriers> producers = {1, 2, 1, 1, 2};
    std::array<uint32_t, kBarriers> consumers = {2, 1, 1, 2, 0};
    for (unsigned b = 0; b < kBarriers; ++b) {
      Desc d = enc.make(DescriptorKind::ManagedBarrier,
                        llvm::formatv("program.managedBarrier[{0}]", b).str());
      const char *r = "BAR-02; VC src/conversion/rewriters/VPUASM2NPUReg50XX/"
                      "managed_barrier_rewriter.cpp:24-41";
      enc.set(d, "tb_next_same_id", 0xFFFFFFFF, r);
      enc.set(d, "tb_producer_count", producers[b], r);
      enc.set(d, "tb_consumer_count", consumers[b], r);
      enc.set(d, "tb_real_id", b, r);
      enc.set(d, "tb_work_item_idx", 0, r);
      enc.set(d, "tb_enqueue_count", 0, r);
      barrierData.insert(barrierData.end(), d.bytes.begin(), d.bytes.end());
    }
  }

  // Work items: the four DMA lists, bootstrapped in the order list, then
  // port (VC src/dialect/VPUMI40XX/passes/add_bootstrap_work_items.cpp).
  std::vector<uint8_t> workItems;
  const std::array<std::pair<unsigned, unsigned>, 4> order = {
      std::pair<unsigned, unsigned>{0, 0}, {1, 0}, {0, 1}, {1, 1}};
  for (size_t i = 0; i < order.size(); ++i) {
    auto [port, list] = order[i];
    Desc d = enc.make(DescriptorKind::WorkItem,
                      llvm::formatv("program.workItem[{0}]", i).str());
    const char *r =
        "VC src/conversion/rewriters/VPUASM2NPUReg50XX/work_item_rewriter.cpp";
    enc.set(d, "desc_ptr", 0, r);
    enc.set(d, "wi_type", 1, r);
    enc.set(d, "wi_unit", port, r);
    enc.set(d, "wi_sub_unit", list, r);
    enc.set(d, "next_workitem_idx", 0, r);
    const uint16_t first = port == 0 ? (list == 0 ? kDma00 : kDma01)
                                     : (list == 0 ? kDma10 : kDma11);
    addRela(kWorkItem, 0,
            {workItems.size() + enc.regOffset(d, "desc_ptr"), symbolOf(first),
             kRVpu64, 0});
    workItems.insert(workItems.end(), d.bytes.begin(), d.bytes.end());
  }

  // The mapped inference and the managed mapped inference (PRG-02).
  std::vector<uint8_t> mi;
  {
    Desc d = enc.make(DescriptorKind::MappedInference,
                      "program.mapped_inference[0]");
    const uint64_t apiVersion = (11u << 16) | 13u;
    enc.set(d, "miVpuNNRTApiVer", apiVersion,
            std::string(kRuleMappedInference) + " (setVersion)");
    // Task storage counts: DMA 80 split 64 from DDR, 16 from CMX (VC
    // include/vpux/compiler/dialect/VPUMI40XX/utils.hpp:74), the metadata
    // maxima for the others.
    enc.set(d, "miTcDmaDDRCount", 64, kRuleMappedInference);
    enc.set(d, "miTcDmaCMXCount", 16, kRuleMappedInference);
    enc.set(d, "miDPUInvariantCount", kMaxInvariants, kRuleMappedInference);
    enc.set(d, "miTcDPUVariantCount", kMaxVariants, kRuleMappedInference);
    enc.set(d, "miTcActRangeCount", 32, kRuleMappedInference);
    enc.set(d, "miTcActInvoCount", 32, kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_DDR_0", lists[0].dmas.size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_DDR_1", lists[2].dmas.size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_CMX_0", lists[1].dmas.size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_CMX_1", lists[3].dmas.size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DPU_inv_0", 2, kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DPU_var_0", 2, kRuleMappedInference);
    enc.set(d, "taskReferenceCount_BarrierConfig", kBarriers,
            kRuleMappedInference);
    enc.set(d, "MiNNRTCfg_stack_0", 0x40000000 + 1 * 7168, kRuleNnrt);
    enc.set(d, "MiNNRTCfg_stack_1", 0x40000000 + 2 * 7168, kRuleNnrt);
    enc.set(d, "MiNNRTCfg_stack_size", 7168, kRuleNnrt);
    const std::array<std::pair<const char *, uint16_t>, 7> refs = {
        std::pair<const char *, uint16_t>{"taskReferenceAddr_DMA_DDR_0",
                                          kDma00},
        {"taskReferenceAddr_DMA_CMX_0", kDma01},
        {"taskReferenceAddr_DMA_DDR_1", kDma10},
        {"taskReferenceAddr_DMA_CMX_1", kDma11},
        {"taskReferenceAddr_DPU_inv_0", kInv},
        {"taskReferenceAddr_DPU_var_0", kVar},
        {"taskReferenceAddr_BarrierConfig", kBarrier}};
    for (auto [reg, target] : refs)
      addRela(kMi, 0, {enc.regOffset(d, reg), symbolOf(target), kRVpu64, 0});
    addRela(kMi, 0,
            {enc.regOffset(d, "taskReferenceAddr_ManagedInference"),
             symbolOf(kMi), kRVpu64, int64_t(d.bytes.size())});
    mi = d.bytes;

    const uint64_t mmiBase = mi.size();
    Desc m = enc.make(DescriptorKind::ManagedMappedInference,
                      "program.mapped_inference[1]");
    enc.set(m, "MMI_vpu_nnrt_api_ver", apiVersion, kRuleManagedMi);
    enc.set(m, "MMI_final_barrier", kFinalBarrier, kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_work_item", order.size(),
            kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_task_configs", kBarriers,
            kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_initial_barriers", 0, kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_nnrt_config", 1, kRuleManagedMi);
    enc.set(m, "MMI_actshv_used", 0, kRuleManagedMi);
    enc.set(m, "MMI_dpu_used", 1, kRuleManagedMi);
    enc.set(m, "MMI_dma_from_ddr_used", 3, kRuleManagedMi);
    enc.set(m, "MMI_dma_from_cmx_used", 3, kRuleManagedMi);
    enc.set(m, "MMI_barrier_programming_mode", 3,
            "ALL_BARRIER_DMAS_SCHEDULED (VC "
            "src/NPU50XX/conversion/pipelines.cpp:57-58)");
    enc.set(m, "MMI_barrier_configuration_stride", 0, kRuleManagedMi);
    enc.set(m, "MMI_inference_feature_cfg", "MMI_DisableDmaSwFifo", 1,
            "FWLM_V1_PAGES (VC src/NPU50XX/conversion/pipelines.cpp:57-58)");
    enc.set(m, "MMI_model_identifier", 0, kRuleManagedMi);
    enc.set(m, "MMI_bootstrap_workitems_count", order.size(), kRuleManagedMi);
    addRela(kMi, 0,
            {mmiBase + enc.regOffset(m, "taskReferenceAddr_MMI_work_item"),
             symbolOf(kWorkItem), kRVpu64, 0});
    addRela(kMi, 0,
            {mmiBase + enc.regOffset(m, "taskReferenceAddr_MMI_task_configs"),
             symbolOf(kBarrier), kRVpu64, 0});
    addRela(kMi, 0,
            {mmiBase + enc.regOffset(m, "taskReferenceAddr_MMI_nnrt_config"),
             symbolOf(kNnrt), kRVpu64, 0});
    mi.insert(mi.end(), m.bytes.begin(), m.bytes.end());
  }
  std::vector<uint8_t> nnrt;
  {
    Desc d = enc.make(DescriptorKind::NnrtConfig, "program.nnrt_config[0]");
    enc.set(d, "NNRTCfg_stack_0", 0x40000000 + 1 * 7168, kRuleNnrt);
    enc.set(d, "NNRTCfg_stack_1", 0x40000000 + 2 * 7168, kRuleNnrt);
    enc.set(d, "NNRTCfg_stack_size", 7168, kRuleNnrt);
    nnrt = d.bytes;
  }

  if (!enc.problem.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), enc.problem);

  // The sections.
  ElfImage image;
  image.sections.resize(3);
  image.sections[0].addralign = 4;
  image.sections[1].name = ".strtab";
  image.sections[1].type = llvm::ELF::SHT_STRTAB;
  image.sections[1].addralign = 4;
  image.sections[2].name = ".symstrtab";
  image.sections[2].type = llvm::ELF::SHT_STRTAB;
  image.sections[2].addralign = 4;
  auto join = [](std::initializer_list<const std::vector<uint8_t> *> parts) {
    std::vector<uint8_t> out;
    for (const auto *p : parts)
      out.insert(out.end(), p->begin(), p->end());
    return out;
  };
  {
    ElfSection s = progbits("MetadataSection", 0, metadata(), 8);
    s.type = kShtNetDesc;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(progbits("buffer.Constant.0.constant",
                                    llvm::ELF::SHF_ALLOC | kShfProcDma,
                                    constantSection(words)));
  image.sections.push_back(
      progbits("program.managedBarrier",
               llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR, barrierData));
  image.sections.push_back(progbits("task.dpu.invariant.0.0",
                                    llvm::ELF::SHF_ALLOC | kShfProcDma,
                                    join({&inv0.bytes, &inv1.bytes})));
  image.sections.push_back(progbits("task.dpu.variant.0.0",
                                    llvm::ELF::SHF_ALLOC | kShfProcDma,
                                    join({&var0.bytes, &var1.bytes})));
  for (const char *name :
       {"task.dma.0.0", "task.dma.0.1", "task.dma.1.0", "task.dma.1.1"})
    image.sections.push_back(progbits(
        name, llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR | kShfProcDma,
        dmaData[name]));
  {
    // NE loader/include/vpux_headers/platform.hpp: ArchKind NPU5010 = 5.
    std::vector<uint8_t> arch(8, 0);
    put(arch, 0, 5, 8);
    ElfSection s =
        progbits("meta.PlatformInfo", 0, serialize({{8, {arch}}}), 8);
    s.type = kShtPlatformInfo;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(
      progbits("program.workItem",
               llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR, workItems));
  {
    // VC src/NPU50XX/dialect/NPUReg50XX/ops/mi_version.cpp: "MIV", the
    // indirect access mode of the 5010 (0), then 11.13.0 (VC src/dialect/
    // VPURegMapped/passes/deduce_dynamic_mapped_inference_version.cpp).
    ElfSection s = progbits("note.MappedInferenceVersion", 0,
                            note("MIV", kNtNpuMpiVersion, {0, 11, 13, 0}), 4);
    s.type = llvm::ELF::SHT_NOTE;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(
      progbits("program.mapped_inference",
               llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR, mi));
  image.sections.push_back(
      progbits("program.nnrt_config",
               llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR, nnrt));
  {
    ElfSection s = progbits("perf.metrics", 0, perfMetrics(), 8);
    s.type = kShtPerfMetrics;
    image.sections.push_back(std::move(s));
  }
  {
    // VC src/dialect/ELF/IR/ops/abi_version.cpp: "GNU", ELF ABI 2.0.0.
    ElfSection s = progbits("note.LoaderABIVersion", 0,
                            note("GNU", kNtGnuAbiTag, {0, 2, 0, 0}), 4);
    s.type = llvm::ELF::SHT_NOTE;
    image.sections.push_back(std::move(s));
  }
  {
    // NE loader/include/vpux_headers/compiler_hash.hpp: a byte vector.
    llvm::StringRef id(kCompilerIdentity);
    std::vector<std::vector<uint8_t>> chars;
    for (char c : id)
      chars.push_back({static_cast<uint8_t>(c)});
    ElfSection s =
        progbits("info.compiler.hash", 0, serialize({{1, chars}}), 8);
    s.type = kShtCompilerHash;
    image.sections.push_back(std::move(s));
  }
  {
    // VC src/backend/export_utils.cpp:16.
    llvm::StringRef text(kCompatibility);
    std::vector<uint8_t> bytes(text.begin(), text.end());
    bytes.push_back(0);
    ElfSection s = progbits("compatibility_string", 0, bytes, 1);
    s.type = kShtCompatibility;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(logical("io.NetworkInput.0", llvm::ELF::SHT_NOBITS,
                                   llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC |
                                       kShfUserInput | kShfProcDma,
                                   plan.inBytes, 64));
  image.sections.push_back(logical("io.NetworkOutput.0", llvm::ELF::SHT_NOBITS,
                                   llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC |
                                       kShfUserOutput | kShfProcDma,
                                   plan.outBytes, 64));
  image.sections.push_back(logical(
      "program.metadata.cmx", kShtCmxMetadata, 0,
      kMaxInvariants * kInvariantBytes + kMaxVariants * kVariantBytes, 1));
  image.sections.push_back(logical(
      "buffer.DDR.0", llvm::ELF::SHT_NOBITS,
      llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC | kShfProcDma, 0, 64));
  image.sections.push_back(
      logical("buffer.CMX_NN.0", kShtCmxWorkspace, 0, plan.cmxEnd, 1));

  // Symbol tables.
  auto sectionSymbol = [&](uint16_t index, uint64_t value, uint64_t size) {
    ElfSymbol sym;
    sym.name = "elfsym." + image.sections[index].name;
    sym.value = value;
    sym.size = size;
    sym.info = llvm::ELF::STT_SECTION;
    sym.shndx = index;
    return sym;
  };
  auto symtab = [&](std::string name, uint64_t flags,
                    std::vector<ElfSymbol> syms) {
    ElfSection s;
    s.name = std::move(name);
    s.type = llvm::ELF::SHT_SYMTAB;
    s.flags = flags;
    s.addralign = 4;
    s.entsize = 24;
    s.link = 2;
    s.info = static_cast<uint32_t>(syms.size() + 1);
    s.symbols = std::move(syms);
    return s;
  };
  image.sections.push_back(symtab("symtab.io.NetworkInput",
                                  kShfJit | kShfUserInput,
                                  {sectionSymbol(kIoIn, 0, plan.inBytes)}));
  image.sections.push_back(symtab("symtab.io.NetworkOutput",
                                  kShfJit | kShfUserOutput,
                                  {sectionSymbol(kIoOut, 0, plan.outBytes)}));
  {
    std::vector<ElfSymbol> syms;
    for (uint16_t index : symbolSections) {
      // CMX-02, CMX-03 (VC src/dialect/ELF/transforms/passes/
      // set_cmx_symbol_value.cpp).
      if (index == kMetaCmx)
        syms.push_back(sectionSymbol(index, kCmxMetadata, kMetadataBytes));
      else if (index == kCmx)
        syms.push_back(sectionSymbol(index, kCmxWorkspace, kCmxUsable));
      else
        syms.push_back(sectionSymbol(index, 0, 0));
    }
    ElfSymbol entry;
    entry.name = "entry";
    entry.info = kSttEntry;
    entry.shndx = kMi;
    syms.push_back(entry);
    image.sections.push_back(symtab("symtab", 0, std::move(syms)));
  }
  const uint16_t symtabIndex[3] = {kSym, kSymIn, kSymOut};
  for (RelaSection &r : relas) {
    ElfSection s;
    const ElfSection &table = image.sections[symtabIndex[r.symtab]];
    s.name = "rela." + image.sections[r.target].name + "." + table.name;
    s.type = llvm::ELF::SHT_RELA;
    // VC src/dialect/ELF/utils/reloc_manager.cpp: the symbol table's
    // flags and SHF_INFO_LINK.
    s.flags = table.flags | llvm::ELF::SHF_INFO_LINK;
    s.addralign = 4;
    s.entsize = 24;
    s.link = symtabIndex[r.symtab];
    s.info = r.target;
    s.relocations = std::move(r.entries);
    image.sections.push_back(std::move(s));
  }
  if (image.sections.size() < kFirstRela)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "the section layout is incomplete");

  auto bytes = writeElf(image);
  if (!bytes)
    return bytes.takeError();
  // ELFW-06: zeros to a 4096 byte boundary.
  bytes->resize(alignUp(bytes->size(), 4096), 0);
  NativeBlob blob;
  blob.bytes = std::move(*bytes);
  blob.trace = std::move(trace);
  return blob;
}

} // namespace

std::string npu::native::refusal(const ConvLayer &l) {
  if (l.inC <= 0 || l.inH <= 0 || l.inW <= 0 || l.outC <= 0 || l.kernelH <= 0 ||
      l.kernelW <= 0)
    return "the convolution has an empty dimension";
  // VC src/dialect/VPU/utils/nce_invariant.cpp:139-142: FP16 needs channels
  // in multiples of 16.
  if (l.inC % 16 != 0)
    return llvm::formatv("input channels {0} are not a multiple of 16, the "
                         "FP16 channel alignment of the DPU",
                         l.inC);
  if (l.outC % 16 != 0)
    return llvm::formatv("output channels {0} are not a multiple of 16, the "
                         "FP16 channel alignment of the DPU",
                         l.outC);
  // adjust_input_shape.cpp:1270: the permute's view needs H*W in
  // multiples of 16.
  if ((l.inH * l.inW) % 16 != 0)
    return llvm::formatv("the input's H*W = {0} is not a multiple of 16, "
                         "which the NCE permute of the NCHW input needs",
                         l.inH * l.inW);
  // VC include/vpux/compiler/NPU50XX/dialect/config/constraints.hpp:19.
  if (l.kernelH > 15 || l.kernelW > 15)
    return llvm::formatv("kernel {0}x{1} is larger than 15, the DPU's limit "
                         "on the 5010",
                         l.kernelH, l.kernelW);
  // VC src/dialect/VPU/utils/nce_invariant.cpp:97-106.
  if (l.strideH < 1 || l.strideH > 8 || l.strideW < 1 || l.strideW > 8)
    return llvm::formatv("stride {0}x{1} is outside [1, 8], the DPU's range",
                         l.strideH, l.strideW);
  // nce_invariant.cpp:39-58.
  if (l.padTop < 0 || l.padBottom < 0 || l.padTop > l.kernelH / 2 ||
      l.padBottom > l.kernelH / 2 || l.padLeft < 0 || l.padRight < 0 ||
      l.padLeft > l.kernelW / 2 || l.padRight > l.kernelW / 2)
    return "a pad is outside [0, kernel / 2], the DPU's range";
  if (l.outH() <= 0 || l.outW() <= 0)
    return "the output is empty";
  if (l.weights.size() != size_t(l.outC * l.inC * l.kernelH * l.kernelW))
    return "the filter does not hold OC*IC*KH*KW values";
  if (!l.bias.empty() && l.bias.size() != size_t(l.outC))
    return "the bias does not hold one value per output channel";
  Plan p = makePlan(l);
  if (p.cmxEnd > kCmxTop)
    return llvm::formatv("the plan needs CMX up to {0} bytes, beyond the {1} "
                         "a tile offers below the profiling reserve "
                         "(CMX-04, CMX-06); a second tile is not written",
                         p.cmxEnd, kCmxTop);
  return "";
}

llvm::Expected<NativeBlob> npu::native::emitConv(const ConvLayer &layer) {
  std::string why = refusal(layer);
  if (!why.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), why);
  return Emitter(layer).run();
}
