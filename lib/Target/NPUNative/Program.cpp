//===- Program.cpp - N4's program writer: networks and tiles ----*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The writer behind Network.h (N4, ADR 0067). Citations follow Emitter.cpp:
// "VC" is src/vpux_compiler of npu_compiler 2504676, "NE" is
// npu_compiler_elf 5f0cf38; IDs are facts of docs/HARDWARE_NOTES.md. The
// shared encoder and constants are Encoding.h's, unchanged from N3.
//
// The plan is the writer's own, and every choice in it is stated where it
// is made. In short, for T tiles and a chain of n convolutions:
//
//  - tile t computes output rows [a_t, b_t): Intel's segmented split
//    (ceil(rows / T) per tile, the remainder on the last) when every band
//    fits the views of the permute and the elementwise add, else the
//    writer's own search (the largest band as small as it can be, then the
//    lexicographically smallest sequence of band heights);
//  - per tile: the input band moved to CMX as NCHW with zero channels up to
//    a multiple of 16, the NCE permute (PLAN-07), the convolutions (the last
//    writing NCHW), and for a residual block a copy of the input rows and
//    the elementwise add (PLAN-15);
//  - one barrier per tensor a tile produces, plus the start barrier, the
//    conversion barrier of an FP32 input and the final barrier; no barrier
//    is reused, so the count must fit the 16 T physical barriers (PLAN-18);
//  - port 0 list 0: the barrier programming, the fetches, the start, the
//    enqueues, the conversion, then the input bands; port 1 list 0: the
//    weights (broadcast to every tile), the zero channels and the second
//    halves of the input bands; lists 1: the output bands in two channel
//    halves, one per port. Only the DMAs between a tile and the network's
//    input or output are split in two, as in N3's plan (PLAN-11 leaves the
//    split to the cost model; the writer does not claim Intel's);
//  - CMX: the constants first, at the same offsets on every tile (so that
//    one DMA broadcasts them), then every tensor in its own range.
//
//===----------------------------------------------------------------------===//

#include "Encoding.h"
#include "NPU/Target/NPUNative/Network.h"

#include <functional>
#include <set>

using namespace npu::native;
using namespace npu::native::detail;

int64_t Network::outC() const {
  if (residual || convs.empty())
    return C;
  return convs.back().outC;
}

int64_t Network::outH() const {
  int64_t h = H;
  for (const NetConv &c : convs)
    h = (h + c.padTop + c.padBottom - c.kernelH) / c.strideH + 1;
  return h;
}

int64_t Network::outW() const {
  int64_t w = W;
  for (const NetConv &c : convs)
    w = (w + c.padLeft + c.padRight - c.kernelW) / c.strideW + 1;
  return w;
}

namespace {

//===----------------------------------------------------------------------===//
// Rules cited more than once.
//===----------------------------------------------------------------------===//

constexpr const char *kRuleTiles =
    "CMX-07, DMA-04, DMA-05: bit 21 + tile selects a tile (VC src/dialect/"
    "VPUMI40XX/utils.cpp:149-159, generateTileMask)";
constexpr const char *kRuleMpe =
    "MPE mode CUBOID_8x16 for every task: the mode an elementwise task must "
    "use (VC src/NPU40XX/dialect/VPUIPDPU/transforms/passes/"
    "expand_dpu_config/expand_dpu_config_invariant_odu.cpp:84-96, NTHW_8) and "
    "N3's plan for a convolution; the mode is the cost model's choice";
constexpr const char *kRuleRelu =
    "PLAN-13: VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:293-316 (LRELU, "
    "slope -0.0, low clamp 0); lower_to_registers.hpp:333-351";
constexpr const char *kRuleFp32Out =
    "PLAN-15: ODU_DTYPE_32BIT for f32 (VC src/dialect/VPUIPDPU/passes/"
    "rewriters/utils.cpp:186-202); PPEFpConvert NONE writes no FP16 clamp "
    "(VC include/vpux/compiler/NPU40XX/dialect/VPUIPDPU/"
    "lower_to_registers.hpp:515-519)";
constexpr const char *kRuleTransfer =
    "PLAN-17: VC src/utils/dma_transaction_utils.cpp:115-175 "
    "(reduceDimsForDma); VC src/dialect/VPUASM/dma_transaction.cpp:84-138";
constexpr const char *kRuleSplit =
    "PLAN-20: a split over height with each tile's input band widened by the "
    "halo (VC src/dialect/VPU/utils/overlap_distribution_utils.cpp:497-670), "
    "the bands of VC src/dialect/VPU/IR/attributes.cpp:600-627 where the "
    "views allow, else the writer's search";
constexpr const char *kRuleNoReuse =
    "the writer's plan: no barrier is reused, so a barrier's id is its "
    "physical id (BAR-02, tb_real_id) and tb_next_same_id is all ones";

constexpr uint32_t kDpuFifoStride = 0x20; // PLAN-01

uint32_t tileMask(unsigned tile) { return uint32_t(1) << (21 + tile); }

/// VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit).
std::pair<uint64_t, uint64_t> reduceWaitMask(uint64_t waitMask) {
  uint64_t group = 0, mask = 0;
  uint64_t g = 1;
  for (uint64_t m = waitMask; m > 0; m >>= 8, ++g) {
    if (m & 0xff) {
      if (group == 0) {
        group = g;
        mask = m & 0xff;
      } else {
        return {0, 0};
      }
    }
  }
  return {group, mask};
}

//===----------------------------------------------------------------------===//
// The plan.
//===----------------------------------------------------------------------===//

/// One convolution of a tile's chain on its bands.
struct ConvStep {
  /// Input band: rows of the input tensor, width, channels (padded).
  int64_t inRows = 0, inW = 0, inZ = 0;
  /// Output band: rows, width, channels (padded).
  int64_t outRows = 0, outW = 0, outZ = 0;
  int64_t padTop = 0, padBottom = 0;
  uint64_t inOff = 0, outOff = 0;
  /// NCHW output (the chain's last convolution) or NHWC.
  bool nchw = false;
};

struct TilePlan {
  /// Rows of the network's output this tile computes.
  int64_t a = 0, b = 0;
  /// Rows of the network's input the first convolution reads.
  int64_t xLo = 0, xHi = 0;
  uint64_t xOff = 0, permOff = 0, resOff = 0, outOff = 0;
  std::vector<ConvStep> steps;
  uint64_t cmxEnd = 0;
};

struct ConvConst {
  /// The fused weight table and weights: in the constant section and in
  /// every tile's CMX (the same offset on every tile).
  uint64_t constOff = 0, cmxOff = 0;
  int64_t inZ = 0, outZ = 0;
  uint64_t tableBytes = 0, stepBytes = 0, weightsBytes = 0;
};

struct Plan {
  unsigned tiles = 1;
  int64_t C = 0, Cp = 0, H = 0, W = 0;
  int64_t outC = 0, outH = 0, outW = 0;
  uint64_t inElem = 2, outElem = 2;
  uint64_t inBytes = 0, outBytes = 0;
  /// The FP16 copy of an FP32 input in DDR.
  uint64_t ddrBytes = 0;
  std::vector<ConvConst> convs;
  /// The zero channels, in the constant section.
  uint64_t zeroConst = 0, zeroBytes = 0;
  uint64_t enqConst = 0, barConst = 0, constBytes = 0;
  std::vector<TilePlan> tile;
  /// Tasks per tile: the permute, the convolutions and the add.
  unsigned dpuTasks = 0;
  std::string problem;
};

/// The bands of one tile for output rows [a, b): false when a view does
/// not hold.
bool bands(const Network &n, int64_t a, int64_t b, TilePlan &t,
           std::string &why) {
  t.a = a;
  t.b = b;
  t.steps.assign(n.convs.size(), {});
  // Backwards through the chain (stride 1, PLAN-20): the rows a
  // convolution's output band needs, clipped to its input.
  int64_t lo = a, hi = b;
  std::vector<int64_t> heights(n.convs.size() + 1, n.H);
  std::vector<int64_t> widths(n.convs.size() + 1, n.W);
  for (size_t i = 0; i < n.convs.size(); ++i) {
    const NetConv &c = n.convs[i];
    heights[i + 1] = heights[i] + c.padTop + c.padBottom - c.kernelH + 1;
    widths[i + 1] = widths[i] + c.padLeft + c.padRight - c.kernelW + 1;
  }
  for (size_t k = n.convs.size(); k-- > 0;) {
    const NetConv &c = n.convs[k];
    const int64_t need = lo - c.padTop;
    const int64_t needEnd = hi - 1 - c.padTop + c.kernelH;
    ConvStep &s = t.steps[k];
    s.outRows = hi - lo;
    s.outW = widths[k + 1];
    s.inW = widths[k];
    const int64_t inLo = std::max<int64_t>(0, need);
    const int64_t inHi = std::min<int64_t>(heights[k], needEnd);
    s.padTop = inLo - need;
    s.padBottom = needEnd - inHi;
    s.inRows = inHi - inLo;
    lo = inLo;
    hi = inHi;
  }
  t.xLo = lo;
  t.xHi = hi;
  // The NCE permute's view (PLAN-07): rows * W a multiple of 16.
  if (((t.xHi - t.xLo) * n.W) % 16 != 0) {
    why = llvm::formatv("an input band of {0} rows of {1}", t.xHi - t.xLo, n.W)
              .str();
    return false;
  }
  // The elementwise add's view (PLAN-15): the same for the output band.
  if (n.residual && ((b - a) * n.W) % 16 != 0) {
    why = llvm::formatv("an output band of {0} rows of {1}", b - a, n.W).str();
    return false;
  }
  return true;
}

uint64_t tileLayout(const Network &n, Plan &p, TilePlan &t, uint64_t constEnd) {
  uint64_t at = constEnd;
  auto take = [&](uint64_t bytes) {
    const uint64_t off = alignUp(at, kCmxAlignment);
    at = off + bytes;
    return off;
  };
  const int64_t xRows = t.xHi - t.xLo;
  const uint64_t xBytes = uint64_t(p.Cp * xRows * n.W) * 2;
  t.xOff = take(xBytes);
  t.permOff = take(xBytes);
  uint64_t in = t.permOff;
  int64_t inZ = p.Cp;
  for (size_t i = 0; i < n.convs.size(); ++i) {
    ConvStep &s = t.steps[i];
    s.inZ = inZ;
    s.outZ = int64_t(alignUp(uint64_t(n.convs[i].outC), 16));
    s.inOff = in;
    s.nchw = i + 1 == n.convs.size();
    s.outOff = take(uint64_t(s.outZ * s.outRows * s.outW) * 2);
    in = s.outOff;
    inZ = s.outZ;
  }
  if (n.residual) {
    const int64_t rows = t.b - t.a;
    t.resOff = take(uint64_t(n.C * rows * n.W) * 2);
    t.outOff = take(uint64_t(n.C * rows * n.W) * p.outElem);
  } else {
    t.outOff = t.steps.back().outOff;
  }
  return at;
}

Plan makePlan(const Network &n, unsigned tiles) {
  Plan p;
  p.tiles = tiles;
  p.C = n.C;
  p.Cp = int64_t(alignUp(uint64_t(n.C), 16));
  p.H = n.H;
  p.W = n.W;
  p.outC = n.outC();
  p.outH = n.outH();
  p.outW = n.outW();
  p.inElem = n.f32Input ? 4 : 2;
  p.outElem = n.f32Output ? 4 : 2;
  p.inBytes = uint64_t(n.C * n.H * n.W) * p.inElem;
  p.outBytes = uint64_t(p.outC * p.outH * p.outW) * p.outElem;
  p.ddrBytes = n.f32Input ? uint64_t(n.C * n.H * n.W) * 2 : 0;
  p.dpuTasks = 1 + unsigned(n.convs.size()) + (n.residual ? 1 : 0);

  // The constant section: one enqueue word per tile, each 64 byte aligned,
  // then the barrier configuration words (16 T barriers, PLAN-18), then the
  // planner's constants (the reference plans: enqueue words at 0, 64, 128,
  // the barrier words after them, the weights after those).
  p.enqConst = 0;
  p.barConst = 64 * uint64_t(tiles);
  uint64_t c = p.barConst + kBarriersPerTile * tiles * kBarrierFifoDepth * 4;
  uint64_t cmx = kCmxFirstFree;
  int64_t inZ = p.Cp;
  for (const NetConv &conv : n.convs) {
    ConvConst k;
    k.inZ = inZ;
    k.outZ = int64_t(alignUp(uint64_t(conv.outC), 16));
    k.tableBytes = uint64_t(k.outZ) * 16;
    k.stepBytes = uint64_t(k.inZ * conv.kernelH * conv.kernelW) * 2;
    k.weightsBytes = uint64_t(k.outZ) * k.stepBytes;
    k.constOff = alignUp(c, 64);
    c = k.constOff + k.tableBytes + k.weightsBytes;
    k.cmxOff = alignUp(cmx, kCmxAlignment);
    cmx = k.cmxOff + k.tableBytes + k.weightsBytes;
    p.convs.push_back(k);
    inZ = k.outZ;
  }
  const uint64_t constEnd = cmx;

  // The bands: as even as the views allow (PLAN-20).
  const int64_t rows = n.residual ? n.H : p.outH;
  std::string why;
  bool found = false;
  std::vector<TilePlan> best;
  const int64_t T = tiles;
  // First the split of VC src/dialect/VPU/IR/attributes.cpp:600-627
  // (splitSegmentedShape): ceil(rows / T) rows on each tile but the last,
  // the remainder on the last.
  {
    const int64_t first = (rows + T - 1) / T;
    const int64_t last = rows - first * (T - 1);
    if (last >= 1) {
      std::vector<TilePlan> trial(T);
      bool ok = true;
      for (int64_t i = 0; i < T && ok; ++i)
        ok = bands(n, first * i, i + 1 == T ? rows : first * (i + 1), trial[i],
                   why);
      if (ok) {
        best = std::move(trial);
        found = true;
      }
    }
  }
  // Else the writer's own search: the largest band as small as the views
  // allow, then the lexicographically smallest sequence of heights.
  for (int64_t largest = (rows + T - 1) / T; largest <= rows && !found;
       ++largest) {
    // Band heights h_0..h_{T-1} in [1, largest], summing to rows, in
    // lexicographic order.
    std::vector<int64_t> h(T, 1);
    std::function<bool(int64_t, int64_t)> fill = [&](int64_t k,
                                                     int64_t left) -> bool {
      if (k == T - 1) {
        if (left < 1 || left > largest)
          return false;
        h[k] = left;
        std::vector<TilePlan> trial(T);
        int64_t a = 0;
        for (int64_t i = 0; i < T; ++i) {
          if (!bands(n, a, a + h[i], trial[i], why))
            return false;
          a += h[i];
        }
        best = std::move(trial);
        return true;
      }
      for (int64_t v = 1; v <= largest && v <= left - (T - 1 - k); ++v) {
        h[k] = v;
        if (fill(k + 1, left - v))
          return true;
      }
      return false;
    };
    found = fill(0, rows);
  }
  if (rows < T) {
    p.problem = llvm::formatv("{0} rows cannot be split over {1} tiles, as "
                              "every tile computes one row at least",
                              rows, tiles)
                    .str();
    return p;
  }
  if (!found) {
    p.problem =
        llvm::formatv("no split of {0} rows over {1} tile(s) gives every "
                      "tile bands that the NCE permute's view and the "
                      "elementwise add's view hold (rows times {2} a multiple "
                      "of 16; the last tried has {3})",
                      rows, tiles, n.W, why)
            .str();
    return p;
  }
  p.tile = std::move(best);
  for (TilePlan &t : p.tile)
    t.cmxEnd = tileLayout(n, p, t, constEnd);

  // The zero channels: enough for the tallest input band.
  if (p.Cp != p.C) {
    int64_t tallest = 0;
    for (const TilePlan &t : p.tile)
      tallest = std::max(tallest, t.xHi - t.xLo);
    p.zeroBytes = uint64_t((p.Cp - p.C) * tallest * n.W) * 2;
    p.zeroConst = alignUp(c, 64);
    c = p.zeroConst + p.zeroBytes;
  }
  p.constBytes = c;
  return p;
}

//===----------------------------------------------------------------------===//
// The task graph.
//===----------------------------------------------------------------------===//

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

/// One side of a transfer: `count` chunks of `width` bytes, `stride` apart.
struct Side {
  uint64_t width = 0, count = 1, stride = 0;
};

struct Dma {
  std::string name;
  Loc src;
  uint64_t srcOffset = 0;
  /// The source's tile, for a CMX source or a task section.
  unsigned srcTile = 0;
  Loc dst;
  uint64_t dstOffset = 0;
  std::vector<unsigned> dstTiles;
  /// Described by a descriptor attribute (DMA-03): the barrier programming
  /// and the enqueues.
  bool descriptor = false;
  uint64_t len = 0, srcWidth = 0, srcStride = 0, dstWidth = 0, dstStride = 0;
  /// A transaction (PLAN-17).
  Side s, d;
  bool conversion = false;
  bool outOfOrder = false;
  bool msc = false;
  std::vector<unsigned> waits, updates;
};

/// A contiguous side of `bytes`.
Side whole(uint64_t bytes) { return {bytes, 1, bytes}; }

/// A band of `rows` rows of `channels` channels of an NCHW tensor of
/// `height` rows and `width` columns, `elem` bytes an element; contiguous
/// when the band is the whole height or one channel (PLAN-17 merges it).
Side band(int64_t channels, int64_t rows, int64_t height, int64_t width,
          uint64_t elem) {
  const uint64_t chunk = uint64_t(rows * width) * elem;
  const uint64_t stride = uint64_t(height * width) * elem;
  if (rows == height || channels == 1)
    return whole(chunk * uint64_t(channels));
  return {chunk, uint64_t(channels), stride};
}

enum class DpuKind { Permute, Conv, Eltwise };

struct Dpu {
  DpuKind kind;
  unsigned conv = 0;
  int64_t inX = 0, inY = 0, inZ = 0;
  int64_t outX = 0, outY = 0, outZ = 0;
  uint64_t inOff = 0, in2Off = 0, outOff = 0;
  int64_t padTop = 0, padBottom = 0;
  bool nchw = false, superdense = false, relu = false, f32 = false;
  unsigned wait = 0, post = 0;
};

struct Graph {
  /// [port][list].
  std::array<std::array<std::vector<Dma>, 2>, 2> lists;
  std::vector<std::vector<Dpu>> dpus;
  unsigned barriers = 0, finalBarrier = 0;
  std::vector<uint32_t> producers, consumers;
};

Graph makeGraph(const Network &n, const Plan &p) {
  Graph g;
  const unsigned T = p.tiles;
  auto barrier = [&]() { return g.barriers++; };
  const unsigned start = barrier();
  const unsigned converted = n.f32Input ? barrier() : 0;
  struct TileBarriers {
    unsigned in, perm, elt = 0;
    std::vector<unsigned> conv;
  };
  std::vector<TileBarriers> tb(T);
  for (unsigned t = 0; t < T; ++t) {
    tb[t].in = barrier();
    tb[t].perm = barrier();
    for (size_t i = 0; i < n.convs.size(); ++i)
      tb[t].conv.push_back(barrier());
    if (n.residual)
      tb[t].elt = barrier();
  }
  g.finalBarrier = barrier();

  auto &l00 = g.lists[0][0];
  auto &l01 = g.lists[0][1];
  auto &l10 = g.lists[1][0];
  auto &l11 = g.lists[1][1];

  // The barrier programming DMA (PLAN-02, PLAN-18): every physical barrier
  // of the program, 16 bytes each, to the barrier FIFO.
  Dma prog{"program barriers", Loc::Constant, p.barConst, 0,
           Loc::Register,      kBarrierFifo};
  prog.descriptor = true;
  prog.len = kBarriersPerTile * T * kBarrierFifoDepth * 4;
  prog.srcWidth = prog.len;
  prog.dstWidth = 16;
  prog.dstStride = 32;
  l00.push_back(prog);

  // The fetches (PLAN-04, PLAN-12): each tile's group of invariants and of
  // variants to its metadata range, out of order as in N3's plan.
  const uint64_t n_ = p.dpuTasks;
  const uint64_t invSlot0 = kMaxInvariants / 2 - n_;
  const uint64_t varSlot0 = kMaxVariants / 2 - n_;
  for (unsigned t = 0; t < T; ++t) {
    Dma inv{llvm::formatv("fetch invariants tile {0}", t).str(),
            Loc::TaskInvariants,
            0,
            t,
            Loc::MetadataCmx,
            invSlot0 * kInvariantBytes,
            {t}};
    inv.s = inv.d = whole(n_ * kInvariantBytes);
    inv.outOfOrder = true;
    l00.push_back(inv);
    Dma var{llvm::formatv("fetch variants tile {0}", t).str(),
            Loc::TaskVariants,
            0,
            t,
            Loc::MetadataCmx,
            kMaxInvariants * kInvariantBytes + varSlot0 * kVariantBytes,
            {t}};
    var.s = var.d = whole(n_ * kVariantBytes);
    var.outOfOrder = true;
    l00.push_back(var);
  }
  // The start: a DMA that moves nothing and signals the start barrier
  // (DMA-07).
  Dma sync{"synchronise", Loc::Ddr, 0, 0, Loc::Ddr, 0};
  sync.s = sync.d = Side{0, 1, 0};
  sync.outOfOrder = true;
  sync.updates = {start};
  l00.push_back(sync);
  // The enqueues (PLAN-05, PLAN-12): one word to each tile's DPU FIFO, each
  // waiting for the start.
  for (unsigned t = 0; t < T; ++t) {
    Dma enq{llvm::formatv("enqueue DPU tile {0}", t).str(),
            Loc::Constant,
            p.enqConst + 64 * t,
            0,
            Loc::Register,
            kDpuFifo + kDpuFifoStride * t};
    enq.descriptor = true;
    enq.len = enq.srcWidth = enq.dstWidth = 4;
    enq.waits = {start};
    l00.push_back(enq);
  }
  // The FP32 input converted to an FP16 copy in DDR (PLAN-16).
  if (n.f32Input) {
    Dma cvt{"convert input", Loc::Input, 0, 0, Loc::Ddr, 0};
    cvt.s = whole(p.inBytes);
    cvt.d = whole(p.ddrBytes);
    cvt.conversion = true;
    cvt.updates = {converted};
    l00.push_back(cvt);
  }
  const Loc source = n.f32Input ? Loc::Ddr : Loc::Input;

  // The weights, broadcast to every tile; the first DMA of port 1 waits for
  // the start, so that no barrier is signalled before it is programmed.
  std::vector<unsigned> allTiles;
  std::vector<unsigned> allIn;
  for (unsigned t = 0; t < T; ++t) {
    allTiles.push_back(t);
    allIn.push_back(tb[t].in);
  }
  for (size_t i = 0; i < p.convs.size(); ++i) {
    const ConvConst &k = p.convs[i];
    Dma w{llvm::formatv("weights {0}", i).str(),
          Loc::Constant,
          k.constOff,
          0,
          Loc::Cmx,
          k.cmxOff,
          allTiles};
    w.s = w.d = whole(k.tableBytes + k.weightsBytes);
    if (i == 0)
      w.waits = {start};
    w.updates = allIn;
    l10.push_back(w);
  }

  for (unsigned t = 0; t < T; ++t) {
    const TilePlan &tp = p.tile[t];
    const int64_t xRows = tp.xHi - tp.xLo;
    const uint64_t rowOff = uint64_t(tp.xLo * n.W) * 2;
    // The input band (NCHW, real channels).
    if (n.f32Input) {
      Dma x{llvm::formatv("input band tile {0}", t).str(),
            source,
            rowOff,
            0,
            Loc::Cmx,
            tp.xOff,
            {t}};
      x.s = band(n.C, xRows, n.H, n.W, 2);
      x.d = whole(uint64_t(n.C * xRows * n.W) * 2);
      x.waits = {converted};
      x.updates = {tb[t].in};
      l00.push_back(x);
    } else {
      // Split in two along C, one half per port (N3's plan).
      const int64_t c0 = n.C >= 2 ? n.C / 2 : n.C;
      const int64_t parts[2][2] = {{0, c0}, {c0, n.C}};
      for (int half = 0; half < 2; ++half) {
        const int64_t lo = parts[half][0], hi = parts[half][1];
        if (hi <= lo)
          continue;
        Dma x{llvm::formatv("input band tile {0} half {1}", t, half).str(),
              source,
              uint64_t(lo * n.H * n.W) * 2 + rowOff,
              0,
              Loc::Cmx,
              tp.xOff + uint64_t(lo * xRows * n.W) * 2,
              {t}};
        x.s = band(hi - lo, xRows, n.H, n.W, 2);
        x.d = whole(uint64_t((hi - lo) * xRows * n.W) * 2);
        x.updates = {tb[t].in};
        (half == 0 ? l00 : l10).push_back(x);
      }
    }
    // The zero channels up to a multiple of 16.
    if (p.Cp != p.C) {
      Dma z{llvm::formatv("zero channels tile {0}", t).str(),
            Loc::Constant,
            p.zeroConst,
            0,
            Loc::Cmx,
            tp.xOff + uint64_t(n.C * xRows * n.W) * 2,
            {t}};
      z.s = z.d = whole(uint64_t((p.Cp - p.C) * xRows * n.W) * 2);
      z.updates = {tb[t].in};
      l10.push_back(z);
    }
    // The residual: the input rows of the output band.
    if (n.residual) {
      const int64_t rows = tp.b - tp.a;
      Dma r{llvm::formatv("residual rows tile {0}", t).str(),
            source,
            uint64_t(tp.a * n.W) * 2,
            0,
            Loc::Cmx,
            tp.resOff,
            {t}};
      r.s = band(n.C, rows, n.H, n.W, 2);
      r.d = whole(uint64_t(n.C * rows * n.W) * 2);
      if (n.f32Input)
        r.waits = {converted};
      r.updates = {tb[t].in};
      l00.push_back(r);
    }
  }

  // The output bands, in two channel halves, one per port; a DMA from CMX
  // to DDR sets the AXI user bits (msc).
  for (unsigned t = 0; t < T; ++t) {
    const TilePlan &tp = p.tile[t];
    const int64_t rows = tp.b - tp.a;
    const unsigned last = n.residual ? tb[t].elt : tb[t].conv.back();
    const int64_t c0 = p.outC >= 2 ? p.outC / 2 : p.outC;
    const int64_t parts[2][2] = {{0, c0}, {c0, p.outC}};
    for (int half = 0; half < 2; ++half) {
      const int64_t lo = parts[half][0], hi = parts[half][1];
      if (hi <= lo)
        continue;
      Dma o{llvm::formatv("output band tile {0} half {1}", t, half).str(),
            Loc::Cmx,
            tp.outOff + uint64_t(lo * rows * p.outW) * p.outElem,
            t,
            Loc::Output,
            uint64_t((lo * p.outH + tp.a) * p.outW) * p.outElem};
      o.s = whole(uint64_t((hi - lo) * rows * p.outW) * p.outElem);
      o.d = band(hi - lo, rows, p.outH, p.outW, p.outElem);
      o.msc = true;
      o.waits = {last};
      o.updates = {g.finalBarrier};
      (half == 0 ? l01 : l11).push_back(o);
    }
  }

  // The DPU tasks of each tile.
  g.dpus.resize(T);
  for (unsigned t = 0; t < T; ++t) {
    const TilePlan &tp = p.tile[t];
    const int64_t xRows = tp.xHi - tp.xLo;
    Dpu perm{DpuKind::Permute};
    perm.inX = perm.outX = xRows * n.W / 16;
    perm.inY = perm.outY = p.Cp;
    perm.inZ = perm.outZ = 16;
    perm.inOff = perm.in2Off = tp.xOff;
    perm.outOff = tp.permOff;
    perm.wait = tb[t].in;
    perm.post = tb[t].perm;
    g.dpus[t].push_back(perm);
    unsigned prev = tb[t].perm;
    for (size_t i = 0; i < n.convs.size(); ++i) {
      const ConvStep &s = tp.steps[i];
      Dpu c{DpuKind::Conv};
      c.conv = unsigned(i);
      c.inX = s.inW;
      c.inY = s.inRows;
      c.inZ = s.inZ;
      c.outX = s.outW;
      c.outY = s.outRows;
      c.outZ = s.outZ;
      c.inOff = s.inOff;
      c.outOff = s.outOff;
      c.padTop = s.padTop;
      c.padBottom = s.padBottom;
      c.nchw = s.nchw;
      // PLAN-08: an NCHW output whose rows are not a multiple of 16.
      c.superdense = s.nchw && s.outW % 16 != 0;
      c.relu = n.convs[i].relu;
      c.wait = prev;
      c.post = tb[t].conv[i];
      prev = c.post;
      g.dpus[t].push_back(c);
    }
    if (n.residual) {
      const int64_t rows = tp.b - tp.a;
      Dpu e{DpuKind::Eltwise};
      e.inX = e.outX = rows * n.W / 16;
      e.inY = e.outY = n.C;
      e.inZ = e.outZ = 16;
      e.inOff = tp.resOff;
      e.in2Off = tp.steps.back().outOff;
      e.outOff = tp.outOff;
      e.relu = n.residualRelu;
      e.f32 = n.f32Output;
      e.wait = prev;
      e.post = tb[t].elt;
      g.dpus[t].push_back(e);
    }
  }

  // Producer and consumer counts: one per task that signals or waits.
  g.producers.assign(g.barriers, 0);
  g.consumers.assign(g.barriers, 0);
  for (auto &port : g.lists)
    for (auto &list : port)
      for (const Dma &d : list) {
        for (unsigned b : d.updates)
          ++g.producers[b];
        for (unsigned b : d.waits)
          ++g.consumers[b];
      }
  for (auto &tile : g.dpus)
    for (const Dpu &d : tile) {
      ++g.producers[d.post];
      ++g.consumers[d.wait];
    }
  return g;
}

//===----------------------------------------------------------------------===//
// The writer.
//===----------------------------------------------------------------------===//

class Writer {
public:
  Writer(const Network &n, const Plan &p, const Graph &g)
      : n(n), p(p), g(g), enc(trace) {}

  llvm::Expected<NativeBlob> run();

private:
  const Network &n;
  const Plan &p;
  const Graph &g;
  std::vector<TraceEntry> trace;
  Encoder enc;

  void rule(std::string where, uint64_t value, std::string why) {
    trace.push_back({std::move(where), value, std::move(why)});
  }

  std::vector<uint8_t> constantSection();
  Desc invariant(unsigned tile, unsigned index, const Dpu &d);
  Desc variant(unsigned tile, unsigned index, const Dpu &d, bool last);
  void ppe(Desc &d, const Dpu &task);
  std::vector<uint8_t> metadata();
  std::vector<uint8_t> perfMetrics();

  uint64_t invSlot(unsigned index) const {
    return kMaxInvariants / 2 - p.dpuTasks + index;
  }
  uint64_t varSlot(unsigned index) const {
    return kMaxVariants / 2 - p.dpuTasks + index;
  }
  uint64_t invAddress(unsigned index) const {
    return kCmxMetadata + invSlot(index) * kInvariantBytes;
  }
  uint64_t varAddress(unsigned index) const {
    return kCmxMetadata + kMaxInvariants * kInvariantBytes +
           varSlot(index) * kVariantBytes;
  }
};

std::vector<uint8_t> Writer::constantSection() {
  std::vector<uint8_t> out(p.constBytes, 0);
  // The enqueue words: the first variant's CMX offset in 32 byte units, the
  // same on every tile (PLAN-05, PLAN-12).
  const uint64_t payload = (kMaxInvariants * kInvariantBytes +
                            varSlot(0) * kVariantBytes + kStackFrames) >>
                           5;
  for (unsigned t = 0; t < p.tiles; ++t) {
    put(out, p.enqConst + 64 * t, payload, 4);
    rule(llvm::formatv("buffer.Constant.0.constant enqueue tile {0}", t).str(),
         payload,
         "PLAN-05: VC src/dialect/VPUMI40XX/passes/"
         "update_enqueue_dma_input_and_output.cpp (descriptorOffsetInCMX)");
  }
  // The barrier configuration words (PLAN-03), one per barrier, the rest of
  // the 16 T barriers zero.
  for (unsigned b = 0; b < g.barriers; ++b) {
    uint32_t pCount = g.producers[b], pInt = 0, cCount = g.consumers[b];
    if (b == g.finalBarrier) {
      cCount += 1;
      pInt = 1;
    }
    const uint32_t word = pCount | (pInt << 8) | (cCount << 16);
    put(out, p.barConst + b * kBarrierFifoDepth * 4, word, 4);
    rule(llvm::formatv("buffer.Constant.0.constant barrier {0}", b).str(), word,
         "PLAN-03: VC src/dialect/VPUMI40XX/passes/"
         "add_barrier_configuration_ops.cpp (combineDescValues; FIFO depth "
         "4)");
  }
  // The fused weight table and weights of each convolution (PLAN-06),
  // padded to multiples of 16 channels with zero weights; the scale is the
  // channel multiply when there is one (PLAN-14).
  for (size_t i = 0; i < n.convs.size(); ++i) {
    const NetConv &c = n.convs[i];
    const ConvConst &k = p.convs[i];
    const uint64_t weightsCmx = k.cmxOff + k.tableBytes;
    for (int64_t o = 0; o < k.outZ; ++o) {
      const uint64_t at = k.constOff + uint64_t(o) * 16;
      const bool real = o < c.outC;
      const float scale =
          real && !c.scale.empty() ? halfToFloat(c.scale[o]) : 1.0f;
      const float bias =
          real && !c.bias.empty() ? halfToFloat(c.bias[o]) : 0.0f;
      put(out, at, weightsCmx + uint64_t(o) * k.stepBytes, 4);
      put(out, at + 4, 0xFFFFFF, 4);
      put(out, at + 8, floatBits(scale), 4);
      put(out, at + 12, floatBits(bias), 4);
    }
    rule(llvm::formatv("buffer.Constant.0.constant weight table {0}", i).str(),
         uint64_t(k.outZ),
         "PLAN-06: weights pointer, 0xFFFFFF, scale (1.0, or the channel "
         "multiply, PLAN-14), bias per output channel");
    uint64_t at = k.constOff + k.tableBytes;
    for (int64_t o = 0; o < k.outZ; ++o)
      for (int64_t y = 0; y < c.kernelH; ++y)
        for (int64_t x = 0; x < c.kernelW; ++x)
          for (int64_t ch = 0; ch < k.inZ; ++ch) {
            uint16_t v = 0;
            if (o < c.outC && ch < c.inC)
              v = c.weights[((o * c.inC + ch) * c.kernelH + y) * c.kernelW + x];
            put(out, at, v, 2);
            at += 2;
          }
    rule(llvm::formatv("buffer.Constant.0.constant weights {0}", i).str(),
         k.weightsBytes,
         "OHWI, the NHWC filter layout; channels past the layer's are zero "
         "(the padding to the DPU's FP16 alignment of 16, VC src/dialect/VPU/"
         "utils/nce_invariant.cpp:139-142)");
  }
  if (p.zeroBytes)
    rule("buffer.Constant.0.constant zero channels", p.zeroBytes,
         "zeros for the input channels past C up to a multiple of 16, so that "
         "the padded weights multiply zeros (no NaN from stale CMX)");
  return out;
}

void Writer::ppe(Desc &d, const Dpu &task) {
  // The PPE of an FP16 task (N3's ppeTail; lower_to_registers.hpp), with a
  // ReLU (PLAN-13) or an FP32 output (PLAN-15) where the task has one.
  enc.set(d, "ppe_fp_cfg", "ppe_fp_bypass", 0, kRuleLower40);
  enc.set(d, "ppe_misc", "ppe_mode", 1, kRuleLower40);
  enc.set(d, "ppe_misc", "ppe_sb_dtype", 2, kRuleLower40);
  enc.set(d, "ppe_lut_ptr", "ppe_lut_ptr_force", 0, kRuleLower40);
  enc.set(d, "ppe_fp_cfg", "ppe_fp_prelu_en", 1, kRuleLower40);
  if (task.relu) {
    enc.setFloat(d, "ppe_fp_prelu", "ppe_fp_prelu", -0.0f, kRuleRelu);
    enc.setFloat(d, "ppe_scale_hclamp", "ppe_fp_scale_hclamp",
                 std::numeric_limits<float>::max(), kRuleRelu);
    enc.setFloat(d, "ppe_scale_lclamp", "ppe_fp_scale_lclamp", 0.0f, kRuleRelu);
  } else {
    enc.setFloat(d, "ppe_fp_prelu", "ppe_fp_prelu", 1.0f, kRuleLower40);
    enc.setFloat(d, "ppe_scale_hclamp", "ppe_fp_scale_hclamp",
                 std::numeric_limits<float>::max(), kRuleLower40);
    enc.setFloat(d, "ppe_scale_lclamp", "ppe_fp_scale_lclamp",
                 std::numeric_limits<float>::lowest(), kRuleLower40);
  }
  if (task.f32) {
    enc.set(d, "ppe_fp_cfg", "ppe_fp_convert", 0, kRuleFp32Out);
  } else {
    enc.set(d, "ppe_fp_cfg", "ppe_fp_convert", 1, kRuleLower40);
    enc.set(d, "ppe_misc", "ppe_fp16_clamp", 1, kRuleLower40);
  }
  enc.set(d, "ppe_cfg", "ppe_g8_bias_c", 0, kRuleLower40);
}

Desc Writer::invariant(unsigned tile, unsigned index, const Dpu &t) {
  Desc d = enc.make(
      DescriptorKind::DpuInvariant,
      llvm::formatv("task.dpu.invariant.{0}.0[{1}]", tile, index).str());
  // Defaults (N3's invariantCommon).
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
  enc.set(d, "odu_cfg", "wcb_bypass", 0, kRuleInvOdu);
  enc.set(d, "z_config", "addr_format_sel", 1, kRuleInvOdu);
  enc.set(d, "kernel_pad_cfg", "rst_ctxt", 1, kRuleInvOdu);
  enc.set(d, "base_offset_a", 0x200, kRuleInvOdu);
  enc.setFloat(d, "ppe_scale_hclamp", "ppe_fp_scale_hclamp",
               std::numeric_limits<float>::max(), kRuleInvPpeClamp);
  enc.setFloat(d, "ppe_scale_lclamp", "ppe_fp_scale_lclamp",
               std::numeric_limits<float>::lowest(), kRuleInvPpeClamp);

  // IDU.
  enc.set(d, "tensor_size0", "tensor_size_x", t.inX, kRuleLower40);
  enc.set(d, "tensor_size0", "tensor_size_y", t.inY, kRuleLower40);
  enc.set(d, "tensor_size1", "tensor_size_z", t.inZ, kRuleLower40);
  enc.set(d, "tensor_mode", "amode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "act_dense", 1, kRuleLower40);
  enc.set(d, "tensor_mode", "wmode", 0, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_dense", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "wt_plt_cfg", 0, kRuleLower40);
  const bool conv = t.kind == DpuKind::Conv;
  const NetConv *c = conv ? &n.convs[t.conv] : nullptr;
  enc.set(d, "kernel_pad_cfg", "kernel_x", conv ? c->kernelW : 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "kernel_y", conv ? c->kernelH : 1, kRuleLower40);
  // Stride 1 (the writer refuses others): stride minus one is 0.
  enc.set(d, "tensor_mode", "stride", 0, kRuleLower40);
  enc.set(d, "tensor_mode", "workload_operation", 0, kRuleLower40);
  enc.set(d, "tensor_mode", "zm_input", 1, kRuleLower40);
  enc.set(d, "kernel_pad_cfg", "dynamic_bw_en", 1, kRuleLower40);
  if (!conv) {
    // An elementwise add (the permute adds its input to itself, PLAN-07;
    // the residual adds two tensors, PLAN-15).
    enc.set(d, "elops_wload", "elop_wload", 1, kRuleLower40);
    enc.set(d, "elop_scale", "elop_scale_a", 1, kRuleLower40);
    enc.set(d, "elop_scale", "elop_scale_b", 1, kRuleLower40);
    enc.set(d, "elops_wload", "elop_operation", 0,
            "VC include/vpux/compiler/NPU50XX/dialect/VPUIPDPU/"
            "lower_to_registers.hpp:239-241 writes the eltwise type; ADD is 0 "
            "(VC tblgen/vpux/compiler/dialect/VPU/attributes.td:161)");
    // A static scale and bias: halved for the permute (VC src/NPU50XX/
    // dialect/VPU/impl/ppe_factory.cpp:574-579), 1.0 for an add.
    enc.set(d, "ppe_scale_ctrl", "ppe_fp_scale_override", 1, kRuleLower40);
    enc.setFloat(d, "ppe_fp_bias", "ppe_fp_bias", 0.0f, kRuleLower40);
    if (t.kind == DpuKind::Permute)
      enc.setFloat(d, "ppe_fp_scale", "ppe_fp_scale", 0.5f,
                   "VC src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp:574-579");
    else
      enc.setFloat(d, "ppe_fp_scale", "ppe_fp_scale", 1.0f,
                   "PLAN-15: the static scale 1.0 of an elementwise add");
  } else {
    // Scale and bias from the weight table (PLAN-06, PLAN-14).
    enc.set(d, "ppe_scale_ctrl", "ppe_fp_scale_override", 0, kRuleLower40);
  }
  ppe(d, t);

  // ODU.
  enc.set(d, "te_dim1", "te_dim_x", t.outX - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_y", t.outY - 1, kRuleLower40);
  enc.set(d, "te_dim0", "te_dim_z", t.outZ - 1, kRuleLower40);
  enc.set(d, "odu_cfg", "nthw", 2, kRuleMpe);
  // ODUPermuteDataMode (VC tblgen/vpux/compiler/dialect/VPUIPDPU/
  // attributes.td): PERMUTE_YZX 2 for the permute's NWCH output, PERMUTE_XYZ
  // 5 for NCHW, PERMUTE_ZXY 0 for NHWC.
  const uint64_t permutation =
      t.kind == DpuKind::Permute ? 2 : (t.nchw ? 5 : 0);
  enc.set(d, "odu_cfg", "permutation", permutation,
          "VC src/NPU40XX/dialect/VPUIPDPU/transforms/passes/"
          "expand_dpu_config/expand_dpu_config_invariant_odu.cpp "
          "(configurePermuteMode)");
  enc.set(d, "odu_cfg", "dtype", t.f32 ? 5 : 4,
          t.f32 ? kRuleFp32Out
                : "ODU_DTYPE_16BIT (VC src/dialect/VPUIPDPU/passes/rewriters/"
                  "utils.cpp:186-202)");
  enc.set(d, "odu_cfg", "write_ac", 1, kRuleLower40);
  if (t.superdense)
    enc.set(d, "odu_cfg", "mode", 1,
            "PLAN-08: VC src/dialect/VPU/utils/nce_sparsity.cpp:443-451");

  // Barriers (BAR-05): one wait, one post.
  enc.set(d, "barriers_wait_mask_lo_", maskOf({t.wait}), kRuleBarrierMask);
  enc.set(d, "barriers_post_mask_lo_", maskOf({t.post}), kRuleBarrierMask);
  auto [group, mask] = reduceWaitMask(maskOf({t.wait}));
  enc.set(d, "barriers_group_mask_", "group_", group,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_group_mask_", "mask_", mask,
          "VC src/dialect/ELF/utils/utils.cpp:189-205 (reduceWaitMaskTo8bit)");
  enc.set(d, "barriers_sched_", "start_after_", 0, kRuleSchedZero);
  enc.set(d, "barriers_sched_", "clean_after_", 0, kRuleSchedZero);

  // Relocations to the tile's CMX, applied (PLAN-09; VC src/NPU50XX/dialect/
  // NPUReg50XX/ops/dpu.cpp:56-75, 114-120).
  if (conv) {
    for (const char *reg :
         {"act_offset0", "act_offset1", "act_offset2", "act_offset3"})
      enc.apply(d, reg, kRVpuLo21, kCmxWorkspace, t.inOff, kRuleDpuRelocs);
    enc.apply(d, "wt_offset", kRVpuLo21, kCmxWorkspace, 0, kRuleDpuRelocs);
  } else {
    enc.apply(d, "tensor_start", kRVpuLo21Rshift4, kCmxWorkspace, t.inOff,
              kRuleDpuRelocs);
    for (const char *reg : {"act_offset1", "act_offset2", "act_offset3"})
      enc.apply(d, reg, kRVpuLo21, kCmxWorkspace, t.inOff, kRuleDpuRelocs);
  }
  enc.apply(d, "odu_ac_base", kRVpuLo21, kCmxWorkspace, t.outOff,
            kRuleDpuRelocs);
  enc.apply(d, "tensor_mode", kRVpu16Lsb21Rshift5Lshift16, invAddress(index), 0,
            kRuleDpuRelocs);
  return d;
}

Desc Writer::variant(unsigned tile, unsigned index, const Dpu &t, bool last) {
  Desc d =
      enc.make(DescriptorKind::DpuVariant,
               llvm::formatv("task.dpu.variant.{0}.0[{1}]", tile, index).str());
  enc.set(d, "invar_ptr", "var_tag", index % 65535 + 1, kRuleVarInit);
  enc.set(d, "var_cfg", "invar_lptr_force", 1,
          "PLAN-12: VC src/conversion/rewriters/VPUIPDPU2NPUReg50XX/"
          "dpu_variant_rewriter.cpp:65 (every variant is its invariant's "
          "first)");
  enc.set(d, "dpu_cfg", "workload_start_odu", 1, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_start_idu", 1, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_prm_sel", 0, kRuleVarInit);
  enc.set(d, "dpu_cfg", "workload_idu_auto_upd_0", 1, kRuleVarInit);
  enc.set(d, "offset_addr", "wt_swizzle_sel", 1, kRuleVarInit);
  enc.set(d, "offset_addr", "noc_clk_en", 1, kRuleVarInit);
  enc.set(d, "invariant_index_", index, "VC dpu_variant_rewriter.cpp:63");
  enc.set(d, "invariant_", tileMask(tile),
          std::string("VC dpu_variant_rewriter.cpp:64; ") + kRuleTiles);
  enc.set(d, "dpu_cfg", "workload_odu_auto_upd", 0,
          "VC dpu_variant_rewriter.cpp:66 (N3's plan: 0 on every variant)");
  if (!last)
    enc.set(d, "var_cfg", "next_sram_job_valid", 1,
            "PLAN-12: VC dpu_variant_rewriter.cpp:69-71");
  enc.set(d, "offset_addr", "dense_se", 1,
          "IDUSEDense, " + std::string(kRuleLower40));
  // The IDU workload is the input the variant reads (D-0113). For a
  // convolution, the rows and columns of its tile's input band that its
  // output band needs (the whole band: PLAN-20 cut it to those rows), and
  // all its input channels; the permute's and the add's input and output
  // views are the same.
  const bool conv = t.kind == DpuKind::Conv;
  InputRange rx{0, t.inX, 0, 0}, ry{0, t.inY, 0, 0};
  if (conv) {
    const NetConv &c = n.convs[t.conv];
    rx = inputForOutput(0, t.outX, c.kernelW, c.strideW, t.inX, c.padLeft,
                        c.padRight);
    ry = inputForOutput(0, t.outY, c.kernelH, c.strideH, t.inY, t.padTop,
                        t.padBottom);
  }
  enc.set(d, "workload_start0", "workload_start_x", rx.begin, kRuleIduWorkload);
  enc.set(d, "workload_start0", "workload_start_y", ry.begin, kRuleIduWorkload);
  enc.set(d, "workload_start1", "workload_start_z", 0, kRuleIduWorkload);
  enc.set(d, "workload_size0", "workload_size_x", rx.size, kRuleIduWorkload);
  enc.set(d, "workload_size0", "workload_size_y", ry.size, kRuleIduWorkload);
  enc.set(d, "workload_size1", "workload_size_z", alignUp(t.inZ, 16),
          kRuleIduWorkload);
  if (conv) {
    const NetConv &c = n.convs[t.conv];
    // The band's pads (PLAN-20): the layer's at the tensor's edges only.
    enc.set(d, "workload_size1", "pad_count_up", t.padTop, kRuleSplit);
    enc.set(d, "workload_size1", "pad_count_left", c.padLeft, kRuleLower40);
    enc.set(d, "workload_size1", "pad_count_down", t.padBottom, kRuleSplit);
    enc.set(d, "workload_size1", "pad_count_right", c.padRight, kRuleLower40);
  }
  const uint64_t weightSize =
      conv ? uint64_t(n.convs[t.conv].kernelW * n.convs[t.conv].kernelH *
                      std::max<int64_t>(t.inZ, 16))
           : uint64_t(t.inX * t.inY * t.inZ);
  enc.set(d, "weight_size", weightSize,
          "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "weight_num", alignUp(t.outZ, 16),
          "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "weight_start", 0, "VC expand_dpu_config_variant_idu.cpp:24-75");
  enc.set(d, "te_beg1", "te_beg_x", 0, kRuleLower40);
  enc.set(d, "te_beg0", "te_beg_y", 0, kRuleLower40);
  enc.set(d, "te_beg0", "te_beg_z", 0, kRuleLower40);
  enc.set(d, "te_end1", "te_end_x", t.outX - 1, kRuleLower40);
  enc.set(d, "te_end0", "te_end_y", t.outY - 1, kRuleLower40);
  enc.set(d, "te_end0", "te_end_z", t.outZ - 1, kRuleLower40);
  // A single variant is its invariant's first and last (BAR-06).
  enc.set(d, "cbarrier_lo", maskOf({t.wait}), "BAR-06");
  enc.set(d, "pbarrier_lo", maskOf({t.post}), "BAR-06");
  // Relocations, applied (VC src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp:
  // 231-244).
  if (conv)
    enc.apply(d, "weight_start", kRVpuLo21Sum, kCmxWorkspace,
              p.convs[t.conv].cmxOff, kRuleDpuRelocs);
  else
    enc.apply(d, "weight_start", kRVpuLo21Rshift4, kCmxWorkspace, t.in2Off,
              kRuleDpuRelocs);
  enc.apply(d, "invariant_", kRVpu64BitOrB21B26Unset, invAddress(index), 0,
            kRuleDpuRelocs);
  enc.apply(d, "invar_ptr", kRVpu16Lsb21Rshift5, invAddress(index), 0,
            kRuleDpuRelocs);
  enc.apply(d, "dpu_cfg", kRVpu16Lsb21Rshift5LshiftCustom, varAddress(index), 0,
            kRuleDpuRelocs);
  if (!last)
    enc.apply(d, "var_cfg", kRVpu16Lsb21Rshift5Lshift16, varAddress(index + 1),
              0, kRuleDpuRelocs);
  return d;
}

std::vector<uint8_t> Writer::metadata() {
  // NE loader/include/vpux_headers/metadata_primitives.hpp and
  // serial_metadata.hpp; VC src/dialect/ELFNPU37XX/metadata.cpp; the
  // element type of each boundary tensor (DType_FP32 2, DType_FP16 3,
  // OVNodeType_F16 4, OVNodeType_F32 5).
  std::vector<uint8_t> ident(512, 0);
  putString(ident, 0, "NPU5010", 256);
  putString(ident, 256, n.networkName, 256);
  std::vector<uint8_t> resources(12, 0);
  // PLAN-19: VC src/dialect/VPUASM/utils.cpp:136-147.
  put(resources, 0, kCmxUsable, 4);
  put(resources, 10, p.tiles, 1);
  auto tensorRef = [&](llvm::StringRef name, int64_t c, int64_t h, int64_t w,
                       bool f32) {
    std::vector<uint8_t> t(384, 0);
    const uint64_t bits = f32 ? 32 : 16;
    const uint64_t strides[5] = {bits, uint64_t(c * h * w) * bits,
                                 uint64_t(h * w) * bits, uint64_t(w) * bits,
                                 bits};
    for (int i = 0; i < 5; ++i)
      put(t, 8 * i, strides[i], 8);
    const uint32_t dims[4] = {1, uint32_t(c), uint32_t(h), uint32_t(w)};
    for (int i = 0; i < 4; ++i)
      put(t, 72 + 4 * i, dims[i], 4);
    putString(t, 104, name, 256);
    put(t, 360, 0x1234, 8);
    put(t, 368, f32 ? 2 : 3, 4);
    put(t, 372, 4, 4);
    put(t, 376, 4, 4);
    return t;
  };
  auto ovNode = [&](const std::vector<std::string> &tensorNames,
                    llvm::StringRef friendly, llvm::StringRef input, int64_t c,
                    int64_t h, int64_t w, bool f32) {
    std::vector<uint8_t> node(8784, 0);
    for (size_t i = 0; i < tensorNames.size() && i < 32; ++i)
      putString(node, 256 * i, tensorNames[i], 256);
    const uint64_t shape[4] = {1, uint64_t(c), uint64_t(h), uint64_t(w)};
    for (int i = 0; i < 4; ++i)
      put(node, 8192 + 8 * i, shape[i], 8);
    putString(node, 8256, friendly, 256);
    putString(node, 8512, input, 256);
    put(node, 8768, f32 ? 5 : 4, 4);
    put(node, 8772, 4, 4);
    put(node, 8776, std::min<size_t>(tensorNames.size(), 32), 4);
    return node;
  };
  auto in = tensorRef(n.inputName, n.C, n.H, n.W, n.f32Input);
  auto out = tensorRef(n.outputName, p.outC, p.outH, p.outW, n.f32Output);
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
       {ovNode(n.inputTensorNames, n.inputName, n.inputName, n.C, n.H, n.W,
               n.f32Input)}},
      {8784,
       {ovNode(n.outputTensorNames, n.outputFriendlyName, n.outputName, p.outC,
               p.outH, p.outW, n.f32Output)}},
  };
  rule("MetadataSection", p.tiles,
       "NE serial_metadata.hpp; VC src/dialect/ELFNPU37XX/metadata.cpp; "
       "nn_slice_count_ = tiles (PLAN-19)");
  return serialize(elements);
}

std::vector<uint8_t> Writer::perfMetrics() {
  // PLAN-10, as in N3.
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
       "PLAN-10: frequency 1000/250, bandwidth 2000/100, ticks 0, activity "
       "factor 0.5");
  return out;
}

llvm::Expected<NativeBlob> Writer::run() {
  const unsigned T = p.tiles;
  // Section indices (the order rule of VC src/dialect/ELF/IR/export.cpp, as
  // in N3, with a section per tile for the DPU tasks and the working CMX).
  uint16_t next = 3;
  const uint16_t kMeta = next++, kConst = next++, kBarrier = next++;
  std::vector<uint16_t> kInv(T), kVar(T), kCmx(T);
  for (unsigned t = 0; t < T; ++t)
    kInv[t] = next++;
  for (unsigned t = 0; t < T; ++t)
    kVar[t] = next++;
  const uint16_t kDma[2][2] = {{next, uint16_t(next + 1)},
                               {uint16_t(next + 2), uint16_t(next + 3)}};
  next += 4;
  const uint16_t kPlatform = next++, kWorkItem = next++, kMiv = next++,
                 kMi = next++, kNnrt = next++, kPerf = next++, kAbi = next++,
                 kHash = next++, kCompat = next++, kIoIn = next++,
                 kIoOut = next++, kMetaCmx = next++, kDdr = next++;
  for (unsigned t = 0; t < T; ++t)
    kCmx[t] = next++;
  const uint16_t kSymIn = next++, kSymOut = next++, kSym = next++;
  // Named for the order only: no relocation or link points at them.
  (void)kMeta;
  (void)kHash;
  (void)kCompat;

  std::vector<uint16_t> symbolSections = {kMetaCmx, kConst, kDdr};
  for (uint16_t s : kCmx)
    symbolSections.push_back(s);
  symbolSections.push_back(kBarrier);
  for (uint16_t s : kInv)
    symbolSections.push_back(s);
  for (uint16_t s : kVar)
    symbolSections.push_back(s);
  for (auto &port : kDma)
    for (uint16_t s : port)
      symbolSections.push_back(s);
  for (uint16_t s : {kPlatform, kWorkItem, kMiv, kMi, kNnrt, kPerf, kAbi})
    symbolSections.push_back(s);
  auto symbolOf = [&](uint16_t section) -> uint32_t {
    for (size_t i = 0; i < symbolSections.size(); ++i)
      if (symbolSections[i] == section)
        return static_cast<uint32_t>(i + 1);
    return 0;
  };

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
  std::vector<std::vector<uint8_t>> invData(T), varData(T);
  for (unsigned t = 0; t < T; ++t)
    for (unsigned i = 0; i < g.dpus[t].size(); ++i) {
      Desc inv = invariant(t, i, g.dpus[t][i]);
      Desc var = variant(t, i, g.dpus[t][i], i + 1 == g.dpus[t].size());
      invData[t].insert(invData[t].end(), inv.bytes.begin(), inv.bytes.end());
      varData[t].insert(varData[t].end(), var.bytes.begin(), var.bytes.end());
    }

  // DMA descriptors.
  std::vector<uint8_t> dmaData[2][2];
  for (unsigned port = 0; port < 2; ++port)
    for (unsigned list = 0; list < 2; ++list) {
      const auto &dmas = g.lists[port][list];
      if (dmas.empty())
        return llvm::createStringError(
            llvm::inconvertibleErrorCode(),
            llvm::formatv("the plan leaves DMA list {0}.{1} empty", port, list)
                .str());
      const uint16_t section = kDma[port][list];
      const std::string name = llvm::formatv("task.dma.{0}.{1}", port, list);
      std::vector<uint8_t> &data = dmaData[port][list];
      for (size_t i = 0; i < dmas.size(); ++i) {
        const Dma &dma = dmas[i];
        Desc d = enc.make(DescriptorKind::Dma,
                          llvm::formatv("{0}[{1}] ({2})", name, i, dma.name));
        uint64_t numDims = 0, srcDim0 = 0, dstDim0 = 0, srcDim1 = 0,
                 dstDim1 = 0, srcStride1 = 0, dstStride1 = 0;
        std::string txRule;
        if (dma.descriptor) {
          // DMA-03: a descriptor attribute.
          txRule = "DMA-03; VC src/dialect/VPUASM/dma_transaction.cpp:12-80";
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
        } else {
          // PLAN-17: a transaction of the two sides' patterns.
          txRule = kRuleTransfer;
          srcDim0 = dma.s.width;
          dstDim0 = dma.d.width;
          const bool srcStrided = dma.s.count > 1;
          const bool dstStrided = dma.d.count > 1;
          numDims = (srcStrided || dstStrided) ? 1 : 0;
          if (srcStrided) {
            srcDim1 = dma.s.count - 1;
            srcStride1 = dma.s.stride;
          }
          if (dstStrided) {
            dstDim1 = dma.d.count - 1;
            dstStride1 = dma.d.stride;
          }
        }
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_num_dim", numDims, txRule);
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_barrier_en", 1, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_atp_en", 1, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_src_burst_length", 15,
                "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_dst_burst_length", 15,
                "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_arb_qos", 255, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_ord",
                dma.outOfOrder ? 0 : 1,
                "DMA-02; out of order only for the fetches and the start, as "
                "in N3's plan");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_id_en", 1, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_id", 0, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_hwp_skip", 1, "DMA-01");
        enc.set(d, "dma_cfg_fields", "dma_cfg_fields_conversion_cfg",
                dma.conversion ? 3 : 0,
                dma.conversion ? "PLAN-16: DMA_DATA_CONV_FP32_FP16 (VC src/"
                                 "NPU50XX/dialect/NPUReg50XX/composers/"
                                 "dma_composer.cpp:43-58)"
                               : kRuleDma);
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
        // Source (DMA-04).
        if (dma.src == Loc::Cmx) {
          enc.set(d, "dma_src_addr", "dma_src", tileMask(dma.srcTile),
                  std::string("DMA-04; ") + kRuleTiles);
          enc.apply(d, "dma_src_addr", kRVpu64BitOrB21B26Unset, kCmxWorkspace,
                    dma.srcOffset, kRuleDmaRelocs);
        } else if (dma.src == Loc::Input) {
          addRela(section, 1,
                  {base + enc.regOffset(d, "dma_src_addr"), 1, kRVpu64,
                   static_cast<int64_t>(dma.srcOffset)});
        } else {
          const uint16_t sym =
              dma.src == Loc::Constant         ? kConst
              : dma.src == Loc::TaskInvariants ? kInv[dma.srcTile]
              : dma.src == Loc::TaskVariants   ? kVar[dma.srcTile]
                                               : kDdr;
          addRela(section, 0,
                  {base + enc.regOffset(d, "dma_src_addr"), symbolOf(sym),
                   kRVpu64, static_cast<int64_t>(dma.srcOffset)});
        }
        // Destination (DMA-05).
        if (dma.dst == Loc::Register) {
          enc.set(d, "dma_dst_addr", "dma_dst", dma.dstOffset,
                  "DMA-05; PLAN-01");
        } else if (dma.dst == Loc::Cmx || dma.dst == Loc::MetadataCmx) {
          uint64_t tiles = 0;
          for (unsigned t : dma.dstTiles)
            tiles |= tileMask(t);
          enc.set(d, "dma_dst_addr", "dma_dst", tiles,
                  std::string("DMA-05 (a broadcast when more than one); ") +
                      kRuleTiles);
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
        // The link to the next DMA of the list (DMA-06).
        if (i + 1 < dmas.size()) {
          enc.set(d, "dma_link_address", 0, "DMA-06");
          addRela(section, 0,
                  {base + enc.regOffset(d, "dma_link_address"),
                   symbolOf(section), kRVpu64,
                   static_cast<int64_t>(base + kDmaBytes)});
        }
        data.insert(data.end(), d.bytes.begin(), d.bytes.end());
      }
    }

  // Managed barriers (BAR-01, BAR-02).
  std::vector<uint8_t> barrierData;
  for (unsigned b = 0; b < g.barriers; ++b) {
    Desc d = enc.make(DescriptorKind::ManagedBarrier,
                      llvm::formatv("program.managedBarrier[{0}]", b).str());
    const char *r = "BAR-02; VC src/conversion/rewriters/VPUASM2NPUReg50XX/"
                    "managed_barrier_rewriter.cpp:24-41";
    enc.set(d, "tb_next_same_id", 0xFFFFFFFF, kRuleNoReuse);
    enc.set(d, "tb_producer_count", g.producers[b], r);
    enc.set(d, "tb_consumer_count", g.consumers[b], r);
    enc.set(d, "tb_real_id", b, kRuleNoReuse);
    enc.set(d, "tb_work_item_idx", 0, r);
    enc.set(d, "tb_enqueue_count", 0, r);
    barrierData.insert(barrierData.end(), d.bytes.begin(), d.bytes.end());
  }

  // Work items: the four DMA lists in the order list, then port (VC src/
  // dialect/VPUMI40XX/passes/add_bootstrap_work_items.cpp).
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
    addRela(kWorkItem, 0,
            {workItems.size() + enc.regOffset(d, "desc_ptr"),
             symbolOf(kDma[port][list]), kRVpu64, 0});
    workItems.insert(workItems.end(), d.bytes.begin(), d.bytes.end());
  }

  // The mapped inference and the managed mapped inference (PRG-02, PLAN-19).
  std::vector<uint8_t> mi;
  {
    Desc d = enc.make(DescriptorKind::MappedInference,
                      "program.mapped_inference[0]");
    const uint64_t apiVersion = (11u << 16) | 13u;
    enc.set(d, "miVpuNNRTApiVer", apiVersion,
            std::string(kRuleMappedInference) + " (setVersion)");
    enc.set(d, "miTcDmaDDRCount", 64, kRuleMappedInference);
    enc.set(d, "miTcDmaCMXCount", 16, kRuleMappedInference);
    enc.set(d, "miDPUInvariantCount", kMaxInvariants, kRuleMappedInference);
    enc.set(d, "miTcDPUVariantCount", kMaxVariants, kRuleMappedInference);
    enc.set(d, "miTcActRangeCount", 32, kRuleMappedInference);
    enc.set(d, "miTcActInvoCount", 32, kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_DDR_0", g.lists[0][0].size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_DDR_1", g.lists[1][0].size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_CMX_0", g.lists[0][1].size(),
            kRuleMappedInference);
    enc.set(d, "taskReferenceCount_DMA_CMX_1", g.lists[1][1].size(),
            kRuleMappedInference);
    for (unsigned t = 0; t < T; ++t) {
      enc.set(d, llvm::formatv("taskReferenceCount_DPU_inv_{0}", t).str(),
              g.dpus[t].size(),
              std::string(kRuleMappedInference) + "; PLAN-19");
      enc.set(d, llvm::formatv("taskReferenceCount_DPU_var_{0}", t).str(),
              g.dpus[t].size(),
              std::string(kRuleMappedInference) + "; PLAN-19");
    }
    enc.set(d, "taskReferenceCount_BarrierConfig", g.barriers,
            kRuleMappedInference);
    // Two NN runtime stacks per tile, at the same tile-local addresses
    // (PLAN-19).
    for (unsigned t = 0; t < T; ++t) {
      enc.set(d, llvm::formatv("MiNNRTCfg_stack_{0}", 2 * t).str(),
              0x40000000 + 1 * 7168, kRuleNnrt);
      enc.set(d, llvm::formatv("MiNNRTCfg_stack_{0}", 2 * t + 1).str(),
              0x40000000 + 2 * 7168, kRuleNnrt);
    }
    enc.set(d, "MiNNRTCfg_stack_size", 7168, kRuleNnrt);
    std::vector<std::pair<std::string, uint16_t>> refs = {
        {"taskReferenceAddr_DMA_DDR_0", kDma[0][0]},
        {"taskReferenceAddr_DMA_CMX_0", kDma[0][1]},
        {"taskReferenceAddr_DMA_DDR_1", kDma[1][0]},
        {"taskReferenceAddr_DMA_CMX_1", kDma[1][1]}};
    for (unsigned t = 0; t < T; ++t)
      refs.push_back(
          {llvm::formatv("taskReferenceAddr_DPU_inv_{0}", t).str(), kInv[t]});
    for (unsigned t = 0; t < T; ++t)
      refs.push_back(
          {llvm::formatv("taskReferenceAddr_DPU_var_{0}", t).str(), kVar[t]});
    refs.push_back({"taskReferenceAddr_BarrierConfig", kBarrier});
    for (auto &[reg, target] : refs)
      addRela(kMi, 0, {enc.regOffset(d, reg), symbolOf(target), kRVpu64, 0});
    addRela(kMi, 0,
            {enc.regOffset(d, "taskReferenceAddr_ManagedInference"),
             symbolOf(kMi), kRVpu64, int64_t(d.bytes.size())});
    mi = d.bytes;

    const uint64_t mmiBase = mi.size();
    Desc m = enc.make(DescriptorKind::ManagedMappedInference,
                      "program.mapped_inference[1]");
    enc.set(m, "MMI_vpu_nnrt_api_ver", apiVersion, kRuleManagedMi);
    enc.set(m, "MMI_final_barrier", g.finalBarrier, kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_work_item", order.size(),
            kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_task_configs", g.barriers,
            kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_initial_barriers", 0, kRuleManagedMi);
    enc.set(m, "taskReferenceCount_MMI_nnrt_config", 1, kRuleManagedMi);
    enc.set(m, "MMI_actshv_used", 0, kRuleManagedMi);
    const char *masks = "PLAN-19: VC src/conversion/rewriters/"
                        "VPUMI40XX2VPUASM/mapped_inference_rewriter.cpp:"
                        "229-248 (fillBits)";
    enc.set(m, "MMI_dpu_used", (1u << T) - 1, masks);
    unsigned ddrPorts = 0, cmxPorts = 0;
    for (unsigned port = 0; port < 2; ++port) {
      ddrPorts += g.lists[port][0].empty() ? 0 : 1;
      cmxPorts += g.lists[port][1].empty() ? 0 : 1;
    }
    enc.set(m, "MMI_dma_from_ddr_used", (1u << ddrPorts) - 1, masks);
    enc.set(m, "MMI_dma_from_cmx_used", (1u << cmxPorts) - 1, masks);
    enc.set(m, "MMI_barrier_programming_mode", 3,
            "ALL_BARRIER_DMAS_SCHEDULED (VC "
            "src/NPU50XX/conversion/pipelines.cpp:57-58)");
    enc.set(m, "MMI_barrier_configuration_stride",
            g.barriers / (kBarriersPerTile * T),
            "PLAN-18: VC src/conversion/rewriters/VPUMI40XX2VPUASM/"
            "mapped_inference_rewriter.cpp:267-270");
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
    for (unsigned t = 0; t < T; ++t) {
      enc.set(d, llvm::formatv("NNRTCfg_stack_{0}", 2 * t).str(),
              0x40000000 + 1 * 7168, kRuleNnrt);
      enc.set(d, llvm::formatv("NNRTCfg_stack_{0}", 2 * t + 1).str(),
              0x40000000 + 2 * 7168, kRuleNnrt);
    }
    enc.set(d, "NNRTCfg_stack_size", 7168, kRuleNnrt);
    nnrt = d.bytes;
  }

  std::vector<uint8_t> constants = constantSection();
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
  {
    ElfSection s = progbits("MetadataSection", 0, metadata(), 8);
    s.type = kShtNetDesc;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(progbits("buffer.Constant.0.constant",
                                    llvm::ELF::SHF_ALLOC | kShfProcDma,
                                    std::move(constants)));
  image.sections.push_back(
      progbits("program.managedBarrier",
               llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR, barrierData));
  for (unsigned t = 0; t < T; ++t)
    image.sections.push_back(
        progbits(llvm::formatv("task.dpu.invariant.{0}.0", t).str(),
                 llvm::ELF::SHF_ALLOC | kShfProcDma, std::move(invData[t])));
  for (unsigned t = 0; t < T; ++t)
    image.sections.push_back(
        progbits(llvm::formatv("task.dpu.variant.{0}.0", t).str(),
                 llvm::ELF::SHF_ALLOC | kShfProcDma, std::move(varData[t])));
  for (unsigned port = 0; port < 2; ++port)
    for (unsigned list = 0; list < 2; ++list)
      image.sections.push_back(progbits(
          llvm::formatv("task.dma.{0}.{1}", port, list).str(),
          llvm::ELF::SHF_ALLOC | llvm::ELF::SHF_EXECINSTR | kShfProcDma,
          std::move(dmaData[port][list])));
  {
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
    ElfSection s = progbits("note.LoaderABIVersion", 0,
                            note("GNU", kNtGnuAbiTag, {0, 2, 0, 0}), 4);
    s.type = llvm::ELF::SHT_NOTE;
    image.sections.push_back(std::move(s));
  }
  {
    // NE loader/include/vpux_headers/compiler_hash.hpp: a byte vector.
    llvm::StringRef id("npu-mlir native emitter N4 (ADR 0067)");
    std::vector<std::vector<uint8_t>> chars;
    for (char c : id)
      chars.push_back({static_cast<uint8_t>(c)});
    ElfSection s =
        progbits("info.compiler.hash", 0, serialize({{1, chars}}), 8);
    s.type = kShtCompilerHash;
    image.sections.push_back(std::move(s));
  }
  {
    // VC src/backend/export_utils.cpp:16 with t = the tiles (PLAN-19).
    const std::string text =
        llvm::formatv("compiler=8.5;npu=5010;t={0};elf=2.0.0;mi=11.13.0", T);
    rule("compatibility_string", T, "PLAN-19: t = the tiles used");
    std::vector<uint8_t> bytes(text.begin(), text.end());
    bytes.push_back(0);
    ElfSection s = progbits("compatibility_string", 0, bytes, 1);
    s.type = kShtCompatibility;
    image.sections.push_back(std::move(s));
  }
  image.sections.push_back(logical("io.NetworkInput.0", llvm::ELF::SHT_NOBITS,
                                   llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC |
                                       kShfUserInput | kShfProcDma,
                                   p.inBytes, 64));
  image.sections.push_back(logical("io.NetworkOutput.0", llvm::ELF::SHT_NOBITS,
                                   llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC |
                                       kShfUserOutput | kShfProcDma,
                                   p.outBytes, 64));
  image.sections.push_back(logical(
      "program.metadata.cmx", kShtCmxMetadata, 0,
      kMaxInvariants * kInvariantBytes + kMaxVariants * kVariantBytes, 1));
  image.sections.push_back(
      logical("buffer.DDR.0", llvm::ELF::SHT_NOBITS,
              llvm::ELF::SHF_WRITE | llvm::ELF::SHF_ALLOC | kShfProcDma,
              p.ddrBytes, 64));
  for (unsigned t = 0; t < T; ++t)
    image.sections.push_back(logical(llvm::formatv("buffer.CMX_NN.{0}", t),
                                     kShtCmxWorkspace, 0, p.tile[t].cmxEnd, 1));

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
                                  {sectionSymbol(kIoIn, 0, p.inBytes)}));
  image.sections.push_back(symtab("symtab.io.NetworkOutput",
                                  kShfJit | kShfUserOutput,
                                  {sectionSymbol(kIoOut, 0, p.outBytes)}));
  {
    std::vector<ElfSymbol> syms;
    const std::set<uint16_t> cmx(kCmx.begin(), kCmx.end());
    for (uint16_t index : symbolSections) {
      if (index == kMetaCmx)
        syms.push_back(sectionSymbol(index, kCmxMetadata, kMetadataBytes));
      else if (cmx.count(index))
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
    s.flags = table.flags | llvm::ELF::SHF_INFO_LINK;
    s.addralign = 4;
    s.entsize = 24;
    s.link = symtabIndex[r.symtab];
    s.info = r.target;
    s.relocations = std::move(r.entries);
    image.sections.push_back(std::move(s));
  }
  if (image.sections.size() <= kSym)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "the section layout is incomplete");

  auto bytes = writeElf(image);
  if (!bytes)
    return bytes.takeError();
  bytes->resize(alignUp(bytes->size(), 4096), 0);
  NativeBlob blob;
  blob.bytes = std::move(*bytes);
  blob.trace = std::move(trace);
  return blob;
}

} // namespace

std::string npu::native::networkRefusal(const Network &n, unsigned tiles) {
  if (tiles < 1 || tiles > kMaxNativeTiles)
    return llvm::formatv("{0} tiles are asked for, and the NPU 5010 has {1} "
                         "(DPU_GROUPS_3, VC src/dialect/VPU/IR/"
                         "attributes.cpp:56)",
                         tiles, kMaxNativeTiles);
  if (n.C <= 0 || n.H <= 0 || n.W <= 0)
    return "the input has an empty dimension";
  if (n.convs.empty())
    return "the network has no convolution, and the program writer covers a "
           "chain of convolutions from the input";
  int64_t c = n.C, h = n.H, w = n.W;
  for (size_t i = 0; i < n.convs.size(); ++i) {
    const NetConv &l = n.convs[i];
    if (l.inC != c)
      return llvm::formatv("convolution {0} reads {1} channels of a tensor "
                           "of {2}",
                           i, l.inC, c);
    if (l.outC <= 0 || l.kernelH <= 0 || l.kernelW <= 0)
      return llvm::formatv("convolution {0} has an empty dimension", i);
    // VC include/vpux/compiler/NPU50XX/dialect/config/constraints.hpp:19.
    if (l.kernelH > 15 || l.kernelW > 15)
      return llvm::formatv("convolution {0} has kernel {1}x{2}, larger than "
                           "15, the DPU's limit on the 5010",
                           i, l.kernelH, l.kernelW);
    if (l.strideH != 1 || l.strideW != 1)
      return llvm::formatv("convolution {0} has stride {1}x{2}, and the "
                           "program writer covers stride 1, whose split over "
                           "height it knows (PLAN-20)",
                           i, l.strideH, l.strideW);
    // VC src/dialect/VPU/utils/nce_invariant.cpp:39-58.
    if (l.padTop < 0 || l.padBottom < 0 || l.padTop > l.kernelH / 2 ||
        l.padBottom > l.kernelH / 2 || l.padLeft < 0 || l.padRight < 0 ||
        l.padLeft > l.kernelW / 2 || l.padRight > l.kernelW / 2)
      return llvm::formatv("convolution {0} has a pad outside [0, kernel / "
                           "2], the DPU's range",
                           i);
    if (l.weights.size() != size_t(l.outC * l.inC * l.kernelH * l.kernelW))
      return llvm::formatv("convolution {0}'s filter does not hold "
                           "OC*IC*KH*KW values",
                           i);
    if (!l.bias.empty() && l.bias.size() != size_t(l.outC))
      return llvm::formatv("convolution {0}'s bias does not hold one value "
                           "per output channel",
                           i);
    if (!l.scale.empty() && l.scale.size() != size_t(l.outC))
      return llvm::formatv("convolution {0}'s scale does not hold one value "
                           "per output channel",
                           i);
    c = l.outC;
    h = h + l.padTop + l.padBottom - l.kernelH + 1;
    w = w + l.padLeft + l.padRight - l.kernelW + 1;
    if (h <= 0 || w <= 0)
      return llvm::formatv("convolution {0}'s output is empty", i);
  }
  if (n.residual && (c != n.C || h != n.H || w != n.W))
    return llvm::formatv("the residual add joins the chain's {0}x{1}x{2} to "
                         "the input's {3}x{4}x{5}, and they must be equal",
                         c, h, w, n.C, n.H, n.W);
  if (n.residualRelu && !n.residual)
    return "a ReLU after a residual add the network does not have";
  if (n.f32Output && !n.residual)
    return "an FP32 output needs a task that writes FP32, which only the "
           "residual add is here, and a DMA converts only FP32 to FP16 (VC "
           "src/dialect/VPUASM/dma_transaction.cpp:35-38)";
  const Plan p = makePlan(n, tiles);
  if (!p.problem.empty())
    return p.problem;
  // VC src/dialect/VPUMI40XX/passes/resolve_WLM_task_locations.cpp: a group
  // of a tile holds 32 invariants.
  if (p.dpuTasks > kMaxInvariants / 2)
    return llvm::formatv("a tile has {0} DPU tasks, more than the {1} of a "
                         "task group the writer fetches at once",
                         p.dpuTasks, kMaxInvariants / 2);
  const unsigned barriers =
      2 + (n.f32Input ? 1 : 0) + tiles * (1 + p.dpuTasks); // start, final, ...
  if (barriers > kBarriersPerTile * tiles)
    return llvm::formatv("the plan needs {0} barriers, more than the {1} "
                         "physical barriers of {2} tile(s) (PLAN-18), and the "
                         "writer does not reuse a barrier",
                         barriers, kBarriersPerTile * tiles, tiles);
  for (unsigned t = 0; t < tiles; ++t)
    if (p.tile[t].cmxEnd > kCmxTop)
      return llvm::formatv("tile {0} needs CMX up to {1} bytes, beyond the "
                           "{2} a tile offers below the profiling reserve "
                           "(CMX-04, CMX-06)",
                           t, p.tile[t].cmxEnd, kCmxTop);
  return "";
}

llvm::Expected<NativeBlob> npu::native::emitNetwork(const Network &network,
                                                    unsigned tiles) {
  std::string why = networkRefusal(network, tiles);
  if (!why.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(), why);
  const Plan plan = makePlan(network, tiles);
  const Graph graph = makeGraph(network, plan);
  return Writer(network, plan, graph).run();
}
