//===- EmitterTest.cpp - The native emitter -------------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The native emitter of N3 (ADR 0066) on layers stated in the tests: what
// it refuses, including the rules an ovir module cannot reach because its
// verifier holds them first, and what it writes for a covered layer (an
// ELF the native reader reads back, padded as ELFW-06 says, the same bytes
// on every run, and a trace entry with a rule for every value).
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/Emitter.h"
#include "NPU/Target/NPUNative/Elf.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <string>

using namespace npu::native;

namespace {

/// 1x16x8x8 into 16 channels, 3x3, pad 1, stride 1, with a bias.
ConvLayer small() {
  ConvLayer l;
  l.inC = 16;
  l.inH = 8;
  l.inW = 8;
  l.outC = 16;
  l.kernelH = 3;
  l.kernelW = 3;
  l.padTop = l.padLeft = l.padBottom = l.padRight = 1;
  l.weights.assign(16 * 16 * 3 * 3, 0x3C00); // 1.0
  l.bias.assign(16, 0x3800);                 // 0.5
  return l;
}

bool contains(const std::string &text, const char *part) {
  return text.find(part) != std::string::npos;
}

TEST(NativeEmitter, CoversTheSmallLayer) { EXPECT_EQ(refusal(small()), ""); }

TEST(NativeEmitter, RefusesAnEmptyDimension) {
  ConvLayer l = small();
  l.inH = 0;
  EXPECT_TRUE(contains(refusal(l), "has an empty dimension"));
}

TEST(NativeEmitter, RefusesUnalignedChannels) {
  ConvLayer l = small();
  l.inC = 8;
  EXPECT_TRUE(contains(refusal(l), "input channels 8"));
  l = small();
  l.outC = 24;
  EXPECT_TRUE(contains(refusal(l), "output channels 24"));
}

TEST(NativeEmitter, RefusesAnInputThePermuteCannotView) {
  ConvLayer l = small();
  l.inH = 3;
  l.inW = 5;
  EXPECT_TRUE(contains(refusal(l), "H*W = 15"));
}

TEST(NativeEmitter, RefusesKernelStrideAndPadOutsideTheDpu) {
  ConvLayer l = small();
  l.kernelH = 16;
  EXPECT_TRUE(contains(refusal(l), "larger than 15"));
  l = small();
  l.strideW = 9;
  EXPECT_TRUE(contains(refusal(l), "outside [1, 8]"));
  l = small();
  l.padRight = 2;
  EXPECT_TRUE(contains(refusal(l), "a pad is outside"));
}

TEST(NativeEmitter, RefusesAnEmptyOutput) {
  ConvLayer l = small();
  l.padTop = l.padBottom = 0;
  l.inH = 1;
  l.inW = 16;
  EXPECT_TRUE(contains(refusal(l), "the output is empty"));
}

TEST(NativeEmitter, RefusesConstantsOfTheWrongSize) {
  ConvLayer l = small();
  l.weights.pop_back();
  EXPECT_TRUE(contains(refusal(l), "OC*IC*KH*KW"));
  l = small();
  l.bias.pop_back();
  EXPECT_TRUE(contains(refusal(l), "one value per output channel"));
}

TEST(NativeEmitter, RefusesALayerBeyondOneTile) {
  ConvLayer l = small();
  l.inH = 256;
  l.inW = 256;
  EXPECT_TRUE(contains(refusal(l), "a second tile is not written"));
  EXPECT_THAT_EXPECTED(emitConv(l), llvm::Failed());
}

TEST(NativeEmitter, WritesAnElfTheReaderReadsBack) {
  auto blob = emitConv(small());
  ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
  EXPECT_EQ(blob->bytes.size() % 4096, 0u);
  auto length = elfLength(blob->bytes);
  ASSERT_THAT_EXPECTED(length, llvm::Succeeded());
  auto image = readElf(blob->bytes);
  ASSERT_THAT_EXPECTED(image, llvm::Succeeded());
  // The section set of the one-tile reference (PRG-01): 37 sections, the
  // entry symbol's section among them, and one CMX tile.
  EXPECT_EQ(image->sections.size(), 37u);
  bool mapped = false, secondTile = false;
  for (const ElfSection &s : image->sections) {
    mapped |= s.name == "program.mapped_inference";
    secondTile |= s.name == "buffer.CMX_NN.1";
  }
  EXPECT_TRUE(mapped);
  EXPECT_FALSE(secondTile);
  auto again = roundTrip(blob->bytes);
  ASSERT_THAT_EXPECTED(again, llvm::Succeeded());
  EXPECT_EQ(again->firstDifference, -1);
}

TEST(NativeEmitter, IsDeterministic) {
  auto first = emitConv(small());
  auto second = emitConv(small());
  ASSERT_THAT_EXPECTED(first, llvm::Succeeded());
  ASSERT_THAT_EXPECTED(second, llvm::Succeeded());
  EXPECT_EQ(first->bytes, second->bytes);
}

TEST(NativeEmitter, TracesEveryValueWithARule) {
  auto blob = emitConv(small());
  ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
  ASSERT_FALSE(blob->trace.empty());
  for (const TraceEntry &entry : blob->trace) {
    EXPECT_FALSE(entry.where.empty());
    EXPECT_FALSE(entry.rule.empty()) << entry.where;
  }
}

/// The value the trace gives for `where`, or -1.
int64_t traced(const NativeBlob &blob, const std::string &where) {
  for (const TraceEntry &entry : blob.trace)
    if (entry.where == where)
      return int64_t(entry.value);
  return -1;
}

// D-0113: the convolution's IDU workload is the input it reads, the rows
// and columns its output needs clipped to the input, with the pads the
// clipping leaves, and all its input channels; the output subtensor is the
// output. With stride 2 the last window ends on the input's last row, so
// the bottom and right pads go unused.
TEST(NativeEmitter, ReadsTheInputItsOutputNeeds) {
  ConvLayer l = small();
  l.outC = 32;
  l.strideH = l.strideW = 2;
  l.weights.assign(32 * 16 * 3 * 3, 0x3C00);
  l.bias.assign(32, 0x3800);
  ASSERT_EQ(refusal(l), "");
  auto blob = emitConv(l);
  ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
  const std::string var = "task.dpu.variant.0.0[1] ";
  EXPECT_EQ(traced(*blob, var + "te_end0.te_end_y"), 3);
  EXPECT_EQ(traced(*blob, var + "te_end1.te_end_x"), 3);
  EXPECT_EQ(traced(*blob, var + "te_end0.te_end_z"), 31);
  EXPECT_EQ(traced(*blob, var + "workload_size0.workload_size_x"), 8);
  EXPECT_EQ(traced(*blob, var + "workload_size0.workload_size_y"), 8);
  EXPECT_EQ(traced(*blob, var + "workload_size1.workload_size_z"), 16);
  EXPECT_EQ(traced(*blob, var + "workload_size1.pad_count_up"), 1);
  EXPECT_EQ(traced(*blob, var + "workload_size1.pad_count_left"), 1);
  EXPECT_EQ(traced(*blob, var + "workload_size1.pad_count_down"), 0);
  EXPECT_EQ(traced(*blob, var + "workload_size1.pad_count_right"), 0);
  // Stride 1, pad 1: the input is the output's size, and N3's blob keeps
  // its bytes.
  auto same = emitConv(small());
  ASSERT_THAT_EXPECTED(same, llvm::Succeeded());
  EXPECT_EQ(traced(*same, var + "workload_size0.workload_size_y"), 8);
  EXPECT_EQ(traced(*same, var + "workload_size1.pad_count_down"), 1);
}

TEST(NativeEmitter, WritesTheBias) {
  ConvLayer withBias = small();
  ConvLayer noBias = small();
  noBias.bias.clear();
  auto a = emitConv(withBias);
  auto b = emitConv(noBias);
  ASSERT_THAT_EXPECTED(a, llvm::Succeeded());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  ASSERT_EQ(a->bytes.size(), b->bytes.size());
  EXPECT_NE(a->bytes, b->bytes);
}

} // namespace
