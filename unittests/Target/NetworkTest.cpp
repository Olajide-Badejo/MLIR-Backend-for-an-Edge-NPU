//===- NetworkTest.cpp - N4's program writer ------------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The program writer of N4 (ADR 0067) on networks stated in the tests: the
// refusals an ovir module cannot reach, because its verifier or the
// extractor holds them first (the reachable ones are lit cases in
// test/Target/NPUNative/invalid-network.mlir), and what it writes for a
// covered network: an ELF the native reader reads back with a section per
// tile, the same bytes on every run, and a rule for every traced value.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/Network.h"
#include "NPU/Target/NPUNative/Elf.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <string>

using namespace npu::native;

namespace {

NetConv conv3x3(int64_t c) {
  NetConv l;
  l.inC = l.outC = c;
  l.kernelH = l.kernelW = 3;
  l.padTop = l.padLeft = l.padBottom = l.padRight = 1;
  l.weights.assign(size_t(c * c * 9), 0x2C00); // 0.0625
  l.bias.assign(size_t(c), 0x3800);            // 0.5
  return l;
}

/// The shape of the suite's resnet_block: 1x8x8x8, two 3x3 convolutions,
/// the residual add with a ReLU, FP32 at the boundary.
Network block() {
  Network n;
  n.C = 8;
  n.H = 8;
  n.W = 8;
  n.f32Input = n.f32Output = true;
  n.convs = {conv3x3(8), conv3x3(8)};
  n.convs[0].relu = true;
  n.convs[1].scale.assign(8, 0x4000); // 2.0
  n.residual = n.residualRelu = true;
  return n;
}

bool contains(const std::string &text, const char *part) {
  return text.find(part) != std::string::npos;
}

TEST(NativeNetwork, CoversTheBlockOnOneToThreeTiles) {
  for (unsigned t = 1; t <= kMaxNativeTiles; ++t)
    EXPECT_EQ(networkRefusal(block(), t), "") << t;
}

TEST(NativeNetwork, RefusesATileCountOutsideTheNpu) {
  EXPECT_TRUE(contains(networkRefusal(block(), 0), "0 tiles are asked for"));
  EXPECT_TRUE(contains(networkRefusal(block(), 4), "4 tiles are asked for"));
  EXPECT_THAT_EXPECTED(emitNetwork(block(), 4), llvm::Failed());
}

TEST(NativeNetwork, RefusesAnEmptyInput) {
  Network n = block();
  n.W = 0;
  EXPECT_EQ(networkRefusal(n, 1), "the input has an empty dimension");
}

TEST(NativeNetwork, RefusesAChainOfMismatchedChannels) {
  Network n = block();
  n.convs[1].inC = 16;
  EXPECT_TRUE(contains(networkRefusal(n, 1),
                       "convolution 1 reads 16 channels of a tensor of 8"));
}

TEST(NativeNetwork, RefusesAnEmptyConvolution) {
  Network n = block();
  n.convs[0].kernelH = 0;
  EXPECT_TRUE(
      contains(networkRefusal(n, 1), "convolution 0 has an empty dimension"));
}

TEST(NativeNetwork, RefusesConstantsOfTheWrongSize) {
  Network a = block();
  a.convs[0].weights.pop_back();
  EXPECT_TRUE(contains(networkRefusal(a, 1), "filter does not hold"));
  Network b = block();
  b.convs[1].bias.pop_back();
  EXPECT_TRUE(contains(networkRefusal(b, 1), "bias does not hold"));
  Network c = block();
  c.convs[1].scale.pop_back();
  EXPECT_TRUE(contains(networkRefusal(c, 1), "scale does not hold"));
}

TEST(NativeNetwork, RefusesAnEmptyOutput) {
  // Two rows under a 3x3 kernel without pads leave no output row.
  Network n = block();
  n.H = 2;
  n.convs = {conv3x3(8)};
  n.convs[0].padTop = n.convs[0].padBottom = 0;
  n.residual = n.residualRelu = n.f32Output = false;
  EXPECT_TRUE(
      contains(networkRefusal(n, 1), "convolution 0's output is empty"));
}

TEST(NativeNetwork, RefusesAResidualOfAnotherShape) {
  Network n = block();
  n.convs[1].padBottom = 0;
  EXPECT_TRUE(contains(networkRefusal(n, 1), "the residual add joins"));
}

TEST(NativeNetwork, RefusesAReluWithoutTheResidualAdd) {
  Network n = block();
  n.residual = false;
  n.f32Output = false;
  EXPECT_TRUE(contains(networkRefusal(n, 1), "a ReLU after a residual add"));
}

TEST(NativeNetwork, WritesASectionPerTile) {
  for (unsigned t = 1; t <= kMaxNativeTiles; ++t) {
    auto blob = emitNetwork(block(), t);
    ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
    EXPECT_EQ(blob->bytes.size() % 4096, 0u);
    auto image = readElf(blob->bytes);
    ASSERT_THAT_EXPECTED(image, llvm::Succeeded());
    // PLAN-19: one working CMX, one DPU invariant and one variant section
    // per tile. On one tile the output lists hold one DMA each, with no
    // link and so no relocation against the main symbol table; from two
    // tiles on they hold one per tile, linked.
    const size_t expected[] = {36, 41, 44};
    EXPECT_EQ(image->sections.size(), expected[t - 1]) << t;
    unsigned cmx = 0, invariants = 0;
    for (const ElfSection &s : image->sections) {
      cmx += s.name.rfind("buffer.CMX_NN.", 0) == 0;
      invariants += s.name.rfind("task.dpu.invariant.", 0) == 0;
    }
    EXPECT_EQ(cmx, t);
    EXPECT_EQ(invariants, t);
    auto again = roundTrip(blob->bytes);
    ASSERT_THAT_EXPECTED(again, llvm::Succeeded());
    EXPECT_EQ(again->firstDifference, -1);
  }
}

TEST(NativeNetwork, IsDeterministic) {
  auto first = emitNetwork(block(), 3);
  auto second = emitNetwork(block(), 3);
  ASSERT_THAT_EXPECTED(first, llvm::Succeeded());
  ASSERT_THAT_EXPECTED(second, llvm::Succeeded());
  EXPECT_EQ(first->bytes, second->bytes);
}

TEST(NativeNetwork, TracesEveryValueWithARule) {
  auto blob = emitNetwork(block(), 3);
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

// D-0113: on every tile, each convolution's IDU workload is the input band
// its output band needs: two rows more than it writes, less the pads it
// uses at the tensor's edges. N4-C lost the device on a blob that wrote
// the output band's rows instead.
TEST(NativeNetwork, ReadsTheInputBandEachOutputBandNeeds) {
  auto blob = emitNetwork(block(), 3);
  ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
  unsigned convs = 0;
  for (unsigned t = 0; t < 3; ++t)
    for (unsigned i = 1; i <= 2; ++i) {
      const std::string var = "task.dpu.variant." + std::to_string(t) + ".0[" +
                              std::to_string(i) + "] ";
      const int64_t rows = traced(*blob, var + "te_end0.te_end_y") + 1;
      const int64_t up = traced(*blob, var + "workload_size1.pad_count_up");
      const int64_t down = traced(*blob, var + "workload_size1.pad_count_down");
      ASSERT_GT(rows, 0) << var;
      ASSERT_GE(up, 0) << var;
      ASSERT_GE(down, 0) << var;
      EXPECT_EQ(traced(*blob, var + "workload_size0.workload_size_y"),
                rows + 2 - up - down)
          << var;
      EXPECT_EQ(traced(*blob, var + "workload_size0.workload_size_x"), 8)
          << var;
      EXPECT_EQ(traced(*blob, var + "workload_size1.workload_size_z"), 16)
          << var;
      ++convs;
    }
  EXPECT_EQ(convs, 6u);
  // The middle tile uses no pad: its first convolution reads four rows
  // more than its band of two output rows.
  EXPECT_EQ(traced(*blob, "task.dpu.variant.1.0[1] "
                          "workload_size0.workload_size_y"),
            traced(*blob, "task.dpu.variant.1.0[2] "
                          "workload_size0.workload_size_y") +
                2);
}

TEST(NativeNetwork, WritesTheScaleAndTheReLU) {
  Network plain = block();
  plain.convs[1].scale.clear();
  plain.convs[0].relu = false;
  auto a = emitNetwork(block(), 1);
  auto b = emitNetwork(plain, 1);
  ASSERT_THAT_EXPECTED(a, llvm::Succeeded());
  ASSERT_THAT_EXPECTED(b, llvm::Succeeded());
  EXPECT_NE(a->bytes, b->bytes);
}

TEST(NativeNetwork, WritesAnF16NetworkWithoutTheResidual) {
  Network n;
  n.C = 16;
  n.H = 16;
  n.W = 16;
  n.convs = {conv3x3(16)};
  auto blob = emitNetwork(n, 3);
  ASSERT_THAT_EXPECTED(blob, llvm::Succeeded());
  auto image = readElf(blob->bytes);
  ASSERT_THAT_EXPECTED(image, llvm::Succeeded());
  EXPECT_EQ(image->sections.size(), 45u);
}

} // namespace
