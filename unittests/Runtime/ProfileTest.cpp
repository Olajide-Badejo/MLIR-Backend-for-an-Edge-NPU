//===- ProfileTest.cpp - Lining up layer profiles by name -----------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// D-0086: npu-run built a layer's samples from the same position in every
// run's profile, and the driver's order changes from run to run where
// branches run side by side. The swap below is the one efficientnet_b0
// showed (node_mul_8 and node_mul_13).
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Profile.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <string>
#include <vector>

using namespace npu::rt;

namespace {

using Names = std::vector<std::string>;

TEST(Profile, SameOrderIsIdentity) {
  std::vector<Names> runs = {{"a", "b", "c"}, {"a", "b", "c"}};
  auto aligned = alignLayersByName(runs, 1);
  ASSERT_THAT_EXPECTED(aligned, llvm::Succeeded());
  EXPECT_EQ(aligned->runsReordered, 0u);
  for (const auto &index : aligned->index)
    EXPECT_EQ(index, (std::vector<size_t>{0, 1, 2}));
}

TEST(Profile, SwappedLayersFollowTheirNames) {
  std::vector<Names> runs = {
      {"node_mul_8", "node_mul_13", "node_Conv_780"},
      {"node_mul_13", "node_mul_8", "node_Conv_780"},
      {"node_mul_13", "node_mul_8", "node_Conv_780"},
  };
  auto aligned = alignLayersByName(runs, 2);
  ASSERT_THAT_EXPECTED(aligned, llvm::Succeeded());
  EXPECT_EQ(aligned->runsReordered, 1u);
  // The reference lists node_mul_13 first; run 0 has it at position 1.
  EXPECT_EQ(aligned->index[0], (std::vector<size_t>{1, 0, 2}));
  EXPECT_EQ(aligned->index[1], (std::vector<size_t>{0, 1, 2}));
  EXPECT_EQ(aligned->index[2], (std::vector<size_t>{0, 1, 2}));
}

TEST(Profile, RefusesARepeatedName) {
  std::vector<Names> runs = {{"a", "a"}, {"a", "b"}};
  EXPECT_THAT_EXPECTED(alignLayersByName(runs, 1),
                       llvm::FailedWithMessage("run 0 lists layer 'a' twice"));
}

TEST(Profile, RefusesADifferentSetOfLayers) {
  std::vector<Names> fewer = {{"a"}, {"a", "b"}};
  EXPECT_THAT_EXPECTED(
      alignLayersByName(fewer, 1),
      llvm::FailedWithMessage("run 0 lists 1 layers, the reference 2"));
  std::vector<Names> other = {{"a", "c"}, {"a", "b"}};
  EXPECT_THAT_EXPECTED(alignLayersByName(other, 1),
                       llvm::FailedWithMessage("run 0 has no layer 'b'"));
}

TEST(Profile, RefusesAMissingReference) {
  std::vector<Names> runs = {{"a"}};
  EXPECT_THAT_EXPECTED(
      alignLayersByName(runs, 1),
      llvm::FailedWithMessage("the reference run 1 is not one of the 1 runs"));
}

} // namespace
