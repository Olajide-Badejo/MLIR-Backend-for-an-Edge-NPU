//===- StatsTest.cpp - Summary statistics ---------------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The expected values are numpy.percentile with its default method on the
// same samples, so a summary in npu-run's JSON can be recomputed from its
// per run samples with NumPy and agree.
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Stats.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <vector>

using namespace npu::rt;

namespace {

TEST(Stats, MatchesNumpyLinearPercentiles) {
  // np.percentile([1, 2, 3, 4, 10], [5, 25, 50, 75, 95])
  //   = [1.2, 2.0, 3.0, 4.0, 8.8]
  std::vector<double> samples = {4, 1, 10, 3, 2};
  auto s = summarize(samples);
  ASSERT_THAT_EXPECTED(s, llvm::Succeeded());
  EXPECT_EQ(s->n, 5u);
  EXPECT_DOUBLE_EQ(s->min, 1);
  EXPECT_DOUBLE_EQ(s->max, 10);
  EXPECT_DOUBLE_EQ(s->mean, 4);
  EXPECT_DOUBLE_EQ(s->median, 3);
  EXPECT_DOUBLE_EQ(s->p5, 1.2);
  EXPECT_DOUBLE_EQ(s->p25, 2);
  EXPECT_DOUBLE_EQ(s->p75, 4);
  EXPECT_DOUBLE_EQ(s->p95, 8.8);
}

TEST(Stats, EvenCountMedianInterpolates) {
  auto s = summarize(std::vector<double>{10, 20, 30, 40});
  ASSERT_THAT_EXPECTED(s, llvm::Succeeded());
  EXPECT_DOUBLE_EQ(s->median, 25);
  // np.percentile([10, 20, 30, 40], 95) = 38.5
  EXPECT_DOUBLE_EQ(s->p95, 38.5);
}

TEST(Stats, SingleSampleIsEveryStatistic) {
  auto s = summarize(std::vector<double>{7.5});
  ASSERT_THAT_EXPECTED(s, llvm::Succeeded());
  EXPECT_DOUBLE_EQ(s->p5, 7.5);
  EXPECT_DOUBLE_EQ(s->p95, 7.5);
  EXPECT_DOUBLE_EQ(s->median, 7.5);
}

TEST(Stats, RefusesEmptyAndNonFiniteSamples) {
  EXPECT_THAT_EXPECTED(summarize(std::vector<double>{}), llvm::Failed());
  EXPECT_THAT_EXPECTED(summarize(std::vector<double>{
                           1, std::numeric_limits<double>::quiet_NaN()}),
                       llvm::Failed());
  EXPECT_THAT_EXPECTED(
      summarize(std::vector<double>{std::numeric_limits<double>::infinity()}),
      llvm::Failed());
}

TEST(Stats, PercentileEndpoints) {
  std::vector<double> sorted = {1, 2, 3};
  EXPECT_DOUBLE_EQ(percentileOfSorted(sorted, 0), 1);
  EXPECT_DOUBLE_EQ(percentileOfSorted(sorted, 100), 3);
  EXPECT_DOUBLE_EQ(percentileOfSorted(sorted, 50), 2);
}

} // namespace
