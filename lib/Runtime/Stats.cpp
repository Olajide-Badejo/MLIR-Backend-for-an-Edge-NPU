//===- Stats.cpp - Summary statistics of a timing sample ------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Stats.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

namespace npu::rt {

double percentileOfSorted(llvm::ArrayRef<double> sorted, double p) {
  assert(!sorted.empty() && "percentile of an empty sample");
  if (sorted.size() == 1)
    return sorted.front();
  double rank = p / 100.0 * static_cast<double>(sorted.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(rank));
  if (lo >= sorted.size() - 1)
    return sorted.back();
  double frac = rank - static_cast<double>(lo);
  return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

llvm::Expected<Summary> summarize(llvm::ArrayRef<double> samples) {
  if (samples.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot summarise an empty sample");
  std::vector<double> sorted(samples.begin(), samples.end());
  for (double v : sorted)
    if (!std::isfinite(v))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "the sample holds a NaN or infinity");
  std::sort(sorted.begin(), sorted.end());
  Summary s;
  s.n = sorted.size();
  s.min = sorted.front();
  s.max = sorted.back();
  double sum = 0;
  for (double v : sorted)
    sum += v;
  s.mean = sum / static_cast<double>(s.n);
  s.median = percentileOfSorted(sorted, 50);
  s.p5 = percentileOfSorted(sorted, 5);
  s.p25 = percentileOfSorted(sorted, 25);
  s.p75 = percentileOfSorted(sorted, 75);
  s.p95 = percentileOfSorted(sorted, 95);
  return s;
}

} // namespace npu::rt
