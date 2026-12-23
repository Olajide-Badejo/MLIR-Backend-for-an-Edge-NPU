//===- Stats.h - Summary statistics of a timing sample ----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Law 4 asks for distributions, not points. A Summary is what npu-run writes
// for each timed quantity: n, min, max, mean, median and the 5th, 25th, 75th
// and 95th percentiles. Percentiles interpolate linearly between order
// statistics, NumPy's default ("linear", Hyndman and Fan type 7), so a
// number npu-run prints and the same number recomputed with numpy.percentile
// from the per iteration samples in its JSON agree.
//
// The bootstrap interval of spec Section 15 belongs to the measurement
// harness (P5), which has the samples; it is not computed here.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_STATS_H
#define NPU_RUNTIME_STATS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>

namespace npu::rt {

struct Summary {
  size_t n = 0;
  double min = 0, max = 0, mean = 0, median = 0;
  double p5 = 0, p25 = 0, p75 = 0, p95 = 0;
};

/// The percentile `p` (0 to 100) of an ascending sorted, non-empty sample,
/// by linear interpolation between the order statistics at
/// floor(p / 100 * (n - 1)) and the next one.
double percentileOfSorted(llvm::ArrayRef<double> sorted, double p);

/// Summarises a sample. Fails on an empty sample, and on a NaN or infinite
/// value, rather than returning numbers that describe nothing.
llvm::Expected<Summary> summarize(llvm::ArrayRef<double> samples);

} // namespace npu::rt

#endif // NPU_RUNTIME_STATS_H
