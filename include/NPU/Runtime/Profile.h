//===- Profile.h - Lining up the layer profiles of several runs -*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The driver lists a run's profiled layers in an order of its own, and that
// order is not the same from run to run: in a model whose branches can run
// side by side (a squeeze and excitation block, an attention block), two
// layers trade places between one run and the next. A per layer sample
// built by position then mixes two layers' durations (D-0086). The layers of
// every run are lined up by name instead, which a blob makes unique.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_PROFILE_H
#define NPU_RUNTIME_PROFILE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <string>
#include <vector>

namespace npu::rt {

struct LayerAlignment {
  /// index[r][l] is the position in run r of the reference run's layer l.
  std::vector<std::vector<size_t>> index;
  /// How many runs list the layers in an order other than the reference
  /// run's.
  size_t runsReordered = 0;
};

/// Lines up the layer names of every run with those of run `reference`.
/// Fails, naming the first offending layer, when a name repeats within a
/// run or a run's names are not the reference run's names; position is
/// then no fallback, because it is what goes wrong.
llvm::Expected<LayerAlignment>
alignLayersByName(llvm::ArrayRef<std::vector<std::string>> runs,
                  size_t reference);

} // namespace npu::rt

#endif // NPU_RUNTIME_PROFILE_H
