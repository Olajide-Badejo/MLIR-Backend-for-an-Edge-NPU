//===- Profile.cpp - Lining up the layer profiles of several runs ---------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Profile.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"

using namespace npu::rt;

static llvm::Error profileError(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

llvm::Expected<LayerAlignment>
npu::rt::alignLayersByName(llvm::ArrayRef<std::vector<std::string>> runs,
                           size_t reference) {
  if (reference >= runs.size())
    return profileError("the reference run " + llvm::Twine(reference) +
                        " is not one of the " + llvm::Twine(runs.size()) +
                        " runs");
  const std::vector<std::string> &names = runs[reference];
  LayerAlignment alignment;
  for (size_t r = 0; r < runs.size(); ++r) {
    const std::vector<std::string> &run = runs[r];
    llvm::StringMap<size_t> position;
    for (size_t i = 0; i < run.size(); ++i)
      if (!position.try_emplace(run[i], i).second)
        return profileError("run " + llvm::Twine(r) + " lists layer '" +
                            run[i] + "' twice");
    if (run.size() != names.size())
      return profileError("run " + llvm::Twine(r) + " lists " +
                          llvm::Twine(run.size()) + " layers, the reference " +
                          llvm::Twine(names.size()));
    std::vector<size_t> index;
    index.reserve(names.size());
    bool reordered = false;
    for (size_t l = 0; l < names.size(); ++l) {
      auto it = position.find(names[l]);
      if (it == position.end())
        return profileError("run " + llvm::Twine(r) + " has no layer '" +
                            names[l] + "'");
      reordered |= it->second != l;
      index.push_back(it->second);
    }
    alignment.runsReordered += reordered ? 1 : 0;
    alignment.index.push_back(std::move(index));
  }
  return alignment;
}
