//===- Registration.h - What this project's tools register -----*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The one place that decides which dialects, extensions and passes this
// project's tools know about. npu-opt calls it, and the unit tests call it, so
// a test of the registry is a test of exactly what the driver registers rather
// than of a copy that could drift.
//
// It registers this project's npu dialect (from P2) and the upstream MLIR
// dialects, extensions and passes. P4 adds the ovir dialect, the
// conversion passes and the -O0 pipeline.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_REGISTRATION_H
#define NPU_REGISTRATION_H

namespace mlir {
class DialectRegistry;

namespace npu {

/// Adds every dialect and dialect extension this project's tools accept to
/// `registry`.
void registerAllDialects(DialectRegistry &registry);

/// Registers every pass and pass pipeline this project's tools accept with the
/// global pass registry. Safe to call more than once.
void registerAllPasses();

} // namespace npu
} // namespace mlir

#endif // NPU_REGISTRATION_H
