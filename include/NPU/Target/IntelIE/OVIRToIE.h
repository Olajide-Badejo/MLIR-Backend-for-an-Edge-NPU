//===- OVIRToIE.h - Emit ovir as Intel's IE dialect text --------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The hybrid path's emitter (N2, ADR 0065): an ovir module written as the
// text of an IE dialect module of Intel's NPU compiler, the level its
// `vpux-opt --default-hw-mode` starts from. This project builds against
// upstream MLIR and cannot link Intel's dialects, so the hand-off is text
// that Intel's parser reads: one `net.NetworkInfo` op naming the inputs and
// outputs as Intel's importer would from the OpenVINO IR the serializer
// writes for the same module, and one function of `IE` ops and
// `const.Declare` constants.
//
// The emitter maps each ovir op it covers one to one onto the IE op Intel's
// importer creates for the same OpenVINO op, and refuses every other op with
// a named diagnostic. It makes no decision of its own: the precision policy
// (ADR 0033) has already run, in the ovir module the OpenVINO IR route
// serializes.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_INTELIE_OVIRTOIE_H
#define NPU_TARGET_INTELIE_OVIRTOIE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

namespace mlir::ovir {

/// Writes the one function of `module` as an Intel IE dialect module, in the
/// custom op form, to `os`. Fails, with a diagnostic on the module or the
/// op, when the module holds anything the emitter does not cover; nothing is
/// written then.
LogicalResult translateToIntelIE(ModuleOp module, raw_ostream &os);

/// Registers `--ovir-to-intel-ie` with mlir-translate's registry.
void registerOVIRToIntelIETranslation();

} // namespace mlir::ovir

#endif // NPU_TARGET_INTELIE_OVIRTOIE_H
