//===- OVIRToNative.h - An ovir module as a native NPU blob -----*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The native backend's front (N3, ADR 0066): it reads the ovir module the
// default path serializes (after the precision policy of ADR 0033), finds
// the one convolution the native emitter covers, and hands it to
// Emitter.h. Everything outside the subset is refused by name, on the op
// that is outside it, and nothing is written for a refused module:
//
//  - a module with other than one function, or anything beside it;
//  - other than one input and one output, or one that is not a static
//    1xCxHxW tensor of f16;
//  - an op other than ovir.Constant, one ovir.Convolution and an optional
//    ovir.Add of a constant per channel bias to its result;
//  - a second convolution, a dilation other than 1, a filter that is not a
//    constant of f16;
//  - a layer the emitter does not cover (Emitter.h, `refusal`): channel
//    alignment, the permute's H*W, kernel, stride and pad limits, a plan
//    that does not fit one tile's CMX;
//  - a request for more than one tile (`--native-tiles`).
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H
#define NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H

#include "NPU/Target/NPUNative/Emitter.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

namespace mlir::ovir {

/// The layer `module` holds, or failure with a diagnostic naming what the
/// native emitter does not cover.
FailureOr<npu::native::ConvLayer> extractNativeLayer(ModuleOp module);

/// Registers `--ovir-to-native` (the blob) and `--ovir-to-native-trace`
/// (every value the emitter writes, with its rule, one per line).
void registerOVIRToNativeTranslation();

} // namespace mlir::ovir

#endif // NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H
