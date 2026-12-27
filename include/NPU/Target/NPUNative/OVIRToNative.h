//===- OVIRToNative.h - An ovir module as a native NPU blob -----*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The native backend's front (N3, ADR 0066; N4, ADR 0067): it reads the
// ovir module the default path serializes (after the precision policy of
// ADR 0033) and hands it to one of two writers. A module goes to N3's
// emitter (Emitter.h) when one tile is asked for and its function holds no
// ovir.Convert, ovir.Relu or ovir.Multiply and at most one convolution;
// every other module goes to N4's program writer (Network.h). Everything
// outside a writer's subset is refused by name, on the op that is outside
// it, and nothing is written for a refused module:
//
//  - a module with other than one function, or anything beside it; a
//    request for other than 1 to 3 tiles (`--native-tiles`);
//  - for N3: other than one input and one output, or one that is not a
//    static 1xCxHxW tensor of f16; an op other than ovir.Constant, one
//    ovir.Convolution and an optional ovir.Add of a constant per channel
//    bias to its result; a dilation other than 1, a filter that is not a
//    constant of f16; a layer the emitter does not cover (Emitter.h,
//    `refusal`);
//  - for N4: a boundary other than a static 1xCxHxW tensor of f16 or f32;
//    an op that does not continue the chain from the input (a convolution,
//    its bias add, channel scale and ReLU, one residual add of the input
//    and its ReLU, the boundary conversions); a value used twice; a
//    network the writer does not cover (Network.h, `networkRefusal`).
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H
#define NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H

#include "NPU/Target/NPUNative/Emitter.h"
#include "NPU/Target/NPUNative/Network.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

namespace mlir::ovir {

/// The layer `module` holds, or failure with a diagnostic naming what the
/// native emitter does not cover.
FailureOr<npu::native::ConvLayer> extractNativeLayer(ModuleOp module);

/// The network `module` holds for N4's program writer on `tiles` tiles, or
/// failure with a diagnostic naming what the writer does not cover.
FailureOr<npu::native::Network> extractNetwork(ModuleOp module, unsigned tiles);

/// Registers `--ovir-to-native` (the blob) and `--ovir-to-native-trace`
/// (every value the emitter writes, with its rule, one per line).
void registerOVIRToNativeTranslation();

} // namespace mlir::ovir

#endif // NPU_TARGET_NPUNATIVE_OVIRTONATIVE_H
