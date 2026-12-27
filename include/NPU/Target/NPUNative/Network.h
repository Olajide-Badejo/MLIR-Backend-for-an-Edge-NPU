//===- Network.h - N4's program writer: networks and tiles ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The program writer of N4 (ADR 0067), behind npu-translate --ovir-to-native
// with --native-tiles from 1 to 3 when the module is more than N3's one
// convolution, or when more than one tile is asked for. It writes, for the
// NPU 5010 and from the public sources' rules only (docs/HARDWARE_NOTES.md,
// PLAN-01 to PLAN-20):
//
//  - a chain of FP16 convolutions from the network's input, each with an
//    optional constant bias, constant per-channel scale and ReLU, in that
//    order; channels that are not a multiple of 16 are padded with zeros;
//  - optionally a residual add of the chain's result and the network's
//    input, with an optional ReLU, written as FP16 or FP32;
//  - an FP32 input converted to FP16 by a DMA;
//  - on 1, 2 or 3 tiles, split over height: each tile computes a band of
//    output rows from a band of input rows widened by the convolutions'
//    halos, alone (PLAN-20).
//
// The plan (tasks, order, barriers, buffers, DMA ports) is the writer's
// own, stated in Program.cpp; every value it writes is traced with its rule.
// Anything else is refused by name (`networkRefusal`) and nothing is
// written. N3's single convolution on one tile keeps N3's emitter
// (Emitter.h), whose blob is unchanged.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_NPUNATIVE_NETWORK_H
#define NPU_TARGET_NPUNATIVE_NETWORK_H

#include "NPU/Target/NPUNative/Emitter.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace npu::native {

/// The tiles of the NPU 5010 (DPU_GROUPS_3, VC src/dialect/VPU/IR/
/// attributes.cpp:56).
constexpr unsigned kMaxNativeTiles = 3;

/// One convolution of a network's chain.
struct NetConv {
  int64_t inC = 0, outC = 0;
  int64_t kernelH = 0, kernelW = 0;
  int64_t strideH = 1, strideW = 1;
  int64_t padTop = 0, padLeft = 0, padBottom = 0, padRight = 0;
  /// The filter, OIHW, as FP16 bit patterns.
  std::vector<uint16_t> weights;
  /// One FP16 bit pattern per output channel, or empty for none: the bias
  /// added to the convolution's result, then the scale it is multiplied by.
  std::vector<uint16_t> bias;
  std::vector<uint16_t> scale;
  /// A ReLU after the scale.
  bool relu = false;
};

/// A network the program writer covers: a 1xCxHxW input, a chain of
/// convolutions, and optionally a residual add of the chain's result and
/// the input.
struct Network {
  int64_t C = 0, H = 0, W = 0;
  /// The element types at the boundary: FP32 when set, else FP16. Inside,
  /// everything is FP16.
  bool f32Input = false, f32Output = false;
  std::vector<NetConv> convs;
  bool residual = false;
  bool residualRelu = false;

  /// The names the metadata carries (as for ConvLayer).
  std::string networkName = "main";
  std::string inputName = "input";
  std::vector<std::string> inputTensorNames = {"input"};
  std::string outputName = "output";
  std::string outputFriendlyName = "output";
  std::vector<std::string> outputTensorNames = {"output"};

  /// The shape of the network's output.
  int64_t outC() const;
  int64_t outH() const;
  int64_t outW() const;
};

/// Why the program writer does not cover `network` on `tiles` tiles, or
/// empty when it does.
std::string networkRefusal(const Network &network, unsigned tiles);

/// The blob of `network` on `tiles` tiles, with the trace of every value.
/// Fails with the refusal when `networkRefusal` is not empty.
llvm::Expected<NativeBlob> emitNetwork(const Network &network, unsigned tiles);

} // namespace npu::native

#endif // NPU_TARGET_NPUNATIVE_NETWORK_H
