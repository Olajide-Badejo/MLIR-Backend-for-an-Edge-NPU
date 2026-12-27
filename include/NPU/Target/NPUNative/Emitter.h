//===- Emitter.h - The native emitter of N3 ---------------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// N3, Stage D (ADR 0066): this project's own lowering of one FP16
// convolution to the ELF the NPU 5010 driver loads, on one tile, under full
// workload management with pages (FWLM_V1_PAGES, barriers programmed by
// DMA).
//
// The emitter writes the program Intel's compiler writes for this layer
// class on one tile (experiments/n3/reference-compile.json): the input is
// brought to CMX by two DMAs, one per DMA engine; a DPU elementwise task
// turns its NCHW layout into NHWC (Intel's NCE permute); the convolution
// runs as a second DPU task with a weight table; two DMAs return the NCHW
// result. Every byte comes from a rule of Intel's public sources at the
// pinned revisions or of docs/HARDWARE_NOTES.md, and each value written to
// a descriptor is recorded with the rule it follows (`trace`). No byte is
// copied from an Intel blob.
//
// The layer is described here without MLIR, so that the encoder can be
// tested on its own; OVIRToNative.h reads it from an ovir module.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_TARGET_NPUNATIVE_EMITTER_H
#define NPU_TARGET_NPUNATIVE_EMITTER_H

#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace npu::native {

/// One convolution with an optional per channel bias, FP16 throughout,
/// batch 1, group 1, dilation 1, NCHW at the network boundary.
struct ConvLayer {
  int64_t inC = 0, inH = 0, inW = 0;
  int64_t outC = 0;
  int64_t kernelH = 0, kernelW = 0;
  int64_t strideH = 1, strideW = 1;
  int64_t padTop = 0, padLeft = 0, padBottom = 0, padRight = 0;
  /// The filter, OIHW, as FP16 bit patterns.
  std::vector<uint16_t> weights;
  /// The bias, one FP16 bit pattern per output channel; empty for none.
  std::vector<uint16_t> bias;

  /// The names the metadata carries, as Intel's importer would give them
  /// for the OpenVINO IR the serializer writes from the same module (the
  /// naming rules of lib/Target/IntelIE/OVIRToIE.cpp).
  std::string networkName = "main";
  std::string inputName = "input";
  std::vector<std::string> inputTensorNames = {"input"};
  std::string outputName = "output";
  std::string outputFriendlyName = "output";
  std::vector<std::string> outputTensorNames = {"output"};

  int64_t outH() const {
    return (inH + padTop + padBottom - kernelH) / strideH + 1;
  }
  int64_t outW() const {
    return (inW + padLeft + padRight - kernelW) / strideW + 1;
  }
};

/// One value the emitter wrote and the rule it follows.
struct TraceEntry {
  /// The section and, for a descriptor, its index and the register field
  /// (`task.dma.0.0[3] dma_cfg_fields.dma_cfg_fields_ord`).
  std::string where;
  uint64_t value = 0;
  std::string rule;
};

struct NativeBlob {
  /// The ELF, padded with zeros to a 4096 byte boundary as OpenVINO hands
  /// it to the driver (docs/HARDWARE_NOTES.md ELFW-06).
  std::vector<uint8_t> bytes;
  std::vector<TraceEntry> trace;
};

/// The number of tiles the emitter writes for. A request for more is
/// refused by name.
constexpr unsigned kNativeTiles = 1;

/// Why the emitter does not cover `layer`, or an empty string when it
/// does. The reasons name the rule that bounds the subset.
std::string refusal(const ConvLayer &layer);

/// The blob of `layer`. Fails with the refusal when `refusal` is not empty,
/// and with a named error if a value does not fit its field.
llvm::Expected<NativeBlob> emitConv(const ConvLayer &layer);

} // namespace npu::native

#endif // NPU_TARGET_NPUNATIVE_EMITTER_H
