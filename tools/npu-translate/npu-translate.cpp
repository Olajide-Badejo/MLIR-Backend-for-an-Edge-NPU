//===- npu-translate.cpp - Translations out of this project's IR ----------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// MlirTranslateMain over this project's translations:
//
//   npu-translate --ovir-to-ir --ir-weights=model.bin model.ovir.mlir \
//       -o model.xml
//
// writes an ovir module as OpenVINO IR (ADR 0035), and
//
//   npu-translate --ovir-to-intel-ie model.ovir.mlir -o model.ie.mlir
//
// writes it as the text of an Intel NPU compiler IE dialect module, the
// hybrid path's hand-off to Intel's vpux-opt (N2, ADR 0065), and
//
//   npu-translate --ovir-to-native model.ovir.mlir -o model.blob
//
// writes it as an NPU 5010 blob with this project's own emitter, for the one
// convolution it covers (N3, ADR 0066).
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/IntelIE/OVIRToIE.h"
#include "NPU/Target/NPUNative/OVIRToNative.h"
#include "NPU/Target/OpenVINOIR/OVIRToIR.h"

#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

int main(int argc, char **argv) {
  mlir::ovir::registerOVIRToIRTranslation();
  mlir::ovir::registerOVIRToIntelIETranslation();
  mlir::ovir::registerOVIRToNativeTranslation();
  return mlir::failed(mlir::mlirTranslateMain(
      argc, argv, "Translations out of this project's IR\n"));
}
