//===- npu-translate.cpp - Translations out of this project's IR ----------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// MlirTranslateMain over this project's translations. One so far:
//
//   npu-translate --ovir-to-ir --ir-weights=model.bin model.ovir.mlir \
//       -o model.xml
//
// writes an ovir module as OpenVINO IR (ADR 0035).
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/OpenVINOIR/OVIRToIR.h"

#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

int main(int argc, char **argv) {
  mlir::ovir::registerOVIRToIRTranslation();
  return mlir::failed(mlir::mlirTranslateMain(
      argc, argv, "Translations out of this project's IR\n"));
}
