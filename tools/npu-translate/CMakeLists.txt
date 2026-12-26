# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The translation driver, in the shape of mlir/tools/mlir-translate: the
# registered translations over MlirTranslateMain: --ovir-to-ir (P4, ADR
# 0035) and --ovir-to-intel-ie (N2, ADR 0065).

add_llvm_executable(npu-translate npu-translate.cpp)

llvm_update_compile_flags(npu-translate)
target_link_libraries(npu-translate PRIVATE
  MLIRTranslateLib
  NPUTargetIntelIE
  NPUTargetOpenVINOIR
  )

mlir_check_all_link_libraries(npu-translate)
