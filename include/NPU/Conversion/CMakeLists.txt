# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The conversion passes' declarations and registration, generated from
# Passes.td in the shape of mlir/include/mlir/Conversion/CMakeLists.txt.

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name NPUConversion)
add_public_tablegen_target(NPUConversionPassIncGen)
