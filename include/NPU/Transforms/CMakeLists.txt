# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The npu dialect's transformation passes (P7 adds the first, the
# quantization pass of ADR 0049), generated from Passes.td like the
# conversion passes beside them.

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name NPUTransforms)
add_public_tablegen_target(NPUTransformsPassIncGen)
