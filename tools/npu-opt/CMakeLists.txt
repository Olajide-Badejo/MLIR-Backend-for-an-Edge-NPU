# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The target shape follows mlir/examples/standalone/standalone-opt/
# CMakeLists.txt from the LLVM project. The dialect and pass libraries come
# through NPURegistration's PUBLIC link interface.

set(LIBS
    MLIROptLib
    NPURegistration
  )

add_llvm_executable(npu-opt npu-opt.cpp)

llvm_update_compile_flags(npu-opt)
target_link_libraries(npu-opt PRIVATE ${LIBS})

mlir_check_all_link_libraries(npu-opt)
