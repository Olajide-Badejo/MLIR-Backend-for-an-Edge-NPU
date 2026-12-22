# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The spec's P0 row asks for the MLIR Python bindings to be verified. This
# imports them from the LLVM tree, parses a func module, and checks it prints
# back, which needs the native extension to load in this interpreter: the
# check that fails if the bindings were built for another Python.
#
# REQUIRES: mlir-python-bindings
# RUN: %python %s | FileCheck %s

import os

from mlir import ir

# Where the package came from, so the test fails if some other mlir on the
# path shadowed the LLVM tree's bindings.
print("bindings:", os.path.dirname(os.path.abspath(ir.__file__)))

with ir.Context() as ctx, ir.Location.unknown():
    module = ir.Module.parse("""
        func.func @double(%x: f32) -> f32 {
          %0 = arith.addf %x, %x : f32
          return %0 : f32
        }
        """)
    assert module.operation.verify()
    print(module)

# CHECK: bindings: {{.*}}python_packages{{[/\\]}}mlir_core{{[/\\]}}mlir
# CHECK: func.func @double(%arg0: f32) -> f32
# CHECK: arith.addf %arg0, %arg0 : f32
