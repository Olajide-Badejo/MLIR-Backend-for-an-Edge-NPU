# -*- Python -*-
#
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Derived in shape from mlir/test/Unit/lit.cfg.py. Runs every GoogleTest
# binary under build/unittests whose name ends in "Tests" (".exe" is added on
# Windows by the format itself), one lit result per gtest case.

import os

import lit.formats

config.name = "NPU-Unit"

config.suffixes = []

config.test_exec_root = os.path.join(config.npu_obj_root, "unittests")
config.test_source_root = config.test_exec_root

config.test_format = lit.formats.GoogleTest(config.llvm_build_mode, "Tests")

for var in ["HOME", "TMP", "TEMP"]:
    if var in os.environ:
        config.environment[var] = os.environ[var]
