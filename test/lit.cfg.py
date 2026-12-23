# -*- Python -*-
#
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Derived in shape from mlir/examples/standalone/test/lit.cfg.py.

import os

import lit.formats
from lit.llvm import llvm_config

config.name = "NPU"

# On Windows there is no bash, so llvm_config.use_lit_shell is true and lit
# runs RUN lines with its own internal shell. That shell understands pipes,
# redirection, `not` and `env`, and nothing more, which is why RUN lines in
# this suite stay within that subset rather than reaching for shell builtins.
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

# .test files drive a tool on a fixture in Inputs (npu-objdump on a blob)
# rather than on the IR in the test file itself.
config.suffixes = [".mlir", ".test"]

config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.npu_obj_root, "test")

config.npu_tools_dir = os.path.join(config.npu_obj_root, "bin")
config.npu_libs_dir = os.path.join(config.npu_obj_root, "lib")

config.substitutions.append(("%PATH%", config.environment["PATH"]))
config.substitutions.append(("%shlibext", config.llvm_shlib_ext))
config.substitutions.append(("%npu_libs", config.npu_libs_dir))
config.substitutions.append(("%npu_src_root", config.npu_src_root))

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])

llvm_config.use_default_substitutions()

# Inputs directories hold auxiliary files for the tests beside them. Python is
# the pytest tree, which pytest runs, not lit.
config.excludes = [
    "Inputs",
    "Python",
    "CMakeLists.txt",
    "README.txt",
    "LICENSE.txt",
]

# Unit is a nested suite with its own site config, found by lit's suite
# discovery. When the unit tests are configured off there is no site config
# for it in the build tree, and lit would then load Unit/lit.cfg.py from the
# source tree alone and fail on the paths only the site config provides.
if not config.npu_enable_unittests:
    config.excludes.append("Unit")

llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.npu_tools_dir, config.llvm_tools_dir]
tools = [
    "npu-objdump",
    "npu-opt",
    "npu-translate",
]
llvm_config.add_tool_substitutions(tools, tool_dirs)

# %python is the interpreter CMake found, which is the one lit itself runs on.
# Quoted, because on a machine where it lives under "Program Files" the
# internal shell would otherwise split the path at the space.
python_exe = config.python_executable
if " " in python_exe:
    python_exe = f'"{python_exe}"'
config.substitutions.append(("%python", python_exe))

# The MLIR Python bindings resolve only out of the LLVM tree; they are not pip
# installed and lit does not inherit the developer's shell. The feature is set
# only when CMake found them, and test/Bindings requires it.
if config.npu_have_mlir_python_bindings:
    config.available_features.add("mlir-python-bindings")
    python_path = [config.mlir_python_packages_dir]
    if "PYTHONPATH" in os.environ:
        python_path += [os.environ["PYTHONPATH"]]
    llvm_config.with_environment("PYTHONPATH", python_path, append_path=True)
