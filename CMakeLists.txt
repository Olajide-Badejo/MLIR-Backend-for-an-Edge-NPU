# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The structure of this file follows mlir/examples/standalone/CMakeLists.txt
# from the LLVM project, which is the supported way to build an out of tree
# MLIR project. The part that is recognisably that example is marked below.
#
# Configure against a built or installed LLVM and MLIR (llvmorg-23.1.8, see
# docs/adr/0015 and docs/BUILD.md):
#
#   cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
#         -DMLIR_DIR=C:/dev/llvm-project/build/lib/cmake/mlir
#         -DPython3_EXECUTABLE=C:/dev/npu-mlir/.venv/Scripts/python.exe

cmake_minimum_required(VERSION 3.28)
project(npu-mlir VERSION 3.0.0 LANGUAGES CXX C)

# LLVM 23 builds as C++17. This project builds as C++20 against it, which is
# safe in one direction only: our headers may use C++20, LLVM's never require
# it, and nothing here relies on a C++20 feature crossing into LLVM's ABI.
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++20 modules are used. With C++20, Ninja and MSVC, CMake otherwise scans
# every source for module dependencies, the MSVC std module interfaces
# included, which costs build steps and prints D9025 warnings for nothing.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- begin: derived from the LLVM standalone example ------------------------
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
# --- end: derived from the LLVM standalone example --------------------------

# MSVC conformance. HandleLLVMOptions already appends /permissive- and
# /Zc:__cplusplus to the global flags today; they are stated here as well so
# that this project's conformance is its own decision and does not silently
# change if upstream ever drops one. /utf-8 is not set upstream at all and is
# needed here: without it MSVC reads a BOM-less source file in the system code
# page, and a non-ASCII character in a test string or a diagnostic would mean
# something different on a machine with another locale.
if(MSVC)
  add_compile_options(/permissive- /Zc:__cplusplus /utf-8)
endif()

# C++ line coverage under MSVC (ADR 0043). Microsoft.CodeCoverage.Console,
# which ships with Visual Studio 2022 (Build Tools included), instruments a
# binary at run time from its debug information, so a coverage build only
# adds that: /Z7 puts the debug information in each object (no PDB server,
# safe under Ninja's parallel compiles) and /DEBUG /PROFILE writes a PDB the
# instrumenter can use. Code generation is unchanged.
option(NPU_ENABLE_COVERAGE "Build with the debug information MSVC code coverage needs." OFF)
if(NPU_ENABLE_COVERAGE)
  if(NOT MSVC)
    message(FATAL_ERROR "NPU_ENABLE_COVERAGE supports MSVC only (ADR 0043).")
  endif()
  add_compile_options(/Z7)
  add_link_options(/DEBUG:FULL /PROFILE)
endif()

# lit runs with this interpreter, and the MLIR Python bindings test imports the
# bindings into it, so it must be the minor version the bindings were built
# for. The LLVM build used Python 3.12 (docs/BUILD.md). An out of tree project
# gets no Python3_EXECUTABLE from MLIRConfig, and without one add_lit_target
# would hand llvm-lit.py to whatever the shell associates with .py files.
find_package(Python3 3.12...<3.13 REQUIRED COMPONENTS Interpreter)

# The path goes into test/lit.site.cfg.py as a Python string literal, so it
# must use forward slashes. A path given with backslashes, which is what
# actions/setup-python reports on Windows, would otherwise be read with
# escape sequences: "\x64" in C:\hostedtoolcache\...\x64\python.exe becomes
# the letter d.
cmake_path(CONVERT "${Python3_EXECUTABLE}" TO_CMAKE_PATH_LIST NPU_PYTHON_EXECUTABLE)
message(STATUS "Python for lit and the bindings test: ${NPU_PYTHON_EXECUTABLE}")

# FindPython has a second spelling, Python_EXECUTABLE, which LLVM's own
# configure reads and which docs/BUILD.md therefore asks for alongside
# Python3_EXECUTABLE. This project builds no Python extension and does not
# need it, but when it is given it must name the same interpreter, or a later
# phase that does look it up would silently use another Python (the trap
# recorded in docs/BUILD.md).
if(DEFINED Python_EXECUTABLE)
  cmake_path(CONVERT "${Python_EXECUTABLE}" TO_CMAKE_PATH_LIST _npu_python_alt)
  set(_npu_python_main "${NPU_PYTHON_EXECUTABLE}")
  if(WIN32)
    # Windows paths are case insensitive.
    string(TOLOWER "${_npu_python_alt}" _npu_python_alt)
    string(TOLOWER "${_npu_python_main}" _npu_python_main)
  endif()
  if(NOT _npu_python_alt STREQUAL _npu_python_main)
    message(FATAL_ERROR
      "Python_EXECUTABLE (${Python_EXECUTABLE}) and Python3_EXECUTABLE "
      "(${Python3_EXECUTABLE}) name different interpreters. Pass the same one "
      "for both; see docs/BUILD.md.")
  endif()
endif()

# lit -sv is what the standalone example defaults to.
set(LLVM_LIT_ARGS "-sv" CACHE STRING "Default options for lit")

set(NPU_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(NPU_BINARY_DIR ${PROJECT_BINARY_DIR})

# ---------------------------------------------------------------------------
# The MLIR Python bindings.
#
# They are not pip installed. They live in the LLVM tree this project is
# configured against, at a path that differs between a build tree and an
# install prefix, so both are tried. MLIR_DIR is <root>/lib/cmake/mlir in
# either case, which is what <root> is derived from.
#
# If the LLVM was built with the bindings and they cannot be found, configure
# stops. The spec's P0 row asks for the bindings to be verified, and a lit test
# that reports UNSUPPORTED because a path was wrong would look like a choice
# rather than a fault. An LLVM built without the bindings gets a status line
# and the test is UNSUPPORTED, which lit prints in its summary.
# ---------------------------------------------------------------------------
get_filename_component(NPU_LLVM_ROOT "${MLIR_DIR}/../../.." ABSOLUTE)
set(NPU_MLIR_PYTHON_CANDIDATES
    "${NPU_LLVM_ROOT}/tools/mlir/python_packages/mlir_core"
    "${NPU_LLVM_ROOT}/python_packages/mlir_core")
if(NOT MLIR_PYTHON_PACKAGES_DIR)
  foreach(candidate IN LISTS NPU_MLIR_PYTHON_CANDIDATES)
    # mlir/ir.py rather than mlir/__init__.py: the bindings package is a
    # namespace package and ships no __init__.py at all.
    if(EXISTS "${candidate}/mlir/ir.py")
      set(MLIR_PYTHON_PACKAGES_DIR "${candidate}")
      break()
    endif()
  endforeach()
endif()
set(MLIR_PYTHON_PACKAGES_DIR "${MLIR_PYTHON_PACKAGES_DIR}"
    CACHE PATH "Directory holding the MLIR Python bindings package")
# Forward slashes, for the same reason as the Python path above.
cmake_path(CONVERT "${MLIR_PYTHON_PACKAGES_DIR}" TO_CMAKE_PATH_LIST
           NPU_MLIR_PYTHON_PACKAGES_DIR)

set(NPU_HAVE_MLIR_PYTHON_BINDINGS OFF)
if(MLIR_ENABLE_BINDINGS_PYTHON)
  if(NOT EXISTS "${NPU_MLIR_PYTHON_PACKAGES_DIR}/mlir/ir.py")
    message(FATAL_ERROR
      "The LLVM at ${NPU_LLVM_ROOT} was built with the MLIR Python bindings, "
      "but they were not found in any of: ${NPU_MLIR_PYTHON_CANDIDATES}. Set "
      "MLIR_PYTHON_PACKAGES_DIR to its python_packages/mlir_core directory.")
  endif()
  set(NPU_HAVE_MLIR_PYTHON_BINDINGS ON)
  message(STATUS "MLIR Python bindings: ${NPU_MLIR_PYTHON_PACKAGES_DIR}")
else()
  message(STATUS
    "MLIR Python bindings: the LLVM was built without them, so the bindings "
    "lit test will report UNSUPPORTED.")
endif()

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${NPU_SOURCE_DIR}/include)
include_directories(${NPU_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

# ---------------------------------------------------------------------------
# GoogleTest, out of tree, from either of two sources.
#
# LLVM's add_unittest hard codes the llvm_gtest target, so it cannot use any
# other GoogleTest. This project therefore finds one itself and both paths end
# at NPU_GTEST_LIBRARIES, so unittests/ never has to know which was taken. The
# logic is v2's (git show v2:CMakeLists.txt), simplified for an LLVM built with
# LLVM_INSTALL_GTEST=ON, which exports llvm_gtest with its include directories
# on the target's interface from the build tree and the install prefix alike.
#
# 1. llvm_gtest and llvm_gtest_main, from LLVMConfig. Preferred, because it is
#    the GoogleTest LLVM itself was built and tested with, compiled with the
#    same flags and the same RTTI setting.
# 2. A system GoogleTest package, through find_package(GTest).
#
# Finding neither is a configure error unless the unit tests are explicitly
# turned off. "The tests were not built" and "the tests passed" must never look
# the same from the outside.
# ---------------------------------------------------------------------------
option(NPU_ENABLE_UNITTESTS "Build the GoogleTest unit tests and run them in check-npu." ON)

if(NPU_ENABLE_UNITTESTS)
  if(TARGET llvm_gtest AND TARGET llvm_gtest_main)
    message(STATUS "GoogleTest: using LLVM's llvm_gtest and llvm_gtest_main.")
    set(NPU_GTEST_LIBRARIES llvm_gtest_main llvm_gtest)
  else()
    find_package(GTest QUIET)
    if(GTest_FOUND OR GTEST_FOUND)
      message(STATUS "GoogleTest: using the system GoogleTest package.")
      set(NPU_GTEST_LIBRARIES GTest::gtest_main GTest::gtest)
    else()
      message(FATAL_ERROR
        "GoogleTest: the LLVM at ${NPU_LLVM_ROOT} exports no llvm_gtest target "
        "(it needs LLVM_INSTALL_GTEST=ON for an install prefix) and no system "
        "GoogleTest package was found. Install one, or configure with "
        "-DNPU_ENABLE_UNITTESTS=OFF to build without the unit tests on purpose.")
    endif()
  endif()
else()
  message(STATUS
    "GoogleTest: NPU_ENABLE_UNITTESTS is OFF, so no unit test binary is built "
    "and check-npu runs the lit suite only.")
endif()

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
if(NPU_ENABLE_UNITTESTS)
  add_subdirectory(unittests)
endif()
add_subdirectory(test)

# ---------------------------------------------------------------------------
# npu-dialect-doc
#
# Regenerates docs/DIALECT_REFERENCE.md (the npu dialect) and, from P4,
# docs/OVIR_REFERENCE.md (the ovir dialect) from the ODS source, so a
# reference cannot drift from the dialect it documents. The generated file is committed
# and CI regenerates it and diffs, which is what makes the drift a build
# failure rather than a thing somebody notices months later.
#
# The generation itself is add_mlir_doc in include/NPU/Dialect/*/IR. This
# target is the copy step plus the header that says the file is generated, and
# it is separate so that the committed file carries that header while the raw
# mlir-tblgen output does not have to. Ported from 2.0.0 (ADR 0025).
# ---------------------------------------------------------------------------
add_custom_target(npu-dialect-doc
  COMMAND ${CMAKE_COMMAND}
          -DGENERATED=${CMAKE_BINARY_DIR}/docs/NPU/NPUDialectReference.md
          -DOUTPUT=${NPU_SOURCE_DIR}/docs/DIALECT_REFERENCE.md
          -P ${NPU_SOURCE_DIR}/cmake/WriteDialectReference.cmake
  COMMAND ${CMAKE_COMMAND}
          -DGENERATED=${CMAKE_BINARY_DIR}/docs/OVIR/OVIRDialectReference.md
          -DOUTPUT=${NPU_SOURCE_DIR}/docs/OVIR_REFERENCE.md
          -DDIALECT=OVIR
          -P ${NPU_SOURCE_DIR}/cmake/WriteDialectReference.cmake
  DEPENDS NPUDialectReferenceDocGen OVIRDialectReferenceDocGen
  COMMENT "Regenerating docs/DIALECT_REFERENCE.md and docs/OVIR_REFERENCE.md from the ODS source"
  VERBATIM)
