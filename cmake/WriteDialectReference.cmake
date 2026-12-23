# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The copy step of the npu-dialect-doc target. Run in script mode with
# -DGENERATED= and -DOUTPUT=, and optionally -DDIALECT=. Ported from the
# 2.0.0 tree (e1a94d3, ADR 0025).
#
# It exists as its own script rather than as a chain of COMMANDs because the
# committed file needs three things the raw mlir-tblgen output does not have: an
# SPDX header, so `reuse lint` stays clean; a line saying the file is generated
# and naming the command that regenerates it, so a reader who finds a mistake
# knows where to fix it; and a stable line ending policy, so a regeneration on a
# different machine is not a diff.
#
# Determinism matters here more than it looks. This file's whole purpose is to
# be diffed by CI, so anything in it that varies between two runs on the same
# input turns the staleness gate into a coin toss. Nothing below depends on the
# clock, the path, or the filesystem's iteration order.
#
# Line endings are the one platform difference, and file(WRITE) is not
# neutral: CMake on Windows writes it in text mode, so every LF becomes CRLF.
# file(CONFIGURE ... NEWLINE_STYLE UNIX) is the one CMake writer that fixes
# the line ending, at the price of being a template engine; the two escapes
# below make it copy the text verbatim instead.

if(NOT EXISTS "${GENERATED}")
  message(FATAL_ERROR
    "The generated dialect reference was not found at ${GENERATED}. "
    "The npu-dialect-doc target depends on NPUDialectReferenceDocGen, so this "
    "means the documentation generation itself did not run.")
endif()

file(READ "${GENERATED}" body)
string(REPLACE "\r\n" "\n" body "${body}")
# configure would rewrite a #cmakedefine line, and no escape stops it. The
# reference has no reason to contain one, so refuse rather than corrupt.
if(body MATCHES "#cmakedefine")
  message(FATAL_ERROR
    "The generated dialect reference contains #cmakedefine, which the "
    "NEWLINE_STYLE write below would rewrite. Reword the ODS description.")
endif()

# DIALECT selects which dialect's files the header names: NPU (the default,
# docs/DIALECT_REFERENCE.md) or OVIR (docs/OVIR_REFERENCE.md, from P4).
if(NOT DEFINED DIALECT)
  set(DIALECT "NPU")
endif()
if(NOT DIALECT MATCHES "^(NPU|OVIR)$")
  message(FATAL_ERROR "DIALECT must be NPU or OVIR, not ${DIALECT}.")
endif()

set(header "<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

<!--
THIS FILE IS GENERATED. Do not edit it.

It is produced from the ODS source in include/NPU/Dialect/${DIALECT}/IR by

    cmake --build build --target npu-dialect-doc

and CI regenerates it and diffs, so an edit here is reverted by the next build
and reported as staleness by the next run. The place to change any of the prose
below is the dialect or operation description in ${DIALECT}Dialect.td, ${DIALECT}Ops.td or
${DIALECT}Types.td.
-->

")

# With @ONLY, configure expands @NAME@ and nothing else, so turning every @
# into @AT@ (which expands back to @) makes the expansion the identity.
set(AT "@")
string(REPLACE "@" "@AT@" text "${header}${body}")
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "${text}" @ONLY NEWLINE_STYLE UNIX)
message(STATUS "Wrote ${OUTPUT}")
