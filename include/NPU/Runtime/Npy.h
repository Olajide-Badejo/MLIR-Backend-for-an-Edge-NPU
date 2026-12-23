//===- Npy.h - A strict reader and writer for .npy files --------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// npu-run's inputs and outputs. The format is NumPy's own
// (numpy.lib.format): a magic string, a version, a header that is a Python
// dict literal, then the raw array bytes.
//
// Only what npu-run can feed to the NPU without converting is accepted:
// little endian (or single byte) scalar element types in C order. Everything
// else is refused with the reason, because a reader that guessed at a big
// endian or Fortran ordered array would hand the device bytes in an order
// nobody asked for, and the result would be a silent wrong answer.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_NPY_H
#define NPU_RUNTIME_NPY_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace npu::rt {

/// A parsed .npy file. `descr` is NumPy's type string as written in the file
/// ("<f4", "|u1"); `data` holds exactly product(shape) * itemSize bytes.
struct NpyArray {
  std::string descr;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

/// The element size in bytes of a type string npu-run accepts, or nullopt for
/// one it refuses. Accepted: <f2 <f4 <f8 <i2 <i4 <i8 <u2 <u4 <u8, and the one
/// byte types |i1 |u1 |b1 (also spelled with '<', which NumPy accepts).
std::optional<unsigned> npyItemSize(llvm::StringRef descr);

/// Parses the bytes of a .npy file. Every refusal names its reason: a bad
/// magic string, an unsupported version, a malformed header, Fortran order,
/// a big endian or unsupported type, or a data section whose length is not
/// the one the header promises.
llvm::Expected<NpyArray> parseNpy(llvm::ArrayRef<uint8_t> bytes);

/// Reads and parses a .npy file from disk.
llvm::Expected<NpyArray> readNpy(llvm::StringRef path);

/// Serialises an array as a version 1.0 .npy file with a 64 byte aligned
/// header, the layout numpy.save writes. Fails if `descr` is not accepted by
/// npyItemSize or `data` is not product(shape) * itemSize bytes long.
llvm::Expected<std::vector<uint8_t>>
serializeNpy(llvm::StringRef descr, llvm::ArrayRef<uint64_t> shape,
             llvm::ArrayRef<uint8_t> data);

/// serializeNpy, written to `path`.
llvm::Error writeNpy(llvm::StringRef path, llvm::StringRef descr,
                     llvm::ArrayRef<uint64_t> shape,
                     llvm::ArrayRef<uint8_t> data);

/// The number of elements a shape holds, or nullopt if the product overflows
/// 64 bits. The empty shape is a scalar and holds one element.
std::optional<uint64_t> elementCount(llvm::ArrayRef<uint64_t> shape);

} // namespace npu::rt

#endif // NPU_RUNTIME_NPY_H
