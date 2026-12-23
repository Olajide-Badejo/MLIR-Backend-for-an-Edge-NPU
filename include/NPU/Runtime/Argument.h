//===- Argument.h - Graph arguments as the driver describes them -*- C++
//-*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// What npu-run knows about one input or output of a loaded graph, taken from
// the graph extension's argument properties and never assumed: the element
// type of a buffer is the precision the compiled executable reports
// (devicePrecision), its extents are the driver's dims, and its byte size
// follows from those two. Nothing in this file talks to a device, so all of
// it is unit tested.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_ARGUMENT_H
#define NPU_RUNTIME_ARGUMENT_H

#include "NPU/Runtime/Npy.h"

// The enums only; ZeApi.h is not needed for them.
#ifndef ZE_APIEXPORT
#define ZE_APIEXPORT
#endif
#ifndef ZE_DLLEXPORT
#define ZE_DLLEXPORT
#endif
#include "ze_api.h"
#include "ze_graph_ext.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace npu::rt {

enum class ArgKind { Input, Output };

llvm::StringRef argKindName(ArgKind kind);

/// One graph argument.
struct ArgDesc {
  uint32_t index = 0;
  ArgKind kind = ArgKind::Input;
  std::string name;
  std::string debugFriendlyName;
  std::vector<std::string> tensorNames;
  /// Precision and layout of the compiled executable's buffer, which is what
  /// npu-run allocates and binds.
  ze_graph_argument_precision_t precision = ZE_GRAPH_ARGUMENT_PRECISION_UNKNOWN;
  ze_graph_argument_layout_t layout = ZE_GRAPH_ARGUMENT_LAYOUT_ANY;
  /// Precision and layout of the source IR, recorded for the manifest.
  ze_graph_argument_precision_t networkPrecision =
      ZE_GRAPH_ARGUMENT_PRECISION_UNKNOWN;
  ze_graph_argument_layout_t networkLayout = ZE_GRAPH_ARGUMENT_LAYOUT_ANY;
  /// The driver's extents, in the driver's order.
  std::vector<uint64_t> dims;
  /// The IR shape from the argument metadata, when the driver offers it.
  std::optional<std::vector<uint64_t>> irShape;
};

/// What is known about a precision: its name in the header, its width in
/// bits, and the .npy type string that holds it without conversion (empty
/// when NumPy has none, as for bf16 or the four bit types).
struct PrecisionInfo {
  llvm::StringRef name;
  unsigned bits = 0;
  llvm::StringRef npyDescr;
};

/// nullopt for a precision the vendored header does not define.
std::optional<PrecisionInfo>
precisionInfo(ze_graph_argument_precision_t precision);

/// "NCHW", "NHWC", ..., or "0x.." for a value the header does not name.
std::string layoutName(ze_graph_argument_layout_t layout);

/// The buffer size in bytes of an argument. Fails, with the reason, for an
/// unknown or dynamic precision, an extent product that overflows, or a sub
/// byte type whose bit count is not a whole number of bytes.
llvm::Expected<uint64_t> argByteSize(const ArgDesc &arg);

/// Checks that a .npy array can be copied into an argument's buffer as it
/// is: the type string must be the one the argument's precision maps to, and
/// the shape must equal the driver's dims. Each mismatch is named.
llvm::Error checkNpyMatches(const ArgDesc &arg, const NpyArray &array);

/// Finds the argument of `kind` that `key` refers to: a decimal index among
/// the arguments of that kind ("0" is the first input), else an exact match
/// of the name, the debug friendly name or one of the tensor names. Fails
/// when nothing matches or when a name matches more than one argument.
llvm::Expected<const ArgDesc *> findArg(llvm::ArrayRef<ArgDesc> args,
                                        ArgKind kind, llvm::StringRef key);

/// A file name stem for an argument's output file: its kind position and
/// name, with every character outside [A-Za-z0-9._-] replaced by '_'.
std::string argFileStem(llvm::ArrayRef<ArgDesc> args, const ArgDesc &arg);

} // namespace npu::rt

#endif // NPU_RUNTIME_ARGUMENT_H
