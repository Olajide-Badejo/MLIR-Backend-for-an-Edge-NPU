//===- Argument.cpp - Graph arguments as the driver describes them --------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Argument.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace npu::rt {

namespace {

llvm::Error argError(const ArgDesc &arg, const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 argKindName(arg.kind) + " " +
                                     llvm::Twine(arg.index) + " ('" + arg.name +
                                     "'): " + message);
}

std::string shapeString(llvm::ArrayRef<uint64_t> shape) {
  std::string out = "(";
  for (size_t i = 0; i < shape.size(); ++i)
    out += (i ? ", " : "") + std::to_string(shape[i]);
  return out + ")";
}

} // namespace

llvm::StringRef argKindName(ArgKind kind) {
  return kind == ArgKind::Input ? "input" : "output";
}

std::optional<PrecisionInfo>
precisionInfo(ze_graph_argument_precision_t precision) {
  switch (precision) {
  case ZE_GRAPH_ARGUMENT_PRECISION_FP64:
    return PrecisionInfo{"FP64", 64, "<f8"};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP32:
    return PrecisionInfo{"FP32", 32, "<f4"};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP16:
    return PrecisionInfo{"FP16", 16, "<f2"};
  case ZE_GRAPH_ARGUMENT_PRECISION_BF16:
    return PrecisionInfo{"BF16", 16, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E4M3:
    return PrecisionInfo{"FP8_E4M3", 8, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E5M2:
    return PrecisionInfo{"FP8_E5M2", 8, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E8M0:
    return PrecisionInfo{"FP8_E8M0", 8, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT64:
    return PrecisionInfo{"UINT64", 64, "<u8"};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT32:
    return PrecisionInfo{"UINT32", 32, "<u4"};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT16:
    return PrecisionInfo{"UINT16", 16, "<u2"};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT8:
    return PrecisionInfo{"UINT8", 8, "|u1"};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT4:
    return PrecisionInfo{"UINT4", 4, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_UINT2:
    return PrecisionInfo{"UINT2", 2, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT64:
    return PrecisionInfo{"INT64", 64, "<i8"};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT32:
    return PrecisionInfo{"INT32", 32, "<i4"};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT16:
    return PrecisionInfo{"INT16", 16, "<i2"};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT8:
    return PrecisionInfo{"INT8", 8, "|i1"};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT4:
    return PrecisionInfo{"INT4", 4, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_INT2:
    return PrecisionInfo{"INT2", 2, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_BIN:
    return PrecisionInfo{"BIN", 1, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_BOOLEAN:
    return PrecisionInfo{"BOOLEAN", 8, "|b1"};
  case ZE_GRAPH_ARGUMENT_PRECISION_NF4:
    return PrecisionInfo{"NF4", 4, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_FP4_E2M1:
    return PrecisionInfo{"FP4_E2M1", 4, ""};
  // Unknown and dynamic have no width, so no buffer can be sized for them.
  case ZE_GRAPH_ARGUMENT_PRECISION_UNKNOWN:
    return PrecisionInfo{"UNKNOWN", 0, ""};
  case ZE_GRAPH_ARGUMENT_PRECISION_DYNAMIC:
    return PrecisionInfo{"DYNAMIC", 0, ""};
  default:
    return std::nullopt;
  }
}

std::string layoutName(ze_graph_argument_layout_t layout) {
  switch (layout) {
  case ZE_GRAPH_ARGUMENT_LAYOUT_ANY:
    return "ANY";
  case ZE_GRAPH_ARGUMENT_LAYOUT_NCHW:
    return "NCHW";
  case ZE_GRAPH_ARGUMENT_LAYOUT_NHWC:
    return "NHWC";
  case ZE_GRAPH_ARGUMENT_LAYOUT_NCDHW:
    return "NCDHW";
  case ZE_GRAPH_ARGUMENT_LAYOUT_NDHWC:
    return "NDHWC";
  case ZE_GRAPH_ARGUMENT_LAYOUT_OIHW:
    return "OIHW";
  case ZE_GRAPH_ARGUMENT_LAYOUT_C:
    return "C";
  case ZE_GRAPH_ARGUMENT_LAYOUT_CHW:
    return "CHW";
  case ZE_GRAPH_ARGUMENT_LAYOUT_HW:
    return "HW";
  case ZE_GRAPH_ARGUMENT_LAYOUT_NC:
    return "NC";
  case ZE_GRAPH_ARGUMENT_LAYOUT_CN:
    return "CN";
  case ZE_GRAPH_ARGUMENT_LAYOUT_BLOCKED:
    return "BLOCKED";
  default: {
    std::string out;
    llvm::raw_string_ostream os(out);
    os << llvm::format_hex(static_cast<uint32_t>(layout), 4);
    return out;
  }
  }
}

llvm::Expected<uint64_t> argByteSize(const ArgDesc &arg) {
  std::optional<PrecisionInfo> info = precisionInfo(arg.precision);
  if (!info)
    return argError(arg, "precision " +
                             llvm::Twine(static_cast<int>(arg.precision)) +
                             " is not defined by the vendored graph header");
  if (info->bits == 0)
    return argError(arg, "precision " + info->name +
                             " has no element size, so no buffer can be "
                             "sized for it");
  std::optional<uint64_t> count = elementCount(arg.dims);
  if (!count || *count > UINT64_MAX / info->bits)
    return argError(arg, "the extents " + shapeString(arg.dims) +
                             " overflow a 64 bit byte count");
  uint64_t bits = *count * info->bits;
  if (bits % 8 != 0)
    return argError(arg, llvm::Twine(*count) + " elements of " + info->name +
                             " are not a whole number of bytes");
  return bits / 8;
}

llvm::Error checkNpyMatches(const ArgDesc &arg, const NpyArray &array) {
  std::optional<PrecisionInfo> info = precisionInfo(arg.precision);
  if (!info || info->npyDescr.empty())
    return argError(
        arg, "precision " + (info ? info->name : llvm::StringRef("<unknown>")) +
                 " has no .npy type; pass the input as raw bytes");
  // '<' and '|' are the same thing for one byte types.
  llvm::StringRef want = info->npyDescr, have = array.descr;
  bool same =
      want == have || (want.size() == 3 && have.size() == 3 &&
                       want.drop_front() == have.drop_front() &&
                       npyItemSize(want) == 1u && npyItemSize(have) == 1u);
  if (!same)
    return argError(arg, "the .npy element type is '" + have +
                             "' but the compiled graph expects " + info->name +
                             " ('" + want + "')");
  if (llvm::ArrayRef<uint64_t>(array.shape) !=
      llvm::ArrayRef<uint64_t>(arg.dims))
    return argError(arg, "the .npy shape is " + shapeString(array.shape) +
                             " but the compiled graph expects " +
                             shapeString(arg.dims));
  return llvm::Error::success();
}

llvm::Expected<const ArgDesc *> findArg(llvm::ArrayRef<ArgDesc> args,
                                        ArgKind kind, llvm::StringRef key) {
  unsigned position = 0;
  if (!key.getAsInteger(10, position)) {
    unsigned seen = 0;
    for (const ArgDesc &arg : args)
      if (arg.kind == kind && seen++ == position)
        return &arg;
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "the graph has no %s number %u",
                                   argKindName(kind).str().c_str(), position);
  }
  const ArgDesc *found = nullptr;
  for (const ArgDesc &arg : args) {
    if (arg.kind != kind)
      continue;
    bool match = arg.name == key || arg.debugFriendlyName == key ||
                 llvm::is_contained(arg.tensorNames, key.str());
    if (!match)
      continue;
    if (found && found != &arg)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "the name '%s' matches more than one %s",
                                     key.str().c_str(),
                                     argKindName(kind).str().c_str());
    found = &arg;
  }
  if (!found)
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(), "the graph has no %s named '%s'",
        argKindName(kind).str().c_str(), key.str().c_str());
  return found;
}

std::string argFileStem(llvm::ArrayRef<ArgDesc> args, const ArgDesc &arg) {
  unsigned position = 0;
  for (const ArgDesc &other : args) {
    if (&other == &arg)
      break;
    if (other.kind == arg.kind)
      ++position;
  }
  std::string stem = argKindName(arg.kind).str() + std::to_string(position);
  if (!arg.name.empty()) {
    stem += '_';
    for (char c : arg.name)
      stem += (llvm::isAlnum(c) || c == '.' || c == '_' || c == '-') ? c : '_';
  }
  return stem;
}

} // namespace npu::rt
