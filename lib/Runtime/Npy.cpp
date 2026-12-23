//===- Npy.cpp - A strict reader and writer for .npy files ----------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Npy.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstring>

namespace npu::rt {

namespace {

constexpr char kMagic[] = "\x93NUMPY";
constexpr size_t kMagicLen = 6;

llvm::Error npyError(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "npy: " + message.str());
}

/// A cursor over the header dict. The grammar accepted is the subset NumPy
/// writes: {'key': value, ...} with string, True/False and tuple-of-int
/// values, optional trailing commas and spaces.
class HeaderParser {
public:
  explicit HeaderParser(llvm::StringRef text) : rest_(text) {}

  llvm::Error parse(std::string &descr, bool &fortran,
                    std::vector<uint64_t> &shape) {
    bool haveDescr = false, haveFortran = false, haveShape = false;
    skipSpace();
    if (!consume('{'))
      return npyError("header does not start with '{'");
    for (;;) {
      skipSpace();
      if (consume('}'))
        break;
      std::string key;
      if (auto err = parseString(key))
        return err;
      skipSpace();
      if (!consume(':'))
        return npyError("expected ':' after key '" + key + "'");
      skipSpace();
      if (key == "descr") {
        if (auto err = parseString(descr)) {
          llvm::consumeError(std::move(err));
          return npyError("'descr' is not a type string; structured and "
                          "nested dtypes are not supported");
        }
        haveDescr = true;
      } else if (key == "fortran_order") {
        if (rest_.consume_front("True"))
          fortran = true;
        else if (rest_.consume_front("False"))
          fortran = false;
        else
          return npyError("'fortran_order' is neither True nor False");
        haveFortran = true;
      } else if (key == "shape") {
        if (auto err = parseShape(shape))
          return err;
        haveShape = true;
      } else {
        return npyError("unexpected header key '" + key + "'");
      }
      skipSpace();
      if (consume(','))
        continue;
      skipSpace();
      if (consume('}'))
        break;
      return npyError("expected ',' or '}' in header");
    }
    if (!haveDescr || !haveFortran || !haveShape)
      return npyError("header lacks one of 'descr', 'fortran_order', 'shape'");
    skipSpace();
    if (!rest_.empty())
      return npyError("unexpected text after the header dict");
    return llvm::Error::success();
  }

private:
  void skipSpace() { rest_ = rest_.ltrim(" \t\n"); }
  bool consume(char c) { return rest_.consume_front(llvm::StringRef(&c, 1)); }

  llvm::Error parseString(std::string &out) {
    if (rest_.empty() || (rest_.front() != '\'' && rest_.front() != '"'))
      return npyError("expected a quoted string in header");
    char quote = rest_.front();
    rest_ = rest_.drop_front();
    size_t end = rest_.find(quote);
    if (end == llvm::StringRef::npos)
      return npyError("unterminated string in header");
    out = rest_.take_front(end).str();
    rest_ = rest_.drop_front(end + 1);
    return llvm::Error::success();
  }

  llvm::Error parseShape(std::vector<uint64_t> &shape) {
    shape.clear();
    if (!consume('('))
      return npyError("'shape' is not a tuple");
    for (;;) {
      skipSpace();
      if (consume(')'))
        return llvm::Error::success();
      size_t digits = 0;
      while (digits < rest_.size() && llvm::isDigit(rest_[digits]))
        ++digits;
      if (digits == 0)
        return npyError("'shape' holds something that is not a "
                        "non-negative integer");
      uint64_t value = 0;
      if (rest_.take_front(digits).getAsInteger(10, value))
        return npyError("a 'shape' extent does not fit in 64 bits");
      shape.push_back(value);
      rest_ = rest_.drop_front(digits);
      skipSpace();
      if (consume(','))
        continue;
      skipSpace();
      if (consume(')'))
        return llvm::Error::success();
      return npyError("expected ',' or ')' in 'shape'");
    }
  }

  llvm::StringRef rest_;
};

} // namespace

std::optional<unsigned> npyItemSize(llvm::StringRef descr) {
  if (descr.size() != 3)
    return std::nullopt;
  char order = descr[0];
  llvm::StringRef kind = descr.drop_front();
  // One byte types have no byte order. NumPy writes '|' for them and accepts
  // '<' on read, so both are accepted here.
  if (kind == "i1" || kind == "u1" || kind == "b1")
    return (order == '|' || order == '<') ? std::optional<unsigned>(1)
                                          : std::nullopt;
  if (order != '<')
    return std::nullopt;
  if (kind == "f2" || kind == "i2" || kind == "u2")
    return 2;
  if (kind == "f4" || kind == "i4" || kind == "u4")
    return 4;
  if (kind == "f8" || kind == "i8" || kind == "u8")
    return 8;
  return std::nullopt;
}

std::optional<uint64_t> elementCount(llvm::ArrayRef<uint64_t> shape) {
  uint64_t count = 1;
  for (uint64_t extent : shape) {
    if (extent != 0 && count > UINT64_MAX / extent)
      return std::nullopt;
    count *= extent;
  }
  return count;
}

llvm::Expected<NpyArray> parseNpy(llvm::ArrayRef<uint8_t> bytes) {
  if (bytes.size() < kMagicLen + 2 ||
      std::memcmp(bytes.data(), kMagic, kMagicLen) != 0)
    return npyError("not a .npy file (the magic string \\x93NUMPY is absent)");
  uint8_t major = bytes[6], minor = bytes[7];
  size_t headerLenBytes;
  if (major == 1 && minor == 0)
    headerLenBytes = 2;
  else if ((major == 2 || major == 3) && minor == 0)
    headerLenBytes = 4;
  else
    return npyError("unsupported format version " +
                    llvm::Twine(static_cast<unsigned>(major)) + "." +
                    llvm::Twine(static_cast<unsigned>(minor)));
  size_t pos = 8;
  if (bytes.size() < pos + headerLenBytes)
    return npyError("truncated before the header length");
  uint64_t headerLen = 0;
  for (size_t i = 0; i < headerLenBytes; ++i)
    headerLen |= static_cast<uint64_t>(bytes[pos + i]) << (8 * i);
  pos += headerLenBytes;
  if (headerLen > bytes.size() - pos)
    return npyError("the header length runs past the end of the file");
  llvm::StringRef header(reinterpret_cast<const char *>(bytes.data() + pos),
                         headerLen);
  pos += headerLen;

  NpyArray array;
  bool fortran = false;
  if (auto err = HeaderParser(header).parse(array.descr, fortran, array.shape))
    return std::move(err);
  if (fortran)
    return npyError("Fortran ordered arrays are not supported; save a C "
                    "ordered array (numpy.ascontiguousarray)");
  if (!array.descr.empty() && array.descr[0] == '>')
    return npyError("big endian type '" + array.descr +
                    "' is not supported; convert to little endian");
  std::optional<unsigned> itemSize = npyItemSize(array.descr);
  if (!itemSize)
    return npyError("unsupported element type '" + array.descr + "'");
  std::optional<uint64_t> count = elementCount(array.shape);
  if (!count || *count > UINT64_MAX / *itemSize)
    return npyError("the shape's byte size overflows 64 bits");
  uint64_t expected = *count * *itemSize;
  uint64_t actual = bytes.size() - pos;
  if (actual != expected)
    return npyError("the data section is " + llvm::Twine(actual) +
                    " bytes but the header promises " + llvm::Twine(expected));
  array.data.assign(bytes.begin() + pos, bytes.end());
  return array;
}

llvm::Expected<NpyArray> readNpy(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                            /*RequiresNullTerminator=*/false);
  if (!buffer)
    return llvm::createStringError(buffer.getError(),
                                   "npy: cannot read '" + path.str() +
                                       "': " + buffer.getError().message());
  llvm::ArrayRef<uint8_t> bytes(
      reinterpret_cast<const uint8_t *>((*buffer)->getBufferStart()),
      (*buffer)->getBufferSize());
  auto array = parseNpy(bytes);
  if (!array)
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "'" + path.str() + "': " + llvm::toString(array.takeError()));
  return array;
}

llvm::Expected<std::vector<uint8_t>>
serializeNpy(llvm::StringRef descr, llvm::ArrayRef<uint64_t> shape,
             llvm::ArrayRef<uint8_t> data) {
  std::optional<unsigned> itemSize = npyItemSize(descr);
  if (!itemSize)
    return npyError("cannot write element type '" + descr + "'");
  std::optional<uint64_t> count = elementCount(shape);
  if (!count || *count > UINT64_MAX / *itemSize ||
      *count * *itemSize != data.size())
    return npyError("the data is " + llvm::Twine(data.size()) +
                    " bytes, which does not match the shape");

  std::string dict;
  llvm::raw_string_ostream os(dict);
  os << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i)
    os << (i ? ", " : "") << shape[i];
  if (shape.size() == 1)
    os << ",";
  os << "), }";
  // numpy.save leaves room for the first extent to grow in place (numpy's
  // GROWTH_AXIS_MAX_DIGITS, 21), then pads with spaces and ends with a
  // newline so that magic, version, length and header together are a
  // multiple of 64 bytes. Both are copied, so the files are byte identical
  // to numpy's.
  if (!shape.empty())
    dict.append(21 - std::min<size_t>(21, std::to_string(shape[0]).size()),
                ' ');
  size_t unpadded = kMagicLen + 2 + 2 + dict.size() + 1;
  dict.append((64 - unpadded % 64) % 64, ' ');
  dict.push_back('\n');
  if (dict.size() > 0xFFFF)
    return npyError("the header is too long for format version 1.0");

  std::vector<uint8_t> out;
  out.reserve(kMagicLen + 4 + dict.size() + data.size());
  out.insert(out.end(), kMagic, kMagic + kMagicLen);
  out.push_back(1);
  out.push_back(0);
  out.push_back(static_cast<uint8_t>(dict.size() & 0xFF));
  out.push_back(static_cast<uint8_t>(dict.size() >> 8));
  out.insert(out.end(), dict.begin(), dict.end());
  out.insert(out.end(), data.begin(), data.end());
  return out;
}

llvm::Error writeNpy(llvm::StringRef path, llvm::StringRef descr,
                     llvm::ArrayRef<uint64_t> shape,
                     llvm::ArrayRef<uint8_t> data) {
  auto bytes = serializeNpy(descr, shape, data);
  if (!bytes)
    return bytes.takeError();
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec)
    return llvm::createStringError(ec, "npy: cannot write '" + path.str() +
                                           "': " + ec.message());
  os.write(reinterpret_cast<const char *>(bytes->data()), bytes->size());
  os.close();
  if (os.has_error())
    return llvm::createStringError(os.error(),
                                   "npy: write to '" + path.str() + "' failed");
  return llvm::Error::success();
}

} // namespace npu::rt
