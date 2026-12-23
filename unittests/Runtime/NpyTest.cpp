//===- NpyTest.cpp - The .npy reader and writer ---------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The reader must accept exactly what numpy.save writes for the types the NPU
// takes, and refuse everything else with a reason that says what was wrong.
// The byte strings below are what numpy 2.5.5 writes for the same arrays, so
// a drift in either direction shows up here and not as a wrong input on the
// device.
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Npy.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <cstring>
#include <string>

using namespace npu::rt;

namespace {

std::vector<uint8_t> bytesOf(const std::string &s) {
  return std::vector<uint8_t>(s.begin(), s.end());
}

/// A .npy file with a version 1.0 header holding `dict`, padded the way
/// numpy pads it, followed by `data`.
std::vector<uint8_t> npyFile(const std::string &dict,
                             const std::vector<uint8_t> &data,
                             uint8_t major = 1) {
  std::string header = dict;
  size_t lenBytes = major == 1 ? 2 : 4;
  size_t unpadded = 6 + 2 + lenBytes + header.size() + 1;
  header.append((64 - unpadded % 64) % 64, ' ');
  header.push_back('\n');
  std::vector<uint8_t> out = bytesOf(std::string("\x93NUMPY", 6));
  out.push_back(major);
  out.push_back(0);
  for (size_t i = 0; i < lenBytes; ++i)
    out.push_back(static_cast<uint8_t>((header.size() >> (8 * i)) & 0xFF));
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), data.begin(), data.end());
  return out;
}

std::string errorOf(llvm::Expected<NpyArray> result) {
  if (result)
    return "<no error>";
  return llvm::toString(result.takeError());
}

TEST(Npy, ParsesWhatNumpySaveWritesForFloat32) {
  // np.save of np.arange(6, dtype=np.float32).reshape(2, 3).
  std::vector<uint8_t> data(24);
  for (int i = 0; i < 6; ++i) {
    float v = static_cast<float>(i);
    std::memcpy(&data[i * 4], &v, 4);
  }
  auto file = npyFile(
      "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }", data);
  ASSERT_EQ(file.size() % 64, 24u) << "header must end on a 64 byte boundary";
  auto array = parseNpy(file);
  ASSERT_THAT_EXPECTED(array, llvm::Succeeded());
  EXPECT_EQ(array->descr, "<f4");
  EXPECT_EQ(array->shape, (std::vector<uint64_t>{2, 3}));
  EXPECT_EQ(array->data, data);
}

TEST(Npy, RoundTripsThroughTheWriter) {
  std::vector<uint8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
  auto bytes = serializeNpy("<f2", {1, 4}, data);
  ASSERT_THAT_EXPECTED(bytes, llvm::Succeeded());
  auto array = parseNpy(*bytes);
  ASSERT_THAT_EXPECTED(array, llvm::Succeeded());
  EXPECT_EQ(array->descr, "<f2");
  EXPECT_EQ(array->shape, (std::vector<uint64_t>{1, 4}));
  EXPECT_EQ(array->data, data);
}

/// The header numpy.save writes: the dict, the growth padding and the 64
/// byte alignment. numpy 2.5.5 wrote 136, 129 and 140 byte files for the
/// three arrays below, a 128 byte header each (length field 0x0076).
void expectNumpyHeader(const std::vector<uint8_t> &file, size_t dataBytes,
                       const std::string &dict) {
  ASSERT_EQ(file.size(), 128u + dataBytes);
  EXPECT_EQ(std::string(file.begin(), file.begin() + 10),
            std::string("\x93NUMPY\x01\x00\x76\x00", 10));
  std::string header(file.begin() + 10, file.begin() + 128);
  EXPECT_EQ(header.substr(0, dict.size()), dict);
  EXPECT_EQ(header.find_first_not_of(' ', dict.size()), header.size() - 1);
  EXPECT_EQ(header.back(), '\n');
}

TEST(Npy, WriterMatchesNumpyByteForByte) {
  auto f16 = serializeNpy("<f2", {1, 4}, std::vector<uint8_t>(8, 0));
  ASSERT_THAT_EXPECTED(f16, llvm::Succeeded());
  expectNumpyHeader(
      *f16, 8, "{'descr': '<f2', 'fortran_order': False, 'shape': (1, 4), }");
  auto scalar = serializeNpy("|u1", {}, std::vector<uint8_t>{0});
  ASSERT_THAT_EXPECTED(scalar, llvm::Succeeded());
  expectNumpyHeader(*scalar, 1,
                    "{'descr': '|u1', 'fortran_order': False, 'shape': (), }");
  auto vec = serializeNpy("<i4", {3}, std::vector<uint8_t>(12, 0));
  ASSERT_THAT_EXPECTED(vec, llvm::Succeeded());
  expectNumpyHeader(
      *vec, 12, "{'descr': '<i4', 'fortran_order': False, 'shape': (3,), }");
}

TEST(Npy, AcceptsVersionTwoHeaders) {
  auto file =
      npyFile("{'descr': '|i1', 'fortran_order': False, 'shape': (2,), }",
              {0x7F, 0x80}, /*major=*/2);
  auto array = parseNpy(file);
  ASSERT_THAT_EXPECTED(array, llvm::Succeeded());
  EXPECT_EQ(array->data, (std::vector<uint8_t>{0x7F, 0x80}));
}

TEST(Npy, AcceptsKeysInAnyOrderAndDoubleQuotes) {
  auto file =
      npyFile("{\"shape\": (1,), \"fortran_order\": False, \"descr\": \"<i8\"}",
              std::vector<uint8_t>(8, 0));
  EXPECT_THAT_EXPECTED(parseNpy(file), llvm::Succeeded());
}

TEST(Npy, RefusesFortranOrder) {
  auto file =
      npyFile("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }",
              std::vector<uint8_t>(16, 0));
  EXPECT_NE(errorOf(parseNpy(file)).find("Fortran ordered"), std::string::npos);
}

TEST(Npy, RefusesBigEndian) {
  auto file =
      npyFile("{'descr': '>f4', 'fortran_order': False, 'shape': (1,), }",
              std::vector<uint8_t>(4, 0));
  EXPECT_NE(errorOf(parseNpy(file)).find("big endian"), std::string::npos);
}

TEST(Npy, RefusesStructuredAndObjectTypes) {
  auto structured = npyFile(
      "{'descr': [('a', '<f4')], 'fortran_order': False, 'shape': (1,), }",
      std::vector<uint8_t>(4, 0));
  EXPECT_NE(errorOf(parseNpy(structured)).find("structured"),
            std::string::npos);
  auto object =
      npyFile("{'descr': '|O', 'fortran_order': False, 'shape': (1,), }",
              std::vector<uint8_t>(8, 0));
  EXPECT_NE(errorOf(parseNpy(object)).find("unsupported element type"),
            std::string::npos);
  auto complex =
      npyFile("{'descr': '<c8', 'fortran_order': False, 'shape': (1,), }",
              std::vector<uint8_t>(8, 0));
  EXPECT_NE(errorOf(parseNpy(complex)).find("unsupported element type"),
            std::string::npos);
}

TEST(Npy, RefusesTruncatedAndOverlongData) {
  auto shortFile =
      npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }",
              std::vector<uint8_t>(15, 0));
  EXPECT_NE(errorOf(parseNpy(shortFile))
                .find("15 bytes but the header "
                      "promises 16"),
            std::string::npos);
  auto longFile =
      npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }",
              std::vector<uint8_t>(17, 0));
  EXPECT_NE(errorOf(parseNpy(longFile)).find("17 bytes"), std::string::npos);
}

TEST(Npy, RefusesBadMagicVersionAndHeaders) {
  EXPECT_NE(errorOf(parseNpy(bytesOf("PK\x03\x04 not npy"))).find("magic"),
            std::string::npos);
  auto v4 = npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (), }",
                    std::vector<uint8_t>(4, 0));
  v4[6] = 4;
  EXPECT_NE(errorOf(parseNpy(v4)).find("unsupported format version 4.0"),
            std::string::npos);
  auto missing =
      npyFile("{'descr': '<f4', 'shape': (1,), }", std::vector<uint8_t>(4, 0));
  EXPECT_NE(errorOf(parseNpy(missing)).find("lacks"), std::string::npos);
  auto negative =
      npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (-1,), }", {});
  EXPECT_NE(errorOf(parseNpy(negative)).find("non-negative"),
            std::string::npos);
  auto overflow = npyFile("{'descr': '<f8', 'fortran_order': False, 'shape': "
                          "(4294967296, 4294967296), }",
                          {});
  EXPECT_NE(errorOf(parseNpy(overflow)).find("overflows"), std::string::npos);
}

TEST(Npy, RefusesAHeaderLengthPastTheEnd) {
  auto file = npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (), }",
                      std::vector<uint8_t>(4, 0));
  file[8] = 0xFF;
  file[9] = 0xFF;
  EXPECT_NE(errorOf(parseNpy(file)).find("runs past the end"),
            std::string::npos);
}

TEST(Npy, TruncationAtEveryLengthIsRefusedNotCrashed) {
  auto file =
      npyFile("{'descr': '<f4', 'fortran_order': False, 'shape': (3,), }",
              std::vector<uint8_t>(12, 0));
  for (size_t n = 0; n < file.size(); ++n) {
    std::vector<uint8_t> cut(file.begin(), file.begin() + n);
    EXPECT_THAT_EXPECTED(parseNpy(cut), llvm::Failed()) << "length " << n;
  }
}

TEST(Npy, WriterRefusesMismatchedSizesAndTypes) {
  EXPECT_THAT_EXPECTED(serializeNpy("<f4", {2}, std::vector<uint8_t>(7, 0)),
                       llvm::Failed());
  EXPECT_THAT_EXPECTED(serializeNpy(">f4", {1}, std::vector<uint8_t>(4, 0)),
                       llvm::Failed());
}

TEST(Npy, ItemSizes) {
  EXPECT_EQ(npyItemSize("<f2"), 2u);
  EXPECT_EQ(npyItemSize("<f4"), 4u);
  EXPECT_EQ(npyItemSize("<f8"), 8u);
  EXPECT_EQ(npyItemSize("|u1"), 1u);
  EXPECT_EQ(npyItemSize("<u1"), 1u);
  EXPECT_EQ(npyItemSize("|b1"), 1u);
  EXPECT_EQ(npyItemSize("<i8"), 8u);
  EXPECT_FALSE(npyItemSize("=f4"));
  EXPECT_FALSE(npyItemSize("|f4"));
  EXPECT_FALSE(npyItemSize("<U8"));
  EXPECT_FALSE(npyItemSize("<f16"));
}

TEST(Npy, ElementCount) {
  EXPECT_EQ(elementCount({}), 1u);
  EXPECT_EQ(elementCount({0, 5}), 0u);
  EXPECT_EQ(elementCount({1, 8, 32, 32}), 8192u);
  EXPECT_FALSE(elementCount({1ull << 32, 1ull << 32}));
}

} // namespace
