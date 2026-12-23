//===- ArgumentTest.cpp - Graph argument descriptors ----------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A buffer's size and element type come from the driver's argument
// properties, so these tests pin the arithmetic and the refusals: an input
// whose type or shape is not the compiled graph's is named, never converted.
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Argument.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace npu::rt;

namespace {

ArgDesc makeArg(uint32_t index, ArgKind kind, std::string name,
                ze_graph_argument_precision_t precision,
                std::vector<uint64_t> dims) {
  ArgDesc arg;
  arg.index = index;
  arg.kind = kind;
  arg.name = std::move(name);
  arg.precision = precision;
  arg.dims = std::move(dims);
  return arg;
}

std::string errorText(llvm::Error err) {
  return err ? llvm::toString(std::move(err)) : "<no error>";
}

TEST(Argument, ByteSizesFollowThePrecision) {
  auto f32 = makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_FP32,
                     {1, 8, 32, 32});
  EXPECT_THAT_EXPECTED(argByteSize(f32), llvm::HasValue(32768u));
  auto f16 = f32;
  f16.precision = ZE_GRAPH_ARGUMENT_PRECISION_FP16;
  EXPECT_THAT_EXPECTED(argByteSize(f16), llvm::HasValue(16384u));
  auto u8 = f32;
  u8.precision = ZE_GRAPH_ARGUMENT_PRECISION_UINT8;
  EXPECT_THAT_EXPECTED(argByteSize(u8), llvm::HasValue(8192u));
  auto i4 =
      makeArg(0, ArgKind::Input, "q", ZE_GRAPH_ARGUMENT_PRECISION_INT4, {4, 2});
  EXPECT_THAT_EXPECTED(argByteSize(i4), llvm::HasValue(4u));
  auto scalar =
      makeArg(0, ArgKind::Input, "s", ZE_GRAPH_ARGUMENT_PRECISION_INT64, {});
  EXPECT_THAT_EXPECTED(argByteSize(scalar), llvm::HasValue(8u));
}

TEST(Argument, ByteSizeRefusals) {
  auto odd =
      makeArg(0, ArgKind::Input, "q", ZE_GRAPH_ARGUMENT_PRECISION_UINT4, {3});
  EXPECT_THAT_EXPECTED(argByteSize(odd), llvm::Failed());
  auto dynamic =
      makeArg(0, ArgKind::Input, "d", ZE_GRAPH_ARGUMENT_PRECISION_DYNAMIC, {1});
  EXPECT_THAT_EXPECTED(argByteSize(dynamic), llvm::Failed());
  auto undefined =
      makeArg(0, ArgKind::Input, "u",
              static_cast<ze_graph_argument_precision_t>(0x55), {1});
  EXPECT_THAT_EXPECTED(argByteSize(undefined), llvm::Failed());
  auto huge = makeArg(0, ArgKind::Input, "h", ZE_GRAPH_ARGUMENT_PRECISION_FP32,
                      {1ull << 40, 1ull << 30});
  EXPECT_THAT_EXPECTED(argByteSize(huge), llvm::Failed());
}

TEST(Argument, NpyMustMatchTypeAndShape) {
  auto arg =
      makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1, 8});
  NpyArray ok{"<f4", {1, 8}, std::vector<uint8_t>(32)};
  EXPECT_EQ(errorText(checkNpyMatches(arg, ok)), "<no error>");

  NpyArray wrongType{"<f2", {1, 8}, std::vector<uint8_t>(16)};
  std::string message = errorText(checkNpyMatches(arg, wrongType));
  EXPECT_NE(message.find("'<f2'"), std::string::npos) << message;
  EXPECT_NE(message.find("FP32"), std::string::npos) << message;

  NpyArray wrongShape{"<f4", {8, 1}, std::vector<uint8_t>(32)};
  message = errorText(checkNpyMatches(arg, wrongShape));
  EXPECT_NE(message.find("(8, 1)"), std::string::npos) << message;
  EXPECT_NE(message.find("(1, 8)"), std::string::npos) << message;
}

TEST(Argument, OneByteTypesAcceptEitherOrderMark) {
  auto arg =
      makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_UINT8, {2});
  NpyArray pipe{"|u1", {2}, {1, 2}};
  NpyArray less{"<u1", {2}, {1, 2}};
  EXPECT_EQ(errorText(checkNpyMatches(arg, pipe)), "<no error>");
  EXPECT_EQ(errorText(checkNpyMatches(arg, less)), "<no error>");
}

TEST(Argument, PrecisionsWithoutANpyTypeAskForRaw) {
  auto arg =
      makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_BF16, {2});
  NpyArray any{"<u2", {2}, std::vector<uint8_t>(4)};
  EXPECT_NE(errorText(checkNpyMatches(arg, any)).find("raw bytes"),
            std::string::npos);
}

TEST(Argument, FindByIndexNameAndTensorName) {
  std::vector<ArgDesc> args = {
      makeArg(0, ArgKind::Input, "a", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
      makeArg(1, ArgKind::Input, "b", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
      makeArg(2, ArgKind::Output, "y", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
  };
  args[2].tensorNames = {"Result_9"};
  args[1].debugFriendlyName = "b_friendly";

  auto first = findArg(args, ArgKind::Input, "0");
  ASSERT_THAT_EXPECTED(first, llvm::Succeeded());
  EXPECT_EQ((*first)->name, "a");
  auto second = findArg(args, ArgKind::Input, "1");
  ASSERT_THAT_EXPECTED(second, llvm::Succeeded());
  EXPECT_EQ((*second)->name, "b");
  auto output = findArg(args, ArgKind::Output, "0");
  ASSERT_THAT_EXPECTED(output, llvm::Succeeded());
  EXPECT_EQ((*output)->index, 2u);
  auto byTensor = findArg(args, ArgKind::Output, "Result_9");
  ASSERT_THAT_EXPECTED(byTensor, llvm::Succeeded());
  EXPECT_EQ((*byTensor)->index, 2u);
  auto byFriendly = findArg(args, ArgKind::Input, "b_friendly");
  ASSERT_THAT_EXPECTED(byFriendly, llvm::Succeeded());
  EXPECT_EQ((*byFriendly)->index, 1u);

  EXPECT_THAT_EXPECTED(findArg(args, ArgKind::Input, "2"), llvm::Failed());
  EXPECT_THAT_EXPECTED(findArg(args, ArgKind::Input, "y"), llvm::Failed());
  EXPECT_THAT_EXPECTED(findArg(args, ArgKind::Output, "nope"), llvm::Failed());
}

TEST(Argument, AmbiguousNamesAreRefused) {
  std::vector<ArgDesc> args = {
      makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
      makeArg(1, ArgKind::Input, "z", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
  };
  args[1].tensorNames = {"x"};
  auto found = findArg(args, ArgKind::Input, "x");
  ASSERT_THAT_EXPECTED(found, llvm::Failed());
}

TEST(Argument, FileStemsAreSafe) {
  std::vector<ArgDesc> args = {
      makeArg(0, ArgKind::Input, "x", ZE_GRAPH_ARGUMENT_PRECISION_FP32, {1}),
      makeArg(1, ArgKind::Output, "out:0/a b", ZE_GRAPH_ARGUMENT_PRECISION_FP32,
              {1}),
  };
  EXPECT_EQ(argFileStem(args, args[1]), "output0_out_0_a_b");
  EXPECT_EQ(argFileStem(args, args[0]), "input0_x");
}

TEST(Argument, NamesOfLayoutsAndPrecisions) {
  EXPECT_EQ(layoutName(ZE_GRAPH_ARGUMENT_LAYOUT_NHWC), "NHWC");
  EXPECT_EQ(layoutName(static_cast<ze_graph_argument_layout_t>(0x77)), "0x77");
  auto info = precisionInfo(ZE_GRAPH_ARGUMENT_PRECISION_FP16);
  ASSERT_TRUE(info.has_value());
  EXPECT_EQ(info->name, "FP16");
  EXPECT_EQ(info->npyDescr, "<f2");
  EXPECT_FALSE(precisionInfo(static_cast<ze_graph_argument_precision_t>(0x99)));
}

} // namespace
