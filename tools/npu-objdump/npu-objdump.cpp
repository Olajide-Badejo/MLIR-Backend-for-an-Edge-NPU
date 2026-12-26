//===- npu-objdump.cpp - Inventory an NPU blob ----------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Prints the inventory of a compiled NPU blob (spec Section 10): sections by
// kind, task sections per tile, barriers, CMX and DDR buffer sizes, the
// metadata section, the ELF notes and the compatibility string, as text or
// as JSON (docs/RUNTIME.md has the schema). With --decode it also decodes
// the NPU 5010 descriptors, symbols, relocations and CMX layout (N1,
// ADR 0064, docs/HARDWARE_NOTES.md).
//
// Exit status: 0 the blob was read; 1 it could not be read or is not a
// well formed blob, with the reason on stderr. The input is treated as
// hostile: no input makes this tool crash or read outside the file
// (test/Python/test_npu_objdump.py fuzzes it).
//
//===----------------------------------------------------------------------===//

#include "NPU/GitVersion.h"
#include "NPU/ObjDump/Decoder.h"
#include "NPU/ObjDump/ElfInventory.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace npu::objdump;
namespace cl = llvm::cl;
namespace json = llvm::json;

namespace {

constexpr const char *kSchema = "npu-objdump/1";

cl::OptionCategory category("npu-objdump options");

cl::opt<std::string> blobPath(cl::Positional, cl::Required, cl::desc("<blob>"),
                              cl::cat(category));
cl::opt<bool> jsonOutput("json", cl::desc("Print the inventory as JSON"),
                         cl::cat(category));
cl::opt<bool> listSections("sections",
                           cl::desc("Also list every section (text output; "
                                    "JSON always has them)"),
                           cl::cat(category));
cl::opt<bool> decodeBlobOpt(
    "decode",
    cl::desc("Also decode the NPU 5010 descriptors, symbols, relocations "
             "and CMX layout (text, or the JSON member 'decode')"),
    cl::cat(category));
cl::opt<bool> allFields("all-fields",
                        cl::desc("With --decode, list descriptor fields that "
                                 "are 0 too (text output; JSON always has "
                                 "them)"),
                        cl::cat(category));

int failWith(llvm::StringRef file, const llvm::Twine &reason) {
  llvm::errs() << "npu-objdump: error: " << file << ": " << reason << "\n";
  return 1;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  cl::HideUnrelatedOptions(category);
  cl::ParseCommandLineOptions(argc, argv, "Inventory of a compiled NPU blob\n");

  // Only the file name goes into the output, so a report never carries the
  // directory layout of the machine that wrote it.
  llvm::StringRef fileName = llvm::sys::path::filename(blobPath);

  auto bufferOrErr = llvm::MemoryBuffer::getFile(
      blobPath, /*IsText=*/false, /*RequiresNullTerminator=*/false);
  if (!bufferOrErr)
    return failWith(fileName,
                    "cannot read: " + bufferOrErr.getError().message());
  llvm::StringRef bytes = (*bufferOrErr)->getBuffer();

  llvm::Expected<Inventory> inv = buildInventory(bytes);
  if (!inv)
    return failWith(fileName, llvm::toString(inv.takeError()));

  std::optional<Decode> decoded;
  if (decodeBlobOpt) {
    llvm::Expected<Decode> d = decodeBlob(bytes, *inv);
    if (!d)
      return failWith(fileName, "decode: " + llvm::toString(d.takeError()));
    decoded = std::move(*d);
  }

  if (jsonOutput) {
    auto digest = llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes));
    json::Object root{
        {"schema", kSchema},
        {"tool", json::Object{{"name", "npu-objdump"},
                              {"git_sha", NPU_GIT_SHA},
                              {"git_dirty", NPU_GIT_DIRTY}}},
        {"blob", json::Object{{"file", fileName},
                              {"bytes", bytes.size()},
                              {"sha256", llvm::toHex(digest, true)}}},
        {"inventory", toJSON(*inv)},
    };
    if (decoded)
      root["decode"] = toJSON(*decoded);
    llvm::outs() << llvm::formatv("{0:2}", json::Value(std::move(root)))
                 << "\n";
    return 0;
  }

  llvm::outs() << fileName << "\n";
  printInventory(llvm::outs(), *inv, listSections);
  if (decoded)
    printDecode(llvm::outs(), *decoded, allFields);
  return 0;
}
