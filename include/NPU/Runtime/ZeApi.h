//===- ZeApi.h - Level Zero, loaded at run time -----------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The Level Zero loader is found and bound at run time, not linked (ADR 0018).
// No import library for ze_loader.dll exists on this machine or on a hosted
// runner, and binding at run time means the tools build and link everywhere
// and only fail, with a named reason, when they are asked to touch a device.
//
// The vendored headers are used for types and for the signatures of the
// functions: every entry of the table below is declared as
// decltype(&::zeSomething), an unevaluated use that needs no definition, so
// the table cannot drift from the header it was compiled against.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_ZEAPI_H
#define NPU_RUNTIME_ZEAPI_H

// The headers mark every function __declspec(dllexport) on Windows, which is
// right for the loader that defines them and wrong for a program that only
// borrows their declarations. Emptying the macros keeps this program from
// claiming to export symbols it never defines.
#ifndef ZE_APIEXPORT
#define ZE_APIEXPORT
#endif
#ifndef ZE_DLLEXPORT
#define ZE_DLLEXPORT
#endif

#include "loader/ze_loader.h"
#include "ze_api.h"
#include "ze_driver_npu_ext.h"
#include "ze_graph_ext.h"
#include "ze_graph_profiling_ext.h"
#include "ze_intel_npu_uuid.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <memory>
#include <string>
#include <vector>

namespace npu::rt {

/// Functions npu-run cannot work without. A loader missing any of them is
/// refused at load time with the name of the first one missing.
#define NPU_ZE_REQUIRED_FUNCTIONS(X)                                           \
  X(zeInit)                                                                    \
  X(zeDriverGet)                                                               \
  X(zeDriverGetProperties)                                                     \
  X(zeDriverGetApiVersion)                                                     \
  X(zeDriverGetExtensionProperties)                                            \
  X(zeDriverGetExtensionFunctionAddress)                                       \
  X(zeDeviceGet)                                                               \
  X(zeDeviceGetProperties)                                                     \
  X(zeDeviceGetCommandQueueGroupProperties)                                    \
  X(zeContextCreate)                                                           \
  X(zeContextDestroy)                                                          \
  X(zeCommandQueueCreate)                                                      \
  X(zeCommandQueueDestroy)                                                     \
  X(zeCommandQueueExecuteCommandLists)                                         \
  X(zeCommandListCreate)                                                       \
  X(zeCommandListDestroy)                                                      \
  X(zeCommandListClose)                                                        \
  X(zeCommandListAppendWriteGlobalTimestamp)                                   \
  X(zeCommandListAppendSignalEvent)                                            \
  X(zeFenceCreate)                                                             \
  X(zeFenceDestroy)                                                            \
  X(zeFenceHostSynchronize)                                                    \
  X(zeFenceReset)                                                              \
  X(zeEventPoolCreate)                                                         \
  X(zeEventPoolDestroy)                                                        \
  X(zeEventCreate)                                                             \
  X(zeEventDestroy)                                                            \
  X(zeEventHostSynchronize)                                                    \
  X(zeEventHostReset)                                                          \
  X(zeMemAllocHost)                                                            \
  X(zeMemFree)

/// Functions that newer loaders have and older ones may not. Each has a
/// fallback, and the manifest records which path was taken.
#define NPU_ZE_OPTIONAL_FUNCTIONS(X)                                           \
  X(zeInitDrivers)                                                             \
  X(zeDeviceGetGlobalTimestamps)                                               \
  X(zelLoaderGetVersions)

/// The loader's entry points, bound with GetProcAddress.
struct ZeApi {
#define NPU_ZE_DECLARE(name) decltype(&::name) name = nullptr;
  NPU_ZE_REQUIRED_FUNCTIONS(NPU_ZE_DECLARE)
  NPU_ZE_OPTIONAL_FUNCTIONS(NPU_ZE_DECLARE)
#undef NPU_ZE_DECLARE
};

/// A loaded ze_loader and what is known about the file it came from.
class ZeLoader {
public:
  ~ZeLoader();
  ZeLoader(const ZeLoader &) = delete;
  ZeLoader &operator=(const ZeLoader &) = delete;

  /// Loads ze_loader.dll from System32 only and binds the table. Fails with
  /// the reason (not Windows, the file is absent, a required function is
  /// missing) and never searches the current directory or PATH, so a stray
  /// DLL beside the program cannot stand in for the system loader.
  static llvm::Expected<std::unique_ptr<ZeLoader>> load();

  const ZeApi &api() const { return api_; }
  /// Absolute path of the module that was loaded.
  const std::string &path() const { return path_; }
  /// File version from the module's version resource, "a.b.c.d", or empty
  /// when the resource could not be read.
  const std::string &fileVersion() const { return fileVersion_; }

private:
  ZeLoader() = default;
  void *module_ = nullptr;
  ZeApi api_;
  std::string path_;
  std::string fileVersion_;
};

/// The enumerator name of a ze_result_t ("ZE_RESULT_ERROR_DEVICE_LOST"), or
/// "ZE_RESULT_<unknown>" for a value the vendored header does not define.
llvm::StringRef zeResultName(ze_result_t result);

/// An error that names the Level Zero call that failed and its result, for
/// example "zeContextCreate failed: ZE_RESULT_ERROR_UNINITIALIZED
/// (0x78000001)".
llvm::Error zeError(llvm::StringRef call, ze_result_t result);

/// zeError when `result` is not ZE_RESULT_SUCCESS, success otherwise.
inline llvm::Error zeCheck(llvm::StringRef call, ze_result_t result) {
  if (result == ZE_RESULT_SUCCESS)
    return llvm::Error::success();
  return zeError(call, result);
}

/// The path and file version of a module already loaded into this process,
/// found by its file name (for example the NPU driver's user mode DLL, which
/// the loader pulls in). Empty strings when it is not loaded or on a platform
/// without the notion.
struct ModuleVersion {
  std::string path;
  std::string fileVersion;
};
ModuleVersion loadedModuleVersion(llvm::StringRef fileName);

} // namespace npu::rt

#endif // NPU_RUNTIME_ZEAPI_H
