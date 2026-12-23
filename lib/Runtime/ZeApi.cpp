//===- ZeApi.cpp - Level Zero, loaded at run time -------------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/ZeApi.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace npu::rt {

namespace {

struct ResultName {
  ze_result_t value;
  const char *name;
};

// Generated from the ze_result_t enumeration of the vendored ze_api.h. A
// table rather than a switch, because a later header may give two names the
// same value and a switch would then stop compiling over a cosmetic.
constexpr ResultName kResultNames[] = {
#define NPU_ZE_RESULT(name) {name, #name},
    NPU_ZE_RESULT(ZE_RESULT_SUCCESS) NPU_ZE_RESULT(ZE_RESULT_NOT_READY) NPU_ZE_RESULT(
        ZE_RESULT_ERROR_DEVICE_LOST) NPU_ZE_RESULT(ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY) NPU_ZE_RESULT(ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)
        NPU_ZE_RESULT(ZE_RESULT_ERROR_MODULE_BUILD_FAILURE) NPU_ZE_RESULT(ZE_RESULT_ERROR_MODULE_LINK_FAILURE) NPU_ZE_RESULT(
            ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET) NPU_ZE_RESULT(ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE)
            NPU_ZE_RESULT(ZE_RESULT_EXP_ERROR_DEVICE_IS_NOT_VERTEX) NPU_ZE_RESULT(
                ZE_RESULT_EXP_ERROR_VERTEX_IS_NOT_DEVICE) NPU_ZE_RESULT(ZE_RESULT_EXP_ERROR_REMOTE_DEVICE)
                NPU_ZE_RESULT(ZE_RESULT_EXP_ERROR_OPERANDS_INCOMPATIBLE) NPU_ZE_RESULT(
                    ZE_RESULT_EXP_RTAS_BUILD_RETRY) NPU_ZE_RESULT(ZE_RESULT_EXP_RTAS_BUILD_DEFERRED)
                    NPU_ZE_RESULT(ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS) NPU_ZE_RESULT(
                        ZE_RESULT_ERROR_NOT_AVAILABLE) NPU_ZE_RESULT(ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE)
                        NPU_ZE_RESULT(ZE_RESULT_WARNING_DROPPED_DATA) NPU_ZE_RESULT(
                            ZE_RESULT_ERROR_UNINITIALIZED) NPU_ZE_RESULT(ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
                            NPU_ZE_RESULT(ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) NPU_ZE_RESULT(
                                ZE_RESULT_ERROR_INVALID_ARGUMENT) NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_NULL_HANDLE)
                                NPU_ZE_RESULT(ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE) NPU_ZE_RESULT(
                                    ZE_RESULT_ERROR_INVALID_NULL_POINTER) NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_SIZE)
                                    NPU_ZE_RESULT(ZE_RESULT_ERROR_UNSUPPORTED_SIZE) NPU_ZE_RESULT(
                                        ZE_RESULT_ERROR_UNSUPPORTED_ALIGNMENT) NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT)
                                        NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_ENUMERATION) NPU_ZE_RESULT(
                                            ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION) NPU_ZE_RESULT(ZE_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT)
                                            NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_NATIVE_BINARY) NPU_ZE_RESULT(
                                                ZE_RESULT_ERROR_INVALID_GLOBAL_NAME) NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_KERNEL_NAME)
                                                NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_FUNCTION_NAME) NPU_ZE_RESULT(
                                                    ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION)
                                                    NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_GLOBAL_WIDTH_DIMENSION) NPU_ZE_RESULT(
                                                        ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX)
                                                        NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE) NPU_ZE_RESULT(
                                                            ZE_RESULT_ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE)
                                                            NPU_ZE_RESULT(ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED) NPU_ZE_RESULT(
                                                                ZE_RESULT_ERROR_INVALID_COMMAND_LIST_TYPE)
                                                                NPU_ZE_RESULT(ZE_RESULT_ERROR_OVERLAPPING_REGIONS) NPU_ZE_RESULT(
                                                                    ZE_RESULT_WARNING_ACTION_REQUIRED)
                                                                    NPU_ZE_RESULT(
                                                                        ZE_RESULT_ERROR_INVALID_KERNEL_HANDLE)
                                                                        NPU_ZE_RESULT(
                                                                            ZE_RESULT_EXT_RTAS_BUILD_RETRY)
                                                                            NPU_ZE_RESULT(
                                                                                ZE_RESULT_EXT_RTAS_BUILD_DEFERRED)
                                                                                NPU_ZE_RESULT(
                                                                                    ZE_RESULT_EXT_ERROR_OPERANDS_INCOMPATIBLE)
                                                                                    NPU_ZE_RESULT(
                                                                                        ZE_RESULT_ERROR_SURVIVABILITY_MODE_DETECTED)
                                                                                        NPU_ZE_RESULT(
                                                                                            ZE_RESULT_ERROR_ADDRESS_NOT_FOUND)
                                                                                            NPU_ZE_RESULT(
                                                                                                ZE_RESULT_ERROR_UNKNOWN)
#undef NPU_ZE_RESULT
};

#ifdef _WIN32
std::string toUtf8(const std::wstring &wide) {
  std::string out;
  if (!llvm::convertWideToUTF8(wide, out))
    return {};
  return out;
}

std::string modulePath(HMODULE module) {
  std::wstring buffer(MAX_PATH, L'\0');
  for (;;) {
    DWORD n = GetModuleFileNameW(module, buffer.data(),
                                 static_cast<DWORD>(buffer.size()));
    if (n == 0)
      return {};
    if (n < buffer.size()) {
      buffer.resize(n);
      return toUtf8(buffer);
    }
    buffer.resize(buffer.size() * 2);
  }
}

// The fixed file version from a module's version resource. This is the
// version Windows shows in a file's properties, and for the NPU driver it is
// the driver package version (32.0.100.4841 on this machine), which the
// Level Zero driver properties only give in an encoded form.
std::string fileVersionOf(const std::string &utf8Path) {
  std::wstring wide;
  if (utf8Path.empty() || !llvm::ConvertUTF8toWide(utf8Path, wide))
    return {};
  DWORD ignored = 0;
  DWORD size = GetFileVersionInfoSizeW(wide.c_str(), &ignored);
  if (size == 0)
    return {};
  std::vector<char> data(size);
  if (!GetFileVersionInfoW(wide.c_str(), 0, size, data.data()))
    return {};
  VS_FIXEDFILEINFO *info = nullptr;
  UINT len = 0;
  if (!VerQueryValueW(data.data(), L"\\", reinterpret_cast<void **>(&info),
                      &len) ||
      info == nullptr || len < sizeof(VS_FIXEDFILEINFO))
    return {};
  std::string out;
  llvm::raw_string_ostream os(out);
  os << HIWORD(info->dwFileVersionMS) << '.' << LOWORD(info->dwFileVersionMS)
     << '.' << HIWORD(info->dwFileVersionLS) << '.'
     << LOWORD(info->dwFileVersionLS);
  return out;
}
#endif

} // namespace

llvm::StringRef zeResultName(ze_result_t result) {
  for (const ResultName &entry : kResultNames)
    if (entry.value == result)
      return entry.name;
  return "ZE_RESULT_<unknown>";
}

llvm::Error zeError(llvm::StringRef call, ze_result_t result) {
  std::string message;
  llvm::raw_string_ostream os(message);
  os << call << " failed: " << zeResultName(result) << " ("
     << llvm::format_hex(static_cast<uint32_t>(result), 10) << ")";
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message);
}

ZeLoader::~ZeLoader() {
#ifdef _WIN32
  // The driver keeps threads alive inside the process, and unloading the
  // loader under them is a known way to crash at exit. The module is left
  // loaded; the process exit unmaps it.
  (void)module_;
#endif
}

llvm::Expected<std::unique_ptr<ZeLoader>> ZeLoader::load() {
#ifdef _WIN32
  // System32 only. LOAD_LIBRARY_SEARCH_SYSTEM32 makes the search skip the
  // application directory, the current directory and PATH, so the system's
  // loader is the only candidate (ADR 0018).
  HMODULE module =
      LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) {
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "cannot load ze_loader.dll from System32 (GetLastError %lu); the "
        "Level Zero loader ships with the Intel NPU and GPU drivers",
        static_cast<unsigned long>(GetLastError()));
  }
  std::unique_ptr<ZeLoader> loader(new ZeLoader());
  loader->module_ = module;
  loader->path_ = modulePath(module);
  loader->fileVersion_ = fileVersionOf(loader->path_);

#define NPU_ZE_BIND_REQUIRED(name)                                             \
  loader->api_.name =                                                          \
      reinterpret_cast<decltype(&::name)>(GetProcAddress(module, #name));      \
  if (loader->api_.name == nullptr)                                            \
    return llvm::createStringError(llvm::inconvertibleErrorCode(),             \
                                   "ze_loader.dll at %s has no export %s",     \
                                   loader->path_.c_str(), #name);
#define NPU_ZE_BIND_OPTIONAL(name)                                             \
  loader->api_.name =                                                          \
      reinterpret_cast<decltype(&::name)>(GetProcAddress(module, #name));
  NPU_ZE_REQUIRED_FUNCTIONS(NPU_ZE_BIND_REQUIRED)
  NPU_ZE_OPTIONAL_FUNCTIONS(NPU_ZE_BIND_OPTIONAL)
#undef NPU_ZE_BIND_REQUIRED
#undef NPU_ZE_BIND_OPTIONAL
  return loader;
#else
  return llvm::createStringError(
      llvm::inconvertibleErrorCode(),
      "npu-run drives the NPU through the Windows Level Zero loader; this "
      "platform is not supported");
#endif
}

ModuleVersion loadedModuleVersion(llvm::StringRef fileName) {
  ModuleVersion out;
#ifdef _WIN32
  std::wstring wide;
  if (!llvm::ConvertUTF8toWide(fileName, wide))
    return out;
  HMODULE module = GetModuleHandleW(wide.c_str());
  if (module == nullptr)
    return out;
  out.path = modulePath(module);
  out.fileVersion = fileVersionOf(out.path);
#else
  (void)fileName;
#endif
  return out;
}

} // namespace npu::rt
