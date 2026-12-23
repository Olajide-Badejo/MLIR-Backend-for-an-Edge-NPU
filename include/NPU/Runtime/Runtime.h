//===- Runtime.h - Running an NPU blob through Level Zero -------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The runtime of spec Section 9 (ADR 0019). A Session owns the loader, the
// NPU driver and device, a context and one command queue, and records what
// the driver says about itself. A Graph is one blob loaded as
// ZE_GRAPH_FORMAT_NATIVE with a host buffer bound to every argument and a
// command list, built once, that brackets the graph's execution with two
// global timestamp writes and then signals an event:
//
//   write timestamp -> execute graph -> write timestamp -> signal event
//
// Each iteration resubmits that list and waits on the event and then the
// fence, each wait with the caller's timeout. The host clock is read around
// submit and wait; the device time is the difference of the two timestamps
// converted with the device timer frequency. Inputs are written into the
// bound buffers before the first iteration and outputs read after the last,
// so no copy is inside a timed region.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_RUNTIME_H
#define NPU_RUNTIME_RUNTIME_H

#include "NPU/Runtime/Argument.h"
#include "NPU/Runtime/Watchdog.h"
#include "NPU/Runtime/ZeApi.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace npu::rt {

/// A device wait that returned ZE_RESULT_NOT_READY after its timeout. Kept
/// apart from other failures because after one the device's state is unknown
/// and the caller must not tear down objects the device may still own.
class DeviceTimeoutError : public llvm::ErrorInfo<DeviceTimeoutError> {
public:
  static char ID;
  DeviceTimeoutError(std::string call, uint64_t timeoutMs)
      : call_(std::move(call)), timeoutMs_(timeoutMs) {}
  void log(llvm::raw_ostream &os) const override;
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }

private:
  std::string call_;
  uint64_t timeoutMs_;
};

struct ExtensionProperty {
  std::string name;
  uint32_t version = 0; // ZE_MAKE_VERSION(major, minor); 0 when absent
};

/// "major.minor" of a ZE_MAKE_VERSION value.
std::string versionString(uint32_t version);

/// What the loader, driver and device report, for the manifest.
struct SessionInfo {
  std::string loaderPath;
  std::string loaderFileVersion;
  /// zelLoaderGetVersions, "name" -> "major.minor.patch".
  std::vector<std::pair<std::string, std::string>> loaderComponents;
  /// "zeInitDrivers(NPU)" or "zeInit(ZE_INIT_FLAG_VPU_ONLY)".
  std::string initPath;

  uint32_t driverApiVersion = 0;
  uint32_t driverVersionRaw = 0;
  std::string driverUuid;
  std::string umdPath;
  std::string umdFileVersion;
  std::vector<ExtensionProperty> extensions;
  /// The extension entries chosen, and the table versions asked for.
  ExtensionProperty graphExtension;
  uint32_t graphTableVersion = 0;
  ExtensionProperty profilingExtension;
  uint32_t profilingTableVersion = 0;
  ExtensionProperty driverNpuExtension;
  /// "pfnGetExtension" (the NPU driver extension hands out versioned
  /// tables) or "zeDriverGetExtensionFunctionAddress".
  std::string tableQuery;

  std::string deviceName;
  uint32_t vendorId = 0, deviceId = 0, subdeviceId = 0;
  uint32_t coreClockRate = 0;
  uint32_t numSlices = 0;
  uint32_t deviceFlags = 0;
  uint64_t maxMemAllocSize = 0;
  std::string deviceUuid;
  /// Device timer as ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES reports it (ns per
  /// tick) and as ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2 reports it (ticks
  /// per second). The frequency is what converts timestamps.
  uint64_t timerResolutionNs = 0;
  uint64_t timerFrequencyHz = 0;
  uint32_t timestampValidBits = 0;
  uint32_t kernelTimestampValidBits = 0;
  std::string architecture;
  std::string architectureSource;
  uint32_t queueOrdinal = 0;

  bool haveGraphProperties2 = false;
  uint32_t compilerVersionMajor = 0, compilerVersionMinor = 0;
  uint32_t graphFormatsSupported = 0;
  uint32_t maxOVOpsetVersionSupported = 0;
  std::string elfVersion;
  std::string runtimeVersion;
  std::optional<uint32_t> profilingDataVersion;
  /// Each entry of the graph and profiling tables the driver returned, and
  /// whether it is non-null: the API surface actually available.
  std::vector<std::pair<std::string, bool>> graphFunctions;
  std::vector<std::pair<std::string, bool>> profilingFunctions;
};

class Session {
public:
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;

  /// Loads the loader, finds the Intel NPU driver by its UUID and its first
  /// device of type VPU, requires the graph extension, and creates a context
  /// and a compute command queue. The watchdog guards the calls that take
  /// no timeout.
  static llvm::Expected<std::unique_ptr<Session>> open(Watchdog &watchdog);

  const SessionInfo &info() const { return info_; }
  const ZeApi &ze() const { return loader_->api(); }
  const ze_graph_dditable_ext_t &graphTable() const { return *graph_; }
  const ze_graph_profiling_dditable_ext_t *profilingTable() const {
    return profiling_;
  }
  uint32_t graphTableVersion() const { return info_.graphTableVersion; }
  ze_driver_handle_t driver() const { return driver_; }
  ze_device_handle_t device() const { return device_; }
  ze_context_handle_t context() const { return context_; }
  ze_command_queue_handle_t queue() const { return queue_; }
  Watchdog &watchdog() const { return *watchdog_; }

private:
  Session() = default;
  llvm::Error init();

  std::unique_ptr<ZeLoader> loader_;
  Watchdog *watchdog_ = nullptr;
  SessionInfo info_;
  ze_driver_handle_t driver_ = nullptr;
  ze_device_handle_t device_ = nullptr;
  ze_context_handle_t context_ = nullptr;
  ze_command_queue_handle_t queue_ = nullptr;
  ze_graph_dditable_ext_t *graph_ = nullptr;
  ze_graph_profiling_dditable_ext_t *profiling_ = nullptr;
};

struct GraphOptions {
  /// Ask for a per layer profile. Also implied when the blob says it was
  /// compiled with profiling, because then the driver requires a query.
  bool profile = false;
  std::chrono::milliseconds waitTimeout{10000};
  /// Deadline for graph creation and initialisation, which take no timeout.
  std::chrono::milliseconds setupTimeout{120000};
};

struct GraphInfo {
  uint32_t numArgs = 0;
  /// From pfnGetProperties2 or 3; nullopt when the driver predates them.
  std::optional<uint32_t> initStageRequired;
  std::optional<uint32_t> propertyFlags;
  bool profilingQueryAttached = false;
  /// How initialisation was done: "pfnGraphInitialize",
  /// "pfnAppendGraphInitialize", or both joined with '+'.
  std::string initPath;
};

struct IterationTiming {
  double hostNs = 0;
  /// nullopt when the timestamps were not written or went backwards; the
  /// reason is in deviceTimeNote.
  std::optional<double> deviceNs;
  uint64_t deviceTicks = 0;
};

struct LayerProfile {
  std::string name;
  std::string layerType;
  /// The driver's ze_layer_status_t, named by the vendored header
  /// (NOT_RUN = 1, OPTIMIZED_OUT = 2, EXECUTED = 3), and its raw value.
  /// Driver 32.0.100.4841 reports 2 for layers that plainly ran, and
  /// OpenVINO ignores the field, so it is recorded, never relied on.
  std::string status;
  int statusRaw = 0;
  /// The execution unit by OpenVINO's rule (profiling.hpp in its NPU
  /// plugin): "Shave" if any SHAVE time, else "DPU" if any DPU time, else
  /// "DMA".
  std::string execType;
  uint64_t startNs = 0;
  uint64_t durationNs = 0;
  uint64_t dpuNs = 0, swNs = 0, dmaNs = 0;
};

class Graph {
public:
  ~Graph();
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  /// Creates the graph from `blob`, reads its argument properties, allocates
  /// and binds a zeroed host buffer per argument, initialises it, and builds
  /// the execution command list.
  static llvm::Expected<std::unique_ptr<Graph>>
  load(Session &session, llvm::ArrayRef<uint8_t> blob,
       const GraphOptions &options);

  const GraphInfo &info() const { return info_; }
  llvm::ArrayRef<ArgDesc> args() const { return args_; }
  /// The bound buffer of argument `position` in args().
  llvm::MutableArrayRef<uint8_t> buffer(size_t position);

  /// Runs the graph once and waits for it, within the wait timeout.
  llvm::Expected<IterationTiming> execute();

  /// Why device time is missing, when it is.
  const std::string &deviceTimeNote() const { return deviceTimeNote_; }

  /// The layer level profile of the most recent execution.
  llvm::Expected<std::vector<LayerProfile>> layerProfile();

  /// Replaces the profiling query with a fresh one from the pool and
  /// rebuilds the command list around it.
  llvm::Error renewProfilingQuery();

private:
  Graph(Session &session) : session_(session) {}
  llvm::Error create(llvm::ArrayRef<uint8_t> blob);
  llvm::Error readArguments();
  llvm::Error allocate();
  llvm::Error initialize();
  llvm::Error buildCommandList();
  llvm::Error graphCall(llvm::StringRef call, ze_result_t result);
  llvm::Error waitFence(llvm::StringRef what);

  Session &session_;
  GraphOptions options_;
  std::vector<uint8_t> blob_;
  ze_graph_handle_t graph_ = nullptr;
  GraphInfo info_;
  std::vector<ArgDesc> args_;
  std::vector<void *> buffers_;
  std::vector<uint64_t> bufferSizes_;
  void *timestamps_ = nullptr;
  ze_event_pool_handle_t eventPool_ = nullptr;
  ze_event_handle_t event_ = nullptr;
  ze_fence_handle_t fence_ = nullptr;
  ze_command_list_handle_t list_ = nullptr;
  ze_graph_profiling_pool_handle_t profilingPool_ = nullptr;
  ze_graph_profiling_query_handle_t profilingQuery_ = nullptr;
  std::string deviceTimeNote_;
};

/// The power source as GetSystemPowerStatus reports it: "ac", "battery", or
/// "unknown" when Windows does not say (never a guess).
std::string powerSource();

} // namespace npu::rt

#endif // NPU_RUNTIME_RUNTIME_H
