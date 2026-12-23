//===- Runtime.cpp - Running an NPU blob through Level Zero ---------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Runtime.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <cstring>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace npu::rt {

char DeviceTimeoutError::ID = 0;

void DeviceTimeoutError::log(llvm::raw_ostream &os) const {
  os << call_ << " timed out after " << timeoutMs_
     << " ms (ZE_RESULT_NOT_READY); the device did not finish in time";
}

std::string versionString(uint32_t version) {
  return std::to_string(ZE_MAJOR_VERSION(version)) + "." +
         std::to_string(ZE_MINOR_VERSION(version));
}

namespace {

using namespace std::chrono;

llvm::Error runtimeError(const llvm::Twine &message) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(), message.str());
}

std::string hexBytes(const uint8_t *bytes, size_t n) {
  return llvm::toHex(llvm::ArrayRef<uint8_t>(bytes, n), /*LowerCase=*/true);
}

/// A fixed size character array from the driver, up to its first NUL and
/// never past its end, so a driver that fills the array without a terminator
/// cannot make this read beyond it.
template <size_t N> std::string fixedString(const char (&chars)[N]) {
  size_t len = 0;
  while (len < N && chars[len] != '\0')
    ++len;
  return std::string(chars, len);
}

/// The architecture number for a PCI device id. The table is the one the
/// OpenVINO 2026.5.1 NPU plugin uses (zero_device.cpp, ZeroDevice::getName);
/// an id not in it is reported as unknown, never guessed.
std::string architectureFor(uint32_t deviceId) {
  switch (deviceId) {
  case 0x7D1D:
  case 0xAD1D:
    return "3720";
  case 0x643E:
    return "4000";
  case 0xB03E:
    return "5010";
  case 0xFD3E:
    return "5020";
  case 0xD71D:
    return "6010";
  default:
    return "unknown";
  }
}

/// The driver's extension entry for `name`, chosen as OpenVINO does: the
/// first entry whose version is at least `target`, else the newest. Older
/// drivers name graph extension versions separately (ZE_extension_graph_1_2),
/// so for the graph extension a name followed by "_<digit>" also matches.
ExtensionProperty chooseExtension(llvm::ArrayRef<ExtensionProperty> props,
                                  llvm::StringRef name, uint32_t target) {
  ExtensionProperty best;
  for (const ExtensionProperty &p : props) {
    llvm::StringRef pname = p.name;
    bool match = pname == name;
    if (!match && name == ZE_GRAPH_EXT_NAME && pname.starts_with(name)) {
      llvm::StringRef rest = pname.drop_front(name.size());
      match = rest.size() >= 2 && rest[0] == '_' && llvm::isDigit(rest[1]);
    }
    if (!match)
      continue;
    if (p.version >= target)
      return p;
    if (p.version > best.version)
      best = p;
  }
  return best;
}

} // namespace

//===----------------------------------------------------------------------===//
// Session
//===----------------------------------------------------------------------===//

Session::~Session() {
  if (queue_)
    (void)ze().zeCommandQueueDestroy(queue_);
  if (context_)
    (void)ze().zeContextDestroy(context_);
}

llvm::Expected<std::unique_ptr<Session>> Session::open(Watchdog &watchdog) {
  std::unique_ptr<Session> session(new Session());
  session->watchdog_ = &watchdog;
  auto loader = ZeLoader::load();
  if (!loader)
    return loader.takeError();
  session->loader_ = std::move(*loader);
  if (auto err = session->init())
    return std::move(err);
  return session;
}

llvm::Error Session::init() {
  const ZeApi &api = ze();
  info_.loaderPath = loader_->path();
  info_.loaderFileVersion = loader_->fileVersion();

  // Driver initialisation: zeInitDrivers restricted to NPU drivers when the
  // loader has it, zeInit(VPU_ONLY) otherwise, which is the order OpenVINO
  // uses. Neither takes a timeout, so the watchdog guards both.
  std::vector<ze_driver_handle_t> drivers;
  {
    WatchdogScope guard(*watchdog_, "Level Zero driver initialisation",
                        seconds(60));
    bool done = false;
    if (api.zeInitDrivers) {
      ze_init_driver_type_desc_t desc = {};
      desc.stype = ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC;
      desc.flags = ZE_INIT_DRIVER_TYPE_FLAG_NPU;
      uint32_t count = 0;
      if (api.zeInitDrivers(&count, nullptr, &desc) == ZE_RESULT_SUCCESS &&
          count > 0) {
        drivers.resize(count);
        if (auto err =
                zeCheck("zeInitDrivers",
                        api.zeInitDrivers(&count, drivers.data(), &desc)))
          return err;
        drivers.resize(count);
        info_.initPath = "zeInitDrivers(ZE_INIT_DRIVER_TYPE_FLAG_NPU)";
        done = true;
      }
    }
    if (!done) {
      if (auto err = zeCheck("zeInit", api.zeInit(ZE_INIT_FLAG_VPU_ONLY)))
        return err;
      uint32_t count = 0;
      if (auto err = zeCheck("zeDriverGet", api.zeDriverGet(&count, nullptr)))
        return err;
      drivers.resize(count);
      if (auto err =
              zeCheck("zeDriverGet", api.zeDriverGet(&count, drivers.data())))
        return err;
      drivers.resize(count);
      info_.initPath = "zeInit(ZE_INIT_FLAG_VPU_ONLY)";
    }
  }

  if (api.zelLoaderGetVersions) {
    size_t n = 0;
    if (api.zelLoaderGetVersions(&n, nullptr) == ZE_RESULT_SUCCESS && n > 0) {
      std::vector<zel_component_version_t> versions(n);
      if (api.zelLoaderGetVersions(&n, versions.data()) == ZE_RESULT_SUCCESS) {
        for (size_t i = 0; i < n && i < versions.size(); ++i) {
          const zel_version_t &v = versions[i].component_lib_version;
          info_.loaderComponents.emplace_back(
              fixedString(versions[i].component_name),
              std::to_string(v.major) + "." + std::to_string(v.minor) + "." +
                  std::to_string(v.patch));
        }
      }
    }
  }

  // The NPU driver is the one with Intel's NPU driver UUID.
  const uint8_t npuUuid[ZE_MAX_DRIVER_UUID_SIZE] = ze_intel_npu_driver_uuid;
  ze_driver_properties_t driverProps = {};
  for (ze_driver_handle_t candidate : drivers) {
    ze_driver_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    if (auto err = zeCheck("zeDriverGetProperties",
                           api.zeDriverGetProperties(candidate, &props)))
      return err;
    if (std::memcmp(props.uuid.id, npuUuid, sizeof(npuUuid)) == 0) {
      driver_ = candidate;
      driverProps = props;
      break;
    }
  }
  if (!driver_)
    return runtimeError("no Level Zero driver with the Intel NPU driver UUID "
                        "among " +
                        llvm::Twine(drivers.size()) +
                        " driver(s); is the NPU driver installed?");
  info_.driverVersionRaw = driverProps.driverVersion;
  info_.driverUuid = hexBytes(driverProps.uuid.id, ZE_MAX_DRIVER_UUID_SIZE);
  ze_api_version_t apiVersion = {};
  if (auto err = zeCheck("zeDriverGetApiVersion",
                         api.zeDriverGetApiVersion(driver_, &apiVersion)))
    return err;
  info_.driverApiVersion = static_cast<uint32_t>(apiVersion);
  ModuleVersion umd = loadedModuleVersion("npu_level_zero_umd.dll");
  info_.umdPath = umd.path;
  info_.umdFileVersion = umd.fileVersion;

  // Extensions.
  uint32_t extCount = 0;
  if (auto err = zeCheck(
          "zeDriverGetExtensionProperties",
          api.zeDriverGetExtensionProperties(driver_, &extCount, nullptr)))
    return err;
  std::vector<ze_driver_extension_properties_t> extProps(extCount);
  if (auto err = zeCheck("zeDriverGetExtensionProperties",
                         api.zeDriverGetExtensionProperties(driver_, &extCount,
                                                            extProps.data())))
    return err;
  for (uint32_t i = 0; i < extCount && i < extProps.size(); ++i)
    info_.extensions.push_back(
        {fixedString(extProps[i].name), extProps[i].version});

  info_.driverNpuExtension = chooseExtension(
      info_.extensions, ZE_DRIVER_NPU_EXT_NAME, ZE_DRIVER_NPU_EXT_VERSION_1_0);
  ze_driver_npu_dditable_ext_t *driverNpu = nullptr;
  if (info_.driverNpuExtension.version != 0) {
    if (auto err = zeCheck("zeDriverGetExtensionFunctionAddress(" +
                               info_.driverNpuExtension.name + ")",
                           api.zeDriverGetExtensionFunctionAddress(
                               driver_, info_.driverNpuExtension.name.c_str(),
                               reinterpret_cast<void **>(&driverNpu))))
      return err;
  }
  // With the NPU driver extension the driver hands out a table laid out for
  // the version asked for; without it, the table of the named entry.
  auto getTable = [&](const ExtensionProperty &ext, uint32_t version,
                      void **table) -> llvm::Error {
    if (driverNpu && driverNpu->pfnGetExtension) {
      info_.tableQuery = "pfnGetExtension";
      ze_driver_extension_npu_ext_t request = {
          ZE_STRUCTURE_TYPE_DRIVER_EXTENSION_NPU_EXT, nullptr, ext.name.c_str(),
          version, table};
      return zeCheck("pfnGetExtension(" + ext.name + ", " +
                         versionString(version) + ")",
                     driverNpu->pfnGetExtension(driver_, &request));
    }
    info_.tableQuery = "zeDriverGetExtensionFunctionAddress";
    return zeCheck("zeDriverGetExtensionFunctionAddress(" + ext.name + ")",
                   api.zeDriverGetExtensionFunctionAddress(
                       driver_, ext.name.c_str(), table));
  };

  info_.graphExtension = chooseExtension(info_.extensions, ZE_GRAPH_EXT_NAME,
                                         ZE_GRAPH_EXT_VERSION_CURRENT);
  if (info_.graphExtension.version == 0)
    return runtimeError("the NPU driver does not offer the graph extension "
                        "(" ZE_GRAPH_EXT_NAME "), which npu-run requires");
  if (ZE_MAJOR_VERSION(info_.graphExtension.version) !=
      ZE_MAJOR_VERSION(ZE_GRAPH_EXT_VERSION_CURRENT))
    return runtimeError(
        "the driver's graph extension is version " +
        versionString(info_.graphExtension.version) +
        "; the vendored header knows major version " +
        llvm::Twine(ZE_MAJOR_VERSION(ZE_GRAPH_EXT_VERSION_CURRENT)));
  info_.graphTableVersion = std::min<uint32_t>(info_.graphExtension.version,
                                               ZE_GRAPH_EXT_VERSION_CURRENT);
  if (auto err = getTable(info_.graphExtension, info_.graphTableVersion,
                          reinterpret_cast<void **>(&graph_)))
    return err;
  if (!graph_)
    return runtimeError("the driver returned a null graph extension table");

  info_.profilingExtension =
      chooseExtension(info_.extensions, ZE_PROFILING_DATA_EXT_NAME,
                      ZE_PROFILING_DATA_EXT_VERSION_CURRENT);
  if (info_.profilingExtension.version != 0) {
    info_.profilingTableVersion =
        std::min<uint32_t>(info_.profilingExtension.version,
                           ZE_PROFILING_DATA_EXT_VERSION_CURRENT);
    if (auto err =
            getTable(info_.profilingExtension, info_.profilingTableVersion,
                     reinterpret_cast<void **>(&profiling_)))
      return err;
  }

  // Record which entries the driver filled in. An entry newer than the table
  // version asked for is not read at all: the driver's table may end before
  // it.
  {
    struct Entry {
      const char *name;
      uint32_t minor;
      bool present;
    };
    const Entry graphEntries[] = {
        {"pfnCreate", 0, graph_->pfnCreate != nullptr},
        {"pfnDestroy", 0, graph_->pfnDestroy != nullptr},
        {"pfnGetProperties", 0, graph_->pfnGetProperties != nullptr},
        {"pfnGetArgumentProperties", 0,
         graph_->pfnGetArgumentProperties != nullptr},
        {"pfnSetArgumentValue", 0, graph_->pfnSetArgumentValue != nullptr},
        {"pfnAppendGraphInitialize", 0,
         graph_->pfnAppendGraphInitialize != nullptr},
        {"pfnAppendGraphExecute", 0, graph_->pfnAppendGraphExecute != nullptr},
        {"pfnGetNativeBinary", 0, graph_->pfnGetNativeBinary != nullptr},
        {"pfnDeviceGetGraphProperties", 0,
         graph_->pfnDeviceGetGraphProperties != nullptr},
        {"pfnGraphGetArgumentMetadata", 1,
         graph_->pfnGraphGetArgumentMetadata != nullptr},
        {"pfnGetArgumentProperties2", 1,
         graph_->pfnGetArgumentProperties2 != nullptr},
        {"pfnGetArgumentProperties3", 2,
         graph_->pfnGetArgumentProperties3 != nullptr},
        {"pfnQueryNetworkCreate", 3, graph_->pfnQueryNetworkCreate != nullptr},
        {"pfnQueryNetworkDestroy", 3,
         graph_->pfnQueryNetworkDestroy != nullptr},
        {"pfnQueryNetworkGetSupportedLayers", 3,
         graph_->pfnQueryNetworkGetSupportedLayers != nullptr},
        {"pfnBuildLogGetString", 4, graph_->pfnBuildLogGetString != nullptr},
        {"pfnCreate2", 5, graph_->pfnCreate2 != nullptr},
        {"pfnQueryNetworkCreate2", 5,
         graph_->pfnQueryNetworkCreate2 != nullptr},
        {"pfnQueryContextMemory", 5, graph_->pfnQueryContextMemory != nullptr},
        {"pfnDeviceGetGraphProperties2", 6,
         graph_->pfnDeviceGetGraphProperties2 != nullptr},
        {"pfnGetNativeBinary2", 7, graph_->pfnGetNativeBinary2 != nullptr},
        {"pfnGetProperties2", 8, graph_->pfnGetProperties2 != nullptr},
        {"pfnGraphInitialize", 8, graph_->pfnGraphInitialize != nullptr},
        {"pfnCompilerGetSupportedOptions", 11,
         graph_->pfnCompilerGetSupportedOptions != nullptr},
        {"pfnCompilerIsOptionSupported", 11,
         graph_->pfnCompilerIsOptionSupported != nullptr},
        {"pfnCreate3", 12, graph_->pfnCreate3 != nullptr},
        {"pfnGetProperties3", 12, graph_->pfnGetProperties3 != nullptr},
        {"pfnBuildLogGetString2", 12, graph_->pfnBuildLogGetString2 != nullptr},
        {"pfnBuildLogDestroy", 12, graph_->pfnBuildLogDestroy != nullptr},
        {"pfnSetArgumentValue2", 15, graph_->pfnSetArgumentValue2 != nullptr},
        {"pfnEvict", 16, graph_->pfnEvict != nullptr},
        {"pfnGetArgumentProperties4", 20,
         graph_->pfnGetArgumentProperties4 != nullptr},
        {"pfnGetArgumentNames", 20, graph_->pfnGetArgumentNames != nullptr},
    };
    for (const Entry &e : graphEntries)
      if (ZE_MINOR_VERSION(info_.graphTableVersion) >= e.minor)
        info_.graphFunctions.emplace_back(e.name, e.present);
  }
  if (profiling_) {
    info_.profilingFunctions.emplace_back("pfnProfilingPoolCreate",
                                          profiling_->pfnProfilingPoolCreate !=
                                              nullptr);
    info_.profilingFunctions.emplace_back("pfnProfilingPoolDestroy",
                                          profiling_->pfnProfilingPoolDestroy !=
                                              nullptr);
    info_.profilingFunctions.emplace_back("pfnProfilingQueryCreate",
                                          profiling_->pfnProfilingQueryCreate !=
                                              nullptr);
    info_.profilingFunctions.emplace_back(
        "pfnProfilingQueryDestroy",
        profiling_->pfnProfilingQueryDestroy != nullptr);
    info_.profilingFunctions.emplace_back(
        "pfnProfilingQueryGetData",
        profiling_->pfnProfilingQueryGetData != nullptr);
    info_.profilingFunctions.emplace_back(
        "pfnDeviceGetProfilingDataProperties",
        profiling_->pfnDeviceGetProfilingDataProperties != nullptr);
    info_.profilingFunctions.emplace_back(
        "pfnProfilingLogGetString",
        profiling_->pfnProfilingLogGetString != nullptr);
  }

  // The device: the first of type VPU.
  uint32_t deviceCount = 0;
  if (auto err = zeCheck("zeDeviceGet",
                         api.zeDeviceGet(driver_, &deviceCount, nullptr)))
    return err;
  std::vector<ze_device_handle_t> devices(deviceCount);
  if (auto err = zeCheck("zeDeviceGet", api.zeDeviceGet(driver_, &deviceCount,
                                                        devices.data())))
    return err;
  ze_device_properties_t devProps = {};
  for (ze_device_handle_t candidate : devices) {
    ze_device_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    if (auto err = zeCheck("zeDeviceGetProperties",
                           api.zeDeviceGetProperties(candidate, &props)))
      return err;
    if (props.type == ZE_DEVICE_TYPE_VPU) {
      device_ = candidate;
      devProps = props;
      break;
    }
  }
  if (!device_)
    return runtimeError("the NPU driver has no device of type "
                        "ZE_DEVICE_TYPE_VPU");
  info_.deviceName = fixedString(devProps.name);
  info_.vendorId = devProps.vendorId;
  info_.deviceId = devProps.deviceId;
  info_.subdeviceId = devProps.subdeviceId;
  info_.coreClockRate = devProps.coreClockRate;
  info_.numSlices = devProps.numSlices;
  info_.deviceFlags = devProps.flags;
  info_.maxMemAllocSize = devProps.maxMemAllocSize;
  info_.deviceUuid = hexBytes(devProps.uuid.id, ZE_MAX_DEVICE_UUID_SIZE);
  // With the 1.2 structure type the field is in ticks per second.
  info_.timerFrequencyHz = devProps.timerResolution;
  info_.timestampValidBits = devProps.timestampValidBits;
  info_.kernelTimestampValidBits = devProps.kernelTimestampValidBits;
  {
    ze_device_properties_t legacy = {};
    legacy.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    if (auto err = zeCheck("zeDeviceGetProperties",
                           api.zeDeviceGetProperties(device_, &legacy)))
      return err;
    info_.timerResolutionNs = legacy.timerResolution;
  }
  info_.architecture = architectureFor(info_.deviceId);
  info_.architectureSource =
      "PCI device id table of the OpenVINO 2026.5.1 NPU plugin";

  // Device graph properties: compiler, formats, ELF and runtime versions.
  if (info_.graphTableVersion >= ZE_GRAPH_EXT_VERSION_1_6 &&
      graph_->pfnDeviceGetGraphProperties2) {
    ze_device_graph_properties_2_t gp = {};
    gp.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES_2;
    if (auto err = zeCheck("pfnDeviceGetGraphProperties2",
                           graph_->pfnDeviceGetGraphProperties2(device_, &gp)))
      return err;
    info_.haveGraphProperties2 = true;
    info_.compilerVersionMajor = gp.compilerVersion.major;
    info_.compilerVersionMinor = gp.compilerVersion.minor;
    info_.graphFormatsSupported = gp.graphFormatsSupported;
    info_.maxOVOpsetVersionSupported = gp.maxOVOpsetVersionSupported;
    info_.elfVersion = std::to_string(gp.elfVersion.major) + "." +
                       std::to_string(gp.elfVersion.minor) + "." +
                       std::to_string(gp.elfVersion.patch);
    info_.runtimeVersion = std::to_string(gp.runtimeVersion.major) + "." +
                           std::to_string(gp.runtimeVersion.minor) + "." +
                           std::to_string(gp.runtimeVersion.patch);
  } else {
    ze_device_graph_properties_t gp = {};
    gp.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES;
    if (auto err = zeCheck("pfnDeviceGetGraphProperties",
                           graph_->pfnDeviceGetGraphProperties(device_, &gp)))
      return err;
    info_.compilerVersionMajor = gp.compilerVersion.major;
    info_.compilerVersionMinor = gp.compilerVersion.minor;
    info_.graphFormatsSupported = gp.graphFormatsSupported;
    info_.maxOVOpsetVersionSupported = gp.maxOVOpsetVersionSupported;
  }
  // graphFormatsSupported is recorded, not checked. On driver 32.0.100.4841
  // it is 2 (ZE_GRAPH_FORMAT_NGRAPH_LITE, the IR the driver's compiler
  // takes), yet NATIVE blobs load: the field describes the compiler's input,
  // and ze_graph_format_t is an enumeration, not a set of flags.
  if (profiling_ && profiling_->pfnDeviceGetProfilingDataProperties) {
    ze_device_profiling_data_properties_t pp = {};
    pp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROFILING_DATA_PROPERTIES;
    if (profiling_->pfnDeviceGetProfilingDataProperties(device_, &pp) ==
        ZE_RESULT_SUCCESS)
      info_.profilingDataVersion = pp.extensionVersion;
  }

  // A compute queue.
  uint32_t groupCount = 0;
  if (auto err = zeCheck("zeDeviceGetCommandQueueGroupProperties",
                         api.zeDeviceGetCommandQueueGroupProperties(
                             device_, &groupCount, nullptr)))
    return err;
  std::vector<ze_command_queue_group_properties_t> groups(groupCount);
  for (auto &g : groups)
    g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  if (auto err = zeCheck("zeDeviceGetCommandQueueGroupProperties",
                         api.zeDeviceGetCommandQueueGroupProperties(
                             device_, &groupCount, groups.data())))
    return err;
  bool foundGroup = false;
  for (uint32_t i = 0; i < groupCount && i < groups.size(); ++i) {
    if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
      info_.queueOrdinal = i;
      foundGroup = true;
      break;
    }
  }
  if (!foundGroup)
    return runtimeError("the NPU device has no compute command queue group");

  ze_context_desc_t ctxDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
  if (auto err = zeCheck("zeContextCreate",
                         api.zeContextCreate(driver_, &ctxDesc, &context_)))
    return err;
  ze_command_queue_desc_t queueDesc = {};
  queueDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  queueDesc.ordinal = info_.queueOrdinal;
  queueDesc.index = 0;
  queueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
  queueDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  if (auto err = zeCheck(
          "zeCommandQueueCreate",
          api.zeCommandQueueCreate(context_, device_, &queueDesc, &queue_)))
    return err;
  return llvm::Error::success();
}

//===----------------------------------------------------------------------===//
// Graph
//===----------------------------------------------------------------------===//

Graph::~Graph() {
  const ZeApi &api = session_.ze();
  if (list_)
    (void)api.zeCommandListDestroy(list_);
  if (profilingQuery_ && session_.profilingTable())
    (void)session_.profilingTable()->pfnProfilingQueryDestroy(profilingQuery_);
  if (profilingPool_ && session_.profilingTable())
    (void)session_.profilingTable()->pfnProfilingPoolDestroy(profilingPool_);
  if (fence_)
    (void)api.zeFenceDestroy(fence_);
  if (event_)
    (void)api.zeEventDestroy(event_);
  if (eventPool_)
    (void)api.zeEventPoolDestroy(eventPool_);
  if (graph_)
    (void)session_.graphTable().pfnDestroy(graph_);
  for (void *buffer : buffers_)
    if (buffer)
      (void)api.zeMemFree(session_.context(), buffer);
  if (timestamps_)
    (void)api.zeMemFree(session_.context(), timestamps_);
}

llvm::Error Graph::graphCall(llvm::StringRef call, ze_result_t result) {
  if (result == ZE_RESULT_SUCCESS)
    return llvm::Error::success();
  std::string message;
  llvm::raw_string_ostream os(message);
  os << llvm::toString(zeError(call, result));
  // The driver keeps a log of why a graph call failed; it is the only place
  // a refused blob explains itself.
  const auto &table = session_.graphTable();
  if (session_.graphTableVersion() >= ZE_GRAPH_EXT_VERSION_1_4 &&
      table.pfnBuildLogGetString) {
    uint32_t size = 0;
    if (table.pfnBuildLogGetString(graph_, &size, nullptr) ==
            ZE_RESULT_SUCCESS &&
        size > 1) {
      std::string log(size, '\0');
      if (table.pfnBuildLogGetString(graph_, &size, log.data()) ==
          ZE_RESULT_SUCCESS) {
        log.resize(std::strlen(log.c_str()));
        if (!log.empty())
          os << "; driver log: " << log;
      }
    }
  }
  return runtimeError(message);
}

llvm::Expected<std::unique_ptr<Graph>>
Graph::load(Session &session, llvm::ArrayRef<uint8_t> blob,
            const GraphOptions &options) {
  std::unique_ptr<Graph> graph(new Graph(session));
  graph->options_ = options;
  if (auto err = graph->create(blob))
    return std::move(err);
  if (auto err = graph->readArguments())
    return std::move(err);
  if (auto err = graph->allocate())
    return std::move(err);
  if (auto err = graph->initialize())
    return std::move(err);
  if (auto err = graph->buildCommandList())
    return std::move(err);
  return graph;
}

llvm::Error Graph::create(llvm::ArrayRef<uint8_t> blob) {
  const auto &table = session_.graphTable();
  uint32_t version = session_.graphTableVersion();
  // The driver copies the blob unless told it is persistent; a copy is kept
  // here anyway, so nothing depends on which it does.
  blob_.assign(blob.begin(), blob.end());
  WatchdogScope guard(session_.watchdog(), "graph creation (pfnCreate)",
                      options_.setupTimeout);
  if (version >= ZE_GRAPH_EXT_VERSION_1_5 && table.pfnCreate2) {
    ze_graph_desc_2_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_GRAPH_DESC_2;
    desc.format = ZE_GRAPH_FORMAT_NATIVE;
    desc.inputSize = blob_.size();
    desc.pInput = blob_.data();
    desc.pBuildFlags = nullptr;
    desc.flags = ZE_GRAPH_FLAG_NONE;
    return graphCall("pfnCreate2",
                     table.pfnCreate2(session_.context(), session_.device(),
                                      &desc, &graph_));
  }
  ze_graph_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_GRAPH_DESC;
  desc.format = ZE_GRAPH_FORMAT_NATIVE;
  desc.inputSize = blob_.size();
  desc.pInput = blob_.data();
  return graphCall(
      "pfnCreate",
      table.pfnCreate(session_.context(), session_.device(), &desc, &graph_));
}

llvm::Error Graph::readArguments() {
  const auto &table = session_.graphTable();
  uint32_t version = session_.graphTableVersion();
  if (version >= ZE_GRAPH_EXT_VERSION_1_12 && table.pfnGetProperties3) {
    ze_graph_properties_3_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3;
    if (auto err = graphCall("pfnGetProperties3",
                             table.pfnGetProperties3(graph_, &props)))
      return err;
    info_.numArgs = props.numGraphArgs;
    info_.initStageRequired = props.initStageRequired;
    info_.propertyFlags = props.flags;
  } else if (version >= ZE_GRAPH_EXT_VERSION_1_8 && table.pfnGetProperties2) {
    ze_graph_properties_2_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2;
    if (auto err = graphCall("pfnGetProperties2",
                             table.pfnGetProperties2(graph_, &props)))
      return err;
    info_.numArgs = props.numGraphArgs;
    info_.initStageRequired = props.initStageRequired;
  } else {
    ze_graph_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES;
    if (auto err = graphCall("pfnGetProperties",
                             table.pfnGetProperties(graph_, &props)))
      return err;
    info_.numArgs = props.numGraphArgs;
  }

  for (uint32_t i = 0; i < info_.numArgs; ++i) {
    ArgDesc arg;
    arg.index = i;
    ze_graph_argument_type_t type;
    if (version >= ZE_GRAPH_EXT_VERSION_1_2 &&
        table.pfnGetArgumentProperties3) {
      ze_graph_argument_properties_3_t p = {};
      p.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
      if (auto err = graphCall("pfnGetArgumentProperties3",
                               table.pfnGetArgumentProperties3(graph_, i, &p)))
        return err;
      if (p.dims_count > ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE)
        return runtimeError("argument " + llvm::Twine(i) + " reports " +
                            llvm::Twine(p.dims_count) +
                            " dimensions, more than the structure holds");
      type = p.type;
      arg.name = fixedString(p.name);
      arg.debugFriendlyName = fixedString(p.debug_friendly_name);
      uint32_t names = std::min<uint32_t>(p.associated_tensor_names_count,
                                          ZE_MAX_GRAPH_TENSOR_NAMES_SIZE);
      for (uint32_t n = 0; n < names; ++n)
        arg.tensorNames.push_back(fixedString(p.associated_tensor_names[n]));
      arg.dims.assign(p.dims, p.dims + p.dims_count);
      arg.precision = p.devicePrecision;
      arg.layout = p.deviceLayout;
      arg.networkPrecision = p.networkPrecision;
      arg.networkLayout = p.networkLayout;
    } else {
      ze_graph_argument_properties_t p = {};
      p.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES;
      if (auto err = graphCall("pfnGetArgumentProperties",
                               table.pfnGetArgumentProperties(graph_, i, &p)))
        return err;
      type = p.type;
      arg.name = fixedString(p.name);
      // Without dims_count the extents end at the first zero, the
      // convention of the version 1.0 structure.
      for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE; ++d) {
        if (p.dims[d] == 0)
          break;
        arg.dims.push_back(p.dims[d]);
      }
      arg.precision = p.devicePrecision;
      arg.layout = p.deviceLayout;
      arg.networkPrecision = p.networkPrecision;
      arg.networkLayout = p.networkLayout;
    }
    if (type == ZE_GRAPH_ARGUMENT_TYPE_INPUT)
      arg.kind = ArgKind::Input;
    else if (type == ZE_GRAPH_ARGUMENT_TYPE_OUTPUT)
      arg.kind = ArgKind::Output;
    else
      return runtimeError("argument " + llvm::Twine(i) +
                          " has an unknown argument type " +
                          llvm::Twine(static_cast<int>(type)));

    // The IR shape, from the metadata query that OpenVINO trusts only from
    // graph extension 1.6 on (a driver defect before it, E#117498 in its
    // source). A failure here is recorded as an absent shape, not an error:
    // the buffer is sized from the properties above either way.
    if (version >= ZE_GRAPH_EXT_VERSION_1_6 &&
        table.pfnGraphGetArgumentMetadata) {
      auto meta = std::make_unique<ze_graph_argument_metadata_t>();
      std::memset(meta.get(), 0, sizeof(*meta));
      meta->stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
      if (table.pfnGraphGetArgumentMetadata(graph_, i, meta.get()) ==
              ZE_RESULT_SUCCESS &&
          meta->shape_size <= ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8)
        arg.irShape =
            std::vector<uint64_t>(meta->shape, meta->shape + meta->shape_size);
    }
    args_.push_back(std::move(arg));
  }
  return llvm::Error::success();
}

llvm::Error Graph::allocate() {
  const ZeApi &api = session_.ze();
  const auto &table = session_.graphTable();
  ze_host_mem_alloc_desc_t hostDesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
                                       nullptr, 0};
  for (const ArgDesc &arg : args_) {
    auto size = argByteSize(arg);
    if (!size)
      return size.takeError();
    void *ptr = nullptr;
    // Page aligned, as OpenVINO allocates its I/O buffers.
    uint64_t allocSize = std::max<uint64_t>(*size, 1);
    if (auto err = zeCheck("zeMemAllocHost",
                           api.zeMemAllocHost(session_.context(), &hostDesc,
                                              allocSize, 4096, &ptr)))
      return err;
    std::memset(ptr, 0, allocSize);
    buffers_.push_back(ptr);
    bufferSizes_.push_back(*size);
    if (auto err = graphCall("pfnSetArgumentValue",
                             table.pfnSetArgumentValue(graph_, arg.index, ptr)))
      return err;
  }
  // Two timestamps, each on its own 64 byte line, the NPU's cache line.
  if (auto err = zeCheck("zeMemAllocHost",
                         api.zeMemAllocHost(session_.context(), &hostDesc, 128,
                                            64, &timestamps_)))
    return err;
  std::memset(timestamps_, 0, 128);

  ze_event_pool_desc_t poolDesc = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                   ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1};
  ze_device_handle_t device = session_.device();
  if (auto err = zeCheck("zeEventPoolCreate",
                         api.zeEventPoolCreate(session_.context(), &poolDesc, 1,
                                               &device, &eventPool_)))
    return err;
  // Scope flags 0, as OpenVINO creates its events: driver 32.0.100.4841
  // refuses ZE_EVENT_SCOPE_FLAG_HOST with ZE_RESULT_ERROR_INVALID_ENUMERATION.
  // The pool is host visible, which is what lets the host wait on it.
  ze_event_desc_t eventDesc = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, 0, 0};
  if (auto err = zeCheck("zeEventCreate",
                         api.zeEventCreate(eventPool_, &eventDesc, &event_)))
    return err;
  ze_fence_desc_t fenceDesc = {ZE_STRUCTURE_TYPE_FENCE_DESC, nullptr, 0};
  if (auto err =
          zeCheck("zeFenceCreate",
                  api.zeFenceCreate(session_.queue(), &fenceDesc, &fence_)))
    return err;

  // A blob compiled with profiling must be executed with a query attached
  // (ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED); otherwise the query is
  // attached only when a profile is asked for.
  bool compiledWithProfiling =
      info_.propertyFlags &&
      (*info_.propertyFlags & ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED);
  if (options_.profile || compiledWithProfiling) {
    const auto *prof = session_.profilingTable();
    if (!prof)
      return runtimeError("a profile was asked for, or the blob requires one, "
                          "but the driver offers no " ZE_PROFILING_DATA_EXT_NAME
                          " extension");
    if (auto err =
            graphCall("pfnProfilingPoolCreate",
                      prof->pfnProfilingPoolCreate(graph_, 1, &profilingPool_)))
      return err;
    if (auto err = graphCall(
            "pfnProfilingQueryCreate",
            prof->pfnProfilingQueryCreate(profilingPool_, 0, &profilingQuery_)))
      return err;
    info_.profilingQueryAttached = true;
  }
  return llvm::Error::success();
}

llvm::Error Graph::waitFence(llvm::StringRef what) {
  const ZeApi &api = session_.ze();
  uint64_t timeoutNs =
      static_cast<uint64_t>(options_.waitTimeout.count()) * 1000000ull;
  ze_result_t r = api.zeFenceHostSynchronize(fence_, timeoutNs);
  if (r == ZE_RESULT_NOT_READY)
    return llvm::make_error<DeviceTimeoutError>(
        ("zeFenceHostSynchronize (" + what + ")").str(),
        options_.waitTimeout.count());
  if (auto err = zeCheck("zeFenceHostSynchronize", r))
    return err;
  return zeCheck("zeFenceReset", api.zeFenceReset(fence_));
}

llvm::Error Graph::initialize() {
  const ZeApi &api = session_.ze();
  const auto &table = session_.graphTable();
  uint32_t version = session_.graphTableVersion();
  // Before 1.8 the driver says nothing and initialisation is always through
  // a command list; from 1.8 the graph's properties say which is needed.
  uint32_t stage = ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE;
  if (version >= ZE_GRAPH_EXT_VERSION_1_8 && info_.initStageRequired)
    stage = *info_.initStageRequired;
  std::vector<std::string> paths;
  WatchdogScope guard(session_.watchdog(), "graph initialisation",
                      options_.setupTimeout);
  if ((stage & ZE_GRAPH_STAGE_INITIALIZE) && table.pfnGraphInitialize) {
    if (auto err =
            graphCall("pfnGraphInitialize", table.pfnGraphInitialize(graph_)))
      return err;
    paths.push_back("pfnGraphInitialize");
  }
  if (stage & ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE) {
    ze_command_list_desc_t desc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                   session_.info().queueOrdinal, 0};
    ze_command_list_handle_t list = nullptr;
    if (auto err =
            zeCheck("zeCommandListCreate",
                    api.zeCommandListCreate(session_.context(),
                                            session_.device(), &desc, &list)))
      return err;
    llvm::Error err = graphCall(
        "pfnAppendGraphInitialize",
        table.pfnAppendGraphInitialize(list, graph_, nullptr, 0, nullptr));
    if (!err)
      err = zeCheck("zeCommandListClose", api.zeCommandListClose(list));
    if (!err)
      err = zeCheck("zeCommandQueueExecuteCommandLists",
                    api.zeCommandQueueExecuteCommandLists(session_.queue(), 1,
                                                          &list, fence_));
    if (!err)
      err = waitFence("graph initialisation");
    if (err) {
      // After a timeout the list may still be in use: leak it rather than
      // destroy what the device might be reading.
      if (!err.isA<DeviceTimeoutError>())
        (void)api.zeCommandListDestroy(list);
      return err;
    }
    (void)api.zeCommandListDestroy(list);
    paths.push_back("pfnAppendGraphInitialize");
  }
  info_.initPath = llvm::join(paths, "+");
  return llvm::Error::success();
}

llvm::Error Graph::buildCommandList() {
  const ZeApi &api = session_.ze();
  const auto &table = session_.graphTable();
  ze_command_list_desc_t desc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                 session_.info().queueOrdinal, 0};
  if (auto err =
          zeCheck("zeCommandListCreate",
                  api.zeCommandListCreate(session_.context(), session_.device(),
                                          &desc, &list_)))
    return err;
  auto *ts = static_cast<uint64_t *>(timestamps_);
  if (auto err = zeCheck("zeCommandListAppendWriteGlobalTimestamp",
                         api.zeCommandListAppendWriteGlobalTimestamp(
                             list_, &ts[0], nullptr, 0, nullptr)))
    return err;
  if (auto err =
          graphCall("pfnAppendGraphExecute",
                    table.pfnAppendGraphExecute(list_, graph_, profilingQuery_,
                                                nullptr, 0, nullptr)))
    return err;
  if (auto err = zeCheck("zeCommandListAppendWriteGlobalTimestamp",
                         api.zeCommandListAppendWriteGlobalTimestamp(
                             list_, &ts[8], nullptr, 0, nullptr)))
    return err;
  if (auto err = zeCheck("zeCommandListAppendSignalEvent",
                         api.zeCommandListAppendSignalEvent(list_, event_)))
    return err;
  return zeCheck("zeCommandListClose", api.zeCommandListClose(list_));
}

llvm::Error Graph::renewProfilingQuery() {
  const auto *prof = session_.profilingTable();
  if (!profilingQuery_ || !prof)
    return runtimeError("no profiling query is attached to this graph");
  if (auto err = zeCheck("zeCommandListDestroy",
                         session_.ze().zeCommandListDestroy(list_)))
    return err;
  list_ = nullptr;
  if (auto err = graphCall("pfnProfilingQueryDestroy",
                           prof->pfnProfilingQueryDestroy(profilingQuery_)))
    return err;
  profilingQuery_ = nullptr;
  if (auto err = graphCall(
          "pfnProfilingQueryCreate",
          prof->pfnProfilingQueryCreate(profilingPool_, 0, &profilingQuery_)))
    return err;
  return buildCommandList();
}

llvm::MutableArrayRef<uint8_t> Graph::buffer(size_t position) {
  return {static_cast<uint8_t *>(buffers_[position]),
          static_cast<size_t>(bufferSizes_[position])};
}

llvm::Expected<IterationTiming> Graph::execute() {
  const ZeApi &api = session_.ze();
  auto *ts = static_cast<volatile uint64_t *>(timestamps_);
  ts[0] = 0;
  ts[8] = 0;
  if (auto err = zeCheck("zeEventHostReset", api.zeEventHostReset(event_)))
    return std::move(err);
  uint64_t timeoutNs =
      static_cast<uint64_t>(options_.waitTimeout.count()) * 1000000ull;

  auto start = steady_clock::now();
  if (auto err = zeCheck("zeCommandQueueExecuteCommandLists",
                         api.zeCommandQueueExecuteCommandLists(
                             session_.queue(), 1, &list_, fence_)))
    return std::move(err);
  ze_result_t r = api.zeEventHostSynchronize(event_, timeoutNs);
  if (r == ZE_RESULT_NOT_READY)
    return llvm::make_error<DeviceTimeoutError>(
        "zeEventHostSynchronize (graph execution)",
        options_.waitTimeout.count());
  if (auto err = zeCheck("zeEventHostSynchronize", r))
    return std::move(err);
  r = api.zeFenceHostSynchronize(fence_, timeoutNs);
  auto stop = steady_clock::now();
  if (r == ZE_RESULT_NOT_READY)
    return llvm::make_error<DeviceTimeoutError>(
        "zeFenceHostSynchronize (graph execution)",
        options_.waitTimeout.count());
  if (auto err = zeCheck("zeFenceHostSynchronize", r))
    return std::move(err);
  if (auto err = zeCheck("zeFenceReset", api.zeFenceReset(fence_)))
    return std::move(err);

  IterationTiming timing;
  timing.hostNs =
      static_cast<double>(duration_cast<nanoseconds>(stop - start).count());
  uint64_t t0 = ts[0], t1 = ts[8];
  const SessionInfo &info = session_.info();
  uint32_t bits = info.timestampValidBits;
  uint64_t mask = (bits == 0 || bits >= 64) ? ~0ull : ((1ull << bits) - 1);
  if (t0 == 0 && t1 == 0) {
    deviceTimeNote_ = "the device wrote neither global timestamp";
  } else if (info.timerFrequencyHz == 0) {
    deviceTimeNote_ = "the device reports a timer frequency of 0";
  } else {
    // Masked subtraction is correct across one wrap of a counter narrower
    // than 64 bits.
    uint64_t ticks = (t1 - t0) & mask;
    timing.deviceTicks = ticks;
    timing.deviceNs = static_cast<double>(ticks) * 1e9 /
                      static_cast<double>(info.timerFrequencyHz);
  }
  return timing;
}

llvm::Expected<std::vector<LayerProfile>> Graph::layerProfile() {
  const auto *prof = session_.profilingTable();
  if (!profilingQuery_ || !prof)
    return runtimeError("no profiling query is attached to this graph");
  uint32_t size = 0;
  if (auto err = graphCall(
          "pfnProfilingQueryGetData",
          prof->pfnProfilingQueryGetData(
              profilingQuery_, ZE_GRAPH_PROFILING_LAYER_LEVEL, &size, nullptr)))
    return std::move(err);
  if (size % sizeof(ze_profiling_layer_info) != 0)
    return runtimeError("the layer profile is " + llvm::Twine(size) +
                        " bytes, not a whole number of " +
                        llvm::Twine(sizeof(ze_profiling_layer_info)) +
                        " byte records");
  std::vector<ze_profiling_layer_info> raw(size /
                                           sizeof(ze_profiling_layer_info));
  if (size > 0) {
    if (auto err =
            graphCall("pfnProfilingQueryGetData",
                      prof->pfnProfilingQueryGetData(
                          profilingQuery_, ZE_GRAPH_PROFILING_LAYER_LEVEL,
                          &size, reinterpret_cast<uint8_t *>(raw.data()))))
      return std::move(err);
  }
  std::vector<LayerProfile> layers;
  for (const ze_profiling_layer_info &l : raw) {
    LayerProfile p;
    p.name = fixedString(l.name);
    p.layerType = fixedString(l.layer_type);
    switch (l.status) {
    case ZE_LAYER_STATUS_NOT_RUN:
      p.status = "NOT_RUN";
      break;
    case ZE_LAYER_STATUS_OPTIMIZED_OUT:
      p.status = "OPTIMIZED_OUT";
      break;
    case ZE_LAYER_STATUS_EXECUTED:
      p.status = "EXECUTED";
      break;
    default:
      p.status = std::to_string(static_cast<int>(l.status));
    }
    p.statusRaw = static_cast<int>(l.status);
    p.execType = l.sw_ns > 0 ? "Shave" : (l.dpu_ns > 0 ? "DPU" : "DMA");
    p.startNs = l.start_time_ns;
    p.durationNs = l.duration_ns;
    p.dpuNs = l.dpu_ns;
    p.swNs = l.sw_ns;
    p.dmaNs = l.dma_ns;
    layers.push_back(std::move(p));
  }
  return layers;
}

std::string powerSource() {
#ifdef _WIN32
  SYSTEM_POWER_STATUS status = {};
  if (!GetSystemPowerStatus(&status))
    return "unknown";
  if (status.ACLineStatus == 1)
    return "ac";
  if (status.ACLineStatus == 0)
    return "battery";
  return "unknown";
#else
  return "unknown";
#endif
}

} // namespace npu::rt
