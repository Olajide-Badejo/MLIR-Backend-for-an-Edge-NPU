//===- npu-run.cpp - Run an NPU blob through Level Zero -------------------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Loads a compiled NPU blob, binds inputs from .npy or raw files, runs it a
// number of times, writes the outputs, and reports host latency and device
// time as distributions plus an optional per layer profile, all in JSON with
// a manifest. docs/RUNTIME.md describes the command line and the schema.
//
// Exit status: 0 success; 1 a failure (a Level Zero call, a bad input, a
// write); 2 the environment cannot run it (no loader, no NPU driver or
// device); 3 a device wait timed out; 4 the watchdog fired. After 3 and 4
// the process exits without destroying Level Zero objects.
//
//===----------------------------------------------------------------------===//

#include "NPU/GitVersion.h"
#include "NPU/Runtime/Argument.h"
#include "NPU/Runtime/Npy.h"
#include "NPU/Runtime/Profile.h"
#include "NPU/Runtime/Runtime.h"
#include "NPU/Runtime/Stats.h"
#include "NPU/Runtime/Watchdog.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <optional>
#include <thread>

using namespace npu::rt;
namespace cl = llvm::cl;
namespace json = llvm::json;

namespace {

constexpr const char *kSchema = "npu-run/1";

cl::OptionCategory category("npu-run options");

cl::opt<std::string> blobPath(cl::Positional, cl::desc("<blob>"),
                              cl::cat(category));
cl::list<std::string>
    inputs("input",
           cl::desc("Bind an input: KEY=PATH, where KEY is an input index "
                    "or name and PATH is a .npy file or, for any other "
                    "extension, raw bytes"),
           cl::value_desc("KEY=PATH"), cl::cat(category));
cl::opt<bool> zeroInputs("zero-inputs",
                         cl::desc("Leave inputs that are not given zeroed "
                                  "instead of failing"),
                         cl::cat(category));
cl::list<std::string>
    outputs("output",
            cl::desc("Write an output: KEY=PATH, .npy or raw by extension"),
            cl::value_desc("KEY=PATH"), cl::cat(category));
cl::opt<std::string>
    outputDir("output-dir",
              cl::desc("Write every output into DIR, as .npy where NumPy "
                       "has the type and as raw .bin otherwise"),
              cl::value_desc("DIR"), cl::cat(category));
cl::opt<unsigned> warmup("warmup", cl::desc("Untimed runs first (default 1)"),
                         cl::init(1), cl::cat(category));
cl::opt<unsigned>
    warmupMs("warmup-ms",
             cl::desc("Keep warming up, after --warmup runs, until this many "
                      "milliseconds of back to back runs have passed "
                      "(default 0). The NPU's clock rises under sustained "
                      "load for a few hundred milliseconds (ADR 0041)"),
             cl::init(0), cl::cat(category));
cl::opt<unsigned> iterations("iterations", cl::desc("Timed runs (default 10)"),
                             cl::init(10), cl::cat(category));
cl::opt<unsigned>
    idleUs("idle-us",
           cl::desc("Idle time before each timed run, counted from the "
                    "return of the previous run (default 0: back to back)"),
           cl::init(0), cl::cat(category));
cl::opt<unsigned> timeoutMs("timeout-ms",
                            cl::desc("Timeout of each device wait (default "
                                     "10000)"),
                            cl::init(10000), cl::cat(category));
cl::opt<unsigned>
    setupTimeoutMs("setup-timeout-ms",
                   cl::desc("Watchdog deadline for driver initialisation, "
                            "graph creation and graph initialisation "
                            "(default 120000)"),
                   cl::init(120000), cl::cat(category));
cl::opt<bool> profile("profile",
                      cl::desc("Collect the per layer profile of every timed "
                               "run (the blob must be compiled with "
                               "PERF_COUNT)"),
                      cl::cat(category));
cl::opt<bool> hashOutputs("hash-outputs",
                          cl::desc("Record the SHA-256 of every output after "
                                   "every timed run"),
                          cl::cat(category));
cl::opt<std::string> jsonPath("json", cl::desc("Write the report as JSON"),
                              cl::value_desc("PATH"), cl::cat(category));
cl::opt<bool> infoOnly("info",
                       cl::desc("Print what the driver and device report, "
                                "and exit"),
                       cl::cat(category));
cl::opt<bool> quiet("quiet", cl::desc("Print errors only"), cl::cat(category));

enum ExitCode {
  kOk = 0,
  kFailure = 1,
  kEnvironment = 2,
  kDeviceTimeout = 3,
};

std::string sha256Hex(llvm::ArrayRef<uint8_t> bytes) {
  auto digest = llvm::SHA256::hash(bytes);
  return llvm::toHex(digest, /*LowerCase=*/true);
}

std::string utcNow() {
  std::time_t now = std::time(nullptr);
  std::tm tm = {};
#ifdef _WIN32
  gmtime_s(&tm, &now);
#else
  gmtime_r(&now, &tm);
#endif
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

std::string hex32(uint32_t v) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << llvm::format_hex(v, 6);
  return out;
}

json::Array shapeJson(llvm::ArrayRef<uint64_t> shape) {
  json::Array a;
  for (uint64_t d : shape)
    a.push_back(static_cast<int64_t>(d));
  return a;
}

json::Value summaryJson(const Summary &s, double scale) {
  return json::Object{
      {"n", static_cast<int64_t>(s.n)},
      {"min", s.min * scale},
      {"p5", s.p5 * scale},
      {"p25", s.p25 * scale},
      {"median", s.median * scale},
      {"p75", s.p75 * scale},
      {"p95", s.p95 * scale},
      {"max", s.max * scale},
      {"mean", s.mean * scale},
  };
}

json::Object sessionJson(const SessionInfo &info) {
  json::Object loaderComponents;
  for (const auto &[name, version] : info.loaderComponents)
    loaderComponents[name] = version;
  json::Array extensions;
  for (const ExtensionProperty &e : info.extensions)
    extensions.push_back(
        json::Object{{"name", e.name}, {"version", versionString(e.version)}});
  auto ext = [](const ExtensionProperty &e, uint32_t table) -> json::Value {
    if (e.version == 0)
      return nullptr;
    return json::Object{{"name", e.name},
                        {"version", versionString(e.version)},
                        {"table_version", versionString(table)}};
  };
  json::Object compiler{
      {"version", std::to_string(info.compilerVersionMajor) + "." +
                      std::to_string(info.compilerVersionMinor)},
      {"max_ov_opset_version",
       static_cast<int64_t>(info.maxOVOpsetVersionSupported)},
      {"graph_formats_supported",
       static_cast<int64_t>(info.graphFormatsSupported)},
  };
  if (info.haveGraphProperties2) {
    compiler["elf_version"] = info.elfVersion;
    compiler["runtime_version"] = info.runtimeVersion;
  }
  auto fnJson = [](const std::vector<std::pair<std::string, bool>> &fns) {
    json::Object o;
    for (const auto &[name, present] : fns)
      o[name] = present;
    return o;
  };
  return json::Object{
      {"graph_table_functions", fnJson(info.graphFunctions)},
      {"profiling_table_functions", fnJson(info.profilingFunctions)},
      {"loader", json::Object{{"path", info.loaderPath},
                              {"file_version", info.loaderFileVersion},
                              {"components", std::move(loaderComponents)}}},
      {"driver",
       json::Object{
           {"init", info.initPath},
           {"api_version", versionString(info.driverApiVersion)},
           {"driver_version_raw", static_cast<int64_t>(info.driverVersionRaw)},
           {"uuid", info.driverUuid},
           {"umd_path", info.umdPath},
           {"umd_file_version", info.umdFileVersion},
           {"extension_table_query", info.tableQuery},
       }},
      {"extensions", std::move(extensions)},
      {"graph_extension", ext(info.graphExtension, info.graphTableVersion)},
      {"profiling_extension",
       ext(info.profilingExtension, info.profilingTableVersion)},
      {"driver_npu_extension",
       ext(info.driverNpuExtension, info.driverNpuExtension.version)},
      {"profiling_data_version",
       info.profilingDataVersion
           ? json::Value(versionString(*info.profilingDataVersion))
           : json::Value(nullptr)},
      {"device",
       json::Object{
           {"name", info.deviceName},
           {"vendor_id", hex32(info.vendorId)},
           {"device_id", hex32(info.deviceId)},
           {"architecture", info.architecture},
           {"architecture_source", info.architectureSource},
           {"uuid", info.deviceUuid},
           {"core_clock_rate_raw", static_cast<int64_t>(info.coreClockRate)},
           {"num_slices", static_cast<int64_t>(info.numSlices)},
           {"max_mem_alloc_size", static_cast<int64_t>(info.maxMemAllocSize)},
           {"timer_resolution_ns",
            static_cast<int64_t>(info.timerResolutionNs)},
           {"timer_frequency_hz", static_cast<int64_t>(info.timerFrequencyHz)},
           {"timestamp_valid_bits",
            static_cast<int64_t>(info.timestampValidBits)},
           {"kernel_timestamp_valid_bits",
            static_cast<int64_t>(info.kernelTimestampValidBits)},
           {"queue_ordinal", static_cast<int64_t>(info.queueOrdinal)},
       }},
      {"compiler", std::move(compiler)},
  };
}

json::Object argJson(const ArgDesc &arg) {
  auto info = precisionInfo(arg.precision);
  auto netInfo = precisionInfo(arg.networkPrecision);
  json::Array names;
  for (const std::string &n : arg.tensorNames)
    names.push_back(n);
  json::Object o{
      {"index", static_cast<int64_t>(arg.index)},
      {"kind", argKindName(arg.kind)},
      {"name", arg.name},
      {"debug_friendly_name", arg.debugFriendlyName},
      {"tensor_names", std::move(names)},
      {"precision", info ? info->name.str() : std::string("<undefined>")},
      {"layout", layoutName(arg.layout)},
      {"network_precision",
       netInfo ? netInfo->name.str() : std::string("<undefined>")},
      {"network_layout", layoutName(arg.networkLayout)},
      {"dims", shapeJson(arg.dims)},
      {"ir_shape", arg.irShape ? json::Value(shapeJson(*arg.irShape))
                               : json::Value(nullptr)},
  };
  if (auto size = argByteSize(arg))
    o["bytes"] = static_cast<int64_t>(*size);
  else
    llvm::consumeError(size.takeError());
  return o;
}

bool splitKeyPath(llvm::StringRef spec, llvm::StringRef &key,
                  llvm::StringRef &path) {
  auto [k, p] = spec.split('=');
  if (k.empty() || p.empty())
    return false;
  key = k;
  path = p;
  return true;
}

llvm::Expected<std::vector<uint8_t>> readFile(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                            /*RequiresNullTerminator=*/false);
  if (!buffer)
    return llvm::createStringError(buffer.getError(),
                                   "cannot read '" + path.str() +
                                       "': " + buffer.getError().message());
  const auto *start =
      reinterpret_cast<const uint8_t *>((*buffer)->getBufferStart());
  return std::vector<uint8_t>(start, start + (*buffer)->getBufferSize());
}

llvm::Error writeRaw(llvm::StringRef path, llvm::ArrayRef<uint8_t> data) {
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec)
    return llvm::createStringError(ec, "cannot write '" + path.str() +
                                           "': " + ec.message());
  os.write(reinterpret_cast<const char *>(data.data()), data.size());
  os.close();
  if (os.has_error())
    return llvm::createStringError(os.error(),
                                   "write to '" + path.str() + "' failed");
  return llvm::Error::success();
}

llvm::Error writeOutput(const ArgDesc &arg, llvm::ArrayRef<uint8_t> data,
                        llvm::StringRef path) {
  if (llvm::sys::path::extension(path) == ".npy") {
    auto info = precisionInfo(arg.precision);
    if (!info || info->npyDescr.empty())
      return llvm::createStringError(
          llvm::inconvertibleErrorCode(),
          "output %u ('%s') has precision %s, which .npy cannot hold; write "
          "it as raw bytes",
          arg.index, arg.name.c_str(),
          info ? info->name.str().c_str() : "<undefined>");
    return writeNpy(path, info->npyDescr, arg.dims, data);
  }
  return writeRaw(path, data);
}

/// The JSON report, written however the run ends.
struct Report {
  json::Object root;
  int exitCode = kOk;

  void fail(int code, const std::string &message) {
    exitCode = code;
    root["result"] = "fail";
    root["error"] = message;
    llvm::errs() << "npu-run: error: " << message << "\n";
  }

  void write() {
    if (!root.get("result"))
      root["result"] = exitCode == kOk ? "pass" : "fail";
    if (jsonPath.empty())
      return;
    std::error_code ec;
    llvm::raw_fd_ostream os(jsonPath, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      llvm::errs() << "npu-run: error: cannot write '" << jsonPath
                   << "': " << ec.message() << "\n";
      if (exitCode == kOk)
        exitCode = kFailure;
      return;
    }
    os << llvm::formatv("{0:2}", json::Value(std::move(root))) << "\n";
  }
};

/// Handles an error from the device phase: a timeout ends the process at
/// once, after writing the report, without running destructors.
int deviceFailure(Report &report, llvm::Error err) {
  bool timeout = err.isA<DeviceTimeoutError>();
  std::string message = llvm::toString(std::move(err));
  if (timeout) {
    report.fail(kDeviceTimeout,
                message + ". Exiting without cleanup and without any recovery "
                          "attempt.");
    report.write();
    llvm::errs().flush();
    std::fflush(stdout);
    std::_Exit(kDeviceTimeout);
  }
  report.fail(kFailure, message);
  return kFailure;
}

int run(Report &report) {
  json::Object manifest{
      {"tool", "npu-run"},         {"tool_version", "3.0.0-dev"},
      {"git_sha", NPU_GIT_SHA},    {"git_dirty", NPU_GIT_DIRTY},
      {"timestamp_utc", utcNow()}, {"power_source", powerSource()},
  };

  std::vector<uint8_t> blob;
  if (!infoOnly) {
    if (blobPath.empty()) {
      report.fail(kFailure, "no blob given (or pass --info)");
      return kFailure;
    }
    auto bytes = readFile(blobPath);
    if (!bytes) {
      report.fail(kFailure, llvm::toString(bytes.takeError()));
      return kFailure;
    }
    blob = std::move(*bytes);
    manifest["blob"] = json::Object{
        {"file", llvm::sys::path::filename(blobPath).str()},
        {"bytes", static_cast<int64_t>(blob.size())},
        {"sha256", sha256Hex(blob)},
    };
  }
  if (iterations == 0 && !infoOnly) {
    report.fail(kFailure, "--iterations must be at least 1");
    return kFailure;
  }

  Watchdog watchdog;
  auto session = Session::open(watchdog);
  if (!session) {
    report.root["manifest"] = std::move(manifest);
    report.fail(kEnvironment, llvm::toString(session.takeError()));
    return kEnvironment;
  }
  manifest["session"] = sessionJson((*session)->info());
  report.root["manifest"] = std::move(manifest);
  if (infoOnly) {
    if (!quiet)
      llvm::outs() << llvm::formatv("{0:2}",
                                    json::Value(json::Object(
                                        *report.root.getObject("manifest"))))
                   << "\n";
    return kOk;
  }

  GraphOptions options;
  options.profile = profile;
  options.waitTimeout = std::chrono::milliseconds(timeoutMs);
  options.setupTimeout = std::chrono::milliseconds(setupTimeoutMs);
  auto graph = Graph::load(**session, blob, options);
  if (!graph)
    return deviceFailure(report, graph.takeError());
  Graph &g = **graph;

  json::Array argArray;
  for (const ArgDesc &arg : g.args())
    argArray.push_back(argJson(arg));
  const GraphInfo &gi = g.info();
  report.root["graph"] = json::Object{
      {"num_args", static_cast<int64_t>(gi.numArgs)},
      {"init_stage_required", gi.initStageRequired
                                  ? json::Value(int64_t(*gi.initStageRequired))
                                  : json::Value(nullptr)},
      {"property_flags", gi.propertyFlags
                             ? json::Value(int64_t(*gi.propertyFlags))
                             : json::Value(nullptr)},
      {"init_path", gi.initPath},
      {"profiling_query_attached", gi.profilingQueryAttached},
      {"arguments", std::move(argArray)},
  };
  report.root["config"] = json::Object{
      {"warmup", static_cast<int64_t>(warmup)},
      {"warmup_ms", static_cast<int64_t>(warmupMs)},
      {"iterations", static_cast<int64_t>(iterations)},
      {"idle_us", static_cast<int64_t>(idleUs)},
      {"timeout_ms", static_cast<int64_t>(timeoutMs)},
      {"profile", static_cast<bool>(profile)},
      {"hash_outputs", static_cast<bool>(hashOutputs)},
  };

  // Inputs.
  llvm::ArrayRef<ArgDesc> args = g.args();
  std::vector<bool> bound(args.size(), false);
  json::Array inputRecords;
  for (const std::string &spec : inputs) {
    llvm::StringRef key, path;
    if (!splitKeyPath(spec, key, path)) {
      report.fail(kFailure, "--input expects KEY=PATH, got '" + spec + "'");
      return kFailure;
    }
    auto arg = findArg(args, ArgKind::Input, key);
    if (!arg) {
      report.fail(kFailure, llvm::toString(arg.takeError()));
      return kFailure;
    }
    size_t position = *arg - args.data();
    llvm::MutableArrayRef<uint8_t> buffer = g.buffer(position);
    std::string format;
    std::vector<uint8_t> payload;
    if (llvm::sys::path::extension(path) == ".npy") {
      auto array = readNpy(path);
      if (!array) {
        report.fail(kFailure, llvm::toString(array.takeError()));
        return kFailure;
      }
      if (auto err = checkNpyMatches(**arg, *array)) {
        report.fail(kFailure, llvm::toString(std::move(err)));
        return kFailure;
      }
      payload = std::move(array->data);
      format = "npy";
    } else {
      auto bytes = readFile(path);
      if (!bytes) {
        report.fail(kFailure, llvm::toString(bytes.takeError()));
        return kFailure;
      }
      payload = std::move(*bytes);
      format = "raw";
    }
    if (payload.size() != buffer.size()) {
      report.fail(kFailure, "input " + std::to_string((*arg)->index) + " ('" +
                                (*arg)->name + "') needs " +
                                std::to_string(buffer.size()) +
                                " bytes; the file holds " +
                                std::to_string(payload.size()));
      return kFailure;
    }
    std::memcpy(buffer.data(), payload.data(), payload.size());
    bound[position] = true;
    inputRecords.push_back(json::Object{
        {"index", static_cast<int64_t>((*arg)->index)},
        {"name", (*arg)->name},
        {"format", format},
        {"file", llvm::sys::path::filename(path).str()},
        {"sha256", sha256Hex(payload)},
    });
  }
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i].kind != ArgKind::Input || bound[i])
      continue;
    if (!zeroInputs) {
      report.fail(kFailure, "input " + std::to_string(args[i].index) + " ('" +
                                args[i].name +
                                "') was not given; pass --input or "
                                "--zero-inputs");
      return kFailure;
    }
    inputRecords.push_back(json::Object{
        {"index", static_cast<int64_t>(args[i].index)},
        {"name", args[i].name},
        {"format", "zeros"},
        {"sha256", sha256Hex(g.buffer(i))},
    });
  }
  report.root["inputs"] = std::move(inputRecords);

  // Runs.
  using Clock = std::chrono::steady_clock;
  // At least --warmup runs, and back to back until --warmup-ms has passed.
  const Clock::time_point warmupStart = Clock::now();
  const auto warmupFor = std::chrono::milliseconds(warmupMs);
  uint64_t warmupRuns = 0;
  while (warmupRuns < warmup || Clock::now() - warmupStart < warmupFor) {
    auto t = g.execute();
    if (!t)
      return deviceFailure(report, t.takeError());
    ++warmupRuns;
  }
  const double warmupElapsedMs =
      std::chrono::duration<double, std::milli>(Clock::now() - warmupStart)
          .count();
  // The query attached at load has been there since the first warmup run;
  // after a long warmup it reads back no layers at all (D-0087). The first
  // timed run gets a fresh one, as every later run does.
  if (gi.profilingQueryAttached && profile)
    if (auto err = g.renewProfilingQuery())
      return deviceFailure(report, std::move(err));
  std::vector<double> hostNs, deviceNs, overheadNs, idleNs;
  bool deviceComplete = true;
  std::vector<std::vector<LayerProfile>> profiles;
  json::Array hashRuns;
  // The idle time of each timed run: from the return of the previous run (or
  // of the last warmup) to this run's submit. With --idle-us it is at least
  // that long; the sleep may overshoot, so what happened is recorded.
  Clock::time_point lastReturn = Clock::now();
  for (unsigned i = 0; i < iterations; ++i) {
    if (idleUs > 0)
      std::this_thread::sleep_until(lastReturn +
                                    std::chrono::microseconds(idleUs));
    idleNs.push_back(static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                             lastReturn)
            .count()));
    auto t = g.execute();
    lastReturn = Clock::now();
    if (!t)
      return deviceFailure(report, t.takeError());
    hostNs.push_back(t->hostNs);
    if (t->deviceNs) {
      deviceNs.push_back(*t->deviceNs);
      overheadNs.push_back(t->hostNs - *t->deviceNs);
    } else {
      deviceComplete = false;
    }
    // Everything below is after the timed region of this run.
    if (gi.profilingQueryAttached && profile) {
      auto layers = g.layerProfile();
      if (!layers)
        return deviceFailure(report, layers.takeError());
      profiles.push_back(std::move(*layers));
      // A query reports the first execution it was attached to and repeats
      // it on every later read (D-0076), so each profiled run gets a fresh
      // query. Done here, outside the timed region.
      if (auto err = g.renewProfilingQuery())
        return deviceFailure(report, std::move(err));
    }
    if (hashOutputs) {
      json::Array hashes;
      for (size_t a = 0; a < args.size(); ++a)
        if (args[a].kind == ArgKind::Output)
          hashes.push_back(sha256Hex(g.buffer(a)));
      hashRuns.push_back(std::move(hashes));
    }
  }

  json::Object timing;
  auto host = summarize(hostNs);
  if (!host) {
    report.fail(kFailure, llvm::toString(host.takeError()));
    return kFailure;
  }
  timing["host_latency_us"] = summaryJson(*host, 1e-3);
  if (deviceComplete && !deviceNs.empty()) {
    auto dev = summarize(deviceNs);
    auto over = summarize(overheadNs);
    if (!dev || !over) {
      report.fail(kFailure, "device time summary failed");
      llvm::consumeError(dev.takeError());
      llvm::consumeError(over.takeError());
      return kFailure;
    }
    timing["device_us"] = summaryJson(*dev, 1e-3);
    timing["host_overhead_us"] = summaryJson(*over, 1e-3);
    timing["device_time_source"] =
        "zeCommandListAppendWriteGlobalTimestamp before and after "
        "pfnAppendGraphExecute, converted with the device timer frequency";
  } else {
    timing["device_us"] = nullptr;
    timing["host_overhead_us"] = nullptr;
    timing["device_time_note"] = g.deviceTimeNote();
  }
  timing["host_latency_what"] =
      "zeCommandQueueExecuteCommandLists to the return of the event and "
      "fence waits, steady clock; no copies inside";
  json::Array hostSamples, deviceSamples;
  for (double v : hostNs)
    hostSamples.push_back(v);
  for (double v : deviceNs)
    deviceSamples.push_back(v);
  json::Array idleSamples;
  for (double v : idleNs)
    idleSamples.push_back(v);
  timing["warmup_runs"] = static_cast<int64_t>(warmupRuns);
  timing["warmup_elapsed_ms"] = warmupElapsedMs;
  timing["samples_idle_ns"] = std::move(idleSamples);
  timing["idle_what"] =
      "from the return of the previous run (or the last warmup) to this "
      "run's submit, steady clock; it includes the per run profile and hash "
      "work, which is outside the timed region";
  timing["samples_host_ns"] = std::move(hostSamples);
  timing["samples_device_ns"] = std::move(deviceSamples);
  report.root["timing"] = std::move(timing);

  // A run whose query reads back no layers gives no profile sample; which
  // runs did is recorded (D-0087).
  std::vector<size_t> kept;
  json::Array runsWithoutLayers;
  for (size_t r = 0; r < profiles.size(); ++r) {
    if (profiles[r].empty())
      runsWithoutLayers.push_back(static_cast<int64_t>(r));
    else
      kept.push_back(r);
  }
  if (!kept.empty()) {
    json::Array layers;
    const auto &last = profiles[kept.back()];
    // The driver's order changes between runs where branches run side by
    // side, so every run's layers are lined up with the last run's by name
    // (D-0086). Position would mix two layers' samples.
    std::vector<std::vector<std::string>> names;
    for (size_t r : kept) {
      std::vector<std::string> run;
      for (const auto &l : profiles[r])
        run.push_back(l.name);
      names.push_back(std::move(run));
    }
    // Taken out of the Expected at once: testing an Expected after its
    // error was taken marks it unchecked again.
    std::optional<LayerAlignment> aligned;
    std::string alignmentError;
    if (auto a = alignLayersByName(names, names.size() - 1))
      aligned = std::move(*a);
    else
      alignmentError = llvm::toString(a.takeError());
    for (size_t l = 0; l < last.size(); ++l) {
      json::Object layer{
          {"name", last[l].name},
          {"layer_type", last[l].layerType},
          {"status", last[l].status},
          {"status_raw", last[l].statusRaw},
          {"exec_type", last[l].execType},
          {"last",
           json::Object{
               {"start_ns", static_cast<int64_t>(last[l].startNs)},
               {"duration_ns", static_cast<int64_t>(last[l].durationNs)},
               {"dpu_ns", static_cast<int64_t>(last[l].dpuNs)},
               {"sw_ns", static_cast<int64_t>(last[l].swNs)},
               {"dma_ns", static_cast<int64_t>(last[l].dmaNs)}}},
      };
      if (aligned) {
        std::vector<double> dur, dpu, sw, dma;
        for (size_t k = 0; k < kept.size(); ++k) {
          const LayerProfile &run = profiles[kept[k]][aligned->index[k][l]];
          dur.push_back(static_cast<double>(run.durationNs));
          dpu.push_back(static_cast<double>(run.dpuNs));
          sw.push_back(static_cast<double>(run.swNs));
          dma.push_back(static_cast<double>(run.dmaNs));
        }
        layer["duration_ns"] = summaryJson(llvm::cantFail(summarize(dur)), 1.0);
        json::Array samples;
        for (double v : dur)
          samples.push_back(static_cast<int64_t>(v));
        layer["samples_duration_ns"] = std::move(samples);
        layer["dpu_ns"] = summaryJson(llvm::cantFail(summarize(dpu)), 1.0);
        layer["sw_ns"] = summaryJson(llvm::cantFail(summarize(sw)), 1.0);
        layer["dma_ns"] = summaryJson(llvm::cantFail(summarize(dma)), 1.0);
      }
      layers.push_back(std::move(layer));
    }
    json::Object profileJson{
        {"level", "layer"},
        {"source", "pfnProfilingQueryGetData(ZE_GRAPH_PROFILING_LAYER_LEVEL)"},
        {"iterations_profiled", static_cast<int64_t>(profiles.size())},
        {"runs_without_layers", std::move(runsWithoutLayers)},
        {"aligned_by", "name"},
        {"layers_aligned", aligned.has_value()},
        {"layers", std::move(layers)},
    };
    if (aligned)
      profileJson["runs_reordered"] =
          static_cast<int64_t>(aligned->runsReordered);
    else
      profileJson["alignment_error"] = alignmentError;
    report.root["profile"] = std::move(profileJson);
  } else if (!profiles.empty()) {
    report.root["profile"] = json::Object{
        {"level", "layer"},
        {"source", "pfnProfilingQueryGetData(ZE_GRAPH_PROFILING_LAYER_LEVEL)"},
        {"iterations_profiled", static_cast<int64_t>(profiles.size())},
        {"runs_without_layers", std::move(runsWithoutLayers)},
        {"aligned_by", "name"},
        {"layers_aligned", false},
        {"alignment_error", "no profiled run read back any layer"},
        {"layers", json::Array()},
    };
  } else if (profile) {
    report.root["profile"] = nullptr;
  }

  // Outputs.
  json::Array outputRecords;
  std::map<size_t, std::string> outputFiles;
  for (const std::string &spec : outputs) {
    llvm::StringRef key, path;
    if (!splitKeyPath(spec, key, path)) {
      report.fail(kFailure, "--output expects KEY=PATH, got '" + spec + "'");
      return kFailure;
    }
    auto arg = findArg(args, ArgKind::Output, key);
    if (!arg) {
      report.fail(kFailure, llvm::toString(arg.takeError()));
      return kFailure;
    }
    outputFiles[*arg - args.data()] = path.str();
  }
  if (!outputDir.empty()) {
    if (auto ec = llvm::sys::fs::create_directories(outputDir)) {
      report.fail(kFailure,
                  "cannot create '" + outputDir + "': " + ec.message());
      return kFailure;
    }
    for (size_t a = 0; a < args.size(); ++a) {
      if (args[a].kind != ArgKind::Output || outputFiles.count(a))
        continue;
      auto info = precisionInfo(args[a].precision);
      bool npy = info && !info->npyDescr.empty();
      llvm::SmallString<256> path(outputDir);
      llvm::sys::path::append(path, argFileStem(args, args[a]) +
                                        (npy ? ".npy" : ".bin"));
      outputFiles[a] = std::string(path);
    }
  }
  for (size_t a = 0; a < args.size(); ++a) {
    if (args[a].kind != ArgKind::Output)
      continue;
    json::Object rec{
        {"index", static_cast<int64_t>(args[a].index)},
        {"name", args[a].name},
        {"sha256", sha256Hex(g.buffer(a))},
    };
    auto it = outputFiles.find(a);
    if (it != outputFiles.end()) {
      if (auto err = writeOutput(args[a], g.buffer(a), it->second)) {
        report.fail(kFailure, llvm::toString(std::move(err)));
        return kFailure;
      }
      rec["file"] = llvm::sys::path::filename(it->second).str();
    }
    outputRecords.push_back(std::move(rec));
  }
  report.root["outputs"] = std::move(outputRecords);
  if (hashOutputs)
    report.root["output_hashes_per_run"] = std::move(hashRuns);

  if (!quiet) {
    llvm::outs() << "npu-run: " << llvm::sys::path::filename(blobPath) << ", "
                 << gi.numArgs << " arguments, " << iterations
                 << " timed runs after " << warmupRuns << " warmup\n";
    llvm::outs() << llvm::formatv(
        "  host latency  median {0:F1} us (p5 {1:F1}, p95 {2:F1})\n",
        host->median * 1e-3, host->p5 * 1e-3, host->p95 * 1e-3);
    if (deviceComplete && !deviceNs.empty()) {
      Summary dev = llvm::cantFail(summarize(deviceNs));
      llvm::outs() << llvm::formatv(
          "  device time   median {0:F1} us (p5 {1:F1}, p95 {2:F1})\n",
          dev.median * 1e-3, dev.p5 * 1e-3, dev.p95 * 1e-3);
    } else {
      llvm::outs() << "  device time   unavailable: " << g.deviceTimeNote()
                   << "\n";
    }
    if (!profiles.empty())
      llvm::outs() << "  profile       " << profiles.back().size()
                   << " layers\n";
  }
  return kOk;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  cl::HideUnrelatedOptions(category);
  cl::ParseCommandLineOptions(argc, argv,
                              "npu-run: run a compiled NPU blob through Level "
                              "Zero\n");
  Report report;
  report.root["schema"] = kSchema;
  int code = run(report);
  if (report.exitCode == kOk)
    report.exitCode = code;
  report.write();
  return report.exitCode;
}
