//===- Watchdog.h - A deadline for calls that take no timeout ---*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Every wait on the device has a timeout (the brief's rule 6). Fence and event
// waits take one directly. The calls that take none, zeInit, graph creation,
// graph initialisation, could still block forever inside a driver that has
// stopped answering, so npu-run arms a watchdog around each phase.
//
// When a deadline passes the watchdog names the phase on stderr and ends the
// process at once with exit status kWatchdogExitCode, without running
// destructors: tearing down Level Zero objects that a hung device still owns
// is the one thing more likely to hang than the call that already did. It
// never tries to recover the device.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_RUNTIME_WATCHDOG_H
#define NPU_RUNTIME_WATCHDOG_H

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

namespace npu::rt {

inline constexpr int kWatchdogExitCode = 4;

class Watchdog {
public:
  Watchdog();
  ~Watchdog();
  Watchdog(const Watchdog &) = delete;
  Watchdog &operator=(const Watchdog &) = delete;

  /// Starts a deadline of `timeout` for `phase`, replacing any armed one.
  void arm(std::string phase, std::chrono::milliseconds timeout);
  /// Cancels the armed deadline, if any.
  void disarm();

private:
  void run();

  std::mutex mutex_;
  std::condition_variable wake_;
  bool armed_ = false;
  bool stop_ = false;
  std::string phase_;
  std::chrono::milliseconds timeout_{0};
  std::chrono::steady_clock::time_point deadline_;
  std::thread thread_;
};

/// Arms a watchdog for the lifetime of a scope.
class WatchdogScope {
public:
  WatchdogScope(Watchdog &watchdog, std::string phase,
                std::chrono::milliseconds timeout)
      : watchdog_(watchdog) {
    watchdog_.arm(std::move(phase), timeout);
  }
  ~WatchdogScope() { watchdog_.disarm(); }
  WatchdogScope(const WatchdogScope &) = delete;
  WatchdogScope &operator=(const WatchdogScope &) = delete;

private:
  Watchdog &watchdog_;
};

} // namespace npu::rt

#endif // NPU_RUNTIME_WATCHDOG_H
