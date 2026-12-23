//===- Watchdog.cpp - A deadline for calls that take no timeout -----------===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "NPU/Runtime/Watchdog.h"

#include <cstdio>
#include <cstdlib>

namespace npu::rt {

Watchdog::Watchdog() : thread_([this] { run(); }) {}

Watchdog::~Watchdog() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  thread_.join();
}

void Watchdog::arm(std::string phase, std::chrono::milliseconds timeout) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = true;
    phase_ = std::move(phase);
    timeout_ = timeout;
    deadline_ = std::chrono::steady_clock::now() + timeout;
  }
  wake_.notify_all();
}

void Watchdog::disarm() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    armed_ = false;
  }
  wake_.notify_all();
}

void Watchdog::run() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stop_) {
    if (!armed_) {
      wake_.wait(lock);
      continue;
    }
    if (std::chrono::steady_clock::now() < deadline_) {
      wake_.wait_until(lock, deadline_);
      continue;
    }
    std::fprintf(stderr,
                 "npu-run: watchdog: '%s' did not return within %lld ms. The "
                 "NPU or its driver may have stopped responding. Exiting "
                 "without cleanup and without any recovery attempt.\n",
                 phase_.c_str(), static_cast<long long>(timeout_.count()));
    std::fflush(stderr);
    std::_Exit(kWatchdogExitCode);
  }
}

} // namespace npu::rt
