<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 19. npu-run: one blob, one graph, timeouts everywhere, numbers as distributions

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P1, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 9 asks for `npu-run`: execute an OpenVINO-compiled blob
through Level Zero, report latency and device time, read the per layer
profile, and never hang. ADR 0018 settled how the API is reached (vendored
headers, `ze_loader.dll` loaded from System32 at run time). This record
settles how the runtime is built on top of it. The driver on this laptop
(32.0.100.4841) reports Level Zero 1.16, graph extension 1.18 and profiling
extension 1.0; those are the versions the design was checked against.

## Decision

### Shape

- `lib/Runtime` (`NPURuntime`) holds everything; `tools/npu-run` is the
  command line around it. The parts that need no device (the `.npy` reader
  and writer, the statistics, the argument descriptors) are separate files
  with their own GoogleTest binary, `NPURuntimeTests`, so most of the logic
  is tested on any machine.
- `Session::open` loads the loader, picks the NPU driver by its UUID
  (`ze_intel_npu_driver_uuid`), initialises with `zeInitDrivers(NPU)` and
  falls back to `zeInit(VPU_ONLY)`, takes the first device of type VPU and
  fetches the graph and profiling tables at
  `min(driver version, header version)`, the same negotiation as the
  OpenVINO 2026.5.1 NPU plugin (`queryDriverExtensionVersion`).
- `Graph::load` creates the graph from the blob in `ZE_GRAPH_FORMAT_NATIVE`,
  reads its properties and every argument's descriptor (precision, layout,
  dims, names), allocates one 4096 byte aligned, zeroed host buffer per
  argument, binds it, and initialises according to the blob's
  `initStageRequired`.
- One command list is built once and replayed: global timestamp, graph
  execute (with the profiling query when asked), global timestamp, signal
  event. Each run submits it with a fence.

### Timing

- **Device time** is the difference of the two global timestamps, masked to
  the valid bits and scaled by the device's timer frequency (19.2 MHz here,
  52 ns resolution). It is the time between the two timestamp writes in the
  command list, so it includes the graph's own scheduling on the device.
- **Host latency** is `steady_clock` around submit and both waits.
- Both are reported as distributions (n, min, max, mean, median, p5, p25,
  p75, p95, with NumPy's linear percentile) plus every sample, never as one
  number. Warmup runs are untimed and counted separately.

### Safety

- Every device wait has a timeout (`--timeout-ms`, default 10 s): event
  and fence host synchronise both take it. A timeout raises
  `DeviceTimeoutError` and the process ends with exit 3 through `_Exit`,
  without destroying Level Zero objects, because destroying objects that
  belong to a device in an unknown state is the step most likely to hang.
- Calls that take no timeout (driver init, graph creation, graph
  initialisation) run under a watchdog thread (`--setup-timeout-ms`,
  default 120 s) that ends the process with exit 4 if the call does not
  return.
- npu-run never resets, disables or reconfigures the device. Recovery is a
  human decision (spec Section 9).
- Exit codes: 0 pass, 1 failure, 2 environment (no loader, driver or
  device), 3 device timeout, 4 watchdog.

### Profiling

- A query from a pool of the blob's profiling type is attached to the graph
  execute. The driver fills a query on the first execution it is attached
  to only (D-0076), so after each profiled run, outside the timed region,
  the query is destroyed, a fresh one taken from the pool and the command
  list rebuilt around it.
- Layer records are read at `ZE_GRAPH_PROFILING_LAYER_LEVEL`. The execution
  unit is derived with OpenVINO's rule (SHAVE if `sw_ns > 0`, else DPU if
  `dpu_ns > 0`, else DMA) so the two tools can be compared field for
  field; the driver's raw status is kept beside OpenVINO's convention.

### Output

- JSON, schema `npu-run/1` (`docs/RUNTIME.md`), with a manifest: git sha
  and dirty state, UTC time, power source, the blob's file name, size and
  SHA-256, and the session (loader and driver versions, every extension
  with its version, the device and compiler properties, which table
  entries the driver filled).
- Files are recorded by base name only, so a committed report never
  carries a local path.
- Outputs are written as `.npy` (byte identical to `np.save`) or raw.
  `--hash-outputs` records the SHA-256 of every output after every timed
  run, which is what the determinism study counts.

## Consequences

- The design runs the same blob as OpenVINO's `import_model` and produced
  bitwise equal outputs on every reference model (ADR 0021).
- Rebuilding the command list per profiled run costs host time, but outside
  the timed region; profiled timings are still per run.
- One graph per process. Multiple graphs, async pipelining and batching are
  later phases' concerns and would reuse `Session`.
- The extension negotiation follows OpenVINO's; a driver that exposes only
  older graph tables still works as long as `pfnCreate2`,
  `pfnGetProperties3`, `pfnGetArgumentProperties3` and
  `pfnSetArgumentValue` are present, and is refused by name otherwise.

## Alternatives considered

- **OpenVINO's C++ runtime instead of Level Zero.** Rejected: spec Section 9
  asks for the Level Zero path, and the oracle needs a runtime that is not
  OpenVINO to compare against.
- **One query reused across runs.** Rejected after D-0076: it reports the
  first run's profile every time.
- **Kernel timestamps for device time.** Not available: the device reports
  0 valid kernel timestamp bits.
