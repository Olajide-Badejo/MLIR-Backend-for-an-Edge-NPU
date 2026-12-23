<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 18. Vendor the Level Zero and NPU extension headers; load `ze_loader.dll` at run time

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P1, release 3.0.0
- **Diataxis type:** explanation

## Context

`npu-run` (spec Section 9) drives the NPU through Level Zero and Intel's NPU
graph extension. It needs two things it does not have.

1. **Headers.** Neither the Level Zero core API nor the graph extension
   headers are installed on this laptop or on a hosted runner. The driver
   package ships DLLs only.
2. **A way to call the loader.** `C:\Windows\System32\ze_loader.dll` is
   present on this laptop (file version 1.29.0.0, installed with the NPU and
   GPU drivers), but there is no import library for it, and a hosted runner
   has neither the DLL nor an NPU. CI must still build and link `npu-run`
   (spec Section 17).

The licences were read from the repositories themselves on 2026-12-23:

| Repository | Licence file | Licence |
|---|---|---|
| `oneapi-src/level-zero` at tag `v1.29.0` | `LICENSE` | MIT, "Copyright (C) 2019-2026 Intel Corporation" |
| `intel/level-zero-npu-extensions` at `017d962` | `LICENSE.txt` | MIT, "Copyright (C) 2021-2023 Intel Corporation" |

Each header also carries an SPDX licence identifier line naming MIT and an
Intel copyright line. MIT allows copying and redistribution provided the notice
travels with the files.

## Decision

### Headers: vendored, pinned by commit

The headers are copied, unmodified, into `third_party/`:

- `level-zero/include/ze_api.h` and `level-zero/include/loader/ze_loader.h`
  from `oneapi-src/level-zero` tag `v1.29.0` (commit `b77ced6`), the tag that
  matches the installed loader.
- `level-zero-npu-extensions/include/` `ze_graph_ext.h`,
  `ze_graph_profiling_ext.h`, `ze_driver_npu_ext.h` and `ze_intel_npu_uuid.h`
  from `intel/level-zero-npu-extensions` commit `017d962` (2026-12-11, graph
  extension header version 1.22). That repository has no tags, so the commit
  is the pin.

Each directory keeps the upstream licence text, `REUSE.toml` gives those two
licence files their copyright and licence, and `third_party/README.md` lists
every file with its SHA-256 and the commands that reproduce it.
`third_party/.clang-format` disables formatting so the files stay byte for
byte upstream's.

Vendoring rather than FetchContent: CI then needs no network fetch beyond the
LLVM asset it already downloads, the build is reproducible from the
repository alone, and a header refresh is a visible diff in review. The cost
is about 20,000 lines of third party header, which the repository carries and
nothing compiles except through `#include`.

The graph extension header is newer than this driver (1.22 against the
driver's 1.18). That is safe by the extension's design: every structure and
table is versioned, the runtime asks the driver for a table of
`min(driver version, 1.22)` and never reads a table entry newer than the
version it asked for.

### Loading: `LoadLibraryExW` from System32, then `GetProcAddress`

`NPURuntime` (`lib/Runtime/ZeApi.cpp`) loads the loader with
`LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)` and
binds a function table, one entry per function used, each declared as
`decltype(&::zeSomething)` so it cannot drift from the header's signature.

- **The build needs no import library and no DLL.** CI builds and links
  `npu-run` on a runner with neither; only running it needs the loader.
- **Failure is a named error, not a missing DLL dialog.** Without the loader,
  or with one that lacks a required export, `npu-run` exits 2 and names what
  is missing. A linked or delay loaded import would fail at process start or
  at the first call with a loader exception instead.
- **System32 only.** The search skips the application directory, the
  current directory and `PATH`, so a stray `ze_loader.dll` beside the tool or
  in a working directory cannot stand in for the system's.
- **Optional entry points are optional.** `zeInitDrivers`,
  `zeDeviceGetGlobalTimestamps` and `zelLoaderGetVersions` are bound if
  present; the manifest records which initialisation path was taken.
- The headers' `__declspec(dllexport)` markings are emptied before inclusion
  (`ZE_APIEXPORT`, `ZE_DLLEXPORT`), because this program borrows the
  declarations and defines none of them.

Alternatives considered:

1. **Generate an import library from a hand written `.def` file** at build
   time with `lib /def`. Equally buildable in CI, but the binary then imports
   `ze_loader.dll` statically and cannot even start where it is absent, so the
   "no NPU" case becomes a Windows loader error rather than a message.
2. **Delay loading** (`/DELAYLOAD:ze_loader.dll`) with such an import library:
   starts everywhere, but a missing DLL or export surfaces as a structured
   exception at the first call, which the project, built without C++
   exceptions as LLVM is, would have to catch with SEH.
3. **Link the loader built from source.** It would mean building and shipping
   a second loader beside the system's, which then might not find the
   driver's registration the way the installed one does.

### The extension tables

The driver is identified by Intel's NPU driver UUID
(`ze_intel_npu_driver_uuid`), as OpenVINO does. Extension tables are asked
for through the NPU driver extension's `pfnGetExtension` with an explicit
version when the driver offers `ZE_extension_driver_npu`, and through
`zeDriverGetExtensionFunctionAddress` otherwise; the manifest records which.

## What this driver offers (closes the spec's [TO VERIFY P1] on the API surface)

Measured with `npu-run --info` on 2026-12-23: driver 32.0.100.4841
(`npu_level_zero_umd.dll`), loader 1.29.0, Level Zero API 1.16, NPU 5010
(PCI 8086:B03E, "Intel(R) AI Boost", 3 slices).

| Extension | Version |
|---|---|
| `ZE_extension_graph` | 1.18 (also listed under the versioned names `ZE_extension_graph_1_1` to `ZE_extension_graph_1_8`) |
| `ZE_extension_profiling_data` | 1.0 |
| `ZE_extension_driver_npu` | 1.0 |
| `ZE_extension_command_queue_npu` | 1.1 |
| `ZE_extension_context_npu` | 1.0 |
| `ZE_experimental_mutable_command_list` | 1.1 |
| `ZE_extension_external_memmap_sysmem` | 1.0 |
| `ZE_extension_driver_ddi_handles` | 1.1 |
| `ZE_extension_device_luid` | 1.0 |
| `ZE_experimental_power_saving_hint` | 1.0 |

- **Graph table, asked for at 1.18 through `pfnGetExtension`:** all 31
  entries up to version 1.18 are non-null, from `pfnCreate` to `pfnEvict`
  (the list is in every `npu-run` manifest under
  `graph_table_functions`). The 1.20 entries, `pfnGetArgumentProperties4` and
  `pfnGetArgumentNames`, are beyond this driver and are not read.
- **Profiling table 1.0:** all seven entries are non-null:
  `pfnProfilingPoolCreate`, `pfnProfilingPoolDestroy`,
  `pfnProfilingQueryCreate`, `pfnProfilingQueryDestroy`,
  `pfnProfilingQueryGetData` (layer, task and raw levels),
  `pfnDeviceGetProfilingDataProperties` (reports 1.0) and
  `pfnProfilingLogGetString`.
- **Device graph properties 2:** compiler version 8.2, maximum OpenVINO
  opset 11, ELF container version 2.2.2, firmware runtime version 11.13.0.
  `graphFormatsSupported` is 2 (`ZE_GRAPH_FORMAT_NGRAPH_LITE`), yet native
  blobs load: the field describes what the driver's compiler takes, and the
  enumeration is not a set of flags. It is recorded, not checked.
- **Device timer:** 19.2 MHz (`timerResolution` 19,200,000 with the 1.2
  structure type, 52 ns with the legacy one), 64 valid timestamp bits.
- **Driver behaviour that differs from the specification text:**
  `zeEventCreate` refuses `ZE_EVENT_SCOPE_FLAG_HOST` with
  `ZE_RESULT_ERROR_INVALID_ENUMERATION`; events are created with scope flags
  0, as OpenVINO creates them, in a host visible pool.
  `ze_device_properties_t::coreClockRate` is 2,050,000,000, which reads as Hz
  although the specification says MHz; it is recorded raw.

## Consequences

- `npu-run` builds and links on every Windows runner. On a machine without
  the loader it exits 2 with the reason; on one without the NPU driver it
  exits 2 naming the missing driver.
- A newer driver is picked up with no rebuild as long as the graph
  extension's major version stays 1; a major change is refused by name.
- A header refresh changes `third_party/`, its README hashes and this record.
- Linux is not supported by the loader code: it reports the platform as
  unsupported. The spec's target is Windows (Section 3).
