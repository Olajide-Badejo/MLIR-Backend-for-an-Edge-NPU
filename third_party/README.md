<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Third party code

*Diataxis type: reference.*

Headers only, vendored so that a build needs no network fetch and no SDK
install. Every file keeps its upstream licence header and copyright; each
directory carries the upstream licence text. Nothing here is compiled into a
library, and no binary is vendored. Why these files and how they are loaded is
[ADR 0018](../docs/adr/0018-level-zero-headers-and-runtime-loading.md).

| Directory | Upstream | Pinned at | Licence |
|---|---|---|---|
| [`level-zero/`](level-zero/) | <https://github.com/oneapi-src/level-zero> | tag `v1.29.0`, commit `b77ced661af97104f5cda03d49596274392f6aa4` (2026-05-27) | MIT, Intel Corporation |
| [`level-zero-npu-extensions/`](level-zero-npu-extensions/) | <https://github.com/intel/level-zero-npu-extensions> | branch `main`, commit `017d962e01f49855d612922e092dbbcb77030f8c` (2026-12-11), graph extension header version 1.22 | MIT, Intel Corporation |

## Files and SHA-256

| File | SHA-256 |
|---|---|
| `level-zero/include/ze_api.h` | `d2da61efa45c83293de2509840b07b559987c782c315a0b035d13a79f7f172ba` |
| `level-zero/include/loader/ze_loader.h` | `e2567baf3a1ab99a81058a4eb9b323b582f6efa53e75018a5b16a05b9bbc2c68` |
| `level-zero/LICENSE` | `f2e82047a47ca742088331ae2bc85b97949ed1e97dfa057cdafd03e8709fc0a2` |
| `level-zero-npu-extensions/include/ze_graph_ext.h` | `37f5f652c7bf02f054762482b3223c93addd97bc55a39cd1eec06fd7518b4270` |
| `level-zero-npu-extensions/include/ze_graph_profiling_ext.h` | `1506dd8761584166902877da4ab7ef58aea16c87e5b765b889829f236aba0003` |
| `level-zero-npu-extensions/include/ze_driver_npu_ext.h` | `093daf12b9e0f9d2716542dee0cea57d371cef242e802d3389450a1f6f8e17bf` |
| `level-zero-npu-extensions/include/ze_intel_npu_uuid.h` | `8e97832d218a2d8c37842acb357ecfdabab455ac9fc46841ca7fb81ccdd72641` |
| `level-zero-npu-extensions/LICENSE.txt` | `26b4648e279bf9f4f7ea3e1f1c9948ccaf41a73727f13e01b766fd26ce288d98` |

The files are byte for byte the upstream files at those commits, with LF
line endings as upstream stores them: `git hash-object` of each equals the
blob id upstream's tree records for it (checked on 2026-12-23). To check or
refresh them, clone without line ending conversion, so that a Windows
checkout does not hand back CRLF copies with other hashes:

```
git -c core.autocrlf=false clone --depth 1 --branch v1.29.0 https://github.com/oneapi-src/level-zero.git
git -c core.autocrlf=false clone https://github.com/intel/level-zero-npu-extensions.git
git -C level-zero-npu-extensions checkout 017d962e01f49855d612922e092dbbcb77030f8c
```

then copy the files listed above and compare the hashes. A refresh is a
change of pin and gets a line in the ADR.

## Why these four extension headers

`ze_graph_ext.h` and `ze_graph_profiling_ext.h` are the graph and profiling
extensions the runtime is built on (spec Section 9). `ze_driver_npu_ext.h` is
how the driver hands out an extension table laid out for the version asked
for, and `ze_intel_npu_uuid.h` holds the UUID that identifies the NPU driver
among Level Zero drivers. The other headers of that repository (command queue,
context and memory extensions) are not used and are not vendored.
