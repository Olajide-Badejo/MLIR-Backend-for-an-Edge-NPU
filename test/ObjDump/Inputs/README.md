<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# npu-objdump fixtures

`probe_conv.blob` is the `conv` reference model of `scripts/oracle_run.py`
(the seeded probe convolution of `scripts/probe_npu.py`: x `[1,8,32,32]`,
a 3x3 convolution to 16 channels, bias, ReLU), compiled for the NPU and
exported:

```python
import io, sys
sys.path.insert(0, "scripts")
import openvino as ov
import oracle_run

model, _ = oracle_run.MODELS["conv"].build()
stream = io.BytesIO()
ov.Core().compile_model(model, "NPU", oracle_run.COMPILE_CONFIG).export_model(stream)
open("probe_conv.blob", "wb").write(stream.getvalue())
```

| | |
|---|---|
| Compiled | 2026-12-23, on the development laptop's NPU 5010 |
| OpenVINO | 2026.5.1-23908-ab249a03430 |
| Compiler | `NPU_COMPILER_TYPE=PLUGIN`, `NPU_COMPILER_VERSION` 524293 (8.5); the blob says `compiler=8.5;npu=5010;t=3;elf=2.0.0;mi=11.13.0` |
| Driver | 32.0.100.4841 |
| Size | 45185 bytes |
| SHA-256 | `ce74c15b3ced24f0efb6522b371c672c25c030805bbf7c197b68e79acd48d580` |

The same SHA-256 is in `experiments/p1/oracle.json`, where two compiles of
this model gave this blob both times and it ran bitwise equal through
npu-run and OpenVINO. Compiling the same model offline, without the device
(`python scripts/probe_npu.py --offline`, `NPU_PLATFORM=5010`), gave the
same bytes on 2026-12-23.

Why a committed blob rather than one compiled at test time: lit and the
GoogleTest suites run in `check-npu`, which must not need OpenVINO, and a
fixed blob lets the lit tests check exact numbers. Offline compilation
works only on Windows (D-0075), so a generated fixture would also make the
lit suite platform dependent. The pytest suite separately inventories and
fuzzes a freshly compiled blob, so a newer compiler is still exercised.

This model was chosen because it is the smallest reference blob and has no
SHAVE kernels, so the file carries no compiled kernel code, only the
compiler's descriptors, tables and this model's own weights.
