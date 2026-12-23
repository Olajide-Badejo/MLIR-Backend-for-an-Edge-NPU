<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 27. The ONNX frontend and the synthetic models ported from v2 at e1a94d3

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P3, release 3.0.0
- **Diataxis type:** reference

## Context

Spec Section 5 reuses proven tooling, each port recorded with its source
commit (as ADR 0017 and ADR 0025 did). v2's `python/npu_frontend` imported
ONNX into v2's dialect and had a numpy reference interpreter; P3 needs both
for the 3.0.0 dialect. The source of every port here is the v2 tree at
commit **e1a94d3** (tag `v2.0.0`), read with `git show e1a94d3:<path>`;
nothing was checked out over the 3.0.0 tree.

## Decision

| 3.0.0 file | v2 source at e1a94d3 | How it was ported |
|---|---|---|
| `python/npu_frontend/diagnostics.py` | `diagnostics.py` | `ONNXImportError`, `VerificationError`, `node_error` and `graph_error` kept, with the node name first in every message. **Added:** a stable `rule` on every refusal, and `RULES`, the catalogue `docs/FRONTEND.md` lists; a rule outside it cannot be raised. |
| `python/npu_frontend/attributes.py` | `attributes.py` | The typed attribute readers kept. **Added:** rule ids, and `check_known_attributes`, which refuses an attribute the converter does not read instead of ignoring it. |
| `python/npu_frontend/context.py` | `context.py` | The name to value table and the shape cross check (`expect_shape`) kept. **Changed:** no MLIR context or bindings; types come from ONNX inference, and an initializer becomes an `npu.constant` the first time a converter reads it as a tensor. |
| `python/npu_frontend/op_mapping.py` | `op_mapping.py` | The registry and its documented contract, the `auto_pad`, `count_include_pad`, `Clip`, `allowzero`, `Identity`, BatchNormalization training form and MaxPool indices rules, and the Gemm weight transposed once as a constant. **Changed:** the op types are the 3.0.0 census (ADR 0022). **Not ported:** v2's constant broadcast expansion (the `npu` ops broadcast), its batch preserving flatten refusal, destination operands. |
| `python/npu_frontend/onnx_importer.py` | `onnx_importer.py` | The checker, the opset check, strict shape inference and the naming of unnamed nodes kept. **Changed:** opset 23 (ADR 0026), the graph signature and domain rules, local functions refused. |
| `python/npu_frontend/verify.py` | `builder.py` | `find_tool`, the round trip through `npu-opt` and the refusal of discardable attributes kept. **Changed:** the module is text, not built through bindings (ADR 0028); the discardable attribute scan is line based, so it is linear in a 93 MB module. |
| `python/npu_frontend/emitter.py` | (new) | Writes the generic form (ADR 0028). |
| `python/npu_frontend/mlir_reader.py` | (new) | Reads `npu-opt`'s generic print for the interpreter. |
| `python/npu_frontend/refexec.py` | `refexec.py`, `refgraph.py` | The structure kept: one function per op, every op listed so an unknown one raises by name, convolution as tensor contractions over sliding windows, pools with an explicit count of contributing elements. **Changed:** it executes the verified `npu` module, not the ONNX graph, in float64 with a Monte Carlo error scale (ADR 0029). |
| `python/npu_frontend/tolerances.py` | `tolerances.py` | The policy kept: a tolerance is never loosened to make a cell pass, and a widened bound is a finding with its measurement. **Changed:** the bound is derived per element from the computation, not two global bands (ADR 0029). |
| `python/npu_suite/synthetic.py` | `model_generator.py` | The seven models, their seed 20260819, the PyTorch modules and the two hand built graphs unchanged. **Changed:** opset 23, `external_data=False`, `GENERATOR_VERSION` 2.0.0; v2's per model scratchpad budgets dropped (3.0.0 has no scratchpad allocator). |

**Not ported**, because they belong to v2's simulated machine and its
ISA: `compile.py`, `cost_model.py`, `external_tools.py`, `input_classes.py`,
`metamorphic.py`, `npuisa_walk.py`, `pass_stats.py`, `predictions.py`.

## Consequences

- The licence of every ported file stays MIT, as in v2.
- v2's mapping tests are not ported: they tested v2's op set. Each 3.0.0
  converter has its own minimal model (`mapping_cases.py`) and each rule its
  own refusal test.
