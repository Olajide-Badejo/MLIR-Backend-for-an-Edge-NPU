<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The ONNX frontend

*Diataxis type: reference.*

`python/npu_frontend` imports an ONNX model into the `npu` dialect and
returns the module only after `npu-opt` has verified it. It implements the
28 ONNX op types of the suite census (ADR 0022) at the pinned opset 23
(ADR 0026), and refuses everything else with a reason that names the node,
its op type and the rule. It was ported from v2 at e1a94d3 (ADR 0027).

```python
from npu_frontend import import_model_file

module = import_model_file("resnet18.onnx")  # verified, or an exception
print(module.text)                           # the custom form, with NameLocs
module.op_counts()                           # {"npu.conv2d": 20, ...}
```

`npu-opt` is found through `NPU_OPT`, then `NPU_TOOLS_DIR`, then
`build/bin`, then `PATH`; without it the importer raises rather than return
unverified IR.

## What an import does

1. `onnx.checker` with the full check (rule `graph.checker`).
2. The opset: the default domain only, at opset 23, with no local functions
   (`graph.domain`, `graph.opset`, `graph.functions`).
3. Strict ONNX shape inference with data propagation (`graph.inference`):
   every tensor must have a static shape and a dialect element type.
4. The graph inputs and outputs must be f32 or f16 with static dimensions
   (`graph.signature`, `graph.dynamic_shape`).
5. Each node, in order, through its converter (the table below). Unnamed
   nodes are named `<OpType>_<index>` first, so every diagnostic and every
   location has a name.
6. The module is written as text in MLIR's generic form, weights as
   hexadecimal dense attributes (ADR 0028), and handed to `npu-opt` twice:
   the generic print, where an attribute the op does not define would be
   left as a discardable attribute and is refused, and the custom print
   with debug information, which is the returned module.

Element types are those of the model: f32 by default, f16 where the model is
f16, and i8, ui8 and i32 only as the storage side of `QuantizeLinear` and
`DequantizeLinear` (ADR 0024). Nothing is converted between precisions.

Every op carries a `NameLoc` with its ONNX node's name, or the initializer's
name for a constant, so a diagnostic from any later stage names the node.

## The mapping

| ONNX op type | `npu` ops |
|---|---|
| `Add` | `npu.add`, with numpy broadcasting left to the op. |
| `Attention` | `npu.scaled_dot_product_attention`, rank 4, no mask. |
| `AveragePool` | `npu.avg_pool2d`. |
| `BatchNormalization` | `npu.batch_norm`, inference form only. |
| `Clip` | `npu.relu` for the bounds (0, none) and `npu.clamp` for two finite bounds. |
| `Concat` | `npu.concat`, with the axis made non negative. |
| `Conv` | `npu.conv2d`, rank 4, grouped, with an optional bias. |
| `DequantizeLinear` | `npu.dequantize`, per tensor or per axis. |
| `Flatten` | `npu.reshape`. |
| `Gather` | `npu.slice` then `npu.reshape`, for one constant index. |
| `Gelu` | `npu.gelu`, the exact form. |
| `Gemm` | `npu.matmul` then `npu.add`, the weight transposed as a constant. |
| `GlobalAveragePool` | `npu.avg_pool2d` with a whole extent kernel. |
| `HardSigmoid` | `npu.hard_sigmoid`. |
| `HardSwish` | `npu.hard_swish`. |
| `Identity` | No operation; its output name is bound to its input. |
| `LayerNormalization` | `npu.layer_norm`, last axis, scale and bias. |
| `MatMul` | `npu.matmul`, rank 2 or more on both sides. |
| `MaxPool` | `npu.max_pool2d`. |
| `Mul` | `npu.mul`, with numpy broadcasting left to the op. |
| `QuantizeLinear` | `npu.quantize`, per tensor or per axis. |
| `ReduceMean` | `npu.avg_pool2d`, over the two spatial axes. |
| `Relu` | `npu.relu`. |
| `Reshape` | `npu.reshape`, the target resolved to a static shape. |
| `Sigmoid` | `npu.sigmoid`. |
| `Slice` | `npu.slice`, constant bounds, unit steps. |
| `Squeeze` | `npu.reshape`. |
| `Transpose` | `npu.transpose`. |

Each row has a minimal model in `npu_frontend.mapping_cases`, imported,
verified and compared with onnxruntime by `test/Python/test_frontend_mapping.py`.

## The refusals

Every refusal is an `ONNXImportError` with a `rule` from this table
(`npu_frontend.diagnostics.RULES`). The message names the node and its op
type, then says what was refused and why. A rule outside the table cannot be
raised, every rule has a test in `test/Python/test_frontend_refusals.py`,
and a test reads the package's source so no rule escapes the table.
`VerificationError` is separate: it means `npu-opt` rejected what the
importer wrote, which is the importer's fault, not the model's.

| Rule | Refused when |
|---|---|
| `graph.checker` | the ONNX checker (full check) rejects the model |
| `graph.domain` | an opset import or a node is outside the default ONNX domain |
| `graph.opset` | the default domain's opset is not the pinned opset 23 |
| `graph.functions` | the model defines local functions |
| `graph.inference` | strict ONNX shape inference fails |
| `graph.signature` | a graph input or output is not f32 or f16 |
| `graph.dynamic_shape` | a graph input or output has a dynamic or symbolic dimension |
| `graph.order` | a node reads a name nothing has produced yet (not topologically sorted) |
| `graph.outputs` | the graph has no outputs, or an output no node produces |
| `op.unsupported` | the op type has no converter (outside the census) |
| `value.element_type` | a tensor has no static shape or no dialect element type |
| `shape.disagreement` | the importer's own shape arithmetic disagrees with ONNX inference |
| `attributes.type` | an attribute has the wrong ONNX attribute type |
| `attributes.required` | a required attribute is missing |
| `attributes.unknown` | the node sets an attribute the converter does not read |
| `window.auto_pad` | auto_pad is not NOTSET |
| `window.arity` | strides, pads or dilations do not have the 2D entry count |
| `conv.rank` | a Conv input or filter is not rank 4 |
| `conv.kernel_shape` | kernel_shape disagrees with the filter's spatial extents |
| `pool.rank` | a pool input is not rank 4 |
| `pool.dilations` | a pool is dilated |
| `pool.ceil_mode` | a pool rounds its output extent up (ceil_mode 1) |
| `maxpool.indices` | MaxPool's Indices output (or storage_order) is requested |
| `avgpool.count_include_pad` | AveragePool counts padding in the divisor over padded windows |
| `reducemean.axes` | ReduceMean is not over the two spatial axes of a rank 4 input |
| `reducemean.keepdims` | ReduceMean drops the reduced axes (keepdims 0) |
| `matmul.rank` | a MatMul operand has rank below 2 |
| `gemm.alpha_beta` | Gemm's alpha or beta is not 1 |
| `gemm.trans_a` | Gemm transposes its activation (transA 1) |
| `gemm.trans_b` | Gemm transposes a weight computed at run time |
| `batchnorm.rank` | a BatchNormalization input is not rank 4 |
| `batchnorm.training` | BatchNormalization is in training form |
| `layernorm.axis` | LayerNormalization does not normalise over the last axis only |
| `layernorm.outputs` | LayerNormalization's Mean or InvStdDev output is requested |
| `layernorm.stash_type` | LayerNormalization computes its statistics in the input type |
| `layernorm.bias` | LayerNormalization has no bias |
| `attention.rank` | an Attention input is not rank 4 |
| `attention.mask` | Attention has a mask |
| `attention.cache` | Attention has a past key or value |
| `attention.outputs` | Attention's present key, present value or QK output is requested |
| `attention.causal` | Attention is causal |
| `attention.scale` | Attention sets an explicit scale |
| `attention.softcap` | Attention sets a softcap |
| `attention.heads` | Attention has unequal query and key head counts |
| `reshape.runtime_shape` | Reshape's target shape is computed at run time |
| `reshape.target` | Reshape's target shape is not a shape for the input |
| `flatten.axis` | Flatten's axis is out of range |
| `squeeze.axes` | Squeeze names an axis out of range or of extent other than 1 |
| `transpose.perm` | Transpose's perm is not a permutation of the axes |
| `concat.axis` | Concat's axis is out of range |
| `slice.runtime_bounds` | a Slice bound is missing or computed at run time |
| `slice.steps` | a Slice step is not 1 |
| `slice.axes` | a Slice axis is out of range |
| `slice.empty` | a Slice selects nothing on some axis |
| `gather.axis` | Gather's axis is out of range |
| `gather.indices` | Gather's indices are not one constant in range |
| `gelu.approximate` | Gelu uses the tanh approximation |
| `clip.runtime_bound` | a Clip bound is computed at run time |
| `clip.bounds` | Clip's bounds are not scalars, or are neither [0, none) nor finite lo <= hi |
| `quantize.block` | QuantizeLinear is blocked |
| `quantize.runtime_parameters` | QuantizeLinear's scale or zero point is computed at run time |
| `quantize.axis` | QuantizeLinear's scale is neither per tensor nor per axis of the right extent |
| `quantize.storage_type` | QuantizeLinear stores a type other than i8 or ui8 |
| `dequantize.block` | DequantizeLinear is blocked |
| `dequantize.runtime_parameters` | DequantizeLinear's scale or zero point is computed at run time |
| `dequantize.axis` | DequantizeLinear's scale is neither per tensor nor per axis of the right extent |
| `dequantize.storage_type` | DequantizeLinear reads a type other than i8, ui8 or i32, or yields a non float |

## The reference interpreter

`npu_frontend.refexec` executes the verified module (read from the generic
form by `npu_frontend.mlir_reader`) in float64, and returns with each output
an error scale from Monte Carlo arithmetic: 16 perturbed evaluations whose
spread is how far a float32 or float16 runtime can plausibly land.
`npu_frontend.agreement` compares onnxruntime (every graph optimisation off)
with it at 8 times that scale (ADR 0029). `experiments/p3/` has the result
on the whole suite.
