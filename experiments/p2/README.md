<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# P2 results

The suite op census, the evidence behind the `npu` dialect's op set
(ADR 0022). No device is involved: the census exports graphs and reads them.

| File | Written by | What it holds |
|---|---|---|
| `op_census.json` | `python scripts/op_census.py --json experiments/p2/op_census.json` from a separate venv with torch, torchvision, timm, onnx, onnxscript and onnxruntime (the versions are in its manifest) | Per model: every ONNX op type with its count, every distinct attribute and constant input combination per op type, whether BatchNormalization survives export, and the onnxruntime against PyTorch difference; the microbenchmark kinds and the quantization ops with their sources; a summary from ONNX op type to the models that need it |

Manifest summary: commit ad6ace4 (the script's commit), torch 2.16.0+cpu,
torchvision 0.29.2+cpu, timm 1.0.32, onnx 1.24.0, onnxscript 0.7.2,
onnxruntime 1.32.0, Python 3.12.10, exporter `torch.onnx.export(dynamo=True)`
with its default optimization, ONNX opset 23, eval mode, random weights with
constant valued tensors perturbed.

## Op counts per model

| Model | ONNX op types and counts |
|---|---|
| `resnet18` | Add 8, Conv 20, Gemm 1, MaxPool 1, ReduceMean 1, Relu 17, Reshape 1 |
| `mobilenet_v2` | Add 10, Clip 35, Conv 52, Gemm 1, ReduceMean 1, Reshape 1 |
| `mobilenet_v3_small` | Add 6, Conv 52, Gemm 2, HardSigmoid 9, HardSwish 19, Mul 9, ReduceMean 10, Relu 14, Reshape 1 |
| `efficientnet_b0` | Add 9, Conv 81, Gemm 1, Mul 65, ReduceMean 17, Reshape 1, Sigmoid 65 |
| `vit_tiny_patch16_224` | Add 73, Attention 12, Concat 1, Conv 1, Gather 1, Gelu 12, Gemm 1, LayerNormalization 25, MatMul 48, Reshape 25, Slice 36, Squeeze 36, Transpose 25 |
| `lenet` (v2 synthetic) | Conv 2, Gemm 3, MaxPool 2, Relu 4, Reshape 1 |
| `depthwise_separable` (v2 synthetic) | AveragePool 1, Conv 2, Relu 2 |
| `resnet_block` (v2 synthetic) | Add 1, Conv 2, Mul 1, Relu 2 |
| `inception_block` (v2 synthetic) | Concat 1, Conv 3, Relu 1 |
| `conv_bn_relu_stack` (v2 synthetic) | BatchNormalization 2, Conv 2, Flatten 1, GlobalAveragePool 1, Identity 2, MatMul 1, Relu 2 |
| `dilated_stack` (v2 synthetic) | Add 1, Clip 1, Conv 2, Relu 1, Transpose 1 |
| `lenet_batched` (v2 synthetic) | Conv 2, Gemm 3, MaxPool 2, Relu 4, Reshape 1 |

## What the census found

- **BatchNormalization never survives a trained export.** The dynamo
  exporter folds it into the preceding Conv in all four CNNs, so the only
  BatchNormalization in the suite is the one v2's hand built
  `conv_bn_relu_stack` keeps on purpose.
- **A zero bias is dropped.** A first run with freshly initialised models
  had no bias on any Conv and on two Gemms, because a fresh BatchNorm folds
  into a zero bias and the optimizer removes it. The script now perturbs
  every constant valued tensor before export, and every Conv and Gemm then
  carries its bias, as a trained model's would.
- **Opset 23 exports attention as one `Attention` node** (12 in ViT-Tiny,
  three rank 4 inputs, no mask, not causal, default scale). The softmax and
  the two matrix products do not appear as separate nodes. This depends on
  the opset: P3 pins the importer's opset, and if it pins one below 23 the
  census is rerun and the op set revisited (ADR 0022).
- **SiLU is a decomposition** (`Sigmoid` then `Mul`, 65 of each in
  EfficientNet-B0) and stays two ops. Squeeze and excitation is a
  `ReduceMean`, two Convs, an activation and a broadcasting `Mul`.
- **Global average pooling is `ReduceMean`** over axes `[-1, -2]` with
  `keepdims = 1` in every trained CNN, and `GlobalAveragePool` or a whole
  extent `AveragePool` in the synthetic models.
- **Every Gemm is a fully connected layer:** `alpha = 1`, `beta = 1`,
  `transA = 0`, `transB = 1`, a constant weight and a rank 1 bias.
- **Every pool has `ceil_mode = 0` and unit dilation**; only Conv uses
  dilation (2 and 3, in `dilated_stack`), and only `dilated_stack` uses
  asymmetric pads.
- Each trained export matches PyTorch in onnxruntime to at most
  1.2e-5 absolute (ResNet-18), and every v2 synthetic model has exactly the
  node counts v2's generator expects.
