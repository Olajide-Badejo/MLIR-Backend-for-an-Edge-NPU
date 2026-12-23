<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 23. ViT-Tiny is the suite's transformer, not a small BERT

- **Status:** Accepted
- **Date:** 2026-12-23
- **Phase:** P2, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 12 puts "one small transformer encoder (a ViT-Tiny or a small
BERT)" in the suite beside the four torchvision CNNs. The choice has to be
made at P2 because the op census (ADR 0022) runs on the suite, and the
transformer is where most of the census's op types that the CNNs lack come
from: attention, layer normalization, GELU, the token reshapes and
transposes.

## Decision

The transformer is **ViT-Tiny, timm's `vit_tiny_patch16_224`**: patch size
16, 224 by 224 input, 192 wide, 12 blocks of 3 heads, about 5.7 million
parameters.

Why it and not a small BERT:

- **It takes the CNNs' input.** One `1x3x224x224` image, the same
  preprocessing, the same labeled evaluation data (Section 12's dataset
  ADR at P3) and the same accuracy metric. A BERT needs a tokenizer, a text
  dataset and a second metric, all to exercise one model.
- **Its shapes are static by construction.** 196 patches and a class token
  make a fixed sequence of 197. A BERT's sequence length is a per input
  choice, and an attention mask comes with it; the `npu` dialect is static
  shape only (ADR 0022) and the census shows no mask is needed for ViT.
- **It needs no integer tensors in the compute graph.** A BERT starts with
  an embedding `Gather` on `int64` token ids, which would bring an integer
  index type and a gather op into a dialect that otherwise has neither. ViT
  starts with a `Conv` (the patch embedding), which every CNN already
  needs.
- **It is small.** 5.7 million parameters and 12 attention ops at a 197
  token sequence fit the NPU comfortably and compile in seconds, so the
  transformer costs the suite little time per sweep.

What the census found in it (opset 23, `experiments/p2/op_census.json`):
296 nodes, 160 initializers; Add 73, Attention 12, Concat 1, Conv 1,
Gather 1, Gelu 12, Gemm 1, LayerNormalization 25, MatMul 48, Reshape 25,
Slice 36, Squeeze 36, Transpose 25. Its export matches PyTorch in
onnxruntime to 4.0e-7 absolute.

## Consequences

- The census used random weights (`pretrained=False`): op types do not
  depend on them. The trained weights the suite measures accuracy with are
  downloaded at P3, and **[TO VERIFY P3]** their licence is recorded in
  REUSE then (Section 12 asks the same of every trained model). timm itself
  is Apache 2.0; the pretrained checkpoint's terms are a separate question
  and are not assumed here.
- The single `Attention` node is an opset 23 export. ADR 0022 records what
  changes if P3 pins a lower opset.
- A text transformer remains possible later, but would bring its own ADR
  for integer inputs, gather and masks; nothing in P2 prepares for it.
