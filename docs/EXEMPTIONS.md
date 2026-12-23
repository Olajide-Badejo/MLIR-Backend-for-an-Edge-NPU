<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Reachability exemptions

*Diataxis type: reference.*

This file holds the `EXEMPT` block that `scripts/check-reachability.py`
reads. The block has a fixed shape; the prose around it is not part of what
the checker sees.

Law 2 of the spec (Section 0.2) says no `npu` operation that represents
imported computation may exist unless it meets six layers:

| Layer | Requirement | Built at |
|---|---|---|
| `import` | importable from ONNX | P3 |
| `lowering` | lowerable to `ovir` | P4 |
| `serialization` | serializable to OpenVINO IR | P4 |
| `compiler` | accepted by the Intel compiler for NPU 5010 | P4 |
| `execution` | executed on the NPU, or partitioned to the CPU with a recorded reason | P4, or P8 for a partition |
| `model` | exercised by at least one suite model | P3 to P4 |

An operation that falls short is deleted. The one alternative is an entry
here, dated and naming the phase that resolves it, because an exemption with
no end date is a quiet repeal of the law.

**A layer counts as met only with evidence.** Each layer is evidenced by
`experiments/reachability/<layer>.json`, which the phase that builds the
layer writes from what it did (the format is in the checker's
`load_evidence`). No such file exists at P2, so no op meets any layer, and
every gap is listed below. The checker fails on an op that neither meets nor
is exempted from a layer, on an entry whose op no longer exists, on an entry
whose gap the evidence has closed, and on any malformed line.

**Structural operations** (region terminators, operations a pass creates
rather than the importer) correspond to no ONNX node, so they are held to
every layer but `import`, by construction. The checker reads the
classification from the line `Reachability: structural.` in the op's ODS
description. P2 has no structural operation.

## The P4 deadline

**The block must be empty by the P4 gate.** The P4 gate runs

    python scripts/check-reachability.py --due P4

which fails on every entry resolving at P4 or earlier, so after P4 no entry
can remain. P3 runs it with `--due P3` and deletes its own entries as its
evidence lands.

`npu.quantize` and `npu.dequantize` meet the deadline only if P4 builds a
quantized microbenchmark (an INT8 QDQ convolution, within the microbenchmark
precision sweeps of spec Section 12), because no FP32 suite model contains a
quantize until P7 quantizes the CNNs. Their entries therefore name P4, and
ADR 0024 records the dependency. If P4 does not build it, the owner decides
between that and a dated P7 entry, which this file would then have to state
as the one exception to the deadline.

## Entry form

One entry per line in the fenced block below:

- `op`: the fully qualified operation name, for example `npu.conv2d`.
- `layers`: one layer, or a comma separated list without spaces.
- `date`: the date the exemption was granted, `YYYY-MM-DD`.
- `phase`: the phase that resolves it, for example `P4`.
- `reason`: one line saying what closes the gap.

An entry is deleted by the commit that closes its gap. This is a live list,
not an audit trail; the history is in git.

## EXEMPT

```
# op                              layers                                     date        phase  reason
npu.constant                      import,model                               2026-12-23  P3     P3's importer and suite import
npu.constant                      lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.add                           import,model                               2026-12-23  P3     P3's importer and suite import
npu.add                           lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.mul                           import,model                               2026-12-23  P3     P3's importer and suite import
npu.mul                           lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.relu                          import,model                               2026-12-23  P3     P3's importer and suite import
npu.relu                          lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.clamp                         import,model                               2026-12-23  P3     P3's importer and suite import
npu.clamp                         lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.sigmoid                       import,model                               2026-12-23  P3     P3's importer and suite import
npu.sigmoid                       lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.hard_sigmoid                  import,model                               2026-12-23  P3     P3's importer and suite import
npu.hard_sigmoid                  lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.hard_swish                    import,model                               2026-12-23  P3     P3's importer and suite import
npu.hard_swish                    lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.gelu                          import,model                               2026-12-23  P3     P3's importer and suite import
npu.gelu                          lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.conv2d                        import,model                               2026-12-23  P3     P3's importer and suite import
npu.conv2d                        lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.max_pool2d                    import,model                               2026-12-23  P3     P3's importer and suite import
npu.max_pool2d                    lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.avg_pool2d                    import,model                               2026-12-23  P3     P3's importer and suite import
npu.avg_pool2d                    lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.matmul                        import,model                               2026-12-23  P3     P3's importer and suite import
npu.matmul                        lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.batch_norm                    import,model                               2026-12-23  P3     P3's importer and suite import
npu.batch_norm                    lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.layer_norm                    import,model                               2026-12-23  P3     P3's importer and suite import
npu.layer_norm                    lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.scaled_dot_product_attention  import,model                               2026-12-23  P3     P3's importer and suite import (opset 23 Attention, ADR 0022)
npu.scaled_dot_product_attention  lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.reshape                       import,model                               2026-12-23  P3     P3's importer and suite import
npu.reshape                       lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.transpose                     import,model                               2026-12-23  P3     P3's importer and suite import
npu.transpose                     lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.concat                        import,model                               2026-12-23  P3     P3's importer and suite import
npu.concat                        lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.slice                         import,model                               2026-12-23  P3     P3's importer and suite import
npu.slice                         lowering,serialization,compiler,execution  2026-12-23  P4     P4's ovir lowering, IR writer, npu-compile and npu-run
npu.quantize                      import                                     2026-12-23  P3     P3's importer maps QuantizeLinear
npu.quantize                      lowering,serialization,compiler,execution  2026-12-23  P4     P4 lowers QDQ to FakeQuantize and Convert, ADR 0024
npu.quantize                      model                                      2026-12-23  P4     P4's INT8 QDQ microbenchmark, ADR 0024
npu.dequantize                    import                                     2026-12-23  P3     P3's importer maps DequantizeLinear
npu.dequantize                    lowering,serialization,compiler,execution  2026-12-23  P4     P4 lowers QDQ to FakeQuantize and Convert, ADR 0024
npu.dequantize                    model                                      2026-12-23  P4     P4's INT8 QDQ microbenchmark, ADR 0024
```
