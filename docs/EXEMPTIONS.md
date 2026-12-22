<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Reachability exemptions

*Diataxis type: reference.*

Law 2 of the spec (Section 0.2) says no `npu` operation that represents
imported computation may exist unless it is importable from ONNX, lowerable to
`ovir`, serializable to OpenVINO IR, accepted by the Intel compiler for NPU
5010, executed on the NPU (or partitioned to the CPU with a recorded reason),
and exercised by at least one suite model. The one alternative to deleting an
operation that falls short is an entry here, dated and naming the phase that
resolves it.

Structural operations (terminators, pass-created wrappers) are exempt from the
importability clause by construction and need no entry.

The reachability checker that reads this list arrives with the `npu` dialect.

## Exemptions

None.
