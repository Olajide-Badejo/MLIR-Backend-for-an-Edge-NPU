<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Breaking changes

*Diataxis type: reference.*

This file records every deliberate break: a change to the recorded baseline,
to a public interface, or to the environment the numbers depend on. Each entry
is written **before**, or in the same change as, the thing it describes, never
after. An entry written after a number moved is an explanation; one written
before is a decision.

Per spec Section 3, an NPU driver or NPU compiler version change is an entry
here too, because it can move every measured number at once and triggers
re-baselining.

Each entry gives the date, the phase, what breaks, why, and what a reader who
depended on the old behaviour should do.

## Entries

### 2026-12-22, P0: the v2 source tree is removed

- **What breaks:** everything in the v2 tree. Commit 0f25cf1 on
  `phase/v3-p0-foundations` removes the simulated NPU's compiler, ISA, binary
  format, simulator, cycle cost model, benchmarks, results and their CI. None
  of it builds or runs from the 3.0.0 tree.
- **Why:** release 3.0.0 targets the real Intel NPU 5010 instead of a simulated
  machine (spec Section 0.1). Two compilers for two machines in one tree would
  leave every build, lit run and reachability check to guess which one it
  meant.
- **What to do instead:** v2 is tagged `v2.0.0` and kept on the branch `v2`,
  both at e1a94d3; its unfinished INT8 phase is on `phase/p14-int8`. v1 is at
  `v1.0.0` and on the branch `v1`.
- **Carried forward unchanged:** `CHANGELOG.md`, `docs/ENGINEERING_LOG.md`,
  `docs/DEFECT_LOG.md`, `report/references.bib`, `LICENSE` and `LICENSES/`.
- **Numbering:** ADRs continue from 0015 and defect ids from D-0073, so nothing
  collides with v2 history.
