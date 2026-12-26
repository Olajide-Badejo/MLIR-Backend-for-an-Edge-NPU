<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: on the NPU, each hybrid blob computes what the installed blob computes

- **id:** n2-device-run
- **written:** 2026-12-27
- **result field:** `checks` in `experiments/n2/device-run.json` (`no_device_failure`, `deterministic_within_invocation`, and per member `<member>.hybrid_passed`, `<member>.installed_runs_agree`, `<member>.installed_within_tolerance`), for `mb_conv_c64_h56_k3_f16` and `lenet` at `-O0`, run through npu-run on the NPU 5010 with three seeded inputs each
- **direction:** none
- **magnitude bracket:** for both members and every input, the hybrid blob's outputs byte equal to the installed blob's (the guard finds the code identical, so the check is bitwise); the two runs of the installed blob byte equal; the installed outputs within the derived FP16 tolerance of the reference interpreter (worst ratio at most 1); all 18 npu-run invocations finished without a device timeout or any other failure, each deterministic within itself
- **answered at:** N2, only if the owner approves the run

## Hypothesis

I am writing this after the hybrid blobs were compiled and compared
(`experiments/n2/hybrid.json`) and before anything has run on the NPU.
What is known:

- The packaged hybrid blob of `mb_conv_c64_h56_k3_f16`, sha256
  000c7d6b..., is byte for byte the self-built N0 blob that ran on the
  NPU on 2026-12-26 and matched the installed blob on three inputs
  (`experiments/n0/device-run.json`).
- The packaged hybrid blob of `lenet`, sha256 f25b7aad..., is the
  installed blob, sha256 32ea2db6..., apart from the 38 bytes of
  `info.compiler.hash`: same size, same 59 sections, every one of the
  19,254 decoded descriptor fields equal. The installed `lenet` blob is
  P4's known-good blob.
- N0's run showed the driver treats a blob whose `info.compiler.hash`
  names the public commit exactly as it treats Intel's.

So the device is given the same program, constants and relocations in
both pairs, and I expect byte equal outputs, about 92 percent. The
likeliest failure is the device itself (a timeout on one of 18 calls),
which says nothing about the blobs but falsifies the last clause. Next
is the installed `lenet` blob falling outside the derived tolerance on
one of the three seeds, which P4 did not see for its inputs.

## What would falsify it

Any of: one differing byte between a hybrid and an installed output for
any member and input; the two installed runs differing; an installed
output outside the derived tolerance; a timeout or any other npu-run
failure on any of the 18 invocations. The run stops at the first failure,
nothing is done to the device, the recovery steps are printed, and the
result goes in ADR 0065 and the engineering log.

## How this gets checked

`scripts/n2_device_run.py` from a commit that descends from this one,
run once by the orchestrator with the owner at the laptop, and only
after the owner approves the two sha256 values. Its guard checks that the
installed blob is P4's known-good one, that the hybrid sha256 is on the
command line, that npu-objdump reads the hybrid blob whole, and whether
any byte differs outside `info.compiler.hash` (none does, so the check
is bitwise). Each member runs installed, hybrid, installed again on the
same three seeded inputs. This file is not edited after it lands.
