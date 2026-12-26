<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Prediction: on the NPU, the self-built blob computes what the installed blob computes

- **id:** n0-device-run
- **written:** 2026-12-26
- **result field:** `checks` (`selfbuilt_equals_installed`, `installed_runs_agree`, `installed_within_tolerance`, `no_device_failure`) in `experiments/n0/device-run.json`, for `mb_conv_c64_h56_k3_f16` at `-O0`, run through npu-run on the NPU 5010 with three seeded inputs
- **direction:** none
- **magnitude bracket:** for every input, the self-built blob's outputs byte equal to the installed blob's (zero differing bytes); the two runs of the installed blob byte equal to each other; the installed blob's outputs within the derived FP16 tolerance of the reference interpreter (worst ratio at most 1, the check of `scripts/npu_agreement.py`); all nine npu-run invocations finished without a device timeout or any other npu-run failure
- **answered at:** N0

## Hypothesis

I am writing this before anything has run. What N0 established
(`experiments/n0/reproduce.json`, ADR 0063):

- The self-built blob, sha256 000c7d6b..., and the installed blob, sha256
  b4bea113..., are the same size and have the same section table. They
  differ in 38 bytes, every one inside the section `info.compiler.hash`,
  which holds the 40 hex characters of the compiler's source commit.
- The installed blob is the one `scripts/npu_agreement.py --suite` ran in
  P4 (`experiments/p4/suite_o0.json`): bitwise equal to OpenVINO's run of
  it, deterministic over 20 runs, and within the derived tolerance of the
  reference interpreter (worst ratio 0.187).
- `info.compiler.hash` is informational. The section is written by
  `AddCompilerHashPass`; nothing in the mapped inference, the work items
  or the relocations refers to it, and the driver's loader reads the
  sections the mapped inference names. So the two blobs give the NPU the
  same program, the same constants and the same relocations.
- The NPU is deterministic for a given blob and input (ADR 0021, and every
  P4 and P5 run since).

So the prediction is: the device cannot tell the two blobs apart, the
outputs are byte equal input by input, the installed blob behaves as it
did in P4, and nothing times out.

I give this about a 90 percent chance. The likeliest way for it to fail is
a driver or loader that does read `info.compiler.hash`, for example to
check it against a list of known compilers, and refuses or treats the
self-built blob differently; that would show as an npu-run failure on the
second run, not as different outputs. The next likeliest is the device
itself: a timeout on any run, which would say nothing about the blob but
still falsifies the last clause. Different outputs from byte identical
programs I consider very unlikely.

## What would falsify it

Any of: one differing byte between the self-built and the installed
outputs for any input; the two installed runs differing; an installed
output outside the derived tolerance (ratio above 1); a device timeout or
any other npu-run failure on any of the nine invocations. If it is
falsified, the run stops at the first failure, nothing is done to the
device, and the result goes in ADR 0063 and the engineering log, with a
defect if the cause is ours.

## How this gets checked

`scripts/n0_device_run.py` from a commit that descends from this one, run
once by the orchestrator with the owner at the laptop. Before anything
reaches the device it checks that the installed blob is the known-good
blob of `suite_o0.json`, that the self-built blob has the same size and
section table, that every differing byte lies inside
`info.compiler.hash`, and that the self-built blob's sha256 is the one on
the command line. Then each blob runs through npu-run on the same three
seeded inputs, in the order installed, self-built, installed. The record
is `experiments/n0/device-run.json`. This file is not edited after it
lands.
