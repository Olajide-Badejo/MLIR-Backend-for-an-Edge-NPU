<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# 42. Energy: no trustworthy NPU power source on Windows 11 Home, so energy is null

- **Status:** Accepted
- **Date:** 2026-12-24
- **Phase:** P5, release 3.0.0
- **Diataxis type:** explanation

## Context

Spec Section 15 marks energy TO VERIFY P5: find whether Windows 11 Home
exposes NPU or package power that can be trusted, without installing
anything (the Energy Estimation Engine, ETW providers, `powercfg
/srumutil`, performance counters), record what was found, and leave energy
null with the reason if nothing is trustworthy. Energy is never estimated.

## What was found

`scripts/energy_sources.py` reads every source with what ships with
Windows, changes nothing, and writes `experiments/p5/energy_sources.json`.

| Source | What it gives | Trustworthy for the NPU? |
|---|---|---|
| Performance counters `Energy Meter` (Windows' Energy Meter Interface over the processor's RAPL) | Cumulative energy (picowatt hours), power (milliwatts) and time for `RAPL_Package0_PKG`, `PP0` (cores), `PP1` (graphics), `DRAM` and `_Total`; readable without elevation | No: there is no NPU domain. The package domain holds the NPU with the cores, graphics, memory controller and the rest of the SoC |
| Performance counters `Power Meter` | `Power` and `Power Budget` of one meter | No: both read 0 |
| ETW providers (`logman query providers`) | `Intel-NPU-Kmd`, `Intel-NPU-LevelZero`, `Microsoft-Windows-Energy-Estimation-Engine`, `Kernel-Power`, `Kernel-Processor-Power`, `Power-Meter-Polling` and others | Not read: starting a trace session normally needs administrator rights or the Performance Log Users group, which this project does not ask for, and none of them is documented to carry NPU power |
| `powercfg /srumutil` (the Energy Estimation Engine's data in the system resource usage monitor) | Nothing without elevation: `SruUpdateStats failed`, status 5 | No |

The one readable energy source, package RAPL, was tested for trust: eight
idle windows of 10 s and eight windows of `resnet18` running back to back
through npu-run. Idle reads a median of 1.68 W, moving over a range of
1.13 W; under load 17.30 W, an increase of 15.6 W, so the counter sees the
work clearly (the idle range is 7 percent of the increase). What it cannot
do is say whose work it is: during those windows the host thread submits
and waits for every inference, the cores are in the same package domain,
and subtracting the cores' `PP0` would still leave the memory controller,
the fabric and the rest of the uncore with the NPU. An energy per
inference from it would be an estimate of the NPU's share, which spec
Section 15 forbids.

## Decision

`npu_energy_mj_per_inference` and `package_energy_mj_per_inference` are
null in every result, with the reasons in `npu_bench.results.NULL_REASONS`
naming this ADR and `experiments/p5/energy_sources.json`. The package
figure is null too: an energy per inference of the package would charge
the NPU with the host's submission work and the idle draw of everything
else, and would be quoted as if it were the NPU's.

## Consequences

- Energy is reopened if a later driver, Windows build or Intel tool
  exposes an NPU power domain readable without elevation; the script runs
  again and the result says what changed.
- A measurement that needs elevation (an ETW trace of the NPU providers,
  SRUM) is the owner's decision, not the project's; it is listed in
  `docs/PHASE_STATE.md` as an open question.
