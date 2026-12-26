<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# The runtime tools: npu-run and npu-objdump

*Diataxis type: reference.*

`npu-run` executes a compiled NPU blob through Level Zero and reports what
happened; `npu-objdump` lists what is in a blob. Both are built with the
project (`docs/BUILD.md`) into `build/bin`. The design is in
[ADR 0019](adr/0019-npu-run-runtime-design.md) (npu-run),
[ADR 0018](adr/0018-level-zero-headers-and-runtime-loading.md) (how Level
Zero is reached) and [ADR 0020](adr/0020-npu-objdump-parser.md)
(npu-objdump).

A blob is what OpenVINO's NPU plugin exports from a compiled model
(`compiled.export_model(stream)`), in the driver's native graph format.
To profile per layer, compile with `PERF_COUNT=YES`.

## npu-run

### How it works

1. Loads `ze_loader.dll` from System32 only, finds the NPU driver by its
   UUID and the first NPU device, and fetches the graph and profiling
   extension tables at `min(driver, header)` version.
2. Creates the graph from the blob, reads every argument's descriptor,
   allocates one zeroed, 4096 byte aligned host buffer per argument and
   binds it, then initialises the graph as the blob requires.
3. Copies the inputs in, then runs `--warmup` untimed and `--iterations`
   timed executions of one command list: global timestamp, graph execute,
   global timestamp, signal. Each run waits on the event and on the fence,
   each with `--timeout-ms`.
4. Writes the outputs and the JSON report.

Device time is the difference of the two global timestamps (19.2 MHz timer
here). Host latency is from submit to the return of both waits. Host
overhead is host latency minus device time, per run.

### Command line

```
npu-run <blob> [--input KEY=PATH]... [--zero-inputs]
               [--output KEY=PATH]... [--output-dir DIR]
               [--warmup N] [--warmup-ms MS] [--iterations N] [--idle-us US]
               [--timeout-ms MS] [--setup-timeout-ms MS]
               [--profile] [--hash-outputs] [--json PATH] [--quiet]
npu-run --info [--json PATH]
```

| Option | Meaning |
|---|---|
| `--input KEY=PATH` | Bind input KEY from PATH. KEY is an input index (`0`), the argument name, its debug friendly name or a tensor name; an ambiguous name is refused. A `.npy` file must match the argument's element type and element count exactly; any other extension is raw bytes, which must match the byte size. |
| `--zero-inputs` | Leave inputs that are not given zeroed instead of failing. |
| `--output KEY=PATH` | Write output KEY (same key rules) after the last run, as `.npy` if PATH ends in `.npy`, else raw. |
| `--output-dir DIR` | Write every output into DIR as `output<i>_<name>.npy`, or `.bin` where NumPy has no type for it. |
| `--warmup N` | Untimed runs first (default 1). |
| `--warmup-ms MS` | After the `--warmup` runs, keep running back to back, untimed, until MS milliseconds have passed since the first warmup (default 0). The NPU's device time falls by up to half over the first few hundred milliseconds of sustained load (ADR 0041), so a count of warmup runs leaves a long graph and a short one at different points of that ramp. The runs it took and the time are recorded in `timing.warmup_runs` and `timing.warmup_elapsed_ms`. |
| `--iterations N` | Timed runs (default 10, at least 1). |
| `--idle-us US` | Idle time before each timed run, counted from the return of the previous run, outside the timed region (default 0, back to back). The sleep may overshoot; the idle time each run got is recorded. For the P5 study of what decides the SHAVE mode. |
| `--timeout-ms MS` | Timeout of every device wait (default 10000). |
| `--setup-timeout-ms MS` | Watchdog deadline for driver init, graph creation and graph initialisation, which take no timeout of their own (default 120000). |
| `--profile` | Read the per layer profile after every timed run (blob compiled with `PERF_COUNT`). |
| `--hash-outputs` | Record the SHA-256 of every output after every timed run. |
| `--json PATH` | Write the report. It is written on failure too, with `result: fail` and `error`. |
| `--info` | Report the loader, driver, extensions, device and compiler, and exit. |
| `--quiet` | Print errors only. |

### Exit status

| Code | Meaning |
|---|---|
| 0 | Pass. |
| 1 | Failure: a bad argument or input, a Level Zero call that failed, a write. |
| 2 | Environment: no loader, no NPU driver or no NPU device. |
| 3 | A device wait timed out. The process exits at once without destroying Level Zero objects. |
| 4 | The watchdog fired during a call that takes no timeout. Same exit path as 3. |

After 3 or 4, nothing is done to the device. See `docs/BUILD.md` for what
to record.

### JSON report, schema `npu-run/1`

Object keys are written sorted. Files are named by base name only.

| Key | Content |
|---|---|
| `schema` | `"npu-run/1"` |
| `result` | `"pass"` or `"fail"` |
| `error` | The reason, on failure only. |
| `manifest.tool`, `tool_version`, `git_sha`, `git_dirty` | Which build wrote it. `git_dirty` is `"true"`, `"false"` or `"unknown"`. |
| `manifest.timestamp_utc`, `power_source` | When, and `ac`, `battery` or `unknown`. |
| `manifest.blob` | `file`, `bytes`, `sha256`. |
| `manifest.session.loader` | `path`, `file_version`, `components` (name to version). |
| `manifest.session.driver` | `init` (which init call worked), `api_version`, `driver_version_raw`, `uuid`, `extension_table_query`, `umd_path`, `umd_file_version`. |
| `manifest.session.extensions` | Every extension the driver lists, with its version. |
| `manifest.session.graph_extension`, `profiling_extension`, `driver_npu_extension` | `name`, `version` (the driver's) and `table_version` (the one requested). |
| `manifest.session.graph_table_functions`, `profiling_table_functions` | Which entries of each table the driver filled. |
| `manifest.session.profiling_data_version` | From the profiling extension. |
| `manifest.session.device` | `name`, `vendor_id`, `device_id`, `architecture` (and where it came from), `num_slices`, `timer_frequency_hz`, `timer_resolution_ns`, `timestamp_valid_bits`, `kernel_timestamp_valid_bits`, `max_mem_alloc_size`, `core_clock_rate_raw`, `uuid`, `queue_ordinal`. |
| `manifest.session.compiler` | The driver's compiler: `version`, `max_ov_opset_version`, `elf_version`, `runtime_version`, `graph_formats_supported`. |
| `config` | `warmup`, `iterations`, `idle_us`, `timeout_ms`, `profile`, `hash_outputs`. |
| `graph` | `num_args`, `property_flags`, `init_stage_required`, `init_path`, `profiling_query_attached`, and `arguments`: per argument `index`, `kind`, `name`, `debug_friendly_name`, `tensor_names`, `precision`, `layout`, `network_precision`, `network_layout`, `dims`, `ir_shape`, `bytes`. |
| `inputs` | Per input `index`, `name`, `format` (`npy`, `raw` or `zeros`), `file`, `sha256` of the bytes bound. |
| `timing.host_latency_us`, `device_us`, `host_overhead_us` | Each a summary: `n`, `min`, `max`, `mean`, `median`, `p5`, `p25`, `p75`, `p95` (NumPy's linear percentiles). |
| `timing.samples_host_ns`, `samples_device_ns` | Every timed run. |
| `timing.samples_idle_ns`, `idle_what` | Per timed run, the idle time before its submit: from the return of the previous run (or the last warmup), including the per run profile and hash work. |
| `timing.device_time_source`, `host_latency_what` | What each number measures, in words. |
| `profile` | With `--profile`: `level`, `source`, `iterations_profiled`, `runs_without_layers` (the runs whose query read back no layers, which give no sample, D-0087), `aligned_by` (`name`: every run's layers are lined up with the last run's by name, because the driver's order changes between runs where branches run side by side, D-0086), `layers_aligned`, `runs_reordered` (how many runs listed the layers in another order than the last) or, when the names do not line up, `alignment_error` and no samples, and `layers` in the last run's order: per layer `name`, `layer_type`, `exec_type` (OpenVINO's rule: `Shave` if `sw_ns > 0`, else `DPU` if `dpu_ns > 0`, else `DMA`), `status` and `status_raw` (the driver's), summaries of `duration_ns`, `dpu_ns`, `sw_ns`, `dma_ns`, `samples_duration_ns` (every run), and `last` (the last run's record). |
| `outputs` | Per output `index`, `name`, `sha256` after the last run, and `file` if written. |
| `output_hashes_per_run` | With `--hash-outputs`: one list of output hashes per timed run. |

## npu-objdump

### Command line

```
npu-objdump <blob> [--json] [--sections] [--decode [--all-fields]]
```

Without options it prints a text inventory; `--sections` adds one line per
section; `--json` prints the JSON below; `--decode` adds the decode
described under [Decoding (N1)](#decoding-n1). The input is treated as hostile:
exit 0 means the blob was read, exit 1 means it was not, with
`npu-objdump: error: <file>: <reason>` on stderr. No input crashes it; the
pytest suite fuzzes it (`test/Python/test_npu_objdump.py`).

What it reports, from public ELF structure and section names only:

- the ELF header fields and section count;
- sections grouped by kind (from their names, else their ELF type), with
  the bytes each kind has in the file and the bytes it only allocates
  (vendor CMX sections at offset 0, NOBITS buffers; D-0073);
- task sections per tile for the DPU invariant and variant, DMA, and SHAVE
  invocation and range families, with descriptor counts inferred from
  section size and a measured stride (ADR 0020), only when the blob says
  `npu=5010`;
- barriers (`program.managedBarrier`), counted the same way;
- CMX, CMX metadata, DDR, constant and I/O buffer sizes;
- `MetadataSection`'s size, the ELF notes (undecoded descriptor as hex),
  and the compatibility string with its `key=value` fields.

### JSON, schema `npu-objdump/1`

| Key | Content |
|---|---|
| `schema` | `"npu-objdump/1"` |
| `tool` | `name`, `git_sha`, `git_dirty`. |
| `blob` | `file` (base name), `bytes`, `sha256`. |
| `inventory.elf` | `class`, `data`, `type`, `machine`, `version`, `flags`, `section_count`. |
| `inventory.sections_by_kind` | Kind to `sections`, `file_bytes`, `alloc_bytes`. |
| `inventory.tasks` | `counts_inferred`, `strides_bytes` (family to stride), `per_tile` (per tile, each family's `sections`, `bytes`, `tasks` or null), `totals`. |
| `inventory.barriers` | `sections`, `bytes`, `tasks` (barrier count) or null. |
| `inventory.memory` | `cmx`, `ddr`, `constants`, `io` (lists of `name`, `size`), their totals, and `cmx_metadata`. |
| `inventory.metadata` | `name`, `size`, or null. |
| `inventory.compatibility` | `string` and `fields`, or null. |
| `inventory.notes` | Per note `section`, `name`, `type`, `desc_hex`. |
| `inventory.sections` | Per section `index`, `name`, `type`, `flags`, `offset`, `size`, `kind`, `in_file`. |
| `inventory.warnings` | Anything not counted, and why. |

Names read from the file are escaped to printable ASCII (`\xNN`) before
they are printed or written (D-0077).

### Decoding (N1)

`--decode` decodes what [docs/HARDWARE_NOTES.md](HARDWARE_NOTES.md)
describes, for a blob whose compatibility string names `npu=5010`,
`elf=2.0.0` and `mi=11.13.0` (any other blob gets a refusal and nothing
decoded): every DPU invariant, DPU variant, DMA and managed barrier
descriptor field by field, the symbol tables, the relocations (each mapped
to the descriptor and register it patches) and the CMX layout (each vendor
CMX section with its section symbol's value and size). Values are the raw
bits; nothing is named or interpreted. The field tables are generated from
Intel's public register map (ADR 0064). Text output leaves out descriptor
fields that are 0 unless `--all-fields` is given. A structure that cannot
be read (a descriptor section that is not a whole number of descriptors, a
relocation outside its target, a symbol index outside its table, a wrong
entry size) is an error: exit 1 with `npu-objdump: error: <file>: decode:
<reason>`. SHAVE kernels, weights and the sections the notes do not cover
are listed as not decoded.

With `--json`, the root gains a `decode` member; the schema stays
`npu-objdump/1`, since a reader of the inventory sees no change.

| Key | Content |
|---|---|
| `decode.applied` | Whether the blob was decoded; `decode.refusal` says why not, else null. |
| `decode.tables` | `source`, `row` (the column names) and per descriptor kind `bytes` and `fields` (one row per register and field: register, register offset, register bytes, field, bit, width, type, source line). |
| `decode.cmx` | Per vendor CMX section `section`, `tile` or null, `type`, `allocated`, `symbol_value` and `symbol_size` or null. |
| `decode.symbols` | Per symbol `table`, `index`, `name`, `value`, `size`, `type`, `bind`, `shndx`, `section`. |
| `decode.relocations` | Per entry `section`, `target`, `offset`, `type`, `type_name` or null, `symbol_table`, `symbol_index`, `symbol`, `addend`, and for a descriptor target `descriptor`, `register`, `register_delta`. |
| `decode.descriptors` | Per descriptor `kind`, `section`, `section_index`, `index`, `offset`, and `fields`, keyed `register.field`. |
| `decode.not_decoded` | Per section `section` and `reason`. |
| `decode.warnings` | Values the tables do not name (an unknown relocation type) and symbols naming no section. |

## The oracle and the profile cross-check

`scripts/oracle_run.py` and `scripts/profile_crosscheck.py` drive npu-run
against OpenVINO on four reference models; `docs/BUILD.md` has the commands
and `experiments/p1/` the committed results.
