<!--
SPDX-FileCopyrightText: 2023-2026 Intel Corporation
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT AND Apache-2.0
-->

# Hardware notes: the NPU 5010 as Intel's public compiler programs it

*Diataxis type: reference.*

These notes record what the N1 phase of Option 2 (spec Section 19,
[OPTION2.md](OPTION2.md)) learned about the structures a compiled NPU 5010
blob contains, for single-layer networks: the DPU invariant and variant
descriptors, the DMA descriptors, the barriers, the CMX layout and the ELF
sections. They are the knowledge an emitter of this project's own (N3)
will need, written down and checked before anything is emitted.

## Where the facts come from, and the rules they follow

- **Only Intel's public Apache-2.0 sources at the pinned revisions.** Two
  repositories are cited, by the keys used in every row below:

  | Key | Repository | Commit |
  |---|---|---|
  | NC | `openvinotoolkit/npu_compiler` | `2504676f126743605ce9551f23d108775e32e262` |
  | NE | `openvinotoolkit/npu_compiler_elf` (in NC as `thirdparty/elf`) | `5f0cf38` |

  In NC paths, `VC` stands for `src/vpux_compiler`. A citation gives the
  path and a line or symbol at that commit. N0 built these sources on this
  laptop (ADR 0063); nothing outside them is used.
- **Blobs check a note; they never supply one.** A blob byte that the
  sources do not explain is recorded as "not explained by the public
  sources" with its location, and nothing more is inferred from it. No
  field meaning is guessed from patterns and no input is varied to see
  which bits move (the owner ruled out reverse engineering).
- **No Intel code, comment or declaration is copied.** The notes are this
  project's own words. Field and register names match Intel's identifiers
  so that a reader can find them in the source; offsets, widths and values
  are restated in this project's tables, each with its citation, and the
  generated tables restate the register map under its licence. ADR 0064
  records the licence reading.
- **Two licences.** The prose is this project's own (MIT), and the
  generated field tables between the `BEGIN GENERATED` and `END GENERATED`
  markers restate Intel's Apache-2.0 register map, so the file carries both
  licences.
- **The eleven files.** The installed compiler was built from a source that
  is not public. ADR 0063 found eleven NC files whose code differs from
  2504676: VPUIP `IR/ops/dma.cpp`, VPUIP `IR/ops/nce_cluster_task.cpp`,
  VPUIP `utils/utils.hpp`, VPU `utils/nce_invariant.cpp`, VPUASM
  `performance_metrics_utils.hpp`, `compiler.cpp`,
  `frontend/model_preprocessor.cpp`, `pipelines/compilation_options.cpp`,
  `pipelines/options_mapper.cpp`, `utils/llvm_to_binary.cpp` and
  `utils/sparsity.cpp`. A note whose source chain passes through one of
  them names it in the "Eleven files" column; such a note describes the
  public code, which may not be what Intel shipped. Stage B of N1 found
  that for all seven members the installed and self-built blobs are equal
  apart from `info.compiler.hash` (`experiments/n1/reproduce.json`), so
  for these members the difference did not reach the blob.

## Status

Every fact starts as `unchecked`, and this file was committed in that state
before any cross-check ran, so every later correction is a visible commit.
The cross-check (`scripts/n1_crosscheck.py`, results in
`experiments/n1/crosscheck.json`) then sets each status to one of:

- `checked on <members>`: the members' installed blobs were decoded by
  `npu-objdump --decode` and agree with the compiler's own view of them;
- `not exercised by these members`: no member's blob contains a case the
  note covers (for a field row: the field is zero in every descriptor of
  every member, so its position is not distinguished);
- `not explained by the public sources`: the blob holds something the
  sources do not account for; its location is recorded.

The members are the seven single-layer networks of N1, FP16 at `-O0` unless
named: `mb_conv_c64_h56_k3_f16` (conv3), `mb_conv_c24_h56_k1_f16` (conv1),
`mb_depthwise_c144_h56_s2_f16` (dw), `mb_matmul_m197_k192_n576_f16`
(matmul), `mb_elementwise_add_c64_h56_f16` (add),
`mb_pooling_max_c64_h112_k3s2_f16` (pool) and `mb_qdq_conv_per_channel_i8`
(qdq, INT8). "All seven" stands for the full list in a status.

The compiler's own view (Stage A, [OPTION2.md](OPTION2.md)) is the IR the
self-built `vpux-opt` prints for each member just before the VPUASM to
NPUReg50XX conversion, the final ELF-dialect IR, and each descriptor of the
final IR read field by field through the compiler's own generated
descriptor classes (`scripts/n1_descriptor_view/`).

After the cross-check:

- all 57 facts are `checked on all seven`. Two of them were wrong as first
  written and were corrected in their own commits, each naming its
  evidence: ELF-02 (the ELF writer adds `SHF_INFO_LINK` to relocation
  sections) and VAR-02 (`workload_odu_auto_upd` follows the IR's
  `isLastVariant` alone). The facts whose chain passes through the eleven
  files (PLAT-01, PLAT-03, ELF-04, CMX-06, VAR-05 to VAR-08 and DMA-03) are
  among them;
- of the 454 field rows, 153 are checked on at least one member and 301
  are not exercised (zero in every descriptor of every member). The offset
  and width of all 454 rows agree with the compiler's generated classes,
  exercised or not, and every set bit of every descriptor in the seven
  blobs lies in some field, so nothing is recorded as not explained by the
  public sources.

## Platform

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| PLAT-01 | The OpenVINO platform name 5010 maps to the compiler platform `NPU5010`, whose interfaces and pipelines are the `NPU50XX` family's (`InterfacesRegistry50XX`, `PipelineRegistry50XX`). | NC `VC/src/pipelines/options_mapper.cpp`:208-209; `VC/src/init/interfaces_registry.cpp`:29-30; `VC/src/init/pipelines_register.cpp`:26-28 | `options_mapper.cpp` | checked on all seven |
| PLAT-02 | The VPUIP to ELF lowering for the family runs, in order: platform info and task descriptor constraints, VPUIP to VPUMI40XX, the VPUMI subset passes, the MI version op, the VPUASM subset passes, DPU config expansion, section flags, VPUASM and VPUIPDPU to NPUReg50XX, MI version deduction, the compatibility string, alignment, op offsets, CMX symbol values, relocations, removal of empty sections. | NC `VC/src/NPU50XX/conversion/pipelines.cpp`, `buildLowerVPUIP2ELFPipeline`, 27-74 | none | checked on all seven |
| PLAT-03 | For the family, workload management is forced to `FWLM_V1_PAGES` with barrier programming `ALL_BARRIER_DMAS_SCHEDULED`; the backend strategy applies this to every compile. | NC `VC/src/NPU50XX/pipeline_options.cpp`, `setupPWLMParams50XX`, 11-44; `VC/src/NPU50XX/backend_pipeline_strategy.cpp`:37 | `compiler.cpp`, `compilation_options.cpp` (they build the options this is applied to) | checked on all seven |
| PLAT-04 | The 5010 has 3 DPU groups (tiles). | NC `VC/src/dialect/VPU/IR/attributes.cpp`:55-56 | none | checked on all seven |
| PLAT-05 | The 5010 has 2 DMA ports. | NC `VC/src/dialect/VPU/IR/attributes.cpp`:55-56 | none | checked on all seven |
| PLAT-06 | The mapped inference (MI) version a blob records is the highest version of any descriptor in it; every field of the four descriptors below carries the baseline register map version 11.13.0, so a blob holding only them records 11.13.0. | NC `VC/src/dialect/VPURegMapped/passes/deduce_dynamic_mapped_inference_version.cpp`, `safeRunOnModule`; `VC/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td`:25-27 | none | checked on all seven |

## ELF sections, symbols and relocations

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| ELF-01 | The vendor section types are `VPU_SHT_NETDESC` 0x8aaaaaaa, `PROF` 0x8aaaaaab, `CMX_METADATA` 0x8aaaaaac, `CMX_WORKSPACE` 0x8aaaaaad, `PERF_METRICS` 0x8aaaaaae, `PLATFORM_INFO` 0x8aaaaaaf, `COMPILER_HASH` 0x8aaaaab0, `DMA_SYMBOLS` 0x8aaaaab1, `COMPATIBILITY_STRING` 0x8aaaaab2, `HPI` 0x8aaaaab3; every other section uses a standard ELF type. | NE `core/include/vpux_elf/types/vpu_extensions.hpp`:209-218 | none | checked on all seven |
| ELF-02 | The vendor section flags are `VPU_SHF_JIT` 0x100000, `USERINPUT` 0x200000, `USEROUTPUT` 0x400000, `PROFOUTPUT` 0x800000, `PROC_DPU` 0x10000000, `PROC_DMA` 0x20000000, `PROC_SHAVE` 0x40000000. When it writes the file, the ELF writer also sets the standard `SHF_INFO_LINK` 0x40 on every relocation section, so a `rela.*` section's flags are the ones the compiler gave it plus 0x40 (corrected after the cross-check). | NE `vpu_extensions.hpp`:224-230; NE `core/src/writer/relocation_section.cpp`:54, `RelocationSection::finalize`, with `Section::maskFlags` in `core/src/writer/section.cpp`:75-77 and the constant in `core/include/vpux_elf/types/section_header.hpp`:47 | none | checked on all seven |
| ELF-03 | A task section is named from its parts and its list index, `<parts>.<a>.<b>`: `task.dma.a.b`, `task.dpu.invariant.a.b`, `task.dpu.variant.a.b`; barriers go to `program.managedBarrier` and the CMX task buffers to `program.metadata.cmx`. For DPU tasks `a` is the tile. | NC `VC/include/vpux/compiler/dialect/ELF/utils/utils.hpp`:106-111, 127-131; `VC/src/dialect/VPUASM/ops/dma.cpp`:27; `VC/src/dialect/VPUASM/ops/dpu.cpp`:19, 32; `VC/src/dialect/VPUASM/ops/managed_barrier.cpp`:21; `VC/src/dialect/VPUASM/ops/declare_task_buffer_op.cpp`:56 | none | checked on all seven |
| ELF-04 | In `task.dma.P.L`, `P` is the DMA port and `L` the list: 0 when the DMA reads from DDR, 1 when it reads from CMX. (This answers the question ADR 0020 left open.) | NC `VC/src/conversion/rewriters/VPUIP2VPUMI40XX/dma_rewriter.cpp`:29-35, 48-49 | VPUIP `IR/ops/dma.cpp` (the port attribute) | checked on all seven |
| ELF-05 | Relocation type numbers: `R_VPU_64` 0 (target = S + A, 64 bits), `R_VPU_64_OR` 1, `R_VPU_32` 4, `R_VPU_LO_21` 11 (low 21 bits = (S + A) masked to 21 bits), `R_VPU_LO_21_SUM` 12, `R_VPU_16_LSB_21_RSHIFT_5` 14, `R_VPU_CMX_LOCAL_RSHIFT_5` 16, `R_VPU_32_BIT_OR_B21_B26_UNSET` 17 and `R_VPU_64_BIT_OR_B21_B26_UNSET` 18 (target ORed with S + A with bits 21 to 26 cleared). | NE `vpu_extensions.hpp`:23, 27, 44, 106, 111, 121, 131, 136, 141 | none | checked on all seven |
| ELF-06 | A relocation against a symbol whose value is known at compile time (the CMX workspace and metadata symbols, CMX-02 and CMX-03) is applied by the compiler directly into the descriptor and is not emitted; only relocations against symbols the loader places (DDR sections, I/O) appear in `rela.*` sections. | NC `VC/src/dialect/ELF/utils/reloc_manager.cpp`, `RelocManager::createRelocations`, 107-123 | none | checked on all seven |
| ELF-07 | The DMA relocations are: the source address at the descriptor's `dma_src`, the destination at `dma_dst`, the next link at `dma_link_address`; a CMX buffer uses `R_VPU_64_BIT_OR_B21_B26_UNSET`, a DDR buffer `R_VPU_64`; a link uses `R_VPU_64` when the next task is in DDR (direct link) and `R_VPU_32_BIT_OR_B21_B26_UNSET` otherwise. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dma.cpp`, `NNDMAOp::getRelocationInfo`, 78-127 | none | checked on all seven |
| ELF-08 | Every DPU invariant and variant relocation is against a CMX buffer (types `R_VPU_LO_21`, `R_VPU_LO_21_SUM`, `R_VPU_16_LSB_21_RSHIFT_5` and relatives), so under ELF-06 none is emitted and no `rela.task.dpu.*` section exists. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`, `DPUInvariantOp::getRelocationInfo` 38-218, `DPUVariantOp::getRelocationInfo` 221-275 | none | checked on all seven |
| ELF-09 | The program entry symbol has the vendor type `VPU_STT_ENTRY`, equal to `STT_LOOS` (10). | NE `vpu_extensions.hpp`:203 | none | checked on all seven |
| ELF-10 | The MI version is carried in a note of type `NT_NPU_MPI_VERSION` 0xA000. | NE `vpu_extensions.hpp`:260 | none | checked on all seven |
| ELF-11 | The compatibility string has the form `compiler=<major>.<minor>;npu=<platform>;t=<tiles>;elf=<x.y.z>;mi=<x.y.z>`. | NC `VC/src/backend/export_utils.cpp`:17; `VC/src/dialect/ELF/transforms/passes/add_compatibility_string.cpp`:41-55 | none | checked on all seven |
| ELF-12 | Each tile's CMX is a logical section `buffer.CMX_NN.<tile>` of type `CMX_WORKSPACE`, and the CMX task buffers a logical section `program.metadata.cmx` of type `CMX_METADATA`; neither has bytes in the file. Each section has one `STT_SECTION` symbol; the network inputs and outputs have their own symbol tables flagged `VPU_SHF_JIT` with `USERINPUT` or `USEROUTPUT`. | NC `VC/src/dialect/ELF/transforms/passes/set_cmx_symbol_value.cpp`:71-77; NE `vpu_extensions.hpp`:211-212, 224-226 | none | checked on all seven |

### ELF writer layout (N3)

Facts the native backend's ELF writer (N3, ADR 0066) follows. They are
checked by its round trip: every Intel blob in the N0 to N3 work
directories (86 files, among them the seven N1 members, the N2 hybrids,
the N0 blob that ran and the one-tile reference of N3) is read into the
writer's model and written again, and every one comes back byte for byte.

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| ELFW-01 | The ELF header is 64 bit little endian with `EI_VERSION`, `e_version` and `e_machine` zero (`EV_NONE`, `EM_NONE`), type `ET_REL`, OS ABI and ABI version zero, no program headers. | NE `core/src/writer.cpp`, `generateELFHeader`, 164-183 | none | checked by the round trip of 86 blobs |
| ELFW-02 | Section 1 is the section name table `.strtab` and section 2 the symbol name table `.symstrtab`; `e_shstrndx` is 1. Each string table starts with a NUL and appends every non-empty name with its NUL, without sharing; an empty name is offset 0. Section names are appended in section order as each section is finalised; symbol names are appended by each symbol table's finalisation, in section order. | NE `core/src/writer.cpp`:32-34, 40-45; `core/src/writer/string_section.cpp`:15, 18-29; `core/src/writer/symbol_section.cpp`:35-52 | none | checked by the round trip of 86 blobs |
| ELFW-03 | A symbol table's entries are sorted by binding (stable), its `sh_link` is the symbol name table and its first entry is the null symbol. | NE `core/src/writer/symbol_section.cpp`:35-42 | none | checked by the round trip of 86 blobs |
| ELFW-04 | The section header table follows the ELF header at offset 64 (the header size aligned to the entry size), and the section data follows the table. Every section, in index order, moves the cursor up to its alignment; a section gets file bytes and a non-zero offset only if it is not an empty (logical) section and has data. A section's default alignment is 4. | NE `core/src/writer.cpp`:47-50, 60-77; `core/src/writer/section.cpp`:27 | none | checked by the round trip of 86 blobs |
| ELFW-05 | A logical section (`ELF.CreateLogicalSection`) is written as an empty section: it has a size and no bytes. The network inputs and outputs, `buffer.DDR.*`, `program.metadata.cmx` and `buffer.CMX_NN.*` are logical. | NC `VC/src/dialect/ELF/IR/ops/create_logical_section.cpp`:50; NE `core/src/writer.cpp`:149-152 | none | checked by the round trip of 86 blobs |
| ELFW-06 | OpenVINO hands the driver the blob's ELF padded with zeros to a 4096 byte boundary; the container record after the padding (ending in `OVNPU`) stays with the plugin. | OpenVINO 88f8c6bf `src/plugins/intel_npu/src/plugin/src/metadata.cpp`:659-668; `blob_format_importers.cpp`:278-290, 316-319 | none | from the source; the round trip keeps the bytes after the ELF unchanged |

## CMX layout

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| CMX-01 | CMX is addressed from 0x40000000. | NC `VC/include/vpux/compiler/utils/platform_resources.hpp`:20 | none | checked on all seven |
| CMX-02 | The workspace symbol of every `buffer.CMX_NN.<tile>` section has the value 0x40000000 + 0x200000 = 0x40200000 and the size of the CMX the compiler may use. | NC `VC/src/dialect/ELF/transforms/passes/set_cmx_symbol_value.cpp`:51, 54-55, 74-76 | none | checked on all seven |
| CMX-03 | The metadata symbol has the workspace address plus the offset of the reserved metadata range, and that range's size. | NC `set_cmx_symbol_value.cpp`:57-63, 71-73 | none | checked on all seven |
| CMX-04 | The compiler may use 1536 KB minus 1 KB of hardware reserve, 1571840 bytes, of each tile's CMX on the 5010. | NC `VC/include/vpux/compiler/utils/platform_resources.hpp`:22, 27; `VC/src/dialect/VPU/IR/attributes.cpp`:55-56 | none | checked on all seven |
| CMX-05 | Two reserved ranges start each tile's CMX: the SHAVE stack frames, two stacks of 7 KB plus 1 KB of scratch (15360 bytes) at offset 0, and then the 81 KB (82944 bytes) of task metadata the WLM DMAs fill. | NC `VC/src/dialect/VPU/transforms/passes/cmx_stack_frames_reserve_mem.cpp`:42-48; `VC/src/dialect/VPU/transforms/passes/cmx_metadata_reserve_mem.cpp`:41-44; `platform_resources.hpp`:21-23 | none | checked on all seven |
| CMX-06 | Profiling reserves 512 bytes for ActShave and 1024 bytes for DPU profiling. | NC `VC/include/vpux/compiler/dialect/VPUIP/utils/utils.hpp`:45, 49; `VC/src/dialect/VPU/transforms/passes/reserve_profiling_mem.cpp`, `reserveActShaveProfilingMem` and the DPU counterpart | VPUIP `utils/utils.hpp` | checked on all seven |
| CMX-07 | A tile is selected in a 32-bit address by bit 21 + tile; a DDR buffer gets no tile bits. | NC `VC/src/dialect/VPUMI40XX/utils.cpp`, `generateTileMask`, 149-159; `VC/src/dialect/VPUASM/utils.cpp`, `getTileSelectMaskForBuffer`, 78-89 | none | checked on all seven |
| CMX-08 | A DPU invariant addresses its CMX buffers tile-locally: `R_VPU_LO_21` keeps the low 21 bits of workspace symbol plus offset, and since the symbol is 0x40200000 (CMX-02) the field holds the buffer's offset in the tile's CMX. | NE `vpu_extensions.hpp`:103-106; NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`:50-76 | none | checked on all seven |
| CMX-09 | Under FWLM the DPU descriptors are stored in DDR (`task.dpu.*` sections) and copied by DMA into the CMX metadata range before they run; the DPU cannot read DDR. | NC `VC/src/dialect/VPUASM/ops/dpu.cpp`:12-16, 25-28 | none | checked on all seven |

## Barriers

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| BAR-01 | `program.managedBarrier` holds one 24-byte `VpuTaskBarrierMap` per barrier configuration, in task order. | NC `VC/src/dialect/VPUASM/ops/managed_barrier.cpp`:21; `types.td`, `VpuTaskBarrierMap` | none | checked on all seven |
| BAR-02 | A barrier entry records the next configuration that reuses the same physical barrier (`tb_next_same_id`, all ones when none), the producer and consumer counts, the physical id (`tb_real_id`), and the work item index and enqueue count when the barrier enqueues a work item (else 0). | NC `VC/src/conversion/rewriters/VPUASM2NPUReg50XX/managed_barrier_rewriter.cpp`:24-41 | none | checked on all seven |
| BAR-03 | A task names barriers by masks: barrier `b` below 64 is bit `b` of the low mask, 64 to 127 is bit `b - 64` of the high mask. | NC `VC/src/dialect/VPUMI40XX/utils.cpp`, `computeMaskHi` 17-27, `computeMaskLo` 29-39 | none | checked on all seven |
| BAR-04 | A DMA waits on the barriers in `dma_barrier_cons_mask_*` and signals those in `dma_barrier_prod_mask_*`; its `start_after_` and `clean_after_` are the task's schedule values. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/composers/dma_composer.cpp`:309-315 | none | checked on all seven |
| BAR-05 | A DPU invariant waits on `barriers_wait_mask_*` and signals `barriers_post_mask_*`, with `start_after_` and `clean_after_`; `group_` and `mask_` hold the wait mask reduced to one 8-barrier group (group number from 1, both 0 when the waits span more than one group). | NC `VC/include/vpux/compiler/NPU40XX/dialect/VPUIPDPU/lower_to_registers.hpp`, `lowerToRegBarrierCfgOpWithDPUInvariantParent`, 737-769; `VC/src/dialect/ELF/utils/utils.cpp`, `reduceWaitMaskTo8bit`, 189-205 | none | checked on all seven |
| BAR-06 | A DPU variant carries the wait mask (`cbarrier_*`) only if it is its invariant's first variant and the signal mask (`pbarrier_*`) only if it is the last. | NC `lower_to_registers.hpp`, `lowerToRegBarrierCfgOpWithDPUVariantParent`, 1006-1042 | none | checked on all seven |

## DPU invariant

The field layout is the generated table [below](#generated-dpu-invariant).

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| INV-01 | `kernel_x` and `kernel_y` are the kernel size. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUKernelOp`, 174-178; `VC/src/conversion/rewriters/VPUIPDPU2NPUReg50XX/dpu_invariant_rewriter.cpp`:106 | none | checked on all seven |
| INV-02 | `stride` is the X stride minus 1; `stride_y` (Y stride minus 1) and `stride_y_en` are set only when the strides differ. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUStrideOp`, 187-196 | none | checked on all seven |
| INV-03 | `tensor_size_x`, `_y` and `_z` are the input activation's W, H and C. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUInActivationsOp`, 207-222; `VC/include/vpux/compiler/NPU50XX/dialect/VPUIPDPU/lower_to_registers.hpp`:77-93 | none | checked on all seven |
| INV-04 | `te_dim_x`, `_y` and `_z` are the output tensor's size minus 1 in each dimension. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegODUOutTensorSizeOp`, 633-639 | none | checked on all seven |
| INV-05 | `nvar_tag` is the invariant's index plus 1, and `variant_count_` the number of variants in its group. | NC `dpu_invariant_rewriter.cpp`:74-79 | none | checked on all seven |
| INV-06 | Every invariant starts from fixed values: `cmx_slice0_low_addr` to `cmx_slice3_low_addr` 0x4000000 and `cmx_slice_size` 0x18000. | NC `dpu_invariant_rewriter.cpp`:38-42 | none | checked on all seven |
| INV-07 | When the invariant has an output configuration, `wcb_bypass` is 0, `addr_format_sel` 1, `rst_ctxt` 1 and `base_offset_a` 0x200. | NC `dpu_invariant_rewriter.cpp`:225-241 | none | checked on all seven |
| INV-08 | `act_offset1` to `act_offset3`, and `act_offset0` unless the task is elementwise, hold the input activation's offset in its tile's CMX (CMX-08); for an elementwise task `tensor_start` holds that offset shifted right by 4 (`R_VPU_LO_21_RSHIFT_4`). | NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`:50-76; NE `vpu_extensions.hpp`:126 | none | checked on all seven |

## DPU variant

The field layout is the generated table [below](#generated-dpu-variant).

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| VAR-01 | `var_tag` is the variant's task index modulo 65535, plus 1. | NC `VC/src/conversion/rewriters/VPUIPDPU2NPUReg50XX/dpu_variant_rewriter.cpp`:39-44 | none | checked on all seven |
| VAR-02 | Every variant has `workload_start_odu`, `workload_start_idu`, `workload_idu_auto_upd_0`, `wt_swizzle_sel` and `noc_clk_en` set and `workload_prm_sel` clear; `invar_lptr_force` is set for the group's first variant. `workload_odu_auto_upd` is set exactly when the VPUIPDPU IR marks the variant `isLastVariant`, which the lowering does only for the last variant of a group of more than one, so the single variant of a one-variant group has it clear (unlike the signal mask of BAR-06; corrected after the cross-check). | NC `dpu_variant_rewriter.cpp`:45-52, 65-66; `VC/src/dialect/VPUIPDPU/passes/rewriters/dpu_variant_rewriter.cpp`:69 | none | checked on all seven |
| VAR-03 | `invariant_index_` is the index of the variant's invariant, and bits 21 to 26 of `invariant_` select that invariant's tile (CMX-07); the rest of `invariant_` is the invariant's CMX address, applied in place (ELF-06). | NC `dpu_variant_rewriter.cpp`:60-64; `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`:248-255 | none | checked on all seven |
| VAR-04 | `invar_ptr` holds the invariant's CMX address masked to 21 bits and shifted right by 5 (`R_VPU_16_LSB_21_RSHIFT_5`, applied in place). | NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`:256-260; NE `vpu_extensions.hpp`:121 | none | checked on all seven |
| VAR-05 | `workload_start_x/_y/_z` and `workload_size_x/_y/_z` are the start and size of the variant's IDU workload, the Z size rounded up to 16. The IDU workload is the input the variant reads, not its output: the input columns, rows and channels its output subtensor needs (PLAN-22). (Made precise in N4-C, D-0113: "the workload's start and size" read as the output's, and the program writer wrote the output's; N1 checked the note against the compiler's `IDUWorkloadSet`, which holds the input range, so the status stands.) | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUWorkloadSetOp`, 800-811; `VC/src/NPU50XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/expand_dpu_config_variant_idu.cpp`:118-124 (built from the variant's input start and end); `VC/src/NPU40XX/dialect/VPUIPDPU/transforms/passes/expand_dpu_config/expand_dpu_config_variant_idu.cpp`:16-22 | `nce_cluster_task.cpp` (the workloads) | checked on all seven |
| VAR-06 | `pad_count_up/_left/_down/_right` are the workload's padding: the pads its input range uses, which are the layer's pads clipped to what the range reaches (PLAN-22; made precise in N4-C, D-0113). | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUPaddingOp`, 821-826; `VC/src/core/tiling.cpp`:1193-1215 (`backInferPadsTile`); `VC/src/dialect/VPU/utils/workload_split_utils.cpp`:233-236 | `nce_cluster_task.cpp` (the workloads) | checked on all seven |
| VAR-07 | `weight_size` is the workload's weight size and `weight_num` its weight count rounded up to 16. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegIDUWeightSetOp`, 836-843; `VC/include/vpux/compiler/dialect/VPU/utils/nce_invariant.hpp`:35 | `nce_cluster_task.cpp` (the workloads) | checked on all seven |
| VAR-08 | `te_beg_x/_y/_z` and `te_end_x/_y/_z` are the output subtensor's first and last coordinates. | NC `lower_to_registers.hpp` (NPU40XX), `lowerToRegODUOutSubtensorOp`, 857-864 | `nce_cluster_task.cpp` (the workloads) | checked on all seven |
| VAR-09 | `next_sram_job_valid` is set exactly when the variant links to a next one. | NC `dpu_variant_rewriter.cpp`:69-71 | none | checked on all seven |

## DMA

The field layout is the generated table [below](#generated-dma).

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| DMA-01 | Every DMA has `barrier_en` 1, `atp_en` 1, both burst lengths 15, `arb_qos` 255 and `hwp_id_en` 1; `hwp_skip` is 1 when no profiling id is given. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/composers/dma_composer.cpp`:233, 272-281 | none | checked on all seven |
| DMA-02 | `ord` is 1 unless the DMA is marked out of order. | NC `dma_composer.cpp`:234, 278 | none | checked on all seven |
| DMA-03 | For a DMA described by a descriptor attribute, `num_dim` is 2 when it has more than one plane, 0 when source and destination are both contiguous (width equal to stride), and 1 otherwise. | NC `VC/src/dialect/VPUASM/dma_transaction.cpp`, `getDMATransactionConfigFromDescriptorAttr`, 42-50; `dma_composer.cpp`:272 | VPUIP `IR/ops/dma.cpp`, VPUIP `utils/utils.hpp` (the descriptor) | checked on all seven |
| DMA-04 | Bits 21 to 26 of `dma_src` select the source buffer's tile when it is a CMX buffer and are 0 otherwise; the CMX address itself is applied in place (ELF-06, ELF-07). | NC `dma_composer.cpp`:201-214, 307; `VC/src/dialect/VPUASM/utils.cpp`:78-85 | none | checked on all seven |
| DMA-05 | Bits 21 to 26 of `dma_dst` select the tiles listed in the DMA's tile indexes (a broadcast when more than one), unless the destination is a hardware register, whose absolute address is used. | NC `dma_composer.cpp`:216-231, 308 | none | checked on all seven |
| DMA-06 | `dma_link_address` carries the tile bits of the next DMA's task buffer; the address itself comes from a relocation (ELF-07). | NC `dma_composer.cpp`:236-246, 313 | none | checked on all seven |
| DMA-07 | `memset_en` is set for a DMA that moves nothing (a synchronisation DMA, source width 0). | NC `dma_composer.cpp`:360-367 | none | checked on all seven |

## Program structures (N3)

The four program structures N3 added to the generated tables (work item,
mapped inference, managed mapped inference, NN runtime configuration). Their
field rows are [generated](#generated-work-item) like the others; the
cross-check of `scripts/n3_reference.py` read every one of them in the N3
one-tile reference through Intel's generated classes and found every field
equal to npu-objdump's (`experiments/n3/reference-compile.json`).

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| PRG-01 | The work items go to `program.workItem` (one 64 byte `WorkItem` each) and the NN runtime configuration to `program.nnrt_config` (one 112 byte `VpuNNRTConfig`). | NC `VC/src/dialect/VPUASM/ops/work_item.cpp`:20; `VC/src/dialect/VPUASM/ops/nnrt_config.cpp`:20; `types.td`, `WorkItem` and `VpuNNRTConfig` | none | checked on the N3 one-tile reference |
| PRG-02 | The mapped inference (1728 bytes) and the managed mapped inference (704 bytes) share the section `program.mapped_inference`, the mapped inference first. | NC `VC/src/dialect/VPUASM/ops/mapped_inference.cpp`:20; `VC/src/dialect/VPUASM/ops/mapped_inference_managed.cpp`:20; `types.td`, `VpuMappedInference`, `VpuManagedMappedInference` | none | checked on the N3 one-tile reference |

## Program plan for one convolution on one tile (N3)

Facts the native emitter (N3, ADR 0066) follows beyond the ones above, for
the layer it covers on one tile. The plan itself (which tasks, in which
order, with which barriers and buffers) is the one the self-built compiler
prints for `mb_conv_c64_h56_k3_f16` with one DPU group
(`experiments/n3/reference-compile.json`); the values below are the rules
that fill it. A fact is checked when the emitter's blob, written by it,
equals Intel's one-tile reference in the places it governs
(`experiments/n3/comparison.json`: every decoded field, symbol, relocation
and section byte equal outside `perf.metrics` ticks and activity factor
and `info.compiler.hash`).

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| PLAN-01 | The 5010's hardware FIFOs: the DPU FIFO of tile `t` at 0x2F000000 + 0x20 `t`, eight SHAVE FIFOs from 0x2F00C000 in steps of 0x20, and the barrier FIFO at 0x2F010000. A DMA writing one of them uses the absolute address (DMA-05). | NC `VC/src/NPU50XX/dialect/VPU/impl/wlm_register_config.cpp`:12, 19, 24; passed to the pipeline by `VC/src/dialect/VPU/transforms/passes/setup_npu_constraint.cpp`:157-167 | none | checked on the N3 one-tile reference |
| PLAN-02 | The 5010 has 16 physical barriers per tile and uses a barrier FIFO depth of 4. One DMA programs every physical barrier of the program: it copies one 32-bit configuration word per FIFO entry (16 bytes a barrier) from the constant section to the barrier FIFO, each barrier's 16 bytes to its own 32 byte slot (`getBarrierFifoAddr`). | NC `VC/src/dialect/VPU/IR/attributes.cpp`:55-56; `wlm_register_config.cpp`:13-15; `VC/src/dialect/VPUMI40XX/passes/add_barrier_configuration_ops.cpp`:100-119, 136-160 | none | checked on the N3 one-tile reference |
| PLAN-03 | A barrier configuration word holds the producer count in bits 0 to 7, the producer interrupt in 8 to 15, the consumer count in 16 to 23 and the consumer interrupt in 24 to 31. With `ALL_BARRIER_DMAS_SCHEDULED` no interrupt is set except the final barrier's producer interrupt, and the final barrier counts one consumer more than the tasks that wait on it (the runtime), as every architecture but NPU60XX requires. | NC `add_barrier_configuration_ops.cpp`:52-62, 66-70; `VC/src/dialect/config/utils/config_option_utils.cpp`:284-292 | none | checked on the N3 one-tile reference |
| PLAN-04 | A task's descriptors are copied from their DDR section into the CMX metadata range by fetch DMAs before it runs, a group of tasks at a time; the slot of a task in the range is fixed by its type, tile and index, the tasks of a group placed at the end of the group's half. | NC `VC/src/dialect/VPUMI40XX/passes/unroll_fetch_task_ops.cpp`; `VC/src/dialect/VPUMI40XX/passes/resolve_WLM_task_locations.cpp`:35-135 | none | checked on the N3 one-tile reference |
| PLAN-05 | A DPU task group starts when an enqueue DMA writes one 32-bit word to its tile's DPU FIFO: the CMX address of the group's first variant, offset into the metadata range plus the range's offset, shifted right by 5. | NC `VC/src/dialect/VPUMI40XX/passes/update_enqueue_dma_input_and_output.cpp`:102-113, 158-170 | none | checked on the N3 one-tile reference |
| PLAN-06 | An FP16 convolution's weight table has one 16 byte entry per output channel: the CMX address of the channel's weights, the sparsity pointer 0xFFFFFF of a dense operation, the scale 1.0 and the bias, both as 32-bit floats. The table and the weights are fused into one constant and placed together. | NC `VC/src/dialect/const/attributes/relocate_weights_table.cpp`; `VC/src/dialect/VPUIP/transforms/passes/patch_weights_table.cpp`; `VC/include/vpux/compiler/dialect/VPU/utils/nce_sparsity.hpp`:31; `VC/src/NPU50XX/dialect/VPU/impl/nce_sparsity_converters.cpp`; `VC/src/dialect/VPU/transforms/passes/fuse_constants.cpp` | none | checked on the N3 one-tile reference |
| PLAN-07 | An NCHW FP16 input whose H*W is a multiple of 16 is made NHWC on the DPU by an NCE permute: the input viewed as a 16 channel tensor, added to itself as an elementwise task with the PPE scale halved, written in the permuted order. | NC `VC/src/dialect/IE/transforms/passes/adjust_input_shape.cpp`:1252-1282; `VC/src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp`:574-579; `VC/src/conversion/passes/VPU2VPUIP/bufferize_vpu_nce_ops_interface.cpp`:979-1059 | none | checked on the N3 one-tile reference |
| PLAN-08 | An output whose innermost dimension in memory is not a multiple of the channel alignment (16 for FP16) is written super-dense. | NC `VC/src/dialect/VPU/utils/nce_sparsity.cpp`:443-451 | VPU `utils/nce_invariant.cpp` (the alignment) | checked on the N3 one-tile reference |
| PLAN-09 | A relocation whose symbol has a value at compile time (ELF-06) is applied by its type's formula: `R_VPU_LO_21` keeps the low 21 bits of symbol plus addend, `R_VPU_LO_21_RSHIFT_4` shifts them right by 4, `R_VPU_LO_21_SUM` adds them to the field, `R_VPU_64_BIT_OR_B21_B26_UNSET` ORs the value with bits 21 to 26 cleared, and the `R_VPU_16_LSB_21_RSHIFT_5` family keeps 16 bits of the address shifted right by 5, placed at 0, at 16 or at a custom shift. | NE `core/include/vpux_elf/types/vpu_extensions.hpp`; NC `VC/include/vpux/compiler/dialect/ELF/utils/relocation_functions.hpp` | none | checked on the N3 one-tile reference |
| PLAN-10 | `perf.metrics` is one 320 byte `VpuPerformanceMetrics`: the frequency base and step and the bandwidth base and step (5010: 1000 and 250 MHz, 2000 and 100 MB/s), a 5 by 5 table of ticks, a 5 by 5 table of scalability and the activity factor. Without an inference time the ticks are 0 and the activity factor takes its default. | NE `3rdparty/nnrt/details/api/vpu_pwrmgr_api.h`:32-46; NC `VC/include/vpux/compiler/dialect/VPUASM/performance_metrics_utils.hpp`; `VC/src/dialect/VPU/utils/performance_metrics.cpp`; `VC/include/vpux/compiler/NPU50XX/dialect/config/constraints.hpp`:15-17 | VPUASM `performance_metrics_utils.hpp` | the frequency, bandwidth and scalability tables checked on the N3 one-tile reference; Intel's ticks and activity factor come from its cost model and are not written by the emitter |
| PLAN-11 | Whether a DMA is split across the two DMA ports is decided by the compiler's cost model: a DMA becomes a split candidate when the inference simulator finds idle time on the other port that fits the split DMA's cost. No public rule gives the outcome without the cost model. | NC `VC/src/dialect/VPUIP/transforms/passes/detect_dma_split_candidate.cpp`:290-296; `VC/src/dialect/VPUIP/transforms/passes/split_dma_to_balance_load.cpp`:372-395 | none | the N3 one-tile reference splits its input and output; three smaller layers do not (`experiments/n3/comparison.json`) |

Facts N4 (ADR 0067) adds, for a small network on one tile and for a layer
or network split over the 5010's three tiles. N4's plans are its own (a
height split with overlapping input bands, each tile independent), not
Intel's, so a fact here is checked when Intel's reference blobs hold the
same value where they use the same rule (`experiments/n4/reference.json`
records how the references were made; `experiments/n4/comparison.json`
compares). Facts that only the device can confirm say so.

| ID | Fact | Source | Eleven files | Status |
|---|---|---|---|---|
| PLAN-12 | Several DPU tasks of a tile form one task group: every variant has `invar_lptr_force` 1 (it is its invariant's first variant), each but the last sets `next_sram_job_valid` and links to the next variant (`var_cfg`), and the group's tasks take the last slots of the first half of the tile's metadata range, one offset tracker per tile, so every tile uses the same slots. One fetch DMA per task type copies a tile's group to that tile's metadata range, and one enqueue DMA per tile starts it. | NC `VC/src/conversion/rewriters/VPUIPDPU2NPUReg50XX/dpu_variant_rewriter.cpp`:58-71; `VC/src/dialect/VPUMI40XX/passes/resolve_WLM_task_locations.cpp`:62-83, 124-130 | none | the slots and the chained variants checked on Intel's one-tile network reference (four tasks) and three-tile layer reference |
| PLAN-13 | A ReLU after an FP16 convolution is the PPE's leaky ReLU (`LRELU`) with slope -0.0, so that a zeroed value is +0.0, and a low clamp of 0.0; the PPE writes the slope to `ppe_fp_prelu` with `ppe_fp_prelu_en` 1 and the clamps to `ppe_fp_scale_lclamp` and `ppe_fp_scale_hclamp`. | NC `VC/src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp`:293-316; `VC/include/vpux/compiler/NPU50XX/dialect/VPUIPDPU/lower_to_registers.hpp`:333-351 | none | checked on Intel's one-tile network reference (its ReLU tasks hold low clamp 0) |
| PLAN-14 | The PPE adds the bias before it scales: an FP16 convolution's output is (accumulator + bias) times scale, the bias and scale read per channel from the weight table when `ppe_fp_scale_override` is 0. A per-channel multiply that follows the bias add can therefore be the table's scale. | NC `VC/src/NPU50XX/dialect/VPU/impl/ppe_factory.cpp`:105; `lower_to_registers.hpp`:296-309 (`PPEFpScaleMult` with a table) | none | not checked on a blob: Intel's reference folds the multiply into the weights instead; the device run checks the output |
| PLAN-15 | An elementwise add of two FP16 tensors reads the first through `tensor_start` and `act_offset1` to `act_offset3` and the second through the variant's `weight_start`, with no weight table and `elop_scale_a` and `elop_scale_b` 1; its PPE has the static scale 1.0 and bias 0 (`ppe_fp_scale_override` 1). Writing FP32 sets the ODU's `dtype` to `ODU_DTYPE_32BIT` (5) and the PPE's `ppe_fp_convert` to NONE (0), which writes no FP16 clamp. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dpu.cpp`:56-75, 114-120, 238-244 (the relocations); `VC/src/dialect/VPUIPDPU/passes/rewriters/utils.cpp`:186-202; `VC/tblgen/vpux/compiler/dialect/VPUIPDPU/attributes.td`:186-196; `VC/include/vpux/compiler/NPU40XX/dialect/VPUIPDPU/lower_to_registers.hpp`:515-519 | none | checked on Intel's one-tile network reference (its last task: an FP32 elementwise add) |
| PLAN-16 | A DMA converts FP32 to FP16 when its source and destination element types are f32 and f16: `conversion_cfg` is `DMA_DATA_CONV_FP32_FP16` (3) and the destination is half the source's length. | NC `VC/src/NPU50XX/dialect/NPUReg50XX/composers/dma_composer.cpp`:43-58, 345-354; `VC/include/vpux/compiler/NPU40XX/dialect/NPUReg40XX/firmware_headers/details/api/vpu_dma_hw_40xx.h`:118-119 | none | checked on Intel's network references (one conversion DMA each) |
| PLAN-17 | A data DMA's transfer is its memref pattern with contiguous dimensions merged: a band of rows of every channel of an NCHW tensor is `width` = the band's bytes per channel, `dim_size_1` = channels - 1 and `stride_1` = the channel's bytes in the whole tensor, on the strided side; the contiguous side is one dimension of the whole length; `num_dim` is the larger rank less one. | NC `VC/src/utils/dma_transaction_utils.cpp`:115-175 (`reduceDimsForDma`); `VC/src/dialect/VPUASM/dma_transaction.cpp`:84-138 | none | checked on Intel's three-tile layer reference (its input bands) |
| PLAN-18 | A program of `T` tiles has 16 `T` physical barriers (`MAX_BARRIERS_PER_TILE_16`, `DPU_GROUPS_3` on the 5010); the barrier programming DMA writes all of them (PLAN-02), so 16 `T` configuration words of 16 bytes, and `MMI_barrier_configuration_stride` is the configurations per physical barrier, rounded down. | NC `VC/src/dialect/VPUIP/utils/utils.cpp`:99-113; `VC/src/dialect/VPU/IR/attributes.cpp`:54-60; `add_barrier_configuration_ops.cpp` | none | checked on Intel's three-tile references (768 bytes programmed, stride 0) |
| PLAN-19 | The program-level values of `T` tiles: `MMI_dpu_used` is `(1 << T) - 1`; `MMI_dma_from_ddr_used` and `MMI_dma_from_cmx_used` are the same fill of the number of DMA ports with DMAs of that source; the NN runtime has two stacks per tile at the same tile-local addresses (0x40001C00 and 0x40003800); the mapped inference has a DPU invariant and variant count and address per tile; the metadata's `nn_slice_count_` is `T`; the compatibility string carries `t=T`; and every tile's working CMX is its own `buffer.CMX_NN.t` section, all with the same symbol value. | NC `VC/src/conversion/rewriters/VPUMI40XX2VPUASM/mapped_inference_rewriter.cpp`:229-248; `VC/src/dialect/VPUASM/utils.cpp`:136-147, 149-199; `VC/src/dialect/ELF/transforms/passes/add_compatibility_string.cpp`:48-51 | none | checked on Intel's three-tile references |
| PLAN-20 | A layer split over height gives each tile a band of output rows; with a stride of 1 the band's input rows are the output rows widened by the kernel's halo (`pads_begin` above, `kernel - 1 - pads_begin` below), clipped to the tensor, and the band's pads are the layer's pads only at the tensor's edges. Each tile then computes its band alone. Intel's split of a segmented shape gives each tile but the last `ceil(rows / T)` rows and the last the remainder; N4's writer takes it where every band fits the views its plan needs (the NCE permute's and the elementwise add's: a band's rows times the width a multiple of 16) and otherwise searches its own (the largest band as small as it can be, then the lexicographically smallest heights), which is the writer's choice, not a rule of Intel's. | NC `VC/src/dialect/VPU/utils/overlap_distribution_utils.cpp`:497-670 (`getActivationOverlappedParams`, the overlapped input of a split over height); `VC/src/dialect/VPU/IR/attributes.cpp`:600-627 (`splitSegmentedShape`, the band sizes) | none | checked on the device by N4-C's second attended run (`experiments/n4/device-run-2.json`): the writer's bands give the installed blob's outputs bit for bit for `mb_conv_c64_h56_k3_f16` and the one-tile network's for `resnet_block` (in N4-C's first run the first three-tile blob lost the device through D-0113, PLAN-22); Intel's three-tile references split differently (a flat split of the permute's view, DDR spills and halo regions written to the neighbouring tiles). The writer's bands: `resnet_block` 2, 2, 4 (in the segmented 3, 3, 2 the first band reads 5 input rows of 8); `mb_conv_c64_h56_k3_f16` 19, 18, 19 (in the segmented 19, 19, 18 the second band reads 21 input rows of 56) |
| PLAN-21 | A relocation section is created the first time an op of its target section relocates against its symbol table, the ops visited in order and a DMA's relocations made input first, then output, then link; so the relocation sections of a program follow the first use of each pair of target section and symbol table. | NC `VC/src/dialect/ELF/utils/reloc_manager.cpp`:41-75 (`getRelocationSection`); `VC/src/NPU50XX/dialect/NPUReg50XX/ops/dma.cpp`:90-125 | none | checked on N3's one-tile reference (equal order); in Intel's N4 references the order differs from the writer's where the plans differ (the first DMA of a list 1 writes a DDR spill there and the network's output in the writer's plan) |
| PLAN-22 | A variant's IDU workload (VAR-05) is the input range its output range needs, per spatial axis with kernel `k`, stride `s` and the layer's pads `p_before` and `p_after`: from `out_begin * s - p_before` to `(out_end - 1) * s + k - p_before`, clipped to the input; the variant's pads (VAR-06) are what the clipping cut off, at most the layer's. So along x and y the workload size is `(o - 1) * s + k - pad_before - pad_after` for an output extent `o` and the variant's own pads. A convolution reads all its input channels; an elementwise add its input channels (its output's where it cannot pad the output and the two differ); an NCE permute its output channels, at most the input's. On a tile that computes a band of output rows from its own input band (PLAN-20) the workload is the whole band, two rows more than the output band for a 3x3 kernel, less the pads it uses at the tensor's edges. | NC `VC/src/core/tiling.cpp`:2293-2330 (`inputForOutputDim`); `VC/src/dialect/VPU/transforms/passes/compute_nce_ops_input_workload.cpp`:55-90 (the channels), 252-318 (`computeInputWorkload`); `VC/src/core/tiling.cpp`:1193-1215 (`backInferPadsTile`) | none | checked on the 32 Intel blob files of N1 to N4 by `scripts/n4_validate.py` (`idu_workloads`, `experiments/n4/validator.json`); broken by N4's writer on three tiles, which lost the device in N4-C (D-0113), and fixed; the fixed blobs, which differ from the failed ones in these fields only, ran on the device with the right outputs (N4-C's second attended run) |

## Outside these notes

These are inventoried by `npu-objdump` and not decoded in N1:

- **Opaque by rule:** SHAVE kernel code and data (none of the seven members
  has a SHAVE task), the driver and the firmware. Never disassembled or
  decoded.
- **Weights and constants** (`buffer.Constant.*`): data, not structure.
- **Not in the spec's N1 list:** `MetadataSection` (the network description
  for the plugin), `program.mapped_inference`, `program.workItem`,
  `program.nnrt_config`, `meta.PlatformInfo`, `perf.metrics` (built from
  VPUASM `performance_metrics_utils.hpp`, one of the eleven files) and
  `info.compiler.hash`. Their relocations and symbols are decoded with the
  rest of the ELF structure (ELF-05 to ELF-07); their contents are not.
- **Features the members do not use:** sparsity (built with
  `utils/sparsity.cpp`, one of the eleven files), activation compression,
  gather DMAs, halo regions, palletised weights and profiling. Their
  fields are in the tables and are decoded as raw values like every other
  field; whether a status says more depends on the cross-check.

## Generated field tables

Generated by `scripts/n1_register_tables.py` from NC
`VC/tblgen/vpux/compiler/NPU50XX/dialect/NPUReg50XX/types.td` at 2504676;
the same rows are compiled into `npu-objdump` as
`lib/ObjDump/NPU5010Registers.inc`. One row per (register, field): the
register's byte offset in the descriptor and byte size, the field's bit
range inside the register (bit 0 is the least significant bit of the
register read little endian), the field's data type, the line of the
register's declaration, and the status. All fields here have the baseline
MI version 11.13.0 unless the type column says otherwise. Some registers
share an offset: the source declares them as alternative views of the same
bytes (for example `dma_width` and `dma_remote_width_fetch`); both are
listed and both are decoded.

Fields that are not set by any member are `not exercised by these members`
even when the decoder agrees on them, because a zero does not tell one bit
position from another.

### Generated: DPU invariant

`DpuInvariantRegister`, 352 bytes.

<!-- BEGIN GENERATED dpu_invariant -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| INV-F001 | `cmx_slice0_low_addr` | 0x000 | 4 | `cmx_slice0_low_addr` | 31:0 | UINT | 46 | checked on all seven |
| INV-F002 | `cmx_slice1_low_addr` | 0x004 | 4 | `cmx_slice1_low_addr` | 31:0 | UINT | 50 | checked on all seven |
| INV-F003 | `cmx_slice2_low_addr` | 0x008 | 4 | `cmx_slice2_low_addr` | 31:0 | UINT | 54 | checked on all seven |
| INV-F004 | `cmx_slice3_low_addr` | 0x00C | 4 | `cmx_slice3_low_addr` | 31:0 | UINT | 58 | checked on all seven |
| INV-F005 | `cmx_slice_size` | 0x010 | 4 | `cmx_slice_size` | 31:0 | UINT | 62 | checked on all seven |
| INV-F006 | `se_addr` | 0x014 | 4 | `se_addr` | 31:0 | UINT | 66 | not exercised by these members |
| INV-F007 | `sparsity_addr` | 0x018 | 4 | `sparsity_addr` | 31:0 | UINT | 70 | not exercised by these members |
| INV-F008 | `se_size` | 0x01C | 4 | `se_size` | 31:0 | UINT | 74 | not exercised by these members |
| INV-F009 | `z_config` | 0x020 | 4 | `se_z_split` | 3:0 | UINT | 83 | not exercised by these members |
| INV-F010 | `z_config` | 0x020 | 4 | `num_ses_in_z_dir` | 12:4 | UINT | 83 | not exercised by these members |
| INV-F011 | `z_config` | 0x020 | 4 | `cm_sp_pattern` | 28:13 | UINT | 83 | not exercised by these members |
| INV-F012 | `z_config` | 0x020 | 4 | `npo2_se_z_split_en` | 29 | UINT | 83 | not exercised by these members |
| INV-F013 | `z_config` | 0x020 | 4 | `reserved` | 30 | UINT | 83 | not exercised by these members |
| INV-F014 | `z_config` | 0x020 | 4 | `addr_format_sel` | 31 | UINT | 83 | checked on all seven |
| INV-F015 | `kernel_pad_cfg` | 0x024 | 4 | `mpe_assign` | 0 | UINT | 106 | not exercised by these members |
| INV-F016 | `kernel_pad_cfg` | 0x024 | 4 | `pad_right_en` | 1 | UINT | 106 | not exercised by these members |
| INV-F017 | `kernel_pad_cfg` | 0x024 | 4 | `pad_left_en` | 2 | UINT | 106 | not exercised by these members |
| INV-F018 | `kernel_pad_cfg` | 0x024 | 4 | `pad_bottom_en` | 3 | UINT | 106 | not exercised by these members |
| INV-F019 | `kernel_pad_cfg` | 0x024 | 4 | `pad_top_en` | 4 | UINT | 106 | not exercised by these members |
| INV-F020 | `kernel_pad_cfg` | 0x024 | 4 | `kernel_y` | 8:5 | UINT | 106 | checked on all seven |
| INV-F021 | `kernel_pad_cfg` | 0x024 | 4 | `kernel_x` | 12:9 | UINT | 106 | checked on all seven |
| INV-F022 | `kernel_pad_cfg` | 0x024 | 4 | `wt_plt_cfg` | 14:13 | UINT | 106 | not exercised by these members |
| INV-F023 | `kernel_pad_cfg` | 0x024 | 4 | `act_dense` | 15 | UINT | 106 | checked on all seven |
| INV-F024 | `kernel_pad_cfg` | 0x024 | 4 | `wt_dense` | 16 | UINT | 106 | checked on all seven |
| INV-F025 | `kernel_pad_cfg` | 0x024 | 4 | `stride_y_en` | 17 | UINT | 106 | not exercised by these members |
| INV-F026 | `kernel_pad_cfg` | 0x024 | 4 | `stride_y` | 20:18 | UINT | 106 | not exercised by these members |
| INV-F027 | `kernel_pad_cfg` | 0x024 | 4 | `dynamic_bw_en` | 21 | UINT | 106 | checked on all seven |
| INV-F028 | `kernel_pad_cfg` | 0x024 | 4 | `dw_wt_sp_ins` | 22 | UINT | 106 | checked on dw, pool |
| INV-F029 | `kernel_pad_cfg` | 0x024 | 4 | `layer1_wt_sp_ins` | 23 | UINT | 106 | not exercised by these members |
| INV-F030 | `kernel_pad_cfg` | 0x024 | 4 | `layer1_cmp_en` | 24 | UINT | 106 | not exercised by these members |
| INV-F031 | `kernel_pad_cfg` | 0x024 | 4 | `pool_opt_en` | 25 | UINT | 106 | not exercised by these members |
| INV-F032 | `kernel_pad_cfg` | 0x024 | 4 | `sp_se_tbl_segment` | 29 | UINT | 106 | not exercised by these members |
| INV-F033 | `kernel_pad_cfg` | 0x024 | 4 | `rst_ctxt` | 30 | UINT | 106 | checked on all seven |
| INV-F034 | `tensor_size0` | 0x028 | 4 | `tensor_size_x` | 13:0 | UINT | 114 | checked on all seven |
| INV-F035 | `tensor_size0` | 0x028 | 4 | `tensor_size_y` | 27:14 | UINT | 114 | checked on all seven |
| INV-F036 | `tensor_size1` | 0x02C | 4 | `tensor_size_z` | 13:0 | UINT | 121 | checked on all seven |
| INV-F037 | `tensor_size1` | 0x02C | 4 | `npo2_se_size` | 22:14 | UINT | 121 | not exercised by these members |
| INV-F038 | `tensor_size1` | 0x02C | 4 | `tensor_cmp_size` | 26:23 | UINT | 121 | not exercised by these members |
| INV-F039 | `tensor_size1` | 0x02C | 4 | `tensor_cmp_offset` | 30:27 | UINT | 121 | not exercised by these members |
| INV-F040 | `tensor_start` | 0x030 | 4 | `tensor_start` | 31:0 | UINT | 125 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F041 | `tensor_mode` | 0x034 | 4 | `wmode` | 3:0 | UINT | 136 | checked on qdq |
| INV-F042 | `tensor_mode` | 0x034 | 4 | `amode` | 7:4 | UINT | 136 | checked on qdq |
| INV-F043 | `tensor_mode` | 0x034 | 4 | `stride` | 10:8 | UINT | 136 | checked on dw, pool |
| INV-F044 | `tensor_mode` | 0x034 | 4 | `zm_input` | 11 | UINT | 136 | checked on all seven |
| INV-F045 | `tensor_mode` | 0x034 | 4 | `dw_input` | 12 | UINT | 136 | checked on dw, pool |
| INV-F046 | `tensor_mode` | 0x034 | 4 | `cm_input` | 13 | UINT | 136 | not exercised by these members |
| INV-F047 | `tensor_mode` | 0x034 | 4 | `workload_operation` | 15:14 | UINT | 136 | checked on pool |
| INV-F048 | `tensor_mode` | 0x034 | 4 | `pad_value` | 31:16 | UINT | 136 | checked on all seven |
| INV-F049 | `elops_sparsity_addr` | 0x038 | 4 | `elops_sparsity_addr` | 31:0 | UINT | 141 | not exercised by these members |
| INV-F050 | `elops_se_addr` | 0x03C | 4 | `elops_se_addr` | 31:0 | UINT | 145 | not exercised by these members |
| INV-F051 | `elops_wload` | 0x040 | 4 | `elop_wload` | 0 | UINT | 155 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F052 | `elops_wload` | 0x040 | 4 | `seed_wload` | 1 | UINT | 155 | not exercised by these members |
| INV-F053 | `elops_wload` | 0x040 | 4 | `fifo_wr_wload` | 2 | UINT | 155 | not exercised by these members |
| INV-F054 | `elops_wload` | 0x040 | 4 | `elop_wload_type` | 3 | UINT | 155 | not exercised by these members |
| INV-F055 | `elops_wload` | 0x040 | 4 | `pool_wt_data` | 19:4 | UINT | 155 | not exercised by these members |
| INV-F056 | `elops_wload` | 0x040 | 4 | `pool_wt_rd_dis` | 26 | UINT | 155 | checked on pool |
| INV-F057 | `elops_wload` | 0x040 | 4 | `elop_operation` | 29:27 | UINT | 155 | not exercised by these members |
| INV-F058 | `act_offset0` | 0x044 | 4 | `act_offset0` | 31:0 | UINT | 160 | checked on conv3, conv1, dw, matmul, pool, qdq |
| INV-F059 | `act_offset1` | 0x048 | 4 | `act_offset1` | 31:0 | UINT | 164 | checked on all seven |
| INV-F060 | `act_offset2` | 0x04C | 4 | `act_offset2` | 31:0 | UINT | 168 | checked on all seven |
| INV-F061 | `act_offset3` | 0x050 | 4 | `act_offset3` | 31:0 | UINT | 172 | checked on all seven |
| INV-F062 | `base_offset_a` | 0x054 | 4 | `base_offset_a` | 31:0 | UINT | 176 | checked on all seven |
| INV-F063 | `base_offset_b` | 0x058 | 4 | `base_offset_2` | 8:0 | UINT | 187 | not exercised by these members |
| INV-F064 | `base_offset_b` | 0x058 | 4 | `base_offset_3` | 17:9 | UINT | 187 | not exercised by these members |
| INV-F065 | `base_offset_b` | 0x058 | 4 | `dw_opt_offset` | 23:18 | UINT | 187 | not exercised by these members |
| INV-F066 | `base_offset_b` | 0x058 | 4 | `dw_opt_en` | 24 | UINT | 187 | not exercised by these members |
| INV-F067 | `base_offset_b` | 0x058 | 4 | `dw_3x3s1_opt_dis` | 25 | UINT | 187 | checked on dw, pool |
| INV-F068 | `base_offset_b` | 0x058 | 4 | `wt_dense_opt_en` | 26 | UINT | 187 | not exercised by these members |
| INV-F069 | `base_offset_b` | 0x058 | 4 | `small_hw_opt_en` | 27 | UINT | 187 | not exercised by these members |
| INV-F070 | `base_offset_b` | 0x058 | 4 | `idu_cmx_mux_mode` | 29:28 | UINT | 187 | not exercised by these members |
| INV-F071 | `wt_offset` | 0x05C | 4 | `wt_offset` | 31:0 | UINT | 193 | not exercised by these members |
| INV-F072 | `odu_cfg` | 0x060 | 4 | `dtype` | 2:0 | UINT | 213 | checked on all seven |
| INV-F073 | `odu_cfg` | 0x060 | 4 | `wcb_ac_mode` | 3 | UINT | 213 | not exercised by these members |
| INV-F074 | `odu_cfg` | 0x060 | 4 | `wcb_sp_mode` | 4 | UINT | 213 | not exercised by these members |
| INV-F075 | `odu_cfg` | 0x060 | 4 | `sp_value` | 12:5 | UINT | 213 | not exercised by these members |
| INV-F076 | `odu_cfg` | 0x060 | 4 | `sp_out_en` | 13 | UINT | 213 | not exercised by these members |
| INV-F077 | `odu_cfg` | 0x060 | 4 | `cmx_port_muxing_disable` | 14 | UINT | 213 | not exercised by these members |
| INV-F078 | `odu_cfg` | 0x060 | 4 | `write_sp` | 15 | UINT | 213 | not exercised by these members |
| INV-F079 | `odu_cfg` | 0x060 | 4 | `write_pt` | 16 | UINT | 213 | not exercised by these members |
| INV-F080 | `odu_cfg` | 0x060 | 4 | `write_ac` | 17 | UINT | 213 | checked on all seven |
| INV-F081 | `odu_cfg` | 0x060 | 4 | `mode` | 19:18 | UINT | 213 | checked on conv3, conv1, dw, pool, qdq |
| INV-F082 | `odu_cfg` | 0x060 | 4 | `grid` | 20 | UINT | 213 | not exercised by these members |
| INV-F083 | `odu_cfg` | 0x060 | 4 | `swizzle_key` | 23:21 | UINT | 213 | not exercised by these members |
| INV-F084 | `odu_cfg` | 0x060 | 4 | `wl_bp_on_start_en` | 24 | UINT | 213 | not exercised by these members |
| INV-F085 | `odu_cfg` | 0x060 | 4 | `nthw` | 26:25 | UINT | 213 | checked on all seven |
| INV-F086 | `odu_cfg` | 0x060 | 4 | `permutation` | 29:27 | UINT | 213 | checked on conv3, conv1, dw, pool, qdq |
| INV-F087 | `odu_cfg` | 0x060 | 4 | `wcb_stall_avoidance` | 30 | UINT | 213 | not exercised by these members |
| INV-F088 | `odu_cfg` | 0x060 | 4 | `wcb_bypass` | 31 | UINT | 213 | not exercised by these members |
| INV-F089 | `odu_be_size` | 0x064 | 4 | `odu_be_size` | 31:0 | UINT | 219 | not exercised by these members |
| INV-F090 | `odu_be_cnt` | 0x068 | 4 | `odu_be_cnt` | 31:0 | UINT | 223 | not exercised by these members |
| INV-F091 | `odu_se_size` | 0x06C | 4 | `odu_se_size` | 31:0 | UINT | 227 | not exercised by these members |
| INV-F092 | `te_dim0` | 0x070 | 4 | `te_dim_y` | 12:0 | UINT | 232 | checked on all seven |
| INV-F093 | `te_dim0` | 0x070 | 4 | `te_dim_z` | 25:13 | UINT | 232 | checked on all seven |
| INV-F094 | `te_dim1` | 0x074 | 4 | `te_dim_x` | 12:0 | UINT | 236 | checked on all seven |
| INV-F095 | `pt_base` | 0x078 | 4 | `pt_base` | 31:0 | UINT | 240 | not exercised by these members |
| INV-F096 | `sp_base` | 0x07C | 4 | `sp_base` | 31:0 | UINT | 244 | not exercised by these members |
| INV-F097 | `mpe_cfg` | 0x080 | 4 | `mpe_wtbias` | 7:0 | UINT | 255 | checked on qdq |
| INV-F098 | `mpe_cfg` | 0x080 | 4 | `mpe_actbias` | 15:8 | UINT | 255 | checked on qdq |
| INV-F099 | `mpe_cfg` | 0x080 | 4 | `mpe_mode` | 18:16 | UINT | 255 | not exercised by these members |
| INV-F100 | `mpe_cfg` | 0x080 | 4 | `mpe_dense` | 19 | UINT | 255 | not exercised by these members |
| INV-F101 | `mpe_cfg` | 0x080 | 4 | `mrm_weight_dense` | 20 | UINT | 255 | not exercised by these members |
| INV-F102 | `mpe_cfg` | 0x080 | 4 | `mrm_act_dense` | 21 | UINT | 255 | not exercised by these members |
| INV-F103 | `mpe_cfg` | 0x080 | 4 | `mpe_daz` | 22 | UINT | 255 | not exercised by these members |
| INV-F104 | `mpe_cfg` | 0x080 | 4 | `mpe_ftz` | 23 | UINT | 255 | not exercised by these members |
| INV-F105 | `mpe_bus_data_sel` | 0x084 | 4 | `mpe_bus_data_sel` | 31:0 | UINT | 260 | not exercised by these members |
| INV-F106 | `elop_scale` | 0x088 | 4 | `elop_scale_b` | 15:0 | UINT | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F107 | `elop_scale` | 0x088 | 4 | `elop_scale_a` | 31:16 | UINT | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F108 | `elop_scale` | 0x088 | 4 | `elop_scale_b_fp` | 15:0 | FP | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F109 | `elop_scale` | 0x088 | 4 | `elop_scale_a_fp` | 31:16 | FP | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F110 | `elop_scale` | 0x088 | 4 | `elop_scale_b_bfp` | 15:0 | BF | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F111 | `elop_scale` | 0x088 | 4 | `elop_scale_a_bfp` | 31:16 | BF | 269 | checked on conv3, conv1, dw, add, pool, qdq |
| INV-F112 | `ppe_cfg` | 0x08C | 4 | `ppe_g8_bias_c` | 8:0 | SINT | 275 | checked on qdq |
| INV-F113 | `ppe_cfg` | 0x08C | 4 | `ppe_g8_bias_b` | 17:9 | UINT | 275 | not exercised by these members |
| INV-F114 | `ppe_cfg` | 0x08C | 4 | `ppe_g8_bias_a` | 26:18 | UINT | 275 | not exercised by these members |
| INV-F115 | `ppe_bias` | 0x090 | 4 | `ppe_bias` | 31:0 | SINT | 279 | not exercised by these members |
| INV-F116 | `ppe_scale` | 0x094 | 4 | `ppe_scale_shift` | 7:2 | UINT | 285 | not exercised by these members |
| INV-F117 | `ppe_scale` | 0x094 | 4 | `ppe_scale_round` | 11:10 | UINT | 285 | checked on all seven |
| INV-F118 | `ppe_scale` | 0x094 | 4 | `ppe_scale_mult` | 31:16 | SINT | 285 | not exercised by these members |
| INV-F119 | `ppe_scale_ctrl` | 0x098 | 4 | `ppe_scale_override` | 0 | UINT | 290 | not exercised by these members |
| INV-F120 | `ppe_scale_ctrl` | 0x098 | 4 | `ppe_fp_scale_override` | 1 | UINT | 290 | checked on all seven |
| INV-F121 | `ppe_prelu` | 0x09C | 4 | `ppe_prelu_shift` | 12:8 | UINT | 295 | not exercised by these members |
| INV-F122 | `ppe_prelu` | 0x09C | 4 | `ppe_prelu_mult` | 26:16 | UINT | 295 | checked on all seven |
| INV-F123 | `ppe_scale_hclamp` | 0x0A0 | 4 | `ppe_int_scale_hclamp` | 31:0 | SINT | 300 | checked on all seven |
| INV-F124 | `ppe_scale_hclamp` | 0x0A0 | 4 | `ppe_fp_scale_hclamp` | 31:0 | FP | 300 | checked on all seven |
| INV-F125 | `ppe_scale_lclamp` | 0x0A4 | 4 | `ppe_int_scale_lclamp` | 31:0 | SINT | 305 | checked on all seven |
| INV-F126 | `ppe_scale_lclamp` | 0x0A4 | 4 | `ppe_fp_scale_lclamp` | 31:0 | FP | 305 | checked on all seven |
| INV-F127 | `ppe_misc` | 0x0A8 | 4 | `ppe_mode` | 1:0 | UINT | 317 | checked on all seven |
| INV-F128 | `ppe_misc` | 0x0A8 | 4 | `ppe_rnd_fp` | 3:2 | UINT | 317 | not exercised by these members |
| INV-F129 | `ppe_misc` | 0x0A8 | 4 | `ppe_rnd_int` | 5:4 | UINT | 317 | not exercised by these members |
| INV-F130 | `ppe_misc` | 0x0A8 | 4 | `ppe_fp16_ftz` | 6 | UINT | 317 | not exercised by these members |
| INV-F131 | `ppe_misc` | 0x0A8 | 4 | `ppe_fp16_clamp` | 7 | UINT | 317 | checked on all seven |
| INV-F132 | `ppe_misc` | 0x0A8 | 4 | `ppe_i32_convert` | 9:8 | UINT | 317 | not exercised by these members |
| INV-F133 | `ppe_misc` | 0x0A8 | 4 | `ppe_sb_dtype` | 11:10 | UINT | 317 | checked on all seven |
| INV-F134 | `ppe_misc` | 0x0A8 | 4 | `ppe_mult2_mode` | 12 | UINT | 317 | not exercised by these members |
| INV-F135 | `ppe_fp_bias` | 0x0AC | 4 | `ppe_fp_bias` | 31:0 | FP | 321 | not exercised by these members |
| INV-F136 | `ppe_fp_scale` | 0x0B0 | 4 | `ppe_fp_scale` | 31:0 | FP | 325 | checked on all seven |
| INV-F137 | `ppe_fp_prelu` | 0x0B4 | 4 | `ppe_fp_prelu` | 31:0 | FP | 329 | checked on all seven |
| INV-F138 | `ppe_fp_cfg` | 0x0B8 | 4 | `ppe_fp_convert` | 2:0 | UINT | 337 | checked on all seven |
| INV-F139 | `ppe_fp_cfg` | 0x0B8 | 4 | `ppe_fp_bypass` | 3 | UINT | 337 | not exercised by these members |
| INV-F140 | `ppe_fp_cfg` | 0x0B8 | 4 | `ppe_bf16_round` | 4 | UINT | 337 | not exercised by these members |
| INV-F141 | `ppe_fp_cfg` | 0x0B8 | 4 | `ppe_fp_prelu_en` | 5 | UINT | 337 | checked on all seven |
| INV-F142 | `odu_ac_base` | 0x0BC | 4 | `ac_base` | 31:4 | UINT | 341 | checked on all seven |
| INV-F143 | `hwp_ctrl` | 0x0C0 | 4 | `hwp_en` | 0 | UINT | 351 | not exercised by these members |
| INV-F144 | `hwp_ctrl` | 0x0C0 | 4 | `hwp_stat_mode` | 3:1 | UINT | 351 | not exercised by these members |
| INV-F145 | `hwp_ctrl` | 0x0C0 | 4 | `local_timer_en` | 4 | UINT | 351 | not exercised by these members |
| INV-F146 | `hwp_ctrl` | 0x0C0 | 4 | `local_timer_rst` | 5 | UINT | 351 | not exercised by these members |
| INV-F147 | `hwp_ctrl` | 0x0C0 | 4 | `unique_ID` | 31:16 | UINT | 351 | not exercised by these members |
| INV-F148 | `hwp_cmx_mem_addr` | 0x0C4 | 4 | `hwp_cmx_mem_addr` | 31:0 | UINT | 355 | not exercised by these members |
| INV-F149 | `odu_cast0` | 0x0C8 | 4 | `cast_enable0` | 0 | UINT | 360 | not exercised by these members |
| INV-F150 | `odu_cast0` | 0x0C8 | 4 | `cast_offset0` | 31:4 | UINT | 360 | not exercised by these members |
| INV-F151 | `odu_cast1` | 0x0CC | 4 | `cast_enable1` | 0 | UINT | 365 | not exercised by these members |
| INV-F152 | `odu_cast1` | 0x0CC | 4 | `cast_offset1` | 31:4 | UINT | 365 | not exercised by these members |
| INV-F153 | `odu_cast2` | 0x0D0 | 4 | `cast_enable2` | 0 | UINT | 370 | not exercised by these members |
| INV-F154 | `odu_cast2` | 0x0D0 | 4 | `cast_offset2` | 31:4 | UINT | 370 | not exercised by these members |
| INV-F155 | `tensor2_start` | 0x0D4 | 4 | `tensor2_start` | 31:0 | UINT | 374 | not exercised by these members |
| INV-F156 | `ppe_lut_ptr` | 0x0D8 | 4 | `ppe_lut_ptr` | 15:0 | UINT | 379 | not exercised by these members |
| INV-F157 | `ppe_lut_ptr` | 0x0D8 | 4 | `ppe_lut_ptr_force` | 18 | UINT | 379 | not exercised by these members |
| INV-F158 | `nvar_tag` | 0x0DC | 4 | `nvar_tag` | 31:0 | UINT | 383 | checked on all seven |
| INV-F159 | `pallet0` | 0x0E0 | 4 | `plt_idx_0` | 15:0 | UINT | 390 | not exercised by these members |
| INV-F160 | `pallet0` | 0x0E0 | 4 | `plt_idx_1` | 31:16 | UINT | 390 | not exercised by these members |
| INV-F161 | `pallet1` | 0x0E4 | 4 | `plt_idx_2` | 15:0 | UINT | 395 | not exercised by these members |
| INV-F162 | `pallet1` | 0x0E4 | 4 | `plt_idx_3` | 31:16 | UINT | 395 | not exercised by these members |
| INV-F163 | `pallet2` | 0x0E8 | 4 | `plt_idx_4` | 15:0 | UINT | 400 | not exercised by these members |
| INV-F164 | `pallet2` | 0x0E8 | 4 | `plt_idx_5` | 31:16 | UINT | 400 | not exercised by these members |
| INV-F165 | `pallet3` | 0x0EC | 4 | `plt_idx_6` | 15:0 | UINT | 405 | not exercised by these members |
| INV-F166 | `pallet3` | 0x0EC | 4 | `plt_idx_7` | 31:16 | UINT | 405 | not exercised by these members |
| INV-F167 | `pallet4` | 0x0F0 | 4 | `plt_idx_8` | 15:0 | UINT | 410 | not exercised by these members |
| INV-F168 | `pallet4` | 0x0F0 | 4 | `plt_idx_9` | 31:16 | UINT | 410 | not exercised by these members |
| INV-F169 | `pallet5` | 0x0F4 | 4 | `plt_idx_10` | 15:0 | UINT | 415 | not exercised by these members |
| INV-F170 | `pallet5` | 0x0F4 | 4 | `plt_idx_11` | 31:16 | UINT | 415 | not exercised by these members |
| INV-F171 | `pallet6` | 0x0F8 | 4 | `plt_idx_12` | 15:0 | UINT | 420 | not exercised by these members |
| INV-F172 | `pallet6` | 0x0F8 | 4 | `plt_idx_13` | 31:16 | UINT | 420 | not exercised by these members |
| INV-F173 | `pallet7` | 0x0FC | 4 | `plt_idx_14` | 15:0 | UINT | 425 | not exercised by these members |
| INV-F174 | `pallet7` | 0x0FC | 4 | `plt_idx_15` | 31:16 | UINT | 425 | not exercised by these members |
| INV-F175 | `se_addr1` | 0x100 | 4 | `se_addr1` | 31:0 | UINT | 429 | not exercised by these members |
| INV-F176 | `sparsity_addr1` | 0x104 | 4 | `sparsity_addr1` | 31:0 | UINT | 433 | not exercised by these members |
| INV-F177 | `se_addr2` | 0x108 | 4 | `se_addr2` | 31:0 | UINT | 437 | not exercised by these members |
| INV-F178 | `sparsity_addr2` | 0x10C | 4 | `sparsity_addr2` | 31:0 | UINT | 441 | not exercised by these members |
| INV-F179 | `se_addr3` | 0x110 | 4 | `se_addr3` | 31:0 | UINT | 445 | not exercised by these members |
| INV-F180 | `sparsity_addr3` | 0x114 | 4 | `sparsity_addr3` | 31:0 | UINT | 449 | not exercised by these members |
| INV-F181 | `se_sp_size1` | 0x118 | 4 | `se_sp_size1` | 31:0 | UINT | 453 | not exercised by these members |
| INV-F182 | `se_sp_size2` | 0x11C | 4 | `se_sp_size2` | 31:0 | UINT | 457 | not exercised by these members |
| INV-F183 | `barriers_wait_mask_hi_` | 0x120 | 8 | `barriers_wait_mask_hi_` | 31:0 | UINT | 460 | not exercised by these members |
| INV-F184 | `barriers_wait_mask_lo_` | 0x128 | 8 | `barriers_wait_mask_lo_` | 63:0 | UINT | 463 | checked on all seven |
| INV-F185 | `barriers_post_mask_hi_` | 0x130 | 8 | `barriers_post_mask_hi_` | 31:0 | UINT | 466 | not exercised by these members |
| INV-F186 | `barriers_post_mask_lo_` | 0x138 | 8 | `barriers_post_mask_lo_` | 63:0 | UINT | 469 | checked on all seven |
| INV-F187 | `barriers_group_mask_` | 0x140 | 8 | `group_` | 7:0 | UINT | 473 | checked on all seven |
| INV-F188 | `barriers_group_mask_` | 0x140 | 8 | `mask_` | 15:8 | UINT | 473 | checked on all seven |
| INV-F189 | `barriers_sched_` | 0x148 | 8 | `start_after_` | 31:0 | UINT | 477 | not exercised by these members |
| INV-F190 | `barriers_sched_` | 0x148 | 8 | `clean_after_` | 63:32 | UINT | 477 | not exercised by these members |
| INV-F191 | `deprecated0_inv` | 0x150 | 8 | `deprecated0_inv` | 63:0 | UINT | 480 | not exercised by these members |
| INV-F192 | `variant_count_` | 0x158 | 2 | `variant_count_` | 15:0 | UINT | 483 | checked on all seven |
| INV-F193 | `cluster_invariant_` | 0x15A | 1 | `cluster_invariant_` | 7:0 | UINT | 486 | not exercised by these members |
| INV-F194 | `deprecated1_inv` | 0x15B | 2 | `deprecated1_inv` | 15:0 | UINT | 489 | not exercised by these members |
| INV-F195 | `pad_3` | 0x15D | 3 | `pad_3` | 23:0 | UINT | 492 | not exercised by these members |
<!-- END GENERATED dpu_invariant -->

### Generated: DPU variant

`DpuVariantRegister`, 224 bytes.

<!-- BEGIN GENERATED dpu_variant -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| VAR-F001 | `invar_ptr` | 0x000 | 4 | `invar_ptr` | 15:0 | UINT | 501 | checked on all seven |
| VAR-F002 | `invar_ptr` | 0x000 | 4 | `var_tag` | 31:16 | UINT | 501 | checked on all seven |
| VAR-F003 | `workload_size0` | 0x004 | 4 | `workload_size_x` | 13:0 | UINT | 506 | checked on all seven |
| VAR-F004 | `workload_size0` | 0x004 | 4 | `workload_size_y` | 27:14 | UINT | 506 | checked on all seven |
| VAR-F005 | `workload_size1` | 0x008 | 4 | `workload_size_z` | 13:0 | UINT | 514 | checked on all seven |
| VAR-F006 | `workload_size1` | 0x008 | 4 | `pad_count_up` | 16:14 | UINT | 514 | checked on conv3, dw, pool, qdq |
| VAR-F007 | `workload_size1` | 0x008 | 4 | `pad_count_left` | 19:17 | UINT | 514 | checked on conv3, dw, pool, qdq |
| VAR-F008 | `workload_size1` | 0x008 | 4 | `pad_count_down` | 22:20 | UINT | 514 | checked on conv3, qdq |
| VAR-F009 | `workload_size1` | 0x008 | 4 | `pad_count_right` | 25:23 | UINT | 514 | checked on conv3, qdq |
| VAR-F010 | `workload_start0` | 0x00C | 4 | `workload_start_x` | 13:0 | UINT | 520 | not exercised by these members |
| VAR-F011 | `workload_start0` | 0x00C | 4 | `workload_start_y` | 27:14 | UINT | 520 | not exercised by these members |
| VAR-F012 | `workload_start1` | 0x010 | 4 | `workload_start_z` | 13:0 | UINT | 524 | checked on dw |
| VAR-F013 | `offset_addr` | 0x014 | 4 | `nthw_ntk` | 1:0 | UINT | 551 | checked on conv1, dw, matmul, pool, qdq |
| VAR-F014 | `offset_addr` | 0x014 | 4 | `bin_cfg` | 2 | UINT | 551 | not exercised by these members |
| VAR-F015 | `offset_addr` | 0x014 | 4 | `conv_cond` | 3 | UINT | 551 | not exercised by these members |
| VAR-F016 | `offset_addr` | 0x014 | 4 | `dense_se` | 4 | UINT | 551 | checked on all seven |
| VAR-F017 | `offset_addr` | 0x014 | 4 | `idx_quad` | 5 | UINT | 551 | not exercised by these members |
| VAR-F018 | `offset_addr` | 0x014 | 4 | `swizzle_key_offset` | 8:6 | UINT | 551 | not exercised by these members |
| VAR-F019 | `offset_addr` | 0x014 | 4 | `idu_mrm_clk_en` | 9 | UINT | 551 | not exercised by these members |
| VAR-F020 | `offset_addr` | 0x014 | 4 | `odu_clk_en` | 10 | UINT | 551 | not exercised by these members |
| VAR-F021 | `offset_addr` | 0x014 | 4 | `mpe_clk_en` | 11 | UINT | 551 | not exercised by these members |
| VAR-F022 | `offset_addr` | 0x014 | 4 | `ppe_clk_en` | 12 | UINT | 551 | not exercised by these members |
| VAR-F023 | `offset_addr` | 0x014 | 4 | `odu_stat_en` | 13 | UINT | 551 | not exercised by these members |
| VAR-F024 | `offset_addr` | 0x014 | 4 | `idu_stat_en` | 14 | UINT | 551 | not exercised by these members |
| VAR-F025 | `offset_addr` | 0x014 | 4 | `noc_clk_en` | 15 | UINT | 551 | checked on all seven |
| VAR-F026 | `offset_addr` | 0x014 | 4 | `odu_stat_clr_mode` | 16 | UINT | 551 | not exercised by these members |
| VAR-F027 | `offset_addr` | 0x014 | 4 | `idu_stat_clr_mode` | 17 | UINT | 551 | not exercised by these members |
| VAR-F028 | `offset_addr` | 0x014 | 4 | `se_only_en` | 18 | UINT | 551 | not exercised by these members |
| VAR-F029 | `offset_addr` | 0x014 | 4 | `shave_l2_cache_en` | 19 | UINT | 551 | not exercised by these members |
| VAR-F030 | `offset_addr` | 0x014 | 4 | `idu_dbg_en` | 21:20 | UINT | 551 | not exercised by these members |
| VAR-F031 | `offset_addr` | 0x014 | 4 | `sb_read_en` | 22 | UINT | 551 | not exercised by these members |
| VAR-F032 | `offset_addr` | 0x014 | 4 | `tensor2_act_dense` | 23 | UINT | 551 | not exercised by these members |
| VAR-F033 | `offset_addr` | 0x014 | 4 | `wt_swizzle_key` | 29:27 | UINT | 551 | not exercised by these members |
| VAR-F034 | `offset_addr` | 0x014 | 4 | `wt_swizzle_sel` | 30 | UINT | 551 | checked on all seven |
| VAR-F035 | `offset_addr` | 0x014 | 4 | `gif_clk_en` | 31 | UINT | 551 | not exercised by these members |
| VAR-F036 | `hwp_wload_id` | 0x018 | 4 | `hwp_wload_id` | 15:0 | UINT | 559 | not exercised by these members |
| VAR-F037 | `var_cfg` | 0x01C | 4 | `invar_lut_rd_en` | 8 | UINT | 568 | not exercised by these members |
| VAR-F038 | `var_cfg` | 0x01C | 4 | `invar_line_cnt_en` | 9 | UINT | 568 | not exercised by these members |
| VAR-F039 | `var_cfg` | 0x01C | 4 | `invar_line_cnt` | 13:10 | UINT | 568 | not exercised by these members |
| VAR-F040 | `var_cfg` | 0x01C | 4 | `invar_lptr_force` | 14 | UINT | 568 | checked on all seven |
| VAR-F041 | `var_cfg` | 0x01C | 4 | `next_sram_job_valid` | 15 | UINT | 568 | checked on conv3, conv1, dw, pool, qdq |
| VAR-F042 | `var_cfg` | 0x01C | 4 | `next_sram_job_addr` | 31:16 | UINT | 568 | checked on conv3, conv1, dw, pool, qdq |
| VAR-F043 | `cbarrier_lo` | 0x020 | 8 | `cbarrier_lo` | 63:0 | UINT | 573 | checked on all seven |
| VAR-F044 | `cbarrier_hi` | 0x028 | 8 | `cbarrier_hi` | 31:0 | UINT | 577 | not exercised by these members |
| VAR-F045 | `pbarrier_lo` | 0x030 | 8 | `pbarrier_lo` | 63:0 | UINT | 581 | checked on all seven |
| VAR-F046 | `pbarrier_hi` | 0x038 | 8 | `pbarrier_hi` | 31:0 | UINT | 585 | not exercised by these members |
| VAR-F047 | `halo_region0A` | 0x040 | 4 | `sp_adr_offset` | 21:0 | SINT | 592 | not exercised by these members |
| VAR-F048 | `halo_region0A` | 0x040 | 4 | `tile_select` | 28:22 | UINT | 592 | checked on conv3, conv1, matmul, pool, qdq |
| VAR-F049 | `halo_region0A` | 0x040 | 4 | `rsvdA` | 30:29 | UINT | 592 | not exercised by these members |
| VAR-F050 | `halo_region0A` | 0x040 | 4 | `enable` | 31 | UINT | 592 | checked on conv3, conv1, matmul, pool, qdq |
| VAR-F051 | `halo_region0B` | 0x044 | 4 | `ac_adr_offset` | 21:0 | SINT | 602 | checked on pool, qdq |
| VAR-F052 | `halo_region0B` | 0x044 | 4 | `target_width_lsb` | 31:22 | UINT | 602 | checked on conv3, conv1, matmul, pool, qdq |
| VAR-F053 | `halo_region0C` | 0x048 | 4 | `begin_x` | 12:0 | UINT | 613 | checked on conv3, pool |
| VAR-F054 | `halo_region0C` | 0x048 | 4 | `begin_y` | 25:13 | UINT | 613 | checked on conv1, pool, qdq |
| VAR-F055 | `halo_region0C` | 0x048 | 4 | `target_width_msb` | 29:26 | UINT | 613 | not exercised by these members |
| VAR-F056 | `halo_region0D` | 0x04C | 4 | `end_x` | 12:0 | UINT | 624 | checked on conv3, conv1, matmul, pool, qdq |
| VAR-F057 | `halo_region0D` | 0x04C | 4 | `end_y` | 25:13 | UINT | 624 | checked on conv3, conv1, matmul, pool, qdq |
| VAR-F058 | `halo_region0D` | 0x04C | 4 | `rsvdD` | 29:26 | UINT | 624 | not exercised by these members |
| VAR-F059 | `halo_region1A` | 0x050 | 4 | `sp_adr_offset` | 21:0 | SINT | 593 | not exercised by these members |
| VAR-F060 | `halo_region1A` | 0x050 | 4 | `tile_select` | 28:22 | UINT | 593 | checked on qdq |
| VAR-F061 | `halo_region1A` | 0x050 | 4 | `rsvdA` | 30:29 | UINT | 593 | not exercised by these members |
| VAR-F062 | `halo_region1A` | 0x050 | 4 | `enable` | 31 | UINT | 593 | checked on qdq |
| VAR-F063 | `halo_region1B` | 0x054 | 4 | `ac_adr_offset` | 21:0 | SINT | 603 | checked on qdq |
| VAR-F064 | `halo_region1B` | 0x054 | 4 | `target_width_lsb` | 31:22 | UINT | 603 | checked on qdq |
| VAR-F065 | `halo_region1C` | 0x058 | 4 | `begin_x` | 12:0 | UINT | 614 | not exercised by these members |
| VAR-F066 | `halo_region1C` | 0x058 | 4 | `begin_y` | 25:13 | UINT | 614 | checked on qdq |
| VAR-F067 | `halo_region1C` | 0x058 | 4 | `target_width_msb` | 29:26 | UINT | 614 | not exercised by these members |
| VAR-F068 | `halo_region1D` | 0x05C | 4 | `end_x` | 12:0 | UINT | 625 | checked on qdq |
| VAR-F069 | `halo_region1D` | 0x05C | 4 | `end_y` | 25:13 | UINT | 625 | checked on qdq |
| VAR-F070 | `halo_region1D` | 0x05C | 4 | `rsvdD` | 29:26 | UINT | 625 | not exercised by these members |
| VAR-F071 | `halo_region2A` | 0x060 | 4 | `sp_adr_offset` | 21:0 | SINT | 594 | not exercised by these members |
| VAR-F072 | `halo_region2A` | 0x060 | 4 | `tile_select` | 28:22 | UINT | 594 | not exercised by these members |
| VAR-F073 | `halo_region2A` | 0x060 | 4 | `rsvdA` | 30:29 | UINT | 594 | not exercised by these members |
| VAR-F074 | `halo_region2A` | 0x060 | 4 | `enable` | 31 | UINT | 594 | not exercised by these members |
| VAR-F075 | `halo_region2B` | 0x064 | 4 | `ac_adr_offset` | 21:0 | SINT | 604 | not exercised by these members |
| VAR-F076 | `halo_region2B` | 0x064 | 4 | `target_width_lsb` | 31:22 | UINT | 604 | not exercised by these members |
| VAR-F077 | `halo_region2C` | 0x068 | 4 | `begin_x` | 12:0 | UINT | 615 | not exercised by these members |
| VAR-F078 | `halo_region2C` | 0x068 | 4 | `begin_y` | 25:13 | UINT | 615 | not exercised by these members |
| VAR-F079 | `halo_region2C` | 0x068 | 4 | `target_width_msb` | 29:26 | UINT | 615 | not exercised by these members |
| VAR-F080 | `halo_region2D` | 0x06C | 4 | `end_x` | 12:0 | UINT | 626 | not exercised by these members |
| VAR-F081 | `halo_region2D` | 0x06C | 4 | `end_y` | 25:13 | UINT | 626 | not exercised by these members |
| VAR-F082 | `halo_region2D` | 0x06C | 4 | `rsvdD` | 29:26 | UINT | 626 | not exercised by these members |
| VAR-F083 | `halo_region3A` | 0x070 | 4 | `sp_adr_offset` | 21:0 | SINT | 595 | not exercised by these members |
| VAR-F084 | `halo_region3A` | 0x070 | 4 | `tile_select` | 28:22 | UINT | 595 | not exercised by these members |
| VAR-F085 | `halo_region3A` | 0x070 | 4 | `rsvdA` | 30:29 | UINT | 595 | not exercised by these members |
| VAR-F086 | `halo_region3A` | 0x070 | 4 | `enable` | 31 | UINT | 595 | not exercised by these members |
| VAR-F087 | `halo_region3B` | 0x074 | 4 | `ac_adr_offset` | 21:0 | SINT | 605 | not exercised by these members |
| VAR-F088 | `halo_region3B` | 0x074 | 4 | `target_width_lsb` | 31:22 | UINT | 605 | not exercised by these members |
| VAR-F089 | `halo_region3C` | 0x078 | 4 | `begin_x` | 12:0 | UINT | 616 | not exercised by these members |
| VAR-F090 | `halo_region3C` | 0x078 | 4 | `begin_y` | 25:13 | UINT | 616 | not exercised by these members |
| VAR-F091 | `halo_region3C` | 0x078 | 4 | `target_width_msb` | 29:26 | UINT | 616 | not exercised by these members |
| VAR-F092 | `halo_region3D` | 0x07C | 4 | `end_x` | 12:0 | UINT | 627 | not exercised by these members |
| VAR-F093 | `halo_region3D` | 0x07C | 4 | `end_y` | 25:13 | UINT | 627 | not exercised by these members |
| VAR-F094 | `halo_region3D` | 0x07C | 4 | `rsvdD` | 29:26 | UINT | 627 | not exercised by these members |
| VAR-F095 | `halo_region4A` | 0x080 | 4 | `sp_adr_offset` | 21:0 | SINT | 596 | not exercised by these members |
| VAR-F096 | `halo_region4A` | 0x080 | 4 | `tile_select` | 28:22 | UINT | 596 | not exercised by these members |
| VAR-F097 | `halo_region4A` | 0x080 | 4 | `rsvdA` | 30:29 | UINT | 596 | not exercised by these members |
| VAR-F098 | `halo_region4A` | 0x080 | 4 | `enable` | 31 | UINT | 596 | not exercised by these members |
| VAR-F099 | `halo_region4B` | 0x084 | 4 | `ac_adr_offset` | 21:0 | SINT | 606 | not exercised by these members |
| VAR-F100 | `halo_region4B` | 0x084 | 4 | `target_width_lsb` | 31:22 | UINT | 606 | not exercised by these members |
| VAR-F101 | `halo_region4C` | 0x088 | 4 | `begin_x` | 12:0 | UINT | 617 | not exercised by these members |
| VAR-F102 | `halo_region4C` | 0x088 | 4 | `begin_y` | 25:13 | UINT | 617 | not exercised by these members |
| VAR-F103 | `halo_region4C` | 0x088 | 4 | `target_width_msb` | 29:26 | UINT | 617 | not exercised by these members |
| VAR-F104 | `halo_region4D` | 0x08C | 4 | `end_x` | 12:0 | UINT | 628 | not exercised by these members |
| VAR-F105 | `halo_region4D` | 0x08C | 4 | `end_y` | 25:13 | UINT | 628 | not exercised by these members |
| VAR-F106 | `halo_region4D` | 0x08C | 4 | `rsvdD` | 29:26 | UINT | 628 | not exercised by these members |
| VAR-F107 | `halo_region5A` | 0x090 | 4 | `sp_adr_offset` | 21:0 | SINT | 597 | not exercised by these members |
| VAR-F108 | `halo_region5A` | 0x090 | 4 | `tile_select` | 28:22 | UINT | 597 | not exercised by these members |
| VAR-F109 | `halo_region5A` | 0x090 | 4 | `rsvdA` | 30:29 | UINT | 597 | not exercised by these members |
| VAR-F110 | `halo_region5A` | 0x090 | 4 | `enable` | 31 | UINT | 597 | not exercised by these members |
| VAR-F111 | `halo_region5B` | 0x094 | 4 | `ac_adr_offset` | 21:0 | SINT | 607 | not exercised by these members |
| VAR-F112 | `halo_region5B` | 0x094 | 4 | `target_width_lsb` | 31:22 | UINT | 607 | not exercised by these members |
| VAR-F113 | `halo_region5C` | 0x098 | 4 | `begin_x` | 12:0 | UINT | 618 | not exercised by these members |
| VAR-F114 | `halo_region5C` | 0x098 | 4 | `begin_y` | 25:13 | UINT | 618 | not exercised by these members |
| VAR-F115 | `halo_region5C` | 0x098 | 4 | `target_width_msb` | 29:26 | UINT | 618 | not exercised by these members |
| VAR-F116 | `halo_region5D` | 0x09C | 4 | `end_x` | 12:0 | UINT | 629 | not exercised by these members |
| VAR-F117 | `halo_region5D` | 0x09C | 4 | `end_y` | 25:13 | UINT | 629 | not exercised by these members |
| VAR-F118 | `halo_region5D` | 0x09C | 4 | `rsvdD` | 29:26 | UINT | 629 | not exercised by these members |
| VAR-F119 | `dpu_cfg` | 0x0A0 | 4 | `workload_start_odu` | 0 | UINT | 651 | checked on all seven |
| VAR-F120 | `dpu_cfg` | 0x0A0 | 4 | `workload_start_idu` | 1 | UINT | 651 | checked on all seven |
| VAR-F121 | `dpu_cfg` | 0x0A0 | 4 | `workload_prm_sel` | 2 | UINT | 651 | not exercised by these members |
| VAR-F122 | `dpu_cfg` | 0x0A0 | 4 | `workload_valid` | 3 | UINT | 651 | not exercised by these members |
| VAR-F123 | `dpu_cfg` | 0x0A0 | 4 | `workload_shad_odu` | 4 | UINT | 651 | not exercised by these members |
| VAR-F124 | `dpu_cfg` | 0x0A0 | 4 | `workload_shad_idu` | 5 | UINT | 651 | not exercised by these members |
| VAR-F125 | `dpu_cfg` | 0x0A0 | 4 | `workload_idu_auto_upd_0` | 6 | UINT | 651 | checked on all seven |
| VAR-F126 | `dpu_cfg` | 0x0A0 | 4 | `workload_idu_auto_upd_1` | 7 | UINT | 651 | not exercised by these members |
| VAR-F127 | `dpu_cfg` | 0x0A0 | 4 | `workload_odu_auto_upd` | 8 | UINT | 651 | checked on dw |
| VAR-F128 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_0` | 9 | UINT | 651 | not exercised by these members |
| VAR-F129 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_1` | 10 | UINT | 651 | not exercised by these members |
| VAR-F130 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_2` | 11 | UINT | 651 | not exercised by these members |
| VAR-F131 | `dpu_cfg` | 0x0A0 | 4 | `rst_ctxt_new` | 12 | UINT | 651 | not exercised by these members |
| VAR-F132 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_3` | 13 | UINT | 651 | not exercised by these members |
| VAR-F133 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_4` | 14 | UINT | 651 | checked on all seven |
| VAR-F134 | `dpu_cfg` | 0x0A0 | 4 | `odu_stat_clr` | 15 | UINT | 651 | not exercised by these members |
| VAR-F135 | `dpu_cfg` | 0x0A0 | 4 | `idu_stat_clr` | 16 | UINT | 651 | not exercised by these members |
| VAR-F136 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_5` | 17 | UINT | 651 | checked on conv3, conv1, dw, pool, qdq |
| VAR-F137 | `dpu_cfg` | 0x0A0 | 4 | `cfg_Reserved_6` | 31:18 | UINT | 651 | checked on all seven |
| VAR-F138 | `te_beg0` | 0x0A4 | 4 | `te_beg_y` | 12:0 | UINT | 660 | checked on conv3, pool, qdq |
| VAR-F139 | `te_beg0` | 0x0A4 | 4 | `te_beg_z` | 25:13 | UINT | 660 | checked on conv1, dw, matmul |
| VAR-F140 | `te_beg1` | 0x0A8 | 4 | `te_beg_x` | 12:0 | UINT | 664 | checked on pool |
| VAR-F141 | `te_end0` | 0x0AC | 4 | `te_end_y` | 12:0 | UINT | 669 | checked on all seven |
| VAR-F142 | `te_end0` | 0x0AC | 4 | `te_end_z` | 25:13 | UINT | 669 | checked on all seven |
| VAR-F143 | `te_end1` | 0x0B0 | 4 | `te_end_x` | 12:0 | UINT | 673 | checked on all seven |
| VAR-F144 | `weight_size` | 0x0B4 | 4 | `weight_size` | 31:0 | UINT | 677 | checked on all seven |
| VAR-F145 | `weight_num` | 0x0B8 | 4 | `weight_num` | 31:0 | UINT | 681 | checked on all seven |
| VAR-F146 | `weight_start` | 0x0BC | 4 | `weight_start` | 31:0 | UINT | 685 | checked on all seven |
| VAR-F147 | `invariant_` | 0x0C0 | 8 | `invariant_` | 63:0 | UINT | 688 | checked on all seven |
| VAR-F148 | `invariant_index_` | 0x0C8 | 4 | `invariant_index_` | 31:0 | UINT | 691 | checked on conv3, conv1, dw, pool, qdq |
| VAR-F149 | `deprecated0_var` | 0x0CC | 8 | `deprecated0_var` | 63:0 | UINT | 695 | not exercised by these members |
| VAR-F150 | `deprecated1_var` | 0x0D4 | 5 | `deprecated1_var` | 39:0 | UINT | 698 | not exercised by these members |
| VAR-F151 | `pad_7_1` | 0x0D9 | 7 | `pad_7_1` | 55:0 | UINT | 702 | not exercised by these members |
<!-- END GENERATED dpu_variant -->

### Generated: DMA

`DMARegister`, 224 bytes.

<!-- BEGIN GENERATED dma -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| DMA-F001 | `dma_watermark` | 0x000 | 1 | `dma_watermark` | 0 | UINT | 750 | not exercised by these members |
| DMA-F002 | `dma_link_address` | 0x000 | 8 | `dma_link_address` | 47:0 | UINT | 753 | not exercised by these members |
| DMA-F003 | `dma_lra` | 0x000 | 8 | `dma_lra` | 63 | UINT | 756 | not exercised by these members |
| DMA-F004 | `dma_lba_addr` | 0x008 | 4 | `dma_lba_addr` | 31:0 | UINT | 763 | not exercised by these members |
| DMA-F005 | `dma_src_aub` | 0x00C | 1 | `dma_src_aub` | 7:0 | UINT | 767 | checked on all seven |
| DMA-F006 | `dma_dst_aub` | 0x00E | 1 | `dma_dst_aub` | 7:0 | UINT | 771 | checked on all seven |
| DMA-F007 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_num_dim` | 2:0 | UINT | 802 | checked on all seven |
| DMA-F008 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_int_en` | 3 | UINT | 802 | not exercised by these members |
| DMA-F009 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_int_id` | 11:4 | UINT | 802 | not exercised by these members |
| DMA-F010 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_src_burst_length` | 15:12 | UINT | 802 | checked on all seven |
| DMA-F011 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_dst_burst_length` | 19:16 | UINT | 802 | checked on all seven |
| DMA-F012 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_arb_qos` | 27:20 | UINT | 802 | checked on all seven |
| DMA-F013 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_ord` | 28 | UINT | 802 | checked on all seven |
| DMA-F014 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_barrier_en` | 29 | UINT | 802 | checked on all seven |
| DMA-F015 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_memset_en` | 30 | UINT | 802 | checked on all seven |
| DMA-F016 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_atp_en` | 31 | UINT | 802 | checked on all seven |
| DMA-F017 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_watermark_en` | 32 | UINT | 802 | not exercised by these members |
| DMA-F018 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_rwf_en` | 33 | UINT | 802 | not exercised by these members |
| DMA-F019 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_rws_en` | 34 | UINT | 802 | not exercised by these members |
| DMA-F020 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_src_list_cfg` | 36:35 | UINT | 802 | not exercised by these members |
| DMA-F021 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_dst_list_cfg` | 38:37 | UINT | 802 | not exercised by these members |
| DMA-F022 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_conversion_cfg` | 41:39 | UINT | 802 | checked on qdq |
| DMA-F023 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_acceleration_cfg` | 43:42 | UINT | 802 | not exercised by these members |
| DMA-F024 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_tile4_cfg` | 45:44 | UINT | 802 | not exercised by these members |
| DMA-F025 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_axi_user_bits_cfg` | 47:46 | UINT | 802 | checked on all seven |
| DMA-F026 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_hwp_id_en` | 48 | UINT | 802 | checked on all seven |
| DMA-F027 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_hwp_id` | 60:49 | UINT | 802 | not exercised by these members |
| DMA-F028 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_hwp_skip` | 61 | UINT | 802 | checked on all seven |
| DMA-F029 | `dma_cfg_fields` | 0x010 | 8 | `dma_cfg_fields_reserved` | 63:62 | UINT | 802 | not exercised by these members |
| DMA-F030 | `dma_remote_width_fetch` | 0x018 | 4 | `dma_remote_width_fetch` | 31:0 | UINT | 814 | checked on all seven |
| DMA-F031 | `dma_width` | 0x018 | 8 | `dma_width_src` | 31:0 | UINT | 821 | checked on all seven |
| DMA-F032 | `dma_width` | 0x018 | 8 | `dma_width_dst` | 63:32 | UINT | 821 | checked on all seven |
| DMA-F033 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_dtype` | 1:0 | UINT | 841 | not exercised by these members |
| DMA-F034 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_reserved1` | 2 | UINT | 841 | not exercised by these members |
| DMA-F035 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_sparse` | 3 | UINT | 841 | not exercised by these members |
| DMA-F036 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_bitc_en` | 4 | UINT | 841 | not exercised by these members |
| DMA-F037 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_z` | 14:5 | UINT | 841 | not exercised by these members |
| DMA-F038 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_bitmap_buf_sz` | 33:15 | UINT | 841 | not exercised by these members |
| DMA-F039 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_reserved2` | 36:34 | UINT | 841 | not exercised by these members |
| DMA-F040 | `dma_acc_info_compress` | 0x020 | 8 | `dma_acc_info_compress_bitmap_base_addr` | 63:37 | UINT | 841 | not exercised by these members |
| DMA-F041 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_dtype` | 1:0 | UINT | 859 | not exercised by these members |
| DMA-F042 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_reserved1` | 2 | UINT | 859 | not exercised by these members |
| DMA-F043 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_sparse` | 3 | UINT | 859 | not exercised by these members |
| DMA-F044 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_bitc_en` | 4 | UINT | 859 | not exercised by these members |
| DMA-F045 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_z` | 14:5 | UINT | 859 | not exercised by these members |
| DMA-F046 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_bitmap_buf_sz` | 33:15 | UINT | 859 | not exercised by these members |
| DMA-F047 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_reserved2` | 36:34 | UINT | 859 | not exercised by these members |
| DMA-F048 | `dma_acc_info_decompress` | 0x020 | 8 | `dma_acc_info_decompress_bitmap_base_addr` | 63:37 | UINT | 859 | not exercised by these members |
| DMA-F049 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_dtype` | 1:0 | UINT | 877 | not exercised by these members |
| DMA-F050 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_reserved1` | 2 | UINT | 877 | not exercised by these members |
| DMA-F051 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_sparse` | 4:3 | UINT | 877 | not exercised by these members |
| DMA-F052 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_zeropoint` | 12:5 | UINT | 877 | not exercised by these members |
| DMA-F053 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_ic` | 26:13 | UINT | 877 | not exercised by these members |
| DMA-F054 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_filtersize` | 33:27 | UINT | 877 | not exercised by these members |
| DMA-F055 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_reserved2` | 36:34 | UINT | 877 | not exercised by these members |
| DMA-F056 | `dma_acc_info_w_prep` | 0x020 | 8 | `dma_acc_info_w_prep_bitmap_base_addr` | 63:37 | UINT | 877 | not exercised by these members |
| DMA-F057 | `dma_mset_data` | 0x020 | 4 | `dma_mset_data` | 31:0 | UINT | 888 | not exercised by these members |
| DMA-F058 | `dma_src_addr` | 0x028 | 8 | `dma_src` | 47:0 | UINT | 898 | checked on all seven |
| DMA-F059 | `dma_src_addr` | 0x028 | 8 | `dma_sra` | 63 | UINT | 898 | not exercised by these members |
| DMA-F060 | `dma_dst_addr` | 0x030 | 8 | `dma_dst` | 47:0 | UINT | 908 | checked on all seven |
| DMA-F061 | `dma_dst_addr` | 0x030 | 8 | `dma_dra` | 63 | UINT | 908 | not exercised by these members |
| DMA-F062 | `dma_sba_addr` | 0x038 | 4 | `dma_sba_addr` | 31:0 | UINT | 916 | not exercised by these members |
| DMA-F063 | `dma_dba_addr` | 0x03C | 4 | `dma_dba_addr` | 31:0 | UINT | 920 | not exercised by these members |
| DMA-F064 | `dma_barrier_prod_mask_lower` | 0x040 | 8 | `dma_barrier_prod_mask_lower` | 63:0 | UINT | 928 | checked on all seven |
| DMA-F065 | `dma_barrier_cons_mask_lower` | 0x048 | 8 | `dma_barrier_cons_mask_lower` | 63:0 | UINT | 936 | checked on all seven |
| DMA-F066 | `dma_barrier_prod_mask_upper` | 0x050 | 8 | `dma_barrier_prod_mask_upper` | 31:0 | UINT | 944 | not exercised by these members |
| DMA-F067 | `dma_barrier_cons_mask_upper` | 0x058 | 8 | `dma_barrier_cons_mask_upper` | 31:0 | UINT | 952 | not exercised by these members |
| DMA-F068 | `dma_list_size` | 0x060 | 8 | `dma_list_size_src` | 31:0 | UINT | 962 | checked on conv3, conv1, dw, pool |
| DMA-F069 | `dma_list_size` | 0x060 | 8 | `dma_list_size_dst` | 63:32 | UINT | 962 | checked on all seven |
| DMA-F070 | `dma_dim_size` | 0x060 | 8 | `dma_dim_size_src_1` | 31:0 | UINT | 968 | checked on conv3, conv1, dw, pool |
| DMA-F071 | `dma_dim_size` | 0x060 | 8 | `dma_dim_size_dst_1` | 63:32 | UINT | 968 | checked on all seven |
| DMA-F072 | `dma_stride_src_1` | 0x068 | 4 | `dma_stride_src_1` | 31:0 | UINT | 976 | checked on conv3, conv1, dw, pool |
| DMA-F073 | `dma_stride_dst_1` | 0x06C | 4 | `dma_stride_dst_1` | 31:0 | UINT | 980 | checked on all seven |
| DMA-F074 | `dma_dim_size_2` | 0x070 | 8 | `dma_dim_size_src_2` | 31:0 | UINT | 990 | not exercised by these members |
| DMA-F075 | `dma_dim_size_2` | 0x070 | 8 | `dma_dim_size_dst_2` | 63:32 | UINT | 990 | not exercised by these members |
| DMA-F076 | `dma_list_addr` | 0x070 | 8 | `dma_list_addr_src` | 31:0 | UINT | 996 | not exercised by these members |
| DMA-F077 | `dma_list_addr` | 0x070 | 8 | `dma_list_addr_dst` | 63:32 | UINT | 996 | not exercised by these members |
| DMA-F078 | `dma_stride_src_2` | 0x078 | 4 | `dma_stride_src_2` | 31:0 | UINT | 1004 | not exercised by these members |
| DMA-F079 | `dma_stride_dst_2` | 0x07C | 4 | `dma_stride_dst_2` | 31:0 | UINT | 1008 | not exercised by these members |
| DMA-F080 | `dma_remote_width_store` | 0x07C | 4 | `dma_remote_width_store` | 31:0 | UINT | 1012 | not exercised by these members |
| DMA-F081 | `dma_dim_size_src_3` | 0x080 | 2 | `dma_dim_size_src_3` | 15:0 | UINT | 1020 | not exercised by these members |
| DMA-F082 | `dma_dim_size_src_4` | 0x082 | 2 | `dma_dim_size_src_4` | 15:0 | UINT | 1024 | not exercised by these members |
| DMA-F083 | `dma_dim_size_dst_3` | 0x084 | 2 | `dma_dim_size_dst_3` | 15:0 | UINT | 1028 | not exercised by these members |
| DMA-F084 | `dma_dim_size_dst_4` | 0x086 | 2 | `dma_dim_size_dst_4` | 15:0 | UINT | 1032 | not exercised by these members |
| DMA-F085 | `dma_dim_size_src_5` | 0x088 | 2 | `dma_dim_size_src_5` | 15:0 | UINT | 1040 | not exercised by these members |
| DMA-F086 | `dma_dim_size_dst_5` | 0x08C | 2 | `dma_dim_size_dst_5` | 15:0 | UINT | 1044 | not exercised by these members |
| DMA-F087 | `dma_stride_src_3` | 0x090 | 4 | `dma_stride_src_3` | 31:0 | UINT | 1052 | not exercised by these members |
| DMA-F088 | `dma_stride_dst_3` | 0x094 | 4 | `dma_stride_dst_3` | 31:0 | UINT | 1056 | not exercised by these members |
| DMA-F089 | `dma_stride_src_4` | 0x098 | 4 | `dma_stride_src_4` | 31:0 | UINT | 1064 | not exercised by these members |
| DMA-F090 | `dma_stride_dst_4` | 0x09C | 4 | `dma_stride_dst_4` | 31:0 | UINT | 1068 | not exercised by these members |
| DMA-F091 | `dma_stride_src_5` | 0x0A0 | 4 | `dma_stride_src_5` | 31:0 | UINT | 1076 | not exercised by these members |
| DMA-F092 | `dma_stride_dst_5` | 0x0A4 | 4 | `dma_stride_dst_5` | 31:0 | UINT | 1080 | not exercised by these members |
| DMA-F093 | `dma_word_21_reserved` | 0x0A8 | 8 | `dma_word_21_reserved` | 63:0 | UINT | 1088 | not exercised by these members |
| DMA-F094 | `dma_word_22_reserved` | 0x0B0 | 8 | `dma_word_22_reserved` | 63:0 | UINT | 1096 | not exercised by these members |
| DMA-F095 | `dma_word_23_reserved` | 0x0B8 | 8 | `dma_word_23_reserved` | 63:0 | UINT | 1104 | not exercised by these members |
| DMA-F096 | `dma_barriers_sched` | 0x0C0 | 8 | `start_after_` | 31:0 | UINT | 1111 | not exercised by these members |
| DMA-F097 | `dma_barriers_sched` | 0x0C0 | 8 | `clean_after_` | 63:32 | UINT | 1111 | not exercised by these members |
| DMA-F098 | `dma_pad_24_0` | 0x0C8 | 8 | `dma_pad_24_0` | 63:0 | UINT | 1116 | not exercised by these members |
| DMA-F099 | `dma_pad_24_1` | 0x0D0 | 8 | `dma_pad_24_1` | 63:0 | UINT | 1119 | not exercised by these members |
| DMA-F100 | `dma_pad_24_2` | 0x0D8 | 8 | `dma_pad_24_2` | 63:0 | UINT | 1122 | not exercised by these members |
<!-- END GENERATED dma -->

### Generated: managed barrier

`VpuTaskBarrierMap`, 24 bytes.

<!-- BEGIN GENERATED managed_barrier -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| BAR-F001 | `tb_next_same_id` | 0x000 | 4 | `tb_next_same_id` | 31:0 | UINT | 1304 | checked on all seven |
| BAR-F002 | `tb_producer_count` | 0x004 | 2 | `tb_producer_count` | 15:0 | UINT | 1307 | checked on all seven |
| BAR-F003 | `tb_consumer_count` | 0x006 | 2 | `tb_consumer_count` | 15:0 | UINT | 1310 | checked on all seven |
| BAR-F004 | `tb_real_id` | 0x008 | 1 | `tb_real_id` | 7:0 | UINT | 1313 | checked on all seven |
| BAR-F005 | `tb_pad3` | 0x009 | 3 | `tb_pad3` | 23:0 | UINT | 1316 | not exercised by these members |
| BAR-F006 | `tb_work_item_idx` | 0x00C | 4 | `tb_work_item_idx` | 31:0 | UINT | 1319 | not exercised by these members |
| BAR-F007 | `tb_enqueue_count` | 0x010 | 4 | `tb_enqueue_count` | 31:0 | UINT | 1322 | not exercised by these members |
| BAR-F008 | `tb_reserved_next_enqueue_id` | 0x014 | 4 | `tb_reserved_next_enqueue_id` | 31:0 | UINT | 1325 | not exercised by these members |
<!-- END GENERATED managed_barrier -->

### Generated: work item

`WorkItem`, 64 bytes (added by N3).

<!-- BEGIN GENERATED work_item -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| WI-F001 | `desc_ptr` | 0x000 | 8 | `desc_ptr` | 63:0 | UINT | 1261 | not exercised by the N3 one-tile reference |
| WI-F002 | `wi_type` | 0x008 | 1 | `wi_type` | 7:0 | UINT | 1264 | checked on the N3 one-tile reference |
| WI-F003 | `wi_unit` | 0x009 | 1 | `wi_unit` | 7:0 | UINT | 1267 | checked on the N3 one-tile reference |
| WI-F004 | `wi_sub_unit` | 0x00A | 1 | `wi_sub_unit` | 7:0 | UINT | 1270 | checked on the N3 one-tile reference |
| WI-F005 | `pad0_8_0` | 0x00B | 1 | `pad0_8_0` | 7:0 | UINT | 1273 | not exercised by the N3 one-tile reference |
| WI-F006 | `next_workitem_idx` | 0x00C | 4 | `next_workitem_idx` | 31:0 | UINT | 1276 | not exercised by the N3 one-tile reference |
| WI-F007 | `pad1_8_0` | 0x010 | 8 | `pad1_8_0` | 63:0 | UINT | 1280 | not exercised by the N3 one-tile reference |
| WI-F008 | `pad1_8_1` | 0x018 | 8 | `pad1_8_1` | 63:0 | UINT | 1283 | not exercised by the N3 one-tile reference |
| WI-F009 | `pad1_8_2` | 0x020 | 8 | `pad1_8_2` | 63:0 | UINT | 1286 | not exercised by the N3 one-tile reference |
| WI-F010 | `pad1_8_3` | 0x028 | 8 | `pad1_8_3` | 63:0 | UINT | 1289 | not exercised by the N3 one-tile reference |
| WI-F011 | `pad1_8_4` | 0x030 | 8 | `pad1_8_4` | 63:0 | UINT | 1292 | not exercised by the N3 one-tile reference |
| WI-F012 | `pad1_8_5` | 0x038 | 8 | `pad1_8_5` | 63:0 | UINT | 1295 | not exercised by the N3 one-tile reference |
<!-- END GENERATED work_item -->

### Generated: mapped inference

`VpuMappedInference`, 1728 bytes (added by N3).

<!-- BEGIN GENERATED mapped_inference -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| MI-F001 | `miVpuNNRTApiVer` | 0x000 | 4 | `miVpuNNRTApiVer` | 31:0 | UINT | 1358 | checked on the N3 one-tile reference |
| MI-F002 | `miPad0` | 0x004 | 4 | `miPad0` | 31:0 | UINT | 1361 | not exercised by the N3 one-tile reference |
| MI-F003 | `miReserved0` | 0x008 | 8 | `miReserved0` | 63:0 | UINT | 1364 | not exercised by the N3 one-tile reference |
| MI-F004 | `miLogAddrDmaHwp` | 0x010 | 8 | `miLogAddrDmaHwp` | 63:0 | UINT | 1367 | not exercised by the N3 one-tile reference |
| MI-F005 | `miTcReserved1` | 0x018 | 4 | `miTcReserved1` | 31:0 | UINT | 1371 | not exercised by the N3 one-tile reference |
| MI-F006 | `miTcReserved2` | 0x01C | 4 | `miTcReserved2` | 31:0 | UINT | 1374 | not exercised by the N3 one-tile reference |
| MI-F007 | `miTcDmaDDRCount` | 0x020 | 4 | `miTcDmaDDRCount` | 31:0 | UINT | 1377 | checked on the N3 one-tile reference |
| MI-F008 | `miTcDmaCMXCount` | 0x024 | 4 | `miTcDmaCMXCount` | 31:0 | UINT | 1380 | checked on the N3 one-tile reference |
| MI-F009 | `miDPUInvariantCount` | 0x028 | 4 | `miDPUInvariantCount` | 31:0 | UINT | 1383 | checked on the N3 one-tile reference |
| MI-F010 | `miTcDPUVariantCount` | 0x02C | 4 | `miTcDPUVariantCount` | 31:0 | UINT | 1386 | checked on the N3 one-tile reference |
| MI-F011 | `miTcActRangeCount` | 0x030 | 4 | `miTcActRangeCount` | 31:0 | UINT | 1389 | checked on the N3 one-tile reference |
| MI-F012 | `miTcActInvoCount` | 0x034 | 4 | `miTcActInvoCount` | 31:0 | UINT | 1392 | checked on the N3 one-tile reference |
| MI-F013 | `miTcMediaDeprecated` | 0x038 | 4 | `miTcMediaDeprecated` | 31:0 | UINT | 1396 | not exercised by the N3 one-tile reference |
| MI-F014 | `miTaskStorageSize` | 0x03C | 4 | `miTaskStorageSize` | 31:0 | UINT | 1400 | not exercised by the N3 one-tile reference |
| MI-F015 | `taskReferenceR1_DMA_DDR_0` | 0x040 | 8 | `taskReferenceR1_DMA_DDR_0` | 63:0 | UINT | 1405 | not exercised by the N3 one-tile reference |
| MI-F016 | `taskReferenceR2_DMA_DDR_0` | 0x048 | 8 | `taskReferenceR2_DMA_DDR_0` | 63:0 | UINT | 1407 | not exercised by the N3 one-tile reference |
| MI-F017 | `taskReferenceR3_DMA_DDR_0` | 0x050 | 8 | `taskReferenceR3_DMA_DDR_0` | 63:0 | UINT | 1409 | not exercised by the N3 one-tile reference |
| MI-F018 | `taskReferenceAddr_DMA_DDR_0` | 0x058 | 8 | `taskReferenceAddr_DMA_DDR_0` | 63:0 | UINT | 1411 | not exercised by the N3 one-tile reference |
| MI-F019 | `taskReferenceCount_DMA_DDR_0` | 0x060 | 8 | `taskReferenceCount_DMA_DDR_0` | 63:0 | UINT | 1413 | checked on the N3 one-tile reference |
| MI-F020 | `taskReferenceR1_DMA_DDR_1` | 0x068 | 8 | `taskReferenceR1_DMA_DDR_1` | 63:0 | UINT | 1416 | not exercised by the N3 one-tile reference |
| MI-F021 | `taskReferenceR2_DMA_DDR_1` | 0x070 | 8 | `taskReferenceR2_DMA_DDR_1` | 63:0 | UINT | 1418 | not exercised by the N3 one-tile reference |
| MI-F022 | `taskReferenceR3_DMA_DDR_1` | 0x078 | 8 | `taskReferenceR3_DMA_DDR_1` | 63:0 | UINT | 1420 | not exercised by the N3 one-tile reference |
| MI-F023 | `taskReferenceAddr_DMA_DDR_1` | 0x080 | 8 | `taskReferenceAddr_DMA_DDR_1` | 63:0 | UINT | 1422 | not exercised by the N3 one-tile reference |
| MI-F024 | `taskReferenceCount_DMA_DDR_1` | 0x088 | 8 | `taskReferenceCount_DMA_DDR_1` | 63:0 | UINT | 1424 | checked on the N3 one-tile reference |
| MI-F025 | `taskReferenceR1_DMA_DDR_2` | 0x090 | 8 | `taskReferenceR1_DMA_DDR_2` | 63:0 | UINT | 1427 | not exercised by the N3 one-tile reference |
| MI-F026 | `taskReferenceR2_DMA_DDR_2` | 0x098 | 8 | `taskReferenceR2_DMA_DDR_2` | 63:0 | UINT | 1429 | not exercised by the N3 one-tile reference |
| MI-F027 | `taskReferenceR3_DMA_DDR_2` | 0x0A0 | 8 | `taskReferenceR3_DMA_DDR_2` | 63:0 | UINT | 1431 | not exercised by the N3 one-tile reference |
| MI-F028 | `taskReferenceAddr_DMA_DDR_2` | 0x0A8 | 8 | `taskReferenceAddr_DMA_DDR_2` | 63:0 | UINT | 1433 | not exercised by the N3 one-tile reference |
| MI-F029 | `taskReferenceCount_DMA_DDR_2` | 0x0B0 | 8 | `taskReferenceCount_DMA_DDR_2` | 63:0 | UINT | 1435 | not exercised by the N3 one-tile reference |
| MI-F030 | `taskReferenceR1_DMA_DDR_3` | 0x0B8 | 8 | `taskReferenceR1_DMA_DDR_3` | 63:0 | UINT | 1438 | not exercised by the N3 one-tile reference |
| MI-F031 | `taskReferenceR2_DMA_DDR_3` | 0x0C0 | 8 | `taskReferenceR2_DMA_DDR_3` | 63:0 | UINT | 1440 | not exercised by the N3 one-tile reference |
| MI-F032 | `taskReferenceR3_DMA_DDR_3` | 0x0C8 | 8 | `taskReferenceR3_DMA_DDR_3` | 63:0 | UINT | 1442 | not exercised by the N3 one-tile reference |
| MI-F033 | `taskReferenceAddr_DMA_DDR_3` | 0x0D0 | 8 | `taskReferenceAddr_DMA_DDR_3` | 63:0 | UINT | 1444 | not exercised by the N3 one-tile reference |
| MI-F034 | `taskReferenceCount_DMA_DDR_3` | 0x0D8 | 8 | `taskReferenceCount_DMA_DDR_3` | 63:0 | UINT | 1446 | not exercised by the N3 one-tile reference |
| MI-F035 | `taskReferenceR1_DMA_DDR_4` | 0x0E0 | 8 | `taskReferenceR1_DMA_DDR_4` | 63:0 | UINT | 1449 | not exercised by the N3 one-tile reference |
| MI-F036 | `taskReferenceR2_DMA_DDR_4` | 0x0E8 | 8 | `taskReferenceR2_DMA_DDR_4` | 63:0 | UINT | 1451 | not exercised by the N3 one-tile reference |
| MI-F037 | `taskReferenceR3_DMA_DDR_4` | 0x0F0 | 8 | `taskReferenceR3_DMA_DDR_4` | 63:0 | UINT | 1453 | not exercised by the N3 one-tile reference |
| MI-F038 | `taskReferenceAddr_DMA_DDR_4` | 0x0F8 | 8 | `taskReferenceAddr_DMA_DDR_4` | 63:0 | UINT | 1455 | not exercised by the N3 one-tile reference |
| MI-F039 | `taskReferenceCount_DMA_DDR_4` | 0x100 | 8 | `taskReferenceCount_DMA_DDR_4` | 63:0 | UINT | 1457 | not exercised by the N3 one-tile reference |
| MI-F040 | `taskReferenceR1_DMA_DDR_5` | 0x108 | 8 | `taskReferenceR1_DMA_DDR_5` | 63:0 | UINT | 1460 | not exercised by the N3 one-tile reference |
| MI-F041 | `taskReferenceR2_DMA_DDR_5` | 0x110 | 8 | `taskReferenceR2_DMA_DDR_5` | 63:0 | UINT | 1462 | not exercised by the N3 one-tile reference |
| MI-F042 | `taskReferenceR3_DMA_DDR_5` | 0x118 | 8 | `taskReferenceR3_DMA_DDR_5` | 63:0 | UINT | 1464 | not exercised by the N3 one-tile reference |
| MI-F043 | `taskReferenceAddr_DMA_DDR_5` | 0x120 | 8 | `taskReferenceAddr_DMA_DDR_5` | 63:0 | UINT | 1466 | not exercised by the N3 one-tile reference |
| MI-F044 | `taskReferenceCount_DMA_DDR_5` | 0x128 | 8 | `taskReferenceCount_DMA_DDR_5` | 63:0 | UINT | 1468 | not exercised by the N3 one-tile reference |
| MI-F045 | `taskReferenceR1_DMA_CMX_0` | 0x130 | 8 | `taskReferenceR1_DMA_CMX_0` | 63:0 | UINT | 1472 | not exercised by the N3 one-tile reference |
| MI-F046 | `taskReferenceR2_DMA_CMX_0` | 0x138 | 8 | `taskReferenceR2_DMA_CMX_0` | 63:0 | UINT | 1474 | not exercised by the N3 one-tile reference |
| MI-F047 | `taskReferenceR3_DMA_CMX_0` | 0x140 | 8 | `taskReferenceR3_DMA_CMX_0` | 63:0 | UINT | 1476 | not exercised by the N3 one-tile reference |
| MI-F048 | `taskReferenceAddr_DMA_CMX_0` | 0x148 | 8 | `taskReferenceAddr_DMA_CMX_0` | 63:0 | UINT | 1478 | not exercised by the N3 one-tile reference |
| MI-F049 | `taskReferenceCount_DMA_CMX_0` | 0x150 | 8 | `taskReferenceCount_DMA_CMX_0` | 63:0 | UINT | 1480 | checked on the N3 one-tile reference |
| MI-F050 | `taskReferenceR1_DMA_CMX_1` | 0x158 | 8 | `taskReferenceR1_DMA_CMX_1` | 63:0 | UINT | 1483 | not exercised by the N3 one-tile reference |
| MI-F051 | `taskReferenceR2_DMA_CMX_1` | 0x160 | 8 | `taskReferenceR2_DMA_CMX_1` | 63:0 | UINT | 1485 | not exercised by the N3 one-tile reference |
| MI-F052 | `taskReferenceR3_DMA_CMX_1` | 0x168 | 8 | `taskReferenceR3_DMA_CMX_1` | 63:0 | UINT | 1487 | not exercised by the N3 one-tile reference |
| MI-F053 | `taskReferenceAddr_DMA_CMX_1` | 0x170 | 8 | `taskReferenceAddr_DMA_CMX_1` | 63:0 | UINT | 1489 | not exercised by the N3 one-tile reference |
| MI-F054 | `taskReferenceCount_DMA_CMX_1` | 0x178 | 8 | `taskReferenceCount_DMA_CMX_1` | 63:0 | UINT | 1491 | checked on the N3 one-tile reference |
| MI-F055 | `taskReferenceR1_DMA_CMX_2` | 0x180 | 8 | `taskReferenceR1_DMA_CMX_2` | 63:0 | UINT | 1494 | not exercised by the N3 one-tile reference |
| MI-F056 | `taskReferenceR2_DMA_CMX_2` | 0x188 | 8 | `taskReferenceR2_DMA_CMX_2` | 63:0 | UINT | 1496 | not exercised by the N3 one-tile reference |
| MI-F057 | `taskReferenceR3_DMA_CMX_2` | 0x190 | 8 | `taskReferenceR3_DMA_CMX_2` | 63:0 | UINT | 1498 | not exercised by the N3 one-tile reference |
| MI-F058 | `taskReferenceAddr_DMA_CMX_2` | 0x198 | 8 | `taskReferenceAddr_DMA_CMX_2` | 63:0 | UINT | 1500 | not exercised by the N3 one-tile reference |
| MI-F059 | `taskReferenceCount_DMA_CMX_2` | 0x1A0 | 8 | `taskReferenceCount_DMA_CMX_2` | 63:0 | UINT | 1502 | not exercised by the N3 one-tile reference |
| MI-F060 | `taskReferenceR1_DMA_CMX_3` | 0x1A8 | 8 | `taskReferenceR1_DMA_CMX_3` | 63:0 | UINT | 1505 | not exercised by the N3 one-tile reference |
| MI-F061 | `taskReferenceR2_DMA_CMX_3` | 0x1B0 | 8 | `taskReferenceR2_DMA_CMX_3` | 63:0 | UINT | 1507 | not exercised by the N3 one-tile reference |
| MI-F062 | `taskReferenceR3_DMA_CMX_3` | 0x1B8 | 8 | `taskReferenceR3_DMA_CMX_3` | 63:0 | UINT | 1509 | not exercised by the N3 one-tile reference |
| MI-F063 | `taskReferenceAddr_DMA_CMX_3` | 0x1C0 | 8 | `taskReferenceAddr_DMA_CMX_3` | 63:0 | UINT | 1511 | not exercised by the N3 one-tile reference |
| MI-F064 | `taskReferenceCount_DMA_CMX_3` | 0x1C8 | 8 | `taskReferenceCount_DMA_CMX_3` | 63:0 | UINT | 1513 | not exercised by the N3 one-tile reference |
| MI-F065 | `taskReferenceR1_DMA_CMX_4` | 0x1D0 | 8 | `taskReferenceR1_DMA_CMX_4` | 63:0 | UINT | 1516 | not exercised by the N3 one-tile reference |
| MI-F066 | `taskReferenceR2_DMA_CMX_4` | 0x1D8 | 8 | `taskReferenceR2_DMA_CMX_4` | 63:0 | UINT | 1518 | not exercised by the N3 one-tile reference |
| MI-F067 | `taskReferenceR3_DMA_CMX_4` | 0x1E0 | 8 | `taskReferenceR3_DMA_CMX_4` | 63:0 | UINT | 1520 | not exercised by the N3 one-tile reference |
| MI-F068 | `taskReferenceAddr_DMA_CMX_4` | 0x1E8 | 8 | `taskReferenceAddr_DMA_CMX_4` | 63:0 | UINT | 1522 | not exercised by the N3 one-tile reference |
| MI-F069 | `taskReferenceCount_DMA_CMX_4` | 0x1F0 | 8 | `taskReferenceCount_DMA_CMX_4` | 63:0 | UINT | 1524 | not exercised by the N3 one-tile reference |
| MI-F070 | `taskReferenceR1_DMA_CMX_5` | 0x1F8 | 8 | `taskReferenceR1_DMA_CMX_5` | 63:0 | UINT | 1527 | not exercised by the N3 one-tile reference |
| MI-F071 | `taskReferenceR2_DMA_CMX_5` | 0x200 | 8 | `taskReferenceR2_DMA_CMX_5` | 63:0 | UINT | 1529 | not exercised by the N3 one-tile reference |
| MI-F072 | `taskReferenceR3_DMA_CMX_5` | 0x208 | 8 | `taskReferenceR3_DMA_CMX_5` | 63:0 | UINT | 1531 | not exercised by the N3 one-tile reference |
| MI-F073 | `taskReferenceAddr_DMA_CMX_5` | 0x210 | 8 | `taskReferenceAddr_DMA_CMX_5` | 63:0 | UINT | 1533 | not exercised by the N3 one-tile reference |
| MI-F074 | `taskReferenceCount_DMA_CMX_5` | 0x218 | 8 | `taskReferenceCount_DMA_CMX_5` | 63:0 | UINT | 1535 | not exercised by the N3 one-tile reference |
| MI-F075 | `taskReferenceR1_DPU_inv_0` | 0x220 | 8 | `taskReferenceR1_DPU_inv_0` | 63:0 | UINT | 1539 | not exercised by the N3 one-tile reference |
| MI-F076 | `taskReferenceR2_DPU_inv_0` | 0x228 | 8 | `taskReferenceR2_DPU_inv_0` | 63:0 | UINT | 1541 | not exercised by the N3 one-tile reference |
| MI-F077 | `taskReferenceR3_DPU_inv_0` | 0x230 | 8 | `taskReferenceR3_DPU_inv_0` | 63:0 | UINT | 1543 | not exercised by the N3 one-tile reference |
| MI-F078 | `taskReferenceAddr_DPU_inv_0` | 0x238 | 8 | `taskReferenceAddr_DPU_inv_0` | 63:0 | UINT | 1545 | not exercised by the N3 one-tile reference |
| MI-F079 | `taskReferenceCount_DPU_inv_0` | 0x240 | 8 | `taskReferenceCount_DPU_inv_0` | 63:0 | UINT | 1547 | checked on the N3 one-tile reference |
| MI-F080 | `taskReferenceR1_DPU_inv_1` | 0x248 | 8 | `taskReferenceR1_DPU_inv_1` | 63:0 | UINT | 1550 | not exercised by the N3 one-tile reference |
| MI-F081 | `taskReferenceR2_DPU_inv_1` | 0x250 | 8 | `taskReferenceR2_DPU_inv_1` | 63:0 | UINT | 1552 | not exercised by the N3 one-tile reference |
| MI-F082 | `taskReferenceR3_DPU_inv_1` | 0x258 | 8 | `taskReferenceR3_DPU_inv_1` | 63:0 | UINT | 1554 | not exercised by the N3 one-tile reference |
| MI-F083 | `taskReferenceAddr_DPU_inv_1` | 0x260 | 8 | `taskReferenceAddr_DPU_inv_1` | 63:0 | UINT | 1556 | not exercised by the N3 one-tile reference |
| MI-F084 | `taskReferenceCount_DPU_inv_1` | 0x268 | 8 | `taskReferenceCount_DPU_inv_1` | 63:0 | UINT | 1558 | not exercised by the N3 one-tile reference |
| MI-F085 | `taskReferenceR1_DPU_inv_2` | 0x270 | 8 | `taskReferenceR1_DPU_inv_2` | 63:0 | UINT | 1561 | not exercised by the N3 one-tile reference |
| MI-F086 | `taskReferenceR2_DPU_inv_2` | 0x278 | 8 | `taskReferenceR2_DPU_inv_2` | 63:0 | UINT | 1563 | not exercised by the N3 one-tile reference |
| MI-F087 | `taskReferenceR3_DPU_inv_2` | 0x280 | 8 | `taskReferenceR3_DPU_inv_2` | 63:0 | UINT | 1565 | not exercised by the N3 one-tile reference |
| MI-F088 | `taskReferenceAddr_DPU_inv_2` | 0x288 | 8 | `taskReferenceAddr_DPU_inv_2` | 63:0 | UINT | 1567 | not exercised by the N3 one-tile reference |
| MI-F089 | `taskReferenceCount_DPU_inv_2` | 0x290 | 8 | `taskReferenceCount_DPU_inv_2` | 63:0 | UINT | 1569 | not exercised by the N3 one-tile reference |
| MI-F090 | `taskReferenceR1_DPU_inv_3` | 0x298 | 8 | `taskReferenceR1_DPU_inv_3` | 63:0 | UINT | 1572 | not exercised by the N3 one-tile reference |
| MI-F091 | `taskReferenceR2_DPU_inv_3` | 0x2A0 | 8 | `taskReferenceR2_DPU_inv_3` | 63:0 | UINT | 1574 | not exercised by the N3 one-tile reference |
| MI-F092 | `taskReferenceR3_DPU_inv_3` | 0x2A8 | 8 | `taskReferenceR3_DPU_inv_3` | 63:0 | UINT | 1576 | not exercised by the N3 one-tile reference |
| MI-F093 | `taskReferenceAddr_DPU_inv_3` | 0x2B0 | 8 | `taskReferenceAddr_DPU_inv_3` | 63:0 | UINT | 1578 | not exercised by the N3 one-tile reference |
| MI-F094 | `taskReferenceCount_DPU_inv_3` | 0x2B8 | 8 | `taskReferenceCount_DPU_inv_3` | 63:0 | UINT | 1580 | not exercised by the N3 one-tile reference |
| MI-F095 | `taskReferenceR1_DPU_inv_4` | 0x2C0 | 8 | `taskReferenceR1_DPU_inv_4` | 63:0 | UINT | 1583 | not exercised by the N3 one-tile reference |
| MI-F096 | `taskReferenceR2_DPU_inv_4` | 0x2C8 | 8 | `taskReferenceR2_DPU_inv_4` | 63:0 | UINT | 1585 | not exercised by the N3 one-tile reference |
| MI-F097 | `taskReferenceR3_DPU_inv_4` | 0x2D0 | 8 | `taskReferenceR3_DPU_inv_4` | 63:0 | UINT | 1587 | not exercised by the N3 one-tile reference |
| MI-F098 | `taskReferenceAddr_DPU_inv_4` | 0x2D8 | 8 | `taskReferenceAddr_DPU_inv_4` | 63:0 | UINT | 1589 | not exercised by the N3 one-tile reference |
| MI-F099 | `taskReferenceCount_DPU_inv_4` | 0x2E0 | 8 | `taskReferenceCount_DPU_inv_4` | 63:0 | UINT | 1591 | not exercised by the N3 one-tile reference |
| MI-F100 | `taskReferenceR1_DPU_inv_5` | 0x2E8 | 8 | `taskReferenceR1_DPU_inv_5` | 63:0 | UINT | 1594 | not exercised by the N3 one-tile reference |
| MI-F101 | `taskReferenceR2_DPU_inv_5` | 0x2F0 | 8 | `taskReferenceR2_DPU_inv_5` | 63:0 | UINT | 1596 | not exercised by the N3 one-tile reference |
| MI-F102 | `taskReferenceR3_DPU_inv_5` | 0x2F8 | 8 | `taskReferenceR3_DPU_inv_5` | 63:0 | UINT | 1598 | not exercised by the N3 one-tile reference |
| MI-F103 | `taskReferenceAddr_DPU_inv_5` | 0x300 | 8 | `taskReferenceAddr_DPU_inv_5` | 63:0 | UINT | 1600 | not exercised by the N3 one-tile reference |
| MI-F104 | `taskReferenceCount_DPU_inv_5` | 0x308 | 8 | `taskReferenceCount_DPU_inv_5` | 63:0 | UINT | 1602 | not exercised by the N3 one-tile reference |
| MI-F105 | `taskReferenceR1_DPU_var_0` | 0x310 | 8 | `taskReferenceR1_DPU_var_0` | 63:0 | UINT | 1606 | not exercised by the N3 one-tile reference |
| MI-F106 | `taskReferenceR2_DPU_var_0` | 0x318 | 8 | `taskReferenceR2_DPU_var_0` | 63:0 | UINT | 1608 | not exercised by the N3 one-tile reference |
| MI-F107 | `taskReferenceR3_DPU_var_0` | 0x320 | 8 | `taskReferenceR3_DPU_var_0` | 63:0 | UINT | 1610 | not exercised by the N3 one-tile reference |
| MI-F108 | `taskReferenceAddr_DPU_var_0` | 0x328 | 8 | `taskReferenceAddr_DPU_var_0` | 63:0 | UINT | 1612 | not exercised by the N3 one-tile reference |
| MI-F109 | `taskReferenceCount_DPU_var_0` | 0x330 | 8 | `taskReferenceCount_DPU_var_0` | 63:0 | UINT | 1614 | checked on the N3 one-tile reference |
| MI-F110 | `taskReferenceR1_DPU_var_1` | 0x338 | 8 | `taskReferenceR1_DPU_var_1` | 63:0 | UINT | 1617 | not exercised by the N3 one-tile reference |
| MI-F111 | `taskReferenceR2_DPU_var_1` | 0x340 | 8 | `taskReferenceR2_DPU_var_1` | 63:0 | UINT | 1619 | not exercised by the N3 one-tile reference |
| MI-F112 | `taskReferenceR3_DPU_var_1` | 0x348 | 8 | `taskReferenceR3_DPU_var_1` | 63:0 | UINT | 1621 | not exercised by the N3 one-tile reference |
| MI-F113 | `taskReferenceAddr_DPU_var_1` | 0x350 | 8 | `taskReferenceAddr_DPU_var_1` | 63:0 | UINT | 1623 | not exercised by the N3 one-tile reference |
| MI-F114 | `taskReferenceCount_DPU_var_1` | 0x358 | 8 | `taskReferenceCount_DPU_var_1` | 63:0 | UINT | 1625 | not exercised by the N3 one-tile reference |
| MI-F115 | `taskReferenceR1_DPU_var_2` | 0x360 | 8 | `taskReferenceR1_DPU_var_2` | 63:0 | UINT | 1628 | not exercised by the N3 one-tile reference |
| MI-F116 | `taskReferenceR2_DPU_var_2` | 0x368 | 8 | `taskReferenceR2_DPU_var_2` | 63:0 | UINT | 1630 | not exercised by the N3 one-tile reference |
| MI-F117 | `taskReferenceR3_DPU_var_2` | 0x370 | 8 | `taskReferenceR3_DPU_var_2` | 63:0 | UINT | 1632 | not exercised by the N3 one-tile reference |
| MI-F118 | `taskReferenceAddr_DPU_var_2` | 0x378 | 8 | `taskReferenceAddr_DPU_var_2` | 63:0 | UINT | 1634 | not exercised by the N3 one-tile reference |
| MI-F119 | `taskReferenceCount_DPU_var_2` | 0x380 | 8 | `taskReferenceCount_DPU_var_2` | 63:0 | UINT | 1636 | not exercised by the N3 one-tile reference |
| MI-F120 | `taskReferenceR1_DPU_var_3` | 0x388 | 8 | `taskReferenceR1_DPU_var_3` | 63:0 | UINT | 1639 | not exercised by the N3 one-tile reference |
| MI-F121 | `taskReferenceR2_DPU_var_3` | 0x390 | 8 | `taskReferenceR2_DPU_var_3` | 63:0 | UINT | 1641 | not exercised by the N3 one-tile reference |
| MI-F122 | `taskReferenceR3_DPU_var_3` | 0x398 | 8 | `taskReferenceR3_DPU_var_3` | 63:0 | UINT | 1643 | not exercised by the N3 one-tile reference |
| MI-F123 | `taskReferenceAddr_DPU_var_3` | 0x3A0 | 8 | `taskReferenceAddr_DPU_var_3` | 63:0 | UINT | 1645 | not exercised by the N3 one-tile reference |
| MI-F124 | `taskReferenceCount_DPU_var_3` | 0x3A8 | 8 | `taskReferenceCount_DPU_var_3` | 63:0 | UINT | 1647 | not exercised by the N3 one-tile reference |
| MI-F125 | `taskReferenceR1_DPU_var_4` | 0x3B0 | 8 | `taskReferenceR1_DPU_var_4` | 63:0 | UINT | 1650 | not exercised by the N3 one-tile reference |
| MI-F126 | `taskReferenceR2_DPU_var_4` | 0x3B8 | 8 | `taskReferenceR2_DPU_var_4` | 63:0 | UINT | 1652 | not exercised by the N3 one-tile reference |
| MI-F127 | `taskReferenceR3_DPU_var_4` | 0x3C0 | 8 | `taskReferenceR3_DPU_var_4` | 63:0 | UINT | 1654 | not exercised by the N3 one-tile reference |
| MI-F128 | `taskReferenceAddr_DPU_var_4` | 0x3C8 | 8 | `taskReferenceAddr_DPU_var_4` | 63:0 | UINT | 1656 | not exercised by the N3 one-tile reference |
| MI-F129 | `taskReferenceCount_DPU_var_4` | 0x3D0 | 8 | `taskReferenceCount_DPU_var_4` | 63:0 | UINT | 1658 | not exercised by the N3 one-tile reference |
| MI-F130 | `taskReferenceR1_DPU_var_5` | 0x3D8 | 8 | `taskReferenceR1_DPU_var_5` | 63:0 | UINT | 1661 | not exercised by the N3 one-tile reference |
| MI-F131 | `taskReferenceR2_DPU_var_5` | 0x3E0 | 8 | `taskReferenceR2_DPU_var_5` | 63:0 | UINT | 1663 | not exercised by the N3 one-tile reference |
| MI-F132 | `taskReferenceR3_DPU_var_5` | 0x3E8 | 8 | `taskReferenceR3_DPU_var_5` | 63:0 | UINT | 1665 | not exercised by the N3 one-tile reference |
| MI-F133 | `taskReferenceAddr_DPU_var_5` | 0x3F0 | 8 | `taskReferenceAddr_DPU_var_5` | 63:0 | UINT | 1667 | not exercised by the N3 one-tile reference |
| MI-F134 | `taskReferenceCount_DPU_var_5` | 0x3F8 | 8 | `taskReferenceCount_DPU_var_5` | 63:0 | UINT | 1669 | not exercised by the N3 one-tile reference |
| MI-F135 | `taskReferenceR1_ActKernel_range_0` | 0x400 | 8 | `taskReferenceR1_ActKernel_range_0` | 63:0 | UINT | 1673 | not exercised by the N3 one-tile reference |
| MI-F136 | `taskReferenceR2_ActKernel_range_0` | 0x408 | 8 | `taskReferenceR2_ActKernel_range_0` | 63:0 | UINT | 1675 | not exercised by the N3 one-tile reference |
| MI-F137 | `taskReferenceR3_ActKernel_range_0` | 0x410 | 8 | `taskReferenceR3_ActKernel_range_0` | 63:0 | UINT | 1677 | not exercised by the N3 one-tile reference |
| MI-F138 | `taskReferenceAddr_ActKernel_range_0` | 0x418 | 8 | `taskReferenceAddr_ActKernel_range_0` | 63:0 | UINT | 1679 | not exercised by the N3 one-tile reference |
| MI-F139 | `taskReferenceCount_ActKernel_range_0` | 0x420 | 8 | `taskReferenceCount_ActKernel_range_0` | 63:0 | UINT | 1681 | not exercised by the N3 one-tile reference |
| MI-F140 | `taskReferenceR1_ActKernel_range_1` | 0x428 | 8 | `taskReferenceR1_ActKernel_range_1` | 63:0 | UINT | 1684 | not exercised by the N3 one-tile reference |
| MI-F141 | `taskReferenceR2_ActKernel_range_1` | 0x430 | 8 | `taskReferenceR2_ActKernel_range_1` | 63:0 | UINT | 1686 | not exercised by the N3 one-tile reference |
| MI-F142 | `taskReferenceR3_ActKernel_range_1` | 0x438 | 8 | `taskReferenceR3_ActKernel_range_1` | 63:0 | UINT | 1688 | not exercised by the N3 one-tile reference |
| MI-F143 | `taskReferenceAddr_ActKernel_range_1` | 0x440 | 8 | `taskReferenceAddr_ActKernel_range_1` | 63:0 | UINT | 1690 | not exercised by the N3 one-tile reference |
| MI-F144 | `taskReferenceCount_ActKernel_range_1` | 0x448 | 8 | `taskReferenceCount_ActKernel_range_1` | 63:0 | UINT | 1692 | not exercised by the N3 one-tile reference |
| MI-F145 | `taskReferenceR1_ActKernel_range_2` | 0x450 | 8 | `taskReferenceR1_ActKernel_range_2` | 63:0 | UINT | 1695 | not exercised by the N3 one-tile reference |
| MI-F146 | `taskReferenceR2_ActKernel_range_2` | 0x458 | 8 | `taskReferenceR2_ActKernel_range_2` | 63:0 | UINT | 1697 | not exercised by the N3 one-tile reference |
| MI-F147 | `taskReferenceR3_ActKernel_range_2` | 0x460 | 8 | `taskReferenceR3_ActKernel_range_2` | 63:0 | UINT | 1699 | not exercised by the N3 one-tile reference |
| MI-F148 | `taskReferenceAddr_ActKernel_range_2` | 0x468 | 8 | `taskReferenceAddr_ActKernel_range_2` | 63:0 | UINT | 1701 | not exercised by the N3 one-tile reference |
| MI-F149 | `taskReferenceCount_ActKernel_range_2` | 0x470 | 8 | `taskReferenceCount_ActKernel_range_2` | 63:0 | UINT | 1703 | not exercised by the N3 one-tile reference |
| MI-F150 | `taskReferenceR1_ActKernel_range_3` | 0x478 | 8 | `taskReferenceR1_ActKernel_range_3` | 63:0 | UINT | 1706 | not exercised by the N3 one-tile reference |
| MI-F151 | `taskReferenceR2_ActKernel_range_3` | 0x480 | 8 | `taskReferenceR2_ActKernel_range_3` | 63:0 | UINT | 1708 | not exercised by the N3 one-tile reference |
| MI-F152 | `taskReferenceR3_ActKernel_range_3` | 0x488 | 8 | `taskReferenceR3_ActKernel_range_3` | 63:0 | UINT | 1710 | not exercised by the N3 one-tile reference |
| MI-F153 | `taskReferenceAddr_ActKernel_range_3` | 0x490 | 8 | `taskReferenceAddr_ActKernel_range_3` | 63:0 | UINT | 1712 | not exercised by the N3 one-tile reference |
| MI-F154 | `taskReferenceCount_ActKernel_range_3` | 0x498 | 8 | `taskReferenceCount_ActKernel_range_3` | 63:0 | UINT | 1714 | not exercised by the N3 one-tile reference |
| MI-F155 | `taskReferenceR1_ActKernel_range_4` | 0x4A0 | 8 | `taskReferenceR1_ActKernel_range_4` | 63:0 | UINT | 1717 | not exercised by the N3 one-tile reference |
| MI-F156 | `taskReferenceR2_ActKernel_range_4` | 0x4A8 | 8 | `taskReferenceR2_ActKernel_range_4` | 63:0 | UINT | 1719 | not exercised by the N3 one-tile reference |
| MI-F157 | `taskReferenceR3_ActKernel_range_4` | 0x4B0 | 8 | `taskReferenceR3_ActKernel_range_4` | 63:0 | UINT | 1721 | not exercised by the N3 one-tile reference |
| MI-F158 | `taskReferenceAddr_ActKernel_range_4` | 0x4B8 | 8 | `taskReferenceAddr_ActKernel_range_4` | 63:0 | UINT | 1723 | not exercised by the N3 one-tile reference |
| MI-F159 | `taskReferenceCount_ActKernel_range_4` | 0x4C0 | 8 | `taskReferenceCount_ActKernel_range_4` | 63:0 | UINT | 1725 | not exercised by the N3 one-tile reference |
| MI-F160 | `taskReferenceR1_ActKernel_range_5` | 0x4C8 | 8 | `taskReferenceR1_ActKernel_range_5` | 63:0 | UINT | 1728 | not exercised by the N3 one-tile reference |
| MI-F161 | `taskReferenceR2_ActKernel_range_5` | 0x4D0 | 8 | `taskReferenceR2_ActKernel_range_5` | 63:0 | UINT | 1730 | not exercised by the N3 one-tile reference |
| MI-F162 | `taskReferenceR3_ActKernel_range_5` | 0x4D8 | 8 | `taskReferenceR3_ActKernel_range_5` | 63:0 | UINT | 1732 | not exercised by the N3 one-tile reference |
| MI-F163 | `taskReferenceAddr_ActKernel_range_5` | 0x4E0 | 8 | `taskReferenceAddr_ActKernel_range_5` | 63:0 | UINT | 1734 | not exercised by the N3 one-tile reference |
| MI-F164 | `taskReferenceCount_ActKernel_range_5` | 0x4E8 | 8 | `taskReferenceCount_ActKernel_range_5` | 63:0 | UINT | 1736 | not exercised by the N3 one-tile reference |
| MI-F165 | `taskReferenceR1_ActKernel_invo_0` | 0x4F0 | 8 | `taskReferenceR1_ActKernel_invo_0` | 63:0 | UINT | 1740 | not exercised by the N3 one-tile reference |
| MI-F166 | `taskReferenceR2_ActKernel_invo_0` | 0x4F8 | 8 | `taskReferenceR2_ActKernel_invo_0` | 63:0 | UINT | 1742 | not exercised by the N3 one-tile reference |
| MI-F167 | `taskReferenceR3_ActKernel_invo_0` | 0x500 | 8 | `taskReferenceR3_ActKernel_invo_0` | 63:0 | UINT | 1744 | not exercised by the N3 one-tile reference |
| MI-F168 | `taskReferenceAddr_ActKernel_invo_0` | 0x508 | 8 | `taskReferenceAddr_ActKernel_invo_0` | 63:0 | UINT | 1746 | not exercised by the N3 one-tile reference |
| MI-F169 | `taskReferenceCount_ActKernel_invo_0` | 0x510 | 8 | `taskReferenceCount_ActKernel_invo_0` | 63:0 | UINT | 1748 | not exercised by the N3 one-tile reference |
| MI-F170 | `taskReferenceR1_ActKernel_invo_1` | 0x518 | 8 | `taskReferenceR1_ActKernel_invo_1` | 63:0 | UINT | 1751 | not exercised by the N3 one-tile reference |
| MI-F171 | `taskReferenceR2_ActKernel_invo_1` | 0x520 | 8 | `taskReferenceR2_ActKernel_invo_1` | 63:0 | UINT | 1753 | not exercised by the N3 one-tile reference |
| MI-F172 | `taskReferenceR3_ActKernel_invo_1` | 0x528 | 8 | `taskReferenceR3_ActKernel_invo_1` | 63:0 | UINT | 1755 | not exercised by the N3 one-tile reference |
| MI-F173 | `taskReferenceAddr_ActKernel_invo_1` | 0x530 | 8 | `taskReferenceAddr_ActKernel_invo_1` | 63:0 | UINT | 1757 | not exercised by the N3 one-tile reference |
| MI-F174 | `taskReferenceCount_ActKernel_invo_1` | 0x538 | 8 | `taskReferenceCount_ActKernel_invo_1` | 63:0 | UINT | 1759 | not exercised by the N3 one-tile reference |
| MI-F175 | `taskReferenceR1_ActKernel_invo_2` | 0x540 | 8 | `taskReferenceR1_ActKernel_invo_2` | 63:0 | UINT | 1762 | not exercised by the N3 one-tile reference |
| MI-F176 | `taskReferenceR2_ActKernel_invo_2` | 0x548 | 8 | `taskReferenceR2_ActKernel_invo_2` | 63:0 | UINT | 1764 | not exercised by the N3 one-tile reference |
| MI-F177 | `taskReferenceR3_ActKernel_invo_2` | 0x550 | 8 | `taskReferenceR3_ActKernel_invo_2` | 63:0 | UINT | 1766 | not exercised by the N3 one-tile reference |
| MI-F178 | `taskReferenceAddr_ActKernel_invo_2` | 0x558 | 8 | `taskReferenceAddr_ActKernel_invo_2` | 63:0 | UINT | 1768 | not exercised by the N3 one-tile reference |
| MI-F179 | `taskReferenceCount_ActKernel_invo_2` | 0x560 | 8 | `taskReferenceCount_ActKernel_invo_2` | 63:0 | UINT | 1770 | not exercised by the N3 one-tile reference |
| MI-F180 | `taskReferenceR1_ActKernel_invo_3` | 0x568 | 8 | `taskReferenceR1_ActKernel_invo_3` | 63:0 | UINT | 1773 | not exercised by the N3 one-tile reference |
| MI-F181 | `taskReferenceR2_ActKernel_invo_3` | 0x570 | 8 | `taskReferenceR2_ActKernel_invo_3` | 63:0 | UINT | 1775 | not exercised by the N3 one-tile reference |
| MI-F182 | `taskReferenceR3_ActKernel_invo_3` | 0x578 | 8 | `taskReferenceR3_ActKernel_invo_3` | 63:0 | UINT | 1777 | not exercised by the N3 one-tile reference |
| MI-F183 | `taskReferenceAddr_ActKernel_invo_3` | 0x580 | 8 | `taskReferenceAddr_ActKernel_invo_3` | 63:0 | UINT | 1779 | not exercised by the N3 one-tile reference |
| MI-F184 | `taskReferenceCount_ActKernel_invo_3` | 0x588 | 8 | `taskReferenceCount_ActKernel_invo_3` | 63:0 | UINT | 1781 | not exercised by the N3 one-tile reference |
| MI-F185 | `taskReferenceR1_ActKernel_invo_4` | 0x590 | 8 | `taskReferenceR1_ActKernel_invo_4` | 63:0 | UINT | 1784 | not exercised by the N3 one-tile reference |
| MI-F186 | `taskReferenceR2_ActKernel_invo_4` | 0x598 | 8 | `taskReferenceR2_ActKernel_invo_4` | 63:0 | UINT | 1786 | not exercised by the N3 one-tile reference |
| MI-F187 | `taskReferenceR3_ActKernel_invo_4` | 0x5A0 | 8 | `taskReferenceR3_ActKernel_invo_4` | 63:0 | UINT | 1788 | not exercised by the N3 one-tile reference |
| MI-F188 | `taskReferenceAddr_ActKernel_invo_4` | 0x5A8 | 8 | `taskReferenceAddr_ActKernel_invo_4` | 63:0 | UINT | 1790 | not exercised by the N3 one-tile reference |
| MI-F189 | `taskReferenceCount_ActKernel_invo_4` | 0x5B0 | 8 | `taskReferenceCount_ActKernel_invo_4` | 63:0 | UINT | 1792 | not exercised by the N3 one-tile reference |
| MI-F190 | `taskReferenceR1_ActKernel_invo_5` | 0x5B8 | 8 | `taskReferenceR1_ActKernel_invo_5` | 63:0 | UINT | 1795 | not exercised by the N3 one-tile reference |
| MI-F191 | `taskReferenceR2_ActKernel_invo_5` | 0x5C0 | 8 | `taskReferenceR2_ActKernel_invo_5` | 63:0 | UINT | 1797 | not exercised by the N3 one-tile reference |
| MI-F192 | `taskReferenceR3_ActKernel_invo_5` | 0x5C8 | 8 | `taskReferenceR3_ActKernel_invo_5` | 63:0 | UINT | 1799 | not exercised by the N3 one-tile reference |
| MI-F193 | `taskReferenceAddr_ActKernel_invo_5` | 0x5D0 | 8 | `taskReferenceAddr_ActKernel_invo_5` | 63:0 | UINT | 1801 | not exercised by the N3 one-tile reference |
| MI-F194 | `taskReferenceCount_ActKernel_invo_5` | 0x5D8 | 8 | `taskReferenceCount_ActKernel_invo_5` | 63:0 | UINT | 1803 | not exercised by the N3 one-tile reference |
| MI-F195 | `miMediaDeprecated_0` | 0x5E0 | 8 | `miMediaDeprecated_0` | 63:0 | UINT | 1807 | not exercised by the N3 one-tile reference |
| MI-F196 | `miMediaDeprecated_1` | 0x5E8 | 8 | `miMediaDeprecated_1` | 63:0 | UINT | 1809 | not exercised by the N3 one-tile reference |
| MI-F197 | `miMediaDeprecated_2` | 0x5F0 | 8 | `miMediaDeprecated_2` | 63:0 | UINT | 1811 | not exercised by the N3 one-tile reference |
| MI-F198 | `miMediaDeprecated_3` | 0x5F8 | 8 | `miMediaDeprecated_3` | 63:0 | UINT | 1813 | not exercised by the N3 one-tile reference |
| MI-F199 | `miMediaDeprecated_4` | 0x600 | 8 | `miMediaDeprecated_4` | 63:0 | UINT | 1815 | not exercised by the N3 one-tile reference |
| MI-F200 | `taskReferenceR1_BarrierConfig` | 0x608 | 8 | `taskReferenceR1_BarrierConfig` | 63:0 | UINT | 1819 | not exercised by the N3 one-tile reference |
| MI-F201 | `taskReferenceR2_BarrierConfig` | 0x610 | 8 | `taskReferenceR2_BarrierConfig` | 63:0 | UINT | 1821 | not exercised by the N3 one-tile reference |
| MI-F202 | `taskReferenceR3_BarrierConfig` | 0x618 | 8 | `taskReferenceR3_BarrierConfig` | 63:0 | UINT | 1823 | not exercised by the N3 one-tile reference |
| MI-F203 | `taskReferenceAddr_BarrierConfig` | 0x620 | 8 | `taskReferenceAddr_BarrierConfig` | 63:0 | UINT | 1825 | not exercised by the N3 one-tile reference |
| MI-F204 | `taskReferenceCount_BarrierConfig` | 0x628 | 8 | `taskReferenceCount_BarrierConfig` | 63:0 | UINT | 1827 | checked on the N3 one-tile reference |
| MI-F205 | `MiNNRTCfg_reserved` | 0x630 | 8 | `MiNNRTCfg_reserved` | 63:0 | UINT | 1831 | not exercised by the N3 one-tile reference |
| MI-F206 | `MiNNRTCfg_runtime_entry` | 0x638 | 8 | `MiNNRTCfg_runtime_entry` | 63:0 | UINT | 1834 | not exercised by the N3 one-tile reference |
| MI-F207 | `MiNNRTCfg_act_rt_window_base` | 0x640 | 8 | `MiNNRTCfg_act_rt_window_base` | 63:0 | UINT | 1837 | not exercised by the N3 one-tile reference |
| MI-F208 | `MiNNRTCfg_stack_0` | 0x648 | 4 | `MiNNRTCfg_stack_0` | 31:0 | UINT | 1841 | checked on the N3 one-tile reference |
| MI-F209 | `MiNNRTCfg_stack_1` | 0x64C | 4 | `MiNNRTCfg_stack_1` | 31:0 | UINT | 1843 | checked on the N3 one-tile reference |
| MI-F210 | `MiNNRTCfg_stack_2` | 0x650 | 4 | `MiNNRTCfg_stack_2` | 31:0 | UINT | 1845 | not exercised by the N3 one-tile reference |
| MI-F211 | `MiNNRTCfg_stack_3` | 0x654 | 4 | `MiNNRTCfg_stack_3` | 31:0 | UINT | 1847 | not exercised by the N3 one-tile reference |
| MI-F212 | `MiNNRTCfg_stack_4` | 0x658 | 4 | `MiNNRTCfg_stack_4` | 31:0 | UINT | 1849 | not exercised by the N3 one-tile reference |
| MI-F213 | `MiNNRTCfg_stack_5` | 0x65C | 4 | `MiNNRTCfg_stack_5` | 31:0 | UINT | 1851 | not exercised by the N3 one-tile reference |
| MI-F214 | `MiNNRTCfg_stack_6` | 0x660 | 4 | `MiNNRTCfg_stack_6` | 31:0 | UINT | 1853 | not exercised by the N3 one-tile reference |
| MI-F215 | `MiNNRTCfg_stack_7` | 0x664 | 4 | `MiNNRTCfg_stack_7` | 31:0 | UINT | 1855 | not exercised by the N3 one-tile reference |
| MI-F216 | `MiNNRTCfg_stack_8` | 0x668 | 4 | `MiNNRTCfg_stack_8` | 31:0 | UINT | 1857 | not exercised by the N3 one-tile reference |
| MI-F217 | `MiNNRTCfg_stack_9` | 0x66C | 4 | `MiNNRTCfg_stack_9` | 31:0 | UINT | 1859 | not exercised by the N3 one-tile reference |
| MI-F218 | `MiNNRTCfg_stack_10` | 0x670 | 4 | `MiNNRTCfg_stack_10` | 31:0 | UINT | 1861 | not exercised by the N3 one-tile reference |
| MI-F219 | `MiNNRTCfg_stack_11` | 0x674 | 4 | `MiNNRTCfg_stack_11` | 31:0 | UINT | 1863 | not exercised by the N3 one-tile reference |
| MI-F220 | `MiNNRTCfg_stack_size` | 0x678 | 4 | `MiNNRTCfg_stack_size` | 31:0 | UINT | 1866 | checked on the N3 one-tile reference |
| MI-F221 | `MiNNRTCfg_deprecated1` | 0x67C | 4 | `MiNNRTCfg_deprecated1` | 31:0 | UINT | 1869 | not exercised by the N3 one-tile reference |
| MI-F222 | `MiNNRTCfg_perf_metrics_mask` | 0x680 | 4 | `MiNNRTCfg_perf_metrics_mask` | 31:0 | UINT | 1872 | not exercised by the N3 one-tile reference |
| MI-F223 | `MiNNRTCfg_runtime_version` | 0x684 | 4 | `MiNNRTCfg_runtime_version` | 31:0 | UINT | 1875 | not exercised by the N3 one-tile reference |
| MI-F224 | `MiNNRTCfg_use_schedule_embedded_rt` | 0x688 | 1 | `MiNNRTCfg_use_schedule_embedded_rt` | 7:0 | UINT | 1878 | not exercised by the N3 one-tile reference |
| MI-F225 | `MiNNRTCfg_deprecated3` | 0x689 | 1 | `MiNNRTCfg_deprecated3` | 7:0 | UINT | 1881 | not exercised by the N3 one-tile reference |
| MI-F226 | `MiNNRTCfg_pad_6` | 0x68A | 6 | `MiNNRTCfg_pad_6` | 47:0 | UINT | 1884 | not exercised by the N3 one-tile reference |
| MI-F227 | `MihHwpWorkpointCfgAddr` | 0x690 | 8 | `MihHwpWorkpointCfgAddr` | 63:0 | UINT | 1888 | not exercised by the N3 one-tile reference |
| MI-F228 | `taskReferenceR1_ManagedInference` | 0x698 | 8 | `taskReferenceR1_ManagedInference` | 63:0 | UINT | 1892 | not exercised by the N3 one-tile reference |
| MI-F229 | `taskReferenceR2_ManagedInference` | 0x6A0 | 8 | `taskReferenceR2_ManagedInference` | 63:0 | UINT | 1894 | not exercised by the N3 one-tile reference |
| MI-F230 | `taskReferenceR3_ManagedInference` | 0x6A8 | 8 | `taskReferenceR3_ManagedInference` | 63:0 | UINT | 1896 | not exercised by the N3 one-tile reference |
| MI-F231 | `taskReferenceAddr_ManagedInference` | 0x6B0 | 8 | `taskReferenceAddr_ManagedInference` | 63:0 | UINT | 1898 | not exercised by the N3 one-tile reference |
| MI-F232 | `taskReferenceCount_ManagedInference` | 0x6B8 | 8 | `taskReferenceCount_ManagedInference` | 63:0 | UINT | 1900 | not exercised by the N3 one-tile reference |
<!-- END GENERATED mapped_inference -->

### Generated: managed mapped inference

`VpuManagedMappedInference`, 704 bytes (added by N3).

<!-- BEGIN GENERATED managed_mapped_inference -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| MMI-F001 | `MMI_vpu_nnrt_api_ver` | 0x000 | 4 | `MMI_vpu_nnrt_api_ver` | 31:0 | UINT | 2067 | checked on the N3 one-tile reference |
| MMI-F002 | `MMI_final_barrier` | 0x004 | 4 | `MMI_final_barrier` | 31:0 | UINT | 2071 | checked on the N3 one-tile reference |
| MMI-F003 | `taskReferenceR1_MMI_work_item` | 0x008 | 8 | `taskReferenceR1_MMI_work_item` | 63:0 | UINT | 2075 | not exercised by the N3 one-tile reference |
| MMI-F004 | `taskReferenceR2_MMI_work_item` | 0x010 | 8 | `taskReferenceR2_MMI_work_item` | 63:0 | UINT | 2077 | not exercised by the N3 one-tile reference |
| MMI-F005 | `taskReferenceR3_MMI_work_item` | 0x018 | 8 | `taskReferenceR3_MMI_work_item` | 63:0 | UINT | 2079 | not exercised by the N3 one-tile reference |
| MMI-F006 | `taskReferenceAddr_MMI_work_item` | 0x020 | 8 | `taskReferenceAddr_MMI_work_item` | 63:0 | UINT | 2081 | not exercised by the N3 one-tile reference |
| MMI-F007 | `taskReferenceCount_MMI_work_item` | 0x028 | 8 | `taskReferenceCount_MMI_work_item` | 63:0 | UINT | 2083 | checked on the N3 one-tile reference |
| MMI-F008 | `taskReferenceR1_MMI_task_configs` | 0x030 | 8 | `taskReferenceR1_MMI_task_configs` | 63:0 | UINT | 2087 | not exercised by the N3 one-tile reference |
| MMI-F009 | `taskReferenceR2_MMI_task_configs` | 0x038 | 8 | `taskReferenceR2_MMI_task_configs` | 63:0 | UINT | 2089 | not exercised by the N3 one-tile reference |
| MMI-F010 | `taskReferenceR3_MMI_task_configs` | 0x040 | 8 | `taskReferenceR3_MMI_task_configs` | 63:0 | UINT | 2091 | not exercised by the N3 one-tile reference |
| MMI-F011 | `taskReferenceAddr_MMI_task_configs` | 0x048 | 8 | `taskReferenceAddr_MMI_task_configs` | 63:0 | UINT | 2093 | not exercised by the N3 one-tile reference |
| MMI-F012 | `taskReferenceCount_MMI_task_configs` | 0x050 | 8 | `taskReferenceCount_MMI_task_configs` | 63:0 | UINT | 2095 | checked on the N3 one-tile reference |
| MMI-F013 | `taskReferenceR1_MMI_reserved0_0` | 0x058 | 8 | `taskReferenceR1_MMI_reserved0_0` | 63:0 | UINT | 2099 | not exercised by the N3 one-tile reference |
| MMI-F014 | `taskReferenceR2_MMI_reserved0_0` | 0x060 | 8 | `taskReferenceR2_MMI_reserved0_0` | 63:0 | UINT | 2101 | not exercised by the N3 one-tile reference |
| MMI-F015 | `taskReferenceR3_MMI_reserved0_0` | 0x068 | 8 | `taskReferenceR3_MMI_reserved0_0` | 63:0 | UINT | 2103 | not exercised by the N3 one-tile reference |
| MMI-F016 | `taskReferenceAddr_MMI_reserved0_0` | 0x070 | 8 | `taskReferenceAddr_MMI_reserved0_0` | 63:0 | UINT | 2105 | not exercised by the N3 one-tile reference |
| MMI-F017 | `taskReferenceCount_MMI_reserved0_0` | 0x078 | 8 | `taskReferenceCount_MMI_reserved0_0` | 63:0 | UINT | 2107 | not exercised by the N3 one-tile reference |
| MMI-F018 | `taskReferenceR1_MMI_reserved0_1` | 0x080 | 8 | `taskReferenceR1_MMI_reserved0_1` | 63:0 | UINT | 2110 | not exercised by the N3 one-tile reference |
| MMI-F019 | `taskReferenceR2_MMI_reserved0_1` | 0x088 | 8 | `taskReferenceR2_MMI_reserved0_1` | 63:0 | UINT | 2112 | not exercised by the N3 one-tile reference |
| MMI-F020 | `taskReferenceR3_MMI_reserved0_1` | 0x090 | 8 | `taskReferenceR3_MMI_reserved0_1` | 63:0 | UINT | 2114 | not exercised by the N3 one-tile reference |
| MMI-F021 | `taskReferenceAddr_MMI_reserved0_1` | 0x098 | 8 | `taskReferenceAddr_MMI_reserved0_1` | 63:0 | UINT | 2116 | not exercised by the N3 one-tile reference |
| MMI-F022 | `taskReferenceCount_MMI_reserved0_1` | 0x0A0 | 8 | `taskReferenceCount_MMI_reserved0_1` | 63:0 | UINT | 2118 | not exercised by the N3 one-tile reference |
| MMI-F023 | `taskReferenceR1_MMI_reserved0_2` | 0x0A8 | 8 | `taskReferenceR1_MMI_reserved0_2` | 63:0 | UINT | 2121 | not exercised by the N3 one-tile reference |
| MMI-F024 | `taskReferenceR2_MMI_reserved0_2` | 0x0B0 | 8 | `taskReferenceR2_MMI_reserved0_2` | 63:0 | UINT | 2123 | not exercised by the N3 one-tile reference |
| MMI-F025 | `taskReferenceR3_MMI_reserved0_2` | 0x0B8 | 8 | `taskReferenceR3_MMI_reserved0_2` | 63:0 | UINT | 2125 | not exercised by the N3 one-tile reference |
| MMI-F026 | `taskReferenceAddr_MMI_reserved0_2` | 0x0C0 | 8 | `taskReferenceAddr_MMI_reserved0_2` | 63:0 | UINT | 2127 | not exercised by the N3 one-tile reference |
| MMI-F027 | `taskReferenceCount_MMI_reserved0_2` | 0x0C8 | 8 | `taskReferenceCount_MMI_reserved0_2` | 63:0 | UINT | 2129 | not exercised by the N3 one-tile reference |
| MMI-F028 | `taskReferenceR1_MMI_reserved0_3` | 0x0D0 | 8 | `taskReferenceR1_MMI_reserved0_3` | 63:0 | UINT | 2132 | not exercised by the N3 one-tile reference |
| MMI-F029 | `taskReferenceR2_MMI_reserved0_3` | 0x0D8 | 8 | `taskReferenceR2_MMI_reserved0_3` | 63:0 | UINT | 2134 | not exercised by the N3 one-tile reference |
| MMI-F030 | `taskReferenceR3_MMI_reserved0_3` | 0x0E0 | 8 | `taskReferenceR3_MMI_reserved0_3` | 63:0 | UINT | 2136 | not exercised by the N3 one-tile reference |
| MMI-F031 | `taskReferenceAddr_MMI_reserved0_3` | 0x0E8 | 8 | `taskReferenceAddr_MMI_reserved0_3` | 63:0 | UINT | 2138 | not exercised by the N3 one-tile reference |
| MMI-F032 | `taskReferenceCount_MMI_reserved0_3` | 0x0F0 | 8 | `taskReferenceCount_MMI_reserved0_3` | 63:0 | UINT | 2140 | not exercised by the N3 one-tile reference |
| MMI-F033 | `taskReferenceR1_MMI_barriers_configuration` | 0x0F8 | 8 | `taskReferenceR1_MMI_barriers_configuration` | 63:0 | UINT (MI 11.5.0) | 2144 | not exercised by the N3 one-tile reference |
| MMI-F034 | `taskReferenceR2_MMI_barriers_configuration` | 0x100 | 8 | `taskReferenceR2_MMI_barriers_configuration` | 63:0 | UINT (MI 11.5.0) | 2146 | not exercised by the N3 one-tile reference |
| MMI-F035 | `taskReferenceR3_MMI_barriers_configuration` | 0x108 | 8 | `taskReferenceR3_MMI_barriers_configuration` | 63:0 | UINT (MI 11.5.0) | 2148 | not exercised by the N3 one-tile reference |
| MMI-F036 | `taskReferenceAddr_MMI_barriers_configuration` | 0x110 | 8 | `taskReferenceAddr_MMI_barriers_configuration` | 63:0 | UINT (MI 11.5.0) | 2150 | not exercised by the N3 one-tile reference |
| MMI-F037 | `taskReferenceCount_MMI_barriers_configuration` | 0x118 | 8 | `taskReferenceCount_MMI_barriers_configuration` | 63:0 | UINT (MI 11.5.0) | 2152 | not exercised by the N3 one-tile reference |
| MMI-F038 | `taskReferenceR1_MMI_num_of_barrier_reprogrammings` | 0x120 | 8 | `taskReferenceR1_MMI_num_of_barrier_reprogrammings` | 63:0 | UINT | 2156 | not exercised by the N3 one-tile reference |
| MMI-F039 | `taskReferenceR2_MMI_num_of_barrier_reprogrammings` | 0x128 | 8 | `taskReferenceR2_MMI_num_of_barrier_reprogrammings` | 63:0 | UINT | 2158 | not exercised by the N3 one-tile reference |
| MMI-F040 | `taskReferenceR3_MMI_num_of_barrier_reprogrammings` | 0x130 | 8 | `taskReferenceR3_MMI_num_of_barrier_reprogrammings` | 63:0 | UINT | 2160 | not exercised by the N3 one-tile reference |
| MMI-F041 | `taskReferenceAddr_MMI_num_of_barrier_reprogrammings` | 0x138 | 8 | `taskReferenceAddr_MMI_num_of_barrier_reprogrammings` | 63:0 | UINT | 2162 | not exercised by the N3 one-tile reference |
| MMI-F042 | `taskReferenceCount_MMI_num_of_barrier_reprogrammings` | 0x140 | 8 | `taskReferenceCount_MMI_num_of_barrier_reprogrammings` | 63:0 | UINT | 2164 | not exercised by the N3 one-tile reference |
| MMI-F043 | `taskReferenceR1_MMI_initial_barriers` | 0x148 | 8 | `taskReferenceR1_MMI_initial_barriers` | 63:0 | UINT | 2168 | not exercised by the N3 one-tile reference |
| MMI-F044 | `taskReferenceR2_MMI_initial_barriers` | 0x150 | 8 | `taskReferenceR2_MMI_initial_barriers` | 63:0 | UINT | 2170 | not exercised by the N3 one-tile reference |
| MMI-F045 | `taskReferenceR3_MMI_initial_barriers` | 0x158 | 8 | `taskReferenceR3_MMI_initial_barriers` | 63:0 | UINT | 2172 | not exercised by the N3 one-tile reference |
| MMI-F046 | `taskReferenceAddr_MMI_initial_barriers` | 0x160 | 8 | `taskReferenceAddr_MMI_initial_barriers` | 63:0 | UINT | 2174 | not exercised by the N3 one-tile reference |
| MMI-F047 | `taskReferenceCount_MMI_initial_barriers` | 0x168 | 8 | `taskReferenceCount_MMI_initial_barriers` | 63:0 | UINT | 2176 | not exercised by the N3 one-tile reference |
| MMI-F048 | `taskReferenceR1_MMI_nnrt_config` | 0x170 | 8 | `taskReferenceR1_MMI_nnrt_config` | 63:0 | UINT | 2180 | not exercised by the N3 one-tile reference |
| MMI-F049 | `taskReferenceR2_MMI_nnrt_config` | 0x178 | 8 | `taskReferenceR2_MMI_nnrt_config` | 63:0 | UINT | 2182 | not exercised by the N3 one-tile reference |
| MMI-F050 | `taskReferenceR3_MMI_nnrt_config` | 0x180 | 8 | `taskReferenceR3_MMI_nnrt_config` | 63:0 | UINT | 2184 | not exercised by the N3 one-tile reference |
| MMI-F051 | `taskReferenceAddr_MMI_nnrt_config` | 0x188 | 8 | `taskReferenceAddr_MMI_nnrt_config` | 63:0 | UINT | 2186 | not exercised by the N3 one-tile reference |
| MMI-F052 | `taskReferenceCount_MMI_nnrt_config` | 0x190 | 8 | `taskReferenceCount_MMI_nnrt_config` | 63:0 | UINT | 2188 | checked on the N3 one-tile reference |
| MMI-F053 | `MMI_actshv_used` | 0x198 | 1 | `MMI_actshv_used` | 7:0 | UINT | 2192 | not exercised by the N3 one-tile reference |
| MMI-F054 | `MMI_dpu_used` | 0x199 | 1 | `MMI_dpu_used` | 7:0 | UINT | 2196 | checked on the N3 one-tile reference |
| MMI-F055 | `MMI_media_deprecated` | 0x19A | 1 | `MMI_media_deprecated` | 7:0 | UINT | 2200 | not exercised by the N3 one-tile reference |
| MMI-F056 | `MMI_dma_from_ddr_used` | 0x19B | 1 | `MMI_dma_from_ddr_used` | 7:0 | UINT | 2204 | checked on the N3 one-tile reference |
| MMI-F057 | `MMI_dma_from_cmx_used` | 0x19C | 1 | `MMI_dma_from_cmx_used` | 7:0 | UINT | 2208 | checked on the N3 one-tile reference |
| MMI-F058 | `MMI_pad0_` | 0x19D | 2 | `MMI_pad0_` | 15:0 | UINT | 2212 | not exercised by the N3 one-tile reference |
| MMI-F059 | `MMI_barrier_programming_mode` | 0x19F | 1 | `MMI_barrier_programming_mode` | 7:0 | UINT | 2216 | checked on the N3 one-tile reference |
| MMI-F060 | `MMI_deprecated_0` | 0x1A0 | 8 | `MMI_deprecated_0` | 63:0 | UINT | 2220 | not exercised by the N3 one-tile reference |
| MMI-F061 | `MMI_deprecated_1` | 0x1A8 | 8 | `MMI_deprecated_1` | 63:0 | UINT | 2222 | not exercised by the N3 one-tile reference |
| MMI-F062 | `MMI_deprecated_2` | 0x1B0 | 8 | `MMI_deprecated_2` | 63:0 | UINT | 2224 | not exercised by the N3 one-tile reference |
| MMI-F063 | `MMI_deprecated_3` | 0x1B8 | 8 | `MMI_deprecated_3` | 63:0 | UINT | 2226 | not exercised by the N3 one-tile reference |
| MMI-F064 | `MMI_deprecated_4` | 0x1C0 | 8 | `MMI_deprecated_4` | 63:0 | UINT | 2228 | not exercised by the N3 one-tile reference |
| MMI-F065 | `MMI_barrier_configuration_stride` | 0x1C8 | 4 | `MMI_barrier_configuration_stride` | 31:0 | UINT | 2232 | not exercised by the N3 one-tile reference |
| MMI-F066 | `MMI_inference_feature_cfg` | 0x1CC | 1 | `MMI_DisableDmaSwFifo` | 0 | UINT | 2237 | checked on the N3 one-tile reference |
| MMI-F067 | `MMI_inference_feature_cfg` | 0x1CC | 1 | `MMI_ReservedInferenceConfig` | 7:1 | UINT | 2237 | not exercised by the N3 one-tile reference |
| MMI-F068 | `MMI_pad1_` | 0x1CD | 3 | `MMI_pad1_` | 23:0 | UINT | 2241 | not exercised by the N3 one-tile reference |
| MMI-F069 | `MMI_model_identifier` | 0x1D0 | 4 | `MMI_model_identifier` | 31:0 | UINT | 2245 | not exercised by the N3 one-tile reference |
| MMI-F070 | `MMI_pad2_0` | 0x1D4 | 8 | `MMI_pad2_0` | 63:0 | UINT | 2249 | not exercised by the N3 one-tile reference |
| MMI-F071 | `MMI_pad2_1` | 0x1DC | 8 | `MMI_pad2_1` | 63:0 | UINT | 2252 | not exercised by the N3 one-tile reference |
| MMI-F072 | `MMI_pad2_2` | 0x1E4 | 8 | `MMI_pad2_2` | 63:0 | UINT | 2255 | not exercised by the N3 one-tile reference |
| MMI-F073 | `MMI_pad2_3` | 0x1EC | 8 | `MMI_pad2_3` | 63:0 | UINT | 2258 | not exercised by the N3 one-tile reference |
| MMI-F074 | `MMI_pad2_4` | 0x1F4 | 8 | `MMI_pad2_4` | 63:0 | UINT | 2261 | not exercised by the N3 one-tile reference |
| MMI-F075 | `MMI_pad2_5` | 0x1FC | 8 | `MMI_pad2_5` | 63:0 | UINT | 2264 | not exercised by the N3 one-tile reference |
| MMI-F076 | `MMI_pad2_6` | 0x204 | 8 | `MMI_pad2_6` | 63:0 | UINT | 2267 | not exercised by the N3 one-tile reference |
| MMI-F077 | `MMI_pad2_7` | 0x20C | 8 | `MMI_pad2_7` | 63:0 | UINT | 2270 | not exercised by the N3 one-tile reference |
| MMI-F078 | `MMI_pad2_8` | 0x214 | 8 | `MMI_pad2_8` | 63:0 | UINT | 2273 | not exercised by the N3 one-tile reference |
| MMI-F079 | `MMI_pad2_9` | 0x21C | 8 | `MMI_pad2_9` | 63:0 | UINT | 2276 | not exercised by the N3 one-tile reference |
| MMI-F080 | `MMI_pad2_10` | 0x224 | 8 | `MMI_pad2_10` | 63:0 | UINT | 2279 | not exercised by the N3 one-tile reference |
| MMI-F081 | `MMI_pad2_11` | 0x22C | 8 | `MMI_pad2_11` | 63:0 | UINT | 2282 | not exercised by the N3 one-tile reference |
| MMI-F082 | `MMI_pad2_12` | 0x234 | 8 | `MMI_pad2_12` | 63:0 | UINT | 2285 | not exercised by the N3 one-tile reference |
| MMI-F083 | `MMI_pad2_13` | 0x23C | 8 | `MMI_pad2_13` | 63:0 | UINT | 2288 | not exercised by the N3 one-tile reference |
| MMI-F084 | `MMI_pad2_14` | 0x244 | 8 | `MMI_pad2_14` | 63:0 | UINT | 2291 | not exercised by the N3 one-tile reference |
| MMI-F085 | `MMI_pad2_15` | 0x24C | 8 | `MMI_pad2_15` | 63:0 | UINT | 2294 | not exercised by the N3 one-tile reference |
| MMI-F086 | `MMI_pad2_16` | 0x254 | 8 | `MMI_pad2_16` | 63:0 | UINT | 2297 | not exercised by the N3 one-tile reference |
| MMI-F087 | `MMI_pad2_17` | 0x25C | 8 | `MMI_pad2_17` | 63:0 | UINT | 2300 | not exercised by the N3 one-tile reference |
| MMI-F088 | `MMI_pad2_18` | 0x264 | 8 | `MMI_pad2_18` | 63:0 | UINT | 2303 | not exercised by the N3 one-tile reference |
| MMI-F089 | `MMI_pad2_19` | 0x26C | 8 | `MMI_pad2_19` | 63:0 | UINT | 2306 | not exercised by the N3 one-tile reference |
| MMI-F090 | `MMI_pad2_20` | 0x274 | 8 | `MMI_pad2_20` | 63:0 | UINT | 2309 | not exercised by the N3 one-tile reference |
| MMI-F091 | `MMI_pad2_21` | 0x27C | 8 | `MMI_pad2_21` | 63:0 | UINT | 2312 | not exercised by the N3 one-tile reference |
| MMI-F092 | `MMI_pad2_22` | 0x284 | 8 | `MMI_pad2_22` | 63:0 | UINT | 2315 | not exercised by the N3 one-tile reference |
| MMI-F093 | `MMI_pad2_23` | 0x28C | 8 | `MMI_pad2_23` | 63:0 | UINT | 2318 | not exercised by the N3 one-tile reference |
| MMI-F094 | `MMI_pad2_24` | 0x294 | 8 | `MMI_pad2_24` | 63:0 | UINT | 2321 | not exercised by the N3 one-tile reference |
| MMI-F095 | `MMI_pad2_25` | 0x29C | 8 | `MMI_pad2_25` | 63:0 | UINT | 2324 | not exercised by the N3 one-tile reference |
| MMI-F096 | `MMI_pad2_26` | 0x2A4 | 8 | `MMI_pad2_26` | 63:0 | UINT | 2327 | not exercised by the N3 one-tile reference |
| MMI-F097 | `MMI_pad2_27` | 0x2AC | 8 | `MMI_pad2_27` | 63:0 | UINT | 2330 | not exercised by the N3 one-tile reference |
| MMI-F098 | `MMI_pad2_28` | 0x2B4 | 4 | `MMI_pad2_28` | 31:0 | UINT | 2333 | not exercised by the N3 one-tile reference |
| MMI-F099 | `MMI_bootstrap_workitems_count` | 0x2B8 | 4 | `MMI_bootstrap_workitems_count` | 31:0 | UINT | 2337 | checked on the N3 one-tile reference |
| MMI-F100 | `MMI_pad3_` | 0x2BC | 4 | `MMI_pad3_` | 31:0 | UINT | 2341 | not exercised by the N3 one-tile reference |
<!-- END GENERATED managed_mapped_inference -->

### Generated: NN runtime configuration

`VpuNNRTConfig`, 112 bytes (added by N3).

<!-- BEGIN GENERATED nnrt_config -->
| ID | Register | Offset | Bytes | Field | Bits | Type | Source line | Status |
|---|---|---|---|---|---|---|---|---|
| RT-F001 | `NNRTCfg_reserved` | 0x000 | 8 | `NNRTCfg_reserved` | 63:0 | UINT | 1960 | not exercised by the N3 one-tile reference |
| RT-F002 | `NNRTCfg_runtime_entry` | 0x008 | 8 | `NNRTCfg_runtime_entry` | 63:0 | UINT | 1963 | not exercised by the N3 one-tile reference |
| RT-F003 | `NNRTCfg_act_rt_window_base` | 0x010 | 8 | `NNRTCfg_act_rt_window_base` | 63:0 | UINT | 1966 | not exercised by the N3 one-tile reference |
| RT-F004 | `NNRTCfg_stack_0` | 0x018 | 4 | `NNRTCfg_stack_0` | 31:0 | UINT | 1970 | checked on the N3 one-tile reference |
| RT-F005 | `NNRTCfg_stack_1` | 0x01C | 4 | `NNRTCfg_stack_1` | 31:0 | UINT | 1972 | checked on the N3 one-tile reference |
| RT-F006 | `NNRTCfg_stack_2` | 0x020 | 4 | `NNRTCfg_stack_2` | 31:0 | UINT | 1974 | not exercised by the N3 one-tile reference |
| RT-F007 | `NNRTCfg_stack_3` | 0x024 | 4 | `NNRTCfg_stack_3` | 31:0 | UINT | 1976 | not exercised by the N3 one-tile reference |
| RT-F008 | `NNRTCfg_stack_4` | 0x028 | 4 | `NNRTCfg_stack_4` | 31:0 | UINT | 1978 | not exercised by the N3 one-tile reference |
| RT-F009 | `NNRTCfg_stack_5` | 0x02C | 4 | `NNRTCfg_stack_5` | 31:0 | UINT | 1980 | not exercised by the N3 one-tile reference |
| RT-F010 | `NNRTCfg_stack_6` | 0x030 | 4 | `NNRTCfg_stack_6` | 31:0 | UINT | 1982 | not exercised by the N3 one-tile reference |
| RT-F011 | `NNRTCfg_stack_7` | 0x034 | 4 | `NNRTCfg_stack_7` | 31:0 | UINT | 1984 | not exercised by the N3 one-tile reference |
| RT-F012 | `NNRTCfg_stack_8` | 0x038 | 4 | `NNRTCfg_stack_8` | 31:0 | UINT | 1986 | not exercised by the N3 one-tile reference |
| RT-F013 | `NNRTCfg_stack_9` | 0x03C | 4 | `NNRTCfg_stack_9` | 31:0 | UINT | 1988 | not exercised by the N3 one-tile reference |
| RT-F014 | `NNRTCfg_stack_10` | 0x040 | 4 | `NNRTCfg_stack_10` | 31:0 | UINT | 1990 | not exercised by the N3 one-tile reference |
| RT-F015 | `NNRTCfg_stack_11` | 0x044 | 4 | `NNRTCfg_stack_11` | 31:0 | UINT | 1992 | not exercised by the N3 one-tile reference |
| RT-F016 | `NNRTCfg_stack_size` | 0x048 | 4 | `NNRTCfg_stack_size` | 31:0 | UINT | 1995 | checked on the N3 one-tile reference |
| RT-F017 | `NNRTCfg_deprecated1` | 0x04C | 4 | `NNRTCfg_deprecated1` | 31:0 | UINT | 1998 | not exercised by the N3 one-tile reference |
| RT-F018 | `NNRTCfg_perf_metrics_mask` | 0x050 | 4 | `NNRTCfg_perf_metrics_mask` | 31:0 | UINT | 2001 | not exercised by the N3 one-tile reference |
| RT-F019 | `NNRTCfg_runtime_version` | 0x054 | 4 | `NNRTCfg_runtime_version` | 31:0 | UINT | 2004 | not exercised by the N3 one-tile reference |
| RT-F020 | `NNRTCfg_use_schedule_embedded_rt` | 0x058 | 1 | `NNRTCfg_use_schedule_embedded_rt` | 7:0 | UINT | 2007 | not exercised by the N3 one-tile reference |
| RT-F021 | `NNRTCfg_deprecated3` | 0x059 | 1 | `NNRTCfg_deprecated3` | 7:0 | UINT | 2010 | not exercised by the N3 one-tile reference |
| RT-F022 | `NNRTCfg_pad_6` | 0x05A | 6 | `NNRTCfg_pad_6` | 47:0 | UINT | 2013 | not exercised by the N3 one-tile reference |
| RT-F023 | `NNRTCfg_logAddrDmaHwp` | 0x060 | 8 | `NNRTCfg_logAddrDmaHwp` | 63:0 | UINT | 2026 | not exercised by the N3 one-tile reference |
| RT-F024 | `NNRTCfg_HwpCfgAddr` | 0x068 | 8 | `NNRTCfg_HwpCfgAddr` | 63:0 | UINT | 2029 | not exercised by the N3 one-tile reference |
<!-- END GENERATED nnrt_config -->
