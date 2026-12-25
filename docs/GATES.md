<!--
SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>

SPDX-License-Identifier: MIT
-->

# Gates, and the proof that each can fail

*Diataxis type: reference.*

Spec Section 21, item 6: every gate is proven able to fail. A gate that
cannot go red proves nothing when it is green. Each row below names one
gate, where it runs, and its red proof, which is one of three kinds:

- a **self test**: the gate's own mode that plants a fault and requires
  the gate to report it;
- a **test feeding a failing input**: a pytest test that runs the gate,
  or the function that decides it, on an input it must refuse;
- a **recorded red run**: the gate run once on a planted fault, with the
  commit it ran at.

Most red tests live beside the gate's other tests. The ones written for
the gates that had none are in `test/Python/test_gates_red.py` (P9).
"CI" is `.github/workflows/ci.yml` (and `report.yml` for the report);
"local" is the verification run on the laptop with the NPU, which CI
cannot do (spec Section 17).

## Lint (CI, the `lint` job)

| Gate | Command | Red proof |
|---|---|---|
| dash lint | `bash scripts/dash-lint.sh` | Self test: `bash scripts/dash-lint.sh --self-test`, which CI runs as its own step, checks 10 fixtures in `scripts/testdata/dash-lint-fixture`, each dash kind reported and each clean file left alone. The lint also covers `.bib` files: a hyphen in a `pages` field, which BibTeX's plain style prints as an en dash, and `--` or `---` in field text. |
| reuse | `reuse lint` | `test_gates_red.py::test_reuse_goes_red_on_a_file_without_spdx` |
| ruff | `ruff check .` | `test_gates_red.py::test_ruff_goes_red_on_an_unused_import` |
| black | `black --check --diff .` | `test_gates_red.py::test_black_goes_red_on_unformatted_code` |
| mypy | `mypy` | `test_gates_red.py::test_mypy_goes_red_on_an_untyped_function` |
| clang-format | `clang-format --dry-run --Werror` on every C++ file | `test_gates_red.py::test_clang_format_goes_red_on_unformatted_cpp` |
| Law 2 reachability | `python scripts/check-reachability.py` | `test_check_reachability.py`: `test_one_unexempted_op_fails`, `test_one_unexempted_layer_fails`, `test_exemption_for_a_missing_op_fails`, `test_exemption_for_a_closed_gap_fails`, `test_missing_classification_fails`, `test_due_phase_fails_its_own_entries` |
| dialect coverage | `python scripts/dialect_coverage.py` | `test_dialect_coverage.py`: `test_an_untested_rule_fails`, `test_an_op_without_a_generic_test_fails`, `test_an_unreadable_diagnostic_fails`, and two census tests |
| ovir, lowering and serializer coverage | `python scripts/ovir_coverage.py` | `test_ovir_coverage.py`: `test_an_untested_rule_fails` (per rule), `test_an_npu_op_nothing_serves_fails`, `test_an_npu_op_with_no_lowering_test_fails`, `test_an_op_with_no_serialized_layer_test_fails`, and three more |
| regression baseline re-derived | `python scripts/regression_baseline.py verify` | `test_regression_baseline.py::test_verify_goes_red_on_an_edited_baseline` |
| README measured sections current | `python scripts/readme_measured.py --check` | `test_gates_red.py::test_a_check_passes_on_the_committed_file_and_fails_on_a_changed_one[readme_measured...]`: one digit changed inside a measured section fails it |

## Tests (CI, the `python`, `build-and-test` and `suite` jobs)

| Gate | Command | Red proof |
|---|---|---|
| pytest | `python -m coverage run -m pytest` (Windows and Linux), and pytest again with the built tools | `test_gates_red.py::test_pytest_goes_red_on_a_failing_test_and_on_none_collected`: exit 1 on one failing test, exit 5 when nothing is collected. |
| Built tools required | `NPU_REQUIRE_TOOLS=1` in build-and-test | `conftest.find_tool` fails, not skips, under it; the step also checks that each of the four tools exists before pytest runs. |
| Python coverage floor | `coverage report` (`fail_under` in `pyproject.toml`) | Recorded red run: ADR 0043, at 7dd737f, `coverage report --fail-under=99` on the same data exits 2. |
| C++ coverage floor (local, ADR 0043) | `python scripts/cpp_coverage.py` | `test_cpp_coverage.py::test_below_the_floor_is_red`, `test_a_file_with_none_of_the_sources_is_refused` |
| LLVM package checksum | the download step of build-and-test | The step compares the asset's SHA-256 with the published `.sha256` and exits 1 on a difference. It has no planted red run; the P9 fresh clone checked the same pair by hand and found them equal (`docs/ENGINEERING_LOG.md`, P9). |
| check-npu (lit and GoogleTest) | `cmake --build build --target check-npu` | `test_gates_red.py::test_check_npu_goes_red_on_a_changed_check_line`: the P0 harness test passes in a scratch lit suite with the build's `npu-opt` and the LLVM tools, and fails with one CHECK line changed. build-and-test runs it by name. |
| Dialect references current | `npu-dialect-doc`, then `git diff --exit-code` on the two references | `test_gates_red.py::test_a_stale_dialect_reference_is_caught` (npu and ovir): the copy step reproduces the committed reference exactly from the build's generated one, and gives a different file when the generated text has one word changed, as an ODS edit without a regeneration would. It skips, saying why, on a build whose generated reference is older than the ODS source. build-and-test runs it by name, after regenerating. |
| Offline compile for NPU 5010 | the offline compile tests of pytest in the Windows python job, where a missing NPU compiler is a failure | `test_probe_npu.py::test_a_compiler_that_loaded_and_failed_is_still_a_failure`, `test_missing_compiler_library_is_named_not_reported_as_a_failed_compile` |
| Suite hashes | `python -I scripts/fetch_suite.py`, then the suite tests | `test_gates_red.py::test_the_suite_refuses_a_model_whose_hash_is_not_the_manifests`; the downloaded weights are checked the same way before anything reads them (`fetch_suite.download`). |
| Suite import and agreement | `pytest -m suite test/Python/test_suite.py` | The comparison it uses can fail: `test_npu_compile.py::test_the_structural_comparison_can_fail`; the frontend's refusals each have a test (`test_frontend_refusals.py`). |
| Result schema and clean commits | part of pytest | `test_result_schema.py`: a missing key, an unknown schema version, a null without a reason, a performance cell off AC power, and six more refusals |
| Prediction ordering (law 4) | part of pytest | `test_predictions.py::test_the_ancestor_check_goes_red`, and `test_a_git_failure_is_not_an_answer` |
| README and report traceability | part of pytest | `test_traceability.py`: a typed number in the table, in the prose, from another member, outside the section, and the typed cost model, INT8 and levels numbers are each caught. `test_report_macros.py`: a macro naming another value, a typed number in the prose, each shown failing. |

## The summary `--check` tools (CI through pytest, and local)

Each recomputes a committed summary from its result files and fails if
the committed file differs. One parametrized test,
`test_gates_red.py::test_a_check_passes_on_the_committed_file_and_fails_on_a_changed_one`,
runs each on its committed file (it must pass) and then on the same file
with one digit changed (it must fail):

| Tool | Summary |
|---|---|
| `scripts/quant_summary.py --check` | `experiments/p7/summary.json` |
| `scripts/headline.py --check` | `experiments/p7/headline.json` |
| `scripts/crosscheck.py summary --check` | `experiments/p7/crosscheck/summary.json` |
| `scripts/evaluate.py summary --check` | the two ImageNetV2 summaries of P7 and P8 |
| `scripts/ablation.py --check` | `experiments/p8/ablation/summary.json` |
| `scripts/levels_agreement.py summary --check` | `experiments/p8/levels/summary.json` |
| `scripts/cpu_partition.py summary --check` | `experiments/p8/cpu/summary.json` |
| `scripts/mixed_precision.py policy --check` | `experiments/p8/mixed_precision/policy.json` |
| `scripts/readme_measured.py --check` | the README's measured sections |

## The report (CI, `report.yml`)

| Gate | Command | Red proof |
|---|---|---|
| Generated macros and tables current | `python report/scripts/results_to_tex.py --check` | `test_report_macros.py::test_the_check_goes_red_on_a_stale_generated_file` |
| Every macro used is defined | part of pytest | `test_report_macros.py::test_every_macro_used_is_defined_and_every_defined_one_used`; tectonic itself stops on an undefined one (next row). |
| The PDF builds | `tectonic -X compile main.tex`, then `test -s main.pdf` | Recorded red run at 9750f55 (`docs/ENGINEERING_LOG.md`, P9): the report from `git archive`, built with tectonic 0.17.0, exits 0; with one undefined control sequence added to `sections/introduction.tex` it exits 1 with "Undefined control sequence". |

## On the device (local)

| Gate | Command | Red proof |
|---|---|---|
| Device tests | `pytest -m npu` with `NPU_TOOLS_DIR` and `NPU_SUITE_CACHE` set | Each test that compares has its own failing case, for example `test_npu_run.py::test_oracle_goes_red_on_a_flipped_byte`. |
| npu-run against OpenVINO, bit for bit (ADR 0021) | `scripts/oracle_run.py` | Self test: `--inject-flip` flips one byte of npu-run's output and must exit 1. |
| End to end agreement (P4) | `scripts/npu_agreement.py` | Self test: `--inject flip` (npu-run against OpenVINO) and `--inject offset` (the NPU against both references) must fail. |
| The levels check (P8, 38 members by 3 levels) | `scripts/levels_agreement.py run` | `test_gates_red.py::test_the_levels_tolerance_check_goes_red_outside_the_bound` and `test_the_levels_bitwise_check_goes_red_on_one_changed_bit`, on the two functions that decide a cell; `test_levels.py::test_the_staged_route_goes_red_without_the_hygiene` for the route. |
| The D-0080 guard (ADR 0050) | `scripts/int8_guard.py` | In every guard report: the planted red proof, a build with one pair removed, which must fail (`planted.failed_as_required`). Tests: `test_quantization_guard.py::test_a_device_that_dropped_one_quantizer_fails_on_it`, `test_a_device_that_dropped_every_quantizer_fails`, `test_the_guard_passes_an_applied_device_and_fails_a_doctored_one`, `test_a_missing_layer_fails`, `test_a_layer_off_the_dpu_fails`. An INT8 accuracy run without a passing guard is refused: `test_quantization_accuracy.py::test_an_int8_run_is_refused_without_a_passing_guard`. |
| The QDQ members' guard (P9) | `scripts/int8_guard.py --members mb_qdq_...` | The same planted red proof in each of the four reports (`experiments/p9/mb-qdq-guard/`); `test_qdq_guard_reports.py` requires a pass on the measured blob. |
| Regression check against the P5 baseline | `scripts/regression_baseline.py check` | `test_regression_baseline.py::test_the_device_check_passes_and_goes_red` (on the device), and without it `test_a_band_violation_fails_in_either_direction`, `test_a_changed_output_hash_fails`, `test_a_changed_blob_for_an_unchanged_input_fails`, `test_a_correctness_regression_is_never_left_to_a_second_session` |
| Cost model layer inventory | part of pytest | `test_cost_model.py::test_every_profiled_layer_is_inventoried_and_the_check_goes_red` |
| Dataset files | part of pytest | `test_dataset.py`: a changed, an unlisted and a missing ImageNetV2 file are each refused, and so is an archive that escapes its directory. |
