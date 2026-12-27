# Engineering log

Dated entries recorded as problems happen: symptom, root cause, options considered,
chosen fix and why, commit, verification. This log is the raw material for the debug
report (report_debug) assembled at Phase 11.

## 2026-08-09 Phase U4: a fixed absolute tolerance cannot survive a scale change

**Symptom.** The new end to end matrix went red on twelve of its thirty cells,
every `large_pos` and `large_neg` cell at all three levels and both budgets:

```
AssertionError: absolute error 1.526e-05 exceeds 1.000e-06
```

**Root cause, and it is not the compiler.** `ATOL = 1e-6` was set in phase U1
against the observed 2.98e-8, measured on a standard normal input. That input
produces LeNet outputs of order 0.15, where a float32 ulp is 1.49e-8, so 1e-6 is
about 67 ulps of headroom and the bound is generous.

The `large_pos` and `large_neg` classes drive a constant $\pm$1e3 through the
network. The outputs come out of order 25, where a float32 ulp is 1.91e-6. The
measured absolute error there is 1.526e-5, which is **8 ulps**: the same
arithmetic quality as the 2 ulps seen on `normal`, from the same cause,
reordered but mathematically identical fp32 accumulation. Meanwhile 1e-6 is half
an ulp at that scale, so the bound is not merely tight, it is unsatisfiable by
any correct implementation, including onnxruntime compared against itself in a
different summation order.

The relative bound passed comfortably in all twelve cells. Relative error across
the whole matrix peaks at 4.85e-6 against a 1e-5 budget. So every signal that
scales correctly said the results were fine, and the one fixed constant said
they were not.

**The rule this ran into.** The work order says never loosen a tolerance to make
a cell pass, and separately says to keep `ATOL = 1e-6`. Those instructions
conflict once input classes with different output magnitudes are introduced,
which is what the same work order asks for. Loosening the constant to 2e-5 would
have been exactly the forbidden move: it would weaken the `normal` cells, where
1e-6 is doing real work, in order to accommodate a different scale.

**Chosen fix.** Express the absolute bound as what it always meant, a number of
ulps at the scale of the output being checked, with `ATOL` as a floor:

```python
ULP_BUDGET = 16

def absolute_bound(reference):
    scale = float(np.max(np.abs(reference)))
    if scale == 0.0:
        return ATOL
    return max(ATOL, ULP_BUDGET * float(np.spacing(np.float32(scale))))
```

At the `normal` scale, 16 ulps is 2.4e-7 and the 1e-6 floor still dominates, so
those cells are checked exactly as strictly as before and nothing that passed is
loosened. At the large scale the budget is 3.05e-5 against a measured 1.53e-5,
so a genuine doubling of the error still fails. Near zero outputs keep an
absolute guarantee from the floor.

This is a deviation from the work order and is recorded as one rather than
applied quietly.

**A smaller decision.** The `zeros` class was expected to make the relative
bound vacuous by driving the reference to exactly zero. It does not: LeNet has
biases, so a zero input produces a non zero output and the relative check is
meaningful, and in fact `zeros` is where the worst relative error in the whole
matrix occurs, 4.85e-6. The skip for an exactly zero reference is kept because
it is the correct guard for a model without biases, but it does not fire here,
and saying so is better than implying the class is untested.

**Verification.** Thirty cells, all green, full matrix in 3.4 seconds. Worst
absolute error across the matrix 1.526e-5 at `-O0`, 1 MB, `large_pos`; worst
relative error 4.848e-6 at `-O0`, 1 MB, `zeros`. The default run is 3 cells plus
the two meta tests in under a second; CI runs all thirty.

## 2026-08-09 Phase U4: the ablation says two passes do nothing, and one is harmful

**Not a bug.** The leave one out ablation the v2 specification called "the
evaluation's backbone", finally built. Part 8 measured each pass on the IR it is
handed. This measures what the finished program loses when a pass is removed
from an otherwise complete `-O2`, which is a different question wherever passes
interact.

**What it found, at the 1 MB budget:**

```
canonicalize    instrs  +0   cycles    +0   dram  +0.0 KB
npu-fuse-ops    instrs  +4   cycles  +298   dram  +0.0 KB
symbol-dce      instrs  +0   cycles    +0   dram  +0.0 KB
```

Two of the three `-O2` passes make no difference at all. My first assumption was
that the ablation was not ablating, so I checked it directly rather than
reporting it: compile the model with `-canonicalize -npu-fuse-ops -canonicalize
-symbol-dce` and with `-npu-fuse-ops -symbol-dce`, and diff the IR.

```
npu-dialect op count after full -O2 opt   : 18
npu-dialect op count after -O2 minus canon: 18
optimized IR identical? True
lowered npuisa IR identical? True
```

Byte identical. The zero is real.

**Root cause of the zero.** `FuseOps.cpp:72` runs `applyPatternsGreedily`. The
greedy driver folds constants and erases dead operations as part of its fixed
point loop, so by the time it has finished fusing there is nothing left for
canonicalization to do. Canonicalization is not useless: at `-O1` it is the only
pass and is responsible for the entire drop from 339 KB to 176 KB of DRAM. It is
redundant *in the presence of fusion*.

This is exactly the interaction the ablation exists to expose and that Part 8's
per pass measurement cannot see. Measured in isolation, canonicalization at
position 0 removes three operations, 28 down to 25. Measured by removal, it
removes nothing, because something else would have.

**The finding that matters more, at 140 KB:**

```
npu-fuse-ops    instrs  +2   cycles   -96   dram  -6.1 KB
```

The signs flip. Removing fusion at the tight budget makes the program *faster*
and reduces DRAM traffic. Fusing an activation into its producer extends that
value's live range across the fused op, and under a budget that already forces
spilling, a longer live range buys a spill and its reload, which cost more than
the instruction the fusion saved. `-O2` fusion is a win at 1 MB and a loss at
140 KB.

ASSESSMENT 5.1 predicted the passes would behave oppositely at the tight budget,
which is why the work order insisted on both budgets. It was right, and an
ablation table reporting only the generous budget would have concluded that
fusion is the one pass worth having.

**Design decision recorded.** `-canonicalize` appears twice at `-O2`. Ablating
it removes every occurrence, because "is this pass worth having" is the question
an ablation answers, and removing only the second occurrence answers "is running
it twice worth it", which is narrower. Written down in
`docs/DESIGN_DECISIONS.md` because both readings produce a row labelled
`canonicalize` and they can disagree.

**A trap avoided.** Ablation records live in `experiments/results/` alongside the
full cells and carry the same `model`, `opt_level`, and `scratchpad_budget`
keys. `plot_results.load()` and `results_to_tex.load_rows()` both key by those
fields, so an ablation would have silently replaced the real `-O2` row in the
figure and the results table, and which one would have depended on glob order.
Both now filter on the presence of `ablated_pass`. The same collision would have
hit five of the existing tests, which now ask for full rows explicitly.

**Verification.** Four new tests. `test_every_o2_pass_has_an_ablation_row` takes
the expected set from `_passes_for_level(2)` at assert time, so adding a pass
without an ablation fails. `test_ablation_deltas_are_consistent` recomputes every
delta from the two committed files, so a reader never has to trust the
subtraction. `test_ablation_numerics_are_unchanged` holds every ablation to the
end to end tolerance. `test_ablation_result_paths_follow_the_convention` checks
they are covered by `staleness()` like any other result rather than being
quietly exempt from the guard that keeps the published numbers honest.

## 2026-08-09 Phase U4: measuring each pass, without inventing a measurement

**Not a bug.** The v2 specification called per pass ablation deltas "the
evaluation's backbone". `run_benchmarks.py` iterated
`product(models, levels, budgets)` and stored one total `compile_ms` and one
post lowering op histogram, so the report could say what `-O2` buys over `-O0`
and nothing about any individual pass.

**The trap this part had to avoid.** Part 7 had just finished removing a scalar
that came from the wrong source, and the obvious way to build this one would
have repeated the mistake: regex the IR dump before and after each pass and
count. That is the same wrong measurement, applied six times per cell instead of
once. `npu-opt` calls `registerAllPasses()`, so the compiler will answer both
questions itself and neither needs new C++.

**Op counts.** `--print-op-stats` prints a text table by default:

```
Operations encountered:
-----------------------
  builtin.module     , 1
     func.func       , 1
```

The work order allowed parsing that behind a pinning test, but `--help-list`
shows the pass takes a `json` option, reachable through the textual pipeline
form:

```
--pass-pipeline=builtin.module(print-op-stats{json=true})
```

which prints a plain JSON object. Used that, so there is no whitespace sensitive
parser to pin in the first place. The parser that remains raises on the old text
form, on truncated JSON, and on an empty object, because an empty histogram
would record every pass as having changed nothing, and that reads as data rather
than as a failure.

**Wall clock.** `--mlir-timing --mlir-output-format=json` emits a tree, and the
names in it are C++ class display names rather than command line flags:
`Canonicalizer` for `-canonicalize`, `NPUFuseOps` for `-npu-fuse-ops`. Nested
pipelines appear as `'func.func' Pipeline` groups. Walking the tree and taking
the leaves in document order gives the passes in pipeline order once `Parser`,
`Output`, `Rest`, and `Total` are dropped.

The mapping from flag to display name is written down explicitly and checked
position by position. That matters for `-O2`, where `-canonicalize` appears
twice and a name based lookup would be ambiguous; matching by position with the
name as a check catches a pipeline change that nobody taught the harness about,
and a pass with no entry in the map raises rather than being recorded unnamed.

**What the measurement says.** For the `-O2` default cell:

```
 0 canonicalize                   28 -> 25   0.40 ms
 1 npu-fuse-ops                   25 -> 21   0.20 ms
 2 canonicalize                   21 -> 21   0.10 ms
 3 symbol-dce                     21 -> 21   0.10 ms
 4 npu-lower-to-npuisa            21 -> 33   0.20 ms
 5 npu-allocate-scratchpad        33 -> 33   0.10 ms
```

Two things worth noting before Part 9 reads too much into it. The second
`canonicalize` and `symbol-dce` change no op count at all on this model, which
is a fact about LeNet rather than about the passes. And lowering *raises* the op
count from 21 to 33, which is correct: one `npu` op becomes several `npuisa`
ops plus the DMA that feeds it. An op count is not a cost.

**A limit to record.** `--mlir-timing` rounds to four decimal places of a
second, so 0.1 ms is the smallest non zero value it can report. Every pass on
LeNet lands between 0.10 and 0.40 ms, comfortably above the floor, but on a
smaller model a pass could round to zero and the "every pass has a positive wall
clock" test would fail. That is the correct failure: it would mean the timing
source can no longer resolve the thing being measured, which is worth stopping
for rather than recording a zero.

**Runtime.** The whole harness is 2.8 seconds for six cells, against a five
minute budget. Each cell now runs `npu-opt` once for timings plus twice per pass
for the before and after histograms, so roughly fifteen extra invocations per
cell, and it does not matter at this size.

**Verification.** Five new tests. `test_every_pass_in_the_pipeline_has_a_record`
reads the expected pipeline from `_passes_for_level` at assert time rather than
hardcoding it, so adding a pass without instrumenting it fails.
`test_o0_has_no_optimization_passes` is the negative case that would catch a
hardcoded enumeration. `test_every_pass_has_a_wall_clock` rejects a zero.
`test_op_stats_parser_pins_the_format` and
`test_pass_timing_parser_raises_on_a_missing_pass` pin both external formats,
including that a pipeline pass missing from the timing output raises.

## 2026-08-09 Phase U4: the headline number was never an instruction count

**Symptom.** The repository committed two different answers to the same
question and shipped both. `experiments/results/lenet_O2_default.json` said
`instruction_count: 70`. `test/baseline/baseline.json` said `instructions: 21`
for the same cell. The README printed 70 in its headline table and, three
screens further down, a real disassembly excerpt reading "1 inputs, 1 outputs,
10 constants, 21 instructions". Nobody noticed for a month, which is the part
worth thinking about.

**Root cause.** `run_benchmarks.py` computed the scalar as

```python
"instruction_count": int(sum(isa_ops.values()))
```

where `isa_ops = count_ops(isa, "npuisa")` and `count_ops` is

```python
dict(Counter(re.findall(rf"{dialect}\.[a-z_0-9]+", mlir_text)))
```

A regex over the printed IR. It inflates the count two ways, and both are
visible in one line of LeNet IR:

```
%0 = npuisa.dma_load %x : (tensor<4xf32>) -> !npuisa.buffer<tensor<4xf32>>
```

That is one instruction. The regex sees `npuisa.dma_load` and `npuisa.buffer`,
because a type is text too and `!npuisa.buffer<...>` matches the same pattern as
an op mnemonic. Separately it counts `npuisa.const`, which the encoder turns
into a DRAM region and never emits into the instruction stream at all. For
LeNet the two together turn 21 into 70.

The simulator has been reporting the real number in `stats.instructions` since
it was written, and `simulate()` already parsed and returned that JSON. The
harness had the right answer in a local variable and used the wrong one.

**Why it survived.** Two committed artifacts disagreed and no test compared
them. The baseline recorded the truth in U0 precisely so drift would be visible,
but it compared each run against the previous run, never against the results the
report publishes. The disagreement was between two files that nothing read at
the same time.

**Chosen fix.** Take the scalar from the simulator, and refuse rather than fall
back:

```python
if "instructions" not in stats:
    raise RuntimeError(...)
"instruction_count": int(stats["instructions"]),
```

The fall back matters. A silent `except KeyError: use the regex` would reinstate
the defect the first time the stats format shifted, and it would do it quietly,
which is exactly how the number got published the first time.

`count_ops` and the `npuisa_op_counts` histogram stay. The histogram is real
data and Part 8 builds on it; only its use as a scalar was wrong. Its docstring
now states both failure modes so nobody reaches for `sum(...)` again.

**Verification.** All six cells regenerated, and every one now equals the
recorded baseline for its cell: 28, 28, 25, 31, 21, 29 against baseline entries
of the same. Four new tests: `test_instruction_count_comes_from_the_simulator`
asserts the value is not the regex sum and is smaller than it,
`test_results_agree_with_the_recorded_baseline` ends the committed
contradiction, `test_count_ops_is_not_an_instruction_count` exercises both
inflation modes on a three line dump so the reason is executable rather than
only written down, and `test_readme_table_matches_the_results` pins the hand
written table to the generated numbers so it cannot drift again. The README
objdump excerpt was regenerated from a real run and confirms 21.

## 2026-08-09 Republishing the numbers, and why they had gone stale

**Symptom.** Both committed PDFs were byte identical to their 2026-07-15 builds.
The committed results had been regenerated since. `report/generated/macros.tex`
in the working tree read `GitSha 38af13633388`, one regeneration behind the
results, which themselves read `66e5af5a`. Three artifacts, three different
answers to "what commit produced this".

**Root cause, and it is not the one the work order expected.** The plan assumed
the rebuild had simply been forgotten after commit `cc99973` reverted the
rebuilt PDFs out of the U2 merge. Running `make -C report` said:

```
make: Nothing to be done for 'all'.
```

The rule was

```make
main.pdf: main.tex references.bib $(wildcard sections/*.tex)
```

`main.tex` does `\input{generated/macros}`, and those macros are generated from
`experiments/results/`. Neither the generated tex nor the results were
dependencies. So regenerating the numbers could never rebuild the report: make
correctly observed that `main.tex` had not changed and did nothing. The rebuild
was not forgotten, it was unbuildable by the normal command. Anyone who ran the
documented command and saw "nothing to be done" would reasonably conclude the
PDF was current.

That also explains how the state persisted for a month across people who were
presumably running `make`.

**Chosen fix.** Three things, each independently necessary:

1. Regenerate the six results on the clean post U3 tree. No measured number
   moved: instruction counts, cycles, DRAM counters and max absolute error are
   identical across all six cells, and only `git_sha`, `timestamp`, and the wall
   clock `compile_ms` differ. That is the expected result for a validation and
   diagnostics phase, and checking it was the point of doing the diff.
2. Track `report/generated/`. It was gitignored, so the file linking committed
   results to committed PDFs was the one file not under version control. Now
   `test_macros_match_the_committed_results` compares the two on every run.
3. Add the results to the PDF's dependencies in `report/Makefile`, so the
   failure cannot recur silently. `make clean && make` was needed this once to
   get past the stale timestamps.

**A caveat worth recording.** The gate for this part checks
`strings report/main.pdf | grep -c 8095dbec` and expects 0. It was 0 before any
of this work as well. `\GitSha` is defined in `macros.tex` but no `.tex` file
cites it, so the sha never reaches either PDF and that check cannot distinguish
a rebuilt PDF from a stale one. What actually demonstrates the rebuild is that
both files changed size, 111648 to 112023 bytes and 31532 to 31890, and that the
figures they print are the ones in the committed results. A report that stated
its own provenance would make the check meaningful; that is a change to the
document and is left for a part that owns the report prose.

**Verification.** `test_committed_results_are_current` green for the first time
since the tree was audited, `test_no_result_traces_to_a_missing_commit` and
`test_macros_match_the_committed_results` green, 27 of 27 pytest, and the
evaluation section prints 91, 70, 23421, and 12710, matching the committed
results exactly.

## 2026-08-09 Phase U3 landed: what the phase was actually about

**Not a bug.** The closing entry for the phase, written at the merge.

U3 was scoped as "harden the binary interface", and the shape of the work turned
out to be consistent enough to be worth naming. Every defect fixed in it was the
same defect: **a check that could not fail.**

- `shapeElements()` tested its product against the cap after multiplying, so the
  guard performed the overflow it existed to catch.
- The simulator grew its scratchpad to cover every result address before
  checking whether result addresses were in range, so the bounds check was
  answering a question it had already made true.
- The trap path called `assert(false)`, so in the build most people compile, the
  refusal path aborted instead of refusing.
- `validate()` recorded an element count per address and then only asked whether
  the address existed, so an over read validated.
- `getCount()` capped counts at 2^28 and called that a bound on work, while the
  vector sized from it was 2 GiB.
- `encodeFunction` emitted an error and returned success.
- `npu-sim` compared its input against the program's declared inputs only for
  input 0.
- A test asserted that hostile input cannot cause undefined behaviour, in a way
  that was itself undefined behaviour.

Eight defects, one pattern. The lesson is not "write more checks", it is that a
check needs a test that proves it can *fail*, and the corpus, the negative tests,
and the two build modes are what turn that from an intention into a fact. The
validation suite's habit of asserting **which** rule rejected a program, rather
than only that something did, is what caught two of these; a suite asserting only
rejection would have been green throughout.

**What landed.** `Program::validate()` with 22 named rules, `decode` meaning
decode plus validate, `decodeUnvalidated` for the disassembler, a bounds checked
simulator that refuses gracefully in every build mode and sizes strictly from the
declared budget, diagnostics in `npu-sim`, `npu-translate`, and
`AllocateScratchpad`, one `--input` per declared region, 36 validation tests, a
1000 iteration property test, a 358 case fuzz corpus, and a manual that documents
the format, the byte order, every check name, and the version policy.

**Gate.** 51 of 51 encoding, 9 of 9 simulator, 14 of 14 lit, 25 of 26 pytest,
ASan and UBSan clean over both GoogleTest binaries, dash-lint clean. The one red
pytest is `test_committed_results_are_current`, the provenance guard that is
stale by design for the whole phase and is Part 5's to clear; it is also the only
item the regression baseline reports as drift. No benchmark number moved, which
is what a validation and diagnostics phase should do.

## 2026-08-09 Phase U3: the fuzz test was the thing with undefined behaviour

**Symptom.** The gate for this part is the first to run the whole fuzz corpus
under UBSan; earlier parts ran `Validation.*` only. It aborted:

```
FuzzTest.cpp:383:54: runtime error: signed integer overflow:
9223372036854775807 + 8192 cannot be represented in type 'long int'
```

**Root cause.** In the test, not the decoder.
`Fuzz.DecodeUnvalidatedNeverCrashesEither` touches every field a disassembler
would, to prove that reading them cannot crash, and accumulated them into a
`volatile int64_t`. The corpus contains a file declaring `INT64_MAX` bytes of
scratchpad, and `decodeUnvalidated` returns it, correctly, because not
validating is the entire point of that entry point. So the first addition
overflowed. The test asserting that hostile input cannot cause undefined
behaviour was itself the undefined behaviour.

Confirmed pre-existing rather than introduced here: at Part 2's tip both the
`INT64_MAX` corpus case and the signed accumulator are already present,
unchanged. The near cap cases added in this part are all rejected, so they
never reach the accumulator. Nothing in this part caused it; the part's gate is
simply the first thing that looked.

**Chosen fix.** Accumulate in `uint64_t`, where wrapping is defined. The sum
was always meaningless, since the point is to touch the fields rather than to
compute anything.

One related decision. The loop over constant regions called `r.byteSize()`,
which multiplies the extents out and would overflow on a hostile shape for the
same reason. Rather than make `byteSize()` saturate, the loop now touches the
shape length. `byteSize()` has exactly four callers, all in
`InstructionEncoder.cpp`, all on shapes that came from the MLIR type system,
and `disassemble()` does not call it, so no shipping path reaches it with
decoded input. Hardening it would have been guarding against a caller that does
not exist, and the test would have been inventing the risk it then caught.

**Verification.** The full corpus under ASan and UBSan, 46 of 46 with
`EncodeFunction.*` excluded for the documented MLIR slab poisoning reason, and
no diagnostic of any kind. Peak RSS 99.9 MB under ASan, 0.15 s.

## 2026-08-09 Phase U3: the second input was always zero

**Symptom.** `npu-sim` parsed `--input` into a single `std::string`, so a second
`--input` overwrote the first and a program declaring two inputs ran with one of
them left as whatever the DRAM was initialised to, which is zeros. Nothing was
printed. The simulation completed, wrote an output, and reported statistics.

**Root cause.** Not really a bug in the parsing, which does exactly what a
single string can do. The bug is that the tool never compared what it was given
against what the program declared. `program->inputs` has the answer in it and
was consulted only for `inputs[0]`, to size check that one file. Everything
about the second input region was ignored, including its existence.

This is the same defect as the multi output one fixed earlier in this phase and
the multi function one in `npu-translate`: a tool written against the single
case, then handed a program that is not the single case, silently doing a
fraction of the work. Worth noting that none of the three were found by a test,
because every test in the repository uses LeNet, which has one input, one
output, and one function.

**Options considered.**

1. Accept `--input` repeatedly and require the count to match. Chosen. Spec 5.3
   allows refusing instead of implementing, but there is nothing hard here: the
   simulator already takes a vector of inputs, and `run()` already loops over
   `program->inputs`. The single string was the only thing in the way.
2. Accept one `--input` holding all inputs concatenated. Rejected: it needs the
   caller to know the exact byte layout, and a wrong split would be silent,
   which is the failure mode being removed.
3. Refuse a multi input program outright. Rejected as worse than the two lines
   of work needed to support it.

**Chosen fix.** `--input` collects into a vector, the count is compared against
`program->inputs.size()` before anything is read, and a mismatch is refused with
both numbers in the message. Each file's float count is then checked against its
own region's shape rather than only input 0. The usage string and the Tools
section of `docs/ISA_MANUAL.md` say so; the manual did not document `npu-sim` at
all before, so the numbered multi output files are now written down too.

A deliberate behaviour change rides along: a program with declared inputs run
with no `--input` used to simulate them as zeros and now is refused. Nothing in
the repository relied on it, since every caller passes one `--input` for a one
input model, and the benchmark and end to end paths are unchanged. No
`docs/BREAKING_CHANGES.md` entry, and the pytest suite is what confirms it.

**Verification.** A new pytest builds a genuinely two input program, an
`npu.add` of two arguments, through the real pipeline. With two `--input` flags
it runs and the output is `[11 22 33 44]`, which is the sum; had the second
input still been zeros it would have been `[1 2 3 4]`, so the assertion
distinguishes the fix from the bug rather than merely observing a clean exit.
With one flag it exits nonzero and the message names 2 and 1; with three, 2 and
3. Demonstrated at the terminal as well as in the test.

## 2026-08-09 Phase U3: an error message is not a failure

**Symptom.** Run `npu-translate` on a function holding an op the encoder has no
case for, in this instance an `npu.relu` that was never lowered to npuisa:

```
$ npu-translate test/Encoding/unencodable.mlir -o /tmp/u.nbin
loc(...): error: cannot encode unexpected op
$ echo $?
0
$ ls -la /tmp/u.nbin
-rw-r--r-- 1 elijah elijah 150 Aug  9 18:31 /tmp/u.nbin
```

It printed an error, exited successfully, and wrote a file.

**Root cause.** The `.Default` case of the encoder's `TypeSwitch` set the local
`emit` flag false and emitted a diagnostic, and `emit` is the same flag used by
the two ops that legitimately produce no instruction, `npuisa.const` and the
terminator. So "I have nothing to emit for this" and "I do not understand this"
were the same signal, and the function fell through to `return program` either
way.

What makes this the worst of the four defects in this part is the shape of the
artifact. A crash is fine, a nonzero exit is fine, no output is fine. This
produced a well formed `.nbin` that decodes, validates, and runs, and is simply
missing the relu. Every downstream check passes on it. A build script that
looks at the exit code sees success. The only evidence is a line of stderr that
scrolled past.

**Options considered.**

1. Return failure from inside the `.Default` lambda. Not possible directly, and
   working around it would stop at the first bad op.
2. Track it in the existing `emit` flag. Rejected: that flag means "no
   instruction for this op", which is a legitimate state for two ops. Conflating
   them is what caused this.
3. A separate `unencodable` flag checked after the loop. Chosen. One run then
   names every op it cannot encode instead of only the first, which matters when
   a lowering pass was skipped entirely and a dozen ops are unlowered.

**Chosen fix.** A `bool unencodable` alongside the loop, set only in `.Default`,
and `if (unencodable) return failure();` after the loop and before the halt is
appended. The caller in `npu-translate` already tested `mlir::failed(program)`
and already opened its output stream after that test, so no change was needed
there; that was checked rather than assumed.

**Incidental.** The lit test for this needs `not npu-translate`, and `not` was
not among the substituted tools in `test/lit.cfg.py`, so it failed with
`not: command not found`. Added it. Worth recording because it means no negative
tool test could have been written for this suite before now, which is a plausible
part of why a tool that exits 0 on failure went unnoticed.

**Verification.** `EncodeFunction.RefusesAnUnencodableOp` shown failing before
and passing after, asserting both the failure and that the diagnostic names the
problem. `test/Encoding/unencodable.mlir` runs the real tool and checks all
three properties: nonzero exit, the diagnostic, and no output file. After the
fix the same command exits nonzero and writes nothing. lit 14 of 14.

## 2026-08-09 Phase U3: a cap on the count is not a cap on the work

**Symptom.** The work order for this part asked only for corpus cases probing
the decoder's count cap from both sides, on the grounds that the corpus never
probed just under it. Adding the probes turned the request into a defect
report. The 36 new cases are a few dozen bytes each, and every one of them was
already correctly refused, but refusing them cost:

```
Maximum resident set size (kbytes): 2102888
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:43.37
```

Two gigabytes and forty three seconds to say no to 36 files that together
weigh under four kilobytes.

**Root cause.** `Reader::getCount()` rejected counts above `1u << 28` and
returned anything at or below it as trustworthy. That bounds the number, not
the work behind it. `getVec()` then does

```cpp
uint32_t n = getCount();
std::vector<int64_t> v(n);
```

which sizes and zero fills the vector before reading a single element, so a
count of 2^28 is a 2 GiB allocation regardless of how many bytes the file
actually holds. The cap was doing the opposite of its stated job for exactly
the values just below it: 2^28 and 2^28 minus one are the two counts it lets
through, and they are the two most expensive counts expressible. The cases the
old corpus did probe, `0xFFFFFFFF` and `1u << 29`, were all above the cap and
so were refused for free, which is why the hole never showed up.

Worth naming the general shape: a length prefixed format where the length is
validated against a constant rather than against the bytes remaining is a
decompression bomb by construction. The constant can only ever be a guess about
what is reasonable; the remaining byte count is the truth.

**Options considered.**

1. Lower the 2^28 cap. Rejected: it is a guess either way, and any cap high
   enough to be useful for real shapes is still high enough to be expensive.
2. Reserve incrementally and read as you go, so the allocation follows the
   bytes actually present. Rejected as a bigger change than needed, and it
   leaves the count itself unvalidated, so the loop bound is still attacker
   controlled.
3. Validate the count against the bytes that remain. Chosen. A count of `n`
   elements needs at least `n * minBytesPerElement` bytes behind it, and if
   they are not there the file is truncated, which the reader already knows how
   to say.

**Chosen fix.** `getCount` takes the least space one element can occupy and
refuses a count the remaining bytes cannot back:

```cpp
if (n > (1u << 28) || n > remaining() / minBytesPerElement) {
  ok = false;
  return 0;
}
```

with the per section minimums written down next to the magic: 12 bytes for a
region, 16 for a constant, 54 for an instruction, `sizeof(int64_t)` for a shape
element, `sizeof(float)` for constant data. They are lower bounds, so they stay
correct if a field is added later. The old cap stays as a second line, since a
file large enough to back a huge count is still not a file worth decoding.

This cannot reject a well formed file, because a well formed file by definition
carries the bytes it names. The 1000 iteration round trip property test is what
holds that down, and it stayed green.

**Verification.** The same 36 cases, same binary, after the change:

```
Maximum resident set size (kbytes): 6208
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:00.00
```

2.0 GiB to 6 MB. The whole encoding suite now peaks at 25.6 MB and runs in
0.41 s. Corpus grew from 322 to 358, which the `CorpusIsLargeEnough` test now
pins exactly rather than only flooring at 200, so a future change to the
generator has to justify a number. Encoding 47 of 47, simulator 9 of 9, lit 13
of 13.

## 2026-08-09 Phase U3: membership is not an extent

**Symptom.** Found by adversarial testing rather than by a failing test, and
recorded as ASSESSMENT 13.2 item 4. A `DMA_STORE` reading 100 elements from a
4 element buffer near the top of the scratchpad passes `Program::validate()`
and then traps in the simulator. The header on `Program.h` says validate checks
every invariant the simulator relies on, so either the header or the code was
wrong, and it was the code.

**Root cause.** The written before read walk keeps
`std::map<int64_t, int64_t> writtenElements`, address to element count. It
stores the count, and then only ever asks `find(addr) == end()`. The count sat
there unused. So the walk answered "did anything write here?" while the
question the simulator needs answered is "did enough get written here?".

The trapping case is the mild one, because it is at least loud. Move the same
over read down into the middle of the scratchpad and it stays in bounds: the
program validates, the simulator runs to completion, and 96 elements of
whatever is adjacent get folded into the result. No trap, no diagnostic, a
plausible looking wrong answer. That is precisely the failure mode the no
silent failures rule exists to prevent, and it survived a phase whose whole
purpose was to prevent it.

**Options considered.**

1. Track full shapes instead of counts, and check every operand exactly.
   Rejected for now: for `CONV2D` that means reproducing convolution shape
   inference inside the validator, which is a second implementation of
   something the compiler already does and a second thing to keep in sync.
2. Check only the ops whose operand extent is determined by the result extent,
   and require a weaker property of the rest. Chosen.
3. Leave it and rely on the simulator's bounds check. Rejected: the bounds
   check cannot see the interior over read at all, since it is in bounds.

**Chosen fix.** A new `operand-extent` check. Before the operand loop the walk
computes what this consumer reads:

- `DMA_STORE`, `RELU`, `ADD`, `MUL`, `RESHAPE` read `resultElements` from each
  operand, which is exact.
- `POOL_MAX` and `POOL_AVG` require at least `resultElements`, a lower bound,
  since a pool reads a window at least as large as its output for everything
  the backend emits.
- `CONV2D` and `MATMUL` require a non zero recorded count and nothing more.
  This is the weak rule, stated as such in the code comment. Their extents
  follow from the recorded shapes and this walk tracks counts, so a real check
  needs shape tracking. Recorded here so the gap is visible rather than
  implied.

The failure names the instruction index, the operand index, elements needed,
and elements written, so the message is enough to find the bug without a
debugger.

**Verification.** Three new tests, the first two shown red before and green
after. `RejectsAnOperandReadLargerThanWhatWasWritten` is the ASSESSMENT case,
reading 100 from 4 at address 32000 so the read would run past a 32768 byte
scratchpad. `RejectsAnInteriorOverRead` is the same over read at 20480, which
stays in bounds and would otherwise never be caught by anything. Both were
accepted before. `AcceptsAnExactExtentRead` reads exactly what was written and
was green before and after, which is what stops the new rule from being a
blanket refusal of `DMA_STORE`. Encoding 46 of 46, simulator 9 of 9, lit 13 of
13.

## 2026-08-09 Phase U3: a convenience that swallowed the hardening

**Symptom.** `Validation.SimulatorRefusesAnOutOfBoundsAccessInsteadOfCorruptingMemory`
failed. It plants a `resultAddr` far past the end of the scratchpad, runs the
program, and expects `SimResult.error` to name instruction 2. The simulator ran
it clean and returned no error at all, even though the bounds checked accessor
that the same phase had just added was sitting right there in the path.

**Root cause.** A convenience that predates the hardening, at the top of `run()`:

```cpp
int64_t spBytes = program.scratchpadBytes;
for (const Instruction &in : program.instructions)
  if (in.resultAddr >= 0)
    spBytes = std::max(spBytes, in.resultAddr + numElements(in.resultShape) * 4);
```

The scratchpad was then sized from `spBytes`. So the answer to "is this address
inside the scratchpad?" was computed by first making the scratchpad big enough
to contain the address. The check could still catch a negative address or a
misaligned one, but for the case it was written for, an oversized result
address, it was structurally unable to fire. The test was not wrong; the check
was unreachable.

Two things make this worse than a dead check. The loop runs before any
validation, so `in.resultAddr + numElements(in.resultShape) * 4` is arithmetic
on unvalidated attacker controlled values at the exact entry point U3 exists to
defend, and it can overflow int64 or ask for an absurd allocation. And the
comment under it told the reader the scratchpad "can exceed
program.scratchpadBytes", which documented the hole without anyone reading it
as one.

**Options considered.**

1. Gate the expansion behind `validate()`, so it only grows for programs already
   known good. Rejected: it reorders the arithmetic rather than removing it, and
   it keeps a rule where the declared budget means one thing for validated
   callers and another for library callers.
2. Keep the expansion behind an opt in flag for convenience callers. Rejected:
   spec 11.4 item 2 allows it, but a flag that makes the memory safety property
   optional is a flag someone will set.
3. Size strictly from the declared `scratchpadBytes`. Chosen, and this is what
   spec 11.4 item 2 lists first. It removes the arithmetic on unvalidated input
   instead of moving it, and it gives `scratchpadBytes` one meaning everywhere:
   the memory the program asked for.

**Chosen fix.** Delete the loop and size from the declared field:

```cpp
std::vector<float> sp(std::max<int64_t>(1, program.scratchpadBytes / 4), 0.0f);
```

**Did anything real regress?** No. `-npu-allocate-scratchpad` computes
`highWater = max(offset + size)` over every buffer it places and writes it to
`npuisa.scratchpad_bytes` (`AllocateScratchpad.cpp:226` and `:232`), and the
encoder copies that straight into `program.scratchpadBytes`
(`InstructionEncoder.cpp:108`). So every compiled program declares exactly the
extent it uses, with no slack and no shortfall, and the expansion was always a
no op for it. Confirmed by running the suites: lit 13 of 13, and the end to end
pytest, which is the real LeNet path through `npu-sim` including the 140 KB
spilling budget, unchanged. Both lit tests that reach the encoder run
`-npu-allocate-scratchpad` first, so neither depended on the expansion either.
Nothing goes in `docs/BREAKING_CHANGES.md`.

What did break is six hand built unit programs in `SimulatorTest.cpp`, which set
`dramBytes` but never `scratchpadBytes` and so had been running on a scratchpad
conjured entirely from their instruction stream. That is the finding, not
collateral damage: those tests asserted numerics against a memory the program
never declared. They now declare the smallest size that covers their writes (32,
48, 80, 64, 20, and 32 bytes) with the arithmetic written down, and that landed
as its own commit first so no commit on this branch carries a red simulator
suite.

**Verification.** The target test shown failing before and passing after, in
`build-asserts` and `build-ndebug` both. Encoding 43 of 43, simulator 9 of 9
including two new tests: `RefusesAWriteJustPastTheScratchpadEnd` puts a result
4 bytes past a 32 byte declaration and asserts the refusal names instruction 1
and reports the declared 32 byte region rather than a grown one, with a control
at 36 bytes that runs clean; `ScratchpadIsSizedFromTheDeclaredFieldOnly` works
in the last four cells of a 4096 byte declaration, which only succeeds if the
declaration and not the instruction extent is what allocated the memory. lit 13
of 13, pytest 24 passed with `test_committed_results_are_current` red, which is
the dirty tree provenance guard expected red for all of U3 (ASSESSMENT 13.3) and
is cleared by Part 5.

## 2026-08-09 Phase U3: an assert that fired on the case the check was for

**Symptom.** Not a test failure, which is why it survived review. The bounds
checked accessor added earlier in U3 ends its refusal path with

```cpp
assert(false && "simulator memory access out of bounds");
return nullptr;
```

so the moment the check actually fires, an assert enabled build aborts the
process. The `return nullptr` below it, the `SimResult.error` string filled in
just above it, and every null test at the call sites are all unreachable in the
build most people compile.

**Root cause.** Two contracts written into one function. `SimResult.error`
exists so that a caller can be handed a diagnostic, which is the U3 promise:
no silent failure, and no crash either. The assert says the opposite, that
reaching this point is a programming error worth aborting for. Both cannot be
true. It was reachable by design: the header says the simulator is reachable as
a library and from hand built `Program` values, which is exactly where an
unvalidated program comes from.

The comment above the accessor had drifted too. It claimed a failure "aborts in
a debug build and clamps to a scratch cell in a release build". The first half
described the assert. The second half described nothing at all: there is no
clamp anywhere in the function, and there never was in this revision. A comment
that describes a design that was considered and not built is worse than no
comment, because it is what a reader will believe.

**Options considered.**

1. Keep the assert and treat a trap as a bug in the caller. Rejected: it
   contradicts the reason `SimResult.error` exists, and it makes the library
   entry point abort the host process on hostile input.
2. Replace it with `llvm_unreachable` or an `abort` with a better message.
   Rejected for the same reason, and spec 11.4 item 5 asks for graceful refusal
   in every build mode.
3. Keep the assert but only under a debug flag the tests can turn off. Rejected:
   it makes the tested behaviour differ from the shipped behaviour, which is the
   defect, not the fix.
4. Delete the assert so the already correct refusal path is the only path.
   Chosen.

**Chosen fix.** Delete the assert and the now unused `<cassert>` include, and
rewrite the comment to state what the code does: every access is checked in
every build mode, the first refusal records its message and returns `nullptr`,
each caller tests the pointer and skips the access, and execution runs to the
end so the caller gets a result carrying the diagnostic. Only the first refusal
is kept, because it is the one that explains the run and the rest are its
consequences.

Audited all eleven `spAt` and `dramAt` call sites while here, since a missing
null test becomes a null dereference the moment the assert stops aborting
first. All eleven already test the pointer: the constant and input preload and
the output readback use `if (float *p = ...)`, and every opcode arm binds its
pointers and then tests them together before touching memory. Conv2D and MatMul
correctly distinguish a bias that is absent (two operands, `nullptr` is legal)
from a bias that was refused. No call site needed fixing.

**Verification.** `Validation.SimulatorRefusesAnOutOfBoundsAccessInsteadOfCorruptingMemory`
passes in both `build-asserts` (`-DCMAKE_BUILD_TYPE=Debug`, asserts on) and
`build-ndebug` (`-DCMAKE_BUILD_TYPE=Release`, `NDEBUG`), which is the pair that
would have diverged before. `grep -rn "assert(false)" lib/ tools/` is empty.

## 2026-08-09 Phase U3: a test that never reached the rule it named

**Symptom.** `Validation.RejectsRegionPastTheEndOfDram` failed, but not by the
program being accepted. `validate()` rejected it. What failed was the assertion
about which rule did the rejecting:

```
Expected equality of these values:
  error->check
    Which is: "region-offset"
  check
    Which is: "region-in-range"
rejected, but by the wrong rule: program: region-offset: output 0 has DRAM
offset 8190, which is not 4 byte aligned
```

**Root cause.** Test authoring, not product code. The test set
`p.outputs[0].dramOffset = 8190` to push a 40 byte output past the end of an
8192 byte DRAM. 8190 is not a multiple of 4, and `checkRegion()` tests alignment
before it tests range, so the alignment rule claimed the program and the range
rule never ran.

The design point is worth recording, because this is the first time it paid for
itself. `expectRejected()` asserts the rule name rather than merely that
something was rejected. A test that only checked "rejected" would have been
green here while exercising a completely different rule, and `region-in-range`
would have shipped with no coverage at all while appearing to have some. That
is the exact failure mode the file's header comment warns about, and it caught
its own author.

**Options considered.**

1. Reorder `checkRegion()` so range is tested before alignment. Rejected: it
   edits product code to suit a test, and alignment first is the correct order
   anyway, since every access indexes as `addr / 4` and a misaligned offset
   makes the range arithmetic meaningless.
2. Relax the assertion to "rejected by something". Rejected: that is precisely
   the weakness this file was written to avoid, and it would leave
   `region-in-range` untested while looking tested.
3. Choose an aligned offset that still overruns. Chosen.

**Chosen fix.** 8160. It is 4 byte aligned (8160 = 4 * 2040), and the output
region holds 10 fp32 elements, so it spans [8160, 8200), which ends 8 bytes past
an 8192 byte DRAM. Alignment passes, range fires, and the test asserts the rule
it was written for. The trailing comment now carries that arithmetic so the
constant is not a magic number, and says what the old one got wrong.

**Verification.** Shown failing before ("rejected, but by the wrong rule ...
region-offset ... not 4 byte aligned") and passing after. No product code was
touched, and the encoding suite moved by exactly this one test.

## 2026-08-09 Phase U3: the overflow guard was itself the overflow

**Symptom.** `Validation.RejectsShapeThatWouldOverflow` failed, in the most
pointed way available: the program it plants is the exact case the guard exists
for, and `validate()` accepted it. Built with `-fsanitize=undefined` the same
test also reported signed integer overflow at `Program.cpp:197`.

**Root cause.** `shapeElements()` accumulated the product and then checked it:

```cpp
n *= d;
if (n > kLimit)
  return std::nullopt;
```

A check can only run on a value that has already been computed, and computing
that value is the undefined behaviour. For a shape like `{2^40, 2^24}` the
multiply overflows int64 and wraps, so what the comparison sees is a small
number and the function returns a plausible element count for a shape it exists
to refuse. Downstream that count is multiplied by 4 and compared against a
region bound, where a wrapped product compares as comfortably in range. The
failure mode is therefore not a crash at decode but a program that validates
and then walks off the end of a buffer at run time, which is precisely what
phase U3 exists to make impossible.

Worth recording that the test was written before the implementation and was red
for a real reason, not a wrong expectation. A guard exercised only with inputs
an order of magnitude below its own limit looks correct forever.

**Options considered.**

1. Accumulate in a wider type (`__int128`) or in unsigned arithmetic and keep
   checking after the multiply. Rejected: it buys correctness with a compiler
   extension, or with wrapping semantics that are defined but still leave the
   check written the wrong way round for the next person to copy.
2. Test `n > kLimit / d` before the multiply. Chosen. It is the standard
   division based overflow test, it needs no wider type, and the `d <= 0`
   rejection immediately above it guarantees the divisor is at least 1.
3. Lower `kLimit` far enough that no product can overflow. Rejected: it changes
   an encoding contract to work around an arithmetic bug, and any cap large
   enough to be useful is still large enough to overflow when squared.

**Chosen fix.** Test the headroom before consuming it, so the guard never
performs the operation it is guarding:

```cpp
if (d <= 0 || d > kLimit)
  return std::nullopt;
if (n > kLimit / d)
  return std::nullopt;
n *= d;
```

`kLimit` stays at `int64_t{1} << 40` and the signature is unchanged, so the
three callers (the region check, the constant data check, and the instruction
result check) keep the contract they were written against. The comment above
the function now says the cap is inclusive, because that is the one part of the
behaviour a reader cannot recover without working through the integer division.

**Verification.** `Validation.RejectsShapeThatWouldOverflow` shown failing
before the change ("expected result-shape to reject this") and passing after.
Added `Validation.RejectsShapeAtTheOverflowBoundary`, which pins both sides of
the cap: `{2^20, 2^20}` is exactly 2^40 and has to fall through the shape rule
to `result-in-range`, while `{2^20, 2^21}` is one bit past and has to be caught
by `result-shape`. Asserting which rule fires is what keeps the boundary from
drifting silently, since either shape is rejected either way. A rebuilt
`build-san` running `Validation.*` under ASan and UBSan reports no diagnostic of
any kind, in particular nothing at `Program.cpp`.

## 2026-08-08 Phase U0: a regression net before any upgrade work starts

**Symptom.** Not a bug. The upgrade specification (`UPGRADE_SPEC_V3.md`) asks for a
long sequence of changes to a repository that currently works, under a prime
directive of not breaking it. Before Phase U0 there was no way to answer "did that
change move anything?" other than eyeballing test output. The four suites report
pass or fail but say nothing about instruction counts, cycles, DRAM traffic, or
numerics, which are exactly the things an optimizer change moves silently.

**Root cause.** The project has assertions but no recorded expectations. The end to
end pytest asserts agreement with onnxruntime at `rtol=1e-3`, five orders of
magnitude looser than the 3e-8 actually observed, so a numerics regression of four
orders of magnitude would pass. Nothing at all watched cycles or DRAM bytes.

**Options considered.**

1. Rely on the existing suites and read the diffs by hand each phase. Rejected:
   the interesting quantities are not asserted anywhere, so there is nothing to
   diff.
2. Add tighter assertions to the existing tests and stop there. Rejected as
   insufficient on its own: it catches numerics but not instruction counts,
   cycles, or DRAM traffic, and it would not notice a test quietly disappearing.
3. Record a machine readable snapshot of everything the repository does today and
   diff against it at every phase gate. Chosen.

**Chosen fix.** `scripts/regression-baseline.sh` (a thin wrapper that finds the
venv and the prebuilt lit) over `scripts/regression_baseline.py` (the engine).
It records per suite pass, fail, and skip counts plus the full test name list, the
cost model constants parsed straight out of `CostModel.h`, the tool versions, and
for each of the six LeNet cells the instruction count, simulated cycles, DRAM
bytes read and written, and the max absolute error against onnxruntime. The
simulated output tensor of every cell is frozen as a `.npy` golden file.

Three details worth recording:

- All four suites emit JUnit or XUnit XML natively (`llvm-lit --xunit-xml-output`,
  `--gtest_output=xml:`, `pytest --junitxml=`), so one parser covers all of them
  and the recorded shape is uniform. That was better than scraping four different
  human readable summaries.
- The instruction count comes from the simulator's `stats.instructions`, not from
  the regex in `run_benchmarks.py`. The two disagree badly: the regex reports
  91 / 82 / 70 for `-O0` / `-O1` / `-O2` and the simulator reports 28 / 25 / 21,
  because the regex counts `npuisa.const` (data, not an instruction) and matches
  inside type strings such as `!npuisa.buffer`. Recording the wrong number as the
  baseline would have baked the error in.
- The git sha and the tool versions are recorded but are notes rather than drift.
  The sha moves with every commit, and a machine update is not a behaviour change.
  `--strict-tools` promotes tool changes to failures when that is wanted.

**Verification.** Recorded at `7de39c6`: 37 passed, 0 failed across the five
suites. Ran `--check` immediately on unchanged code and it reported zero drift.
Then perturbed one cost model constant (`macsPerCycle` 256 to 255, chosen because
it feeds every conv and matmul cycle estimate while changing no numerics) and
`--check` failed with 10 items, catching it on three independent axes: the
constant itself, the `CostModelArithmetic::MatchesFormulas` GoogleTest flipping to
failed, and all six cells reporting `simulated_cycles` up by exactly 5. Reverted,
and `--check` went clean again. The net catches things.

**Incidental finding.** The first `ninja baseline-check` run reported a cmake
version change that the direct run did not. The cause is that a pip installed
cmake 4.4.0 in `~/.local/bin` shadows the apt cmake 4.2.3 on `PATH`, but only in
login shells. So the project can be configured by either of two cmake versions
depending on how the build was invoked, which is a real reproducibility hazard on
this machine. The baseline now records each tool as "resolved path: version" so
this surfaces as a legible note rather than a mysterious version change.

## 2026-08-08 Phase U2: ASan fires inside MLIR, and it is not our bug

**Symptom.** The new `sanitizers` CI job, run locally before pushing, aborts:

```
ERROR: AddressSanitizer: use-after-poison on address 0x70459d3e15b8
WRITE of size 32 at 0x70459d3e15b8 thread T0
    #1 llvm::SmallVectorImpl<std::pair<mlir::TypeID, void*>>::operator=(...)
    #2 mlir::Dialect::addType(mlir::TypeID, mlir::AbstractType&&)
    #5 mlir::BuiltinDialect::initialize()
    #10 EncodeFunction_LowersSmallProgram_Test::TestBody() EncodingTest.cpp:100
```

Every frame between the test and the fault is MLIR's own. `NPUSimulatorTests`
runs clean; only the one encoding test that constructs an `MLIRContext` fails.

**Root cause.** An instrumentation mismatch, not a memory bug. `llvm/Support/
Compiler.h` defines `LLVM_ADDRESS_SANITIZER_BUILD` purely from
`__SANITIZE_ADDRESS__`, which gcc defines whenever `-fsanitize=address` is on.
`BumpPtrAllocator` in `llvm/Support/Allocator.h` is header only and, under that
macro, poisons each new slab (line 351) and unpoisons per allocation. So the
copy of the allocator instantiated in our instrumented translation units
believes LLVM is an ASan build and poisons slab memory, while the prebuilt
`libMLIRIR.a`, compiled with no instrumentation and no matching unpoison, writes
straight into it. The shadow map shows exactly that: a clean allocation followed
by a poisoned tail being written.

**Options considered.**

1. Build a second LLVM with `-DLLVM_USE_SANITIZER=Address`. Correct, and the
   only thing that makes MLIR itself sanitizable. Rejected on cost: a second
   multi hour image, hours of CI per tag change, to find bugs in LLVM rather
   than in this project.
2. `ASAN_OPTIONS=detect_container_overflow=0`, the usual advice for linking
   instrumented code against uninstrumented LLVM. Rejected: that suppresses
   container annotation reports, and this is a `use-after-poison` from
   `BumpPtrAllocator`'s explicit poison calls, which the option does not cover.
3. Disable the annotations by defining the macro away. Rejected: `Compiler.h`
   defines it unconditionally inside the `__SANITIZE_ADDRESS__` branch, so it
   cannot be overridden without patching LLVM.
4. Scope the job to the code the job exists for. Chosen.

**Chosen fix.** The sanitizer job runs `NPUEncodingTests
--gtest_filter=-EncodeFunction.*` and the whole of `NPUSimulatorTests`. Nothing
is actually given up. ASan is here for the memory unsafe surface, which is
`Program::decode`, the `Program::validate` and fuzz corpus work landing in phase
U3, and the simulator's raw `spAt`/`dramAt` pointer arithmetic. None of it
touches MLIR. `EncodeFunction.*` still runs uninstrumented in `build-and-test`.
The exclusion is commented in `ci.yml` and in `docs/BUILD.md` with the reason,
because a bare `--gtest_filter` that looks like someone hiding a failure is
worse than the failure.

**Verification.** `NPUEncodingTests --gtest_filter=-EncodeFunction.*` passes 3
tests and `NPUSimulatorTests` passes 7, both clean under
`-fsanitize=address,undefined` with `halt_on_error=1` and `detect_leaks=1`.

## 2026-08-08 Phase U2: what the first reachability run found

**Symptom.** Not a failure so much as a measurement. The first run of
`scripts/check-reachability.py` reported six unreachable ops out of twelve, where
`docs/ASSESSMENT.md` section 2.2 had identified three.

**The three the audit already knew about**, `transpose`, `concat`, and
`batch_norm`, are missing every layer: no importer converter, no lowering
pattern, no encoder case, no simulator kernel.

**The three it did not.** `add` and `mul` are fully lowered, encoded, and
simulated, and have no ONNX converter at all, so nothing can produce one from a
real model; they exist only for hand written IR and for the lit tests. And
`avg_pool2d` is present at every layer and is exercised by nothing, because
LeNet uses max pooling throughout. That last one is the interesting category:
not broken, never run on a real graph, and invisible to a test suite that only
asks whether the tests pass.

**Chosen fix.** None yet, deliberately. Phase U2's job is the check, not the
implementation, and the gaps belong to U7 and U8. All six carry dated exemptions
in `docs/DESIGN_DECISIONS.md` and the check fails once a date passes.

One design note. The checker refuses to run at all if an op in `NPUOps.td` has no
entry in its `NPUISA_EQUIVALENT` table, rather than inferring a mapping. Adding
an op to the dialect should force an answer to "what does this become in the
ISA". An inferring checker would have quietly passed `transpose` on the day it
was added, which is the whole failure being guarded against.

## 2026-08-08 Phase U1: the published numbers came from a commit that never existed

**Symptom.** Phase U1 was meant to be routine cleanup: track the benchmark results,
and make the harness stop reusing stale ones. I wrote the staleness check first and
a test asserting the committed results match the tree. It failed, which was
expected, since `docs/ASSESSMENT.md` section 4.2 had already found the results were
three commits behind. What was not expected was the reason it gave:

```
generated at unknown commit 8095dbec, HEAD is d93e73de
```

**Root cause.** `git cat-file -e 8095dbec^{commit}` fails. That sha is not in this
repository. The assessment had read the manifest and assumed an old commit; in fact
the results were produced from a working tree that was never committed in the form
that produced them, probably an amended or discarded Phase 9 state. So the six
numbers the README headline table, the evaluation section, and both PDFs are built
from were reproducible from no point in the history. This is worse than stale. A
stale result can at least be reproduced by checking out its commit.

**Options considered.**

1. Compare the manifest sha to HEAD exactly, as `UPGRADE_SPEC_V3.md` section 8.1
   item 4 words it. Rejected after trying it. A result can only be committed by a
   commit that comes after the run that produced it, so under this rule every
   result is stale the moment it lands, every invocation regenerates the whole
   suite, and the committed files never match their own commit. The rule is
   self defeating as literally written.
2. Compare only the cost model constants. Rejected: it would not have caught this,
   since the cost model was unchanged throughout.
3. Compare the sha, and when it differs, ask whether anything that can actually
   move a number changed between then and the working tree. Chosen.

**Chosen fix.** `staleness()` replaces `valid()` and returns the reason rather than
a bool, so the harness can print why it is regenerating. A result is reusable when
its cost model constants match and either its manifest sha is HEAD, or `git diff`
between that sha and the tree touches nothing under `RESULT_INPUTS`: the dialect,
the passes, the encoder, the simulator, the tools, the frontend, and the harness
itself. Uncommitted edits count, because a result produced from a dirty tree is not
reproducible from any commit either. A sha the repository does not recognise is
stale by definition, which is what caught this. Deviation from the spec's literal
wording recorded in `docs/DESIGN_DECISIONS.md`.

**Verification.** Nine tests in `test/Python/test_benchmarks.py`, including one that
walks recent history for a documentation only commit and asserts the filter sees
through it, and `test_committed_results_are_current`, which is the standing guard.
Shown failing before the regeneration and passing after.

## 2026-08-08 Phase U1: refusing a batch size rather than lying about it

**Symptom.** `docs/ASSESSMENT.md` section 2.1: a 2 batch conv plus relu returns
1.19e-07 error on image 0 and 1.85 on image 1. No diagnostic anywhere.

**Root cause.** `Simulator.cpp` conv2d has `int64_t n = 0; // batch is 1 for the
supported models`, and `pool()` iterates `C = inS[1]` without ever seeing the batch
dimension. Neither is a coding mistake so much as a faithful implementation of a
specification whose stated scope was one LeNet at batch 1. Nothing else in the
pipeline had a reason to disagree, so the importer, the verifiers, the lowering,
and the allocator all accepted N greater than 1 and the allocator even sized the
buffers correctly for it.

**Options considered.**

1. Fix the kernels now. Rejected for this phase, not on merit: it is phase U6, it
   needs batched cost model changes and new GoogleTests, and U1's job is to stop
   the compiler being wrong, not to widen it. Shipping the guard first means the
   silent failure closes today rather than in two phases.
2. Reject any rank 4 tensor whose leading dimension is not 1. Rejected: a
   convolution weight is OIHW, so LeNet's 6x1x5x5 first kernel would be read as a
   batch of six and every real model would be refused. There is a test pinning
   this, because it is the obvious wrong way to write the guard.
3. Guard activations only, at the ops that are actually wrong. Chosen.

**Chosen fix.** `check_unbatched_activation` in the importer, called from the conv
and both pool converters, and `verifyUnbatchedActivation` in `NPUOps.cpp`, called
from the `conv2d`, `max_pool2d`, `avg_pool2d`, and `batch_norm` verifiers. Two
layers, as the spec asks, and both name the tensor and its shape and say the
limitation is tracked rather than permanent.

Deliberately not guarded: `matmul` and the elementwise ops. `matmul` iterates `M`
correctly, so a rank 2 batch is genuinely fine there, and relu, add, and mul are
elementwise over the whole buffer. Refusing those would be refusing something that
works, which the no silent failure rule does not ask for.

**Verification.** Four pytest cases and four lit cases, all shown failing before the
guard and passing after. Two of them are controls: batch 1 still imports, and a
6x1x5x5 weight is not mistaken for a batch.

## 2026-07-15 Phase 0: environment reconciliation

**Symptom.** The build spec (Section 3) assumes Ubuntu 24.04, a WSL budget of 20 GB
RAM / 24 processors, `LLVM_PARALLEL_COMPILE_JOBS=20`, and Python 3.10+. The actual
target machine reports different facts on every one of those axes, and one of them is
safety critical.

**Findings (verified 2026-07-15).**

- Disk is a non issue here. The WSL2 rootfs lives on `/dev/sdd` with about 932 GB free,
  and Windows C: has about 135 GB free. None of the spec's disk mitigations are needed.
- WSL2 Ubuntu 26.04 (not 24.04), kernel 6.18, user `elijah`, passwordless sudo.
- Toolchain present: gcc/g++ 15.2.0, cmake 4.2.3, ninja 1.13.2, git 2.53.0,
  python3 3.14.4, venv working. Missing and installed via apt: lld 21.1.8, ccache 4.12.3.
- The host `~/.wslconfig` deliberately caps WSL2 at `memory=12GB`, `processors=8`,
  `swap=8GB`, `autoMemoryReclaim=gradual`.

**Root cause of the deviation that matters.** The `.wslconfig` cap is not an oversight.
Its own header records that its absence crashed the machine on 2026-07-14: with no budget,
vmmemWSL grew to about 12.78 GB and never released it, leaving 2.2 GB free of 31.7 GB, and
the host paged itself to death (aggravated by GPU benchmark allocations spilling through
WDDM). The file explicitly instructs keeping build parallelism at or below 6 jobs.

**Options considered.**

1. Follow the spec literally: raise `.wslconfig` to 20 GB / 24 proc, build with 20 compile
   jobs. Rejected: directly reintroduces the condition that crashed the machine one day
   earlier, and 20 parallel gcc jobs compiling TableGen heavy MLIR translation units would
   exceed a 12 GB budget regardless.
2. Keep `.wslconfig` as is and adapt the build to the real budget. Chosen.

**Chosen fix.** Do not touch `.wslconfig`. Configure the one time LLVM/MLIR build with
`LLVM_PARALLEL_COMPILE_JOBS=6` and `LLVM_PARALLEL_LINK_JOBS=1`, link with lld, and enable
ccache. Accept that the build takes longer than the spec's 1 to 3 hour estimate at this
parallelism. Pin the LLVM tag to `llvmorg-22.1.8` (current tip of `release/22.x`) rather
than the moving branch, for reproducibility.

**Open risk carried forward.** Python is 3.14.4. torch, onnxruntime, and nanobind wheel
availability for 3.14 is unverified and is a risk for Phase 5 and later. To be checked
before the ONNX frontend work, with a 3.12 venv as the fallback plan.

**Verification.** `df`, `free`, `nproc`, `lsb_release`, tool `--version` probes captured
above. LLVM pinned tag confirmed by `git ls-remote`; shallow clone HEAD resolves to
`llvmorg-22.1.8`.

## 2026-07-15 Phase 0: repository relocated to WSL native storage (spaces break lit)

**Symptom.** After the LLVM build finished, `npu-opt` built and `npu-opt --help` worked,
but the very first lit test failed with `FileCheck: Too many positional arguments
specified!` and a shell error splitting a path at a space. The build tree sat under the
Windows project folder whose ancestors contain spaces (`Corrected Projects`,
`MLIR Backend for a Simulated Edge NPU`).

**Root cause.** LLVM's lit expands the `%s` substitution to the test file's real path and
does not quote it. Under the external `sh`, `npu-opt /mnt/c/.../Corrected Projects/...mlir`
splits into multiple arguments, so both `npu-opt` and `FileCheck` see too many positional
arguments. LLVM lit and FileCheck do not support spaces in paths, and lit resolves symlinks
to the real path, so a space-free symlink over the spaced directory did not help either
(verified: `%s` still expanded to the spaced `/mnt/c` realpath).

**Options considered.**

1. Keep the repo in the Windows folder and patch lit substitutions to quote `%s`. Rejected:
   fights the framework, fragile, and would have to be re-done for every future config.
2. Put the repo at a space-free Windows path such as `C:/dev/npu-mlir`. Space-free
   and my editing tools stay native, but WSL builds and lit still run over the slow 9p
   `/mnt/c` mount for the whole 12 phase project.
3. Host the canonical repo in WSL native storage at `/home/elijah/npu-mlir`. Space-free,
   native build and test speed, and the standard recommended layout for WSL2 development.
   Chosen.

**Chosen fix.** Relocated the git working tree (with history) to `/home/elijah/npu-mlir`.
Builds go to `/home/elijah/npu-mlir/build`. From Windows the repo is reachable at
`\\wsl.localhost\Ubuntu\home\elijah\npu-mlir`, which the Windows side editing tools handle
correctly (verified by reading and enumerating files over that path). A pointer file in the
original Windows folder records the new location. The original folder keeps only the spec
and that pointer, so there is a single source of truth.

**Verification.** After relocation, `ninja check-npu` reports `Passed: 1 (100.00%)` and
`npu-opt --help` lists the registered dialects. All paths in the generated
`lit.site.cfg.py` and in the `%s` expansion are now space-free.

## 2026-07-15 Phase 1: two ODS surprises building the first ops

Two failures worth recording while standing up the npu dialect, both of the "the
TableGen half and the C++ half of an interface are separate includes" family.

1. **`Variable not defined: 'SameOperandsAndResultType'`** from mlir-tblgen. This trait is
   not in `mlir/IR/OpBase.td` (it appears there only in FIXME comments). It is defined in
   `mlir/Interfaces/InferTypeOpInterface.td`, which must be included from the ops `.td`.

2. **`'InferTypeOpInterface' is not a member of 'mlir'`** at C++ compile time, after fixing
   1. Reason: `SameOperandsAndResultType` is a trait list that also mixes in
   `InferTypeOpInterface::Trait`, so the generated op class references
   `::mlir::InferTypeOpInterface`. The TableGen include is not enough; the C++ side needs
   `#include "mlir/Interfaces/InferTypeOpInterface.h"` in the ops header and the
   `MLIRInferTypeOpInterface` library on the dialect's `LINK_LIBS`.

**Lesson for later ops.** Any convenience trait may drag in an interface with a matching
C++ header and link library. When a trait is added in ODS, add its interface header and
link library at the same time rather than after the next build failure.

**Verification.** `ninja check-npu` reports `Passed: 2 (100.00%)`; the core ops round trip
through two `npu-opt` passes without change.

## 2026-07-15 Phase 2: CommonFolders poison template argument

**Symptom.** Using `constFoldBinaryOp<FloatAttr>` and `constFoldUnaryOp<FloatAttr>` from
`mlir/Dialect/CommonFolders.h` to fold the pointwise ops failed to compile with a static
assertion: "PoisonAttr is undefined, either add a dependency on UB dialect or pass void as
template argument to opt-out from poison semantics."

**Root cause.** In this LLVM release these helpers gained a `PoisonAttr` template parameter
that defaults to `ub::PoisonAttr`, whose definition is only available if the UB dialect is
linked. The parameter is the third one, after `AttrElementT` and `ElementValueT`. My first
fix passed `void` as the second argument, which wrongly set `ElementValueT` to void.

**Chosen fix.** Opt out of poison propagation by passing all three explicitly:
`constFoldBinaryOp<FloatAttr, APFloat, void>(...)` and the unary equivalent. This avoids
taking a dependency on the UB dialect for folds that cannot produce poison.

**Verification.** `-canonicalize` folds `add`, `mul`, and `relu` over constants to a single
`npu.constant`, and the canonicalization patterns (relu idempotence, reshape identity and
reshape of reshape) fire. The BatchNorm folding pass turns `bn(conv(x, W))` into one conv
with hand verified weights `[2, 6]` and bias `[-0.5, -1.5]`. `check-npu` reports 5 of 5.

## 2026-07-15 Phase 9: benchmark harness caught a spill correctness bug

**Symptom.** The first benchmark run at a tight scratchpad budget (140 KB, which forces the
allocator to spill) showed the maximum absolute error against onnxruntime jumping from
2.98e-08 (exact up to fp rounding) to about 0.08 at optimization levels O1 and O2. The
default 1 MB budget, which does not spill, stayed exact.

**Root cause.** The instruction encoder assigned DRAM offsets only to inputs, constants, and
the values returned from the function. A spill inserts a `dma_store` of an intermediate
buffer followed by a `dma_load` reload, and that spill store's result is a DRAM temporary
that is neither an input, a constant, nor a return value. With no offset assigned, the
`DenseMap` lookup returned the default 0, so every spill wrote to DRAM offset 0, clobbering
the model input, and the reload read the input back instead of the spilled buffer.

The scratchpad allocation lit test had checked only that spilling inserted the right number
of DMA instructions, never the numerics, so it did not catch this.

**Chosen fix.** Give every spill temporary its own DRAM region in the encoder. Scan the
block for `dma_store` ops whose result is not returned, assign each a fresh DRAM offset in
the unified `dramOffset` map, and lay them out after the constants and before the outputs.
The reload `dma_load` reads from the same map, so it now finds the spill region.

**Verification.** After the fix the objdump of a spilling program shows the spill store going
to a distinct DRAM offset (`dram[0x800]`, separate from the inputs at 0x0 and 0x400 and the
outputs), and every benchmark cell, spilling or not, is back to 2.98e-08 against onnxruntime.
Added an end to end pytest at a 140 KB budget to lock the fix in.

---

# v3 rebuild starts here (2026-08-19)

Everything above this line is v1 and v2 era work against the old source tree,
which the commit at the head of `phase/p0-foundations` removed from the working
tree and left in history. Everything below is the v3 rebuild, which releases as
`v2.0.0`. I keep both in one file on purpose: the debug report groups entries by
theme rather than by era, and a defect I hit in v1 and hit again in v3 is worth
more read next to itself than filed in a second document.

## 2026-08-19 Phase 0: three traps in the scaffold, none of them in the compiler

**Symptom.** None of the three showed up as a failing test. All three were
things that looked configured and were not, which is the failure mode a
skeleton is most exposed to, because at P0 there is no code whose behaviour
would contradict a bad setting.

**lit will not pass an empty suite.** The build specification says `ninja -C
build check-npu` passes on an empty suite at P0. It does not. llvm-lit prints
`did not discover any tests for provided path(s)` and exits 2, and
`--allow-empty-runs` does not change that: `llvm/utils/lit/tests/selecting.py`
in the pinned LLVM contains a test asserting the flag deliberately does not
suppress that error, which is as clear a statement of intent as upstream ever
gives. The flag only covers a suite that found tests and then filtered them all
away.

I could have made the target pass by making it not run lit. I did the opposite
and gave the suite one real test: `test/Smoke/npu-opt-roundtrip.mlir` parses and
prints a two operation module through `npu-opt` and checks the output with
FileCheck. That is a test of the thing P0 actually delivers, which is the
harness, and it means the gate is met by something that ran. If P1 opens with a
broken dialect, this test having passed at P0 says the breakage is in the
dialect and not in the build. Logged as D-0001.

**The pytest PYTHONPATH wiring was set in a key nothing reads.** Section 3.3
insists the MLIR bindings path be wired in three places and warns that missing
it fails every Python test at import for a reason unrelated to the code under
test. I wired it as `env = [...]` under `[tool.pytest.ini_options]`, which is
the obvious spelling and is wrong here: `env` belongs to the `pytest-env`
plugin, this environment does not have it, and pytest treats an unknown config
key as a warning and carries on. The wiring would have passed review and done
nothing.

`test/Python/conftest.py` does it instead, with no plugin needed, and resolves
the path from `MLIR_PYTHON_PACKAGES_DIR`, then from this repository's own CMake
cache, then from the default. Reading the cache is the part I would keep if I
kept only one: it means pytest and lit take the path from the same value the
configure step computed, rather than from two hardcoded strings that have to be
kept in step by hand. I proved it by running pytest with `PYTHONPATH` unset in
the environment, and by writing `test_bindings_wiring.py`, which imports
`mlir.ir` and builds a module so that a future break names the wiring instead of
blaming whichever test ran first. Logged as D-0002.

**A lock file that locks nothing.** `pip freeze` writes torch as
`2.13.0+cpu`, because the installed build is the CPU one. That local version
lives on the PyTorch CPU index and has never been on PyPI, so a clean install
from the frozen file fails outright with `No matching distribution found`. The
gate asks for proof that a clean venv installs from the lock, and the first
attempt at that proof is what found this; the file had looked fine.

The fix is `--extra-index-url https://download.pytorch.org/whl/cpu` written
into the lock file itself, so the index travels with the pins. I want to record
why I did not take the easier route of deleting the `+cpu` suffix: that makes
PyPI resolve, and what it resolves to is the CUDA build. It would have turned a
loud failure into a quiet one, changed what reference generation runs on, and
pulled about two gigabytes of CUDA wheels onto a machine whose GPU this project
deliberately does not use. Logged as D-0003.

**A fourth thing, smaller, worth one line.** My configure time check for the
MLIR Python bindings looked for `mlir/__init__.py` and warned that a perfectly
working install was missing. The bindings are a namespace package and ship no
`__init__.py`. The check looks for `mlir/ir.py` now.

**Verification.** `cmake` configures clean, `ninja -C build -j6` builds
`npu-opt`, `./build/bin/npu-opt --help` exits 0, `ninja -C build check-npu`
reports 1 of 1, `python -m pytest -q` reports 2 passed with `PYTHONPATH` unset,
`bash scripts/dash-lint.sh --self-test` meets 8 of 8 expectations,
`bash scripts/dash-lint.sh` is clean over the tree, and `reuse lint` reports
33 of 33 files carrying copyright and licence information.

## 2026-08-19 Phase 0: reconciling the upgrade line, and a push that would not push

**Symptom.** Three separate things, none of which was a compiler bug and all
three of which were in the way of the P0 gate. The reconcile itself went
quietly. Then `git push origin main` hung, indefinitely, with no output and no
prompt. Then, separately, the opset probe printed a number I had been told to
expect, which is its own small trap because a confirmed prediction is the
easiest kind of result to stop reading carefully.

**The reconcile, and the four commits that netted to nothing.** The clone
recipe of Section 0.5 leaves `upgrade/u4-measurement-integrity` checked out,
because that is what the source repository had checked out, and it leaves `main`
as a local branch materialised while `origin/*` still pointed at the local
source. Merging u4 into `main` in the clone was the substantive half. The other
half was four commits I had forgotten existed: `Update README.md`, four times,
made through the GitHub web editor months apart. Two of them added text and two
of them took the same text back out, so the net diff of all four against the
merge base is empty.

That is worth a paragraph rather than a footnote, because an empty net diff is
exactly the shape of change that a reconcile can silently drop and nobody
notices for a year. I merged them rather than resetting past them, at `52ed1da`,
which keeps the four commits reachable and makes the reconcile a merge of the
real remote history instead of an assertion that my local `main` was the truth.
The tree after the merge is byte identical to the tree before it, and that
identity is the check I ran rather than reading the four diffs and deciding they
looked harmless.

**Root cause of the hang: git-credential-manager on the Windows side.** WSL2
inherits the Windows git credential helper, and this environment resolves it to
`git-credential-manager`. That helper wants to raise a GUI prompt. From a
non-interactive WSL shell there is nothing to raise it into, so it waits, and
`git push` waits with it, forever, with no output at all. The failure gives no
indication that credentials are what it is stuck on, which is the reason this
cost more than it should have: a hang with no message reads as a network problem
long before it reads as an authentication problem.

**Options I considered.** Storing a token in `~/.git-credentials` was the
obvious one and I did not take it: that writes a long lived credential to disk
in plaintext for the sake of one push. Reconfiguring the global credential
helper was the second, and it edits state outside this repository to fix a
problem inside it. I wanted something scoped to the command.

**The fix.** Pipe a token from `gh` into an inline credential helper that lives
only for the duration of the push:

```
git -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' push origin main
```

with `GH_TOKEN` set from `gh auth token` in the same command. Nothing is
written to disk and the global configuration is untouched.

Two details cost me a second and third attempt, and both are about the token
string rather than about git. First, capturing `gh auth token` through
PowerShell gives back a **UTF-8 byte order mark** on the front of the string.
Git sends it verbatim, GitHub rejects the credential, and the error is a plain
authentication failure that says nothing about an invisible three byte prefix.
Second, the same capture leaves a **trailing carriage return**, because
PowerShell line endings are CRLF and the shell on the other side does not strip
it. Same symptom, same uninformative message. Stripping both, the push went
through first time.

I am recording the two stripping steps as separate facts because they are
separate bugs with an identical symptom, and fixing one and not the other looks
exactly like the fix not working.

**The opset probe, run rather than assumed.** Section 3.3 gives the probe and
Section 0.3 predicts it resolves to 23. I ran it in `~/npu-venv` on this machine
on 2026-08-19 rather than copying the number, which is what the specification
asks for and is also the only thing that makes the pin a fact about this
machine. Output: torch 2.13.0+cpu reports an exporter maximum of 23, onnx 1.22.0
reports a checker ceiling of 27, onnxruntime is 1.27.0. Walking downward from
27, opset 27 was rejected by the checker or the runtime with `Fail`, and 26 was
accepted by both. So the pin is `min(23, 26) = 23`, bound by the exporter.

The predicted number was right and the interesting part was not the number. It
was the gap between onnx's declared ceiling of 27 and the 26 that actually round
trips: the installed onnx announces support for an opset that its own checker or
the installed runtime then refuses. Had I copied 23 out of the specification I
would have got the same pin and would not have learned that the tools disagree
with themselves one opset above where I am working. Recorded as
`docs/adr/0002-onnx-opset-pin.md`.

**Verification.** `git remote get-url origin` prints the GitHub URL and not a
local path; `main` is at `52ed1da` and matches the remote; all six upgrade
branches are published; `git -C ~/npu-mlir rev-parse HEAD` still reads
`99408bc14b4f6331ce03ebf1dc0aecce1529afa8` with only the untracked
`upgrade_parts/` dirty, which is the frozen fallback exactly as it was. The
opset probe output is quoted verbatim in record 0002.

## 2026-08-19 Phase 0: the owner raised the WSL2 memory cap to 15 GB

Not a defect, a deliberate environment change, recorded because three project
documents state the old value and because the ceiling is the one environmental
constraint everything else plans around.

The guest memory cap in the host `~/.wslconfig` went from 12 GB to 15 GB at my
explicit instruction, mid Phase P0. The 12 GB figure dated from 2026-07-14,
when running WSL2 uncapped crashed the machine outright; the cap is the crash
mitigation, and the specification wrote it down as non negotiable on that
history. Raising it to 15 GB trades about 3 GB of Windows headroom for guest
capacity on a 31.7 GB host. The swap (8 GB), `autoMemoryReclaim=gradual`,
`pageReporting`, and the 28 processors are all unchanged, and the guest
verified the new ceiling after `wsl --shutdown` with `free -h` reporting 14Gi
total.

What deliberately did not change: the parallelism numbers. `-j6` for memory
hungry compiles and `LLVM_PARALLEL_LINK_JOBS=1` for any forced LLVM rebuild
were measured under the 12 GB cap, and nothing has re-measured them at 15 GB,
so they stay in force as the known safe settings rather than being scaled up
by arithmetic. If the host starts paging under combined load, the revert is
one line in `~/.wslconfig` and a `wsl --shutdown`.

Updated in the same commit: `docs/adr/0001`, `docs/adr/0003`, `docs/BUILD.md`,
and one comment in `.github/workflows/ci.yml`. The v1 era entries above that
cite 12 GB are history and stay as written.

## 2026-08-19 Phase 0: the skeleton went red twice before it went green, and both reds were real

The gate wants CI green with the image pulling, and the sequence that got there
is worth its URLs because it is the proof of failure discipline arriving early
and uninvited. The image published on the first attempt (run 32205653261,
roughly two hours on the hosted runner). The first run of build-and-test with
that image then died on its opening step: inside a job container the runner
falls back to `sh` for run steps, dash rejects `set -o pipefail`, and every
step in the job had been written against bash and had never once executed under
the shell it actually got. That is D-0004, red at
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32213043383>,
fixed by a job level `defaults.run.shell: bash`.

The next run got through configure and the build and then failed check-npu:
`build/bin/llvm-lit: not found`. The local build links the LLVM build tree,
which carries `llvm-lit`; the image carries an install tree, which does not,
and the pip installed lit has to be named with `LLVM_EXTERNAL_LIT`. That is
D-0005, red at
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32213209291>.

Green, with check-npu 1 of 1 inside the container and every guarded off step
printing that it is off:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32213397267>.

Neither defect was in the compiler, both were in the difference between the
environment the code was written in and the environment it ran in, and both
were caught by the skeleton on its first day. Cheap net, first catch.

## 2026-08-19 Phase 1: the dialect, and three things that were harder than the design implies

The `npu` dialect landed in three commits: the operations with their verifiers,
the tiling interface as external models, and the tests with the generated
reference and the reachability script. Fourteen operations, three attributes,
one shared piece of shape arithmetic, and no types of its own. What follows is
what did not go the way the design's prose suggested it would.

**The shared windowed arithmetic was the easy part, and the drop rule was not.**
The design says the opset 19 pooling formula gains a rule: with `ceil_mode = 1`,
a sliding window whose first element would start inside the right padded region
is dropped. It says the rule is routinely missed. What it does not say, and what
took a while to see, is that the rule is nearly untestable by accident. Most
parameter sets where the drop fires are parameter sets where the ceiling and the
floor already agree, so the drop takes the ceiling's answer back down to the
floor's and the whole rule is invisible. A test written without noticing that
would pass against an implementation that had never implemented the drop at all.

The case in `ops.mlir` is therefore chosen rather than found: input 6, kernel 2,
stride 3, pads 0 and 1. The ceiling gives 3, the floor gives 2, and the drop
takes the ceiling's 3 down to 2. Beside it sits input 7 with the same kernel and
stride and no padding, where the ceiling gives 3, the floor gives 2, and the drop
does **not** fire because the last window starts at 6 and the input runs to 7.
The pair is what pins the rule: an implementation without the drop passes the
second and fails the first, and an implementation that always drops fails the
second. The arithmetic for both is written into the test file as a comment,
because a test that asserts a shape without saying where the shape came from is
a test nobody can check.

**Two ODS features the design would have let me use turned out to be wrong for
this dialect, and both failed at link time rather than at their cause.**
`useDefaultTypePrinterParser` generates declarations for `parseType` and
`printType`; this dialect defines no types, so nothing defines them, and the
build gets an undefined symbol at the final link of `npu-opt` with no indication
that a one line TableGen flag caused it. And `SingleBlockImplicitTerminator`
builds a terminator for an empty region by calling `YieldOp::build` with no
operands, which does not exist and should not: `npu.yield` always carries the
value it yields, and a fused region with an implicitly created empty yield would
be a region yielding nothing while its operation has a result. Both are now
`SingleBlock` plus an explicit verifier rule, and both have their reason written
in the source beside them, because the next person to reach for the convenient
flag will reach for it for the same reason I did.

**The unit tests do not use `add_mlir_unittest`, and that is not a style
choice.** `add_mlir_unittest` wraps LLVM's `add_unittest`, which lives inside
the LLVM build and is not exported to an out of tree project, so it is simply
not a command here. What an out of tree project against an LLVM *build tree* does
have is the exported `llvm_gtest` target and the bundled gtest headers under
`third-party/`. Against an installed LLVM *prefix*, which is what the CI image
is, it has neither. So the unit test subdirectory is guarded on the target
existing and the configure log says which of the two it found. The consequence is
real and is not hidden: `NPUTilingTests` builds and passes locally and is not
built in CI at all. That is the honest state at P1 and the activation table
already keeps every GoogleTest binary guarded off until its own phase.

**The reachability check found its own first defect before it checked anything
else.** Switching the CI step on meant reading its guard, and the guard named
`include/npu/NPUOps.td`, a path that has never existed in this repository. The
step had been printing "OFF until P1" since P0 and would have gone on printing it
forever. That is D-0006, and the general lesson is worth more than the fix: a
guard whose condition can never be satisfied is a check that has been deleted
rather than deferred, and the two are indistinguishable from the run log, because
both are green and both say the step is waiting. The only way to tell them apart
is to prove the step red on the day it activates, which is what the proof of
failure discipline already asks for and what I did for all three of the
reachability check's rules.

## 2026-08-19 Phase 1: both new gates proven red on the day they activated

The activation table says a step that switches on gets broken once,
deliberately, because a step that has only ever been green is a step nobody
has tested. P1 switched on two steps, and the proof ran as three commits on a
scratch branch, phase/p1-activation-proof, deleted after use.

First fault: one word changed in the committed `docs/DIALECT_REFERENCE.md`.
Caught by build-and-test at the staleness step, which printed the diff and the
regeneration command. Red at
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32216846851>.

Second fault: the `Reachability: imported computation.` line removed from
`npu.relu`'s ODS description, with the reference restored. This one fault
turned both gates red at once, and that is the design agreeing with itself: the
classification lives in the description, the description feeds the generated
reference, so declassifying an operation cannot escape either check. lint
failed at check-reachability and build-and-test failed at staleness. Red at
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32216983456>.

Restore commit, everything green again:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32217118546>.

Both faults were caught by the job and step designed to catch them, which is
the finding worth recording: no fault had to be adjusted to fit its net.

In the same phase, the llvm-image workflow's push trigger is retired. It
existed to bootstrap the first publish, since workflow_dispatch only offers
workflows already on the default branch. After the P0 merge it fired a
redundant hour long rebuild of an image that already existed, whose only
effects would have been runner time and a moved tag digest, and whose
cancellation left a red X on the merge commit. Rebuilds are now a decision, a
button, not a merge side effect.

## 2026-08-19 Phase 2: two defects the tests found, and one the test harness hid

Picking up P2 from an interrupted session, the dialect core was committed at
`00cce3b` and the lit suites were on disk and untracked. Running them for the
first time turned up two defects in the committed code, and both are the kind
that survive review because the reasoning around them is right and only the
mechanism is wrong.

**A null memory space crashed the operand type predicate.** `memref<4x4xf32>`
with no memory space has a null memory space attribute, and the predicates were
written with `llvm::isa`, which dereferences its argument to reach its type id.
`npu-opt` died with a segmentation fault and no diagnostic. `isa_and_present`
answers false for null and is the right idiom. That is D-0008.

The symptom is worth separating from the cause, because the symptom is what
cost the time. Under lit this showed up as the whole of `invalid.mlir` failing,
not as one case failing, because a crash partway through a `-split-input-file`
run takes the process down and the remaining sections never execute. A file with
thirty independent cases reported as one failure whose message was a stack
trace. The instinct was to bisect the file; the faster route, which is what
worked, was to count the `// -----` separators the tool printed before it died
and read the section after that count. Worth remembering: with
`-split-input-file`, the number of separators echoed on stdout before the crash
is the index of the section that crashed.

**The overlap scan made two transfers in flight unrepresentable.** This is the
one I would not have found by reading. Rule 4 refuses an intervening operation
that does not implement `MemoryEffectOpInterface`, on the correct grounds that an
operation which cannot say what it touches has not said it touches nothing. But
`npuisa.await` declares no memory effect deliberately, per Section 8, so the
conservative branch caught the one operation guaranteed to be harmless. The
consequence: two asynchronous loads to provably disjoint destinations, with both
awaits after both producers, were rejected. That shape is not an edge case, it is
the double buffering of Section 5.1, which is the entire reason the asynchronous
form exists. The verifier was wrong about its own reason for existing. That is
D-0009.

What actually surfaced it was a test written for a different rule. I was pinning
the canonicalization's *negative* half, the cases where an async operation must
not fold back to the synchronous form, and one of those cases is two transfers in
flight. It never reached the fold, because it never parsed. The general point,
and the reason this is in the log rather than only in the defect file: the rule
had been tested only in the shape where a compute instruction sits between a
transfer and its await, and every test of it passed. A verifier can be
comprehensively tested against the configuration its author had in mind and still
refuse the configuration the feature was built for. Writing the negative cases for
an unrelated rule is what covered the gap, which argues for writing them even when
the positive cases look complete.

**A test harness trap that cost a debugging round.** I drew the section banners
in `canonicalize.mlir` with lines of dashes, matching the style of the other
suites. `-split-input-file` looks for a comment line of dashes as its separator,
so every banner silently became a split marker and the checks after each one
landed in the wrong section. The failure presented as a `CHECK-LABEL` not finding
a function that was plainly in the file. The banners in that file are drawn with
`=` now and the reason is written at the top of it.

Two smaller findings, recorded because each is a claim in a test that is not what
it appears to be. `CHECK-SAME` continues a match on the *same output line*, and
MLIR prints an operation on one line, so a `CHECK` ending in `%{{.*}}` consumes
to end of line and leaves the `CHECK-SAME` nothing to match. Worse, the in place
relu test used `%[[X:.*]]` to assert that the input and the destination are the
same value, and the greedy capture swallowed the rest of the line, so the check
that was supposed to prove aliasing was asserting nothing at all. Both are now
`[^ ]*`. And `npuisa.concat`'s empty variadic form cannot be spelled in the
custom assembly syntax at all: `ins()` and `ins( : )` are both parse errors,
because the format wants operands and types around a literal colon and with no
operands there is nothing on either side. The verifier rule that rejects an empty
concatenation is still right, since a pass building the operation programmatically
can produce one, but it is reachable only through the generic form, and that is
how the test spells it now.

**The CI gtest debt is paid, and the image republish covers P3 as well.** P1 left
this open: the unit test binaries link `llvm_gtest`, which an LLVM *build tree*
exports and an installed *prefix* does not, so they were built locally and not in
CI. P2 activates `NPUInterfaceTests`, so it had to be solved. The fix is a search
with a fallback in the top level CMakeLists, preferring the build tree's bundled
gtest when present and falling back to `find_package(GTest)` otherwise, with both
paths ending at the same two variables so no test CMakeLists knows which was
taken. Both branches are proven to build and run the same 18 tests locally, the
fallback by configuring against a deliberately nonexistent third-party directory.
`docker/Dockerfile.llvm` installs `libgtest-dev` into the final image for the
fallback to find; on this base it ships prebuilt static libraries and a CMake
package config, which older Debian derivatives did not, so the image's smoke test
checks for the config file rather than assuming it.

Since publishing the image is an hour of runner time, the same revision also
turns `MLIR_ENABLE_BINDINGS_PYTHON` on, which P3 needs and which the P0 notes had
scheduled as a P3 deliverable. One republish now instead of two. The bindings land
at `/opt/llvm/python_packages/mlir_core`, which is the directory to put on
`PYTHONPATH`; the `mlir` package itself is one level below that, because MLIR's
`MLIR_BINDINGS_PYTHON_INSTALL_PREFIX` defaults to a path ending *at* the package
directory rather than at the directory to import from. Getting that level wrong
produces an `ImportError` naming a package the image does contain, so both paths
are written into the Dockerfile and the smoke test imports `mlir.ir` and
constructs a `Context` rather than merely checking that a directory exists.

## 2026-08-19 Phase 2: an image republish with one defect, then both new gates proven red

Closing P2 took one image republish and one proof cycle, and both left evidence.

The republish came first, because the activation table switches NPUInterfaceTests
on at P2 and the P0 image could not build a gtest target at all. The first
attempt (run 32222527819) died at CMake configure inside MLIRDetectPythonEnv:
the builder stage had the interpreter but not python3-dev, and FindPython3's
Development component wants the headers. That is D-0010, invisible at P0 for
the boring reason that the bindings were off and nothing asked for headers. One
package name later the rebuild went through (run 32223127919) and the tag moved
to sha256:43f2f9d6, an image that carries googletest, the MLIR Python bindings
at /opt/llvm/python_packages/mlir_core, and gcovr. The dev image follows it by
digest, and the P0 digest stays resolvable for reproducing the earlier runs.

With the image in place the branch went green across all four jobs (run
32245240094), which is the first CI run in this repository to execute the
interface tests and the coverage job for real.

Then the proof, per the activation discipline: one wrong expectation in
InterfaceTest.cpp, a test failure rather than a build break, pushed on a scratch
branch. One fault, two nets, both red in run 32245632105: build-and-test at the
NPUInterfaceTests step, coverage before it reported a number. That second red is
the honest form of the coverage proof at P2, because at a threshold of zero the
threshold arm cannot fail and perturbing it would prove nothing; the
threshold-gate proof belongs to P8, where the thresholds become real. The revert
went green in run 32246428660 and the scratch branch is deleted.

One process lesson closes the phase. A session working from a stale local main
concluded P1 had never merged and rewrote the merge plan around that; the fetch
showed P1 merged all along. A merge conclusion is drawn against origin/main
after a fetch, never against a local ref nobody has pulled.

## 2026-08-19 Phase 3: the frontend, and four things the exporter decided for me

Four of this phase's decisions were not made by reading Section 11. They were
made by exporting a model, looking at what came back, and finding that the
document's premise did not hold on this toolchain. Recording all four together
because they have the same shape: a rule that reads as arbitrary in the
specification turns out to be describing a graph the exporter does not produce.

**The exporter writes `count_include_pad = 1` on every `AveragePool`.** Section
11 says to reject `count_include_pad = 1` with a diagnostic naming the node, and
the reason it gives is that this project's kernel divides by the contributing
count. Implemented literally, that rejects every average pool the dynamo
exporter can emit, pads or no pads, because it sets the attribute
unconditionally. The two settings disagree only when a window overlaps the
padded region, so the rule became: refuse `count_include_pad = 1` when any pad
is non zero, accept it when every pad is zero, and say which in the diagnostic.
That is not a softening. The acceptance condition is checked, it is the
condition under which the two behaviours are provably identical, and both halves
have a test.

The same shape again with `Reshape`: the exporter writes `allowzero = 1`
unconditionally, and `allowzero` only changes anything when the target shape
contains a zero. Same resolution, same reasoning, same pair of tests.

**`AdaptiveAvgPool2d` does not export as `GlobalAveragePool`.** Section 15 puts
global average pooling in the depthwise separable block. On torch 2.13 every
spelling of it, `nn.AdaptiveAvgPool2d((1, 1))`, `F.adaptive_avg_pool2d`, and
`x.mean(dim=(2, 3))`, lowers to a `ReduceMean` node, which is not in this
project's operator set. `nn.AvgPool2d` with a kernel equal to the spatial extent
does export as `AveragePool` and computes exactly the same thing, so the block
keeps its purpose and the `GlobalAveragePool` converter got its suite model in
the conv plus batch norm stack instead. The alternative was hand building a
third model, which would have cost the suite its only torch exported grouped
convolution.

**The `Mul` that Section 15 calls a rank 1 per channel scale exports as a rank 4
initializer.** Written in PyTorch as `scale.reshape(1, -1, 1, 1)`, which is the
only way to write it, constant folding turns the reshape into an initializer of
dims `[1, 8, 1, 1]`. A carve out that matched only a literally rank 1
initializer would have expanded every per channel constant in the suite and
fired on nothing. So the carve out is defined by what a constant broadcasts as
rather than by the rank it was stored with.

Which led straight into the phase's worst near miss, D-0014. Having widened the
match, I widened it one shape too far and accepted `[C]` as well. ONNX
broadcasting aligns from the trailing axis, so `[C]` against `N x C x H x W`
broadcasts over the width and not over the channels, and on any model where the
channel count and the width are equal that would have imported a per column
vector as a per channel one. Legal IR, passes every verifier, wrong numbers, and
nothing would have caught it before the end to end comparison at P8. The
regression test is written on a `1 x 4 x 3 x 4` activation on purpose, where the
two readings differ only if you know the rule.

**The specification's own layers disagreed, and the dialect moved.** Section 11
keeps a channel shaped constant unexpanded so that `-npu-fuse-bias` has a
channel shaped addend to guard on; Section 15 puts the same carve out on a per
channel `Mul`. P1's `NPUOps.td` had instead required both operands of `npu.add`
and `npu.mul` to have the result shape, with the carve out becoming a bias
operand on the consuming convolution. That reading fails both cases: folding the
addend into the convolution at import leaves the fusion pass nothing to fuse,
which is the outcome the carve out exists to prevent, and a per channel scale
has no bias operand anywhere to be folded into. So the verifier relaxed, to a
rank 1 rhs of the result's channel extent and nothing else, with only the rhs
allowed to be the broadcast side so there is one spelling for the pass to match.
D-0012 and `adr/0005`.

## 2026-08-19 Phase 3: a suite that reported every test passing and then segfaulted

**Symptom.** The first full run of the new pytest suite printed
`13 failed, 122 passed` and then exited 139. The thirteen failures were fixture
problems and were expected to be fixable. The 139 was not in the summary at all.

**Root cause.** `ModuleBuilder` entered MLIR's `InsertionPoint` context in
`begin_function` and left it in `end_function`, which is the happy path only.
About a third of this suite's tests exist to make a converter raise, and every
one of those unwound out of the builder without reaching `end_function`, leaving
the insertion point on MLIR's thread local stack pointing into a module that was
then freed. Nothing failed at the time. The crash came at interpreter shutdown,
after the last test had reported a clean expected failure.

**Why it is worth an entry rather than only a defect number.** The failure mode
is a suite whose summary line says everything passed and whose exit code says
the process died, and those are the two things a reader and a runner
respectively look at. A CI step that grepped the summary would have called it
green. The reason this project's would not is that the step checks the exit
code, which is also what makes the exit 5 rule for an empty collection worth
writing down: both are cases where the exit code is the only honest signal.

**Chosen fix.** Two `contextlib.ExitStack`s, an outer one for the context and
the location and an inner one for the function's insertion point, with
`__exit__` closing both unconditionally. `ExitStack.close` is idempotent, so
`end_function` closing the inner one on the happy path costs nothing. Verified
in both directions: patched back to the old teardown the suite exits 139 on 74
passing tests, restored it exits 0 on the same 74. D-0013.

**One smaller trap from the same session, for the next person who adds a package
directory.** `reuse lint` failed on the `__pycache__` files under the new,
entirely untracked `python/` directory, even though `.gitignore` covers
`__pycache__/` and `git check-ignore` agrees. Staging the directory made it
pass. reuse's gitignore handling does not reach inside a directory git has never
seen, so a new package root will fail reuse until its first `git add`. Not a
defect in this repository, but it costs ten minutes if you go looking for a
missing SPDX header that is not missing.

## 2026-08-19 Phase 3: how the frontend emits IR, and the one hazard it buys

The `npu` dialect is C++ only and there are no Python bindings for it, which
Section 5.1 does not mention because it draws the importer and the dialect
without saying how the first reaches the second. Three ways exist and the record
is `adr/0004`; the chosen one is unregistered operations through the MLIR Python
bindings with `./build/bin/npu-opt` as the verification gate, made mandatory
rather than optional, so the text `npu-opt` prints is what `import_model`
returns.

The reason to write it in the log as well as in the record is the hazard, which
took a probe to find and would not have been found by reading. MLIR promotes the
inherent attributes of a registered operation into its properties when it parses
a generic form, and an attribute whose name matches no inherent one is kept as a
**discardable** attribute rather than rejected. So `"npu.conv2d"(...) {strydes =
array<i64: 9, 9>}` parses, prints, verifies, and runs with `strides` at its ODS
default. Nothing anywhere says a word about it.

The probe that found it is worth repeating on any future dialect: print the
module generically through `npu-opt --mlir-print-op-generic` and look at where
each attribute landed. Properties print as `<{...}>` and discardables as a bare
`{...}` after them, so the distinction is visible in text and the check is a
parse rather than a judgement. The importer runs that scan on every module and
refuses any `npu` operation carrying a discardable dictionary. No operation it
emits has a legitimate one, so the rule is total and needs no exceptions list.

Two smaller findings from the same probe. Optional and variadic operands need no
`operandSegmentSizes` on any operation of this dialect, because each has at most
one variadic group and MLIR infers the split; passing one anyway leaves it
sitting in the discardable dictionary, which is how the hazard was noticed in
the first place. And `str(module)` prints without debug information, so the
`NameLoc` every operation carries was being dropped on the way to `npu-opt` and
the round trip was handing back file and line locations pointing at stdin. The
builder asks for `get_asm(enable_debug_info=True)` and the round trip asks for
`--mlir-print-debuginfo`, which is what makes Section 11's requirement that
every operation carries its ONNX node name something the next stage can actually
see.

## 2026-08-20 Phase 3: three activation proofs, and the one that proved nothing first

P3 switched on two steps, mypy and pytest, and the pytest step carries a
separate claim, that an empty collection exiting 5 is read as failure. Three
proofs, on a scratch branch since deleted, each fault built so exactly one net
could catch it.

mypy: the opset pin annotated Final[str] while assigned 23. pytest, black and
ruff have no opinion about an annotation contradiction; only mypy went red, in
the lint job, run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32307339884>.

pytest: one suite expectation turned wrong, the resnet block asserted to hold
two Mul nodes where the generator emits one. Only the pytest step went red, in
build-and-test, run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32307711201>.

The exit 5 arm took two attempts, and the first is the lesson. The handoff
recipe pointed testpaths at a directory with no tests, verified locally with a
bare pytest invocation. CI stayed green, run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32307981414>,
and the green was correct: the CI step passes test/Python on the command line,
and a command line path makes pytest ignore testpaths entirely, so the
perturbation never reached the step it was meant to break. A proof rehearsed
under a different invocation than the gate uses proves the rehearsal, not the
gate. The second attempt deselects every test through an unsatisfiable default
marker expression, which travels through any invocation, was verified locally
to exit 5 through the exact command CI runs, and went red where it should, run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32308435681>,
with the step naming exit 5 and what it means. The restore went green in run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32308808081>.

One mechanical footnote: reverting the second perturbation also reverted that
commit's bundled restoration of testpaths, so the restore took two commits. A
proof commit that fixes one thing and breaks another makes its own revert a
half measure; keep perturbation commits to exactly one change.

## 2026-08-20, phase P4: lowering the npu dialect to npuisa

### The one-shot-bufferize attempt, and what it actually settled

The roadmap entry for this phase does not let me choose a mechanism without
measuring first: attempt One-Shot Bufferize, record the outcome either way, and
if two space DMA insertion is not expressible through it, write the evidence
into a decision record. So I ran it, five ways, on one convolution and one relu
in the shape the frontend emits, and the runs are in
`docs/adr/0006-lowering-mechanism-and-the-bufferization-attempt.md` with their
output.

What I expected to find was a configuration problem. What I found was a
signature:

    using DefaultMemorySpaceFn = std::function<std::optional<Attribute>(TensorType)>;

That hook takes a tensor **type** and returns one memory space. A function
argument that lives in DRAM and a scratchpad temporary of identical type are the
same argument to that function, so they get the same answer, always. The
infrastructure's model is one space per value. This machine's model is that a
value entering the compute units exists in two spaces with a transfer between
them. No setting of the first expresses the second, and `must-infer-memory-space`
says so out loud: "could not infer memory space" on the first `tensor.empty`.

The thing I nearly got wrong was concluding it from run 1. Run 1 fails with "op
was not bufferized" because no `npu` operation implements
`BufferizableOpInterface`, and that is a fixable complaint, not an answer. It
would have been easy to stop there and write a record saying the interface was
not implemented, which is true and beside the point. The answer needed runs 3
and 4: run 3 to see what the infrastructure produces when it is allowed to
proceed, which is memrefs in the default space with no DMA anywhere, and run 4
to see the hook refuse. Implementing the interface on all twelve operations
would have reproduced run 3 with the `npu` operations gone, because
`getBufferType` returns one buffer type per tensor value and the lowering needs
two buffers and a copy for one value.

Recorded because the failure mode generalises: an infrastructure that refuses
your input at the first step is telling you about step one, and the question you
came with is usually answered three steps later.

### A crash found by a test that was asking about something else

Writing the refusal cases for the lowering, I wanted an operation whose result
type has no memory space, and reached for a reshape of a `tensor<?x4xf32>`. The
tool aborted, inside `ReshapeOp::verify`, on an assertion in `getNumElements()`,
with a stack trace pointing into LLVM and no diagnostic at all.

`NPUTypes.td` has said since P1 that "a dynamic dimension is refused at the type
level rather than by a verifier". The three constraints under that sentence were
`RankedTensorOf`, which requires a static rank and says nothing about extents. So
the sentence was a comment describing a rule nothing enforced, and it had been
sitting there for three phases with tests passing over it, because the frontend
refuses a dynamic extent at import and nothing else in the tree writes one.

The fix is `StaticShapeTensorOf`, which is what the sentence always claimed and
what the `npuisa` side has done since P2. That is D-0015, and it is a P1 change
made at P4, so a reviewer should look at it as one. I did consider recording it
and leaving it: it is not this phase's code and the phase was already large. I
fixed it because the alternative is a known crash left in the tree behind a
sentence that says it cannot happen, and because the fix is three lines plus a
regenerated reference. The three regression cases abort against the old spelling
and are diagnosed against the new one.

The generalisable half: a comment asserting an invariant is worth grepping for
the enforcement of. This one had the enforcement in the same file, one word away
from being right.

### Four transfers nobody asked for, found by reading output rather than by a test

The batch norm decomposition consumes gamma, beta, mean and variance at rewrite
time and computes a multiplier and an addend from their values. It left the four
`npu.constant` operations behind with no uses. Everything passed. The program was
correct.

Then I read the output, and there were seven `npuisa.dma_load` operations where
there should have been three. The conversion does not care whether a constant is
used: it is an illegal operation, the pattern fires, and out comes a DRAM buffer
and a transfer to bring it on chip. Nothing downstream removes them, because a
transfer has memory effects by design and is not dead code a canonicalizer may
delete. They would have reached the encoder and been executed.

This is worth more than its two line fix. Section 8 names exactly three
permitted producers of DMA so that a fourth is recognisable as a defect, and I
had produced a fourth **inside the first**, in the pass that is meant to be the
one place the invariant is established. No test caught it because no test asked
how much DMA there was, only what it looked like. That is what
`dma-boundaries.mlir` is for, and it is why the counting cases in it are written
with `CHECK-NOT` after the count rather than as a list of the transfers I
expected to see: a check that enumerates what should be there passes on a
program that also has something else.

D-0016, and the regression test is named after the claim rather than the
mechanism.

### A smaller trap, for whoever writes the next lit test

Two FileCheck failures in `lowering.mlir` cost more time than the pass did, and
both were the same mistake. `CHECK: npuisa.relu ins(%{{.*}} : memref<...>)`
followed by `CHECK-SAME: outs(...)` cannot match: the `.*` is greedy, each
CHECK-SAME is a separate match that must begin where the previous one ended, and
the first pattern has already consumed the rest of the line. Within one pattern
FileCheck backtracks and it works; across a CHECK-SAME chain it does not.
Bounding every SSA placeholder as `%{{[a-z_0-9]+}}` fixes it and reads better,
since the thing being matched really is a name and not arbitrary text.

The second was an ordering error rather than a regex one. I wrote
`CHECK: npuisa.const`, then `CHECK-COUNT-2: npuisa.dma_load`, on a function
whose first transfer is the argument load and therefore appears **before** the
constant. FileCheck matches in order, so only one load remained to be counted.
Checks encode an order as well as a presence, and on straight line output that
order is the program's.

## 2026-08-20, phase P5: the allocator, and what its two experiments measured

Two experiments land with the allocator and both were predicted before they were
run, in `experiments/predictions/p5-allocator-compile-time.md`, committed at
`4069bc2`, strictly before the commit carrying these numbers. Ground rule 15
makes the commit order the evidence. **One prediction was met and one was
wrong**, and the wrong one is more interesting, so it goes first.

**All numbers below are wall clock measurements on one machine**: WSL2 on
Windows 11, kernel 6.18.33.2, 28 logical processors visible, 14 GiB of guest
memory, an assertions enabled Debug build of LLVM 22.1.8. They are not a claim
about complexity and they are not comparable with a number from another machine.

### The compile time curve, and a prediction that was wrong

Section 13.1 asks for a synthetic function at 500, 1000, 2000 and 5000
operations so the growth curve is visible rather than a single point.
`experiments/compile_time_benchmark.py` is that benchmark. It reads the pass's
own wall time out of `--mlir-timing`, so parsing and printing are excluded;
both are linear with a large constant and at these sizes they dominate the
total, which would hide exactly what the benchmark exists to show.

| size | operations | buffers | pass s | total s | exponent |
|---|---|---|---|---|---|
| 500 | 500 | 249 | 0.0023 | 0.0136 | |
| 1000 | 1000 | 499 | 0.0046 | 0.0209 | 1.00 |
| 2000 | 2000 | 999 | 0.0096 | 0.0382 | 1.06 |
| 5000 | 5000 | 2499 | 0.0261 | 0.0870 | 1.09 |

Best of five runs per size. The exponent is `log(t2 / t1) / log(n2 / n1)`
between consecutive rows, and the mean over the curve is 1.05.

**I predicted 1.5 to 2.0, rising across the curve, and said that below 1.3 would
mean I had mismodelled the constant factors. It came out at 1.05.** So I had
mismodelled the constant factors, and the prediction stands unedited in the
prediction file with this entry as its answer.

The reasoning behind the prediction was not wrong about the code. Offset
assignment really does scan every already placed buffer for each new one, so
there really is a quadratic term, and it really does grow a hundredfold between
500 and 5000 where the linear term grows tenfold. What I got wrong was the
constants on either side of that. The quadratic term's inner loop is a struct
copy and two integer comparisons on a `SmallVector` that is already in cache.
The linear term's inner loop walks MLIR users, does `DenseMap` lookups keyed on
`Operation *`, and builds a `SmallVector` per buffer, in a build with
`_GLIBCXX_ASSERTIONS` on. Three million of the former is cheaper than five
thousand of the latter, and at 5000 operations the linear term is still winning.

That is worth writing down as a general lesson rather than as an excuse: **an
asymptotic argument about which term dominates is a statement about the limit,
and a benchmark at four sizes is a statement about four sizes.** The crossover
exists and is somewhere well beyond 5000 operations. Whether it matters is a
different question and the answer today is no: 5000 operations is an order of
magnitude larger than any model in the suite, and it allocates in 26
milliseconds.

The other three predictions in that section were met. Under 100 milliseconds at
5000: 26 ms. Total time dominated by parsing at every size: the ratio of total
to pass time falls from 5.9 to 3.3 across the curve, so parsing dominates
throughout while its share shrinks, which is what a linear parser against a
slightly superlinear pass should do. No spilling at any size: `spill_count` is
zero everywhere, since the chain's peak is two buffers of 256 bytes against a
mebibyte of budget.

**What I am not doing about it.** The obvious optimization is an interval tree
in place of the linear scan over placed buffers. It is not going in. Section
13.1 asks for the sweep line and says nothing about the placement's data
structure, the measurement says the term it would fix is not the one that costs
anything at any size this project compiles, and an unmeasured optimization is
how a phase turns into two. If P13's tiling pass makes functions an order of
magnitude longer, this benchmark is already committed and will say so.

### The fragmentation ratio per model, and a prediction that was mostly met

`experiments/allocator_fragmentation.py` compiles each of the seven suite models
through `-npu-lower-to-npuisa` and `-npu-allocate-scratchpad` under both
strategies at the default budget of 1048576 bytes, and reads the ratio off the
function. Ratio is `npuisa.scratchpad_bytes` over
`npuisa.scratchpad_peak_bytes`: the assigned high water mark over the sweep line
peak, which is the lower bound any placement could reach.

| model | pack bytes | pack ratio | interval bytes | interval ratio | peak |
|---|---|---|---|---|---|
| `conv_bn_relu_stack` | 6432 | 1.0000 | 7872 | 1.2239 | 6432 |
| `depthwise_separable` | 8192 | 1.0000 | 10816 | 1.3203 | 8192 |
| `dilated_stack` | 8036 | 1.0035 | 11812 | 1.4750 | 8008 |
| `inception_block` | 6848 | 1.0178 | 10112 | 1.5030 | 6728 |
| `lenet` | 194592 | 1.0002 | 194592 | 1.0002 | 194560 |
| `lenet_batched` | 200800 | 1.0000 | 200832 | 1.0002 | 200800 |
| `resnet_block` | 8480 | 1.0000 | 8512 | 1.0038 | 8480 |

Nothing spills at the default budget, so every number here is a placement result
rather than a spilling result, which is what makes them comparable.

Met: `pack` is never worse than `interval` on any model, which was the claim I
flagged as the interesting one because greedy by size is not optimal in general
and a program where the interval scheme wins is constructible. `pack` stays at
or below 1.05 everywhere, peaking at 1.0178 on `inception_block`. At least one
branching model shows `interval` at 1.10 or worse: three of them do, and
`inception_block` reaches 1.5030, which is a placement using half again as many
bytes as the program needs. Every model fits the default budget, and `lenet` is
190 KiB, which is the low hundreds of kilobytes I said.

Missed, in a small and instructive way: I predicted `lenet` and `lenet_batched`
at exactly 1.00 under both strategies because they are chains, and `lenet` comes
out at 1.0002 under both. The 32 byte difference is **alignment**, not
fragmentation. The peak is a sum of raw buffer sizes and the high water mark is
a sum of offsets rounded up to 64 bytes, so a buffer whose size is not a
multiple of 64 can push everything above it up by a few bytes the peak does not
count. `lenet` has six distinct buffer sizes that are not multiples of 64, at
24, 40, 336, 480, 600 and 4704 bytes, and only 32 bytes of rounding survives
into the high water mark, because the rest of it lands under buffers that were
going to be there anyway.

That is a real property of the metric and not a defect, but it is worth stating
plainly because the metric is the headline one: **the fragmentation ratio as
defined by Section 13.1 includes alignment padding.** Every published ratio has
a floor slightly above 1.0 that has nothing to do with the packing algorithm.
Separating the two would mean defining a second peak that rounds each buffer up
before summing, and I have not done that, because the ratio the three papers
report is the one Section 13.1 names and a second definition would be a second
number to keep straight. The size of the effect is on the record here: 0.02
percent on `lenet`.

### The pad order defect, and why the suite caught it three phases late

Running the suite through the allocator is what found D-0019: the `npuisa`
windowed verifier reordered its pads before computing the output extent, so
every asymmetric pad got a wrong implied extent and was refused. `dilated_stack`
would not lower at all.

The mechanism is in the defect log. What belongs here is the shape of the miss.
The formula lives in one shared helper for exactly the reason the helper's own
header gives: two copies would eventually disagree. There is one copy and both
levels call it, and the `npuisa` level still got a different answer, because the
disagreement moved from the formula into the **argument order at one call
site**. Sharing an implementation removes one class of divergence and leaves its
interface as the new place for the same failure to live.

The reason it survived from P2 is simpler and worse: every pad in every test was
symmetric, and under a symmetric pad the two orders produce the same numbers. A
test suite built from `[1, 1, 1, 1]` and `[0, 0, 0, 0]` cannot see this bug at
all. The model that carries asymmetric padding is `dilated_stack`, which Section
15 put in the suite precisely because it forces cases nothing else reaches, and
it did exactly that, three phases after it was written, in a verifier rather
than in the importer it was aimed at.

**The rule I am taking out of it: a parameter with an order needs a test whose
entries differ.** Symmetric fixtures are the default because they are easy to
read, and they are the reason an order bug can pass every test in a file.

### Why the activation proof gets rehearsed under the exact CI invocation

`NPUAllocatorTests` switches on at this phase, so Section 19.0 requires it be
broken once deliberately and shown red. The recipe is in
`docs/PHASE_STATE.md` and it is one line, which is the whole point.

The rule the recipe follows, and the reason for it: **the rehearsal has to run
the binary the way the CI step runs it, not the way a developer runs it.** The
step is `./build/bin/NPUAllocatorTests` with no arguments and `set -euo
pipefail` around it. A developer rehearsing with `--gtest_filter` on the one
test they broke proves that the test fails, which was never in doubt; what needs
proving is that a failure inside the binary reaches the step's exit code and
turns the job red. Those are different claims, and the second is the one the
activation table asks about. P3's handoff already recorded an activation proof
that proved nothing the first time it was performed, and this is the same hazard
wearing different clothes: a proof performed under conditions the real thing
does not share.

### The two things about MLIR that cost time this phase

**A pass option is not an integer.** An ODS option declared `int64_t` is an
`llvm::cl::opt<int64_t>`, and streaming one into a diagnostic picks the `char`
overload: an alignment of 48 printed as the character `0`. That is D-0017, and
the reason it is worth an entry rather than a shrug is that it is invisible at
the point of use, applies to every numeric option in the project, and produces a
message that actively misleads. Told the alignment is 0 when you passed 48, the
obvious conclusion is that the option was not read, and you go looking in the
pass manager.

**`memref.view` requires an identity layout on its result.** Section 8 says the
allocator materialises every offset as a `memref.view` over one flat
`memref<Nxi8>`, and that is exactly right until a buffer carries a strided
layout map, which is what an NHWC tensor lowers to. The verifier rejects it. The
answer is a view at the buffer's extents with a `memref.reinterpret_cast` on top
restoring the layout, which costs nothing at run time and is visible in the IR.
It is worth knowing before writing the pass rather than after, and it is the
kind of constraint that is documented in the operation's description and nowhere
a reader would look first.

## 2026-08-20 Phase 5: the activation proof that was caught by the wrong net first

The NPUAllocatorTests step switched on at P5, and the proof discipline asks for
it to be broken once and shown red. The first fault inverted the sweep line's
deaths before definitions tie break inside the pass itself, and it never
reached the step it was aimed at: check-npu caught it first, in run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32326641102>,
because the P5 lit suites assert byte offsets by value and a miscounted peak
moves them. The CI section says a fault caught by a different net than expected
is a finding to record rather than a reason to adjust the fault, and the
finding here is a good one: the lit tests and the unit tests cover the same
arithmetic from two sides, and the lit side sits earlier in the job.

That run still left the new step without a red of its own, so a second fault
was built that only the step could see: one wrong expected peak in
AllocatorTest.cpp, invisible to lit because lit never compiles the unit tests.
It went red exactly at NPUAllocatorTests, with coverage agreeing, in run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32326939623>.
The restore went green in run
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32327122856>.

The general shape, for the next activation: a product side fault proves the
whole net and usually lights the earliest gate; a test side fault is what
isolates the one step whose activation is being proved. Doing both, in that
order, proves the step and measures the depth of the net in front of it.

## 2026-08-20, phase P6: the binary format, and the four gates that switched on

Section 9 in full, plus the generated ISA description of Section 9.4 and the
fuzzing of Section 17.3. Seven commits on `phase/p6-binary-format`, cut from
`f6baff2`.

### Generating the ISA first, which the roadmap is right about

The roadmap says to build the description before the encoder, because
generating the opcode enum afterwards means writing the encoder twice. That is
correct and it is worth saying why it is more than an ordering preference. The
generated `OpcodeInfo` table carries the arity, the field presence mask, the
memory space per operand slot and the element type masks, and `validate()` reads
all four out of it. Written by hand first, those rules would have been written
as `if (opcode == MATMUL && operands.size() < 2)` in a dozen places, and the
second pass would not have been a port, it would have been a rewrite of the
validator's whole shape.

The generator refuses a half filled record rather than emitting a blank row: an
opcode with no format string, no semantics line, no shape rule, no accepted
element type, or fewer declared operand spaces than it takes operands is a
generation failure. That is cheap to write and it is what makes the claim
"adding an opcode touches one description file and then fails to build" true
rather than aspirational.

**The mechanism that makes it fail to build is `-Werror=switch` over the
generated enum with no `default` label.** Two layers use it: the semantic
dispatch in `Validation.cpp`, and the per opcode builder in `PropertyTest.cpp`.
Everything else is table driven and needs no case. That is the honest scope: the
generated tables cover the mechanical layers on their own, and the switches
catch the two places where a human has to decide something. The simulator's
dispatch skeleton is generated as an X macro for P7 to expand.

### The namespace collision, caught in the first hour

The binary format wanted to be `namespace npu`. The tensor level dialect already
owns `mlir::npu`, and a second `::npu` is ambiguous in every translation unit
that says `using namespace mlir;` and then names either one. Renaming to `nbin`
cost four characters and a rename pass over six files. Leaving it would have cost
a qualification argument at every phase that touches both levels, and P7 touches
both levels on its first day.

### What the corpus and the fuzzer each found

The seed corpus of Section 17.3 is 734 hand written cases and it found one
defect, D-0020: a `RESHAPE` whose result held a different number of elements
from its operand was accepted, because the manual stated the rule and nothing
enforced it. That is exactly the kind of thing a table of enumerated malformed
inputs is good at, and exactly the limit of it: the case was one somebody
thought of while reading the manual.

The coverage guided target found two the corpus did not. D-0022 is a signed
overflow in the disassembler's contiguity walk, on the one path in the project
that runs before validation, and it needed a stride vector that was *right* for
a shape that was absurd. A person writing a malformed operand writes a wrong
stride vector. D-0023 turned up while reading the minimized input's listing: an
instruction with a missing mandatory operand disassembled to a blank line,
opcode and all, which is `npu-objdump` failing at its only job on exactly the
file it exists for.

D-0021 came from UndefinedBehaviorSanitizer on the corpus, on the sanitizers
job's first real run: four range diagnostics computed the end of a range the
check above had just refused, and the operand extent check did the same in a
comparison rather than a message. The consequence on this machine is a wrapped
number in a message nobody reads. What it is, though, is undefined behaviour at
a site whose surrounding code is a bounds check, and the assumption a compiler
would draw from it is that the address is small.

**Three tools, three different classes of defect, and no overlap between them.**
That is the argument for having all three rather than the cheapest one.

### The allocator hook, twice wrong before it was right

Section 17.3 wants the allocation bound measured through a hook rather than
asserted in prose. The first version replaced `operator new` and
`operator delete` with a size header in front of every block and measured peak
live bytes. It works in the gcc build and segfaults under AddressSanitizer
before the first test finishes: ASan defines both operators too, both as strong
symbols, and which definition wins can be decided differently for the two of
them. Allocations came from this file with the header offset applied and
deallocations went to ASan's `operator delete`, which handed the offset pointer
to its own `free`.

The second version dropped the header and forwarded to `malloc`. ASan then
correctly reported an alloc-dealloc-mismatch, because it records which family a
block came from. `alloc_dealloc_mismatch=0` would have silenced it, and
suppressing an AddressSanitizer check inside the one job whose entire purpose is
AddressSanitizer is not a fix.

The third version is the one that ships: the hook is compiled out under the
sanitizers entirely, and the two claims are split across the two builds. The gcc
build measures the bytes; the clang build proves the memory safety; both run the
whole corpus. The metric changed with it, from peak live to total requested,
which is a stricter bound and immune to a deallocation the hook never saw. The
test asserts the hook was called at all, because a replacement that lost the
link would report zero for every case and pass.

### The four activation proofs, and the one that measured the net

Section 19.0 switches on `NPUEncodingTests`, the ISA staleness gate, the
`sanitizers` job and `nightly.yml`'s fuzz job at this phase, and 19.1 says to
break each once and show it red.

The P5 handoff left a shape for this: a product side fault proves the whole net
and usually lights the earliest gate; a test side fault isolates the one step
being proved. Both were done for `NPUEncodingTests`, and the product side one
produced a finding rather than a confirmation.

**The product side fault lit nothing but the step it was aimed at.** Swapping
two adjacent `i32` writes in `Program::encode` produces files that fail their own
validator, and `check-npu` reported 18 of 18. The chain is D-0024:
`npu-translate` validates the program in memory rather than the bytes it writes,
which is right and catches a different class of defect; `npu-objdump` printed
its warning block above a listing whose every line still matched, because
swapping two fields that both round trip moves no address and no shape; and
`objdump.mlir`'s `DUMP-NOT: WARNING` sat below the listing, where a `CHECK-NOT`
covers only the tail. The net in front of the encoder's output was one badly
placed directive deep. Moved above the first positive match, the same fault
takes `check-npu` to 17 of 18 at `Encoding/objdump.mlir`.

The sanitizers job needed its own isolating fault for the same reason, and
finding one took two attempts. Reverting half of D-0021, the operand extent
comparison, left the job green: the corpus reaches the result range *message*
and not that comparison. The revert that isolates it is the message, which
changes only a number inside a diagnostic string no test asserts, so the gcc
build stays green and only UBSan sees it. Recording that the first attempt
proved nothing is the point of the exercise; a rehearsal that is adjusted until
it passes has measured nothing.

Measured, all four, under the exact CI invocations:

| Gate | Fault | Red | Restored |
|---|---|---|---|
| `NPUEncodingTests` | `Program::encode` swaps two `i32` fields | 7 tests, exit 1 | 76 passing |
| `NPUEncodingTests`, isolating | one wrong constant in `EncodingTest.cpp` | `FrozenConstants.TheFormatsNumbers`, exit 1, `check-npu` still 18 of 18 | 76 passing |
| ISA staleness | the committed manual perturbed, in a commit | exit 1 with the diff | exit 0 |
| ISA staleness | the description moved, not regenerated | exit 1 with the diff | exit 0 |
| `sanitizers` | D-0022 reverted | UBSan runtime error, exit 1 | 75 passing |
| `sanitizers`, isolating | D-0021's message reverted | UBSan runtime error, exit 1, gcc build still green | 75 passing |
| nightly fuzz | the decoder stops refusing trailing bytes | property violated in seconds, exit 77, crash written | 1964713 runs in 61 seconds, no artifacts |

### The staleness gate had a hole, and the rehearsal is what found it

Perturbing the committed manual left the gate green on the first attempt. The
script regenerates and then diffs, and `git diff` compares the working tree
against the **index**: regeneration had already overwritten the edit, so the
diff was against something that no longer disagreed. It compares against `HEAD`
now, which is what "the committed artifacts are stale" means, and in CI the two
forms agree because a checkout leaves the index equal to `HEAD`.

The same rehearsal is why the script refuses to run against an untracked
artifact. `git diff` says nothing at all about a file git is not tracking, so an
untracked manual would have passed this gate forever while being regenerated on
every run.

### `.gitignore` swallowed the seed corpus

`*.nbin` is right for the compiler's output and exactly wrong for eight input
files whose exact bytes are the test. `git add fuzz` reported nothing, committed
nothing, and a commit went in describing a corpus it did not contain. It was
caught by running `git ls-files fuzz/` afterwards rather than by trusting that
`git add` on a directory adds the directory, which is now a habit worth keeping.

### What was cut, and why

`fuzz/nbin_structured_fuzzer.cc`, the libprotobuf-mutator target of Section
17.3, is not here. It is the third item on Section 2's cut list, paired with
mutation testing, and Section 2 says cutting it keeps the libFuzzer target and
the seed corpus, which are the parts that find bugs nobody imagined. Both of
those are here and both found defects this phase. The reason it went rather than
something else: libprotobuf-mutator is not in the CI image or in this machine's
toolchain, so it would have meant vendoring a dependency and a protobuf mirror
of `Program` that has to be kept equal to `Program` by hand, which is a second
hand maintained copy of the thing this phase spent its first commit eliminating.

## 2026-08-20 Phase 6: four activations proven, and the net kept being deeper than predicted

Four gates switched on at P6 and each was broken once, shown red, and restored,
on a scratch branch since deleted. The rehearsed recipes from the handoff ran
as written; what the runs added was a measurement of how deep the net in front
of each gate actually is.

The frozen constant expectation flip was aimed at NPUEncodingTests and lit
three jobs at once: build-and-test at the encoding step, the sanitizers job
running the same suite under ASan, and coverage. Red at
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32361933634>.

The hand edited opcode number in the committed manual was caught by exactly one
step, the ISA staleness gate, everything else green:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32362196768>.
In CI the perturbation is committed by construction, so the finding from the
local rehearsal, that the gate diffs the committed artifact and an uncommitted
edit is overwritten before the diff, does not arise there.

Putting D-0021's overflowing addition back inside the ResultInRange diagnostic
produced the cleanest isolation of the phase: the sanitizers job red on the
UBSan corpus walk, and the gcc build, lit, and coverage all green, because no
test asserts the arithmetic inside a diagnostic string:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32362551365>.

Disabling the decoder's trailing bytes refusal was aimed at the nightly fuzz
job and hit four nets. Nightly went red at the long coverage guided run, with
the three still guarded jobs printing their off lines:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32362989210>.
The branch CI went red at NPUEncodingTests, sanitizers, and coverage besides:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32362989932>.
The prediction was that only the fuzzers assert the round trip property on
arbitrary inputs, and it was wrong in the good direction: the malformed corpus
carries trailing bytes cases that assert the same refusal on fixed inputs, so
the unit suite sees the fault before any fuzzer mutates its way to it. The
depth of a net is not knowable from the recipe that aims at one strand of it.

Restores green: CI
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32363276829>
and nightly
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/32363275922>.

The phase also cost one image republish: the sanitizers job's first run died at
CMake's compiler check because the image carried clang without Ubuntu's
separately packaged sanitizer runtimes, D-0025, fixed in the image per the
pinning rule rather than with a job time install.

## 2026-08-31 Phase 7: a phase resumed from an uncommitted tree, and four things its own tests could not see

**How the phase started.** The session that wrote the simulator did not survive
to commit it. What this one found on `phase/p7-simulator` was `7b9d18c`, zero
commits, and about five thousand lines of untracked work sitting beside it:
`include/NPU/Simulator`, `lib/Simulator`, `tools/npu-sim`, `unittests/Simulator`,
`refexec.py`, three pytest files and five one line edits to the CMake and lit
wiring. It built clean. Fifty one unit tests passed, `check-npu` reported 19 of
19, pytest reported 178 passed.

None of that is evidence, and saying why is the point of this entry. Tests
written by the session that wrote the code prove the two agree with each other.
They say nothing about whether either agrees with the specification, and a phase
accepted on the strength of its own green suite is a phase whose gate was never
run. So the first work was an audit against Sections 5.5, 9.3, 10.1, 10.2, 10.3,
17.3a and 19.0, clause by clause, against the tree rather than against a summary
of it. Three defects came out of that. The fourth came out of a rehearsal.

### The gate asked for an NDEBUG build and this project could not make one

Section 9.3 wants the bounds checked accessors to refuse gracefully in every
build mode, and the P7 gate wants the trap tests in an assertions build and an
NDEBUG build with all four runs shown. The obvious move is a second build
directory at `-DCMAKE_BUILD_TYPE=Release`. It was made, it built, and the four
tests passed.

They passed in an assertions build. `LLVMConfig.cmake` sets
`LLVM_ENABLE_ASSERTIONS` as a plain variable out of the LLVM tree this project is
configured against, which shadows the cache value the obvious override sets, and
`HandleLLVMOptions` then adds `_DEBUG`, `_GLIBCXX_ASSERTIONS` and an explicit
`-UNDEBUG` that lands **after** the `-DNDEBUG` a Release configuration supplies.
The last `-D` or `-U` on the line wins. Nothing about the result looks unusual:
the directory is named for what was wanted, the configuration says Release, the
tests are green.

It was caught by reading the compile line rather than the result, which is the
habit that caught P3's, P5's and both of P6's proofs that proved nothing. The fix
is `NPU_FORCE_NDEBUG`, off by default, and a compile time probe that now backs
the claim: a file whose first lines are `#ifndef NDEBUG` and `#error`, compiled
with the exact flags `compile_commands.json` records for
`lib/Simulator/Memory.cpp`. It exits 0 in `build-ndebug` and 1 in `build`.
D-0028.

Two attempts in between are in the defect log because each looked right. Putting
the switch after `include(HandleLLVMOptions)` sets a variable nothing reads
again. And rewriting `LLVM_DEFINITIONS` with `string(REPLACE)` does take the
macros out, and then hands `add_definitions` one argument full of spaces, which
CMake stops parsing at the first `=` and passes to the compiler as a definition
of `_GLIBCXX_USE_CXX11_ABI` whose value is the rest of the line. Twelve
redefinition warnings, out of a build that otherwise did exactly what was wanted.

### The simulator aborted, on the one path built to prove that it would not

`Simulator::runUnvalidated` exists for a single reason, stated in its own
comment: a program that has passed `validate()` cannot reach the trap path, so a
test that could only submit validated programs would be asserting that the last
line of defence exists rather than that it works. It is the entry point the
contract is proven through.

Handed an instruction with no operands, it reached `operands.front()` on an empty
vector and the process aborted inside libstdc++. An abort is precisely what
Section 9.3 forbids on the trap path, in the words "graceful refusal is the
contract in a release build and in an assertions build alike", and in a build
without `_GLIBCXX_ASSERTIONS` the same call is silent undefined behaviour rather
than a loud one. D-0026. The fix reads `minOperands` out of the table already
generated from `NPUISADescription.td`, so there is no second arity rule to keep
in agreement with the first.

Why it was there is worth stating without excusing it. Kernels index their
operands positionally and on the validated path they may: `validate()` refuses
short arity and names the `arity` check, and re-testing that per element would be
paying twice in the inner loop. The gap is exactly the width of the entry point
that skips the first check, and that entry point was added in the same file that
then failed to guard it.

### A docstring described a check that did not exist

`cost_model.py` said its charges were "checked against the simulator's own output
on a real program". They were not. The test parsed the constants out of
`CostModel.h` and compared them name by name, which is real and mechanical, and
then checked the Python formulas against literals written beside them, which is a
different claim. A mirror reproducing every constant and then charging with them
differently would have passed every assertion in the file, and the numbers the
later phases plot are the answers rather than the constants.

The docstring is the defect rather than a symptom of one, because the next person
reads the claim and stops looking. D-0027. The check exists now: `npu-sim` runs
an exported case and the Python mirror reconstructs the statistics it prints. The
case is `matmul_narrow_bias`, and narrow is the whole point. 5 by 19 by 3 folds
into two tiles and neither fills the array; against a tile that does, the
utilization and preload terms are both 1 and a mirror missing them would still
pass.

### The rehearsal found the fourth, by disagreeing with its own prediction

The product side activation fault was `POOL_MAX` starting its accumulator at zero
rather than negative infinity. The prediction, written down before the run: one
hand computed test red, `Pooling.AllPaddingWindow`, because every other pooling
case uses positive inputs and the maximum of a positive window is unchanged by a
zero floor; `check-npu` untouched; the differential red on the two max pooling
cases, whose inputs are random over `[-1, 1)`.

All of that happened. But the differential reported **54 of 54** elements
mismatched on `max_pool2d`, and with windows of four over `[-1, 1)` about one
window in sixteen should have an all negative maximum. Three or four was the
number. Fifty four was not a stronger result, it was a different one.

The generator shifted its state right by 33 bits and not 32. That leaves thirty
one significant bits, which divide into `[0, 1)` and subtract into `[-1, 0)`.
Every input the differential suite had ever exported was negative. The `relu`
case was comparing a buffer of zeros against a buffer of zeros. The two pooling
cases had never seen a positive maximum. And the determinism test, which carries
a copy of the same generator, was convolving negative inputs against negative
weights, so every product in the reduction it exists to hold still carried the
same sign, which is the easiest possible case for a summation order to survive.
D-0029.

**Nothing about the output looked wrong**, and that is the part to carry
forward. The values were random, deterministic, reproducible from a seed, and
inside the stated interval at one end. Twenty four cases agreed. A reader opening
one of the `.bin` files would have seen plausible floats. The only signal was a
number in a rehearsal that did not match a prediction, which is an argument for
writing the prediction down first rather than reading the result and agreeing
with it afterwards.

Three guards went in rather than one, because a comment is not a mechanism: an
assertion on the generator's range, an assertion on the bytes that actually
reached the files, and an assertion that the `relu` case's reference output is
not entirely zero. The second survives a rewrite of the C++ that keeps the
comment and loses the property, which is the failure the first cannot see. The
per operand form of the second is conditioned on size, and that is not
decoration: the three element bias of `matmul_narrow_bias` is all positive in
this export, which happens to a fair three element sample one time in four, and a
rule that called that a defect is a rule somebody eventually deletes.

### What the gate looked like once it was met

Fifty five unit tests where fifty one arrived. The four additions are all things
the specification asked for and the tree did not have: `POOL_AVG` at batch 2 and
both elementwise opcodes at both batch sizes, because Section 10.1's list says
"both pooling kernels" and "the elementwise operations" and a list asking for two
things is not satisfied by covering each of them once between them; a `DEQUANT`
refusal test, because the same section's first sentence asks for a test per
opcode and `DEQUANT` had none; and the two arity traps from D-0026. Beside them
`docs/adr/0007-dataflow.md`, which `CostModel.h` had been citing by path since
before it existed.

Both activation rehearsals matched their predictions exactly on the second run:
the product fault red at one unit test and at the differential with `check-npu`
untouched, and the test side fault red at one unit test and nowhere else.
`check-npu` seeing neither is correct rather than a hole. `npu-sim.mlir` exists
to assert the tool's contract with the format, and asserting numerics there would
duplicate the unit suite in a worse language.

One prediction from P6's handoff did not come true, and it is recorded rather
than dropped: P7 was expected to be the first phase holding `nbin` and
`mlir::npu` in one translation unit. It is not. Nothing in the simulator includes
an MLIR header at all, which is what keeps `npu-sim` a tool that reads a file and
runs it rather than one that links a compiler, and what keeps `NPUSimulatorTests`
a binary that links in seconds. The namespace split stays. The phase that will
actually test it is `npu-compile` at P8.

## 2026-08-31 Phase 7: the activation proof on CI, and the branch that CI could not see

The two rehearsed faults ran against CI on a scratch branch and both matched
their local predictions. The branch's own first run, the step's first time on,
everything green:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33362572992>.

The product fault, the pooling accumulator starting at zero, went red in three
places: the build and test job at the `NPUSimulatorTests` step, the sanitizers
job at its GoogleTest step, and coverage besides, which is the same three net
pattern P6 recorded:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33363102927>.
CI showed less of this fault's net than the local rehearsal did, and the reason
is mechanical rather than interesting: a job stops at its first red step, and
`NPUSimulatorTests` precedes pytest, so the differential's two extra catches,
the ones the hand computed tests structurally cannot reach, are in the local
record only. A red step hides the depth of the net behind it.

The test side fault, the frozen constants expectation moved from 16 to 17, went
red at exactly the same three steps and nowhere else, which is what isolation
means once CI is the frame: every step that executes the binary, and nothing
that does not. lit and pytest saw nothing:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33363280962>.

The restore, byte identical to the phase branch tip, returned green:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33363608121>.

One process finding, recorded so the next phase does not repeat the dead push.
The first attempt ran nothing at all: the rehearsal branch was named
`scratch/p7-activation`, and `ci.yml` triggers on `phase/**` and `main` only, so
the push produced no run and the absence of a run is what had to be noticed. A
rehearsal branch must be named under `phase/`; this one was renamed to
`phase/p7-activation-rehearsal` and deleted after the restore run. A workflow
that triggers on everything would remove the trap, but widening a trigger to
serve a rehearsal that happens once per phase is the tail wagging the dog, and
the rule is cheaper than the change.

## 2026-08-31 Phase 8: the walking skeleton walked on the first try, and everything interesting was somewhere else

**The end to end pipeline worked the first time it was run.** ONNX in, a
simulated answer out, matching onnxruntime to 2.98e-8 on LeNet, at the first
attempt, with no debugging at all. That is the least interesting sentence in
this entry and it is here because it is true: P4 through P7 each landed a stage
with its own tests, and the stages fitted. What follows is everything that was
not the pipeline.

### The models are twenty five instructions, not thousands

P7's handoff left the quadratic executor on this phase's desk: `readyAt` is
linear in the writes so far, so the executor is quadratic in the instruction
count, and "P8's models are thousands of instructions". They are not. The
largest is LeNet at **25**, and the smallest is the dilated stack at 11.

The reason is structural rather than lucky, and it is worth writing down because
it decides when the concern comes back. This machine's instructions operate on
whole tensors: one `npu.conv2d` is one `CONV2D`, and a whole 400 by 120 matrix
multiply is one `MATMUL`. A model is as long as its operator count plus its DMA,
and Section 15's models have between eight and fourteen operators. Nothing in
the pipeline multiplies that.

Measured anyway, on a synthetic chain of relus, because a decision made without
a number is a decision made twice:

| instructions | wall clock | per instruction |
|---|---|---|
| 28 | 3 ms | 108 us |
| 103 | 2 ms | 19 us |
| 503 | 4 ms | 8.7 us |
| 1003 | 8 ms | 7.8 us |
| 2003 | 16 ms | 8.0 us |
| 4003 | 37 ms | 9.1 us |

Flat from 500 to 2000 and up by 14 percent at 4000, which is where the quadratic
term starts to be visible over the per instruction kernel cost. At the sizes
this compiler actually emits it is not measurable at all. **No interval
structure, and the reason is a number rather than a shrug.** The phase that will
feel it is P13: tiling fully unrolls its loops before lowering, per Section 5.2,
so P13 is the first phase whose programs are long by construction.

### Section 15's tight budget rule does not survive contact with these models

Section 15 says to measure each model's peak from the allocated
`npuisa.scratchpad_bytes` at the default budget and set the tight budget as a
fixed fraction of it, rounded to a multiple of 4096. At a fraction of 0.75 all
seven models are **refused**, and the refusal is not fragmentation:

```
lenet, budget 143360: the scratchpad budget of 143360 bytes is too small: this
buffer of 192000 bytes could not be placed below offset 143360 in @main, and no
buffer live across the pressure peak can be spilled
```

The peak of these models is set by one instruction's own operand set. LeNet's
largest fully connected layer holds a 192000 byte weight matrix that has to be
resident while the `MATMUL` reading it runs, and spilling does not help, because
a spilled buffer is reloaded before each use and the reload is resident at the
same moment the original would have been. Section 13 already names the remedy
and it is tiling, at P13.

Swept in 64 byte steps, the smallest allocatable budget is the peak itself on
five of the seven models and 0.76 and 0.90 of it on the two whose pressure comes
from several concurrently live buffers. Those two spill and the other five
cannot be made to. The rounding quantum made it worse rather than better:
`inception_block` spills three buffers at 6144 bytes and spills nothing at 8192,
so applying the specification's own 4096 byte rounding would have taken the one
model with the most interesting tight budget cell and turned it into a second
copy of its default budget cell.

Both deviations are in `docs/adr/0008-per-model-tight-scratchpad-budgets.md`
with the measurement that forced them. The fraction is recorded as inoperative
rather than as 0.75, because a floor that overrides a fraction on all seven
models makes the fraction a number that does nothing.

### Section 17.4 predicted the wrong cell for its own vacuous bound

The specification says the `zeros` input class produces an exactly zero
reference, so the relative bound is vacuous there and only the absolute one
should be asserted. It does not. Every model in this suite has biases, so a zero
input produces a nonzero answer and the relative bound bites normally.

The class that does produce an all zero reference is `large_neg` on
`resnet_block`, where a closing relu takes everything to its dead side. There
the assertion is stronger than any tolerance: the simulated answer must be
**exactly** zero as well. The handling is general rather than a special case for
that cell, so a later model that acquires the same shape is covered.

### The tolerances, and the v1 lesson they were set with

Measured over the whole matrix: worst absolute 4.77e-06, worst relative
8.08e-07 against onnxruntime and 4.17e-07 against the reference interpreter.
The bounds are 5e-05 and 5e-06.

The absolute number is scale dependent and the U4 entry above is why that is
stated rather than assumed. The worst case is `dilated_stack` at `large_neg`,
whose answers are of order 14.5, where a float32 ulp is 9.5e-07. So 4.77e-06 is
about **five ulps** and the bound is about fifty two, which is the same
arithmetic quality the `normal` cells show at their own scale. The constant
classes are at magnitude 10 rather than the 1e3 v1 used, which is what keeps one
absolute bound usable across every class instead of unsatisfiable on two of
them.

### Four oracles, one relation that cannot be written

Section 17.3a lists five metamorphic relations. The fifth, pad then slice back,
needs an ONNX `Pad`, which this importer refuses by name for a documented
reason, and an ONNX `Slice`, which has no converter at all. Writing a converter
for two operators so that a test could use them would be growing the operator
set to satisfy a test, which is what law 2 exists to prevent. It is recorded in
`metamorphic.NOT_IMPLEMENTED` with that reason, and a test asserts the reason is
still true, so if either operator ever gains a converter the relation gets
written rather than staying forgotten.

The four that exist agree **exactly**, not to a tolerance. None of them changes
the order any output element's terms are summed in: an identity is erased at
import, a transpose and its inverse move elements without arithmetic, splitting
a convolution over output channels leaves each output element's own reduction
untouched, and permuting independent nodes changes nothing about what is
computed. A tolerance there would have been a place for a real disagreement to
hide.

`node_order_permutation` reaches exactly one model, and that is the relation
rather than a limitation: a straight line graph has one topological order.
`inception_block` is the model that exists to have parallel branches, so it is
the one the relation acts on, and the test names it, so a suite change that
flattened it goes red instead of leaving the relation with nowhere to apply.

### The dead subgraph, and a gate clause about a level that does not exist

The gate asks that a dead subgraph change neither the outputs nor the **-O2**
instruction count. `-O2` arrives at P9. Worse, at `-O0` the second half is not
merely unmeasurable, it is false by construction: Section 12 puts every pass
that removes anything at `-O1` and above, so a dead subgraph at `-O0` must
change the count.

The resolution is written down rather than chosen quietly. The outputs half is
asserted now, bit identical, on every model and every input class. The count
half is asserted at every level whose pipeline eliminates dead code, and which
levels those are is read out of the compiler rather than from a list of pass
names: `PassEntry` gained an `eliminatesDeadCode` property under the same rule
as `ablatable`, a missing one is a build error, and the level set is empty at P8
and fills itself at P9. Beside it sits the P8 form of the same check, which is
just as falsifiable in the other direction: the count grows by exactly the three
instructions the injection brought, and by no more. A count that grew by four
would mean the injection cost something it did not declare; one that grew by two
would mean a pass nobody registered removed something.

### Three defects, and the test suite found none of them

**D-0030** is a test that spawned a second interpreter and let it inherit
`PYTHONPATH`. `pythonpath` in `pyproject.toml` puts the package root on pytest's
own `sys.path` and exports nothing, so the child found `npu_frontend` only
because the developer wrapper used all through this phase exports it. Green on
every run anybody had done. It would have gone red in exactly one CI job, with a
message naming a missing module rather than a missing variable. It was found by
`scripts/coverage.sh`, which is the same command with one variable fewer.

**D-0031** is larger and is not this project's code. Running the end to end
pipeline against the `build-ndebug` binaries aborted with a double free inside
`npu-opt`. `echo 'module {}' | build-ndebug/bin/npu-opt -` aborts too, and that
input reaches no operation of this dialect, no pass and no tool code at all.
`NPU_FORCE_NDEBUG` turns `_GLIBCXX_ASSERTIONS` off in this project's translation
units, which is exactly what it exists to do, while the LLVM they link is an
assertions build whose archives have it on. Mixing libstdc++ hardening across a
link changes the definition of the standard containers between translation
units.

`build-fuzz` has the mirror. AddressSanitizer's container annotations are on in
this project's translation units and off in the LLVM archives, so an `npu-opt`
built there reports `use-after-poison` inside `mlir::BuiltinDialect::initialize`
before `main` has done anything of its own. The stack is thirteen frames of MLIR
and none of this project's.

Neither is new breakage. `build-ndebug` was created at P7 to prove Section 9.3's
claim about the simulator's bounds checked accessors, and the simulator links no
MLIR at all, so nothing had ever built an MLIR linking target in it. P8 is the
first phase whose end to end run wants `npu-opt`. The CI sanitizers job builds
three targets by name and none of them links MLIR, which is why CI has not seen
it either. The real fix is a second LLVM tree built without assertions, an hour
of build time and a decision with a cost, so it is documented loudly and left to
be taken deliberately.

**And a third, D-0032, which arrived after this entry was written**, on the
first CI run of the coverage job's new Python arm. It belongs here rather than
in a later entry because it is the same sentence as the other two, said a third
way: a result that depended on what else was lying around.

`scripts/coverage.sh` builds into `build-coverage/` and never told the Python
suite so. On a developer machine the suite found its binaries in `build/`,
sitting beside it. In the job there is no `build/`, so `npu-opt` was not found
and the run died at collection with exit 2. The fix is that the script exports
`NPU_BUILD_DIR` set to the directory it actually built.

**The interesting half was underneath.** Three places knew how to find a binary:
`npu_frontend.find_tool`, and a hand written `build_directory()` in each of two
test modules. Only the first said anything; the other two **skipped**. Measured
by letting collection survive and changing nothing else: `484 passed, 12
skipped`, five of those skips being tests that should have run, one of them
`test_every_case_agrees`, which is P7's gate item that the reference interpreter
and the simulator agree on every operation. A green run, with a coverage number
attached, describing a suite that had not run its differential oracle. Section
17.7 says coverage is only counted from a run where every test passed; every
test did pass, and five of them passed by not running.

The rule is one now, in `test/Python/tools.py`, and the policy with it: a
missing binary is a **skip** when nobody named a build directory, which is a
developer running the pure Python tests, and a **failure** when somebody did,
because naming one is asserting the build is there.
`test/Python/test_tool_discovery.py` scans for a second copy so the next one is
a red test rather than a thing somebody notices in a year.

**What it says about rehearsals.** This phase rehearsed the coverage arm before
switching it on and the rehearsal matched its prediction exactly. The prediction
was about the threshold arithmetic and it was right about that. It was never a
test of the arm's environment, and the environment is what broke. **A local
rehearsal proves a step's logic and cannot prove its surroundings**, because the
surroundings are the thing that differs, and the first run of a new CI step is
the first time anybody learns what they are. That is an argument for switching
steps on one at a time, which is what the activation table already asks for, and
it is the strongest thing this phase learned about its own method.

After the fix, under the job's conditions in a worktree with no `build/`:
`495 passed, 7 skipped`, C++ 86.1, Python 90.61, exit 0. The Python coverage
headroom widened from 0.27 points to 0.61, because the tests that had been
skipping now run.

### The OpenMP split, which P7 left open, is the compiler and not the image

P7 recorded that the build and test job's configure prints `OpenMP: not found`
while the coverage job in the same image finds OpenMP 4.5, and left the
mechanism unestablished. It is the compiler. `build-and-test` and `sanitizers`
configure with `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`; the
coverage job passes no compiler and gets gcc. `find_package(OpenMP)` under gcc
finds `libgomp`, which `g++` brings; under clang it needs `libomp` and `omp.h`,
which `libomp-dev` brings and which the image does not install.

Reproduced locally rather than reasoned about. This machine has `libgomp1` and
no clang `libomp`, `clang -fopenmp` fails at `'omp.h' file not found`, and
configuring this project with clang prints the CI line verbatim:

```
-- Could NOT find OpenMP_CXX (missing: OpenMP_CXX_FLAGS OpenMP_CXX_LIB_NAMES)
-- OpenMP: not found. The convolution kernel runs single threaded.
```

The consequence is smaller than it looks. Section 10.3's determinism assertion,
that one thread and the maximum produce bitwise equal buffers, runs at full
strength wherever OpenMP is found, which is the coverage job and every
developer machine. The fix is one package in `docker/Dockerfile.llvm` and an
image republish, which costs an hour and is the orchestrator's call.

### A rehearsal that disagreed with its prediction, again

The activation rehearsal for the reachability step edited
`docs/ISA_OPCODES.json` by hand, flipping `needs_kernel` to false on
`POOL_MAX`. The prediction was two catches: the reachability step red naming
`npu.max_pool2d missing: simulation`, and the ISA staleness step red because a
committed generated artifact no longer matched its description.

The first happened. The second did not: the staleness step ran green.

The mechanism is that `check-isa-staleness.sh` **regenerates** the artifacts
before it diffs them, so a hand edit in the working tree is overwritten by the
regeneration and the diff finds nothing. That is correct behaviour rather than a
hole, and the distinction is worth stating: an edit somebody **commits** is
still caught, because then the regeneration overwrites the working tree and the
diff against `HEAD` shows the difference. Only an uncommitted edit is silently
repaired, and silently repairing a generated file is what a generator is for.

It also means the two steps interact through the filesystem: running staleness
before reachability would have repaired the fault before reachability could see
it. The rehearsal ran them in the other order by luck rather than by design.

### The name `--stats-json` was already taken

`npu-sim` writes its statistics as JSON now, so that nothing parses the human
readable form for a number that Section 10.2 makes the only instruction count in
this project. The flag wanted to be `--stats-json` and cannot be: LLVM's Support
library registers that name for the `llvm::Statistic` counters, and every tool
linking Support inherits it. The collision aborts inside
`ParseCommandLineOptions` at the first run, which is loud rather than silent.
The flag is `--json-stats` and the reason is beside the name rather than in a
commit message nobody reads twice.

### What the suite runtime turned out to be

Section 17.4 says to mark the slow cells so a fast subset runs by default, and
to reach for `pytest -n auto` if the full matrix exceeds ten minutes. The full
`-O0` matrix is one hundred and forty cells and takes **twelve seconds**,
including the exports. There is nothing to carve out, so no cell is marked
`slow`: marking a cell that costs a tenth of a second as slow would be a label
rather than a measurement. The marker and the CI step that runs it stay in
place, and they start doing work at P9 and P10, when three levels and two
budgets multiply this matrix by six and the ablation cells arrive beside it.

The whole verification matrix, including two extra build directories, the
coverage measurement and the regression baseline, is under ten minutes. The
90 minute budget of Section 2 is a P10 figure and this phase says nothing about
it.

## 2026-08-31 Phase 8: the proof of failure gate run against CI, and what the first run of the coverage arm caught

The branch's first run went red before any fault was aimed at it, and that red
is the best result of the closing sequence. The coverage job's new Python arm
died at collection: `npu-opt was not found`. The job configures only
`build-coverage/`, and discovery had been finding `build/` beside it on every
developer run, which is D-0030's failure class landing a second time, D-0032.
The audit of the fix found the larger fault: two hand written copies of the
discovery in the differential tests were skipping instead of failing, so five
tests, `test_every_case_agrees` among them, had been silently absent from every
coverage number recorded so far. The fix put discovery in one place with one
policy, a missing binary is a skip when nobody named a build directory and a
failure when somebody did, and a test now hunts for a third copy. The red run:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33367169622>.
The fix, green in every job, Python coverage 90.61 on the CI host against 90.60
here:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33428771811>.

Then Section 19.1's four fault classes. The first pass at them was wrong and is
recorded as the finding it is: all four ran as pushes to one rehearsal branch,
went red at the right steps, and proved the wrong trigger. Section 19.1 says
each fault is its own pull request **so the `pull_request` trigger fires**,
because that trigger is the one that guards a merge, and a push triggered red
says nothing about it. The push runs stand as evidence the steps catch the
faults (33429399189, 33429985494, 33430305159, 33431674770, each red at the
same steps as below); the gate's record is the four pull requests, numbers 9
through 12, one fault each, opened as drafts and closed unmerged with their
branches deleted.

An em dash appended to `docs/BREAKING_CHANGES.md` went red at the lint job's
dash lint step and nowhere else:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33433615421>.
Committing that fault locally required `--no-verify`, because the pre-commit
hook refuses exactly this edit, and that is the point of the class rather than a
corner cut: the gate models the commit that never ran the hooks, and the
repository has already had one, the web edit that P7 cut as `1939b58`.

A lit expectation changed from `npuisa.dma_store` to `npuisa.dma_never` went
red at check-npu, and at coverage besides, which runs the same lit suite under
instrumentation:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33433628400>.

A frozen constant expectation moved from 256 to 257 went red at the
`NPUSimulatorTests` step, the sanitizers job's GoogleTest step, and coverage,
the same three step net P7 measured:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33433632114>.

A tight budget expectation moved by one byte went red at the pytest step and at
the coverage job's Python arm:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33433634366>.

The reachability activation took a different fault in CI than in the local
rehearsal, and the reason is a finding. The local product side fault perturbs
`docs/ISA_OPCODES.json`, which the staleness gate regenerates before diffing,
so an uncommitted edit is silently repaired; a committed one, which is what a
rehearsal branch pushes, is caught by the staleness step, which runs before the
reachability step and would have stopped the job at the wrong net. The model
side fault has no generated artifact in it: the `npu.yield` exemption row
deleted from `docs/EXEMPTIONS.md` went red at exactly the
`check-reachability full` step, with the lint job's `--skip-models` variant
green beside it, which is the isolation stated in CI's terms:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33432288385>.

The rehearsal branch's restore, byte identical to the phase branch tip,
returned green:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33432842831>.
The `pull_request` trigger's own green is shown by the phase's merge pull
request in the ordinary course of merging.

## 2026-09-01 Phase 9: the passes were the easy half, and every interesting thing was one level down

**Where the time went.** Writing four passes and wiring eight into two levels
took an afternoon and produced no surprises: each pass fired where its lit test
said it would and declined where its negative case said it would, first try.
Then the levels ran on real models and three defects fell out in ninety minutes,
none of which any pass's own test could have found, because all three are
properties of a **composition** rather than of a pass.

That is the entry's whole point, so it goes first. A pass is testable in
isolation and this phase tested every one of them that way. A pipeline is not
the sum of its passes, and the only way to learn what it does is to run it and
read the output.

**D-0034, found by reading `-O2`'s output while writing CHECK lines.** Not by a
test. `-cse` merges two identical `tensor.empty` operations, which is correct:
they are identical operations with no operands, `npu` operations are `Pure` and
take their destination by value, and a destination has no contents, so two
operations sharing one are two pure functions of the same meaningless input.
`-npu-lower-to-npuisa` turns one `tensor.empty` into one `memref.alloc`, which
had been correct for four phases because the importer emits one per compute
operation and nothing had ever merged them. Put together they made two
instructions write one buffer, and when the second read that buffer through a
three by three window the program was simply wrong.

Every test still passed. The shape that reaches it in the model suite is a relu
reading its own output, which is elementwise and gives the right answer, so the
suite would have shipped it. The convolution chain that shows it was written by
hand while looking at something else.

**D-0035, found by measuring `-O1` against `-O0` before recording the
baseline.** LeNet went from 17766.25 cycles to 24392.75, a 37 percent regression
from an optimization level, with the same twenty five instructions, the same
16441 cycles of transfer and the same 7955.75 of compute. Only the overlap
moved: 0.8334 to 0.0005.

The cause is one line of MLIR's canonicalizer doing exactly what it should.
Constant hoisting moves every `ConstantLike` operation to the top of the block,
which is right for an operation whose cost is zero. In this compiler an
`npu.constant` becomes an `npuisa.const` and a `dma_load` at the position it
sits in, so its position is when its bytes are fetched, and Section 10.1's two
port model charges exactly that. Hoisting put all eleven of LeNet's transfers
above all of its compute, in an order that happened to put the last layer's
weights first, so the first convolution waited for the whole transfer budget.

The second half arrived an hour later from the same measurement. `-npu-fuse-ops`
takes every value its region reads as an operand, destinations included, so a
fused chain's destinations sit above the region and the flattening leaves them
there. Liveness runs from the allocation, so LeNet's `-O2` sweep line peak went
from 194624 bytes to 195040 and **the tight budget cell stopped compiling**, at
a budget `docs/adr/0008` froze at P8. An optimization level that could not
compile a program `-O0` compiled.

**Both halves are the same mistake and the fix is one rule.** A pass moved an
operation whose position was free at the level it was reasoning about and
expensive one level down. Neither pass is wrong; what was missing is that the
layer which turns a position into a cost had no opinion about position. It has
one now: in the pre conversion stage, a constant sinks back above its first
reader and a destination down to the operation that writes it, both past
computation and nothing else. Both are no operations at `-O0`, where the
importer's placement is already this one, and the `-O0` half of the baseline is
unchanged bit for bit, which was checked by reading the P8 file out of git and
diffing it field by field rather than by argument.

**The alternative was to re-measure the tight budgets and it would have been
wrong.** It was available, it would have taken twenty minutes, and it would have
moved every tight budget cell in the project's history to accommodate a
placement artefact. Ground rule 7 would have been satisfied by declaring it
first, which is exactly why declaring a movement is not the same as being
allowed to cause one.

**D-0033, found by looking for a positive test.** Section 12's rule is that
every pass has a positive lit test and at least one negative one. `-sccp` is an
upstream pass and I expected the positive case to be the easy half; instead
`npu-opt --sccp` returned every module I gave it byte identical, including one
built specifically to have a constant to propagate through a private function's
only call site. The dialect implemented no `materializeConstant`. MLIR's
constant propagation is a lattice plus a materialiser, the lattice worked, and
the solver asked the dialect for an operation to hold the answer, got null, and
left the value alone. No diagnostic, exit code zero.

The hook has been missing since P1 and would have stayed missing. Nothing ran
`-sccp` until this phase, and a gate that asked only for the negative case would
have been met by a pass that never fires. That is the sharpest argument for the
positive half of Section 12's rule I have run into, and it is worth recording
because the negative half is the one that feels rigorous.

**The ordering of the levels was a measurement too.** Section 5.1 lists the
batch norm fold before the bias fusion. Written that way, `test/Pipeline/
opt-levels.mlir` went red on a function with a convolution, a separate bias add
and a batch norm: the fold matches on a convolution as the batch norm's
producer, and until the bias has moved the producer is the add, so the fold
declined, and then `-npu-fuse-ops` declined too because the activation's
producer was a batch norm rather than a convolution. One ordering choice turning
three passes off. Swapping them fixed it, and Section 12's own note asks for the
fold "before fusion, so the convolution still has no fused **activation**",
which `-npu-fuse-ops` still is.

**The metamorphic tolerance question came out with a different mechanism than
P8 predicted.** P8 said fusion changes accumulation order, so the four relations
would stop being exactly equal and P9 owed the number. Measured over 84 cells,
29 of which apply: at `-O0` and `-O1` every cell is still exactly zero, and at
`-O2` exactly one cell moves, by 2.98e-08.

Fusion in general is not the reason, and this took a few minutes to see. A
relation compiles the original and the variant **at the same level**, so a
reassociating pass runs on both sides and cancels. What does not cancel is a
rewrite that changes which passes can **match**: `convolution_split` replaces
one convolution with two over channel groups and a concatenation, the batch
norm's producer becomes an `npu.concat`, and `-npu-fold-batchnorm` folds the
original and declines on the variant. The 2.98e-08 is the fold's own movement
showing up on one side of a comparison between two programs that still compute
the same function.

So the tolerance is real and it is narrow, and which levels it applies at is
read out of the compiler rather than written down as a list of level numbers.
`-O0` and `-O1` keep byte equality, and a level that stopped folding would get
it back with no edit.

**The declare then re-record procedure has a wrinkle nobody had met yet.** The
baseline records the pass and fail count of every suite, and this phase's own
schema commit makes five assertions about the committed baseline fail until the
re-record lands. So the first `regression-baseline.sh` run recorded a red pytest
suite and warned about it in its own words: "a baseline recorded from a red tree
records what is broken as if it were correct". The fix is to record twice, the
second run reading the file the first wrote. P13 and P14 carry the same step and
will meet the same wrinkle; it is in `docs/PHASE_STATE.md` for them.

**Three assertions were left to move and two of them moved.** The third,
`test_import_and_npu_are_the_same_text_at_minus_o_zero`, was expected to go red
because the driver's `npu` stage now runs `npu-opt` at every level rather than
returning the importer's text. It did not: the importer already prints
locations, so its output round trips through `npu-opt` byte for byte. That is a
stronger property than the test was written to assert, and I kept the assertion
and rewrote the docstring rather than weakening it to something about operation
lists. A prediction that turns out unnecessary is a finding, and the reason it
was unnecessary is worth more than the prediction was.

**What this phase did not find is worth as much as what it did.** Two of the
eight ablatable passes will produce ablation rows of exactly zero at P10.
`-npu-fuse-bias` fires on no model of the suite, because every convolution in it
carries its bias inline as a third `Conv` input, which is what both
`torch.onnx.export` and this project's ONNX built models emit; the gate's clause
is that it fires on a real imported model and it does, on one built for it. And
`-sccp` cannot fire on a single function program at all, whatever the dialect
can materialise.

Neither is a defect and both would read as one in a results table, so both are
in `docs/PHASE_STATE.md`'s open questions with the fix and its cost:
`dilated_stack`'s `conv1` is already biasless and followed by a `Relu`, so one
`Add` node would give the bias fusion a target in the suite, at the price of a
`GENERATOR_VERSION` bump, every `dilated_stack` cell, and possibly a tight budget
`docs/adr/0008` froze. That is a decision for the phase that owns the
measurement, which is P10, and not one to take quietly inside the phase that
wrote the pass.

## 2026-09-01 Interphase P9b: four decisions, and three of the four rehearsals disagreed with me

**What this branch is.** Four items the P9 handoff carried as open questions,
taken between P9 and P10 rather than folded into either: a package in the CI
image, an NDEBUG CI build, the model suite gap that made `-npu-fuse-bias`
unfireable, and whether `regression-baseline --check` can be a CI step. None of
them is a feature and none of them has a gate. What they have in common is that
each had reached the point where leaving it open cost more than deciding it.

**The entry's finding, and it goes first because it is the only general one.**
Three of the six rehearsals on this branch came out differently from the
prediction written before them, and in all three cases the disagreement was worth
more than the confirmation would have been. One deleted a deliverable, one
narrowed a claim, and one turned into a defect. P8 recorded that a local
rehearsal proves a step's logic and cannot prove its surroundings. This branch
adds the other half: **a rehearsal whose prediction holds tells you what you
already believed, and the value of the practice is concentrated entirely in the
runs that do not.** Writing the prediction down first is what makes that value
collectable, because a prediction reconstructed afterwards is never wrong.

### The cache key I did not commit

The image change is one package, `libomp-18-dev`, so that the two CI jobs which
configure with clang stop making a weaker determinism claim than the one that
gets gcc. That part was straightforward and the rehearsal against the pinned base
digest confirmed it: before, `clang -fopenmp` fails at `'omp.h' file not found`
and cmake prints the CI line verbatim; after, `Found OpenMP: TRUE (found version
"5.1")`.

The part that was not straightforward was what the workflow needed beside it. I
predicted that `build-and-test`'s restored build cache would keep reporting
`OpenMP: not found` after the republish, because `find_package` writes
`OpenMP_CXX_FLAGS:STRING=NOTFOUND` into `CMakeCache.txt`, the cache key is keyed
on the LLVM tag, and the tag does not move on a republish. The planned
deliverable included an image revision component in that key.

Measured in a container rather than reasoned about: configure with no `libomp`,
install it, re-run cmake on the **same** build directory. The answer is
`OpenMP: found 5.1`. `FindOpenMP` re-runs its `try_compile` when the cached flag
variable is falsy, so a `NOTFOUND` does not stick the way a `find_library` result
does.

So the deliverable was deleted rather than committed. A cache key bumped for a
mechanism that does not exist would have invalidated every build cache in the
project to fix nothing, and it would have been invisible: the runs after it would
have been slower and green, and nobody would ever have gone looking for the
reason. **The failure mode of an unnecessary fix is that it works.**

### CI had been naming a build mode it did not have

The NDEBUG item was supposed to be a decision about a second LLVM tree. It became
that plus a defect, D-0036, and the defect is the more interesting half.

`ci.yml` said, in two places since P7, that the sanitizers job was the NDEBUG half
of Section 9.3's "every build mode" clause, "which configures RelWithDebInfo and
therefore compiles with `-DNDEBUG`". The therefore does not hold here. D-0028,
found and fixed **in that same phase**, is exactly the reason: against an
assertions LLVM, `HandleLLVMOptions` appends `-UNDEBUG` after whatever the build
type supplied, and the last `-D` or `-U` on the line wins. Measured:

```
-DNDEBUG -D_DEBUG -D_GLIBCXX_ASSERTIONS -UNDEBUG
```

So three CI jobs ran the trap tests, all three with assertions on, and the file
that decides what CI does asserted otherwise in prose. An accessor that had
quietly become assert-only would have been green in every one of them.

**Why it survived a phase is the part to remember.** The comment was written by
somebody who had just fixed D-0028, and the reasoning in it is correct for a
project whose LLVM has no assertions. Correct general knowledge applied to a
specific configuration is not a thing review catches, because it reads as
knowledge. What catches it is a mechanism, and the new `ndebug` job is one: it
greps its own configure log for the line beginning `NDEBUG:`, so the claim is now
made by a build that either has assertions compiled out or fails.

The second LLVM tree D-0031 named is declined, in ADR 0009, on the grounds that
Section 9.3's contract lives entirely in the two binaries that link no MLIR and
those are exactly the two this directory builds soundly. D-0031 stays open as the
limit it is.

### One test caught the fault, and I had predicted three

The product side activation fault for the new job compiles the range trap's
diagnostic out behind `#ifdef NDEBUG` in `readBytes`, leaving the check and the
null return in place so every caller still behaves. It is the shape a release
build acquires when somebody decides a diagnostic is a debug convenience, and no
assertions build can see it.

Prediction: the assertions build green, the NDEBUG build red at three graceful
trap tests. Result: the assertions build green, the NDEBUG build red at
**one**, `Trap.AnOutOfRangeOperandAddressTrapsGracefully`.

The arithmetic is the finding. The fault is in `readBytes` alone; the two result
address tests go through `writeBytes`. So exactly the one test whose fault this
was caught it, and a prediction of three would have been satisfied by a net
firing for reasons other than the fault. This is the same lesson D-0029 taught
from the other end, where a rehearsal reported 54 of 54 mismatches for a fault
that should have produced three or four and the discrepancy was a second defect.
**A rehearsal is not a pass or fail. The number is the measurement.**

### The suite change was the easy half and the tight budget was the question

`-npu-fuse-bias` fired on no model of Section 15's suite because every convolution
in it carries its bias inline, which is what exporters emit. One `Add` between
`dilated_stack`'s biasless `conv1` and its `Relu` closes that, and the governance
around it is four commits in ground rule 7's order: declare, move, re-record,
record the re-measurement.

Two things came out of measuring rather than assuming.

**The addend cannot be rank 1.** ONNX broadcasting aligns from the trailing axis,
so a `(5,)` initializer broadcasts against the width of 6 and `onnx.checker`
refuses the graph outright. It is written `(1, 5, 1, 1)`, which is what an
exported graph carries anyway and which the importer normalises to the rank 1
constant the pass guards on. The P9 handoff's sketch said "an `Add` of a rank 1
initializer", and the pass does see rank 1; the generator cannot write it.

**The tight budget did not move, and that was not obvious.** ADR 0008 froze
`dilated_stack` at 8064 and the P9 handoff named the budget as the thing this
change might break. Re-measured by that record's own 64 byte sweep at all three
levels: peak 8036, floor 8064, which are the P8 numbers. The mechanism is that a
sweep line peak is a maximum over time and not a sum over the program. The two
new buffers are 20 bytes of bias and a 360 byte destination, both live near the
end where the working set is a little over five kilobytes, and this model's peak
is set by `conv0`, whose input, filter and result are resident together.

The prettiest number on the branch is the `-O2` cycle count. `dilated_stack` gains
an instruction at `-O0` and `-O1` and the fusion takes it back at `-O2`, where the
cycle count and the compute cycle count return to **exactly** what they were
before the node existed: 1234.0625 and 710.8125. The twenty extra DRAM bytes stay
at every level, because the bias has to arrive whichever operation reads it.

### The verification matrix found the last defect by dying

`coverage.sh` aborted at collection with a `SuspiciousHits` stack trace naming
`lib/Simulator/Kernels.cpp:87`, exit 64, no percentage. gcov says why: that line's
counter had reached 5896524226, past gcovr's threshold of 2^32.

gcov accumulates. A `.gcda` left in place is added to by the next run rather than
replaced, and the script had never deleted one, so `build-coverage/` held the sum
of every run since P8 in one set of counters. `Kernels.cpp:87` is the stride loop
inside the odometer, the hottest line in the project, and it got there first.

**The crash is the harmless half.** A percentage collected from accumulated
counters is a percentage about the union of every suite the directory has ever
run, so a line executed by a test that was later deleted keeps the count that
executed it. This branch deletes a test, which is what makes the point concrete.
The measurable evidence is small and real: 42 `.gcda` files before the deletion
and 41 after a clean run, so one object had counters and no longer runs at all.

Measured either way the number did not move on this tree, C++ 86.5 and Python
90.50, so this is a defect in what the number **means** rather than in what it
currently **says**. That is the kind that survives until somebody looks.

**And it is D-0030 and D-0032 with the direction reversed.** Those were results
that depended on what else was lying around in CI, invisible on a developer
machine. This one depends on what is lying around on a developer machine and is
invisible in CI, because the coverage job checks out a fresh tree and has nothing
to inherit. The class is the same and the environments are swapped, which is
worth knowing about a class this project has now met four times: the question to
ask of any measurement is not "did it pass" but "what else could have produced
this result".

### What was deliberately left undecided

`regression-baseline --check` is a CI step now and `GOLDEN_TOLERANCE` is still
zero. P8 and P9 both left the step out for the same stated reason, that a byte
identical golden comparison bounds two runs of the same build and CI is a
different compiler against a different libc, and neither phase could answer
whether that matters because answering it needs a run.

Choosing a tolerance in advance would have thrown away the only measurement the
question is about. So the step goes on with the band unwidened and the first
container run is the experiment. What that required was making a red first run
readable from the log alone, because a red run nobody can interpret is a step
that gets disabled. The golden drift line said `largest movement 4.7e-08`, which
is the same sentence for one element moving in its last bit and for every element
moving, and those are opposite findings. It now names the count, the index, both
values and the movement in ulps, proven by pushing one golden element to the next
representable float and reading what came out.

## 2026-09-01 Interphase P9b, first CI run: the answer and the defect arrived together

Run 33458934438. `lint`, `sanitizers` and `coverage` green, the `ndebug` job
**green on its debut** at 1 minute 5 seconds, and the
`regression-baseline --check` step red, job 99704772026.

**The answer first, because the red nearly buried it.** The step reported 42
cells, 21 golden tensors and a largest movement against `-O0` of 4.470e-08, with
**zero drift on every numeric field**. A baseline recorded under gcc on WSL2
reproduces **bit for bit** under clang in the container, across two compilers,
two libcs and two hosts. That is the question P8 raised, P9 sharpened and neither
could answer, and it is answered in the affirmative. `GOLDEN_TOLERANCE` stays at
zero on evidence rather than on principle.

**Which is the first thing worth recording about the run.** The interesting
result was on stdout, above the failure, and the exit code was about something
else entirely. The handoff's watch plan listed three outcomes as alternatives;
two fired in the same run and the plan had not imagined that. **When reading a
red `--check`, read the whole report and not the verdict.** The cells and the
goldens are printed before the verdict precisely so a run that fails for one
reason still delivers the measurement it was asked for, and that design paid for
itself on its first outing.

### The defect, and the four mechanisms it was not

The recorded suite table says `dash-lint 2 passed 0 failed`; the container
reported `0 passed 2 failed`, while the `lint` job's own dash lint steps were
green in the same run. Four mechanisms were plausible, and ruling each out was
most of the work: the locale affecting the unicode scan, `PATH`, a GNU `grep -P`
dependence, and the working directory.

None of them. `LANG` is unset in the container and Python still reports `utf-8`
for both the filesystem and the preferred encoding, so the unicode scan was never
at risk, and there is no `grep` in the linter at all: it shells out to
`git ls-files` and scans in Python. The mechanism is one line.

```
File "/work/scripts/dash_lint.py", line 235
    except subprocess.CalledProcessError, FileNotFoundError:
SyntaxError: multiple exception types must be parenthesized
```

Two unparenthesised `except A, B:` clauses. PEP 758 made that legal in **Python
3.14** and it is a `SyntaxError` everywhere below it. The CI image is Ubuntu
24.04 and ships **3.12**; `dash-lint.sh` falls back to `python3` on `PATH`
because CI calls it before any venv exists. The module did not parse, so the
linter never ran, and both invocations failed for the same reason, which is why
the count was zero and two rather than one of each.

**Why it had been green everywhere.** Three of the four places that run this
linter use 3.14: the developer machine and pre-commit through the venv, the
`lint` job through `actions/setup-python`. The `lint` job is not in a container,
and nothing else in `build-and-test` invoked the linter. **Nothing had ever run
it inside the image**, and the `--check` step is the first thing in this
project's history that did.

### The part that deserved the real fix

`pyproject.toml` declared `requires-python = ">=3.11"` and then configured black,
ruff and mypy alike at `py314`. The promise sat in a field nothing reads while
every checker pointed at the developer's interpreter, so no tool could have
objected.

The comment beside `target-version` argued for py314 **deliberately**, against
the v1 tree's py312, on the grounds that an older grammar target applied to code
running on a 3.14 interpreter shows up as a formatting argument rather than as an
actionable error. That reasoning is sound and it looks in one direction only.
**The interpreter that matters is the lowest one that runs the code, not the
highest**, and this project's lowest is a container nobody was thinking about
when the comment was written.

Both grammar targets are `py311` now, which is what `requires-python` says, so
the floor is enforced by a tool rather than promised in a field. Measured before
the fix: at py311 ruff finds exactly those two errors over the whole tree and
nothing else, at py312 it finds them again, and
`black --check --target-version py311` leaves all forty two files unchanged. The
mechanism costs nothing, which is the argument for taking it rather than fixing
two lines and moving on.

mypy is `3.12` and not `3.11`, and the reason is worth keeping. At
`--python-version 3.11` it stops inside **numpy's own shipped stubs**,
`numpy/__init__.pyi:737: Type statement is only supported in Python 3.12 and
greater`, and checks nothing further. So the floor this project can type check
against is set by a dependency rather than by its own code, which leaves
`requires-python` and the checkable floor a minor version apart. That is recorded
as an open question rather than resolved by quietly moving a published contract.

### The half that made it a hunt

The CI log said `suite dash-lint: passed 2 -> 0` and nothing more. Every other
suite the baseline runs writes a machine readable file, so a failing test arrives
in the drift report by name; this one has none and contributes a count, and the
`SyntaxError` that explained everything went to a pipe nobody read.

`run_dash_lint` prints the child's output on failure now. That is the same
standard the golden drift lines were rewritten to meet earlier in this branch,
and the omission is instructive: the standard was applied to the failure mode
that was being thought about and not to the one that was not. **A rule about
diagnosability is worth applying to every output a step has, including the one
that has never failed.**

### What this says about the step, and about the branch

The step was added to answer a floating point question. It answered that on its
first run and then caught a defect with nothing to do with it, in a script five
phases old, because it is the first thing that ever ran that script in that
environment. **A step that runs the whole suite somewhere new is worth more than
the reason it was added for.**

That makes four defects on this branch and the set has a shape. D-0030 and
D-0032 were results that depended on what else was lying around in CI, invisible
locally. D-0037 is the mirror, invisible in CI. D-0038 is a third position: code
correct in every environment anybody had run it in and wrong in the one nobody
had. D-0036 is the fourth, a claim never measured anywhere at all. **In none of
the four was the code under test the thing that was wrong**, and in all four the
fix was to make an environment or a claim checkable by a tool rather than by a
habit.

## 2026-09-01 Interphase P9b, the activation proofs: two green runs were one sample

Runs 33461200759 and 33461203436, the two `pull_request` proofs for the job and
the step this branch switched on. **Both intended faults fired exactly as
predicted**, which is the boring half: the NDEBUG fault took the `ndebug` job red
at its GoogleTest step with `build-and-test`'s assertions half unbothered beside
it, and the golden ulp fault produced the rewritten drift line with its element
count, index, both values and the movement in ulps.

**And both runs reported eighteen differences nobody predicted**, the same
eighteen cells in both, in one field: `max_abs_error_vs_onnxruntime` on
`conv_bn_relu_stack`, `inception_block` and `resnet_block`, at every level and
both budgets, moving between 1e-8 and 1e-7 **in both directions**. No golden
tensor drifted. No cycle count moved.

### The diagnosis was free, and that is the design working

**The goldens are what made it certain rather than plausible.** They pin this
compiler's answer bit for bit at a tolerance of zero and they were green, so the
end of that distance which belongs to this project did not move and the end that
did is `onnxruntime`'s. `onnxruntime` dispatches its CPU kernels on what the host
supports, and GitHub's hosted runners are not homogeneous.

Two bands, two questions, one measurement each: that structure was argued into
`regression_baseline.py` at P9 and it is what turned an eighteen line red into a
one sentence diagnosis. **A comparison that keeps its subjects apart can tell you
which subject moved.** Had the goldens been compared at the same loose band as
the field, this would have been undiagnosable from the log.

### The knowledge was already in the repository

`test/Python/test_end_to_end.py` set its tolerances at ten and six times the
observed maxima at P8, and the comment beside them says, in these words: "this
suite runs on at least two hosts, the developer machine and the CI container, and
`onnxruntime` chooses its own vectorisation per host. A bound two times the
observed value on one machine is a bound that goes red on another for a reason
that is not a defect."

The regression baseline then recorded the same quantity and compared it at a
bound of **zero**. One file argued for a wide band on a number and another
asserted equality on it, two phases apart, and nothing connected them. That is
the finding and it is not really about `onnxruntime`: **a project can hold the
right answer in one file and the wrong assumption in another indefinitely,
because nothing makes two files disagree out loud.**

So the fix connects them rather than restating the conclusion. The constants
moved into `npu_frontend.tolerances` and both the matrix and the baseline import
one object, which is D-0032's rule applied to a number instead of to a function.
A tolerance is the worst thing in a project to have two of, because the copies
agree until somebody widens one and then the looser wins wherever it is read.

### Two green runs were one sample

**The first CI run reported zero drift on every numeric field** and the handoff
recorded the cross host question as answered on that basis. It was not wrong
about the numbers; it was wrong about how many samples it had. Both pushes
happened to land on runner hardware matching the recording host. The proof runs
were the third and fourth samples and their hardware differed.

The answer is two part now and the second part took four runs to see. **The
compiler and the simulator are bit stable across hosts**, which is a stronger
property than this project had evidence for and which `GOLDEN_TOLERANCE` at zero
now rests on. **The distance to the oracle is a property of the measuring host**,
and asserting equality on it made the step flaky per runner.

It generalises past this field. A green run on a fleet of heterogeneous machines
is a sample from a distribution, and "it was green" is a statement about the
sample. Nothing in the watch plan said how many runs an answer needs; the honest
number here was four, and it needed runs whose hardware happened to differ.

### What was deliberately not changed

`GOLDEN_TOLERANCE` stays at zero and every other cell field stays compared for
equality. Those proved themselves on the same runs, and widening anything else
because one field turned out to be badly posed would have thrown away the result
the runs actually delivered.

The field is bounded against Section 17.4's absolute end to end band, which is
the only thing it ever meant, and a movement inside the band is **printed** with
its magnitude and its direction rather than passed over. A check that has been
switched off has to say so in its own output: Section 19.0's rule about silence
and success, applied to a field rather than to a step. Rehearsed three ways,
including a synthetic per host shift built from the magnitudes CI reported and a
band tightened to 1e-9 so the real values fall outside it and the field goes red.

**What it costs, stated rather than glossed:** the field can no longer catch an
`onnxruntime` upgrade that moved the oracle. `tool_versions` records the version
and `requirements-lock.txt` is where an upgrade shows up in review. Neither is as
loud, and that is the price of the fix.

## 2026-09-01 The P9b closing runs: two proofs, one compound red, and a republished image

The branch's first run put the new pieces through CI against the old image. The
`ndebug` job was green on its debut in 1 minute 5 seconds, and the
`regression-baseline --check` step went red at D-0038, whose story the previous
entry carries:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33458934438>.
The fix's run, green in every job with the dash lint suite back at 2 passed:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33460570488>.

The two activation proofs ran as pull requests 15 and 16, drafts, closed
unmerged with their branches deleted. **The first attempt at both was a
compound red**: each intended fault fired exactly as predicted, and the
`--check` step failed beside it with 18 unpredicted `max_abs_error_vs_onnxruntime`
differences, both directions, three models, which is D-0039's finding: the
proof runs landed on different runner hardware than the recording runs, and the
oracle's own kernel dispatch moved. Those first runs, kept because a proof that
found something is worth more than a proof that matched:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33461200759>
and
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33461203436>.

After D-0039's fix, both rebased and rerun, each red at exactly its own step
and nowhere else. The NDEBUG product fault, red at the `ndebug` job's GoogleTest
step with the assertions build unbothered:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33464534276>.
The one ulp golden fault, red at the `--check` step with its single drift line
and no host noise behind it:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33464534594>.
The branch run beside them, green on whatever hardware it drew, which is the
point of D-0039's fix:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33464530309>.

The image republish ran from the branch by dispatch, ref
`phase/p9b-debt`, and published digest
`sha256:844aff90b5c422e133ec38527cf459a635b5f47cb580f3aebe445e4d94fc1e35`
under the reused tag:
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/33459558320>.
Every run above started before the publish landed and pulled the old image, so
their `OpenMP: not found` lines say nothing about the new one. The run that
carries this very commit is the first to pull the new digest, and the reading
that closes item 1 is its configure lines: `OpenMP: found` in build and test,
sanitizers and ndebug, `NPUSimulatorTests` reporting its thread count, and
coverage still on gcc's libgomp as before.

## 2026-09-01 Phase P10: instrumenting a pass manager an out of tree tool does not own

**Symptom, before anything went wrong.** Section 16.2 requires the per pass
operation counts to be computed by a `PassInstrumentation` in `runBeforePass` and
`runAfterPass`, on the pass manager `npu-compile` actually runs. `npu-compile`
runs `npu-opt`, and `npu-opt` was four lines around `MlirOptMain`, which builds
its own `PassManager` inside `performActions` and never hands it to the caller.
There is no `addInstrumentation` an out of tree tool can reach.

**Four routes were considered and three were rejected for reasons worth keeping.**

1. **Run one pass at a time from Python and subtract.** This is the arrangement
   Section 16.2 rejects by name: quadratic in the pass count, and it measures a
   pipeline that is not the one under test, which is the same fault Section 17.4
   names from the test side.
2. **Give `npu-opt` a second entry point that builds its own `PassManager` from
   `pipeline::build()`.** It would work and the pipeline would be the same table,
   but it would be a second path through which every future flag has to be
   threaded twice, and the two would drift.
3. **`--print-op-stats`.** Named in an earlier draft of the specification and
   corrected there. It prints one summary for one invocation. There is no before
   and after pair per pass in it, so a gate written against it is unmeetable.
4. **`MlirOptMainConfig::setPassPipelineSetupFn`**, which is the hook
   `performActions` calls with the real manager immediately before running it.
   This is what was used.

**The chosen fix.** `npu-opt` unrolls the four argument `MlirOptMain` into what it
does, which is `registerAndParseCLIOptions` followed by the five argument form,
and wraps the config's pipeline setup callback: the wrapper installs the
instrumentation on the manager it is given and then calls the callback the
command line had already installed. **The unrolled path runs only when
`--npu-pass-stats-json` is given.** The unrolled form does not reproduce
`--show-dialects` and `--list-passes`, which are answered inside the library by
functions an out of tree tool cannot call, and losing two flags to gain one would
be a bad trade. `test/Pipeline/pass-stats.mlir` diffs the tool's output with and
without the flag, so the claim that the default path did not move is a check
rather than a sentence.

### Two decisions inside the instrumentation, both measured

**Adaptors are filtered on the pass having no command line argument, not on a
type test.** MLIR instruments the `OpToOpPassAdaptor` that wraps a nested
pipeline exactly the way it instruments a real pass, so an unfiltered
instrumentation records every nested run twice. MLIR's own `PassTiming` writes a
type test against `OpToOpPassAdaptor`; that type is declared only in
`mlir/lib/Pass/PassDetail.h`, which an out of tree build does not get. An adaptor
is not registered and therefore has no command line argument, while every pass in
`lib/Pipeline/Pipeline.cpp` has one and is keyed on it in that table, so filtering
on the argument asks the same question through the field the pipeline description
already uses, and the two agree by construction.

**The operation walk is outside the timed span**, and this is the decision the
cross check is built on. Counting is a full traversal, which on the larger models
costs as much as a cheap pass. MLIR's timer opens before this instrumentation is
called and closes after it, so MLIR's figure per pass **contains** this project's
walk and this project's does not. That gives the comparison a direction: MLIR's
number is always the larger, and the difference is this file's own cost. A per
pass figure that came out larger than MLIR's, or smaller by more than the tree
display's resolution, would mean the two were not measuring the same run.

**Measured on 2026-09-01**, all seven models at all three levels, with both flags
on one invocation so that the two clocks describe the same execution:

```
worst gap, MLIR minus the instrumentation   0.069 ms, on a pass MLIR timed at 1.1 ms
worst case MLIR came out below              0.034 ms, inside the display resolution
```

The bound is a floor of 0.15 ms plus half of MLIR's figure, rather than one
absolute number. The floor is the display's own resolution, since the tree prints
seconds to four places. The fraction is the walk, which is work proportional to
the module and therefore to the time the pass took. An absolute bound would have
been a bound that held here and went red on a slower machine for a reason that is
not a defect, which is the mistake `tolerances.py` already records having been
made once about `onnxruntime`.

### The ablation could not refuse in C++, so it is checked by measurement

`PipelineOptions::ablatedPass` skips one ablatable entry when the pipeline is
built. It cannot refuse a request to remove `-npu-lower-to-npuisa`, because
MLIR's `PassPipelineRegistration` builder returns nothing and there is no path
from inside it to a readable command line error, and a fatal error raised from a
library is a worse answer than none.

What closes the hole is on the other side and is better than a refusal would have
been. The driver reads the ablatable set out of the compiler at run time and
refuses by name before it runs anything, and **every ablation run is instrumented
and its recorded pass list is compared against the level's list minus the named
pass**. An ablation that quietly did nothing is a raise naming the pass, not a
row of zeros that reads as a pass with no effect. The refusal is a claim; the
comparison is a measurement, and this phase is about preferring the second.

**Verification.** `ninja check-npu` 26 discovered, 26 passed, up from 25 with
`test/Pipeline/pass-stats.mlir`. `test/Python/test_pass_instrumentation.py` 26
passed, including the doctored file that drops one pass, the ten doctored files
that each drop one field, and the sweep that ablates each of the eight and reads
the removal back out of the instrumentation.

## 2026-09-01 Phase P10: the matrix has a hole in it, and the hole is the tight budget

**Symptom.** The first run of `experiments/run_benchmarks.py` died five cells in:

```
error: loc("clipped"): the scratchpad budget of 8064 bytes is too small: this
buffer of 16016 bytes could not be placed below offset 0 in @main, and no buffer
live across the pressure peak can be spilled. The sweep line peak is 32032
bytes, which is a lower bound on any placement
```

`dilated_stack`, `-O0`, tight budget, batch 4.

**Root cause, and it is a specification question rather than a defect.** Section
17.4's matrix sweeps the scratchpad budget and the batch size as two independent
axes. They are not independent. ADR 0008 defines a tight budget by measurement:
the smallest budget in a 64 byte sweep at which the model still allocates. That
is a property of **a program**, and `TIGHT_BUDGETS` is keyed by model, with every
entry measured at that model's own declared batch. A model at batch 4 is a
different program.

Measured across the suite before deciding anything:

| Model | Peak at declared batch | Peak at batch 4 | Allocates at batch 4 |
|---|---|---|---|
| `lenet` | 194592 | 200800 | no |
| `depthwise_separable` | 8192 | 32768 | no |
| `resnet_block` | 8480 | 26912 | no |
| `inception_block` | 6848 | 24576 | no |
| `conv_bn_relu_stack` | 6432 | 18720 | no |
| `dilated_stack` | 8036 | 32080 | no |
| `lenet_batched` | 200800 | 200800 | yes |

**`lenet` is the case that settles the argument.** Its peak barely moves, from
194592 to 200800, because a 400 by 120 weight matrix sets it and no batch size
touches that. It still fails, by six kilobytes. So the scaling factor is not the
batch, and any formula for a batch 4 tight budget would have been a constant
derived from a relationship this project had just measured to be false.

**Three options, and the reason each was taken or refused.**

1. *Scale the batch 1 budget by the batch.* Refused on the `lenet` row above.
2. *Extend ADR 0008's sweep to batch 4 and freeze seven more constants.* This
   keeps the full cross product and moves nothing already recorded, and it was
   the closest call. Refused because `docs/PHASE_STATE.md` hands re-measurement
   of the tight budgets to P13, and P13 is the phase that makes a budget below
   the peak reachable at all by tiling instead of spilling. Constants frozen here
   would be constants P13 invalidates, and every tight budget cell measured
   against them would have to be thrown away.
3. *A cell that names the tight budget runs at the model's declared batch.*
   Taken, and recorded as `docs/adr/0010`.

**ADR 0008's own procedure was re-run before the decision, and it reproduces all
seven of its constants to the byte** at each model's declared batch. That is
worth as much as the decision: it says the batch 4 failures are the rule working
rather than the rule having rotted, and it revalidates a P8 measurement against a
model suite P9b changed.

The suite is 175 cells rather than the 84 plus 112 a free cross product gives,
and `docs/adr/0010` carries the arithmetic.

## 2026-09-01 Phase P10: two of four predicted claims were wrong, and the instrumentation said why

`experiments/predictions/p10-ablation-deltas.md` was committed at `f92de42`,
before `run_benchmarks.py` had been run once. Two of its four claims are wrong.
The file is not edited; this entry is the adjudication.

### Claim 1 is wrong: two rows are not zero, not three

Predicted `-npu-fuse-bias`, `-npu-fold-batchnorm` and `-canonicalize`. Measured,
as instruction count deltas at both budgets:

| Pass | Nonzero on | Delta |
|---|---|---|
| `-npu-fuse-bias` | `dilated_stack` | 1 |
| `-npu-fold-batchnorm` | `conv_bn_relu_stack` | 8 |
| every other ablatable pass | nothing | 0 |

`-canonicalize` is **zero on all seven models at both budgets**, and the
prediction said it would be the surest of the three.

**The instrumentation gives the mechanism, which a delta alone could not.** The
before and after counts on `conv_bn_relu_stack` at `-O2`:

```
with canonicalize            without canonicalize
  npu-fuse-ops    34 -> 38     npu-fuse-ops    34 -> 38
  canonicalize    38 -> 24
  cse             24 -> 21     cse             38 -> 21
```

The second canonicalization is doing real work, fourteen operations of it. It is
simply not doing anything `-cse` cannot also do: MLIR's CSE erases trivially dead
operations as it walks, so with the canonicalization removed it arrives at the
same twenty one operations on its own. **The two passes are redundant on this
suite for this purpose, and a leave one out ablation cannot see a pass whose work
another pass would have done.** That is a known limit of leave one out designs
and it is now a measured one here rather than a caveat: the honest reading of
`-canonicalize`'s zero row is not "canonicalization does nothing" but "nothing in
this suite needs both".

This is the clearest payment the Section 16.2 instrumentation has made so far.
Without a before and after pair per pass, the row would have read as a pass with
no effect, and the entry in `docs/PASSES.md` would have said so.

### Claim 3 is wrong: sixteen of fifty six rows differ between the budgets

Predicted that every ablation row is identical at both budgets because nothing
spills at either. Measured: `resnet_block` and `inception_block` differ, on every
one of the eight passes.

```
resnet_block     default  instr=14  cycles=1626.00  spills=0  dram=8800
resnet_block     tight    instr=17  cycles=2018.00  spills=1  dram=14944
inception_block  default  instr=14  cycles=2398.50  spills=0  dram=8624
inception_block  tight    instr=22  cycles=3799.00  spills=3  dram=21936
```

**ADR 0008 contained the refutation and I misread my own table.** Those are
exactly the two models it identifies as able to go below their peak, with one and
three spills recorded there. The prediction asserted no spilling from the fact
that five of seven cannot go below their peak, and forgot the two that can.

The precise statement, which the prediction should have made: the ablation
**deltas** are identical at both budgets, all zero for the six passes with zero
rows and unchanged for the two with nonzero rows. The **absolutes** are not,
because the tight budget adds spill DMA. This is Section 16.2's own reason for
requiring ablation rows at every budget, arriving as evidence rather than as a
rule: a table that reported only the generous budget would have shown
`inception_block` at 14 instructions and never mentioned the 22.

### Claim 2 is met, with one wording defect worth recording

No ablation moved any cell outside the 5e-5 end to end band, so the run did not
fail on numerics. Ablating `-npu-fold-batchnorm` returns
`max_abs_movement_vs_o0` to exactly 0.0 on `conv_bn_relu_stack`, as predicted:
the fold is the one pass in this pipeline that moves numbers, and removing it
restores `-O0`'s answer bit for bit.

The wording defect: the prediction added "and no other ablation moves that field
at all". Fourteen ablation rows carry 4.470e-08 in it. They are not moving it;
they are leaving it at the unablated `-O2` value, because they leave the fold in
place. Read as "no other ablation changes the field relative to the unablated
cell" the claim holds exactly. Read literally against zero it is false. **A
prediction that can be read two ways has one reading too many**, and the fix is
to the next prediction rather than to this one.

### Claim 4 is met

Suite total at `-O2`, default budget, declared batch: **117 instructions**,
predicted between 100 and 130. No single ablation raises it by more than 8,
predicted no more than 30.

### The observation P9 asked P10's report to state out loud

`-O1` is exactly `-O0` on every model in the suite, measured here at 25, 12, 14,
14, 23, 13 and 25 instructions at both levels. `-O2` differs from `-O0` on
exactly two models, `conv_bn_relu_stack` at 23 to 15 and `dilated_stack` at 13 to
12, and those two savings are the two nonzero ablation rows seen from the other
side.

### Two numbers Section 16.1 predicted about itself

`top1_agreement_vs_onnxruntime` is **1.0** and
`cosine_similarity_vs_onnxruntime` is **0.99999999999996**. Section 16.1 forbids
ranking configurations on either and gives the reason in advance: this suite's
models are seeded and never trained, so argmax agreement saturates and cosine
similarity parks at four nines with no resolution. Both numbers are recorded, the
sentence forbidding their use is recorded in every file beside them, and SQNR,
which is 136.87 dB on the same cell, is the metric that moves.

### The suite's own cost

175 cells in **1.76 minutes**, **0.60 seconds per cell**, serially, against the 90
minute budget of Section 2. The worst gap between the instrumentation's clock and
`--mlir-timing` over all 175 cells and all 10 trials each was **0.1881 ms**, on
`NPUFuseOps`, inside the floor plus half bound.

**0.60 seconds per cell is the measured figure that replaces Section 2's 15
second planning number.** The spec file lives outside this repository and is not
edited from here; `docs/PHASE_STATE.md` carries the replacement text for the
owner.

## 2026-09-01 Phase P10 closing: the number Section 2 asks for, and where it is

**This entry exists because a gate clause cannot be met from inside this
repository, and recording that plainly is better than a phase that quietly
reports itself complete.**

P10's gate says "the measured per cell cost replaces the 15 second planning
figure in Section 2 in the same commit". Section 2 is in the build specification,
which lives outside this repository on the Windows side, and the standing rule is
that it is not edited from here. So the measurement is recorded and the
replacement text is written out, and applying it needs the owner.

**The number.**

```
175 cells, 105.699 seconds, serially
0.60 seconds per cell
against a budget of 90 minutes, which is a factor of 51 in hand
```

Measured on the 14700K under WSL2, at commit `d4210f3`, and reproduced to two
decimal places on a second run at a different commit. The figure lives in
`experiments/results-runtime.json` rather than only in this entry, because a
number that exists in a log and nowhere machine readable is a number the next
phase retypes.

**Two more corrections Section 2 needs, and they are about the cell count rather
than the cost.** Both are already recorded where the work happened, and are
gathered here because whoever edits Section 2 needs all three at once.

1. **Eleven ablatable passes becomes eight.** Section 12's table has eleven, but
   `-npu-assign-layout`, `-npu-tile-to-scratchpad` and `-npu-double-buffer`
   arrive at P13 and no `-O` level names them yet, because a level that named a
   pass nothing implements would give the ablation table a row it could not fill.
   154 ablation cells becomes 112.
2. **Budget and batch are not independent axes**, which is `docs/adr/0010`. 84
   benchmark cells becomes 63.

238 becomes 175.

**The replacement text is in `docs/PHASE_STATE.md`** under "The Section 2 carve
out, for the owner", written as a paragraph that can be dropped in rather than as
a list of edits to reconstruct.

### Why the suite is serial, since the budget is what pays for it

Every cell carries a `compile_ms` object with ten trials, a median and a
percentile interval, and each pass in it carries the same. Cells competing for
cores measure the contention rather than the compiler, so parallelising this
suite would corrupt the one group of fields it exists to produce. That is a
deliberate departure from `scripts/regression-baseline.sh`, which parallelises
freely at `NPU_BASELINE_JOBS` because it records no timing at all.

The decision was affordable because of the measurement rather than in spite of
it: at 0.60 seconds per cell the whole suite is under two minutes, and there is
no version of this trade that is close. Had the suite come out at forty minutes
serial and ten parallel, the right answer would have been to keep it serial and
say so, because the alternative is timing objects that describe a machine's load
rather than a compiler's cost.

### What the phase found, in one place

Three findings, and none of them is in the compiler.

**`-canonicalize`'s ablation row is zero and the pass is not idle.** It removes
fourteen operations on `conv_bn_relu_stack`, and `-cse` reaches the same program
without it because MLIR's CSE erases trivially dead operations as it walks. A
leave one out ablation cannot see a pass whose work another pass would have done.
This is the clearest thing the Section 16.2 instrumentation has bought: without a
before and after count per pass, this row is a zero indistinguishable from
`-sccp`'s structural zero, and `docs/PASSES.md` would have recorded them the same
way.

**The tight budget does not cross the batch axis**, `docs/adr/0010`. Six of the
seven models do not allocate at batch 4 under their recorded tight budget, and
`lenet` shows why no formula would have worked: its peak barely moves with the
batch, from 194592 to 200800, because a 400 by 120 weight matrix sets it, and it
still fails by six kilobytes.

**Seven tests were marked slow at P3 and CI has never run one**, D-0040, found by
a prediction that was wrong about how many tests carry the marker.

### The prediction, and what being wrong bought

Two of `p10-ablation-deltas`'s four claims are wrong. The full adjudication is in
the previous entry and in `docs/PHASE_STATE.md`; what belongs here is what the
mechanism was worth.

**A prediction that had been written after the measurement would have named two
nonzero rows and looked prescient.** The registered one named three, and the
third being wrong is what sent me to the per pass operation counts, which is
where the `-cse` redundancy is visible. The finding is a consequence of the
prediction being wrong and committed beforehand, which is the entire argument for
Section 17.8's protocol arriving as a mechanism rather than as an intention.

The same for claim 3. Predicting the budgets would agree, and finding sixteen
rows where they do not, produced the spill table now in `docs/PASSES.md` under
`-npu-allocate-scratchpad`. Section 16.2 already said to run ablations at every
budget because passes can behave oppositely at a tight one; this project now has
its own evidence for that rule rather than taking the specification's word.

**One wording defect in the prediction, recorded because the next prediction
should not repeat it.** Claim 2 ended "and no other ablation moves that field at
all". Fourteen rows carry 4.470e-08 in it. They are not moving it, they are
leaving it where the unablated cell has it, so the claim holds under one reading
and fails under the other. A prediction that can be read two ways has one reading
too many, and the fix belongs to the next prediction rather than to this one.

### Verification, and the thing the re-record proves

The closing matrix is in `docs/PHASE_STATE.md`. One line of it is worth calling
out. `regression-baseline` was re-recorded at `5401d39`, and the diff is four
kinds of line: `git_sha`, `check-npu` 25 to 26, `pytest` 871 to 954, and 84 test
names. **Not one cell field moved and all 21 golden tensors are byte identical.**

A phase that put a `PassInstrumentation` on the pass manager, unrolled
`npu-opt`'s entry point to reach it, added a pipeline option, a result schema, a
benchmark harness and ninety tests, and moved no recorded number, is a phase
whose changes are provably confined to the measuring apparatus. That is the
strongest single statement available about a measurement phase, and it is the
reason the re-record is its own commit with nothing else in it.

## 2026-09-02 D-0041: the first CI run of P10's tests, and a wrong answer that looked right

**Symptom.** The first push of `phase/p10-measurement`, run 33559636835, went red
with eight unique failures across the `pytest` and `pytest slow cells` arms. Every
one was in a file this phase added. Every one was green locally, at the same
commit, on the same suite.

```
test_every_manifest_git_sha_resolves       git_sha d4210f3... is not a commit in this repository
test_every_entry_landed_in_a_commit...     the prediction is not in any commit
test_every_result_that_names_a_prediction  prediction_sha f92de42... not a commit
test_a_prediction_landing_commit_is_an...  assert None is not None
test_the_ancestor_check_refuses_a_sha...   a parent is an ancestor of its child
test_the_macros_sha_resolves_to_a_real...  exit 128
test_a_rerun_is_byte_identical...          assert 2 == 0
test_the_run_fails_when_it_exceeds...      exit 2
```

**The fifth line is the one that gives it away.** "A parent is an ancestor of its
child" is not a claim that can be false. A test asserting it and failing is a test
whose environment is wrong, not whose logic is.

**Root cause.** `actions/checkout` defaults to `fetch-depth: 1`. The checkout
holds one commit and no history. P10 is the first phase whose tests ask questions
about history at all: law 3 of Section 0.2 asserts that every published number
traces to a commit that resolves, and law 4's mechanism is an ancestry relation
between the commit a prediction landed in and the commit a result was measured at.
Nine phases of green CI say nothing about this, because none of them asked.

The last two failures are the same cause one step removed:
`experiments/run_benchmarks.py` reads the prediction's landing commit before it
measures anything and exits 2 when it cannot, so both slow tests failed on the
harness refusing rather than on anything they were testing.

### Reproduced before anything was changed

```
$ git clone --depth 1 file:///home/elijah/npu-mlir-v2 /tmp/p10-shallow
$ git -C /tmp/p10-shallow rev-parse --is-shallow-repository
true
$ git -C /tmp/p10-shallow rev-list --count HEAD
1
```

Four of the eight fall straight out. The other two did not reproduce, which is
what sent me to the second shape: the `pull_request` trigger checks out a
synthetic merge commit whose parents are the base and the branch, and that is a
different graph from a `push`. Both shapes were built as real fetches from a bare
mirror rather than as mocks, because what is under test is what git does rather
than what this project believes git does.

| Shape | depth | shallow | `landing_sha` returns | historical sha resolves |
|---|---|---|---|---|
| `push` | 1 | yes | the graft commit | no |
| `push` | 0 | no | `f92de42`, correct | yes |
| `pull_request` merge ref | 1 | yes | the merge commit | no |
| `pull_request` merge ref | 0 | no | `f92de42`, correct | yes |

The merge ref at full depth answers everything correctly, including `HEAD~1`,
which on a merge commit is the base branch: a parent, and an ancestor, so the
refusal test holds there too. That was worth checking rather than assuming,
because the ancestor assertions are the ones a merge commit could plausibly have
broken.

### The second defect, which is the one worth the entry

The checkout depth is a setting. What the table above exposed is not.

**`landing_sha` did not fail in a shallow checkout. It returned an answer.**
`git log --diff-filter=A -- <path>` attributes every file to the graft commit,
because that commit has no parent to have differed from, so the function returned
the checkout's own tip. On the merge ref it returned the merge commit for an entry
that landed six commits earlier.

That sha would have gone into a result's `prediction_sha`. It resolves, it is an
ancestor of HEAD, and **the ancestor test would have passed on it**, while the
provenance link pointed at the wrong commit. A green run recording a false link is
worse than the red run that actually happened, and no `fetch-depth` prevents it,
because the function was willing to answer a question it could not answer.

The same fault in two milder forms sat beside it. `commit_exists` returned False,
which reads as "this commit does not exist" when the truth is "this commit is not
here". `is_ancestor` returned False, because `git merge-base --is-ancestor` exits
nonzero both for "no" and for "I have never heard of that commit", so
"unobservable" was reported as "the prediction does not predate its measurement",
which is a serious finding invented out of a checkout option.

**This is the fault this project forbids everywhere else**, an absent measurement
that cannot be told apart from a real one, appearing in the one mechanism whose
entire purpose is provenance. Section 16.1 spends a paragraph on it for result
fields and `values_of` refuses to average a null; the same discipline had not been
applied to a git query.

### The fix, both halves, and why depth 0 rather than something narrower

`fetch-depth: 0` on the three jobs that run the suite: `build-and-test` and
`coverage` in `ci.yml`, `full-matrix` in `nightly.yml`. The other four checkouts
stay at the default, because no step in them asks about history.

A narrower fetch was considered and rejected. It would have to name the commits to
deepen to, and those commits are the shas recorded in result files and prediction
entries, so the fetch would need updating every time a result is re-recorded and
would be wrong in exactly the situation it exists to serve. The repository is a
few hundred commits and the full fetch costs seconds.

`require_full_history` is the other half and is the part that does not depend on
a workflow file being right. It refuses once, readably, naming the checkout and
the fix, before any of the three functions answers. `is_ancestor` raises on an
unresolvable reference instead of returning False. `landing_sha` refuses instead
of returning the graft commit. A shallow checkout now produces one diagnosable
message instead of eight assertions about shas, and the message says
`fetch-depth: 0` and names the defect.

### What the fix was verified against

All four shapes, as real fetches. At depth 0, both `push` and `pull_request`:
**43 passed, 0 failed**, and `run_benchmarks.py` completes and exits 0. At depth
1, after the fix: the refusal by name rather than the eight failures.

`test_the_ancestor_check_refuses_to_guess_in_a_shallow_checkout` makes a real
`--depth 1` clone inside the test and asserts all three refusals, so this is
exercised on every run of the suite rather than only in this entry. That test is
the reason the entry can claim the guard works rather than that it was written.

### The pattern, now four deep

D-0030 and D-0032 depended on what was lying around in CI and were invisible
locally. D-0037 was the reverse. D-0040 was a test that only ever ran locally.
This is the fourth and the sharpest: code correct in every environment where the
history is present, run for the first time in one where it is not.

**In all four the code under test was fine and the environment differed.** That is
the argument for CI existing, and it is also the argument for this project's habit
of writing down what a red run actually measured rather than what it was expected
to measure. The eight failures looked like eight problems and were one, and the
one that mattered was not in the list at all.

## 2026-09-02 D-0042: the same mistake one day later, and a probe that could not have told

**Symptom.** The second CI run, 33571635111, on the commit that fixed D-0041. The
same eight tests red. But every fact had moved: `fetch-depth: 0` had taken and the
checkout log showed a full fetch of `+refs/heads/*` with no `--depth`, the commits
existed on the remote, and they were ancestors of the pushed tip. And the tests
were printing D-0041's **new** message:

```
not a commit in this repository. The repository is not shallow, so the
commit is genuinely absent rather than merely unfetched.
```

Every clause of that sentence was false. The repository was not shallow because
git could not tell us whether it was shallow; the commit was not absent; and the
one thing the message ruled out, "merely unfetched", was the only thing that had
actually been fixed.

**The datum that cracked it.** `test_the_macros_sha_resolves_to_a_real_commit`
failed with `assert 128 == 0`. Exit **128** is git's fatal, not its "no". A
genuinely missing object gives 1. Every other failure was a boolean, so this was
the only place in eight failures where the raw exit code survived to the log.

**Root cause, and it is two things again.**

The runner's shape is a workspace owned by the runner user with the job running as
root inside a container. git refuses a repository whose owner is not the caller
and exits 128 with `detected dubious ownership`. This project read any nonzero
exit as the answer "no".

Reproduced in the pinned image with the workspace chowned to uid 1001 and the
container as root, running the helpers exactly as the pytest step does:

```
repository_is_shallow       -> False        should have refused
commit_exists(present)      -> False        the commit is there
is_ancestor(pred, harness)  -> "genuinely absent"
head_sha                    -> ""           empty string
landing_sha(p10)            -> None         the assert None is not None
require_full_history        -> passed       it could not see the shallow flag either
```

Six wrong answers out of one unreadable repository, and they are exactly the eight
CI failures. `rev-parse --is-shallow-repository` is the worst of them: it prints
its fatal to **stdout**, so a caller comparing stdout against `"true"` gets False,
which is why D-0041's guard, one day old, passed and let everything downstream
run.

### Why the first run's log pointed away from git

Two things made this look like anything but a git refusal, and both have the same
explanation.

`regression-baseline --check` runs git in the same job and printed shas happily,
which reads as ruling out a git problem in that job. And the failures named
specific shas as absent, which reads as a data problem.

It is a step ordering. `git config --global --add safe.directory` was first set by
the `DIALECT_REFERENCE.md staleness` step at line 577. `pytest` is at 463 and
`pytest slow cells` at 520. **Every step above line 577 had a repository git would
not read, and every step below it was fine.** The suite was the only thing above
that line that asked git anything, and `--check` is at 684.

### The probe could not have made the distinction anyway

The first attempt at this fix read exit 1 as absence and 128 as a refusal, which
is correct and was still not enough. Measured on 2026-09-02:

| invocation | present | absent | unreadable |
|---|---|---|---|
| `cat-file -e <sha>^{commit}` | 0 | **128** | **128** |
| `cat-file -e <sha>` | 0 | 1 | 128 |
| `rev-parse --verify --quiet <sha>^{commit}` | 0 | **1** | **128** |

`cat-file -e` with a `^{commit}` peel returns 128 for a well formed but absent
object, the same code an unreadable repository gives. **The exit codes were being
read correctly and the tool was wrong.** The test that caught this asserted that a
well formed absent sha comes back as absent rather than as a refusal, and it went
red against `cat-file`; that assertion is what chose the probe.

`rev-parse --verify --quiet` separates the three cases and, as a bonus, answers 1
for a sha that resolves to a blob rather than a commit, which is the right answer
to "is this a commit" and one more thing `cat-file -e <sha>` would have said yes
to.

### The fix

`_git` is one runner for every git call in the module, taking the set of exit
codes that are genuinely answers and raising with git's own stderr otherwise. git
explains itself better than a paraphrase and its message carries the fix, which is
the same argument the golden drift lines and `run_dash_lint` were rewritten under
at P9b.

`commit_exists` uses `rev-parse --verify --quiet`.

`safe.directory` is set immediately after the checkout in all three container jobs
that run the suite. The `coverage` job had never set it at all, and would have
failed the same way the moment anyone read its log past the percentage.

`run_benchmarks.git_sha` raises rather than returning `"unknown"`. That string
would have gone into the manifest of every committed cell, and law 3 is that every
published number traces to a commit that resolves.

**Verified in the pinned image, workspace uid 1001, container as root**, which is
the runner's shape:

| | before | after |
|---|---|---|
| `repository_is_shallow` | `False` | refuses, quoting git |
| `commit_exists(present)` | `False` | refuses; `True` once trusted |
| `is_ancestor` | "genuinely absent" | refuses; `True` once trusted |
| `head_sha` | `""` | refuses; the sha |
| `landing_sha` | `None` | refuses; `f92de427d1f3` |

**The left column is the result worth having.** With the environment fault still
present, nothing is answered wrongly any more. The two halves of the fix are
independent, which is what makes the code half worth writing at all.

### The lesson, and this project already knew it

This is the second time in two days that a nonzero exit was folded into a boolean.
D-0041 was `is_ancestor` returning False for "cannot tell" in a shallow checkout;
D-0042 is the same sentence with a different cause, plus a probe that could not
have told either way.

The lesson is not about git. **A helper that returns a bool for a question with
three answers will eventually be asked the third one.** Section 16.1 spends a
paragraph forbidding exactly this for result fields, `values_of` refuses to
average a `null` because of it, and `docs/NUMBERS.md` says no number on the page
is an estimate. The discipline existed, was written down, was enforced by a test,
and had not been applied to a subprocess call.

There is a narrower lesson too, and it is the one worth carrying into P11, which
adds two external tools that are both shelled out to. **When a subprocess can
fail for a reason that is not the question, the return type has to have somewhere
to put that.** Neither Accelergy nor SCALE-Sim will be more reliable than git.

## 2026-09-02 D-0043: comparing a rounded sum against an exact one

**Symptom.** Third CI run, 33575891610. `build-and-test` green, including every
D-0041 and D-0042 test, so those two are proven in CI. The coverage job red on
one test:

```
test_pass_instrumentation.py:273: AssertionError: assert 5.3 >= 5.301691
```

**The two numbers are the diagnosis.** `5.3` carries one decimal. `5.301691`
carries six. The margin is 1.7 microseconds. Those are not two measurements that
disagree; they are one measurement and one rounding of another, compared as
though both were exact.

**Root cause.** `--mlir-timing` prints seconds to four decimal places. Every
figure this project parses out of it is therefore a multiple of 0.1 ms and stands
within 0.05 ms of a number it cannot see. Measured, the eleven values of an `-O2`
run: `0.1, 0.2, 0.1, 0.1, 0.4, 0.4, 0.2, 0.3, 0.2, 0.5, 0.2`. Not one has a digit
finer than the quantum. The instrumentation's own figures are `steady_clock`
differences at microsecond resolution.

The direction the check asserts is sound and is not what changed. MLIR's timer
opens before this instrumentation is called and closes after it, so
`true_mlir >= instrumented`. The error was comparing against the **printed**
figure as though it were the true one. Per pass that is worth half a unit in the
last place; over a sum of eleven it is worth eleven halves, which is 0.55 ms. The
assertion allowed nothing at all.

**Reproduced under the build CI failed on**, ten runs of one cell against
`build-coverage`:

```
run 0: mlir  4.1000  instr 3.978771  shortfall -0.121229
run 2: mlir  5.5000  instr 5.297579  shortfall -0.202421
run 3: mlir  3.2000  instr 3.262634  shortfall +0.062634   <-- fails a strict >=
run 7: mlir  3.0000  instr 2.859018  shortfall -0.140982
```

One in ten. gcov is not special: it makes each pass slower and noisier, which
moves the sum of eleven roundings across zero often enough to be seen.
`build-and-test` has been running the same flawed assertion since P10 landed and
passing it by luck, which is the more uncomfortable half of this. **A bound that
is wrong by construction can be green for days.**

### Two magic numbers beside it, which were the same fault milder

`TIMING_RESOLUTION_MS = 0.15` and `TIMING_FLOOR_MS = 0.15` were the per pass
bounds. Both were chosen loosely, at three times a quantum nobody had written
down, and their docstring called 0.15 "the display's own resolution", which is
wrong: the resolution is 0.1 ms and half of it is what a rounding can cost. They
were generous enough never to have fired, which is why nothing pointed at them.

### The fix, and why it is derived rather than set

The quantum is read off the text that was parsed, per report.
`parse_mlir_timing` returns a `TimingReport` carrying the rows, the decimals it
actually saw, and half a unit in the last place computed from them.

| bound | before | after |
|---|---|---|
| per pass, MLIR below ours | `0.15` | `half_ulp` |
| per pass, MLIR above ours | `0.15 + 0.5 * mlir` | `half_ulp + 0.5 * mlir` |
| totals | strict `>=` | `>= instrumented - n * half_ulp` |

Against those, over the ten coverage runs: worst per pass deficit **0.039971 ms**
against 0.05, worst total shortfall **+0.062634 ms** against 0.55.

**Deriving it is not ceremony.** A report printed to two decimals of seconds has
a quantum of 10 ms, and a constant of 0.05 would go on asserting a precision the
figures no longer had, which is this defect again rather than a smaller version
of it. A test feeds the parser a two decimal report and asserts the half unit
comes back as 5 ms.

**And the bound got tighter, not looser.** Per pass it went from 0.15 to 0.05.
The containment argument makes 0.05 exact rather than cautious:
`printed >= true - half_ulp >= instrumented - half_ulp`. Anything beyond it still
fails and still means the two clocks are not measuring the same run. The cross
check clause of P10's gate is only worth having if its bound is principled, and
widening to whatever made the observed failure pass would have thrown that away
to save one red run.

### The pattern, and this is the fourth

D-0040 was a test that only ever ran in one environment. D-0041 was a helper
answering a question it could not observe. D-0042 was the same helper answering a
different unobservable question through a probe that could not have told either
way. This one is a comparison that ignored the precision of one of its two
operands.

They are all the same shape: **a value arrived through a channel that loses
information, and the code treated it as though it had not.** An exit code that
collapses three answers into two. A figure printed to four decimals. Section 16.1
forbids exactly this for result fields, which is why `instruction_count` is an
integer and every wall clock is an object with an interval saying how uncertain
it is. The schema had the discipline; the code around it kept not having it.

The narrow lesson for P11, which shells out to two more tools and parses their
output: **whatever reads an external tool's numbers has to carry that tool's
precision alongside them**, or every comparison downstream silently assumes an
exactness that was never there. SCALE-Sim's cycle counts and Accelergy's energy
figures will arrive through exactly this kind of channel.

## 2026-09-02 Phase P11: the roofline first, and what it turned out to be worth

Section 16.6 says to build the roofline before the other three tools, because it
is the frame they are presented inside and building the frame after the pictures
is how the pictures end up framing themselves. So it went first, before either
external tool had finished installing, and it needed nothing from them.

### The per layer number had to be reconstructed, and then checked

`Stats` reports the program's totals. The roofline wants a bound per layer and
the SCALE-Sim exporter wants the shape of every convolution, and neither is in a
result file. So `python/npu_frontend/npuisa_walk.py` walks the allocated
`npuisa` module and charges each operation through the Python mirror of
`CostModel.h`, which is one walker for both consumers rather than two sets of
shapes to keep in agreement.

A reconstruction is worth nothing until it is checked against the thing it
reconstructs, so `check_against_result` compares the walk with the cell: raw
MACs, DRAM bytes read and written, and the instruction count exactly, because
those are counts on both sides and a band on a count hides the disagreement it
was added to tolerate. Then `effective_macs`, `utilization` and `delta` within a
band derived from double accumulation, because those three are what actually
exercise the convolution charge. `macs` would agree even if both occupancy terms
had been dropped.

`conv2d_charge` was missing from the Python mirror and had been since P7. The
C++ has had it all along. That is not a defect, because nothing had needed it and
the mirror never claimed to carry it, but it is the shape of gap that becomes one
the moment a phase needs the number: the mirror test compared constants and one
matmul, so a convolution charge could have drifted for four phases without a
single test noticing. It now reproduces the recorded `effective_macs`,
`utilization` and `delta` of four real cells exactly.

### The first roofline run was red, and the roofline was wrong

Every matmul in `lenet` came out below its bound, by a factor of three. The
reading that would have been convenient is that the cost model charges too little
for a matmul. The reading that is true is that the comparison had two different
quantities in it: `node_linear` charges 3404 cycles for the arithmetic over a
400 by 120 weight matrix, and the 192480 bytes of that matrix take 12030 cycles
to move. The bytes were not moved faster than the interconnect. They were moved
by a `dma_load` the comparison had left out.

Section 5.5 accumulates cycles on two independent ports and reports the later of
them at `HALT`, so the time one layer occupies is the later of the array's charge
for its arithmetic and the DMA port's charge for its bytes. Comparing the compute
charge alone against a bound with a memory branch in it is comparing a compute
time against a memory time. The fix is one `max`, and the wrong version is
recorded here because it produced 175 confident red rows that looked exactly
like a finding.

### What the check is actually worth, said plainly

Under the cost model of Section 5.5, `effective_macs` is **defined** as
`cycles * peak`. So the compute branch of the roofline, `effective_macs / peak`,
is identically the kernel's own cycle count, and the comparison is a tautology up
to the four cycle issue overhead. The memory branch is no better placed: a
transfer is charged bytes over bandwidth **plus** a descriptor, so it always
costs strictly more than the bound its own bytes produce.

**The roofline as specified cannot fail against this cost model.** Section 16.6
warns that the compute branch is partly the cost model grading its own homework;
the measurement is that both branches are, entirely. Writing that down is
preferable to reporting 175 green cells as though they were 175 pieces of
evidence.

It is not worth nothing. It is a **regression** bound, and the phase it is
waiting for is P13: double buffering and tiling are exactly the changes that
could produce a charge no longer built from the traffic it moves, and the day one
does, this check goes red for a real reason. Both halves of the tautology are
asserted in `test/Python/test_roofline.py` rather than only described, so the day
either stops holding a test says so instead of a docstring going quietly out of
date.

### Numbers

175 cells, 550 MAC bearing layers. 175 layers and 61 cells are bound by the
memory branch and the rest by the compute branch. The tightest layer in the suite
is `lenet`'s first convolution at 0.000635 headroom over its compute bound, which
is the issue overhead and nothing else, which is what the tautology predicts.

## 2026-09-02 Phase P11: two external tools, and both of them lie by exiting zero

The install was started before anything else in the phase, because Section 23
says P11 blocks on it entirely. It took under two minutes of wall clock and then
cost most of a session anyway, for reasons that had nothing to do with download
time.

### SCALE-Sim does not run

Not on this project's topology. On **its own shipped example**, at the pinned
sha, on every upstream branch:

```
self.total_cycles = int(max(ofmap_serviced_cycles))
TypeError: only 0-dimensional arrays can be converted to Python scalars
```

numpy 2 removed `int()` on arrays of rank one or more, and three expressions in
the tool use it. The choice was between moving numpy, which would make all 175
committed results describe an environment that no longer exists, and a three
expression patch to the install. Ubuntu 26.04 ships CPython 3.14 only and no
numpy 1.x wheel exists for it, so the second interpreter that would have avoided
the choice was not available. D-0044 carries it. Every manifest now records
`scalesim_installed_tree_sha256` beside the upstream sha, so the record says the
tool was modified rather than showing a sha that does not describe the code that
ran.

### And both tools report failure by exiting zero

While measuring the above, the tool was run with a missing input file:

```
ERROR: scalesim.scale.py: Layout file not found
Exiting
```

Exit status **0**. `scale_sim.set_params` calls the builtin `exit()`, which is
status zero, so a hard input error and a successful run are reported the same
way. An uncaught exception exits 1, which makes the two failure modes report
differently from each other, which is worse than either.

Accelergy does the same thing in a different place. Its own shipped basic example
crashes on this install, prints `Accelergy has encountered an error and crashed`,
and exits **0**; other failures exit 255.

**This is D-0040 through D-0043's shape arriving from outside the project.** The
lesson those four left for P11 was that whatever reads an external tool's numbers
has to carry that tool's precision alongside them. The stronger version, which
this phase learned the hard way, is that it has to carry the tool's **failure
modes** too, and that an exit status is a channel that loses information the same
way a rounded figure is. So neither wrapper reads a status. SCALE-Sim's requires
`COMPUTE_REPORT.csv` to exist, to carry the header the parser was written
against, and to hold exactly one row per exported layer. Accelergy's requires
three output files and every component it asked about to appear in each. Both
raise with the tool's own stdout and stderr, because the tool explains itself
better than a paraphrase would.

### Accelergy 0.4 ships no primitive component library

`~/npu-venv/share/accelergy/primitive_component_libs` does not exist. A primitive
component therefore has no declared action list, the energy reference table comes
out as `tables: []`, and the energy calculator then asserts that it cannot find
an entry for the first component. That is why the architecture description is
three compound classes with their actions written out rather than three bare
primitives, and the docstring says so where somebody would otherwise simplify it
back.

### The comparison had to be made honest before it meant anything

The first SCALE-Sim export copied the activation's own height and width across.
SCALE-Sim's topology has no padding field and no batch field and this machine has
both, so the two tools were being charged for different amounts of arithmetic,
and every divergence figure would have carried that difference without naming it.
The extents are now derived from the output positions instead, so SCALE-Sim's own
output size formula produces exactly this layer's output count with the batch
folded into the row dimension, which is what the cost model of Section 5.5 does.

Two checks hold that in place and one of them can fail. `check_macs` asserts the
exported topology implies the MAC count this project charged.
`check_the_same_arithmetic` reconciles SCALE-Sim's **own** utilization figure
against that count, which closes the loop from the other side: the export
describes this program, and the tool agreed about what it was given. Without
those, a divergence figure could be two tools answering about two different
layers, and it would have a plausible size and no cause.

### The decomposition counted one effect twice

`dilated_stack` came out with a residual of minus 1838 cycles against named terms
of plus 1524 and minus 1410. A decomposition whose residual is the same order as
its largest term has counted something twice, and it had: the fragmentation term
was computed against the dilated topology, which does three times the multiplies,
so it absorbed the dilation approximation a second time. Every term except the
dilation one is now taken from the arithmetic matched run, and the residual is
zero on every cell.

**The residual being zero is not a result and the module says so.** The terms are
a partition of the difference, not a fit to it, so a nonzero residual would mean
cycles were lost between them. The check that can actually fail is
`check_the_same_arithmetic`.

### What the comparison found

D-0045, and it is the thing cross validation exists for: this project charges the
array's weight preload **once per instruction** and SCALE-Sim charges it **per
fold**. On `resnet_block`'s 3 by 3 convolution the two accounts differ by about a
factor of three. It is not fixed here. Retuning a cost model against an external
tool invalidates every ablation already recorded, and Section 16.5 states that
rule for ZigZag in the same words. P13 gets the reproduction.

### The prediction was mostly wrong

Direction wrong on five of seven models, all three magnitude bands wrong, both
rank fidelity figures wrong, the coverage floor on `lenet` wrong. What it got
right was the mechanism behind the widest positive gaps, the treatment of
pooling, and the existence of a fragmentation disagreement.

The entry was not edited. That is the whole of Section 17.8 and it is worth
saying plainly: a prediction written before the measurement, that turned out to
be mostly wrong, and that is answered as written, is more informative than a
prediction that was right, because the places it is wrong are where this project
learned something.

### The fp32 MAC coefficient fails the sanity check and is reported failing

49.286 pJ against a published 4.6 pJ for a multiply plus an add at 45 nm, a
factor of 10.71, where Section 16.4 asks for within an order of magnitude. The
cause is identifiable and is not this project: Aladdin's number is a synthesised
three stage pipelined unit at a 1 ns clock with its registers, and the published
figure is a combinational datapath. The scratchpad and DRAM coefficients both
pass.

The bound was not widened. The test pins the measured value so that it moving is
a failure, and separately asserts the ratio is still above ten so that
`docs/NUMBERS.md` going out of date is a failure too. And `docs/NUMBERS.md` says
what the overstatement means for every conclusion drawn from these numbers: at
the published coefficient the scratchpad would be the largest consumer on every
model in the suite, so nothing in this project may rest on the array being
dominant.

### Two smaller things worth recording

A DRAM byte count that is not a whole number of accesses raised, on the reasoning
that rounding must never invent or discard one. `dilated_stack` moves 5004 bytes,
because 1251 floats is 5004 bytes, and the refusal was reading a remainder as a
bug. A DRAM cannot fetch part of a word, so a partial access is paid in full and
the count rounds up.

And a coverage threshold failed the run on `lenet` at 0.9548, quoting the
prediction's own falsifier. The exporter is representing nothing it should not.
A covered layer's cycles are the later of its compute and the DMA that feeds it,
on both sides, and `lenet`'s matmuls are dominated by loading a 400 by 120 weight
matrix. The op fraction is 0.208 and is the figure the clause was reaching for.
The threshold went; both fractions and the explanation stayed.

### One flake, recorded because it will recur

The first re-record run died at cell 74 on the `--mlir-timing` cross check:
`NPUFuseBias` at 0.3000 ms against the instrumentation's 0.0843, a gap of 0.2157
against a bound of 0.2000. The machine was running SCALE-Sim in another process
at the time. Two subsequent runs on a quiet machine reported worst gaps of 0.1577
and 0.1177 ms and passed. The bound is D-0043's and is principled; it is also
sensitive to load, and the suite should not be run beside the external tools.

## 2026-09-03 D-0046: the phase was green only where the machine was special

The first CI run of this branch was red in three jobs. One cause, and it is one
this project has now met three times.

I installed two external tools on this machine and then, without deciding to,
wrote three things that assume they are there. A test of the **budget gate** and
a test of **rerun determinism** both drove the whole harness, so both invoked
Accelergy, so both died on `FileNotFoundError: 'accelergy'` in an image that has
never had it. A `# type: ignore[import-untyped]` on the `scalesim` import was
correct here and wrong there **twice**: the error that fires without the package
is `import-not-found`, which that code does not cover, and `warn_unused_ignores`
then reports the ignore itself. And the coverage job was the same two tests
again.

**None of it was visible locally, and that is the whole shape.** D-0032 was three
copies of a tool lookup where one failed and two skipped. D-0040 was seven tests
marked slow that CI had never run. This is both at once: tests that could only
pass where the author's machine was special, and no mechanism anywhere to say
which environments are supposed to have the tools.

### The fix is a policy, not three patches

`test/Python/tools.py` already owns this project's answer to "the tool is not
here": **skip when nobody promised it, fail when somebody did.** That file now
carries the same rule for the external tools, under `NPU_EXTERNAL_TOOLS`. A tool
counts as reachable only when the module imports **and** its binary is on
`PATH`, because Accelergy is driven as a subprocess and an importable package
with no binary is a tool this project cannot actually run. Reporting that as
present is how the failure moved from a readable skip to a `FileNotFoundError`
in the middle of a benchmark.

The two harness tests now pass `--skip-external`, which is Section 16.4's opt out
and exists for exactly this. What that gives up is the determinism of the P11
fields, so it is recovered rather than lost:
`test_a_rerun_reproduces_the_external_fields_too` runs the same comparison with
those fields included and is guarded by the policy above. And because two tests
now depend on a flag, the flag got its own contract test: the fields are present
and null, every reason names `--skip-external`, and `values_of` still refuses
them. A flag two tests rely on and nobody checks is the next entry in this file.

mypy gets a per module `ignore_missing_imports` override for `scalesim` and the
line level ignore goes. **No global strictness setting moved**, which was the
constraint worth keeping: the honest fix for an import that resolves in one
environment and not the other is to say so once about that module, not to relax
what the rest of the project is checked against. The first version of the
override also listed `scalesim.*`, `accelergy` and `accelergy.*` on the reasoning
that the neighbours would need it too, and `warn_unused_configs` reported all
three as unused sections. It is one module now, which is that setting doing its
job.

### Rehearsing it, which is the part that makes this finished

A defect found by an environment I cannot run is only fixed when I can run that
environment. A meta path finder that refuses `scalesim` and `accelergy`, plus a
`PATH` without the venv's `bin`, reproduces both observable facts of the CI
image. mypy needs its own reproduction because it resolves imports statically
rather than at runtime, and `--python-executable /usr/bin/python3` is what makes
it see what CI sees. Both reproduced the exact failures before anything was
changed, which is the only order in which a fix means anything.

After: **997 passed, 29 skipped, 0 failed** without the tools; **1008 passed, 18
skipped** with them; mypy clean in both; and with `NPU_EXTERNAL_TOOLS=1` set in
the tool free environment the guard **fails** naming the variable rather than
skipping, so the third branch of the policy is proven rather than asserted.

**And the coverage cluster was checked rather than assumed.** Python line
coverage without the tools was 91.5561 percent, the same figure as with them,
because `--cov=python/npu_frontend` measured the frontend package and the tool
driven code lives in `experiments/`. Nothing was hiding behind the two failures.
That measurement is also what made the next paragraph unavoidable.

**The standing lesson gains a line.** P10 left "whatever reads an external tool's
numbers has to carry that tool's precision". P11 added "and its failure modes".
This adds the one before both: **an environment that has a tool is not the
environment the project ships to**, and a suite that has only ever been green in
the richer one has not been tested.

## 2026-09-04 D-0047: the kernel was never parallel, and the test that proves it is bitwise stable was comparing two serial runs

**This phase was going to be a measurement and it turned out to be a repair.**
P12's brief is to prove the sweep line's growth, parallelise the convolution
kernel and confirm the suite runtime, with the whole thing numerically inert. The
convolution kernel had a `#pragma omp parallel for collapse(2)` in it since P7,
`find_package(OpenMP)` had been succeeding since P7, and the configure log had
been saying "the convolution kernel parallelises over the batch and output
channel dimensions" on every configure since P7. None of it was true.

### How it was found, which is the part worth copying

The first thing this phase did was measure, before changing anything. Seven
models, one thread against twenty eight, best of three:

```
model                     1t s     28t s   speedup
conv_bn_relu_stack      0.0035   0.0034      1.03
depthwise_separable     0.0016   0.0017      0.99
dilated_stack           0.0029   0.0029      1.02
inception_block         0.0035   0.0034      1.01
lenet                   0.0227   0.0231      0.98
lenet_batched           0.0847   0.0857      0.99
resnet_block            0.0045   0.0044      1.03
```

**A table of ones is exactly what small models look like**, and these models are
small: the largest is a batch of four LeNets and the whole simulation is eighty
five milliseconds. The tempting reading was there and it was wrong. What made the
difference was asking the machine a question with a yes or no answer instead:

```
$ /usr/bin/time -v ./build/bin/npu-sim lenet_batched.nbin ...
        Percent of CPU this job got: 98%
```

Ninety eight percent, with `OMP_NUM_THREADS=28`. A parallel region that finds no
work still costs more than one CPU somewhere. This was one CPU exactly, which is
not a small model, it is no parallelism.

```
$ nm -C build/lib/Simulator/CMakeFiles/obj.NPUSimulator.dir/Kernels.cpp.o \
    | grep -ci 'GOMP\|omp_'
0
$ ldd build/bin/npu-sim | grep -c gomp
0
$ grep -A4 'Kernels.cpp.o: CXX' build/build.ninja | grep -c fopenmp
0
$ grep -A4 'DeterminismTest.cpp.o: CXX' build/build.ninja | grep -c fopenmp
1
```

The last two lines are the defect. `-fopenmp` reached the **test** and never
reached the **kernel**.

### What was wrong

`add_mlir_library` compiles a library's sources in an object library named
`obj.<name>` and then assembles the library from the objects.
`lib/Simulator/CMakeLists.txt` had exactly one piece of OpenMP wiring:

```cmake
target_link_libraries(NPUSimulator PUBLIC OpenMP::OpenMP_CXX)
```

A usage requirement attached to `NPUSimulator` propagates to everything that
links `NPUSimulator`. It does not propagate to `obj.NPUSimulator`, which is a
different target and is where the four sources actually compile. So the imported
target's `-fopenmp` landed on `npu-sim`, on `NPUSimulatorTests`, on every
consumer, and on none of the kernels. `#ifdef _OPENMP` in `Kernels.cpp` was false
in every build in every environment for three phases.

**The link half worked and hid the compile half.** `NPUSimulatorTests` links
libgomp, so `omp_get_max_threads()` in `DeterminismTest.cpp` returns 28 and
`omp_set_num_threads` succeeds, and both do exactly what they are asked. They are
asked about a process that has an OpenMP runtime, which it does. Nobody asked
about the kernel.

`npu-sim` did **not** link libgomp, and that is the one place the fault was
visible from outside without a disassembler: the linker's `--as-needed` dropped a
library nothing referenced. It looked like a fact about npu-sim rather than a
fact about the kernels, and nothing was reading it.

### What it cost, which is worse than the missing speedup

`unittests/Simulator/DeterminismTest.cpp` is Section 10.3's requirement in a
test: the same input under one thread and under the maximum thread count must
produce bitwise equal output buffers. It ran two single threaded runs and
compared them. **It passed for three phases while asserting nothing.**

Its own comment header says, about the case where OpenMP is absent, that "a test
that silently becomes vacuous is worse than no test". The file was right and the
mechanism it named was not the one that got it. It guarded the case where CMake
cannot find OpenMP, which is loud, and it had no guard at all for the case where
CMake finds OpenMP and the flag does not arrive, which is silent.

`docs/PHASE_STATE.md` at P11 recorded that the determinism assertion "asserts at
full strength everywhere now, since the image has OpenMP". The CI image does have
OpenMP. The kernels did not.

### The fix, and why the third part is the one that matters

1. **`add_compile_options` at directory scope**, which is where
   `-Werror=switch` in the same file already lives for exactly this reason: a
   directory scope option applies to every target created after it, object
   library included. `separate_arguments` first, because `OpenMP_CXX_FLAGS` is
   one string and is more than one flag on some compilers. The
   `target_link_libraries` line stays; putting the runtime on a consumer's link
   line is a different job and this project needed both all along.
2. **`nbin::kernelsUseOpenMP()` and `nbin::kernelThreadCount()`**, defined in
   `Kernels.cpp`, declared in the public header, and exposed on a command line as
   `npu-sim --kernel-info`. They answer for the translation unit that has the
   parallel region in it. That is the question no caller could previously ask,
   because `_OPENMP` is a property of a translation unit and every unit that
   asked was answering correctly about itself.
3. **`Determinism.TheKernelsAgreeWithThisTestAboutOpenMP`**, which compares this
   test's `_OPENMP` against the kernels' answer and fails when they differ. The
   rehearsal is below and it is the reason this defect cannot recur silently.

### The rehearsal, with the prediction written first

**Predicted:** removing the two new lines from `lib/Simulator/CMakeLists.txt`
turns the new test red naming the object library, and leaves the two beneath it
**green**, because green is what they were in exactly this state for three
phases.

**Result:** exactly that.

```
[  FAILED  ] Determinism.TheKernelsAgreeWithThisTestAboutOpenMP
  Value of: nbin::kernelsUseOpenMP()
    Actual: false
  Expected: true
  this test was compiled with OpenMP and lib/Simulator/Kernels.cpp was not ...
[       OK ] Determinism.OneThreadAndMaxThreadsAgreeBitwise
[       OK ] Determinism.TheCycleCountDoesNotDependOnTheThreadCount
[          ] OpenMP is on and reports 28 threads available, and the kernels report 1.
```

The last line is the whole defect in one sentence, printed by the test that could
not see it. `npu-sim --kernel-info` says `kernel openmp: no` in the same tree.

### The second fault, which did not exist until the first was fixed

With the kernel finally parallel, five of the seven models ran **slower than
serial** at twenty eight threads:

```
model                  1t s    28t s   x28    (uncapped team)
conv_bn_relu_stack   0.0035   0.0094  0.36
depthwise_separable  0.0016   0.0113  0.14
dilated_stack        0.0029   0.0098  0.30
inception_block      0.0034   0.0175  0.19
lenet                0.0224   0.0186  1.20
lenet_batched        0.0847   0.0301  2.84
resnet_block         0.0045   0.0128  0.35
```

Seven times slower on `depthwise_separable`. The collapsed loop has
`batch * outputChannels` iterations; that model's two convolutions are depthwise
at batch 1, so they have **eight and sixteen** iterations and were being handed
twenty eight threads each. Every thread past the iteration count has nothing to
run and still arrives at the region's entry and its closing barrier, and on this
host that barrier across twenty eight logical processors of two different kinds
costs a few milliseconds. A few milliseconds against a simulation whose whole
arithmetic is a fraction of one.

**The cap is not a heuristic and carries no tuned constant.**
`num_threads(min(batch * outputChannels, omp_get_max_threads()))` with
`if (teamSize > 1)`. It is the number of independent output tiles the instruction
has, which is a fact about the instruction rather than about the machine, and a
threshold measured in milliseconds on a 14700K would have been the opposite kind
of thing. Neither clause can move a bit: neither changes which iterations exist,
what any one of them computes, or the order of the reductions inside it.

With the cap:

```
model                  1t s     2t s     4t s     8t s    28t s   x28   bytes
conv_bn_relu_stack   0.0035   0.0023   0.0017   0.0015   0.0015  2.36   equal
depthwise_separable  0.0016   0.0014   0.0013   0.0015   0.0019  0.86   equal
dilated_stack        0.0029   0.0021   0.0016   0.0014   0.0014  2.07   equal
inception_block      0.0034   0.0023   0.0021   0.0020   0.0019  1.77   equal
lenet                0.0233   0.0139   0.0096   0.0072   0.0074  3.17   equal
lenet_batched        0.0902   0.0511   0.0322   0.0251   0.0319  2.83   equal
resnet_block         0.0045   0.0028   0.0021   0.0018   0.0017  2.70   equal
```

**0.86 to 3.17 times, geometric mean 2.10**, and byte identical output at every
thread count on every model. `depthwise_separable` is still below one and it is
reported rather than tuned away: its whole simulation is 12800 multiply
accumulates inside a process that takes longer than that to start, and a work
threshold that fixed a three tenths of a millisecond row would be the tuned
constant the cap exists to avoid.

### Why this phase was the one that found it

Because it is the first phase whose job was to **measure** the parallelism rather
than to have it. P7 wrote the pragma and the test, both correct. P8 through P11
ran the test, which passed. Nothing between P7 and P12 had a reason to ask how
fast the simulator was, so nothing did, so the one observable that would have
disagreed was never observed.

The lesson goes on the pile with D-0040 through D-0043, and it is the same shape
a fourth time: **a value arrived through a channel that loses information, and
the code treated it as though it had not.** Here the value is "was this compiled
with OpenMP", the channel is CMake's distinction between a target and the object
library it is built from, and the two readers of that value never compared notes.
What is new is where it happened. The previous four were in scripts and tests.
This one was in the build, which is the layer everything else takes on trust, and
the only reason it surfaced at all is that somebody timed something.

## 2026-09-04 Phase P12: the allocator's growth, fitted, at the sizes the gate names

### The axis was wrong and the numbers were right

Section 13.1 asks for a compile time benchmark "at sizes 500, 1000, 2000, and
5000", and the P12 gate repeats it as "500, 1000, 2000, and 5000 **buffers**".
`experiments/compile_time_benchmark.py` has been committed since P5 and read its
`--sizes` as operation counts. The chain it generates allocates one buffer per
two operations, so the committed P5 curve was measured at **249, 499, 999 and
2499 buffers** under a table whose first column said 500, 1000, 2000 and 5000.

The P5 measurement was not wrong about anything it claimed; the exponent it
reported is the exponent of the curve it measured, and a growth exponent is a
slope, so relabelling the axis by a constant factor of two does not move it. What
was wrong was the label. `--size-unit operations` keeps the P5 table reproducible
from this script, because a correction that made an earlier measurement
irreproducible would be a second fault rather than a fix for the first.

### The curve, at the gate's sizes

```
  size     ops   buffers     pass s    total s     step   residual
   500    1002       500     0.0047     0.0209             +0.0377
  1000    2002      1000     0.0094     0.0370     1.00    -0.0343
  2000    4002      2000     0.0202     0.0696     1.10    -0.0344
  5000   10002      5000     0.0593     0.1750     1.18    +0.0311
```

Best of five per size, on the 14700K under WSL2, in an assertions enabled build.

- **Fitted growth exponent 1.1038**, r squared 0.9987, worst residual +0.0377 in
  log space.
- **References at these exact sizes**: n is 1.0000, n log n is **1.1365**, n
  squared is 2.0000.
- **The ceiling is 1.5683**, the midpoint between the n log n reference and the
  quadratic one.

**The fit is below the n log n reference**, which is the strongest form of "met"
this clause has: O is an upper bound, so growing more slowly than n log n is not
a failure, and the check is one sided for that reason.

### What a fitted exponent is worth here, and what it is not

Three things about that number, and the third is the one a reader should hold on
to.

**It is fitted over the whole curve rather than stepped between adjacent rows.**
A step is one number out of two measurements and inherits both of their noise.
The steps above rise from 1.00 to 1.18 and the fit is 1.10 with a residual
pattern that is convex, low in the middle and high at the ends, which is the
shape a genuinely superlinear term leaves. The residuals are printed per point
because an r squared of 0.9987 would otherwise let a reader believe the curve is
a power law, and it is not exactly one.

**"Consistent with O(n log n)" is a comparison against arithmetic done at these
sizes.** The effective exponent of `n log n` is not a constant: it is 1.1365 over
500 to 5000 and smaller a decade up, and a check written against a figure from
the wrong decade is a check written against nothing. The three references are
computed by the same least squares over the same four sizes, and the base of the
logarithm does not matter, because changing it multiplies every value by a
constant and moves the intercept rather than the slope. Both are asserted in
`test/Python/test_compile_time_benchmark.py`.

**A whole pass measurement cannot isolate the sweep line, and this one does not
claim to.** `NPUAllocateScratchpad` is liveness, then the sweep line, then offset
assignment, and P5 established that the linear liveness term dominates at every
size measured while the genuinely quadratic offset assignment scan does not. So
the exponent above is the pass' exponent. What it can do is exactly what Section
13.1 asks a curve at four sizes to do: separate the sweep line from the naive
nested formulation, which is O(instructions times buffers) recomputed inside the
spill loop and would sit near 2. It does that with 0.46 of margin, which is why
the ceiling is placed between the two hypotheses and not at either of them. The
sweep line's **correctness** is held elsewhere, by the property test in
`AllocatorTest.cpp` against a brute force recomputation; between the two the
claim is covered from both directions, and neither one of them alone is a proof
of a complexity class and this file does not call either one that.

### The suite, re-measured on a quiet machine

**175 cells, 3.43 minutes, 1.17 seconds per cell**, against a budget of 90
minutes. It was 1.27 seconds at P11 with the same external tools running inside
the same suite, so the factor in hand went from twenty four to twenty six. The
difference is the kernel and nothing else.

**Serialised, with nothing else running, and that is a requirement rather than
tidiness.** P11's handoff recorded that its first re-record died at cell 74 on
the `--mlir-timing` cross check with a gap of 0.2157 ms against a bound of 0.2000
while SCALE-Sim was running in another process, and that D-0043's bound is
principled **and** load sensitive. This phase makes the machine busier by design,
so every measurement run here was taken alone.

**The worst gap this run was 0.1856 ms against the 0.2000 bound.** That is inside
it and it is closer to it than P11's two quiet runs, which measured 0.1577 and
0.1177. One run is not a trend and this is not being reported as one; it is being
reported because a margin that narrowed from 0.042 ms to 0.014 ms while this
phase was putting twenty eight threads into the same machine is the kind of
coincidence that should be written down before somebody meets it as a red run.
The compile and the simulation are separate processes and run in sequence within
a cell, so there is no mechanism here that ought to couple them; that is an
argument and not a measurement, and P13 has the next data point.

### The inertness proof

**A diff of files, not a claim about them.** The 175 committed cells were copied
before the run and compared field by field after it.

```
cells compared:  175
leaf fields:     95614

moved, and permitted to:
  ci95_high_ms   1813    ci95_low_ms   1813
  iqr_ms         1813    median_ms     1813
  content_hash    175    git_sha        175    timestamp   175

MOVED AND FORBIDDEN: 0
```

Seven field names moved out of 95614 leaves, and every one is a wall clock or a
provenance record. The four `_ms` fields are the timing object Section 16.1
requires, on 1813 pass instances. `n_trials`, in the same object, did not move.
`content_hash` is a sha256 over the compiler sources and the cost model
constants, so it **had** to move, and it moving while everything underneath it
holds still is the claim rather than a counterexample to it.

Nothing else moved. Not a cycle count, a DRAM byte read or written, a scratchpad
element count, an instruction count, a MAC count, an effective MAC count, a
utilization, a delta, an overlap fraction, an energy figure, an area figure, a
roofline verdict or a SCALE-Sim cycle. **All 21 golden tensors are byte
identical**, and `git status` on `test/baseline/golden` reporting nothing is the
shortest way to see it.

**That claim would have been true at P11 for an uninteresting reason.** The
kernel was serial before and after, so a comparison across P11's re-record was
comparing two serial runs, in the same way the determinism test was. It is worth
something here because the convolution really did go parallel between the
recorded numbers and these ones. D-0047 is what makes the P12 inertness statement
a measurement instead of a tautology.

The three external tools were re-run against the new cells before the baseline
was recorded and none of them moved: the roofline still finds every cell at or
above its bound with the same tightest layer at 0.0006 headroom, SCALE-Sim still
reports -87.14 percent as its worst whole model divergence at coverage 0.711, and
Accelergy still reports 49.2860 pJ per MAC.

### Proof of failure, for the two new gates

Both were driven to their failure branches rather than argued about.

**The reduction moved into the parallel region**, which is the fault Section 10.3
forbids by name. The outer pragma was removed and
`#pragma omp parallel for reduction(+ : accumulator)` put on the input channel
loop, which is the shortest way to write the mistake somebody would actually
make. `experiments/kernel_threads.py` reported **DIFFER on all seven models** and
exited **1**; `Determinism.OneThreadAndMaxThreadsAgreeBitwise` went red in the
same tree. Both gates see it, which is what a second gate is for. Restored, tree
clean.

**`compile_time_benchmark.py --check`** exits 1 with one size, naming what to do
about it, and 1 when the fit reaches the ceiling. The ceiling branch is driven in
`test/Python/test_compile_time_benchmark.py` rather than on the command line,
because making the real allocator quadratic is not a fault injection, it is a
different program; the test hands the same function a synthetic quadratic curve
and asserts it fails, and a synthetic n log n curve and asserts it passes. That
test runs in every CI job that runs pytest, so the **discrimination** is checked
everywhere even though the **measurement** is not.

### No CI step was activated, and the trigger is written down

The growth benchmark is a wall clock measurement and the runner pool is
heterogeneous. A fitted exponent is a slope within one run on one host, so it is
not the forbidden comparison of a wall clock across hosts, and gating it in CI
would be defensible. It is still not being switched on here, for two reasons and
against one.

- The P12 gate asks for the exponent to be **reported** and consistent, and it is
  reported, with `--check` runnable and run, in the verification matrix.
- A four vCPU shared runner measuring a five millisecond pass at the smallest
  size has a noise floor this developer machine does not, and a gate that goes
  red for a reason nobody can act on is worse than no gate. Section 19.0's rule
  is that silence and success must not look alike; a flaky gate breaks the same
  rule from the other side, because a red nobody believes is a red nobody reads.
- Against: P13 adds tiling, and the P5 entry already predicted that "if P13's
  tiling pass makes functions an order of magnitude longer, this benchmark is
  already committed and will say so".

**The trigger is P13.** When tiling lands and the functions get longer, the
crossover with the quadratic offset assignment scan moves toward the measured
range, and that is the phase where a gate on this curve starts being able to
catch something. Switch it on then, under `pull_request` and `push` to `phase/**`
like every other step, and rehearse it red first by asking for `--sizes 500`,
which is the branch with no fit.

`experiments/kernel_threads.py` is not a CI step either, and the reason is
different: its gate is the byte comparison, and the byte comparison already runs
in CI as `Determinism.OneThreadAndMaxThreadsAgreeBitwise`, in process, on a
synthetic convolution, **at full strength for the first time** now that the
kernels compile with OpenMP. The script's contribution over that is the seven
real models, which is worth a nightly rather than a per push step. Trigger: the
first phase that changes the convolution kernel's loop nest, which is P13's
tiling or P14's integer kernels.

## 2026-09-04 Phase P13: the defect that was handed forward twice did not exist

### The brief, and why it changed in the first hour

P13 was briefed to fix D-0045 under the full declare then re-record governance:
an entry in `docs/BREAKING_CHANGES.md` in its own commit, the `CostModel.h`
change with its Python mirror, the divergence terms re-measured, a baseline
re-record in its own commit, and the pre-registered band of
`p11-scalesim-divergence.md` re-versioned against the new constants because
Section 16.3 requires it. Every one of those steps is conditional on a charge
moving, and none of them ran, because the charge is already what D-0045 says it
is not.

**The practice that found it is D-0047's, applied to D-0047's own successor
phase**: measure the thing before changing it. The difference here is that the
measurement took six lines of arithmetic rather than `nm` on an object file.

### The arithmetic

D-0045 says `gemmCharge` "computes `delta = m / (m + kWeightPreloadCycles)`
**once per instruction** and applies it to every tile, so the sixteen cycle
pipeline fill is amortised across the whole layer no matter how many times the
array is actually refilled". The premise is true. The conclusion does not follow
from it, and that is why the claim survived somebody reading the code: the line
it describes is exactly the line that is there.

`FrozenConstants.TheCostModelsNumbers` already asserts that the f32 peak is the
array's area, `kPeakMacsPerCycleF32 == kArrayDim * kArrayDim`. So for any tile,
whole or partial, `utilization * peak` is exactly `tileRows * tileColumns`, and
the tile's charge reduces:

```
tileMacs / (utilization * delta * peak)
    = (m * rows * columns) / (rows * columns * delta)
    = m / delta
    = m + kWeightPreloadCycles
```

With `T` folds the instruction is charged `T * (m + kWeightPreloadCycles)`. That
is the fill counted `T` times, once per refill, which is what a weight
stationary array does and what SCALE-Sim charges. **Applying the same fraction
to every tile is not the same operation as counting the fill once**, and the
entry moved from the first to the second in one sentence.

Checked numerically as well, over every combination of `m` in
{1, 2, 7, 16, 64, 196, 1024}, `k` in {1, 8, 16, 17, 72, 144, 256} and `n` in
{1, 6, 8, 16, 17, 120, 256}. **343 shapes, and the charge equals the explicit per
fold accounting on all 343.** It differs from the once per instruction
accounting on every shape with more than one fold, by exactly
`(folds - 1) * kWeightPreloadCycles`. On D-0045's own `72 by 8` weight matrix at
`m = 64`, five folds, that is 400 cycles against 336.

### The reproduction does not reproduce either, and the reason is the budget

D-0045 names `resnet_block-O2-default-n1-fp32-normal`, layer `node_conv2d`, and
quotes SCALE-Sim at **1465 cycles, overall utilization 0.098**. The committed
result for that cell and that layer says something else, and has since P11:

```
                                          scalesim   utilization   stalls
resnet_block-O2-default-n1  node_conv2d        549        0.2623        0
resnet_block-O2-tight-n1    node_conv2d       1465        0.0983      916
```

**1465 is the same layer at the tight budget, and 1465 minus 916 is 549.** The
entry crossed a tight budget SCALE-Sim reading with a default budget analytical
one. Both pairs are internally consistent, which is what made the mistake
invisible: `36864 / (1465 * 256)` is 0.0983 and `36864 / (549 * 256)` is 0.2623,
so each pair reconciles against the same MAC count and `check_the_same_arithmetic`
passes on both.

This project's own 478 is a **DMA bound** figure rather than a compute one. The
layer's `analytical_compute_cycles` is 404, of which 400 is the array and 4 is
the issue overhead; 478 is what the layer costs on the port that binds it, which
at the default budget is the transfer. So the entry compared 478 cycles of mostly
DMA against 1465 cycles of which 916 is SCALE-Sim waiting on memory, and
attributed the whole difference to the weight preload.

The 916 is not one layer's anomaly. Across the 550 layer rows of the committed
suite, **66 carry SCALE-Sim stall cycles and every one of the 66 is a tight
budget cell**; the 308 default budget rows carry none at all. Their median
divergence is -72.42 percent against +11.59 percent for the 484 that do not
stall, and the suite's total stall is 107206 cycles.

### What this says about the decomposition, which is the part worth carrying

The stall term enters `decompose()` **twice, with opposite signs**.
`array_fragmentation` is `analytical_compute - (matched_total - stalls)`, so the
stalls enter it positively; `double_buffering` is
`max(0, dma - compute) - stalls`, so they enter it negatively. They cancel in the
total, exactly, by construction.

That is worth stating beside the near cancellation the P11 report leads with.
`docs/NUMBERS.md` records double buffering at +442289 and array fragmentation at
-435825 and calls the near equality "the single most useful thing this comparison
produced". It is still a real finding, and the sign structure is part of it: the
cancellation is partly a property of how the two terms are written and not only
of the physics. Neither term is wrong. Both subtract the same stall count so that
memory time is charged once rather than twice, which is the double count the
first version of `decompose` made and its comment records.

**The stalls are not the size of either term.** 107206 against 442289 and 435825
is under a quarter, so removing them would not collapse either column. What they
are is the whole of the tight budget cells' extra divergence, and they are the
reason a layer's gap looks like a factor of three at one budget and 1.36 at the
other while the analytical charge does not move at all.

### What is still open, and it is the question D-0045 was reaching for

The two tools do disagree about the compute time of the same MAC count, with the
stalls already removed on SCALE-Sim's side. The widest rows:

```
model               layer          macs    this project   SCALE-Sim   ratio
dilated_stack       conv1          5670           140.0        1211    8.65
dilated_stack       conv0         36036           481.0        3672    7.63
inception_block     node_conv2d_2 25600          1044.0        6407    6.14
conv_bn_relu_stack  conv1         36864           404.0        1465    3.63
inception_block     node_conv2d    2048           473.0         109    0.23
```

The last row is the other direction and is the 1 by 1 convolution the P11
prediction got right about the mechanism: this project charges 4.34 times what
SCALE-Sim does there. The dilation approximation already has its own term and its
own second SCALE-Sim run at the true tap extent, so it is accounted for
separately and is not the answer to the `dilated_stack` rows either.

**Whatever the mechanism is, it is not the weight preload**, because both tools
charge that once per fold. The next phase to look at it should start by measuring
the charge rather than by reading it, which is the whole of what this session
adds to the question.

### The two assertions, and why the frozen constants test could not have caught it

`FrozenConstants.TheCostModelsNumbers` pins `kWeightPreloadCycles` at 16.0 and
says nothing about where the 16 is charged. **The accounting was never under any
assertion at all**, which is why a claim that contradicted it could stand for two
phases in the file that exists to be the audit trail.

`CostModel.TheWeightPreloadIsChargedOncePerFold` and
`test_the_weight_preload_is_charged_once_per_fold` assert the per fold accounting
**and assert it apart from the once per instruction accounting**. The second half
is the one that matters: the two accountings agree whenever there is exactly one
fold, and every shape small enough to check by hand has exactly one fold. A test
that only asserted the right answer would pass against the wrong model on every
example a reader would think to write down.

### The rehearsal, prediction written first

*Predicted:* pull `delta` out of the per tile divisor and add
`kWeightPreloadCycles` once at the end of `gemmCharge`, which is the model
D-0045 describes, and the new test goes red on the four multi fold cases while
`FrozenConstants.TheCostModelsNumbers` stays **green**, because no constant
moved.

*Result:* exactly that. The test named each shape and printed the difference:
16 cycles on `64 by 32 by 16`, 16 on `196 by 27 by 6`, 64 on D-0045's
`64 by 72 by 8`, and 2032 on the `16 by 256 by 120` tail of a fully connected
layer, each of them `(folds - 1) * 16`. The two single fold cases stayed green,
which is the reason the discriminating assertion is there.

`test_the_mirror_reproduces_the_machines_own_numbers` went red in the same tree,
because the machine moved and the Python mirror did not. **The mirror's own copy
of the per fold assertion stayed green**, since it tests the mirror rather than
the machine, and that asymmetry is worth recording: the mirror against machine
test is what couples the two, and neither per fold assertion alone would have
noticed a change made on only one side. Restored, tree clean.

### The halo arithmetic P1 declined to write

Section 7.2 has `TilingInterface` implemented at P1 and consumed at P13 so that
an interface bug and a policy bug cannot be mistaken for each other. P1 wrote the
introspection half for every operation and the generation half for the
elementwise ones, and returned failure on the windowed ones with a comment saying
the halo arithmetic belonged with the phase that would exercise it, because a
wrong tile is worse than no tile.

That arithmetic is now here, for the convolution, both pools and the matmul,
**over the parallel dimensions only**. It landed before the pass that consumes
it, which is the order this phase's commits are in.

**Section 13.2's restriction lives in the interface rather than in the pass.**
The interface is what knows whether a tile of the domain is expressible; a pass
that had to know it would be a second copy of the same judgement. A tile that
splits the input channel, the kernel window or a matmul's inner dimension is
declined, because under fp32 addition is not associative and re associating the
accumulation moves every golden file. Declining is a result rather than a
failure and the fallback is the allocator's spilling, which is Section 13.2's own
wording.

**The exactness property is asserted rather than described**, and it is what lets
the P13 gate ask for goldens byte identical rather than for a tolerance. For
every output position of every tile, the window touches the same input positions
it touched untiled, and the positions lying outside the input are the same ones.
The second half is the one an average pool depends on: it divides by the number
of elements that actually contributed rather than by the window area, so a tile
that turned a real element into a padded one would move a divisor rather than
only a sum. `Conv2DEveryTileReadsTheSamePositionsAsTheWhole` checks both over
five window shapes, every tile size that divides the output and every offset,
and it reads the slice offset off the operation the model built rather than
deriving it from the pads the model reported, so the two halves of the model have
to agree with each other rather than each with itself.

**One assertion moved with the level and one lifetime bug was found by the
harness.** `WindowedTileGenerationIsDeclinedRatherThanGuessed` asked for every
domain extent to be one, which splits the reduction as well as the parallel
dimensions, so it would have gone on passing against the new model for a reason
it did not state. It is rewritten rather than deleted, and both halves are now
asserted. Separately, the sweep parses five modules in one test and the first
version kept a tile alive across a reparse, which destroys values that still have
uses; MLIR asserted on it immediately, which is the kind of harness failure worth
having.

### ZigZag, installed and wired but not yet used

Section 16.5 blocks the cross check on an install, so it was started before
anything else in the phase, as Section 23 has the project do for P11's tools.
`zigzag-dse` 3.8.5, which imports as `zigzag`, four seconds of wall clock against
the two minutes P11's six installs took. Nothing in `requirements-lock.txt`
moved: seven pins resolved as already satisfied and five packages arrived that no
committed result was measured under and nothing in this repository imports.

**Section 16.5 asks for the 3.11 floor to be reconciled with the recorded build
environment, and it resolves the other way from the one that section
anticipates.** This environment is 3.14.4, which is above the floor rather than
below it, so there is nothing to reconcile: the wheel is `py3-none-any` and
installed with no build step of its own. The floor `zigzag-dse` sets is the
reason `requires-python` has said 3.11 since P0, and this is the first phase in
which the tool that set it is present. The other trap Section 16.5 names, that
`pip install timeloop` fetches an unrelated periodic task scheduling library, is
not one this project can fall into: it installs no Timeloop at all.

It goes in `EXTERNAL_TOOLS` rather than beside it, so every consumer of that
table follows with no further edits. That is D-0046's fix used rather than worked
around. `test_the_real_table_is_the_two_tools_this_project_installs` went red on
the addition, which is what it is for.

**The CI assertion was widened and rehearsed four ways with the prediction
written first.** This machine, all three present: exits 1 naming `scalesim`. The
CI shape, all three absent: exits 0. Only ZigZag present: exits 1 naming
`zigzag`. And the fourth, which is the one that makes the change worth making:
the **old** step body against that third shape printed "confirmed absent" in an
image that has ZigZag in it. That is the silence Section 19.0 forbids, arriving
through the one tool the assertion did not name.

### One flake, observed once and not reproduced

`test_the_opt_out_records_a_null_and_a_reason` failed once during the first full
battery run of this session and has not failed since: green alone, green with its
own file, and green in two subsequent full suite runs at 1082 passed and 18
skipped. **It is recorded rather than dismissed**, because the test asserts
`run_benchmarks.main(...) == 0` and the harness returns 1 on a finding, and one
of the findings it can produce is D-0043's `--mlir-timing` cross check, whose
bound is principled and **load sensitive**. A full suite run is the heaviest load
this repository puts on the machine.

That is a hypothesis and not a measurement, because the failure text was not
captured; the battery script tailed three lines and the reason was above them.
**The lesson is the script's, and it is fixed by capturing the failure rather
than by rerunning until it is green.** P12's handoff said to read a red at that
bound as the next data point rather than as noise, and this session cannot say
whether it was one. Recorded here so P14 can, and the flake governance of Section
17.9 at P15 is where a test that does this twice belongs.

## 2026-09-04 Phase P13: the tiling pass, and the flake that was a conditional bound

### What the pass is, and the one line that matters about it

`-npu-tile-to-scratchpad` is implemented and is in **no `-O` level**. It fires
only when an operation's working set exceeds the budget, enumerates the mapping
space exhaustively with capacity pruning, scores candidates on Section 5.5's two
port makespan through the simulator's own `gemmCharge` and `dmaCycles`, records
the chosen mapping on every tile, declines rather than splitting an fp32
reduction, and leaves no `scf` behind.

It is in no level because `-npu-lower-to-npuisa` cannot lower a tiled function.
Wiring it in would take every model in the suite from compiling to not compiling
at every budget tight enough to trigger it, so the ablatable set stays at eight
and Section 2's arithmetic stays where it is.

### The cost model moved house

`CostModel.cpp` is now `lib/CostModel`, built as `NPUCostModel`, which links
nothing. Section 5.5 says the one home "is also what the tiling pass scores
against, so the project has exactly one cost function rather than a modelled one
and a heuristic one that can disagree"; before this the only way for a pass to
reach `gemmCharge` was to link `NPUSimulator`, which would have put the machine,
its kernels, its memory and its OpenMP runtime on the link line of `npu-opt`.
**A compiler has no business linking a simulator**, which is the same argument
`lib/Simulator/CMakeLists.txt` already makes in the other direction about a
simulator linking MLIR. Its own directory rather than a second target beside the
simulator, because LLVM enforces one target per directory and discourages the
opt out for a reason this project agrees with.

### The tiles cannot be emitted as loops, and the reason is in the dialect

Section 13.2 describes the tiled loops as emitted with `scf` and then fully
unrolled inside the pass. The first version did exactly that, with
`scf::tileUsingSCF` and `loopUnrollFull`, and it failed at the first tile.

`tileUsingSCF` calls `getTiledImplementation` with the loop's **induction
variable** as the offset, because the tile has to be built once inside a body
that runs many times. **A convolution tile at a dynamic offset is not
representable in this dialect.** The first tile of an axis carries the leading
pad, the last carries the trailing one, the tiles between carry neither, and
`pads` is a static `DenseI64ArrayAttr`, so one loop body cannot stand for tiles
that disagree about it. The interface declines a non constant offset, which is
the refusal written at P13 with the halo arithmetic, and this is the other end of
it.

So the grid is walked at compile time and every tile is materialised at a
constant offset, which is what full unrolling produces anyway. **The observable
contract that description exists for is met exactly**: the tiles are fully
unrolled, no `scf` operation survives, the pass asserts that about its own
function, and the lit test asserts it from outside. What is not met is the
intermediate step, and it is not met because it cannot be.

That assertion earned its place immediately: the first failed run left an
`scf.for` behind, and the pass said so by name rather than letting the lowering
report something unrelated three passes later.

### Two bugs the tests caught, and the second is the interesting one

The pass printed a budget of 64 as `@`. Streaming a tablegen pass option into a
`Diagnostic` picks the character overload, and 64 is `@` in ASCII. It is D-0043's
shape in miniature, a value arriving through a channel that loses information,
and the diagnostic that told a reader the wrong number would have been the only
place anybody saw it. The fix is a plain `int64_t` copy with a comment saying
why it exists.

The second was in the search. The byte model computed a tile's input extent as
`(tile - 1) * stride + effectiveKernel` and did not clamp it to the input the
operation actually has. Under same padding a tile covering a whole axis was
therefore priced as reading **more rows than the axis contains**, because the
window runs off both edges and the padding is not fetched.

**That is not conservative in a safe direction.** It made the search believe
that not splitting an axis costs more memory than the whole operand does, which
pushed it to split axes it did not need to split and made `halo=cache` decline
budgets it could have met. With the clamp, the same convolution goes from eight
tiles at a makespan of 2988 cycles to four at 1704. The fix shares one helper
between the thing that decides whether a candidate fits and the thing that
decides whether it is good, so the two cannot disagree about what a tile is.

**It was found by a lit test asserting an exact choice rather than a property.**
A test that had checked only "it tiled" would have passed against both.

### The regret of the named baselines, which is now a number

On the eight channel convolution at a 2048 byte budget: exhaustive scores 1704,
`fixed` ties at 1704, `largest-fit` scores 1790. That is 5 percent, and it is
small on this shape rather than small in general; the point of keeping the two
baselines is that the exhaustive result has something to be compared against
rather than only asserted about.

### Section 13.3's third arm, as far as it goes honestly

The halo boolean is implemented and its limits are written into the pass
description rather than left to the report. `halo=recompute` allows the two
output spatial axes to be split, so adjacent tiles re-read the overlapping input
rows and the halo is paid for in DMA per tile. `halo=cache` refuses to split
them, so no halo is created and none is re-read.

**What `halo=cache` is not is a scratchpad resident halo carried from one tile
to the next.** That needs a transfer whose source is the previous tile's buffer
and a cost model term for a partially reused operand, and this machine has
neither. The boolean is the choice between **paying** the halo and **not
creating** one, which is the cheap version Section 13.3 asks for, and any
comparison reported from it has to say so.

The lit test makes the tradeoff a measurement: `halo=cache` tiles four ways at
2048 bytes and declines at 768, where `halo=recompute` splits the rows two at a
time and fits in 720. Not creating a halo costs the ability to shrink the input
at all, and the budget where that stops being affordable is a number.

### D-0049: the flake was a bound whose precondition is not checked

The single unexplained red from earlier in this phase was reproduced
deliberately: twenty four busy loops against twenty eight hardware threads, eight
runs, **one red**; three runs on the idle machine, none, on top of four clean
full suite runs earlier.

```
--mlir-timing reports Canonicalizer at 4.5000 ms and this project's
instrumentation at 0.4496 ms, a gap of 4.0504 ms against a bound of 2.3000 ms
```

**It is not the bound P12 asked P13 to watch**, and the distinction is the useful
part of the finding. `cross_check_against_mlir_timing` has two bounds pointing in
opposite directions. The **deficit** bound catches the instrumentation reading
above MLIR, is derived from the print quantum, and is D-0043's, whose margin
narrowed across 0.1577, 0.1177 and 0.1856 ms against 0.2000. This is the
**upper** bound, `half_ulp` plus fifty percent of MLIR's figure. Nothing here is
a fourth data point on the other one, and recording it as one would have put a
wrong number into the only place that number is tracked.

**The code already contains the argument for what is wrong.** The upper bound's
premise is that the gap *is* the instrumentation's own operation walk, and
`pass_stats.py` already refuses to check it under a traced interpreter, on the
stated grounds that a tracer stretches everything else inside MLIR's window so
the gap stops being the walk. A busy machine does the same thing for the same
reason: MLIR's timer is wall clock and brackets the whole pass, so time the
process spends descheduled lands inside MLIR's window and not inside this
project's. 4.5000 ms for a canonicalization this project measured at 0.4496 is
not a canonicalization that took four milliseconds.

**It is left open deliberately.** The fix is a precondition, not a wider bound:
measure the process's own CPU time against the wall clock and skip the upper
bound when the process did not have the processor, exactly as it is already
skipped under a tracer, with the deficit bound left active because its premise
survives either way. `TIMING_GAP_FRACTION` must not move to a number chosen to
make a run green, which is the rule this project already applies to D-0043's
bound and which applies here for the same reason.

**Where it matters is CI rather than here.** The test carries `slow`, CI's
`pytest slow cells` step runs slow tests, and the runners are shared four vCPU
machines. A developer machine with nothing on it is the least likely place for
this to fire, which is D-0037 and D-0040's shape a third time: a check whose
behaviour depends on the machine, validated on the machine where it behaves.

**The cost of nearly losing it is worth recording.** The first observation went
into a battery script that tailed three lines of output, so the message was gone
before anybody read it and the session recorded the flake as unexplained. What
turned it into an entry was capturing the whole failure, and the price of not
doing that the first time was running everything again.

### What tiling is waiting on, stated so it is not rediscovered

`-npu-lower-to-npuisa` has no pattern for `tensor.extract_slice` or
`tensor.insert_slice`, so a tiled function does not lower. That is the smaller of
the two changes.

The larger one decides whether tiling is worth anything. The conversion loads
each DRAM function argument into the scratchpad **once, whole**, and records it
so every consumer reads the same resident buffer. Under that arrangement a tiled
program's slices are views of buffers that are already resident: tiling would
split the compute instruction and leave the scratchpad footprint exactly where it
was, and the ablation row would show instructions moving and cycles moving and
pressure not moving at all. For tiling to relieve pressure the **slice** has to
be what enters the scratchpad, which is consistent with Section 8's count of one
load per DRAM value entering it, since under tiling the values are the slices.
It is a real change to the conversion and to `dma-boundaries.mlir`, and it is
where P13 continues.

## 2026-09-05 Phase P13: layout assignment answers NCHW, and the answer is a ratio between two constants

### What the pass is

`-npu-assign-layout` is implemented and is in **no `-O` level**, alongside
tiling and double buffering, for the reason the pass list gives: putting the
three in is one commit, because that is where the cell count moves and Section
2's arithmetic is re-derived, and doing that three times would leave two
intermediate states nothing will ever run again.

It has three parts. It **scores** the layout question for every rank 4
operation and counts the answer in `kept-nchw`. It **folds** an inverse
transpose pair into the value it permuted, which is the half Section 12 names
as the thing without which the pass only ever adds instructions. And it
**sinks** a transpose past a relu, which is what lets the fold reach a pair the
graph did not write adjacent.

### The answer is NCHW everywhere, and it is not close

Section 5.5 charges layout in exactly one place, the non unit innermost stride
penalty on a transfer, at `kDmaStridedElementCycles = 0.5` cycles per element.
Section 5.5 also fixes how a layout reaches that term: an NHWC tensor is
materialised below the tensor level as a buffer at **NCHW extents carrying
permuted strides**, so its innermost stride is the channel count and every
transfer of it is charged the penalty, while an NCHW tensor is contiguous and is
charged nothing.

The only alternative to paying that penalty is to perform the permutation, and a
permutation is one elementwise pass at `1 / kElementwiseLaneWidth = 0.0625`
cycles per element. So **performing the permutation is eight times cheaper than
moving the same data strided**, and it is a ratio rather than a threshold: a
transfer's other two terms, the bytes and the fixed descriptor cost, are charged
whichever layout the buffer is in and cancel out of the comparison instead of
tipping it at some size.

The whole decision is therefore a relation between two constants, and it is
asserted as one, in `CostModelTest.cpp`, in the file that owns both. That is
deliberate: the conclusion the report will publish is about the machine and not
about the pass, so recalibrating either constant has to fail a test rather than
quietly reverse a published answer.

### The observation that decided the pass's shape

Section 5.5 motivates the stride term with the sentence that without it "a
strided NCHW gather and a contiguous NHWC burst cost exactly the same". Read on
its own that sentence describes a machine whose canonical buffer order is NHWC,
where NCHW is the layout that gathers. This machine's canonical buffer order is
NCHW: every `npuisa` verifier reads NCHW extents and every kernel indexes them,
which is the paragraph immediately after, the one that says how the layout
reaches the term. **The term therefore charges the opposite layout from the one
the motivating sentence's example names.**

The mechanism paragraph is the normative one here, because it is the one that
says what the compiler does, and the code follows it. The two sentences are
worth reconciling in the specification at some point and that is an owner edit
rather than a code change; it is recorded here so the next reader who notices
the tension finds it already noticed rather than rediscovering it as a bug.

### What the pass therefore does not contain, which was the design decision

There is no code that rewrites an operation into NHWC. The scoring refuses that
trade at every shape this machine can hold, so a materialisation path would be a
branch no input could reach and no test could exercise, and untestable code is
worse than absent code.

The tempting alternative was to absorb a layout changing transpose into the
transfer that was going to move the bytes anyway. It is exactly the right
rewrite and it is exactly `relayout-and-move`, which Section 12 names as a
future extension, states is not implemented, says needs a descriptor form the
binary format does not have, and forbids any gate or report claim from depending
on. Recognising the tempting rewrite as the thing already scoped out is the
whole of that decision, and the alternative would have been a fourth DMA
producer against Section 8's invariant.

There is a second thing that would have been needed and it is worth writing down
because it is not obvious from the dialect: a layout changing transpose does not
lower. Its two sides become memrefs of the **same** extents differing only in
their strides, and the `npuisa` transpose verifier asks that result extent `i`
be input extent `permutation[i]`, which such a pair does not satisfy. So an NHWC
pipeline is a lowering change as well as a pass, on top of a cost model that
says it would never be used.

### What it does on the suite

Nothing, on all fourteen model configurations, at both `-O0` and `-O2`: zero
folds, zero sinks, and the printed IR is identical to the input. The layout
question is answered four to six times per model and answered NCHW every time.
`dilated_stack` is the only model that contains a transpose at all, the closing
NCHW to NHWC permutation Section 15 gives it, and it is left alone: it is the
last operation before the return, so there is no inverse below it to cancel
against and no consumer to sink anything through.

So the P13 gate's layout delta is **zero, and the DMA stride term is what makes
it zero**. That is the gate's "reported whichever way it went" answered with the
direction it went, and it is the second negative result of this phase after
double buffering, which is a fact about the machine rather than about either
pass: this cost model is a two port dataflow schedule with a large stride
penalty, and both of those properties remove a classic optimization's payoff.

### The negatives are where the tests are

Three of the five lit cases exist to hold a line rather than to show the pass
working. The load bearing one is a pair of permutations that compose to the
identity, returning the extents to exactly where they started, whose outer
result carries `#npu.layout<nhwc>` and whose inner input does not. A fold that
looked only at the permutations would delete it. It is not a round trip, it is a
relayout, and deleting it would change what the bytes mean while leaving every
type in the function looking right. The guard is that the surviving value's type
must equal the replaced result's exactly, encoding included, which is why the
fold compares types and not shapes.

The fold also hands the orphaned inner transpose back to its caller rather than
erasing it where it stands, because the caller is iterating a worklist that may
still hold it. A fold that left a dead full pass over the data behind would be
reporting a saving it had not made.
## 2026-09-05 Phase P13: the wiring commit, and the tiled program the encoder refuses

**The three passes went into `-O2` together and the suite was re-recorded once at
that tree.** The ablatable set is eleven, which is Section 12's own number with
nothing subtracted from it, the suite is 217 cells, and the ablation half of
Section 2's arithmetic agrees exactly at 154. **Not one counted field of the 175
pre-existing cells moved**, over instructions, cycles, compute and DMA cycles,
scratchpad peak and bytes, spill count, spill DMA count, DRAM bytes, the oracle
distance, the overlap fraction and the fragmentation ratio. All 21 golden tensors
are byte identical. There is nothing to declare in `docs/BREAKING_CHANGES.md` and
writing an entry anyway would be a false declaration.

**The wiring found five defects, which is the argument for wiring a pass into a
level rather than testing it beside one.** Each of the three passes had lit
tests, statistics and a measured delta before this session, and each was correct
about the program it was handed. What none of them could see is the pipeline:
what `-cse` does to the values the tiling pass reads, what the conversion driver
folds before a pattern sees it, what the encoder does with a buffer written in
pieces, and what the lowering's own transfer layout leaves for double buffering
to work on.

### D-0052, which changes the phase rather than the commit

**A tiled result assembled in DRAM cannot be read back.** The first tiled program
this suite produced, `resnet_block` at its tight budget, did not encode:

```
operand-extent: operand 0 reads 2048 bytes from 10944 and the buffer written
there ends at 11968 (instruction 14)
```

Instruction 14 is the load that brings the assembled convolution back on chip for
the multiply that reads it. The assembly is 2048 bytes and was written by two
stores of 1024, and `WrittenSpans` deliberately does not merge adjacent spans,
because merging them is what would let an over read off the end of one buffer and
into the next pass validation.

**The decision this contradicts is one of P13's own, and the contradiction is one
sentence deep.** `docs/PHASE_STATE.md` chose DRAM assembly over weakening checks
8 and 9, and gave as a reason that "nothing is ever written in pieces and read
whole". That is true of the tiles and false of the consumer. The decision assumed
the next layer loads the slices it needs; the next layer is not tiled, so it loads
the whole value.

**Three measurements settle the scope**, and they are the reason this is D-0052
rather than a patch. A **matching** tiled consumer does not help, because the
write side records `resultByteSize`, the element count, and the read side computes
`addressedByteSpan`, the stride reach, and for a strided tile those differ, 1024
against 1920 on the case above. A **scratchpad** assembly is refused by the same
rule, which `test/Encoding/tiled-assembly-in-scratchpad.mlir` already records. And
the **one** shape that does encode is an assembly nothing reads: a tiled operation
whose result is the function's own, whose tiles are stored straight into the out
parameter, which never gets read back.

**So the pass declines**, which is Section 13.2's own answer to a tile that is not
expressible, and the allocator's spilling is the fallback. The alternative was a
compiler that emits programs its own encoder refuses, reported three tools away
from the pass that caused it.

**What it costs is measured rather than estimated.** Before the rule,
`resnet_block` tiled one convolution at its tight budget and `inception_block`
tiled two, and every one of those three programs was refused. After it, nothing
in the suite tiles at `-O2` at either budget, which is what the committed
prediction said, for a reason the prediction did not give. **Section 13.3's
tiling arm has no subject inside the suite until the ISA question is decided, and
that is not a phase's decision.**

### The wired tree changes the tiles nothing measurement's premise, and the table had to be taken again

The pass alone at its own defaults is not what the suite compiles. The pipeline
hands the tiling search the allocator's budget and tells it that
`-npu-double-buffer` is in the pipeline, which doubles the prefetched operand's
contribution per Section 13.2, so an operation that fits without the prefetch is
over budget with it.

**The default budget column did not move and that is the check that mattered.** A
default budget cell that moved would have been a wiring defect rather than a
declaration to write. The tight budget column moved in its `declined` count on
every model, and ablating `-npu-double-buffer` moves it back, which is the
coupling made visible: **ablating double buffering also relaxes the tiling
search, so its ablation row measures the pass together with the sizing it
forces.** That is Section 13.2's coupling rather than this wiring's, and
`docs/PASSES.md` says so beside the row.

### Two zeros that look identical and are not, again

**`-npu-double-buffer` fires on nothing this compiler emits**, which is D-0054.
`docs/PASSES.md` already carried a measured reason for a zero from this pass: on a
hand written tiled convolution it fires, the instruction stream genuinely changes,
and no cycle moves, because tiling makes a program DMA bound. **That reason is
true and is not the suite's reason.** On the suite `prefetched` is 0 and
`not-hoisted` is every transfer, because every argument load sits in the entry
block beside the other argument loads, where the walk correctly stops at another
transfer, and a constant's load is the one transfer with a computation before it
and the one whose `npuisa.const` the prologue cannot carry.

**This is P10's `-canonicalize` finding for the third time**, and the general
statement is now worth making: in this project a zero ablation row has meant a
pass with nothing to do, a pass whose work another pass would do, a pass whose
answer is the input it was given, a pass whose subject the binary format cannot
express, and a pass that fires on nothing. Five mechanisms, one printed value.

### A bound that was quoted three times and is not in the code

**D-0055.** `cross_check_against_mlir_timing` has two bounds pointing in opposite
directions. The deficit bound is `half_ulp_ms`, which is 0.0500 ms at the four
decimals of seconds MLIR prints, and it is D-0043's. The upper bound is that plus
half of MLIR's own figure, so it is a different number for every pass. **There is
no 0.2000 anywhere.** Three handoffs recorded 0.1577, 0.1177 and 0.1856 as a
narrowing margin against "D-0043's 0.2000 bound"; all three are readings of the
**upper** gap, which is what `run_benchmarks.py` prints, and the bound they were
compared against does not exist.

P13's quiet run measures a worst upper gap of 0.2430 ms, green against that
pass's own allowance, and **no cell of the 217 came within a red of the deficit
bound**, which is the statement D-0043 wanted and that nobody was making. Nothing
was widened; a misread bound is corrected by reading it correctly.

### The first attempt at the re-record went red, and it is D-0049's fifth point

It died on the upper bound with a gap of 0.6897 ms against 0.5000, on a machine
with nothing running but a one minute load average still around 3 from the builds
seconds before. Ninety seconds of settling brought it to 0.74 and the run
completed clean. **The bound was not touched.** D-0049's own claim is that the
upper bound's premise, that the gap is this instrumentation's operation walk, does
not survive a machine that is not idle, and a machine still draining a build is
not idle however empty the process table looks.
## 2026-09-05 Phase P13: the format learns to read a buffer written in pieces, and the compiler does not use it yet

**The owner decided D-0052 and the decision is region scoped coverage on the
DRAM side of checks 8 and 9, with no version bump.** Inside a declared spill
slot the validator now tracks exact byte coverage, strided writes run by run,
and accepts a read when every byte it addresses lies inside that one slot and
has been written. The scratchpad keeps the no merge rule, because a buffer there
has no declared extent and a merged range would accept an over read into the
buffer next door. That asymmetry is the whole decision: **a spill slot has an
identity and the scratchpad arena does not**, and the relaxation goes exactly as
far as the identity does.

**No encoded byte moves, which is why no version moves.** Version 2 was declared
so that a buffer could be written in pieces, and that declaration's own table
promised checks 8 and 9 would go from "one written count per address" to
"written ranges per buffer". **Only the format half landed.** This is the other
half of a decision already taken rather than a new one, and saying so is what
makes the absence of a bump defensible rather than convenient.

**It also closes the count against reach asymmetry**, on the DRAM spill slot
side only. A strided store recorded its element count as one contiguous run
while the matching read computed its stride reach: 1024 against 1920 on the case
D-0052 measured. Both sides now use the bytes actually touched, and the
scratchpad side is untouched.

### What the corpus said, which is nothing, and why that is worth printing

All 778 seeds were run through the validator at the parent and at the fix.
**Zero verdict flips.** Not one seed exercises a spill slot read at all, so the
corpus could neither confirm nor contradict the change. That is a fact about the
corpus rather than about the change, and it is the reason the five unit tests in
`SpillSlotCoverageTest.cpp` exist and are written as four verdicts rather than as
four refusals: a corpus that cannot reach a rule cannot be the evidence for it.

### The compiler half is measured and held, and D-0056 is the reason

With the validator fixed, `-npu-tile-to-scratchpad` can tile an operation whose
result another operation reads. Compiling all 168 cells at that tree says what
one cell could not.

**It improves four of them**, and these are the first numbers in this project
that say tiling buys anything on a real model:

| Cell, at its tight budget | with tiling | tiling ablated |
|---|---|---|
| `conv_bn_relu_stack` ablate `npu-fuse-ops` | peak **4640** | peak 6432 |
| `inception_block` | **0 spills** | 3 spills |
| `lenet` ablate `npu-fuse-ops` | peak 194200 | peak 194560 |
| `lenet_batched` ablate `npu-fuse-ops` | peak 199840 | peak 200800 |

**And it takes one away.** `resnet_block` at its tight budget with fusion
ablated stops allocating: the residual keeps the block's input resident across
both convolutions, so tiling the second adds the tile buffers on top of an
activation it does not remove, and the assembly comes back on chip whole above
that. Sweep line peak 7456 against a budget of 6464.

**Two rules were written against that and both are recorded because both
failed.** Charging the assembly's re-entry to the search's budget made the tiles
smaller and the cell failed again with a 256 byte buffer unplaced instead of a
1024 byte one. Requiring the tiling to be an improvement, tile peak plus
re-entry against the untiled working set, **declined `inception_block`**, which
was one of the wins, and **still admitted `resnet_block`**, which was the loss.

**A rule that is both too strict and too weak is a wrong discriminator**, and
the reason it is wrong is worth more than the two attempts: the quantity that
decides is the **program's** sweep line peak, and the tiling pass sees one
operation. On `resnet_block` the deciding byte belongs to a different operation
and is live for a reason, the residual, that the tiled operation has no view of.
Section 13.2 sizes a tile's working set against the budget, which is the right
unit for choosing **between** tilings and the wrong one for choosing **whether**
to tile.

So the compiler half is not committed. The tree that ships is the one where all
168 cells compile, the four wins are left on the table and said so, and D-0056
carries the three ways forward: the pass consults the allocator, the consumer
chain tiles with its producer, or it stays as it is.

### D-0054's one line fix is not one line, and the verifier said so

Admitting `npuisa.const` to the double buffering prologue is the obvious change
and it was written, built and run. It produces programs this project's own
verifier rejects: a `dma_store` lands between the asynchronous load and its
await and overlaps the destination, which is the race the token exists to
prevent.

**So the pass's hoist safety walk is weaker than the verifier that checks its
output**, and that gap is the defect rather than the missing entry in a set.
Both ask `npuisa::overlaps`; the walk asks it of the operations it steps over
and the verifier asks it of the whole window. Where the two diverge is the thing
to measure, and it is larger than a change to an `isa<>` list. Not committed,
because a pass that fires and emits programs the verifier refuses is worse than
a pass that fires on nothing.

### What this run did not spend

**The quiet machine.** Nothing moved a measured quantity: no cell field, no
cycle, no DRAM byte, no golden tensor byte. The suite is the same 217 cells at
the same numbers, `regression-baseline --check` reports no drift in both shapes,
and the only baseline movement is five test names and five counts, which is the
composition change the declaration's own list of what does not move predicted.
## 2026-09-05 Phase P13: the allocator was refusing a legal spill, and tiling reaches the suite

**The question this session was given was why the allocator found no victim, and
the first thing it did was make the allocator say so.** The failure printed "no
buffer live across the pressure peak can be spilled" and stopped there, so a
reader had to reconstruct five predicates over a dozen buffers from the IR to
find out whether it was right. `spillRefusal` now returns the rule that refused
a buffer, `isSpillable` is that function asking whether the answer is nothing,
and the failure prints one line per candidate. On the cell in question:

```
The peak is at operation 37 and the buffers live across it are:
  2048 bytes, live [0, 65], 1 uses after the peak: refused, a view is taken of
    it, and a reload cannot serve a view
  2048 bytes, live [19, 53], 0 uses after the peak: refused, a view is taken of
    it, and a reload cannot serve a view
  1024 bytes, live [34, 41], 1 uses after the peak: refused, it has already been
    spilled
  2304 bytes, live [35, 39], 1 uses after the peak: refused, it is itself a
    reload
  32 bytes, live [37, 39], 1 uses after the peak: refused, it is itself a reload
```

**The residual does have a view user, which is what the hypothesis that it had
none got wrong.** It is the block's input and it is also the first
convolution's input, so the tiling pass takes a `memref.subview` of it per tile.
Under the per slice convention a slice of a scratchpad value is a view and no
transfer, so **tiling pinned that buffer twice over**: whole resident because
the slices are views of it, and unspillable because it has view users.

### The rule was wider than its reason

`spill` rewrites a buffer's later uses onto the reload with
`replaceUsesOfWith`, and a view's use of the buffer is its source operand, so
that call re-bases a view without knowing it is one. What a reload genuinely
cannot serve is a view that is **written through**: the write would land in the
reload and the buffer the store put in DRAM would never see it. So the rule is
now that narrower one, a direct view of the allocation is recorded as a reader,
and `viewWrittenThrough` replaces `hasViewUser`. The cell places with one spill
at a peak of 6144 bytes, which is lower than the 6432 the untiled program needs.

**A comment in the collection said exactly why the wide rule was there**: "a use
through a view is counted for liveness above and makes the buffer unspillable,
so it never reaches the rewrite that would need to know which of the two names
to replace". The rewrite did not need to know. That is worth saying because the
comment was honest about its own reason, and the reason had stopped being true
when `replaceUsesOfWith` replaced whatever mechanism it was written against.

### What tiling costs and buys, which is the phase's reason to exist

Thirty one cells move and **not one default budget cell moves**. The gate
clause's ablated cells still read 17/2018.0/1 and 22/3799.0/3 to the cycle, and
all 21 golden tensors are byte identical, because tiling over parallel
dimensions splits no reduction.

| Cell, tight budget | before | after |
|---|---|---|
| `inception_block` | 3799.0 cycles, 3 spills, 21936 DRAM bytes | **3395.0, 0 spills, 12720** |
| `resnet_block` | 17 instructions, 2018.0 cycles, 14944 bytes | **21, 2660.0, 19040** |

**Tiling helps one model and costs the other, and the mechanism is which operand
it relieves.** Under the per slice convention a slice of a **DRAM** value
becomes a transfer and a slice of a **scratchpad** value becomes a view. So
tiling relieves the operand that lives in DRAM, an argument or a DRAM assembly,
and does not relieve an on chip producer, which stays whole resident as the base
the views are taken of. `conv_bn_relu_stack`'s tiled convolution reads a
function argument and its peak falls from 6432 bytes to 4640;
`resnet_block`'s second convolution reads the previous layer's activation and
gains the tile buffers on top of a residency it did not remove.

**That is the Section 13.3 trade arriving as a table.** An optimizing pipeline
being worse under memory pressure is the phenomenon the section names, and it is
now measured rather than anticipated.

### D-0057, found by the first tiled program reaching the roofline

`npuisa_walk` reads operand types with one regular expression whose strided
branch was `strided<\\[...\\]>`, which requires the closing bracket pair
immediately. A view that starts at its parent's first byte prints as
`strided<[512, 64, 8, 1]>` and matched; **one that does not prints as
`strided<[512, 64, 8, 1], offset: 24>` and did not**, and a tiled operation
produces one of each.

**The pattern failing is not the defect. The silence is.** `finditer` does not
raise on a type it cannot match, it yields one fewer, so the operand list came
out one short and every operand after it moved down a place. On a convolution
that is an `IndexError`, which is how it was found. On a matrix multiply it
would have been a wrong reduction extent and a wrong charge with nothing to say
so. The pattern accepts the offset now, and `_checkOperandCount` compares the
types read against the operands named, so a type this walker cannot match is a
`WalkError` rather than a list that quietly lost an entry.

### The CI trigger fired at its third evaluation

P12 recorded it as "P13, because tiling makes functions longer". It was
evaluated at the wiring commit, where nothing tiled; after the validator fix,
where the compiler half was held; and here. **Seventeen cells have longer
functions, the longest went from 25 instructions to 33, and the largest single
growth is 12 to 30.** The premise is true now, so the step is on, rehearsed red
first with `--sizes 500` as its own recipe asks.

`kernel_threads` stays off, and its reason is sharper than it was: the kernel's
team cap is `batch * outputChannels` and these tilings split output **rows**, so
the cap does not move, and the script measures each model at its default
configuration where nothing tiles at all.

### The re-record took three attempts and both failures are D-0049

Both on an idle machine, both on a fast pass, both missing by a hair: 0.0104 and
0.0059 milliseconds. **The busy machine explanation does not cover these**, and
there is an arithmetic observation that fits both exactly: the bound applies its
fraction to the figure MLIR **printed** rather than to the largest value that
figure could stand for, and the term that drops is `fraction * half_ulp`, which
is 0.025 ms. Both misses are inside it.

**It is written down and not acted on.** A phase that changed a bound while its
own runs were failing against it would be doing the thing the rule exists to
prevent, whatever the arithmetic said. Section 17.9's flake governance at P15 is
where it belongs, and the entry carries the derivation so that session does not
have to find it again.
### D-0054's diagnosis was wrong, and the pass it accused had it right

The entry said the double buffering pass's hoist walk must be weaker than the
verifier that checks its output, because a probe that admitted `npuisa::ConstOp`
to the prologue made the pass fire and produced this:

```
error: 'npuisa.dma_load_async' op the operation npuisa.dma_store lies between
this asynchronous transfer and its npuisa.await and accesses memory overlapping
the destination buffer, which is the race the token exists to prevent
```

That is a reasonable reading of the message and it is the wrong one. **The
question the message answers is where the store came from, and nothing asked
it.** The probe was re-run with the IR dumped after the pass rather than at the
end of the pipeline, and the window between the asynchronous load of the second
convolution's weight and its await holds an allocation, a convolution, an
allocation, a relu, an allocation and a pooling, and no transfer at all. The
walk stopped exactly where the verifier would have stopped it, and the same walk
breaks on `DmaStoreOp` unconditionally, so it could not have let one through.

Dumping after `-npu-allocate-scratchpad` instead shows the refused program being
built, two instructions after the issue:

```
%12 = npuisa.dma_load_async(%9, %11)
%13 = memref.alloc() {npuisa.spill_slot} : memref<16x6x5x5xf32, #npu.dram>
      npuisa.dma_store(%11, %13)
```

**The allocator spilled the buffer the transfer was still filling, and it copied
it out at the issue.** `spill` puts the store `setInsertionPointAfter(writer)`,
and the writer of a prefetched buffer is the asynchronous load. That is not a
diagnostic problem: the spilled copy holds whatever part of the transfer had
landed, which is a race the simulator would reproduce faithfully and silently.

**The second mistake was in the same belief and was invisible.** Twenty six
lines further on, a reload of a different weight is placed at offset 0, which is
where the in flight destination is. `collect` ends a live range at the last
operation that **names** the buffer, and no operation names an in flight
destination between the two halves, because the await names the token. So the
range ended at the issue and the sweep line handed those bytes away. The
verifier caught this one too, once the first was fixed, and it would not have
caught it at all if the offsets had merely been adjacent rather than equal.

**One belief, stated twice, and `DoubleBuffer.cpp` had the correct statement all
along.** Its comment about the buffer the hardware will own for the whole window
between the two halves is the rule; the allocator did not have it. `completionOf`
is that sentence in the allocator, and the two places that needed it are one line
each.

The test is the pair of programs that fail against the allocator as it was: the
first with the store between the halves, the second with a `dma_load` at the in
flight destination's offset. Both messages are the verifier's own.

### And the ConstOp change is still not made, for a reason that is a number

With the allocator correct, the probe produces programs the verifier accepts and
the pass fires on one to four transfers per model. It also stops five of the
seven models placing at their tight budgets:

| model | tight budget | peak with the prefetch |
| --- | --- | --- |
| `conv_bn_relu_stack` | 6464 | 6560 |
| `dilated_stack` | 8064 | 9268 |
| `lenet` | 194624 | 234880 |
| `lenet_batched` | 200832 | 246080 |
| `resnet_block` | 6464 | 8736 |

**That is double buffering's cost showing up exactly where Section 5.1 said it
would.** The pass doubles the residency of the operand it prefetches, the
allocator has to see the doubled set, and ADR 0008's budgets were measured on
programs that had no prefetch in them. The order is right and is not what is
missing. What is missing is a way for the pass to ask what the doubling costs
before it commits to it, and a pass that runs before the allocator cannot answer
that from where it stands. It is a design question with a measurement behind it
now, which is a better place than it was.

### The two named tiling baselines get a test, four phases after they got a log entry

`fixed` and `largest-fit` exist so the exhaustive search has something to be
compared against, and the comparison lived in a paragraph: 1704, 1704 and 1790
on the eight channel convolution. Nothing ran them. The same file now runs all
three strategies over the same IR, and the matrix multiplication turns out to
have a regret too, eight cycles out of 19412 with the baselines agreeing with
each other and losing to the search. Both numbers are small and both are the
first thing a change to the tie break would move.
**And it is what closed the coverage red**, which is the part worth saying out
loud. C++ line coverage was 84.9 against a threshold of 85, and the two searches
are about eighty five lines that no test reached. The threshold did not move and
nothing was written to touch a line for its own sake: the missing test was one
the file should always have had, and the measurement came back at **86.0**, from
5866 lines of 6824. A coverage number that goes up because a real assertion was
added is the only kind worth having.

## 2026-09-06 Phase P13: the three arms, and the pass that leaves two of them nothing to do

**The predictions went in first, which is the one part of the protocol that
cannot be recovered afterwards.** `experiments/predictions/p13-three-arms.md`
and `experiments/predictions/p13-zigzag-same-mapping.md` are at `b302661`; the
two scripts that answer them are at `f2c2cdf` and `c08d42e`, both descendants of
it. Section 17.8 asks for the ancestry rather than for a date written in a
header, and `git merge-base --is-ancestor b302661 c08d42e` is the whole check. I
wrote six clauses I expected to be right and four of them are not, which is what
a prediction is for.

### The floors first, because Section 13.3 needed to know whether it was standing on stale numbers

ADR 0008 fixed the seven tight budgets on 2026-08-31 against a tree with no
tiling pass in it, and closed by saying the remedy it could not reach lands at
P13. It has landed, so before running anything I re-measured the same quantity:
the lowest budget at which each model still produces a program, at the
allocator's 64 byte quantum, at `-O2`, with tiling ablated, and with fusion
ablated. 473 compilations.

**At `-O2` not one of the seven floors moved**, and taking the tiling pass out
did not move them either. The frozen budgets are still exactly the floors. That
is the answer I wanted least and trust most: the pass has neither invalidated
ADR 0008 nor given anyone a reason to reopen it.

**With fusion ablated four of them fall**, by 1792, 384, 960 and 320 bytes, and
that is the first appearance of the effect that turns out to dominate the whole
experiment.

### One cell is why the tool is not a bisection

`conv_bn_relu_stack` with fusion ablated does not place at 4928 and does place at
4736 and at 4672. **Allocatability is not monotone in the budget.** I had assumed
it was, because the allocator's own behaviour is monotone: a buffer set that
places in N bytes places in N plus 64.

The assumption is true and the conclusion does not follow, because **the budget
is an input to the tiling pass as well**. A smaller budget makes the search
choose smaller tiles, which is a different buffer set, which can place where the
larger budget's buffer set could not. The composition is what a bisection over
the level is actually searching, and the composition is not monotone.

So `bisect_floor` is followed by `verify_window`, which tests ten quanta below
whatever the bisection returned, and `descend`, which walks down from the lowest
of those that placed until 24 consecutive budgets have failed. Every search
function takes an `Allocates = Callable[[int], bool]` predicate rather than a
tool path, which is what let the tests drive all three over synthetic shapes
including this one, instead of over whichever models happen to be non monotone
this week.

### The two cells the suite publishes, and the convention that decides both

Arm one spills, arm two tiles, arm three drops the halo. At each model's frozen
budget, with six configurations per point:

- `inception_block` at 6144: spilling costs 3799.0 cycles, 21936 DRAM bytes and
  three spills; tiling costs 3395.0 cycles, 12720 DRAM bytes and none. **Tiling
  wins by 404 cycles.**
- `resnet_block` at 6464: spilling costs 2018.0 cycles over 17 instructions;
  tiling costs 2660.0 over 21. **Tiling loses by 642 cycles**, and the reason is
  the per slice convention: the operand the budget runs out on is the block's own
  residual, which is on chip, and a slice of a scratchpad value is a view rather
  than a transfer. The producer stays whole resident, the tile buffers are added
  on top of a residency tiling cannot remove, and the program pays for both.

**That is the same sentence as the spill refusal in the entry above**, arriving
from the other direction. There the residual was refused as a spill victim
because a view was taken of it, until the rule was narrowed to views written
through; here it cannot be relieved by tiling at all, because the views the
tiling takes are views of it and a view moves nothing off chip. One convention,
two costs, and both of them are in the suite now.

### Fusion is the largest single effect and neither arm was designed to measure it

As the compiler stands, **tiling extends no model's range by a single byte**.
Every crossover in Section 13.3's table except `inception_block`'s exists only
with `-npu-fuse-ops` ablated. Thirty of the suite's forty four compute
operations are inside fused regions and the tiling pass does not look inside one,
so on five of seven models arm two is handed nothing to work on at any budget.
`inception_block` is the exception because its three convolutions have no
consumer fusion ever folded them into.

I predicted this gap would be the largest effect in arm two and it is. What I did
not predict is that it would be large enough to be the answer to Section 13.3's
own question, which is a defect shaped observation rather than a measurement:
the pass ordering means the compiler cannot use the remedy ADR 0008 named for it
without giving up a pass that is worth more.

### Arm three was predicted to do nothing and it moves five models

I wrote that recompute against cache "changes nothing at any budget in the swept
range", reasoning that the search would not take spatial splits. It does.
`halo=cache` moves the answer on five of the seven models, by up to 2240 cycles
on `conv_bn_relu_stack` at 4928, and on `dilated_stack` with fusion ablated it is
**cheaper** than recompute: 26 instructions against 30, 4691.5 cycles against
4929.2, 13372 DRAM bytes against 14092. On that model the halo costs more than
the tiling it buys. That is the third arm answering a question in the direction
nobody put it.

### Three plumbing mistakes, all of them the same mistake

**The two new options do not go to the same stage.** `halo` belongs to
`-npu-tile-to-scratchpad`, a tensor level pass, so it goes on the `npu` stage;
`spill-heuristic` belongs to the allocator, which is in the other half, so it
does not. `compile.py` already had the rule written above the budget option, an
option belongs on a stage some pass of which can consume it, and following it was
the entire fix.

**`ablate` takes a space and not a comma.** `npu-O2{budget=6464
ablate=npu-fuse-ops}` is the form; a comma parses into the pass name, the level
ablates nothing, and the run completes with plausible numbers in it. The symptom
is the only one it has: the ablated column read identical to the unablated one on
all seven models, which is not a result, it is a configuration that did not
happen.

**The statistic is `tiled-ops` and not `tiled`.** Reading a statistic by a name
nothing publishes returns a zero that looks like a pass deciding no.

All three are the same error, which is writing an interface down from memory
beside the file that defines it. The floor tool's `FROZEN` dictionary has a test
that asserts it equals `{name: spec.tight_budget for ...}` off the registry for
exactly this reason, and that test is the one that caught me writing
`tight_scratchpad_budget`, which is not the field's name either.

### What the crossover rule had to say out loud

Section 13.3 requires that a program an arm cannot place is reported as that and
never as a slower one, so `crossover` compares placement before it compares
cycles: an arm that produces a program where the other produces none has
overtaken it, and no cycle count is comparable with an absence. Where both place,
cycles decide, and **a tie is read as tiling not overtaking**, because the burden
is on the arm that adds transfers. All three arms ran on all seven models, so
this is not the two arm result Section 13.3 says must be reported as incomplete.

## 2026-09-06 Phase P13: ZigZag under the same mapping, and the export that described a different machine

**Section 16.5 asks for cost under one mapping and forbids two totals from two
mappers, and the difference between those turns out to be a property of the
input file rather than of the intention.** ZigZag treats a temporal ordering as a
hint when it does not multiply out and runs its own search instead, silently. So
an export that dropped a factor anywhere would produce exactly the comparison the
section forbids and would look identical from the outside.

Two things stop that here. `check_complete` asserts, dimension by dimension,
that the temporal factors times the spatial factor equal the layer's size, before
ZigZag is called. And after the call the evaluated nest is read back off ZigZag's
own `CostModelEvaluation` and compared to the one that was handed over. All 42
layers pass both.

### Getting the mapping out needed the compiler fixed first

`npu.tiling_choice` lives in the tensor level IR, and `--emit npu` was dropping
the budget, so the stage a caller can read had no tiling in it at any budget.
That is D-0059 and it is three lines. The file already stated the rule the
omission broke, two lines above the code that broke it.

The join needs both stages anyway: a tiled operation carries the **tile's**
shape, and the layer it came from is only in the untiled program. The location
survives the rewrite, so the name is what joins them, and there is a test that
says so rather than a comment.

### The export was wrong and ZigZag is what found it

The first version put the reduction innermost inside a tile, reading
`loop_order = "domain"` as though it described the whole nest. ZigZag's own
engine then answered that a different nest was **57 percent cheaper** on
`resnet_block`, `conv_bn_relu_stack` and `inception_block`, and preferred its own
mapping on 26 of the 42 layers.

**It was right, and the nest it preferred is what this machine does.**
`cost_model.gemm_charge` walks the reduction in bands of sixteen, the columns in
bands of sixteen, and streams every activation row through each loaded band. The
rows are the innermost loop. My export had described an array that reloads its
weights at every output position, which is a different machine, and the number I
would have published about the compiler would have been about my own file.

Correcting it moved the geometric mean from 0.880 to 1.160 and took the layers
where ZigZag prefers its own mapping from 26 to **1**. That is what a cross check
is for, and it is worth saying plainly that it caught me rather than the
compiler. The attribute that let me get it wrong is D-0061.

### What the comparison says once it is honest

Over 42 tiled layers, this project reads between 0.598 and 3.053 times ZigZag
under the same mapping, geometric mean 1.160, above on 28 and below on 14. The
prediction said above on every layer between 1.2 and 6 times with a mean between
1.5 and 4, and three of its clauses are wrong.

**Two terms pull in opposite directions and both have a clean control.**

The **descriptor** is the one the prediction named: 64 cycles per transfer here,
none in ZigZag. On `conv_bn_relu_stack`'s `conv1`, the same 36864 MACs at the
same fill ratio at every budget, the ratio reads 0.76 at two tiles, 1.14 at four
and 1.96 at eight. That is the term isolated on one layer with everything else
held.

The **fold** is the one it did not have. This project packs a reduction of 72
into five bands of at most sixteen; ZigZag unrolls a divisor, and 72 has no
factor near sixteen, so its array runs emptier and its compute term grows. On
`dilated_stack`'s `conv0` the fill is 0.328 here against 0.047 there and the
ratio is 0.60.

**And the control that matters most.** The two matmuls fold identically on both
sides, because 400 divides by sixteen and 120 by fifteen. There the two cost
models agree to **five percent and to nothing**: 14402 against 15116 on `lenet`,
15498 against 15509 on `lenet_batched`. When the array is filled the same way,
two independently written cost models produce the same number for the same
mapping. That is the strongest single result of this comparison and it was not
predicted in either direction.

### The tools that were not run, and the ceiling that was not reached

Timeloop is not installed and no Timeloop number appears anywhere. The mapping is
exported in its form, 42 files, because Section 16.5 asks for both forms, and an
exported mapping is an artefact rather than a result.

The bounded run took 59.1 seconds and 747 MiB against a stated ceiling of 8192,
so the rule about stopping and recording why did not fire. It exists in the code
anyway, checked before every layer, because a bound that is only written in a
document is not a bound.

## 2026-09-06 Phase P13, closing: what a phase about tiling turned out to be about

**P13 was briefed to fix D-0045 under full declare then re-record governance, on
the stated understanding that fixing it changes the cost model. Its first commit
is the measurement that says there is nothing there to fix.** The charge already
does what the entry says it does not, and the entry's own reproduction quotes a
cell the committed results contradict. Everything the governance sequence would
have governed was therefore not done, deliberately, and the phase was re planned
around that on its first day. **No constant in `CostModel.h` or its Python mirror
moved on this branch**, which is a diff rather than a claim.

### The phase's result is two negative numbers and both are the machine's

**`-npu-double-buffer` is correct, fires on one to four transfers per model,
declines the hoists whose doubled residency would not place, and moves zero
cycles on every cell of the suite.** The reason is Section 5.5: the schedule is a
two port dataflow, so an instruction starts when its port frees and its operands
are ready rather than when it is written, and both halves of a prefetch are on
the same DMA port. Tiling then makes every program DMA bound, 1524 cycles against
596 on the hand written case, so there is nothing to hide a transfer under. That
is now written down for the owner as a contradiction between what Section 5.1
asks the pass to achieve and what Section 5.5 permits.

**`-npu-assign-layout` answers NCHW at every extent in the suite**, and the reason
is a ratio between two constants rather than a property of these models: a
strided element costs 0.5 cycles and a permuted one 0.0625, so performing a
transpose beats moving the same data strided by eight times, at every size this
machine can hold.

**Neither zero is a pass that does not work.** Both are passes that work and
whose value this machine's model does not price, and both were found by reading
the numbers rather than by a failure.

### What tiling actually does, which took four defects to be able to ask

D-0050, D-0052, D-0053 and D-0056 all stood between the pass being implemented
and the pass being measurable. The last of them is the one worth repeating: the
allocator refused to spill any buffer a **view** was taken of, and what a reload
genuinely cannot serve is only a view that is **written through**. Tiling takes a
`memref.subview` per tile, so tiling pinned its own operand twice over, whole
resident and unspillable, and the fix is a narrower rule and a cell that places
at 6144 bytes where the untiled program needs 6432.

**Then the experiment could run, and its answer is that tiling helps one model,
costs another, and extends no model's budget range at all.** `inception_block`
wins 404 cycles, three spills and 42 percent of its DRAM traffic.
`resnet_block` loses 642 cycles, because the operand its budget runs out on is
the block's own residual, which is on chip, and a slice of a scratchpad value is
a view rather than a transfer. **That one sentence, the per slice convention,
decides every row of the table**, and it is the same sentence that explains the
spill refusal above, arriving from the other direction.

**And the largest single effect in the experiment is a pass ordering.** Fusion
puts thirty of the suite's forty four compute operations inside regions the
tiling pass does not look into, so every crossover except one exists only with
`-npu-fuse-ops` ablated. Fusion is worth more than tiling on these models, so the
answer is not to reorder them, and it is left as an open question with the
measurement beside it rather than tuned away.

### The external tool caught the export rather than the compiler

Section 16.5's cross check is the one place in this phase where an outside
opinion had something to say, and what it said was that **my export was wrong**.
The first version put the reduction innermost inside a tile, reading
`npu.tiling_choice.loop_order` as though it described the whole nest; ZigZag's
search answered that a nest with the output positions innermost was 57 percent
cheaper, and that nest is what `cost_model.gemm_charge` actually walks.
Correcting it moved the geometric mean of the comparison from 0.880 to 1.160 and
took the layers where ZigZag prefers its own mapping from 26 of 42 to one.

**The transferable part is not that a cross check is useful.** It is that the
attribute the cross check reads was **incomplete in a way that reads as
complete**, and the only reason a wrong number was not published is that the tool
disagreed loudly enough to be investigated. That is D-0061 and its resolution is
a rename.

### What the phase's own numbers say about the suite

The two matmuls fold identically on both sides of the comparison, because 400
divides by sixteen and 120 by fifteen, and there the two independently written
cost models agree to **five percent and to nothing**: 14402 against 15116, 15498
against 15509. Where the fold differs they disagree by up to 3.05 times, and the
two terms that carry it are separable and each has a control: the per transfer
descriptor, isolated on one layer at two, four and eight tiles, and the array
fold, which this machine packs unevenly and ZigZag can only divide.

**ADR 0008's budgets were re-measured at this tree and did not move**, which is
the answer that ADR owed after saying "tiling lands at P13". 473 compilations,
every floor at `-O2` equal to its frozen budget with the pass in or out.

### 15 defects, and the shape they share

D-0048 through D-0062, 15 of them with no number
unused. The shape that recurs is not a bug in an algorithm: it is **a claim that was checkable from inside the artefact the
whole time and that nothing ever checked**. D-0048 is a defect entry that quotes
a cell the results contradict. D-0055 is three handoffs reading one bound and
naming another. D-0059 is a driver that states a rule two lines above the code
that breaks it. D-0061 is an attribute that names half a loop nest. Each was
found by reading the artefact against itself, and each cost a test that should
always have existed.

## 2026-09-06 Phase P13: the growth curve step proved red on the trigger it guards

**Section 19.1 asks for a step to be shown failing on the trigger it will
actually run under, and the local rehearsal cannot reach that.** P12's recipe
proves the guard can fail; it does not prove that CI reports the failure, that
the job stops, or that the other four jobs are unaffected. Those are properties
of the workflow rather than of the script, and the only way to measure them is to
open a pull request and read what comes back.

**The prediction was written into the commit that causes the failure, before any
run existed.** Branch `phase/p13-rehearsal-growth-curve`, one commit `8156253`,
cut from the closing tip `49bf65b`, editing **only the arguments of the step
named "allocator growth curve (activation table: P13, on)"** to
`--check --sizes 500`. It predicted: `build-and-test` fails at that step; the log
ends with the no fit message after a table carrying exactly one row, size 500,
1002 operations, 500 buffers, with the step and residual columns empty because
neither is defined on a single point; `lint`, `sanitizers`, `ndebug` and
`coverage` stay green; and the steps after the growth curve do not run at all,
which is the external cross validation assertion and `regression-baseline
--check`.

**The allocator was not touched and that is the part worth repeating.** P12
recorded that making the offset assignment scan quadratic to drive this step red
would be measuring a different program rather than proving this one's guard
works. **The rehearsal drives the guard, not the thing it guards**, which is why
the fault is one flag in a workflow file and not a line of C++.

| Gate | Fault | Red | Restored |
|---|---|---|---|
| `allocator growth curve`, `pull_request` | `--sizes 500` on the step's own command | `build-and-test` failed at that step in 9m50s, exit 1, four other jobs green | the branch is deleted and `phase/p13-tiling` never carried the flag |

**Measured, and every clause of the prediction held.** The pull request run is
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/34037636675>,
from draft pull request 21,
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/pull/21>,
head `phase/p13-rehearsal-growth-curve` at `8156253`, base `main`. The step's log
ends with

```
--check has no fit to check. Measure at two sizes or more, at sizes large
enough for the pass to take a measurable time.
No fit: a growth exponent needs at least two sizes and a nonzero pass time at
every one of them.
Process completed with exit code 1
```

after the one row table, exactly as predicted. `lint`, `ndebug`, `sanitizers` and
`coverage` were green, every step before the growth curve passed, and the steps
after it did not run.

**A second sample arrived without being asked for**, because CI also runs on
`push` to `phase/**`, so pushing the branch fired
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/34037402488>
first, with the same red at the same step and the same message. It is recorded
because it happened. **It is not the proof**: Section 19.1 names the
`pull_request` trigger and the run above is the one on it.

**So the step is proven both ways on the runner it guards**: green on
33994477434, 34023218917, 34030451953 and 34037620630, red on 34037636675. The
pull request was closed unmerged and the branch deleted, which is the whole
lifetime a proof of failure is supposed to have.

## 2026-09-15 D-0064: the nightly was red for twelve days, and every red was a full run

**The nightly's benchmark step has not completed since 2026-09-03, and nothing
told me.** I found it by reading the scheduled runs: twelve reds in a row with
the same traceback, `run_benchmarks.py` building the Accelergy estimator after
its measurement loop in an image that has never had Accelergy. D-0064 carries
the reproduction, the runs, and the four reasons it went unnoticed, the last of
which is that no phase close of mine ever looked at a scheduled run.

**Every red was a full run, and that is what makes this more than a missing
flag.** 34949062826's progress bar reached 217 of 217 cells in 3:04, and the
traceback came 11 milliseconds after the last one. So each night the runner paid
for the whole measurement and discarded it, and what never executed on CI
hardware was everything after the loop: the deltas, the ablation numerics
against the band, the budget verdict, the runtime line. The last green run,
33731922379 at the P10 merge, printed 175 cells in 2.27 minutes at 0.78 seconds
per cell, and that is the last time CI checked an ablation's numerics.

### The fix is a policy this project already had

`python/npu_frontend/external_tools.py` has answered "can this environment run
the tools" since D-0046, and its docstring describes this failure by name. The
harness never asked. It asks now, before the first cell, about the two tools and
six clones it uses, and anything missing is exit 2 naming each thing, which half
is absent, and the two ways forward. Nothing is skipped on a caller's behalf: a
null the flag asked for and a null an accident produced would read the same.
The nightly passes `--skip-external`, because what that job checks is the budget
and the numerics on a second host, and a test reads both workflows so that the
flag and `ci.yml`'s external step cannot drift apart.

**Two things are deliberately not required.** ZigZag, which this harness never
runs, and the SCALE-Sim example topologies, whose two headers live in
`scalesim_export.py` as copies taken at the pinned sha. Refusing a run over
either would be a check failing a run for something that is fine, and
`divergence_findings` already records why that is worse than no check.

### Predictions, written before any of them ran

**The CI shim rehearsal**, on `conv_bn_relu_stack`, in the recipe's shape plus
the one difference the harness adds, the clones under `NPU_EXTERNAL_DIR`:

- **Without the flag:** exit 2 in under 30 seconds, the results directory never
  created and no file written, and one refusal naming eight things: `scalesim`
  and `accelergy` as modules that do not import, and the six clones each with
  the path it was looked for at. `--skip-external` is named; ZigZag, the
  topologies and a traceback are not.
- **With the flag:** exit 0, 31 cells planned, 9 benchmark and 22 ablation over
  11 ablatable passes, all 31 written, and all 20 external fields of every cell
  null with a reason naming the flag, 620 in all. The per cell cost is this
  machine's and I bound it rather than predict it: between 0.2 and 1.5 seconds.

**The suite rows.** Developer shape **1135 passed, 18 skipped**: P13's 1131 and
18 plus the four tests this fix adds, all of which run everywhere. CI shape
**1120 passed, 33 skipped**: P13's 1116 and 33 plus the same four, and 1116 and
33 is what 34949062826's own pytest step reported, so the base is CI's rather
than the shim's. `test_external_tools.py` 11 passed under `NPU_EXTERNAL_TOOLS=1`
in the shim, and mypy clean in both shapes over the same 26 source files.

**The regression baseline.** Re-recording at the fix moves exactly three things
in `test/baseline/baseline.json`: the recorded sha, the pytest count from 1131
passed to 1135, and four test names. No cell and no golden byte moves, and
`--check` at the tip afterwards reports no drift.

**The nightly dispatched on `phase/p13b-nightly`:**

- `fuzz` green, and `mutation` and `flake` green and off, as on every night.
- `full-matrix` green. Its pytest step 1120 passed and 33 skipped, 0 failed.
- The benchmark step prints that `--skip-external` nulled the external fields,
  plans 217 cells, 63 benchmark and 154 ablation over 11 ablatable passes, and
  measures 217 with none reused. **Its runtime belongs to whichever runner it
  lands on, so it is a bound:** between 2.0 and 6.0 minutes, 0.55 to 1.66 seconds
  per cell, and I expect it near 34949062826's 3.07 minutes and 0.85 seconds,
  because the flag removes nothing that ran inside the loop.
- **No ablation outside the band**, no red at either `--mlir-timing` bound, the
  budget verdict inside 90 minutes, exit 0, and a `nightly-benchmark-results`
  artifact holding 217 cells and the runtime file.
- The whole job between 8 and 20 minutes; 34949062826's took 10m14s.

**What a red would mean, decided now rather than after.** This is the first run
on CI hardware of everything after P13's measurement loop. A red at the ablation
band or the budget is a finding about P13's suite on a second host and not about
this fix, and it is reported, not suppressed. A `PassStatisticsError` is D-0049
on a runner. An exit 2 means the flag did not reach the harness.

### Measured, beside what was predicted

**The rehearsal and both suite rows ran at `0c3cdfd`**, the commit that holds
the predictions above, from a clean tree. The rehearsal started at a one minute
load of 0.00 and the CI shape row at 0.42. The developer shape row followed it
and started at 0.46 with the five minute average still at 2.16 from the row
before, so counts are compared below and timings are not.

| Row | Predicted | Measured |
|---|---|---|
| shim, `conv_bn_relu_stack`, without the flag | exit 2 in under 30 seconds; no results directory and no file; eight things named, `scalesim` and `accelergy` as modules that do not import and the six clones with their paths; `--skip-external` named; no ZigZag, topologies or traceback | exit **2** after **1.07 seconds**; the results directory never created and **0** files; **eight** lines and exactly those; the flag named; ZigZag **0**, topologies **0**, tracebacks **0** |
| shim, the same model with the flag | exit 0; 31 cells, 9 benchmark and 22 ablation over 11 ablatable passes; all 31 written; 620 external fields null with the flag in the reason; 0.2 to 1.5 seconds per cell | exit **0**; **31** planned, **9** and **22** over **11**; **31** measured, 0 reused, 31 written; **620 of 620**; **0.49** seconds per cell, 0.25 minutes; worst `--mlir-timing` gap 0.0810 ms and no red at either bound |
| suite, developer shape | 1135 passed, 18 skipped | **1135 passed, 18 skipped**, 0 failed, 217.41 s |
| suite, CI shape | 1120 passed, 33 skipped | **1120 passed, 33 skipped**, 0 failed, 164.95 s |
| `test_external_tools.py` in the shim with `NPU_EXTERNAL_TOOLS=1` | 11 passed | **11 passed** |
| mypy | clean in both shapes over 26 source files | **clean in both**, 26 source files, the CI shape's under `--python-executable /usr/bin/python3` |

**Every clause held.** The shim was checked for being the image before it was
used: all three of `scalesim`, `accelergy` and `zigzag` refuse to import in it,
which is the assertion `ci.yml`'s external step makes, and `accelergy` is not on
its `PATH`. The refusal lists every absence rather than stopping at the first,
so a machine missing a binary and a clone learns both in one run rather than in
two. **On this machine with only the binary taken off `PATH`**, the modules and
clones all present, the same command exits 2 after 0.85 seconds with nothing
written and one line, `accelergy (the accelergy binary is not on PATH)`, which
is the half `missing_tools` exists to tell apart.

**The baseline, measured.** The re-record at `613bdb4`, from a machine at 0.04
and 0.27, moved exactly the three things predicted: the recorded sha, pytest
from 1131 passed to 1135 with 18 skipped unchanged, and the four tests by name,
in six added lines and two removed, committed alone as `2393196`. No cell moved
and all 21 golden tensors were rewritten byte identical.

**`--check` at `16fdb23`**, the commit that held this paragraph's place, from a
machine at 0.10 and 0.27: **no drift** in 227 seconds, 42 cells, 21 golden
tensors byte identical, largest movement against `-O0` 4.470e-08, pytest 1135
passed and 18 skipped.

### The dispatched nightly, measured

**Run 35022460726**,
<https://github.com/Olajide-Badejo/MLIR-Backend-for-a-Simulated-Edge-NPU/actions/runs/35022460726>,
dispatched on `phase/p13b-nightly` at `16fdb23` and started at 20:54 UTC on
2026-09-15. Every measured figure below is read from that run's own log, and the
prediction it is set against is the one above, unedited.

| Clause | Predicted | Measured on 35022460726 |
|---|---|---|
| the other three jobs | `fuzz` green; `mutation` and `flake` green and off | `mutation` and `flake` **green**, 4 seconds each, both off; `fuzz` on the line below this table |
| `full-matrix` | green; pytest 1120 passed, 33 skipped, 0 failed | **green in 10m20s**; pytest **1120 passed, 33 skipped**, none failed, 229.84 s |
| the opt out | the step prints that `--skip-external` nulled the external fields | **printed**, the harness's own opt out line |
| the plan | 217 cells, 63 benchmark and 154 ablation over 11 ablatable passes | **217** planned, **63** and **154** over **11** |
| the measurement | 217 measured, none reused | **217 measured, 0 reused** |
| runtime | 2.0 to 6.0 minutes and 0.55 to 1.66 seconds per cell, expected near 3.07 and 0.85 | **3.04 minutes, 0.84 seconds per cell** |
| the checks | no ablation outside the band, no red at either `--mlir-timing` bound, inside 90 minutes, exit 0 | **none outside the band**; worst upper gap **0.0678 ms** at SCCP in `lenet_batched-O2-tight-n4-fp32-normal-ablate-npu-fuse-bias`, **no red at either bound**; **inside the budget, 3.04 minutes against 90**; exit **0** |
| the artifact | `nightly-benchmark-results` holding 217 cells and the runtime file | present, 955976 bytes, **217 files: the cells, and not the runtime file** |
| the job | 8 to 20 minutes | **10m20s** |

**`fuzz`:** predicted green, measured **green in 31m19s**, and with it the whole
run concluded success.

**Every clause held but the artifact's, and that one is D-0065.** The upload
step reported "there will be 217 files uploaded". The harness wrote
`results-runtime.json`, because the line it prints with the per cell figure is
on the same branch as the write, and the step did not find it. The step names
two paths, `${{ runner.temp }}/results` and
`${{ runner.temp }}/results-runtime.json`, and only the first reaches the
container translated: the same step on 34949062826, with nothing to upload,
warned that it found no files at `/__w/_temp/results` and
`/home/runner/work/_temp/results-runtime.json`, one container path and one host
path. **It has never uploaded the runtime file**: 33731922379, P10's last green
night, uploaded 175 files for 175 cells, and both green uploads reported success
without a warning. Nothing reads that file from the artifact, and the figures it
carries are in the step's log, which is where this table read them, so no gate
was weaker for it. **D-0065** records it as a defect in the step rather than in
the harness, open, with its fix deferred to P15, which edits this workflow when
it turns the mutation and flake jobs on.

**0.84 seconds per cell is the first figure CI hardware has measured for the
suite as it stands**: 217 cells, with P12's parallel kernel and P13's three
passes in `-O2`, against the 15 seconds Section 2 still states. This run's own
projection line still printed "projected 54.2 minutes at 15.0 s per cell
(Section 2's planning figure, not yet measured here)", because the projection
reads the runtime file beside the results directory and every runner starts
without one. The last figure CI measured before it was 0.78 seconds over P10's
175 cells on 33731922379, and the two are different suites on different runners
rather than a trend.

**It is also the first benchmark step to complete on CI since 2026-09-03**, so
it is the first time the checks after the loop ran on a runner over P13's suite:
the deltas, all 154 ablation cells against the end to end band, and the budget
verdict. **They passed**, and inside the loop no cell went red at either timing
bound. D-0064 recorded that P13's ablation band had been checked on this machine
and nowhere else; it has now been checked on two.

---

**2026-12-22: the 3.0.0 era begins.** Every entry above this line belongs to
v1 and v2, the simulated edge NPU (tags `v1.0.0` and `v2.0.0`). Every entry
below it belongs to release 3.0.0, which targets the Intel NPU 5010 in the
owner's laptop. Defect ids continue from D-0073 and ADRs from 0015.

## 2026-12-22 Phase v3 P0: foundations

**What P0 set up.** An out of tree MLIR project against upstream LLVM 23.1.8
built natively with MSVC (ADR 0015), `npu-opt`, lit and GoogleTest on Windows
behind one `check-npu` target, the Python tooling and lock file, the NPU probe,
the ported dash lint and REUSE setup (ADR 0017), and a CI skeleton that gets
LLVM from a release asset and compiles NPU blobs offline (ADR 0016).

**Offline compilation, found rather than assumed.** The spec left open whether
OpenVINO can compile an NPU blob without the device. The property is
`NPU_PLATFORM` (`ov::intel_npu::platform`). Trying it on the laptop with
OpenVINO 2026.5.1 and driver 32.0.100.4841:

- `5010` and `NPU5010` are both accepted and give the same blob.
- With `NPU_COMPILER_TYPE=PLUGIN` (the compiler in the openvino wheel) the
  offline blob is byte identical to a default on-device compile's.
- `NPU_PLATFORM=4000` also compiles with `PLUGIN`, on a 5010 machine, and
  gives a different blob: the plugin compiler honours the platform and does
  not need the device.
- With `NPU_COMPILER_TYPE=DRIVER` the platforms with no matching device fail
  with "Could not find a valid NPU device for the provided configuration",
  and for 5010 the driver compiler's blob differs from the plugin compiler's.

So CI pins `PLUGIN`. The proof that it works with no NPU at all is the CI
`python` job, on a runner that has none; that has not run yet.

**The blob's ELF has sections no textbook reader accepts.** The first version
of the probe's ELF reader rejected the on-device blob: `program.metadata.cmx`
claimed 51200 bytes at offset 0 in a 45185 byte file. The NPU compiler writes
its on-chip memory allocations as vendor section types (0x8aaaaaac for the CMX
metadata, 0x8aaaaaad for the three `buffer.CMX_NN` sections) with a size and
no file bytes, at offset 0, much as NOBITS would. The reader now treats a
section at offset 0 as an allocation and still bounds checks every section
that has bytes. Recorded as D-0073. The probe model's blob is an ELF64
relocatable file with machine 0 and 44 sections: 15 PROGBITS, 9 RELA, 3 SYMTAB,
3 NOBITS, 2 STRTAB, 2 NOTE, a NULL, and seven sections of vendor types in the
0x8aaaaaaa range (MetadataSection, PlatformInfo, perf.metrics, the compiler
hash, a compatibility string and the CMX allocations).

**Two upstream API facts the scaffold met.** `mlir::registerAllPasses` has no
guard against a second call, and registering a pass pipeline twice is a fatal
error in `PassRegistry.cpp`, so `mlir::npu::registerAllPasses` wraps it in a
function local static. `DialectRegistry::getDialectNames` does not exist in
23.1.8; the accessor is `getRegisteredDialectNames`.

**Probe observations, not results.** On the device, the probe convolution
(1x8x32x32 input, 16 3x3 filters, bias, ReLU) ran at f16 with a maximum
|NPU - CPU| of 1.198e-3, 0.57 percent of the worst case rounding bound, and a
host inclusive synchronous median of about 195 us over 100 runs. These come
from one run with no committed result file, so law 3 keeps them out of the
README; P5 measures properly.

**The LLVM build was interrupted once.** The session that started it ended at
step 3846 of 5976, killing the compiler mid file; it was not a compiler error.
It was restarted from the same build directory and resumed where Ninja left
off.

## 2026-12-23 Phase v3 P0: the C++ side of the gate, and a path CI would have broken on

**The first build was green.** Against the finished LLVM 23.1.8 build tree,
the project configured, built in seven steps and passed `check-npu`, 7 of 7:
two smoke tests, the bindings test and the four GoogleTest cases. The only
noise was CMake scanning the MSVC `std` module interfaces, with a D9025
warning each, for a project that uses no C++20 modules;
`CMAKE_CXX_SCAN_FOR_MODULES` is now off.

**The packaged LLVM.** `scripts/package-llvm.ps1` installed the build tree into
`C:\dev\llvm-install` (3.7 GB) and zipped it to 1,029,893,053 bytes, under
GitHub's 2 GiB asset limit. Its first manifest serialised the embedded build
script as an object carrying `PSPath`, `PSDrive` and the current directory,
because `Get-Content -Raw` in Windows PowerShell returns a decorated string;
it now reads the file with `ReadAllText` and writes UTF-8 without a byte
order mark.

**Replaying CI found D-0074.** Running the `build-and-test` steps of
`ci.yml` against the extracted package passed, but printed a `SyntaxWarning:
invalid escape sequence '\d'` from `lit.site.cfg.py`. The interpreter path had
been given with backslashes, as `actions/setup-python` reports it, and CMake
wrote it verbatim into a Python string literal. On a hosted runner that path
contains `\x64`, which Python reads as the letter `d`. The Python path and the
bindings directory are now normalised to forward slashes in `CMakeLists.txt`,
and the replay is clean, 7 of 7.

**The FindPython two prefix trap** that the LLVM build hit (only
`Python3_EXECUTABLE` given, so the `Python_` lookup found a 3.15 and nanobind
built `cp315` modules) is recorded in `docs/BUILD.md`. This project now stops
at configure if the two names point at different interpreters.

## 2026-12-23 Phase v3 P1: the hardware walking skeleton

**What P1 built.** `npu-run` executes an OpenVINO-compiled blob on the NPU
through Level Zero, with the headers vendored and the loader loaded from
System32 at run time (ADR 0018, ADR 0019). `npu-objdump` inventories a
blob through `llvm::object` (ADR 0020). `scripts/oracle_run.py` and
`scripts/profile_crosscheck.py` compare npu-run with OpenVINO on four
reference models, and their results are committed under `experiments/p1/`.

**The driver, as found.** Loader 1.29.0, Level Zero API 1.16,
`ZE_extension_graph` 1.18 (all 31 table entries filled),
`ZE_extension_profiling_data` 1.0 (all 7), `ZE_extension_driver_npu` 1.0,
and seven more extensions listed in the manifest. The device is "Intel(R)
AI Boost", 0x8086:0xB03E, 3 slices, a 19.2 MHz timestamp timer with 64
valid bits and no kernel timestamps; its compiler reports 8.2, the plugin's
8.5. Three surprises on the way, each now a comment where it bit:
`graphFormatsSupported` is 2, not the bit the header suggests, so it is
recorded rather than checked; `zeEventCreate` refuses
`ZE_EVENT_SCOPE_FLAG_HOST` with an invalid enumeration error, so the scope
flags are 0, as OpenVINO's are; and the extension table must be asked for
at `min(driver, header)` version, as OpenVINO does.

**A profile that never changed (D-0076).** The first distribution of 50
profiled runs had min equal to max for every layer. The driver fills a
profiling query on the first execution it is attached to and returns that
record on every later read. OpenVINO shows the same from the outside: one
request's profile is identical on every `infer`. npu-run now takes a fresh
query per profiled run, outside the timed region, and the cross-check
creates a fresh OpenVINO request per sample.

**Bitwise, and deterministic.** All four models (conv, matmul, an
elementwise chain that runs on the SHAVE cores, a small CNN) give outputs
that are bit for bit OpenVINO's, over 50 runs per path in 5 processes, with
one distinct output hash per path and two compiles giving the same blob.
The correctness baseline is therefore equality per blob and driver, with no
tolerance (ADR 0021). The gate's ability to fail was shown with
`--inject-flip`: one flipped bit, max 1 ulp, exit 1.

**SHAVE times are bimodal.** The profile cross-check agrees on every layer's
name, order, type and execution unit, and DPU and DMA layer times agree to
about 1 us. SHAVE layers do not: OpenVINO's medians are about 21 to 48 us
where npu-run's are 6 to 9 us, and so does the one DPU layer that runs
after a SHAVE layer (eltwise's `Subtract_66`), which suggests a layer's
duration includes waiting for its predecessor. Looking at npu-run's per run samples explained it.
A SHAVE layer takes either about 6 us or about 28 to 40 us, and which mode a
run lands in depends on what ran before: with no warmup most of 15 runs were
slow, with one warmup most were fast. OpenVINO profiles the first inference
of each fresh request, so it samples the slow mode. Neither tool is wrong;
the report keeps every sample of both and says so in its notes, and the
verdict is on names, types and units, not on SHAVE medians. Why the SHAVE
cores have two speeds is not known from public information; a later phase
that models SHAVE cost has to measure it rather than assume a single number.

**The fuzz test found a real abort (D-0077).** The 400 case default passed;
a 5000 case campaign hit a bit flip in the section name table that made
`llvm::json` assert on invalid UTF-8. Every offset and size had been bounds
checked, but names were trusted as text. They are now escaped as they are
read; 5000 cases on each blob pass.

**The offline compile is the device compile.** `probe_npu.py --offline`
(`NPU_PLATFORM=5010`, plugin compiler) produces exactly the blob that the
on-device compile of the same model does (SHA-256 `ce74c15b...`), which is
also the committed lit fixture. CI's offline blob is therefore the real
thing, for this compiler version.

**Descriptor counts without decoding.** Every task section of a family was
a whole multiple of one stride across the eight reference blobs (DPU
invariant 352 bytes, variant 224, DMA 224, SHAVE invocation 96, range 40,
barrier 24). npu-objdump divides by these, labels the result inferred, and
refuses to guess on another platform or an uneven size.

**No hang.** No device wait timed out and the watchdog never fired in P1,
so `docs/BUILD.md` has no recovery procedure yet.

## 2026-12-23 Phase v3 P2: the `npu` dialect

**What P2 built.** The `npu` dialect: 22 ops, a verifier for each on shared
shape arithmetic, explicit quantize and dequantize ops, a generated
reference with a staleness gate, the law 2 reachability checker and a
mechanical coverage check. The op set came from a census of the suite, run
before any op was written (ADR 0022).

**The census, and the bias that was not there.** `scripts/op_census.py`
exports the four torchvision CNNs, ViT-Tiny and v2's seven synthetic models
at opset 23 in a scratch venv (torch 2.16.0, timm 1.0.32, onnx 1.24.0),
and records every op type, count and attribute variant. The first run had
no bias on any Conv and on two Gemms. A freshly initialised BatchNorm folds
into a zero bias, and the exporter's optimizer drops a zero bias, so random
weights gave graphs no trained model would. Perturbing every constant
valued tensor before export fixed it, and the finding is in
`experiments/p2/README.md`. Every trained export matches PyTorch in
onnxruntime to 1.2e-5 or better, and every synthetic model has exactly the
node counts v2's generator expects.

**What the census decided.** 28 ONNX op types, and some answers that were
not obvious beforehand: BatchNormalization never survives a trained export
(only v2's `conv_bn_relu_stack` keeps one), every global pool in a trained
CNN is a `ReduceMean`, every Gemm is a plain fully connected layer, no pool
uses `ceil_mode` or dilation, and at opset 23 ViT's attention is a single
`Attention` node. So there is an attention op and no softmax op, which
holds only while the opset is 23; P3 pins the opset and ADR 0022 says what
to redo if it pins a lower one.

**Quantization (ADR 0024).** FakeQuantize-1, read from the OpenVINO
specification, is float in and float out; there is no integer tensor in
it. Explicit `npu.quantize` and `npu.dequantize` ops map onto it and onto
the weight Convert and Multiply pattern one to one, where `!quant.uniform`
element types would have needed every compute op to accept them. The
exactness of the substitution is derived in the ADR; the rounding of ties
and whether the 5010 compiler produces INT8 work from it are left to P7 to
measure.

**One diagnostic per rule, and a convention that makes it checkable.**
Every verifier diagnostic is written `emitOpError() << "<literal>" ...`
with a first literal no other shares, so `scripts/dialect_coverage.py` can
read the rules out of NPUOps.cpp and find each one's expected-error in the
lit files, without a hand kept table. A diagnostic written any other way is
refused by the script. The check found four unary ops with no generic form
test, which were added.

**MSVC prints infinity as `INF`.** The first clamp diagnostic printed its
bounds as C++ floats, and the test expected `inf`. Diagnostics now print
float attributes, which MLIR spells the same everywhere (`0x7F800000`).

**CMake writes CRLF on Windows.** The reference came out with CRLF line
endings although mlir-tblgen wrote LF: `file(WRITE)` writes text mode on
Windows. Git normalises on commit, so the gate would still have passed, but
every local regeneration showed a modified file. The copy script now
writes through `file(CONFIGURE ... NEWLINE_STYLE UNIX)` with every `@`
escaped, and a regeneration is byte identical to the committed file.

**Reachability with nothing reachable yet.** v2's checker called a layer
whose phase had not landed "not decidable" and passed it, which at P2
would have passed every op on every layer. The 3.0.0 checker treats no
evidence as a gap, and a layer counts as met only through an evidence file
the producing phase writes. So every op carries dated exemptions now, 42
resolving at P3 and 90 at P4, and `--due P4` at the P4 gate fails any that
remain. Quantize and dequantize can meet that deadline only if P4 builds a
quantized microbenchmark; that is an open question for the owner.

**Gates shown red.** The staleness gate on an ODS edit and on a hand edit
of the committed reference; reachability with one exemption removed;
coverage with one expected-error removed. Each exit 1 with the cause
named.

## 2026-12-23 Phase v3 P3: the ONNX frontend and the model suite

**What P3 built.** The ONNX importer for the 28 census op types, the numpy
reference interpreter with a tolerance derived from the computation, the
model suite as a hashed manifest with a fetch and export script, the
reachability evidence for the import and model layers, CI for all of it,
and the evaluation dataset loader. ADRs 0026 to 0031.

**Analytic error bounds could not be made to fail and pass at once.** The
first tolerance propagated a worst case bound, `|W| |error|`, layer by
layer. On LeNet it gave 0.0155 for an output of 0.177, and on ResNet-18 it
passed 1e22 for outputs of magnitude 23: a bound that cannot fail. The
second propagated a standard deviation, with independent and shared terms
through each linear map: 309 on ResNet-18, and NaN on ViT-Tiny, where every
LayerNorm amplified the upstream bound about tenfold. Both were linear
models of a nonlinear graph and both ignored cancellation. The chosen fix
runs the graph 16 more times in the same pass, each op's result perturbed
by a uniform fraction of its own rounding scale, and takes the spread
(Monte Carlo arithmetic, ADR 0029). On the census models with random
weights the worst ratio of error to tolerance was 0.083; with real weights
the whole suite stays at or below 0.42, and injected faults (transposed
pads, an epsilon off by ten, an f16 rounded answer) fail it.

**A quadratic scan in the verifier round trip.** The first import of
ResNet-18 took 12 to 23 s. `reject_discardable_attributes` sliced the
remaining module text at every match, quadratic in a 93 MB module; a first
fix with the regex `"(?:[^"\\]|\\.)*"` for string literals was still slow,
because the alternation backtracks per character. Scanning line by line,
with the unrolled `"[^"\\]*(?:\\.[^"\\]*)*"`, brought ResNet-18 to 3.3 s.

**A constructor that was in the wrong class.** `ONNXImportError.__init__`,
which stores the rule, had been placed under `VerificationError` during the
port. Every refusal still raised, so nothing failed until the refusal tests
read `.rule`; it would also have broken every one argument
`VerificationError`. The constructor now refuses a rule outside the
catalogue, and a test reads the package source so no rule escapes it.

**The exporter writes the exporting machine's paths into the model.** Each
node of a dynamo export carries `pkg.torch.onnx.stack_trace` metadata with
absolute paths into site-packages, under the user's profile. A hash of the
raw file would pin a venv path, and the file would leak it into any
artefact. The manifest hashes the canonical form, with every doc string and
metadata entry cleared; with that, two exports in fresh processes into
empty caches gave identical hashes for all 38 members.

**The wnid table from memory was wrong.** The Imagenette label table was
first written with `n03888605` for the parachute. Checked against timm's
ImageNet synset list, that wnid is "parallel bars" (index 702); the
archive's folder and the list say `n03888257` (701). The table is now a
test against timm's list and torchvision's names. A 1 in 10 smoke run of
the five trained models on Imagenette gave top-1 between 0.79 and 0.88.

**The QDQ microbenchmarks closed a P4 gap at P3.** The INT8 QDQ
microbenchmarks import with explicit `npu.quantize` and `npu.dequantize`,
so the model evidence covers both ops, and the checker refuses an
exemption whose gap has closed: their `model` entries, planned for P4 in
ADR 0024, were deleted with the P3 entries. Running them on the NPU stays
P4's.

**Gates shown red.** clang-format on an appended misformatted line (exit
123); a tampered weight file (renamed `.rejected`, exit 1); an export hash
changed in the manifest (exit 1); a tampered cached export (the suite test
fails on the hash); the P2 exemptions against the P3 evidence (44 stale
entries); a P3 entry under `--due P3`; the reference tolerance on three
injected importer faults and an f16 answer.

## 2026-12-23 Phase v3 P4, part A: the ovir dialect, the serializer, npu-compile and the first NPU runs

**What part A built.** The `ovir` dialect (24 ops, 55 verifier rules), the
-O0 lowering from `npu` with the f16 precision policy, the OpenVINO IR
serializer in `npu-translate`, the `npu-compile` driver with a manifest per
compile, a coverage check for all three layers, and the first models this
project compiled running on the NPU. ADRs 0032 to 0035.

**OpenVINO reads a `Constant` layer as an empty one.** The serializer
first wrote constants with the specification's name, `Constant`.
`read_model` accepted the file, and `compile_model` on the CPU then failed
with `size == 0 || data != nullptr`: the reader loads weights only for
`type="Const"`, the spelling its own serializer writes (D-0079, ADR 0035).
Every probe of OpenVINO's behaviour (Clamp with min above max, Concat's
negative axis, broadcasting, Slice-8 with negative steps, FakeQuantize
levels) was run before the matching verifier rule was written; one rule is
stricter than OpenVINO (levels of at least 2, as the specification says).

**The first end to end run found a P3 defect.** The P1 `eltwise` shape has
a scalar initializer, and the importer wrote it as `tensor<1xf32>` on a
rank 0 constant, because `np.ascontiguousarray` returns at least one
dimension. `npu-opt` refused it, as ADR 0028 intends; no suite model has a
scalar initializer, so P3 never met one (D-0078).

**The reference interpreter's samples reached layer norm's parameters.**
Computing the error scales for an f16 evaluation perturbs every float
constant once, so a constant gets a sample axis it never had in P3, and
layer norm's scale and bias then broadcast against the wrong axis. They are
reshaped behind the sample axis now; the P3 tests are unchanged.

**FakeQuantize is not QuantizeLinear followed by DequantizeLinear, bit for
bit.** On the CPU, at f32, the lowered pair differs from the exact
quantize and dequantize by float noise only where the exact result is 0
(OpenVINO computes the grid from the limits); at f16, where the limits are
rounded, a per channel grid moves and values near a tie land one step
away. The CPU test holds FakeQuantize outputs to one quantization step, and
the question goes to part B, which runs the QDQ members on the NPU.

**The IR's precision decision is not moot, measured.** The NPU computes in
f16 and the plugin refuses `INFERENCE_PRECISION_HINT=f32`, so it could
seem that the IR's types do not matter. The f32 IR of each part A member
compiled for the NPU gives another blob and outputs that differ by up to
0.00195 from the f16 IR's (ADR 0033).

**The driver's compiler caches what it compiled.** A DRIVER compile of an
IR compiled before took 2 to 4 ms, against 100 to 140 ms with
`NPU_BYPASS_UMD_CACHING=YES`; PLUGIN compiles always compile. That, with
offline compilation and the wheel pinning the compiler, is why npu-compile
pins PLUGIN and every manifest records both cache settings (ADR 0034).

**The provisional tolerance is loose.** All seven members pass at a worst
ratio of 0.056; on the P1 `cnn` shape the bound is 0.64 for outputs up to
0.70, because the f16 sum of 1024 terms sets it. It is labelled
provisional, and part B derives the real one from measurements of the
NPU's kernels.

**The local gate at the end of part A.** check-npu 107 of 107 in both
builds; pytest 441 passed and 4 skipped (the export stack and Pillow are
not in the development venv), with the NPU test run on the device; reuse,
dash-lint, black, ruff, mypy, clang-format 19.1.5, the dialect coverage and
the ovir coverage clean. Each new gate was shown red: nine broken copies
for the ovir coverage, a hand edit for the OVIR reference, `--inject flip`
and `--inject offset` for the NPU agreement, the old line for D-0078, and a
changed IR for the structural comparison.

## 2026-12-23 Phase v3 P4, part B: the whole suite on the NPU, the FP16 tolerance, law 2 closed

**What part B built.** The accumulation study, a tolerance model of the
NPU's own arithmetic with its constants measured on the device, the whole
suite run on the NPU under it, the QDQ members' profile, the serializer
fuzz test, the four P4 law 2 evidence files, and CI's offline compile of
every suite member. ADRs 0036 to 0038.

**The accumulation question has a clean answer.** Six probes with
patterns whose rounding under ten summation hypotheses differs, compared
as f32 bits: f16 accumulation is refuted for every contraction, products
are exact, and `4096^2 + 1 - 4096^2` comes back 0, so the accumulator is
f32 and no wider. The first comparison cast every hypothesis to f16 before
comparing, which made the convolutions look f16 consistent; they write
their f32 total (the output Convert is fused), and comparing f32 bits with
`_f32` variants of each hypothesis showed it. The average pool does stage
its sums in f16 (ADR 0036).

**The NPU's kernels are tighter than onnxruntime's constants assumed.**
Gelu is the worst elementary kernel at 2.20 f16 units (constant 8), the
softmax 11.35 (constant 32). Below f16's normal range the softmax returns 0,
a flush, so its floor is 2^-14 and not the gradual underflow `UNDERFLOW`
assumes (ADR 0037).

**The first full suite run failed one member at ratio 159.**
`mb_elementwise_mul_c112_h14_channel_f32` came back as exactly
`f32(ftz(f16(x)) * ftz(f16(s)))` on all 21952 elements: two inputs below
2^-14 had become 0 and the model assumed gradual underflow at the entry
Convert. A probe of every f16 subnormal through a Mul, from f32 and from
f16 inputs, placed the flush in the f32 to f16 conversion: as f16 inputs
the same values survive, and products in the subnormal range round with
gradual underflow. The model gained the flush at the entry, measured and
tested, and is the one widening of part B, recorded as a finding (ADR
0037). The rerun passes all 38.

**The FakeQuantize question was decided on the device, and found an
Intel compiler defect on the way.** Through a 1x1 convolution with int8
identity weights at scale 1, the NPU's levels inside the range are exactly
the f16 limit grid's, ties rounded up, so the -O0 form stands and the
reference interpreter bounds the difference from ONNX's grid
deterministically (ADR 0038). The same probe showed a per tensor quantizer
there passing its out of range inputs through unclamped, and a standalone
per tensor QuantizeLinear and DequantizeLinear pair is dropped entirely,
Converts included (D-0080, upstream, open). The suite's QDQ members are not
affected: their quantizer clamps, and their profile shows it as a DPU layer.
The first attempt to read the grid inferred levels from the outputs of
the standalone pair, which was circular; the identity convolution fixed
that.

**A stochastic model cannot bound a quantizer.** P3's tolerance moves the
quantizer's input and lets samples round either way; with the device's
grid differing from ONNX's by a known amount, an element near a level
boundary can be one step away in a way no spread estimates. The discrete
model finds every level the device may choose and carries the step through
the following ops as a deterministic bound; an op with no rule raises by
name. Two small terms came from tests that failed: the grid value's own
f16 rounding (a value at 0 was off by the grid offset), and an f32
implementation's arithmetic (1.2e-7 on the CPU check).

**The serializer fuzz test found five defects in its first runs.**
D-0081 to D-0085: AvgPool with exclude_pad and a pad as large as the
kernel, an MVN axis named twice (which the op's description already
forbade), Slice derived with Python's rule where Slice-8 clamps a negative
step's start to 0, a negative FakeQuantize levels read back unsigned, and
a model whose only constant is empty, whose 0 byte weights file OpenVINO
reads as no buffer. Part A had probed Slice with negative steps before
writing the rule; the probe missed the start before the first element.
After the fixes, 10000 seeds give 5888 serialized, 299 deliberately broken
and still valid, 3813 refused under 212 distinct diagnostics, and no
failure.

**Law 2 is closed by what the suite did.** `npu_agreement.py --suite`
writes the lowering, serialization, compiler and execution evidence from
the stages each member passed; all 22 ops are covered, the exemption block
is empty, and `check-reachability.py --due P4` passes.

**The bound is weak where the model compounds most.** On
`mobilenet_v3_small` and `efficientnet_b0` the median bound is about one
logit, against errors of 0.065 and 0.008. Eight standard deviations of
many compounded f16 roundings is what the model says; top-1 agreement (15
and 14 of 16) is reported beside it as a sanity signal; onnxruntime's
smallest top two margin over those inputs is 0.016 and 0.002 logits.

The gate at the end of part B: `check.cmd` passes 108 of 108 lit tests in both builds; pytest
passes 501 and skips 4, the tests that need the suite's export stack; the suite venv passes 77
(38 offline compiles for the 5010, 38 agreements on the NPU, 1 export). ruff, black, mypy,
clang-format 19.1.5, reuse and the dash lint are clean; check-reachability passes, also with
`--due P4`, and both coverage checks pass. Each new gate was seen red: the agreement script
with an injected flip or offset, the constants test with a smaller constant, the offline
compile with platform 9999, `check-reachability.py --due P4` while exemptions remained, and the fuzz test
at seed 61 before the serializer fixes.

## 2026-12-24 Phase v3 P5: measurement, the variance studies, baselines

**What P5 built.** The result schema, manifest, content hash, prediction
tooling and regression baseline, ported from v2 at e1a94d3 (ADR 0039); the
benchmark harness with latency, throughput through OpenVINO's asynchronous
API and compile time cells (ADR 0040); two variance studies over all 38
members and a clock ramp measurement (ADR 0041); the energy source
inventory (ADR 0042); coverage floors (ADR 0043); the README's measured
section with a traceability test. npu-run gained `--idle-us`,
`--warmup-ms`, and layer profiles lined up by name.

**The first study measured the NPU's clock, not its noise.** Six sessions
of 20 warmup runs and 200 timed runs gave a median device session range of
22.6 percent and a median within session IQR of 10.1 percent of the
median, both above the prediction's brackets. The samples were not
scattered: within a session the trained models' device time fell steadily
(`resnet18` from about 810 to about 520 us), with a lag one
autocorrelation near 1. Four seconds of back to back runs from idle showed
the whole shape: device time halves over the first 300 to 700 ms and then
holds. The harness now warms up for 2000 ms, and a second study, with its
own prediction committed first, measured the settled device.

**The settled device is quiet inside a session and less so between them.**
With 20 runs and 2000 ms of warmup, every member was faster than in the
first study, and the median within session device IQR fell to 2.3 percent
(predicted 0.5 to 4). Between sessions it did not settle as far as
predicted: the median device session range was 10.8 percent (predicted 1
to 6) and the worst 51.6 percent, on `mb_qdq_matmul_per_channel_i8`. The
small members switch between clock levels even when settled; the five
trained models do not, with an IQR of 0.25 to 0.55 percent and a session
range of 2.9 to 10.6 percent. Host latency's median session range was 24.2
percent, inside its bracket. Five of the eight points were met; the
prediction file was not edited. Cells run 200 timed runs, the most any
member needed for host latency.

**The first regression check on an unchanged tree raised two false
alarms.** Both were timing only and both fell back inside their bands in a
fresh session, so a timing-only violation is now measured again before it
counts (ADR 0041). The rule was added after that check and is reported as
such. The second full check passed 37 of 38: `mb_depthwise_c144_h56_s1_f32`
was cleared by its confirmation session, and `conv_bn_relu_stack` stayed
out, at 31.88 us against a band of 27.80 to 31.81 us and 35.57 us when
confirmed. The laptop's ACPI thermal zone (the firmware's view, not an NPU
die reading) read 38 to 43 degrees in the check and 39 in the confirming
session, against 31 to 43, median 36, over the second study's sessions.
The band was not widened after the fact; whether bands from one evening
hold on another day is what the band robustness study below asks.

**The profile mixed layers.** The first study's summary refused to pool
`efficientnet_b0`'s layers because two sessions listed them in different
orders. npu-run had summarised position `l` of every run as one layer, and
the driver's order moves from run to run where branches run side by side,
in 20 to 28 of 30 runs on the branched trained models (D-0086). Layers are
now lined up by name. Fixing that exposed a second fault: the first timed
run read a profiling query attached since the first warmup run, which
after a two second warmup read back nothing (D-0087).

**Bimodality follows the clock, not the SHAVE.** The brief expected the
two modes to sit on SHAVE layers. Of 250 bimodal layers in 34 of 38
members, 198 run on the DPU, 27 on the SHAVE (of 51 SHAVE layers) and 25
are DMA. The share of runs in the slow mode is 1.00 cold or after only 20
warmup runs, 0.27 once settled, and 0.93 to 1.00 again with an idle gap of
1 ms or more between runs, where device time is 2.7 to 3.2 times the
settled value. The mechanism behind the clock is not observable from user
space and stays unverified.

**No energy per inference.** Windows exposes the package RAPL counters
through the Energy Meter performance counters, without elevation, but no
NPU domain; the Power Meter reads zero and SRUM needs elevation. The
package draws 1.68 W idle (with a 1.13 W range) and 17.30 W running
`resnet18`, but that is the whole SoC, so energy per inference stays null
with its reason (ADR 0042).

**Python has a floor; C++ has a measurement and a recorded gap.** The
Windows python job's run (no built tools, no NPU) covers 40.8 percent of
7314 statements; the floor is 39.0 and CI enforces it. For C++,
Microsoft's code coverage console, which ships with the Build Tools,
covers a GoogleTest binary it launches directly: the four unit test
binaries together cover 40.9 percent of the 1655 lines linked into them.
It does not follow lit's process chain, so the lit suite, which drives
`npu-opt`, reports nothing, and static instrumentation fails on the 128 MB
`npu-opt.exe`. A number that leaves out the compiler is not a floor for
the compiler, so no C++ floor is set (ADR 0043).

**The gate.** At 98191ad: `check-npu` 113 of 113 in both builds; pytest
570 passed and 4 skipped, with the tools and the NPU; ruff, black, mypy,
clang-format, reuse and the dash lint clean; reachability (also `--due P4`),
dialect and OVIR coverage, the baseline's verify and the README check pass.
Each new gate was shown to go red: an edited band, an edited README number,
a coverage floor above the measurement, an injected hash change and an
injected slowdown on the NPU, and a prediction committed after its
measurement.

### P5, continued: the band robustness study

**Why.** After the gate above, an independent full check on a warm laptop
put `mb_depthwise_c144_h56_s1_f32` outside its device band once (121.35 us
against 94.44 to 110.74), cleared only by its confirming session. Across
three checks, four different members had left a band on the unchanged
tree. Six sessions in 80 minutes at one thermal state undersample the
conditions a check runs in. The band rule and the confirm rule stayed as
they were, and no band was touched by hand; the question was whether more
sessions, under the conditions that broke the bands, give bands that hold.

**The prediction came first** (`p5-band-robustness`, 92cfae6), with its
acceptance criterion: the re-derived bands pass only if two fresh
validation checks, one cold and one warm, have zero confirmed failures.

**The study.** `scripts/band_study.py` ran 8 sessions from 04:18 to 08:35
UTC, alternating cold (30 minutes with no NPU work and no heavy CPU work
from this project) and warm (directly after 10 minutes of clean rebuilds of
`build-ci`, 32 or 33 rounds), with a 30 minute free window after each warm
session for other work. The condition, the ACPI thermal zone and the power
mode are in every manifest. The zone read 30 degrees at the start of every
cold session and 62 at the start of every warm one. Against the second
study's bands, 23 of 608 member, metric and session pairs fell outside:
11 cold, 12 warm, 18 slower, 5 faster. The heat did not matter; the small
members' switching between clock levels did, and the trained models were
2 to 7 percent faster than in the night study and steadier.

**The bands, re-derived** from all 14 sessions with the unchanged rule:
the median device half width went from 13.6 to 23.3 percent of the centre
(29 wider), the median host half width from 34.9 to 37.6 percent (23
wider), and five host bands now have a lower limit below zero, printed as
`0 (slowdown only)`.

**Validation passed.** A cold check (09:07 UTC, after 30 minutes idle) and
a warm one (09:22 UTC, after 10.1 minutes of rebuilds), in fresh sessions,
both passed all 38 members with zero confirmed failures. Three single
session excursions, `lenet` device time in the cold check and
`mb_matmul_m197_k192_n576_f16` device time and host latency in the warm
one, were cleared by their confirming sessions. The prediction's five
points were met, the warm against cold point only on the letter (12
against 11) and the validation excursions at the limit (3 of at most 3).
ADR 0044 has the detail.

**Small fixes alongside.** `regression_baseline.py --out` became
`--baseline`, since `check` and `verify` read the file it names; a band
whose lower limit is below zero prints as `0 (slowdown only)`; the thermal
readings in this entry are the laptop's ACPI zone, not an NPU die.

**The gate, again.** At 9bcbb15: `check-npu` 113 of 113 in both builds;
pytest 576 passed and 4 skipped, with the tools and the NPU; every lint and
repository check clean; `verify` red on an edited band, the schema red on an
unknown condition.

Bands before (the second study) and after (both studies), per member, as
low to high in us, and the half width in percent of the centre:

| Member | Device old | Device new | Dev half % old to new | Host old | Host new | Host half % old to new |
|---|---|---|---|---|---|---|
| conv_bn_relu_stack | 27.8 to 31.8 | 18.6 to 41.9 | 6.7 to 38.5 | 58.3 to 90.8 | 54.5 to 96.4 | 21.8 to 27.8 |
| depthwise_separable | 15.6 to 34.5 | 12.4 to 35.6 | 37.8 to 48.2 | 55.0 to 82.2 | 52.4 to 83.1 | 19.8 to 22.6 |
| dilated_stack | 17.4 to 46.3 | 17.5 to 46.3 | 45.3 to 45.2 | 60.1 to 97.3 | 53.0 to 109.7 | 23.6 to 34.9 |
| efficientnet_b0 | 427.1 to 466.9 | 413.7 to 462.3 | 4.5 to 5.5 | 509.1 to 600.0 | 402.2 to 683.9 | 8.2 to 25.9 |
| inception_block | 17.1 to 45.9 | 15.1 to 46.6 | 45.8 to 51.1 | 58.4 to 104.7 | 45.6 to 103.5 | 28.4 to 38.8 |
| lenet | 29.8 to 36.5 | 29.0 to 36.7 | 10.1 to 11.7 | 37.2 to 105.0 | 26.2 to 121.8 | 47.7 to 64.6 |
| lenet_batched | 44.1 to 62.3 | 38.2 to 65.7 | 17.1 to 26.5 | 80.6 to 102.9 | 0 (slowdown only) to 275.4 | 12.1 to 197.1 |
| mb_conv_c24_h56_k1_f16 | 44.4 to 84.9 | 42.6 to 88.2 | 31.3 to 34.9 | 0 (slowdown only) to 232.2 | 0 (slowdown only) to 230.5 | 121.4 to 116.1 |
| mb_conv_c24_h56_k1_f32 | 15.6 to 110.1 | 15.4 to 110.2 | 75.2 to 75.5 | 63.7 to 147.6 | 65.5 to 147.0 | 39.7 to 38.4 |
| mb_conv_c256_h14_k3_f16 | 56.1 to 60.5 | 52.1 to 64.4 | 3.7 to 10.6 | 55.2 to 144.1 | 50.0 to 147.3 | 44.6 to 49.3 |
| mb_conv_c256_h14_k3_f32 | 56.8 to 68.7 | 54.8 to 69.8 | 9.5 to 12.0 | 90.7 to 122.6 | 0 (slowdown only) to 237.2 | 15.0 to 127.1 |
| mb_conv_c64_h56_k3_f16 | 46.9 to 58.9 | 46.9 to 58.9 | 11.4 to 11.4 | 82.6 to 102.6 | 80.9 to 105.5 | 10.8 to 13.2 |
| mb_conv_c64_h56_k3_f32 | 56.4 to 80.0 | 52.2 to 86.1 | 17.3 to 24.5 | 36.2 to 194.1 | 35.7 to 194.2 | 68.6 to 68.9 |
| mb_depthwise_c144_h56_s1_f16 | 65.5 to 96.1 | 60.1 to 97.9 | 18.9 to 23.9 | 91.2 to 154.0 | 0 (slowdown only) to 417.0 | 25.6 to 244.5 |
| mb_depthwise_c144_h56_s1_f32 | 94.4 to 110.7 | 52.6 to 150.8 | 7.9 to 48.2 | 25.6 to 268.7 | 4.4 to 285.0 | 82.6 to 97.0 |
| mb_depthwise_c144_h56_s2_f16 | 53.3 to 61.5 | 44.3 to 70.2 | 7.2 to 22.6 | 48.2 to 146.9 | 0 (slowdown only) to 237.7 | 50.6 to 143.3 |
| mb_depthwise_c144_h56_s2_f32 | 66.5 to 84.5 | 67.1 to 82.8 | 11.9 to 10.5 | 98.9 to 155.9 | 77.8 to 158.7 | 22.4 to 34.2 |
| mb_elementwise_add_c64_h56_f16 | 27.8 to 41.2 | 28.2 to 40.0 | 19.5 to 17.3 | 51.5 to 98.5 | 51.8 to 98.4 | 31.3 to 31.0 |
| mb_elementwise_add_c64_h56_f32 | 39.1 to 59.6 | 31.2 to 69.1 | 20.8 to 37.7 | 75.5 to 102.7 | 67.4 to 110.6 | 15.3 to 24.3 |
| mb_elementwise_mul_c112_h14_channel_f16 | 4.8 to 60.8 | 6.1 to 60.3 | 85.3 to 81.7 | 26.1 to 116.1 | 35.4 to 113.0 | 63.3 to 52.3 |
| mb_elementwise_mul_c112_h14_channel_f32 | 28.1 to 36.4 | 28.0 to 35.0 | 12.8 to 11.1 | 22.1 to 124.4 | 16.6 to 126.3 | 69.9 to 76.8 |
| mb_matmul_m197_k192_n576_f16 | 27.6 to 35.7 | 26.3 to 37.2 | 12.8 to 17.2 | 53.8 to 96.9 | 53.8 to 92.9 | 28.6 to 26.6 |
| mb_matmul_m197_k192_n576_f32 | 11.2 to 67.8 | 13.5 to 67.1 | 71.5 to 66.5 | 41.0 to 112.6 | 45.1 to 111.2 | 46.6 to 42.4 |
| mb_matmul_m197_k768_n192_f16 | 30.6 to 36.2 | 24.1 to 43.0 | 8.3 to 28.1 | 63.5 to 89.3 | 57.0 to 101.1 | 16.9 to 28.0 |
| mb_matmul_m197_k768_n192_f32 | 31.0 to 41.8 | 30.9 to 41.9 | 14.8 to 15.1 | 54.7 to 100.4 | 55.3 to 100.2 | 29.5 to 28.9 |
| mb_pooling_avg_c64_h56_k2s2_f16 | 36.6 to 41.9 | 31.2 to 47.3 | 6.8 to 20.6 | 52.6 to 110.8 | 57.0 to 109.3 | 35.6 to 31.5 |
| mb_pooling_avg_c64_h56_k2s2_f32 | 50.6 to 67.4 | 50.0 to 69.2 | 14.2 to 16.1 | 52.9 to 146.2 | 52.9 to 146.2 | 46.9 to 46.9 |
| mb_pooling_max_c64_h112_k3s2_f16 | 55.3 to 68.0 | 52.0 to 69.0 | 10.3 to 14.1 | 51.0 to 152.1 | 48.5 to 152.9 | 49.8 to 51.8 |
| mb_pooling_max_c64_h112_k3s2_f32 | 98.9 to 117.8 | 89.1 to 124.1 | 8.7 to 16.4 | 90.0 to 320.9 | 85.0 to 320.5 | 56.2 to 58.1 |
| mb_qdq_conv_per_channel_i8 | 24.0 to 46.9 | 17.5 to 49.0 | 32.4 to 47.4 | 55.4 to 113.0 | 56.8 to 108.9 | 34.2 to 31.5 |
| mb_qdq_conv_per_tensor_i8 | 13.5 to 54.7 | 11.6 to 55.4 | 60.5 to 65.3 | 47.8 to 105.7 | 47.8 to 105.7 | 37.7 to 37.7 |
| mb_qdq_matmul_per_channel_i8 | 0.5 to 75.5 | 3.8 to 74.8 | 98.8 to 90.4 | 47.2 to 112.9 | 60.1 to 114.2 | 41.0 to 31.1 |
| mb_qdq_matmul_per_tensor_i8 | 25.0 to 69.0 | 12.9 to 73.1 | 46.9 to 70.1 | 27.2 to 138.9 | 22.7 to 140.4 | 67.3 to 72.2 |
| mobilenet_v2 | 169.6 to 202.8 | 164.9 to 193.9 | 8.9 to 8.1 | 163.7 to 366.2 | 172.1 to 340.8 | 38.2 to 32.9 |
| mobilenet_v3_small | 162.0 to 194.0 | 155.8 to 187.1 | 9.0 to 9.1 | 159.5 to 381.1 | 163.5 to 359.6 | 41.0 to 37.5 |
| resnet18 | 383.5 to 497.7 | 354.3 to 471.0 | 13.0 to 14.1 | 388.4 to 707.5 | 375.5 to 663.3 | 29.1 to 27.7 |
| resnet_block | 22.4 to 28.7 | 15.5 to 34.6 | 12.2 to 38.2 | 60.9 to 80.9 | 59.6 to 82.2 | 14.1 to 15.9 |
| vit_tiny_patch16_224 | 838.6 to 1132.3 | 760.8 to 1158.2 | 14.9 to 20.7 | 864.6 to 1272.3 | 858.5 to 1274.4 | 19.1 to 19.5 |

## 2026-12-24 Phase v3 P6: the cost model

**What P6 built.** A layer inventory that maps the driver's profiled
layers back to the IR (ADR 0045); a deterministic sweep of 152 single op
models and its harness; an analytic model of each layer's busy time on its
own engine, its DMA busy time, its wall time and a model's device time,
with every constant labelled; the calibration on the sweep, the
validation on the suite with its prediction committed first (ADR 0046);
the cross-check against Intel's own cost model (ADR 0047).

**The span was the wrong target.** P5 kept each layer's span, first task
to last compute task. In a network the compiler starts a layer's DMA long
before its compute, so the spans of `vit_tiny_patch16_224` add up to 18.6
times its profiled device time. The harness now keeps each engine's busy
time per layer, which is what the model predicts. The choice was made
after reading four P5 profiles, before the model had a form.

**The sweep.** Two sessions of 304 cells, 45 minutes of device time at
8a088c8, agreeing to a median 2.3 percent between sessions. The fit, all
in log space, settled a channel grain of 16, a smooth maximum of power
1.5, a DPU effective parallelism of 1.9 for 3 tiles and a fixed cost of
21.6 us per inference. Three properties came out of the data directly:
INT8 is 1.51 times faster than FP16 on the DPU (not 2), spatial layers
past the presumed 4.5 MB scratchpad move a byte 3.0 times more slowly, and
a Multiply of two same shape activations runs on the SHAVE. Fitting found
a bug of mine before it reached a commit: a weight dequantized from INT8
was counted as an activation.

**The validation missed where the sweep could not look.** With
`p6-cost-model-error` committed at fd04fc3, two sessions over the 38
members answered it: 11 of 17 points met. Single op members are predicted
within 0.7 to 30.9 percent; MatMul, Add, MVN, Convert and Transpose layers
inside networks within a median 17 to 26 percent. Convolutions inside
networks were predicted at 2.6 times their measured busy time at the
median, and the networks' device time at 1.8 to 5.3 times. After the validation, and without touching
a constant: every sweep layer reads or writes a graph input or output in
NCHW, so the rates it learned include that work, and a network's inner
layers do not pay it; and the wall model adds layers the compiler
overlaps. Fixing it needs chained sweep models and a validation set the
model has not been seen against; that is a decision for the owner.

**Intel's model.** VPUNN (Apache 2.0) supports NPU 5 and built in a few
minutes with the Build Tools and no install. On the 333 DPU layers it can
describe, it beats this model on convolutions (39.1 against 151.4 percent
median error, VPUNN with one tile) and loses on MatMuls (102.0 against
26.4); pooled over those layers, this model's median error is 32.4
percent, VPUNN's 44.8 with one tile and 33.8 with three tiles times three.

**Device time:** about 57 minutes of the 3 hour budget: the pilot, two
sweep sessions, two validation sessions. The bands on another day (P6
item 6) are left to P7: P6 ran entirely on 2026-12-24.

## 2026-12-24 Phase v3 P7: INT8 post-training quantization

**What P7 built.**
- The ImageNetV2 matched frequency evaluation set, and the two Imagenette
  splits, calibration and selection (ADR 0051).
- Calibration statistics from the reference interpreter and the four
  methods in both symmetries (ADR 0048).
- The `npu-quantize` pass, reachable from `npu-opt` and `npu-compile`
  (ADR 0049).
- The D-0080 guard, rebuilt around a device differential per quantizer
  (ADR 0050).
- The headline rule and NNCF as the comparator (ADR 0052).
- The compiler type rule (ADR 0054) and the FP8 probe (ADR 0053).
- Accuracy, SQNR, latency, throughput and compile time for the eleven
  CNNs, two predictions committed first, and a traced README section.

**The guard was rebuilt twice, and the bound check never caught anything.**
- The first gate fitted the device's deviation on every quantizer's effect
  at once. It called an applied quantizer dropped on `resnet18` (D-0091),
  and it was singular on `mobilenet_v3_small`.
- The device differential replaced it. Each activation quantizer is
  removed in turn, the module is compiled and run, and the device's change
  is compared with the reference's. A planted pair on the output proves,
  per model, that the check can go red.
- Then a loophole: a quantizer with no effect at the stress scale was
  called inert, and two real drops were hiding behind that. Rechecking such
  quantizers at four regular scales closed it. Five of the eight failing
  reports were caught only by this recheck.
- In the end the compiler had dropped quantizers in this project's own
  models (D-0093). In `efficientnet_b0`, PLUGIN dropped them in four
  configurations and DRIVER in two. In `mobilenet_v3_small`, both compiler
  types dropped them at `minmax-symmetric`.
- The brief's rule moved those two members to DRIVER. DRIVER turned out to
  be no cure: the guard is what keeps every dropped pair out of the
  numbers.
- 104 reports in all, 96 passing.

**Calibration choices and what they cost.**
- Entropy (KL) wrecks `mobilenet_v2`: 0.21 and 0.32 percent top-1, because
  it clips the ReLU6 outputs to about a fifth of their range. It is
  reported, not tuned.
- The two networks with SiLU and hard swish lose most. A per tensor range
  after the stem, near 98 in `mobilenet_v3_small`, leaves the first
  depthwise convolution a few levels. `mobilenet_v3_small` keeps 9.26
  percent top-1 at its best configuration. `efficientnet_b0` keeps 63.80
  of 66.05 at `percentile-asymmetric`.
- `resnet18` and `mobilenet_v2` lose 0.36 and 0.04 points at their
  headlines.
- The headline, chosen on Imagenette, was within 0.19 points of the best
  ImageNetV2 configuration for every member.

**NNCF.**
- NNCF 3.5.0 at its defaults is wrong on the NPU for three of the four
  networks (D-0089).
- For `efficientnet_b0` its check passed at the stress scale, and the
  ImageNetV2 run then showed chance accuracy. So the check now also asks
  for agreement at the regular scale (D-0095).
- The first threshold there, half the effect, failed `resnet18`'s correct
  model at 0.52. The threshold was raised to the whole effect after seeing
  that, and the script says so.
- `resnet18` is the one comparison left: 56.97 for NNCF against 56.91.

**Latency, as an ablation of Intel's compiler.**
- `p7-int8-latency` was committed first. 34 of its 35 answerable points
  were met.
- INT8 over FP16 device time:
  - `resnet18`: 0.58.
  - `mobilenet_v2`: 0.73.
  - `mobilenet_v3_small` and `efficientnet_b0`: 0.86, both under DRIVER.
  - The synthetic CNNs: 0.86 to 1.17.
- The one miss is `depthwise_separable`'s throughput, which did not
  follow its device time ratio.
- The contractions' DPU busy time falls by a third to a half. That is the
  only indirect evidence of int8 arithmetic the profile allows, since it
  has no precision field.
- Device time used: about 33 minutes of timed cells, and about 10 minutes
  of inference for the accuracy runs. Several hours of wall clock went to
  the guard, which compiles one module per quantizer. Those hours are
  mostly compile and reference interpreter time, not NPU time.

**Two process defects of mine.**
- The calibration tensor cache was keyed by the transform's name
  (D-0094). FP32 runs repeated from fresh tensors matched image for image.
- A listing header's SPDX strings broke reuse lint (D-0092).

**Owner decision, recorded 2026-12-24.** The cost model's second round (P6
open question 1, a revised form validated on a new held-out set) is
skipped for 3.0.0. It will be done after the release, together with the
optional real ImageNet step.

### P7, continued: the INT8 accuracy audit before merge

**Why.** P7 put its three collapses down to the method or the networks,
and NNCF's failures on the NPU to "upstream, not located". Nothing
independent had checked either claim. The audit had to settle both before
P7 merges, using only the Imagenette selection split. ImageNetV2 was
never read (ADR 0055).

**The cross-check.**
- onnxruntime 1.32.0 with this project's policy, as far as it can
  express it (`scripts/crosscheck.py`).
- NNCF's models on OpenVINO's CPU plugin.
- This project's own IR on the CPU plugin.

On the selection split, this project's IR on the CPU is within 3.6
points of its NPU runs everywhere, and mostly within 2. onnxruntime with
the same policy collapses where this project collapses:
- `mobilenet_v3_small`, at min-max and percentile: 3.6 to 10.4 percent,
  against 4.2 to 18.6 for this project.
- `efficientnet_b0` at min-max: 4.4 and 55.4, against 3.2 and 53.8.

NNCF on the CPU survives `mobilenet_v3_small` (76.0 against FP32's 74.4),
because it quantizes depthwise inputs per channel. So the collapses are
not in the NPU, and an independent implementation of the same policy
reproduces them.

**Two onnxruntime traps.**
- `CalibMaxIntermediateOutputs` throws away the MinMax calibrator's data,
  so the calibration ended with "No data is collected".
- `quantize_static` passes neither `num_bins` nor `num_quantized_bins` to
  the entropy calibrator. Its defaults, 128 and 128, start with a single
  window and gain one only when a later chunk widens the range, so
  "entropy" at the defaults hardly searches.

The script drives the calibrator itself, 50 images at a time, writes
onnxruntime's own calibration cache, and runs entropy a second time at
2048 bins.

**Localization.** Each quantizer was switched on alone in the reference
interpreter, activations apart from weights.
- In `mobilenet_v3_small`, one activation quantizer alone takes the output
  from 18.8 dB (weights only) to 2.2 dB. It is the stem's hard swish
  feeding the first depthwise convolution. One channel reaches 95 and
  sets the range. Five channels each vary by less than 0.3 and get two
  levels, and the BN fold gave those same channels depthwise weights up
  to 24.6.
  With that quantizer in float, the model scores 366 of 500 against
  FP32's 372.
- In `efficientnet_b0` at `minmax-asymmetric`, it is the same pattern:
  the stem's SiLU into the first depthwise convolution, alone at 1.3 dB,
  with nine milder culprits after it. One channel reaches 103, and the
  narrow channels have depthwise weights up to 76. With the culprits in
  float or per channel, the model scores 432 of 500 against FP32's 435.
- In `mobilenet_v2` at `entropy-symmetric`, 21 quantizers each break the
  model alone: 20 ReLU6 outputs clipped to 0.96 to 4.4 of 6, and the
  classifier's input.
- The two layers above 100 dB have inputs that are 0 on every SQNR image.
  Their output is their bias, and the SQNR is the i32 bias rounding.

**Entropy.** TensorRT's search as published clips most of the ReLU6
outputs harder than this project does, for example 0.747 of 6.0 against
1.49. The cause is the zero spike: in the 13 ReLU6 outputs clipped below
1.5, bin 0 holds 55 to 78 percent of the values. The search cannot widen
past twice the levels without spreading that bin over two bins of `Q`.
NVIDIA's pytorch-quantization fixes it with `bins[0] = bins[1]`.
onnxruntime's entropy at 2048 bins collapses `mobilenet_v2` to 0 of 500.

**NNCF: a lucky false fix led to the real cause.**
- The first probe made NNCF's per channel activation quantizers per
  tensor. That seemed to fix `mobilenet_v2`, but the probe had changed 34
  quantizers, and the model has only 17 per channel activation
  quantizers.
- The other 17 were depthwise weight quantizers. NNCF writes those as
  Constant, Convert, Reshape, FakeQuantize, and the probe took them for
  activations because of the Reshape. The NNCF check's bypass had the
  same flaw (D-0096, fixed and measured again; no verdict changed).
- With the probe corrected, the per tensor change fixes nothing. Reducing
  the depthwise weight limits from (G, 1, 1, 1, kw) to one per output
  channel fixes all three models on the NPU.
- A minimal graph reproduces it with PLUGIN and DRIVER: 0.341 of the RMS
  against 0.0038.

So D-0089 is Intel's compiler, not NNCF. NNCF's models are right on the
CPU, except that `efficientnet_b0` loses 15.0 points there, and that loss
is NNCF's own.

**Two defects in the audit tool, both caught before any committed result
used them.**
- The culprit record found a quantized op's float counterpart by name
  alone. It took a Gemm's bias add for the matmul and crashed (D-0097).
- The per channel counterfactual gave a pair stored `i8` the zero points
  of `ui8`. It reported per channel quantization as worse than per tensor
  (D-0098).

Both were fixed with a red test first. The affected runs were repeated.

**The machine.** Four localization processes at the default thread count
oversubscribed the 16 cores, and `efficientnet_b0` crawled at about one
quantizer a minute. With four threads per process, and the weights one
layer at a time skipped where they did not matter (`--skip-weights`, a
new option), the same work went several times faster.

**What did not change.** No INT8 model, policy, number or prediction
changed. P8 gets the per channel counterfactuals as its starting
evidence for mixed precision.

**The splits are mostly ImageNet training images.** By file name, 286 of
the 300 calibration images and 482 of the 500 selection images are
ImageNet train images, so selection top-1 is inflated and relative (FP32
`resnet18` 75.4 there, 69.758 published on ImageNet val); the docs that
called the selection split validation images now give these counts (ADR
0048), and no verdict,
headline or ImageNetV2 result changes, because each rests on comparisons
on the same images or on ImageNetV2, which neither split overlaps.

## 2026-12-25 Phase v3 P8: -O1 and -O2, each pass by ablation

**What P8 built.**
- The bands on another UTC day, cold and warm (`experiments/p8/band-other-day/`).
- `-O1`: canonicalization with eight named patterns and CSE, as the
  pipelines `npu-o1` and `npu-compile --level O1` (ADR 0056).
- `-O2`: the hard sigmoid fold, `npu-quantize` at the P7 headline with a
  mixed precision policy (`keep-float`), then the hygiene (ADRs 0057 to
  0059).
- The ablation, its verdict rule and its null control (ADR 0060), the
  CPU measurement (ADR 0061), and the 38 by 3 correctness check.
- Four predictions, each committed before its cells.

**The bands held on another day.** Both checks passed 38 of 38. Each had
one single session excursion, cleared by its confirming session:
`mb_elementwise_mul_c112_h14_channel_f32` device time cold, and
`mb_conv_c24_h56_k1_f32` host latency warm. No defect.

**-O1 changes one blob in 38.** Intel's compiler already folds and removes
what the hygiene does, so 37 blobs are byte identical to -O0. The batch
normalization fold changes `conv_bn_relu_stack`'s blob, with no device
time change beyond the overlap (1.114, carried by one session) and a host
latency loss. The prediction said near zero and got the blobs right and
the ratio wrong.

**The profile pointed at one rewrite.** Of the SHAVE layers in the P5 to
P7 profiles, only the hard sigmoid of `mobilenet_v3_small` has a DPU
route: folded into the convolution before it, it becomes a clamp the
compiler fuses. Nine `HSigmoid` layers left SHAVE, and the device time
fell 6 percent. Attention and MVN were not attempted: their costly parts
stay on SHAVE in any form.

**Mixed precision by layer sensitivity.** Each quantizer alone, in the
reference interpreter on the calibration images; candidates under 20 dB,
a budget of a tenth of the contractions, accepted only if the selection
split's top-1 improves on the NPU.
- `mobilenet_v3_small` keeps 5 contractions in f16 and goes from 93 to
  365 of 500 on the selection split; on ImageNetV2 from 9.26 to 53.77,
  0.95 below FP32.
- `efficientnet_b0` keeps 8 and gains 1.93 points on ImageNetV2.
- `mobilenet_v2` had 53 quantizers just under 20 dB and none a culprit;
  its candidates lost 2 images and were rejected.

**A new upstream defect, D-0099.** With the fold and without the policy,
DRIVER drops a quantizer of `mobilenet_v3_small` that the build without
the fold keeps. The guard caught it, and it reproduced. The acceptance
step compares against P7's headline build instead, which is byte
identical to -O2 without the fold and the policy. That fallback was added
after the rule was committed and is reported as a deviation.

**The ablation.** Two sessions in opposite variant orders.
- Quantization gains on the four trained CNNs (0.575 to 0.862) and on
  two synthetic members, and loses on three small graphs whose profiles
  do not show why.
- The fold gains. Mixed precision costs `efficientnet_b0` nothing beyond
  the overlap.
- The null control: on the 91 comparisons of one blob with itself, the
  rule calls a change 15 times, all on microbenchmarks. It is too liberal
  for 30 to 100 us cells. No P8 verdict rests on one, but a band based
  rule (deliverable 6, cut) would be the fix.

**The CPU loses wherever a partition could help.** One attention layer
takes 316 us on the CPU against 126 us of SHAVE time. The CPU wins only
whole small graphs, by the cost of one NPU request (about 70 us). No
machinery was built.

**Correctness.** 114 of 114 cells pass against both references, 23 of
them INT8. The 11 INT8 builds of this project's quantization were each
guarded first; the 12 cells of the four `mb_qdq_*` microbenchmarks, which
arrive quantized, were not, as in every phase before.

**Device time used.** About 2 hours 10 minutes: bands 13 minutes, guards
about 45, prepare about 12, the two latency sessions 40, the levels check
about 15, the selection and ImageNetV2 runs 3.

## 2026-12-25 Phase v3 P9: the release, and a verdict the guard never had the evidence for

**What P9 built.**
- `docs/RELEASE.md`, the definition of done of spec Section 21 with the
  evidence and a re-verify command per item, and `docs/GATES.md`, every
  gate with its red proof.
- The report under `report/` (ADR 0062), every number a generated macro,
  and its workflow.
- The README written from the results; `docs/ARCHITECTURE.md`; an index of
  the docs; the docs reviewed against P5 to P8.
- The `mb_qdq_*` members through the D-0080 guard.
- The correction of D-0093 and D-0099 (D-0100).

**The upstream double check found this project's mistake.** Before
reporting D-0093 and D-0099 upstream, the cases were rerun in the
repository (`experiments/p9/d0093-recheck/`, at aab6623 with a clean
tree). The guard's verdict reproduced: the device output did not move
when the pair was removed, at the guard's four inputs, in eight of the
nine cases, and moved by 0.44 of the reference's change in the ninth.
But compiled without the pair, every one of the nine models gives a
different blob whose outputs differ from the original's on 4 to 22 of
28 inputs (four images at five gains, eight noise seeds). The pairs are
in the blobs. A sparse rounding effect reaches the output only where it
tips a later quantizer, and on the device that happened on none of the
guard's four inputs. The guard's gate was never wrong in the unsafe
direction, only its word: "dropped" became "inert on the device at the
guard's inputs" (D-0100), with a presence stage that tells the two
apart. The consequences are written where the claims were: ADR 0054's
reason for DRIVER does not hold, DRIVER stays for 3.0.0, and whether the
headline rule would choose differently cannot be said from data that was
never measured. Nothing was reported upstream for these two.

**The QDQ members pass the guard.** The guard now takes the pairs from
the imported IR of a QDQ ONNX member. All four pass with PLUGIN, ratio
1.000, the planted red proof failing as required, on blobs byte identical
to the ones P4, P5 and P8 measured. Nothing needed flagging.

**Every gate got a red proof.** Most had one. The ones that did not:
the five linters, pytest itself, every summary `--check`, the levels
check, check-npu, the dialect references' staleness step, the suite's
hash check and the report's `--check`, each now a test that feeds the
gate an input it must refuse. A first version of the README check's red
test passed for the wrong reason: the changed digit was outside the
generated sections, which the check does not read. It now changes a digit
inside one. The PDF build has a recorded red run: at 9750f55, the report
from `git archive` builds with tectonic 0.17.0 and exits 0, and with one
undefined control sequence added to `sections/introduction.tex` it exits
1 with "Undefined control sequence".

**QA from a fresh clone.** `main` at 827ccfd cloned into
`C:\dev\npu-mlir-qa`, built by following `docs/BUILD.md` with the
published LLVM package (its SHA-256 equal to the published one), a fresh
venv from the lock and a fresh suite venv from `requirements-suite.txt`:
- configure and build clean; `check-npu` 129 of 129;
- `pytest -m "not npu"`: 660 passed, 82 skipped, 12 deselected, in 19
  minutes;
- `fetch_suite.py --only lenet` reproduced the pinned hash;
  `npu_compile` on `lenet` at `-O0` and at `-O2` with `--mode both` gave
  one blob offline and on the device;
- `npu_agreement.py --suite --members lenet` with a relative `--work`
  failed: D-0101, npu-compile runs in `python/` and was given the
  relative path. Fixed at 4c58f06 with a test that failed first; at that
  commit, in the same clone, `lenet` passed (worst ratio 0.193).

What the docs lacked: BUILD.md described only the source build of LLVM,
not the package CI uses, and never said how to make the suite venv; the
README had no quickstart; PIPELINE.md did not know the levels. All fixed.
The clone was deleted after `git status` showed nothing but ignored
build output.

**The regression check of the release candidate.** At 6ed35fc, the
branch head after the docs, with a clean tree, warm: 30 clean rebuilds of
`build-ci` over 10.2 minutes, then `regression_baseline.py check` over the
38 members (07:33 to 07:40 UTC). Every blob and every output hash held.
Two members had a host latency median outside its band in the first
session, `conv_bn_relu_stack` (190.90 us against [54.48, 96.38]) and
`mb_matmul_m197_k192_n576_f32` (112.60 us against [45.05, 111.25]); the
confirming session repeated neither. Host latency is the metric that
feels the rest of the machine, and this was the harsher of the two
conditions. No confirmed failure, no defect
(`experiments/p9/regression-rc/`).

**Device time used.** About 20 minutes: the D-0093 and D-0099 recheck
about 10 (its clamp stage is CPU only), the four QDQ guards 1, the fresh
clone's quickstart 2, the regression check about 7.

**The orchestrator's verification.** At 4f41792, on a clean tree and AC
power, two clean check-npu builds passed, then the full pytest gave 793
passed, 1 failed and 5 skipped. The failure was
`test_regression_baseline.py::test_the_device_check_passes_and_goes_red`:
`lenet` device time medians of 40.9 and 42.0 us in its two sessions,
against the band [29.04, 36.74], after 24 minutes of device tests. The
blob was unchanged (32ea2db6eebe), and the test passed when run alone
straight after. Lints and every `--check` tool were clean. No defect is
logged; it is post-release item 13 in `docs/PHASE_STATE.md`.

**The bibliography's en dash.** The orchestrator found one en dash in the
CI-built PDF, in reference [14] (Wilson, 1927): "209-212" printed with an
en dash, because BibTeX's plain style rewrites every hyphen in a `pages`
field as `--`. The dash lint did not reach that route. It now flags a
hyphen in a `.bib` `pages` field (rule `bib-pages-dash`) and `--` or
`---` in `.bib` field text, with two new fixtures (10 in all). Its red
run at e06ba8c named six `pages` lines of `report/references.bib` (69,
78, 157, 167, 177 and 237; the last, Wilson's, had a single hyphen and
was the one in the PDF). The six `pages` fields are removed. Rebuilt with
tectonic 0.17.0, the PDF went from 1 en dash to 0, at 13 pages before
and after, with every citation resolved.

## 2026-12-25 Phase N0: Intel's NPU compiler built from source, and its blob reproduced to the commit id

**What N0 set out to do.** Option 2's first gate (spec Section 19, ADR
0063): build Intel's NPU compiler from its public sources on this laptop,
compile one convolution with it, and compare the blob with the installed
PLUGIN compiler's. Branch `phase/v3-n0-intel-compiler` from v3.0.0
(7872ab1). Sources and build trees under `C:\dev\n0`, nothing installed
system-wide.

**The exact source is not public, and the gap was measured instead.** The
installed DLL is byte for byte Intel's published package (apart from the
signature), and its PDB records the SHA-256 of every source file it was
compiled from. The DLL names npu_compiler a6ffbea, which GitHub does not
have; the public 2504676 (the 2026.5.1 drop) matches 3,314 of its 3,350
npu_compiler files, and the LLVM fork and OpenVINO match in every file.
Eleven files differ in code (the PDB maps code to lines that are blank or
comments in the public file), and Intel compiled with three embargo
defines that nothing public reads. The cost model matched at 0b0a4098,
not at the submodule pin. N0 went ahead on the judgment that a measured
gap is not an unestablished revision; only the blob could say whether
the gap reaches a convolution (ADR 0063, `experiments/n0/pin-evidence.json`).

**`ENABLE_QSPECTRE=ON` adds nothing.** Intel's command lines carry
`-Qspectre`; the self-built ones did not. OpenVINO's condition for the
option, `CMAKE_CXX_COMPILER_ID STREQUAL MSVC`, dereferences the unquoted
`MSVC` (which is `1`) and is false, so the option falls back to OFF. The
first LLVM build (21 minutes) was stopped and redone with `/Qspectre` in
`CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS` (D-0102, upstream). It cannot change
what the compiler computes, but every difference removed is one fewer
suspect if the blobs disagree.

**Memory, not time, was the constraint.** About 21 GB of the laptop's
34.3 GB commit limit is taken by everything else (a 2 GB page file). The
LLVM and MLIR libraries built in 25 minutes at 8 jobs, peaking at 27 GB
committed. The compiler did not: a watchdog that stops Ninja within
2.5 GB of the limit fired at 8 jobs after 28 minutes, then within seconds
at 6, 4 and 3. A sampler of the largest compiler processes named the
cause: `cost_model_data_6_1.cpp`, which includes 188 MB of generated C++
array (the NPU60XX cost model and its cache), took 9.2 GB in one
`cl.exe`. The four such units were built one at a time, the rest at 6
jobs. The watchdog then stopped the final link: the full PDB merge of
the 109 MB DLL passed a 14.5 GB working set with 2.4 GB of RAM left. The
final links ran with `_LINK_=/DEBUG:FASTLINK`, which keeps
`/OPT:REF /OPT:ICF` and showed a 0.8 GB working set (D-0103, upstream). In
all, about 75 minutes of building and 2 hours of wall clock; 44 GB on
disk. The estimates in ADR 0063 had 5 to 9 hours and 24 GB.

**An offline compile still hands the blob to the driver.** Before running
anything self-built, the plugin's source showed that with the NPU present
`PluginCompilerAdapter::compile` passes every blob to `zeGraphCreate`, and
`CompiledModel` initializes the graph on the device while
`NPU_CREATE_EXECUTOR` is 1, offline or not. So "compile offline" is not
by itself "never reaches the NPU". The self-built compiler ran with the
NPU hidden from its process: the Level Zero loader in System32 (1.29.0)
honours `ZE_ENABLE_ALT_DRIVERS`, and pointing it at a path that does not
exist leaves the plugin with no driver. Each compile process lists its
modules: `npu_level_zero_umd.dll` is loaded in the normal process and in
none of the hidden ones.

**The comparison.** `mb_conv_c64_h56_k3_f16`, IR from npu-compile at
`-O0`, compiled offline with the pinned configuration in four fresh
processes: the installed package; the installed package with the NPU
hidden; a copy of the package with the installed compiler DLL (the
control, NPU hidden); the same copy with the self-built DLL (NPU hidden).
The plugin loads the compiler loader beside `openvino.dll` and the loader
loads the compiler beside itself, so the copy on `PYTHONPATH` runs the
self-built compiler under the installed plugin and nothing else changes.
The prediction (3dfc9eb) said the control would be identical and the
self-built blob would differ in 1 to 40 bytes, all in
`info.compiler.hash`. Result at d2a5288 (`experiments/n0/reproduce.json`):
the first three blobs are the installed blob byte for byte; the
self-built blob has the same 118,913 bytes and 45 sections and differs in
38 bytes, all in `info.compiler.hash`, which holds `a6ffbeaded9b...`
against `2504676f1267...`. The two hashes differ in 38 of their 40
characters. Every compile repeated three times, deterministically.
Prediction confirmed.

**What ran on the NPU.** Nothing self-built. The brief allows it only for
a blob byte identical to the installed compiler's, and a self-built blob
can never be one, because it carries its compiler's commit. The
installed compiler ran as npu-compile always runs it.

**What N0 does not show.** One FP16 convolution, at `-O0`, on the 5010.
The eleven differing files, the six cost model files that differ, the
ELF library's differences, MSVC 14.44 against 14.51 and the missing
OneCore toolchain did not reach this blob; other models, platforms and
options are untested. The self-built DLL is 7.8 MB larger than the
installed one (108.8 against 100.9 MB with its signature), not explained
here. FASTLINK's DLL was not compared with a full PDB link's.

**The release line.** The owner decided at N0 (2026-12-25) that Option 2
releases on the 3.x line: the backend is additive and opt-in, and nothing
in 3.0.0 breaks.

### N0, continued: the self-built blob on the NPU, once

**Why it ran at all.** N0's rule allowed a self-built blob on the device
only when byte identical to the installed compiler's, and a self-built
blob never can be: it carries its compiler's commit in
`info.compiler.hash`. The owner approved running the one N0 blob
(`mb_conv_c64_h56_k3_f16` at `-O0`) once, attended, so the spec's N0 gate,
"a self-built blob runs and matches the driver-built output", could be
answered on the device and not only by bytes. Branch
`phase/v3-n0c-device-run` from the N0 merge (113a8fb).

**The prediction first** (3b14266): the self-built outputs byte equal to
the installed outputs for every input, the two installed runs byte equal,
the installed outputs within the derived tolerance, no device failure. I
gave it about 90 percent; the likeliest failure was a driver that reads
the compiler hash and refuses or treats the blob differently.

**The harness** (de284d7, `scripts/n0_device_run.py`) reuses
`n0_reproduce`'s section diff and `npu_agreement`'s inputs, tolerance
check and npu-run invocation. A guard runs before any device contact and
refuses, with exit 2, unless the installed blob is the one P4 ran
(`suite_o0.json`), the self-built blob's sha256 is the one given, the
sizes and section tables match, and every differing byte lies inside
`info.compiler.hash`; its tests use copies of the committed fixture blob.
The npu-run command builder moved out of `run_npu_run` into
`npu_compile.device.npu_run_command`, so the dry run prints exactly the
commands the real run starts. Part 1 touched nothing on the device; the
dry run passed the guard.

**The run.** The orchestrator ran it on 2026-12-26 at de284d7, clean tree,
on AC, the owner at the laptop, nothing else on the NPU: about six
seconds, exit 0. Nine npu-run calls (installed, self-built, installed;
seeds 20261223 to 20261225), each with one warmup and two timed runs
under npu-run's timeouts. For each seed the three outputs have the same
sha256, every call was deterministic within itself, and the installed
output's worst ratio to the reference interpreter's bound is 0.187, 0.164
and 0.186, the first matching P4's 0.187 for the same seed. Device
medians were 101.8 to 146.0 microseconds, the largest on the first call.
The driver, `npu_level_zero_umd.dll` 32.0.100.4841, ran the blob naming
the public commit exactly as it ran Intel's. Prediction confirmed
(`experiments/n0/device-run.json`, ee01201, committed as written).

**What it settles and what it does not.** N0's open question is closed
for this blob: the driver did not treat it differently for its compiler
hash. It does not show that another self-built blob, model or option
behaves the same, and the approval covered this one blob only; later N
phase blobs need the owner's approval before they run on the device. No
defect.

## 2026-12-26 Phase N1: hardware notes from the public sources, and a decoder checked against seven blobs

**What N1 set out to do.** Option 2's second phase (spec Section 19, brief
`tasks/v3-N1-hardware-notes.md`): write down how Intel's public compiler
programs the NPU 5010 for single-layer networks, from the Apache-2.0
sources only (npu_compiler 2504676, npu_compiler_elf 5f0cf38), teach
`npu-objdump` to decode those structures, and check both against blobs,
which may confirm a note but never supply one. Branch
`phase/v3-n1-hardware-notes` from the N0-C merge (6bbd720). Nothing ran
on the NPU.

**The prediction first** (e879bf4): all seven members (the 3x3 and 1x1
convolutions, depthwise, matmul, elementwise add, max pooling, the INT8
QDQ convolution, all at `-O0`) give the installed compiler's blob from
the self-built compiler apart from `info.compiler.hash`. I gave it 65
percent, the INT8 member the likeliest to fail because its quantized path
is nearest to the eleven files that differ from Intel's source.
`n0_reproduce.py` learned `--names` (2d42f28) and ran its four arms for
each; all seven agree (20bd7a3, `experiments/n1/reproduce.json`).
Confirmed, 7 of 7, so for these members the eleven files did not reach
the blob.

**The compiler's own view** (c3394cb, 272b14d). A release `vpux-opt`
prints descriptors only as hex, so a reference reader is needed that is
not this project's decoder. The route: `vpux-translate --import-IE`, then
`vpux-opt --default-hw-mode --lower-VPUIP-to-ELF` with the family's
workload management options, printing the IR before
`convert-VPUASM-to-NPUReg50XX` (the tasks still symbolic), then
`vpux-translate --export-ELF`. The exported ELF equals each installed blob
apart from the hash and the plugin's `OVNPU` trailer, so the IR describes
exactly the installed bytes. `descriptor_view.exe`, this project's source
built outside the tree against the N0 checkout, reads the IR's hex through
Intel's generated descriptor classes. The NPU was hidden from every tool
process.

**The notes before the check** (34d1446). `docs/HARDWARE_NOTES.md`: 57
facts with file and line citations, and 454 field rows for the DPU
invariant, DPU variant, DMA and managed barrier descriptors, generated
from the register map by `scripts/n1_register_tables.py` into the notes
and into `lib/ObjDump/NPU5010Registers.inc`. Facts whose source chain
passes through one of the eleven files say so. Every status was
`unchecked` when committed.

**The decoder** (5e3fe82, ADR 0064). `npu-objdump --decode` reads the
descriptor sections, symbols, relocations and CMX layout of a blob that
says 5010, ELF 2.0.0, MI 11.13.0, and refuses anything else. Malformed
descriptor sections and relocations are named errors; the fuzz test of
the committed fixture now runs with `--decode` too. A relocation at
descriptor offset 0 first named `dma_watermark`, the first register at
that offset; it now names the register at the offset wide enough for the
relocation (`dma_link_address`), fixed before the commit.

**The check** (3c193c4, `scripts/n1_crosscheck.py`). For each member:
every decoded field against Intel's classes, the descriptor bytes against
the IR's hex, set bits outside any field, sections, symbols and
relocations against the ELF-dialect ops, and every fact against the
VPUASM and VPUIPDPU IR. Field level: 33,999 field values compared across
the seven members, zero mismatches, zero layout differences, zero
uncovered bits. Two facts disagreed, both wrong in the note and both
corrected with the evidence named: ELF-02 left out the `SHF_INFO_LINK`
the ELF writer adds to every relocation section (D-0104, 39c7fe4), and
VAR-02 read `workload_odu_auto_upd` by the barrier rule when the lowering
writes it from `isLastVariant`, which a one-variant group does not carry
(D-0105, 2d9bef3). After them every fact is checked on all seven, 153 field
rows are checked and 301 are not exercised by these members (e1a76d7).

**What it settles and what it does not.** The notes and the decoder agree
with Intel's compiler on every structure these seven blobs contain. A
field these members leave at zero is only as good as the generated table;
the layout check confirms its position against Intel's classes but no
value distinguishes it. Multi-variant DPU groups appear only in the
depthwise member. Larger networks, SHAVE kernels, sparsity and other
platforms are outside N1.

## 2026-12-27 Phase N2: the hybrid path, this project's IR finished by Intel's backend

**What N2 set out to do.** Option 2's third phase (spec Section 19, brief
`tasks/v3-N2-hybrid-path.md`): lower this project's IR into one of
Intel's dialects, let the self-built Intel backend finish the blob, and
compare it with the installed compiler's, for `mb_conv_c64_h56_k3_f16` as
the stepping stone and `lenet` as the gate, FP16 at `-O0`. Branch
`phase/v3-n2-hybrid` from f85aa02. Nothing ran on the NPU; the self-built
tools ran with the NPU hidden from their process.

**The level and the form first** (7f6281a, 5b10feb). IE is the level the
`ovir` dialect maps onto one op to one op, and the one Intel's importer
creates, so the importer's output is an exact reference. The question was
the form, since the two compilers sit on different MLIR builds (upstream
23.1.8 against Intel's fork, bytecode version 6). Stage A fed Intel's own
`--import-IE` text for the convolution back to `vpux-opt` in six forms.
The custom form, with and without locations, and the generic op form
with constants left custom each gave the installed blob apart from the
38 bytes of `info.compiler.hash`; packaged in the plugin's container it
is the N0 blob that ran on the NPU, 000c7d6b.... The fully generic form
and Intel's own bytecode were refused, both on a constant printed as
`#const.Contentdense`, which Intel's parser does not read back; a module
without the network info op crashed `vpux-opt` (0xC0000005). So the
hand-off is text in the custom form.

**The prediction before the emitter** (3b87d34): both models equal to the
installed blob apart from the hash, the convolution at about 85 percent,
`lenet` at 55, its fully connected layers the expected risk because
Intel's importer runs OpenVINO's common optimizations before it creates
IE and the emitter would not.

**The emitter and the backend** (16f89d0, ADR 0065).
`npu-translate --ovir-to-intel-ie` writes one IE op or `const.Declare`
per `ovir` op for the eight ops the two models need, with the serializer's
names, so the network info and layer names are what Intel's importer
reads from the XML; anything else is refused by name.
`npu-compile --backend hybrid` runs it and the self-built tools, offline
only. The first `lenet` trial failed on the importer side, not the
emitter's: Intel's import text without `--mlir-print-debuginfo` fails the
location verifier with duplicated names (D-0106), so the comparison
imports with locations and the emitter writes a unique fused location on
every op.

**The result** (c3822d9, `experiments/n2/hybrid.json`). Both models:
the hybrid ELF has the installed ELF's size and sections and differs in
the 38 bytes of `info.compiler.hash` only; all 9,732 and 19,254 decoded
descriptor fields are equal. The convolution's IE equals the importer's.
`lenet`'s differs at the IE entry in exactly the three places the
prediction named (transposed MatMul weights with `transpose_b`, `1xN`
biases, a dead shape constant). After Intel's IE passes, the IR before
`convert-dynamic-quant-to-VPU-NCE` is equal line for line except six
constants, whose base arrays and lazy transformation lists differ (an
extra leading transpose for the emitter's weights, a reshape and a
transpose for its biases); evaluating the transformations shows each pair
holds the same values with the same final type. Confirmed, 2 of 2. The
default backend gives P4's blobs byte for byte for five members (434e8b1).

**The attended run, prepared** (7b469c0, df7237f). Neither blob needs a
run to know what it contains: both are code identical to installed blobs,
and the convolution's is the N0 blob that already ran.
`scripts/n2_device_run.py` is ready for the owner's decision: its guard
checks the installed blob against P4, the hybrid sha256 against the list
on the command line and the blob with npu-objdump, then runs installed,
hybrid, installed again on three seeds per member, stopping at the first
failure with the recovery steps. Its dry run passed the guard for both
members and listed the 18 calls; nothing ran.

**What it settles and what it does not.** This project's IR can be handed
to Intel's backend as text at the IE level and give exactly the installed
compiler's blob, for one convolution and one small network. It does not
cover INT8, the `-O1` and `-O2` IR, ops outside the eight, or another
platform; and the hybrid blobs have not run on the device.

## 2026-12-27 Phase N2-C: the two hybrid blobs on the NPU, once, attended

**What N2-C did.** N2 merged at 9c2d723 (PR #38) with its device run
prepared and dry run only. On 2026-12-27 the owner approved the two
hybrid blobs, `mb_conv_c64_h56_k3_f16` (000c7d6b..., byte for byte the N0
blob that ran in N0-C) and `lenet` (f25b7aad..., new to the device), and
was at the laptop. With no other process using the NPU, the orchestrator
ran `scripts/n2_device_run.py` from a clean tree at 9c2d723 on AC power:
the dry run first (guard passed, 18 calls listed), then the run itself,
which exited 0 at 01:47:47 UTC. Branch `phase/v3-n2c-device-run` from
9c2d723; the record is committed unedited (a2f3620).

**The guard before any device contact.** For each member the installed
blob is P4's known-good blob, the hybrid sha256 was on the command line,
npu-objdump read the hybrid blob whole, and the 38 differing bytes all lie
in `info.compiler.hash`, so the outputs were checked bit for bit.

**The result** (`experiments/n2/device-run.json`). npu-run ran, per
member, the installed blob, the hybrid blob and the installed blob again,
each on seeds 20261223 to 20261225: 18 calls, none failing, each
deterministic within itself, the driver 32.0.100.4841 in every call. For
every member and seed the hybrid output is byte equal to the installed
output (maximum absolute difference 0), the two installed runs agree, and
the installed output is within the derived FP16 tolerance of the reference
interpreter (worst ratios 0.187, 0.164 and 0.186 for the convolution,
0.193, 0.256 and 0.151 for `lenet`). The convolution's output hashes
(6fb5925bd643, 4a444240276b, f372cc757d72) are N0-C's. The prediction
n2-device-run (df7237f) is confirmed on every count.

**What it settles and what it does not.** The hybrid path's blobs compute
on the device exactly what the installed compiler's blobs compute, for
one convolution and one small network at FP16 `-O0`, so N2's gate is met
on the device as well as in the bytes. It says nothing about a hybrid
blob that is new code, which none of these is. The approval covered these
two blobs only; every later N phase blob needs the owner's own approval
and runs attended. Next is N3, which needs the owner present.

## 2026-12-27 Phase N3: this project's own emitter writes one convolution for one tile

**What N3 set out to do.** Option 2's fourth phase (spec Section 19, brief
`tasks/v3-N3-native-emitter.md`): write, with this project's own code,
the blob for one DPU layer on one tile of the NPU 5010, every value from
a rule in Intel's public Apache-2.0 sources at the pinned revisions;
compare it with Intel's own one-tile blob of the same layer; check it
statically; and prepare, but not run, the attended device run. Branch
`phase/v3-n3-native` from 2fd65d3. Nothing ran on the NPU: every tool and
test ran with the NPU hidden from its process.

**The reference first** (832257e). Intel's default blob for
`mb_conv_c64_h56_k3_f16` uses all three tiles, so the installed compiler
compiled it offline with `NPU_TILES=1`, the documented property: 110,721
bytes, sha256 589dcca0..., the same on a second compile. The self-built
compiler with `num-of-dpu-groups=1` gives the same ELF apart from the
hash, and its IR before `convert-VPUASM-to-NPUReg50XX` is the plan: the
input in two halves on the two DMA ports, an NCE permute turning NCHW
into NHWC, the convolution, the output in two halves, five barriers, and
the barrier configuration, task descriptors and DPU enqueue programmed by
DMAs under FWLM. The layer was chosen because N0-C and N2-C already ran
it, so its installed blob and outputs are known.

**The ELF writer** (832257e). `lib/Target/NPUNative/Elf.cpp` writes the
ELF by the rules of Intel's ELF library; `npu-objdump --round-trip` reads
and writes back each of the 86 Intel blobs in the N0 to N3 work
directories byte for byte, so the writer's layout rules are right before
any value is computed.

**The prediction before the emitter** (d877ec0): section table equal,
bytes outside `info.compiler.hash` and `perf.metrics` in [0, 2000] with
point 0, and for the device run outputs bitwise equal to the reference's
and the two time ratios bracketed.

**The emitter** (6a5384d, ADR 0066). `lib/Target/NPUNative/Emitter.cpp`
computes each field from a cited rule (the memory plan, the task slots,
the barrier configuration words, the weight table, the relocations;
PLAN-01 to PLAN-11 in `docs/HARDWARE_NOTES.md`) and writes it by register
and field name through `lib/ObjDump/NPU5010Registers.inc`, so the encoder
and the decoder cannot disagree on a field's place. Every value is traced
with its rule (525 for the reference layer). `OVIRToNative.cpp` refuses
everything else by name, each refusal a lit test; `npu-compile --backend
native` runs it offline at `-O0`.

**The result** (d8d82a6, 61aed94, `experiments/n3/comparison.json`). The
emitter's blob (110,592 bytes, 5e0263b9..., deterministic, about 40 ms)
decodes to the reference's decode in every field, symbol and relocation;
the ELF header and section header table are equal, 35 of 37 sections
byte for byte. The 93 differing bytes are the 50 bytes of ticks and 3 of
activity factor in `perf.metrics`, which Intel fills from its cost model
and the emitter, having none, leaves at no ticks and the default factor,
and the 40 bytes of `info.compiler.hash`, where the emitter writes its own
identity. After the ELF, Intel's file has the plugin's container; the
emitter's is padded to 4096 bytes. Bytes outside the two sections: 0, the
prediction's point. The default backend gives P4's blobs byte for byte for
five members.

**Three more layers** (32 channels at 28x28 3x3; 16 to 32 channels at
16x16 1x1; 32 to 16 channels at 32x32 3x3 stride 2; ONNX FP16 with bias,
seeded weights). Intel's one-tile blobs for them have three DMA lists, not
four: it does not split the input and output across the ports, because its
cost model decides the split (`detect_dma_split_candidate.cpp`) and finds
no gain there. The emitter always splits, so its blobs differ in
structure. They pass the validator; they are not Intel's and are not
proposed for the device (D-0109).

**The validator** (d8d82a6, `experiments/n3/validator.json`). Seven
checks over `npu-objdump --decode --json`, each a cited rule: decodes
whole, CMX layout, DMA and DPU addresses, barrier counts, task lists, I/O
against the model. Its first draft failed on Intel's own blobs twice: it
took the final barrier's extra runtime consumer to be in the
configuration descriptor (D-0107) and gave the barrier FIFO one tile's
window (D-0108); both were fixed before it was committed. It passes on
the emitter's blob and on all 23 blobs Intel's compilers wrote in N1, N2
and N3, and a test breaks a blob against each check.

**The attended run, prepared** (d8d82a6). `scripts/n3_device_run.py`
guards on the installed blob being P4's known-good blob, both other
blobs' sha256 being approved on the command line, every blob passing the
validator with the layer's input and output, a clean tree, AC power and
no earlier outputs, then runs installed, one-tile reference, emitter and
installed again on three seeds, stopping at the first failure with the
recovery steps. Its dry run at 61aed94 passed all 12 guard checks and
listed the 12 calls; nothing ran.

**What it settles and what it does not.** This project can write, from
public rules alone, the blob Intel's compiler writes for one FP16
convolution on one tile, apart from the cost model's performance hints
and the compiler's identity. It does not show that the blob runs or
computes the right output; that is the attended run's question and waits
for the owner. It covers one layer shape's plan: at other layers Intel
plans differently. INT8, several layers, several tiles and SHAVE tasks
are out of scope.

## 2026-12-27 Phase N3-C: the one-tile reference and the emitter's blob on the NPU, once, attended

**What N3-C did.** N3 merged at 16b239b (PR #40) with its device run
prepared and dry run only. On 2026-12-27 the owner approved the two N3
blobs, Intel's one-tile reference (589dcca0...) and the emitter's blob
(5e0263b9...), both new to the device, and was at the laptop. The
orchestrator ran `scripts/n3_device_run.py` from a clean tree at 16b239b
on AC power at 10:24 UTC; it exited 0. Branch
`phase/v3-n3c-device-run` from 16b239b; the record is committed unedited
(c1009ee, sha256 d4c08563...).

**The guard before any device contact.** The installed blob is P4's
known-good blob, both sha256 values were on the command line, and the
installed blob, the reference and the emitter's blob each decode whole
and pass the validator with the layer's input and output.

**The result** (`experiments/n3/device-run.json`). npu-run ran the
installed blob, the one-tile reference, the emitter's blob and the
installed blob again, each on seeds 20261223 to 20261225: 12 calls, none
failing, each deterministic within itself, the driver 32.0.100.4841 in
every call. For every seed all four outputs are byte equal (6fb5925bd643,
4a444240276b, f372cc757d72, the hashes of N0-C and N2-C), so the
emitter's blob computes exactly what Intel's one-tile and three-tile
blobs compute, and every output is within the derived FP16 tolerance of
the reference interpreter (worst ratios 0.187, 0.164 and 0.186).

**Timing, and how little it says.** Median device times: installed
before 113.0 microseconds, one-tile 143.7, emitter 142.9, installed after
139.5. Emitter over one-tile is 0.995, in the predicted [0.95, 1.05];
one-tile over installed is 1.14 against the median of the two installed
passes, in [1.0, 3.0] but below the point estimate of 1.5. Each call
timed 2 runs after 1 warmup. The installed blob read 107 to 113 in its
first pass and 109, 140 and 140 in its second, and the one-tile call for
seed 20261224 read 197.8 where the other two read about 142. The NPU's
clock is not explained (`docs/MEASUREMENT.md`), so the brackets held and
nothing finer is claimed: not that one tile costs 14 percent, nor that the
emitter's blob is faster than Intel's.

**What it settles and what it does not.** A blob written by this
project's own code, from public rules alone, runs on the 5010 and gives
Intel's output bit for bit, for one FP16 convolution on one tile: N3's
gate is met on the device. The prediction n3-native-emitter (d877ec0) is
answered in full. Only the reference layer ran, so D-0109 (Intel's plan
differs at other layers) stays open. The approval covered these two
blobs only; every later N phase blob needs the owner's own approval and
runs attended. Next is N4: several tiles, the barriers between them and a
small network, with the owner present.

## 2026-12-27 D-0089 corrected: what the legacy branch of SplitFakeQuant touches

Branch `phase/v3-d0089-correction` from f5c9b6f, local commits only.
The upstream trace of #41576 found two things in Intel's public
npu_compiler at 2504676. With NNCF's limits of shape (G, 1, 1, 1, kw),
the FakeQuantize survives to the prebuilt SHAVE `fake_quantize` kernel
and the per channel limits are lost. With limits of shape
(G, 1, 1, 1, 1) on a constant stored as a float, SplitFakeQuant's
"Legacy model" branch (`split_fake_quant.cpp` lines 431 to 457) replaces
the FakeQuantize with the unquantized constant. The second finding
contradicts D-0089's record, which read the probe's third column as the
NPU computing one range per output channel. This entry corrects the
record and measures what else the branch touches.

**The prediction first.** `experiments/predictions/d0089-impact.md` was
committed at c3f7ed9, 11:08:57 UTC. The study's first run, a probe of
the trace's reproducer and NNCF's `resnet18` through the text route, was
at 11:10:23 UTC (its first output file). The recorded run, at 25ca9ba
from a clean tree, ran from 11:35:58 to 11:47:24 UTC and exited 0. Its record is committed
unedited at a953036. The docs in this entry were edited while it ran;
the run reads only committed records, IRs and the tools.

**The study** (`scripts/d0089_impact.py`, `test/Python/test_d0089_impact.py`).
Everything offline, with `ZE_ENABLE_ALT_DRIVERS` pointing at the no
driver stub, so the NPU is hidden and nothing runs on it. For each IR it
reads the OpenVINO graph (where each contraction's weights come from),
runs the self-built `vpux-translate` and `vpux-opt` with IR dumps before
and after `split-fake-quant` and after `convert-IE-to-VPU-NCE`, and
classifies every weight FakeQuantize by the location the pass gives its
result (`const_no_rescale`, `const_rescaled`, `const_dequantized`,
`const_quantized`) or by its survival. It then checks that every
contraction quantized in the IR reaches the DPU with a quantized weight
type, compiles the IR with the installed compiler (PLUGIN, offline) and
with the self-built compiler DLL in a copy of the installed package, and
compares both blobs with the reported sha256.

**Results** (`experiments/p7/nncf/d0089-impact.json`):

- `nncf_resnet18`: 0 fired, 0 weight quantizers on a float constant; 21
  quantizers on i8 constants, all quantized, and 21 of 21 contractions on
  the DPU with quantized weights. The installed blob is the reported
  66df69f6..., and the self-built blob equals it apart from
  `info.compiler.hash`. Held.
- `project_int8`: 62 IRs, every one matching the xml and bin sha256 its
  records hold. 1899 weight quantizers, all on i8 constants and
  quantized; 0 on a float constant; 0 fired. The 18 float weights, in
  three `-O2` builds, are layers the mixed precision policy keeps in
  FP16, with no quantizer. Every quantized contraction reaches the DPU
  quantized. The 45 reported with PLUGIN reproduce their blobs, and the
  self-built blobs equal them apart from the hash, each deterministic
  over three compiles; the 17 reported with DRIVER are shown at the IR
  and through the self-built compiler only. Held.
- `nncf_reduced_limits`: fired 17, 11 and 16, all `const_no_rescale`, no
  other weight quantizer touched; those layers reach the DPU with f16
  weights. The installed blobs are the probe's, and the self-built blobs
  equal them apart from the hash. Held.
- `nncf_as_built` (the control): 0 fired; the 17, 11 and 16 quantizers
  are kept and run as the SHAVE kernel. Installed and self-built blobs
  agree apart from the hash.
- The probe's minimal graphs: the depthwise "int8 weights" graphs with
  one range per output channel fire (0.0038 with no activation
  quantizer, 0.0041 with one), and so does the dense one (0.0061); the
  per kernel column graph (0.341) keeps its FakeQuantize.

The secondary guess, that the self-built compiler's blob equals the
installed one apart from the hash for whole networks (about 60 percent),
also held, 56 of 56 where there is an installed blob. The prediction
d0089-impact is answered in full.

**Two limits of the text route.** `vpux-opt` then `--export-ELF` fails
for 17 project IRs (the nine `resnet18` and eight `efficientnet_b0`
builds; the printed `#const.FuseWeights` does not parse back), and for
the three NNCF models as built the text route's ELF differs from the
installed blob in constants, SHAVE parameters and barriers, though the
self-built DLL's blob does not. The verdicts rest on the dumps and the
DLL route; the text route ELF comparison is recorded where it works.

**What changed.** D-0089's record has a correction bullet with links to
the source at 2504676, and its summary a sentence; the status stays
open, upstream, reported. ADR 0055 has an addendum. `docs/QUANTIZATION.md`,
`report/sections/upstream.tex`, the README's defect row and the
docstring of `scripts/nncf_attribution.py` say the same. No reported
result is affected, so no defect is opened; the next free ids stay ADR
0067 and D-0110. Separately, a local path in this log now reads
`C:/dev/npu-mlir`, and no tracked file names a user directory. Next is
N4.

## 2026-12-27 Phase N4: a small network and the three tiles, on the writer's own plans

**What N4 set out to do.** Option 2's fifth phase (spec Section 19,
brief `tasks/v3-N4-multi-tile-network.md`): extend the native backend
from one layer on one tile to several layers, several tiles and a small
network; compare each blob with Intel's; validate programs over several
tiles; and prepare, but not run, the attended device run. Branch
`phase/v3-n4-network` from c053f4a. Nothing ran on the NPU: every tool and
test ran with the NPU hidden from its process.

**The network and the references** (27d23f4). Of the suite's seven
networks, four compile with SHAVE kernels (`conv_bn_relu_stack`, the
first considered, among them) and `lenet_batched` is `lenet` at batch 2,
so the choice was between `depthwise_separable` and `resnet_block`; `resnet_block` needs only N3's layers plus a ReLU, a
channel multiply and an elementwise add, and its installed blob ran in P4.
`scripts/n4_reference.py` compiled Intel's references offline with the
NPU hidden: the network by default (909b8b43, P4's blob), with
`NPU_TILES=1` (12cba852) and `mb_conv` by default (b4bea113). Unlike N3,
the self-built compiler does not reproduce the one-tile network blob (it
plans five tasks, the installed compiler four), so there was no compiler
IR to read a plan from: N4's plans had to be the writer's own, and
HARDWARE_NOTES gained PLAN-12 to PLAN-20 for the rules they need.

**The prediction before the writer** (b8477bf, 13:26:48 UTC): the
twelve structure counts of the three blobs, and for the device run
bitwise and tolerance outcomes and three time ratios.

**The writer** (92ceaa7, 5f893c4, 73c9d35). The shared encoder moved to
`Encoding.h` unchanged, N3's blob checked unchanged after the move. The
program writer computes a height split in which each tile computes its
band of rows from an overlapping input band: no halo regions, no DDR
spills, no barrier reuse, which keeps every rule it needs public and
every barrier countable. Two things were learned on the way. The band
sizes were at first the writer's own search; Intel's
`splitSegmentedShape` (`attributes.cpp:600-627`) is a public rule for the
same question, so the writer now takes it where the permute's and the
add's views allow and searches only where they do not (`mb_conv`'s
segmented 19, 19, 18 does not fit; 19, 18, 19 does). And the front's
routing could abort the tool on a refusal through an unchecked
`llvm::Expected` (D-0110), found by the first run of the new lit file.

**The comparison** (78c7b93, `experiments/n4/comparison.json`). All twelve
structure counts were as predicted. Stage C (`resnet_block`, one tile,
against Intel's one-tile blob): Intel keeps the input's eight channels in
a compressed mode, folds the channel multiply into the weights, uses
`NTHW_16` for the convolutions and writes the output from one port; the
writer pads to sixteen channels, puts the multiply in the weight table's
scale and splits the output over both ports, so it has three DMAs, one
barrier and one work item more. Stage D (`mb_conv`, three tiles, against
the installed blob): the same 45 sections, the weights byte for byte, the
weight table apart from its weight pointers (one CMX offset), the
enqueue words equal; Intel's halo regions and its split of the permute's
flat view are the plan's differences. Stage E (`resnet_block`, three
tiles): Intel has 15 variants and halo regions; against the writer's
one-tile blob every task is the same task on a band of rows. Every
differing field is in a named category of the plan; nothing is
unexplained.

**The validator** (78c7b93, `experiments/n4/validator.json`). Five checks
added to N3's seven, the first of them a simulation of the barriers that
gives the order every other check uses. Its first draft failed on Intel's
own three-tile blobs twice: it read the NN runtime stacks from a record
that does not hold them (D-0111) and bounded a task's whole output by the
CMX of the tiles its halo regions write to (D-0112). Both were fixed
before it was committed. It passes on the writer's three blobs, N3's and
32 Intel blob files from N1 to N4 (the four `lenet` blobs with SHAVE
tasks skip the two order checks, with a note), and a test mutates a blob
against each new check.

**The attended run, prepared** (579ace8, f54e9ea).
`scripts/n4_device_run.py` reuses N3's guard and record with N4's
validator, for two installed blobs and four new ones, and requires the
prediction's output rule. Its dry run passed every blob check; nothing
ran on the device.

**What it settles and what it does not.** This project can write, from
public rules, programs for a small network and for the 5010's three
tiles that are well formed by every static check it has and whose
differences from Intel's are all differences of plan. It does not show
that they run or compute the right outputs; that is the attended run's,
and waits for the owner's approval of four sha256 values. Intel's own
multi-tile plans (halo regions, spills, workload splits, the DMA split of
D-0109) are not reproduced, and INT8, SHAVE tasks, depthwise
convolutions, pooling and strides above 1 are out of scope.

## 2026-12-27 Phase N4-C: the device lost on the first three-tile blob, and the input rows a variant reads

**Symptom.** N4 merged at 5aad3ae (PR #43) with the attended run
prepared. The owner approved the four new sha256 values and was at the
laptop. `scripts/n4_device_run.py` ran calls 1 to 12 cleanly (the
installed `resnet_block` and `mb_conv` blobs, Intel's one-tile network
reference, the writer's one-tile network, three seeds each). Call 13, the
writer's `mb_conv_c64_h56_k3_f16` on three tiles (189463a6), seed
20261223, ended with:

```
npu-run: error: zeEventHostSynchronize failed: ZE_RESULT_ERROR_DEVICE_LOST (0x70000001)
```

about 61 s after it started. The script stopped, printed the recovery
steps and wrote the partial record. Windows still listed the device as
working; with the owner's approval the health check (recovery step 3)
passed. Nobody touched the device or the driver. Branch
`phase/v3-n4c-device-run` from 5aad3ae; the partial record is committed
unedited (25516b1, sha256 f392fa3b...).

**The twelve calls, offline** (75ab222, dfce934). `scripts/n4_partial_eval.py`
reads the run directories, refuses any output whose sha256 differs from
the record and any input that its own preparation does not reproduce
byte for byte, and evaluates what the run script would have: every
output within the FP16 tolerance, each call's timed runs equal, Intel's
one-tile reference bit for bit the installed blob, the writer's one-tile
blob within tolerance of both (at most 0.00048828125 apart, so not bit
for bit), and the writer's one-tile blob over the installed blob 0.807,
inside [0.7, 2.0]. Two of the prediction's items are answered and hold,
one is falsified by the device failure, five stay unanswered.

**Which wait, and why 61 s.** The run directory shows graph creation and
initialisation done (`pfnGraphInitialize`), so the error came from
`Graph::execute`'s `zeEventHostSynchronize` on the first (warm-up)
execution. npu-run gives that wait 10 s and turns `ZE_RESULT_NOT_READY`
into a timeout (exit 3); the driver did not return `NOT_READY` at 10 s
but `DEVICE_LOST` at about 61 s, under the process timeout of 300 s. Why
the driver held the wait for 61 s is not in npu-run's source or any
public source; the Windows driver is not public. The likeliest reading
is the driver's own job timeout followed by a device reset, and the
recovery steps now say the driver may reset the device on its own.

**Root cause** (D-0113). Read against the public rules, not against
Intel's blob: a variant's IDU workload is the input range its output
needs (`inputForOutputDim`, `tiling.cpp`:2293-2330, through
`computeInputWorkload`), clipped to the input, with the clipped pads. The
writer wrote the output band's extent: on tile 0 of `mb_conv` 19 output
rows with one pad row above read 20 input rows, and the writer told the
IDU 19; tile 1 needs 20 and got 18; tile 2 needs 20 and got 19. Every
other mechanism of the blob was compared field by field with Intel's
three-tile blob, which ran in P4 and in this run, and is equal or follows
the same rule. On one tile with same padding at stride 1, the only case
before N4, input and output extents coincide, which is why N3's blob and
the writer's one-tile blob were right and why the fault went unseen: the
comparison filed the differing `workload_size` fields under the plan's
band extents, and no check tied them to a rule. N3's emitter had the
same confusion, harmless for its layer.

**Options.** Patch the band arithmetic in the writer alone; or take the
range from one public rule for both writers and check every blob
against it. The second was chosen: `inputForOutput` in `Encoding.h`
(range and pads, cited as `kRuleIduWorkload` and `kRuleIduPads`), used
by `Writer::variant` and by N3's `Emitter::variant` (which now writes
the clipped pads as well), and a sixth validator check, `idu_workloads`,
which recomputes `(o - 1) * s + k - pads` for every variant and bounds
the workload by its input tensor (1ab2908).

**Verification.** `idu_workloads` passes on the 32 Intel blob files of
N1 to N4, N3's blob and the fixed blobs, and fails on 189463a6 and
7fc840d4 and on two mutations of a passing blob. The writer's one-tile
blob (2059872b) and N3's blob (5e0263b9) are unchanged byte for byte,
and so is the default path (`experiments/n4/default-path-n4c.json`).
The prediction of the second attended run was committed at 2ae11b1
(17:19:24 UTC) before the fixed blobs were compared (17:20:03 UTC): the
fixed `mb_conv` blob (ca7f3cfe) differs from the failed one in its three
`workload_size_y` fields only, the fixed network (716b4aa0) from 7fc840d4
in six, as predicted (`experiments/n4/fixed-blobs.json`).
`scripts/n4c_device_run.py` repeats N4's run with the fixed blobs and
checks that the calls that ran in N4-C give the same outputs again; its
dry run passed every guard check.

**What it settles and what it does not.** The writer's three-tile blobs
broke a public rule that N4's checks did not test, and that rule is now
written once, cited and checked on every blob. That the broken rule is
what lost the device is the likeliest reading, not a shown one: the
second attended run, with the two fixed blobs and the owner's approval,
is the test. Nothing ran on the NPU in N4-C's offline work; every tool
and test ran with the NPU hidden, apart from one local run of twelve
git, prediction and record tests that left the variable unset by
mistake and was stopped; none of those tests opens a device.

## 2026-12-27 Phase N4-C: the second attended run, with the fixed three-tile blobs

**What ran.** N4-C merged at 40504c0 (PR #44) with the second run
prepared. The owner approved the two fixed three-tile blobs (ca7f3cfe,
716b4aa0) and was present. Before the run no other process used the NPU,
the laptop was on AC power, Windows listed `Intel(R) NPU` as working, and
the dry run passed its 23 guard checks. `scripts/n4c_device_run.py` ran
from a clean tree at 40504c0 from 19:32:45 UTC and exited 0. Branch
`phase/v3-n4c2-device-run` from 40504c0; the record is committed
unedited (`experiments/n4/device-run-2.json`, sha256 e4d02ab6...).

**The result.** All 24 calls ran, in N4's order on seeds 20261223 to
20261225, each deterministic within itself, the driver 32.0.100.4841 in
every call; every check the run requires held. The writer's `mb_conv` on
three tiles gives the installed blob's outputs bit for bit on every seed
(6fb5925bd643, 4a444240276b, f372cc757d72, the hashes of N0-C, N2-C and
N3-C), and the writer's network on three tiles its one-tile network's
(073d1ab252d0, 04f8adf45118, 1707b24b2de4). The writer's networks are
within tolerance of Intel's, at most 0.00048828125 apart, and not bit for
bit, as predicted: Intel folds the channel multiply into FP16 weights,
the writer applies it in the PPE's FP32 scale. Intel's one-tile
reference is bit for bit the installed blob, the installed runs before
and after agree, and the 12 calls that ran in N4-C's first run give the
same outputs again.

**D-0113 isolated.** The fixed `mb_conv` blob differs from 189463a6, which
lost the device, in three `workload_size_y` fields (6 bytes) and nothing
else, and it ran cleanly on three seeds. So those three fields caused the
device loss. How they did, inside the device and the driver, is still not
shown, and neither is why the driver's wait in the first run took 61 s.

**Timing, and how little it says.** Median device times in
microseconds: installed `resnet_block` 44.5 before and 45.1 after,
installed `mb_conv` 112.2 before and 140.8 after, Intel's one-tile
reference 35.8, the writer's one-tile network 36.9, the writer's
`mb_conv` on three tiles 86.6, the writer's network on three tiles 45.0.
All three ratios are inside the brackets committed before the run:
0.684, 0.824 and 1.219. Each call timed 2 runs. The installed `mb_conv`
moved from about 103 to 142 within the run (its three calls after read
103.1, 142.2 and 140.8), as it moved in N3-C. The writer's `mb_conv` on
three tiles read 86.3 to 87.1 on all three seeds, below every installed
reading: it was faster in this run. The NPU's clock is not explained
(`docs/MEASUREMENT.md`), so nothing finer is claimed: not by how much,
and not that the writer's plan (no DDR spill, no halo regions,
overlapping bands) is faster in general.

**What it settles and what it does not.** Blobs written by this project's
own code, from public rules alone, run a small network on one tile and
on three and a layer split over the 5010's three tiles, and compute
exactly what Intel's blobs compute (or, for the network, within
tolerance of it, by a known difference of where the multiply is
applied). N4's gate, a small network runs natively, is met, and with it
Option 2's planned phases N0 to N4 are done. The prediction
`n4c-device-run` is answered in full and holds; `n4-multi-tile-network`
stays falsified by the first run's device failure, and its open items
hold with the fixed blobs. D-0109 stays open, and N4's refusals (INT8,
SHAVE tasks, depthwise convolutions, pooling, a stride above 1, barrier
and CMX reuse) stay refused by name. Every approval covered
only the blobs it named. Next is the owner's decision on releasing
Option 2 as 3.1.0.

## 2026-12-27 R310: release 3.1.0, Option 2's native backend

**The brief.** The owner decided on 2026-12-27 to release Option 2's
phases, N0 to N4, as 3.1.0, with the native backend opt-in and
experimental and a new chapter in the report. Branch
`phase/v3-r310-release` from a4180f8 (PR #45), local commits only. No
device work at all: every compile, test and tool run had the NPU hidden
(`ZE_ENABLE_ALT_DRIVERS=C:\dev\n0\no-driver\ze_no_driver.dll`, a path that
does not exist), pytest ran with `-m "not npu"`, and nothing queried or
ran the NPU.

**The version.** 3.1.0 in `CMakeLists.txt`, `pyproject.toml` and
npu-run's report manifest, whose `tool_version` still said `3.0.0-dev`.
The tools' `--version` prints only LLVM's version, so nothing else states
the project's. The native emitter's identity string names no version, so
the native blobs do not change with it. Both trees rebuilt and
`check-npu` passed 196 of 196 in each (`C:\dev\npu-check.cmd`).

**The offline regression check.** No existing script compiled the whole
suite at every level offline (N2 to N4 checked five members at `-O0`), so
`scripts/r310_regression.py` does: each suite member at each level in a
fresh process, as P8's `levels_agreement.py` compiled it
(`npu_compile.levels`, `compile_onnx`, no repeats), with the NPU hidden,
each blob compared by sha256 and size with P4's `-O0` blob and with P8's
blob at the level where P8 compiled offline with PLUGIN. Run at ea71572
from a clean tree (`experiments/r310/offline-regression.json`): 110 of
110 compiles unchanged, 146 of 146 comparisons equal (38 against P4, 108
against P8), every compile's manifest with no NPU present. P8 compiled
`mobilenet_v3_small` and `efficientnet_b0` with DRIVER at every level;
DRIVER is the driver's compiler and compiles only with the device, so
those six cells were not checked and the record lists them with that
reason (their `-O0` blobs are among P4's PLUGIN blobs, which match). The
same run wrote the four native blobs that ran on the device with the
documented commands: 5e0263b9, ca7f3cfe, 2059872b and 716b4aa0, each
equal to its device record's sha256. No blob differed. `check`
recomputes every verdict from the records the record names; its first
version compared the DRIVER cells in sorted order against the run's
suite order and failed on a correct record, fixed before the record was
committed. `test_r310_regression.py` reads the record and shows each rule
failing.

**The report.** `report/sections/option2.tex`, "Native code generation":
N0 to N4, the validator, every attended run with N4-C's device loss and
D-0113, the predictions, the offline regression check and the limits.
50 macros added to `results_to_tex.py`, each from a field of a committed
record under `experiments/n0` to `n4` or `r310`; two formats (`sha8`,
`checked`) and two tables (the attended runs, N4's structure against its
prediction and Intel's blobs), each traced by `test_report_macros.py`.
The prose check caught `Apache 2.0` broken over a line and two bare
`5010`s, now `NPU 5010`. The 61 s of N4-C's device loss is not a field of
any record (it comes from the run directory's timestamps), so the report
says "about a minute" and names the source. The PDF built locally with
tectonic 0.17.0 (`tectonic-0.17.0-x86_64-pc-windows-msvc.zip`, sha256
`f61ce51f0b0ade1015b7de7ef368541c5424e9756ecbd0d7af97d6d48030845f`;
`tectonic.exe` `99ffcfdbf1ebf8bdda9e791942e3d06aedb12463fddc33f07de6f5211c8bf08d`,
the binary ADR 0062 records) in a scratch folder, with no error and only
the one underfull box `upstream.tex` already had. CI's `report.yml` runs
on the push of the branch, since it touches `report/**`.

**The fresh clone.** `main` at a4180f8 cloned from GitHub over https into
`C:\dev\npu-mlir-qa`, BUILD.md followed literally with the published
LLVM package: downloaded again with `curl` (SHA-256
`c2dea0fdde0385a33e7d1bef37e00522a3eb89370f5654646930f6f362768ced`,
equal to the published `.sha256`), extracted with Windows' `tar` into a
scratch folder, the project venv from `requirements-lock.txt`, configure,
build (76 steps), `check-npu` 196 of 196, and `pytest -m "not npu"` with
the NPU hidden: 895 passed, 85 skipped (the suite not fetched, the suite
venv's PyTorch, the dialect references not generated), 12 deselected,
in 22 min 47 s. After `cmake --build build --target npu-dialect-doc` the
two dialect reference tests passed and the tree stayed clean. OPTION2's
native command: the microbenchmark fetched with the project venv
(`fetch_suite.py --group microbenchmarks --only mb_conv_c64_h56_k3_f16`,
export hash ok), then `npu-compile --backend native` wrote
`mb_conv_c64_h56_k3_f16.blob`, 110592 bytes, sha256 `5e0263b9...`, the
blob that ran in N3-C, deterministic; `npu-translate --ovir-to-native` on
the `ovir` module npu-compile wrote gave the same sha256; and
`n3_validate.py` passed it. `git status` in the clone was clean; the
clone was deleted. The self-built Intel compiler recipe was not rerun.

**What the QA found in the docs.** No defect. Four gaps, fixed:
OPTION2's "How to emit a blob" read IR from N0's work directory and wrote
into N3's, which a fresh clone does not have, and said neither how to
fetch the layer nor how to hide the NPU (it now fetches the
microbenchmark, writes under `out\`, runs npu-translate on the `ovir`
module npu-compile writes, and names the expected sha256), and N4's
section did not say `resnet_block` needs the suite venv; BUILD.md did not
say the 26 microbenchmarks are generated with `onnx` alone (checked: all
26 fetch from the project venv into a scratch cache), that its configure
line names this checkout's venv, or how the two dialect reference tests
stop skipping.

**The docs.** ADR 0068 (what 3.1.0 promises for the two backends: the
subset, refusal by name, experimental, the attended-run rule for every
new blob, the licence reading carried), RELEASE.md's 3.1.0 section (one
row per Option 2 gate, what 3.1.0 adds and does not cover, the default
path evidence, the QA), `test_release.py`'s gate tests, the README's
section on the backends, ARCHITECTURE, the docs index, OPTION2, BUILD,
ADR 0062's addendum, PHASE_STATE (3.1.0 released pending the tag, the
post-release list) and the CHANGELOG (`[3.1.0] - 2026-12-27`).

**The checks.** In the main checkout, with the NPU hidden:
`npu-check.cmd` (both trees, 196 of 196 lit tests each), `pytest -m "not
npu"` (990 passed, 7 skipped: the suite venv's packages and the two
dialect references older than the ODS source, 12 deselected), REUSE,
ruff, black, mypy (also for Linux), the dash lint, `results_to_tex.py
--check`, `readme_measured.py --check` and `r310_regression.py check`.
