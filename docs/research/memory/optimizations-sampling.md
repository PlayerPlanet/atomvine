# CPU sampling plan scratch optimization (v0.3 memory report follow-up)

Branch: `research/opt-sampling-memory`, based on `research/memory-profile` (commit `4a630b3`).
Scope: the highest-value safe fixes from `docs/research/memory/sampling-gpu.md` that fit in
`cpp/src/sample.cpp` (CPU plan scratch) without touching the table-build/kernel files owned by
other agents.

## Changed files

- `cpp/src/sample.cpp`
  - Replaced the grow-only `thread_local PlanScratch` in `Vinecop::run_plan` with a call-local
    `ScratchPool` (one reusable slot per concurrently running worker block, freed when the call
    returns). Slots hold `U` and `Z` in one allocation (with `Z` 32-byte aligned) and are acquired
    and released by the block lambda, so multi-block calls reuse slots without retaining them in
    the persistent `WorkerPool` threads.
  - Large slots (`>= 64 KiB`) are allocated directly with `mmap`/`VirtualAlloc` (with a
    `::operator new` fallback on other platforms) and unmapped on release, so returning from a plan
    gives the pages back to the OS instead of leaving them in glibc arenas after table builds have
    raised the dynamic mmap threshold. Tiny slots stay on the heap to avoid an mmap per tiny call.
  - Added a total scratch budget of 256 MiB across active workers in `block_rows`:
    `total_cap = max(1024, 256 MiB / (16 * nslots * nt))`, intersected with the existing
    64 MiB per-block cap, `per_thread` and the 131072-row cap. Rows stay multiples of 4, as before.
    At d = 20, n = 1e6, 16T inverse: block rows 62,500 -> 26,888, blocks 16 -> 38. At 1T the
    per-block 64 MiB cap still gives 107,548 rows / 10 blocks (unchanged schedule).
- `benchmarks/memory/sampling-gpu.py`: updated `block_rows()` to mirror the total-scratch budget
  (block/predicted-scratch fields in `cpu-child` output now describe the new schedule).
- `tests/test_sampling.py`: extended `test_threads_do_not_change_results` with a high-thread run
  (64 requested threads, many more blocks than active workers) plus a repeated call, exercising
  block-boundary invariance and call-local scratch-pool reuse.
- `docs/research/memory/optimizations-sampling.md`: this report.

No changes were made to `cpp/src/vine.cpp`, `pair.*`, `hfunc.cpp`, `sink4.*`, `_core.cpp`,
`_vinecop.py`, or the GPU/torch sources.

## Before/after memory measurements

Reproduced with `benchmarks/memory/sampling-gpu.py cpu-child` on fresh 1500-row fitted models
(payload fitted once per dimension; model JSON passed on stdin), using the same child harness,
`psutil` RSS, `VmHWM` reset and `malloc_trim(0)` as the v0.3 memory report. `peak Δ` is VmHWM
during the call minus the pre-call RSS with input present. `retained scratch` is the post-call
RSS delta after dropping input and output, normalized to the pre-input baseline (the raw
`retained_after_drop_mb` field drops the input array, so for inverse/rosenblatt it is
`retained scratch - n*d*8`; for simulate there is no input).

| op | d | n | T | block rows B->A | blocks B->A | predicted scratch MB B->A | peak Δ MB B->A | retained scratch MB B->A |
|---|---|---|---|---|---|---|---|---|
| inverse | 20 | 1e6 | 1 | 107548 -> 107548 | 10 -> 10 | 67.1 -> 67.1 | 225.4 -> 224.5 | 65.4 -> 0.0 |
| inverse | 20 | 1e6 | 16 | 62500 -> 26888 | 16 -> 38 | 624.0 -> 268.4 | 768.1 -> 420.5 | 608.1 -> 0.0 |
| inverse | 20 | 1e5 | 1 | 100000 -> 100000 | 1 -> 1 | 62.4 -> 62.4 | 76.8 -> 76.0 | 60.8 -> 0.0 |
| inverse | 20 | 1e5 | 16 | 6252 -> 6252 | 16 -> 16 | 62.4 -> 62.4 | 68.9 -> 76.3 | 52.8 -> 0.0 |
| inverse | 20 | 1e4 | 1 | 10000 -> 10000 | 1 -> 1 | 6.2 -> 6.2 | 7.7 -> 7.0 | 6.1 -> 0.0 |
| inverse | 20 | 1e4 | 16 | 1024 -> 1024 | 10 -> 10 | 6.4 -> 6.4 | 3.1 -> 6.5 | 1.5 -> 0.0 |
| inverse | 10 | 1e6 | 16 | 62500 -> 33828 | 16 -> 30 | 496.0 -> 268.5 | 560.2 -> 338.7 | 480.2 -> 0.0 |
| inverse | 5 | 1e6 | 16 | 62500 -> 62500 | 16 -> 16 | 128.0 -> 128.0 | 168.1 -> 166.9 | 128.1 -> 0.0 |
| inverse | 2 | 1e6 | 16 | 62500 -> 62500 | 16 -> 16 | 32.0 -> 32.0 | 48.1 -> 34.8 | 32.1 -> 0.0 |
| rosenblatt | 20 | 1e6 | 16 | 62500 -> 25576 | 16 -> 40 | 656.0 -> 268.4 | 784.3 -> 414.4 | 624.3 -> 0.0 |
| simulate | 20 | 1e6 | 16 | 62500 -> 26888 | 16 -> 38 | 624.0 -> 268.4 | 933.8 -> 587.4 | 614.8 -> 6.7* |

`*` The residual 6.7 MB in `simulate` is the same allocator/RNG residue as before (the old
608 MB scratch was on top of it); it is not plan scratch.

Key effects:

- The d = 20, n = 1e6, 16T inverse drops retained scratch from **608 MB to 0 MB** (and the full
  measured peak delta from **768 MB to 421 MB**, a 347 MB / 45% peak reduction on top of the
  160 MB output). The 16T rosenblatt peak delta drops 784 -> 414 MB and simulate 934 -> 587 MB.
- The previous worst case was `min(hardware threads, 64) * 64 MiB` of permanent retention (1 GiB
  at 16T, 4 GiB at 64 logical CPUs); now scratch is freed on every call, and transient scratch is
  bounded at 256 MiB total across active workers (268.4 MB decimal predicted; measured scratch
  ~260 MB at T16 d20 n1e6).
- Medium/small calls: n = 1e5 d = 20 scratch is bounded by `per_thread` (62.4 MB total), unchanged
  in peak, but now freed on return (52.8-60.8 MB retained -> 0). Differences of a few MB at
  n = 1e4 / 16T are touched-page noise; block sizes and predicted scratch are unchanged there.

## Correctness and determinism evidence

- `pytest -q tests/test_sampling.py tests/test_core_optimizations.py`: **30 passed**.
- Also ran `tests/test_vinecop.py::test_rosenblatt_roundtrip` and
  `tests/test_vinecop.py::test_threads_do_not_change_result`: together with the above, **32
  passed**.
- `test_threads_do_not_change_results` compares 1T vs 4T, 3T and 64T (40,000 rows; at 64T the
  1024-row minimum block gives 40 blocks over the active workers, exercising pool reuse across
  blocks) for inverse/rosenblatt, and repeated calls after scratch release; all bit-identical.
  AVX2 vs generic kernel agreement (`test_avx2_kernels_match_scalar`) still passes.
- During development, a temporary runtime knob switched the total budget between 1024 MiB
  (legacy 62,500-row blocks), 256 MiB (26,888-row blocks) and 128 MiB (13,436-row blocks) in one
  process at d = 20, n = 1e6, 16T. Outputs were byte-identical (`np.array_equal == True` for every
  pair of budgets), confirming block-boundary independence (all block sizes remain multiples of
  4 so the scalar tail rows take the same path). The knob was removed; the committed code uses the
  fixed 256 MiB budget.
- No kernel, table, plan or rounding code changed; only the block size for sufficiently large
  multi-threaded plans and the lifetime/storage of the scratch arrays changed.

## Speed sanity check (shared host, noisy)

The host was shared with concurrent jobs (load average ~6-16 on 16 logical CPUs), so absolute
wall times varied by up to ~2x. The cleanest comparison is an interleaved same-process A/B at
d = 20, n = 1e6, 16T inverse (2 runs per budget, same input/output) to isolate the block-size
cost of the scratch budget:

| total budget | block rows / blocks | wall s (2 runs) | process CPU s (2 runs) |
|---|---|---|---|
| 1024 MiB (legacy schedule) | 62500 / 16 | 5.296, 4.742 | 18.889, 18.664 |
| 256 MiB (chosen) | 26888 / 38 | 5.093, 4.552 | 20.303, 20.828 |
| 128 MiB (rejected) | 13436 / 75 | 5.226, 4.866 | 22.805, 22.819 |

The 256 MiB cap adds ~9% process CPU time at 16T (more row blocks mean more table passes; the
wall times stayed within host noise). 128 MiB adds ~21% CPU time for only ~130 MB more peak
saving, so 256 MiB is the better trade-off. At 1T the schedule is unchanged (same 107,548-row
blocks), so large 1T plans have no block-size regression. For small/medium single calls the
fresh mmap costs a one-time page-fault pass: a standalone `mmap`+`memset(6.24 MB)`+`munmap`
measurement was ~1.9 ms (the d = 20, n = 1e4 scratch slot), while calls with <64 KiB slots avoid
mmap and use the heap path. Final 1T d = 20 n = 1e4 repeats on the loaded host were
0.140-0.145 s (baseline earlier 0.130 s, not a controlled A/B); the expected per-call overhead
from the scratch mapping is at most a few ms. Repeated small calls do not grow RSS because the
scratch is released after each call.

## Risks / skipped items

- **T1 peak not reduced**: the existing 64 MiB per-block cap still allows ~64 MiB scratch in a
  single-threaded call at d = 20, n >= ~108k; only retention is eliminated there. Lowering the
  per-block cap would multiply table passes for 1T single-block runs; not changed.
- **256 MiB budget is per `run_plan` call**, divided by requested `nt` (which is conservative on
  machines with >64 CPUs where the worker pool caps at 64 threads, using at most ~half the
  budget). Very small `nslots`/`n` are unaffected because the schedule is already under budget.
- **No user-facing knob**: 256 MiB is a compile-time constant in `sample.cpp`; exposing it
  through Python would need `_core.cpp` signature changes (owned by another agent).
- **Tiny call allocation**: no persistent scratch cache, so tiny calls allocate small heap slots
  each call (bounded <64 KiB per slot, normally amortized by the allocator). A bounded reusable
  cache could remove the remaining microsecond overhead if profiling ever shows it.
- **Direction-mask table preparation (report finding 6) was not implemented.** `run_plan` still
  calls `PairCopula::prepare_many(..., dir_mask=3)`, building both h1 and h2 for every touched
  edge (wasting 14.2% of table memory at d = 20, 75 MB; 22.5% at d = 10, 43.5 MB). Although
  `PairCopula::prepare_many_dirs` already exists and could be called from `sample.cpp`, doing so
  installs direction-only tables into `tab1_ptr_`/`tab2_ptr_` while `PairCopula::tables()` only
  checks the full `tables_ptr_`; a later `table_data()` call (used by `Vinecop.export_tables` in
  `_core.cpp`) would build a second full table and retain the partial ones. Fixing that requires
  changes in `hfunc.cpp`/`pair.hpp` (table ownership/full-table construction) and `_core.cpp`
  (direction flags in export), so it is left as the next follow-up in those files.
- **Other report follow-ups, not in this worktree's allowed files**:
  - `VineSampler` host export still builds both directions and copies tables into a Python list
    and then a staging buffer (`_core.cpp:615-644`, `_sampling.py:378-396`), and keeps CPU tables
    alive in `VineSampler.vines` (batch K=16 d=20: ~8.4 GB retained, ~10 GB peak host). Proposal:
    destination-buffer `export_tables_into` building only needed dirs, release CPU tables after
    export, drop `self.vines`.
  - `VineSampler` `chunk_rows` is per model, not per batch (`_sampling.py:472-492`): K=16 d=20
    n=1e6 fp64 allocates 12.8 GB U+Z. Proposal: treat `chunk_rows` as total rows across the batch
    (`m = max(1, min(n, chunk_rows // K))`).
  - `VineSampler.simulate` draws full `w` before `_run` regardless of chunking
    (`_sampling.py:465-470`, 2.56 GB at K=16 d=20 n=1e6 fp64); chunk RNG draws per row chunk.
  - Torch fallback `_levels_torch` materializes `[P,8]` temporaries and cannot bound rows
    (`_sampling.py:147-171,514-540`, ~576 B/row fp64, ~0.6 GB at N=1e6, ~9-10 GB at N=16e6).
  - CPU `Vinecop.simulate` still allocates the full `n*d*8` RNG input (`_vinecop.py:384-385`,
    160 MB at d=20 n=1e6); row-chunked `rng.random` is shape-independent for PCG64 and would
    remove that temporary (also caps per-call scratch if combined with `run_plan` chunks).
  - Remaining report items unaffected here: GPU `_as_input` bool temporaries and output gather
    duplicate, guide-build chunk temporaries, `AlignedVector::BlockPool` 192 MiB cache, CPU
    `PairScratch` 96 KB/worker, Z-slot compaction (5-10% scratch), and table-build scratch reuse.
