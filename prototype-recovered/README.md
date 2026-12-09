# Recovered GPU-selection prototype

Recovered from the OpenCode session in parked boat **`bc9183750`**
(session `ses_da8edfb97ffeQoCjcsACrNRIEo`, 2026-12-08). The files themselves
were written under `/tmp/boats/bc9183750/tmp/opencode/proto/`, which was *not*
included in the boat's park archive, so they were reconstructed from the
session database: the initial `write` calls plus the 29 `edit` calls and two
`sed -i` commands recorded in tool state, replayed in sequence.

## Files

| file | lines | what it is |
|---|---:|---|
| `level01.py` | 726 | The prototype itself: ATOMS8 tree selection levels 0→1 in torch, with a numpy `Model`, GPU rank/Hermite/atom statistics, batched Newton, h-tables/interpolation, re-rank, and a CPU `atomvine` comparison. |
| `debug_ref.py` | 170 | numpy float64 reference port of the data pass and Newton loop; checks GPU vs numpy vs the C++ pair copula. |
| `bench_atoms.py` | 88 | isolates the atom data pass, comparing the eager per-atom loop with the `torch.compile` fused kernel. |
| `final-run.txt` | 55 | the two final benchmark/session outputs (d=100, n=100 000, RTX 3080). |
| `reproduced-run-torch2.11.txt` | — | a fresh full run of the recovered code in this boat (torch 2.11.0+cu128). |

`level01.py` was reconstructed at the *final* state of the session (after the
last edit at seq 1047). `debug_ref.py` and `bench_atoms.py` were each written
once and never edited.

## Validation already done here

- All three files pass `python -m py_compile`.
- `level01._selftest()` passes with numpy 1.26.4 / scipy 1.11.4 (torch stubbed,
  since torch is not installed in this boat): the Acklam normal quantile,
  orthonormal Hermite recurrence, and the quadrature weights (ΣW = 1) check out.
- `Model()` builds the expected `Phi[2304, 52]`, 44 Hermite terms + 8 atoms.

## What the session measured (RTX 3080, d=100, n=100 000)

Correctness against `atomvine` CPU (`trunc_lvl=2`):

| check | result |
|---|---|
| tree 0 / tree 1 edge sets | identical (99 / 98 edges) |
| max \|dθ\| | 2.124e-04 (median 2.791e-05) |
| max \|dA\| | 2.094e-05 |
| max \|d mean loglik\| | 1.001e-07 |
| max \|d edf\| | 2.685e-02 |
| candidate fits | 5048, same as CPU |

Timing: **1.46 s** including one-time compile (~0.59 s), **~0.88 s** steady
state, vs **12.97 s** for the CPU. Break-down at steady state: atom stats
236 ms, Newton 411 ms, Hermite stats 113 ms, rank columns 54 ms, h interp 29 ms,
re-rank 23 ms, host sync + MST 0.6 ms.

The measurements settled four things:

1. The fp32 boundary is the **gradient**, not the objective. fp32 objective /
   gradient stalls at the `grad_tol=1e-6` noise floor.
2. The atom pass is a **fused gather+reduce**, not a log-throughput problem:
   eager 1021 ms → compiled 68 ms for all 4950 pairs.
3. Host sync is free (0.6 ms for both levels); keep MST on the host.
4. Batched Newton needs the active/converged/failed masks and an early
   line-search break.

## Re-run here

A fresh full run was done in this boat with the existing
`~/atomvine-torch/.venv` (torch 2.11.0+cu128, atomvine 0.1.0, RTX 3080).
The **numerics reproduce exactly**: identical edge sets (99/98), and the same
`max |dθ| = 2.124e-04`, `median 2.791e-05`, `max |dA| = 2.094e-05`,
`max |dll| = 1.001e-07`, `max |dedf| = 2.685e-02`. That run is in
`reproduced-run-torch2.11.txt`.

The **timing does not** reproduce, because torch/Triton changed: the saved
run on 2.11 is 5.49 s (3.56 s compile + 1.28 s atom stats + 371 ms Newton)
versus 1.46 s on the original 2.15+cu132 (0.59 s compile + 236 ms atom stats +
411 ms Newton). The CPU baseline in the saved run was 20.1 s instead of 13.0 s,
so the speedup is ~3.7× end-to-end rather than ~9×. Treat the old 1.46 s figure
as torch-version-specific, not a property of the kernel design.

## Known rough edges (left as-is)

- In `main()`, `cmp_edge` is defined *after* the tree-1 loop that can call it.
  It only survives because tree-1 edges were all AIC-independence in these
  runs; a fitted tree-1 edge would raise `NameError`.
- `debug_ref.py` keeps the original hard-coded `bc9183750` path (harmless when
  run from this directory).
- The compiled atom kernel is sensitive to the last partial chunk size, so
  compile/timing numbers move a lot between torch versions.

## What is not recoverable

- There was **no git commit and no branch**. The tree was clean at `40eea91`;
  the prototype existed only in `/tmp`, and the boat's park archive excludes
  `tmp`, so this database replay is the only copy.
- The venv (`torch 2.15.0+cu132`, `atomvine`) and any compiled Triton cache
  are gone.
- `debug_ref.py` still has the original hard-coded
  `sys.path.insert(0, "/tmp/boats/bc9183750/tmp/opencode/proto")`. It is
  harmless when running from this directory (Python also puts the script
  directory on `sys.path`), but it can be pointed at `os.path.dirname(__file__)`.

## Running it again

Current boat has an RTX 3080 visible, but no torch installed. Roughly:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install torch atomvine numpy scipy
python level01.py --d 100 --n 100000 --chunk-pairs 128
```

`--skip-cpu` skips the slow atomvine CPU baseline.
