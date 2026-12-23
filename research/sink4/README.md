# sink4 — recovered research prototype

sink4 is a grid minimum-information pair copula (Bedford, Daneshkhah and Wilson 2016,
arXiv:1210.7485). On an M = 61 node grid (zmax = 3.6), the node probabilities are
`P_ab = exp(alpha_a + beta_b + S_ab)` with `S = E^T Theta E + sum_k gamma_k F_k`: a Ke = 12
Demmler–Reinsch basis plus 8 tail atoms (152 parameters). The Sinkhorn potentials alpha, beta give
exactly uniform margins. The fit is penalised Sinkhorn–Newton with profiled margins and a tensor
Hessian with a Schur complement. `fit_auto` picks among six (lam, q) penalties by AIC (weight 2).
The density is bilinear on the grid, so h and h^-1 are closed-form piecewise quadratics.

The only copy lived on aboat boat `b19a173da` (`/tmp/boats/b19a173da/work/sink/dsflash/repo`,
2026-12-08). It was never pushed, and the boat was lost. This directory was rebuilt **only**
from the archived opencode transcripts of that boat
(`homeserver:~/.local/share/aboat/archive/b19a173da/*.json`). No other source was used.

## Layout

| path | what | source session |
|---|---|---|
| `fp4/` | numpy prototype (`research/fp4` on the boat) | read in full by the three C++ racers |
| `results/` | the prototype's recorded result CSVs | same |
| `cpp/` | C++17 + pybind11 port `sink4_cpp` (the racer that passed parity and was fastest) | `ses_daa405e59ffe…` "C++ sink4 copula implementation", worktree `sink/dsflash` |
| `cpp_alt/daa405e9/` | the second complete C++ port | `ses_daa405e92ffe…` "Implement sink4 pair copula in C++", worktree `sink/dspro` |
| `variants/nonfinite/<agent>/` | three competing fixes for NaN/inf input in `grid.py` | `ses_daa4b106cffe…` (dsflash), `ses_daa477918ffe…` (dspro), `ses_daa418d67ffe…` (minimax) |
| `recover/recover.py` | the recovery script | — |
| `recover/provenance.json` | per-file source, status and number of replayed events | generated |

A third C++ racer (`ses_daa405eb1ffe…`, worktree `sink/minimax`) hit a provider quota error
before it wrote any code. The task prompt mentions a Rust racer, but no Rust session is in this
archive.

## How the files were recovered

`recover/recover.py ARCHIVE OUT --export research/sink4` puts every tool call of all 18
sessions in timestamp order. It replays the calls separately for each worktree (`lineage`):

* `read` output and simple `cat` / `head -N` / `sed -n 'a,bp'` shell output are observations.
  A full read sets the file. A partial read is checked line by line against the replayed
  state.
* `write` and `edit` (exact old→new replacement) are applied in order. Errored calls are
  skipped.
* The `sink/dsflash` racer edited its C++ mostly through `python3 - <<'EOF'` patch scripts
  inside shell commands, plus one `sed -i` and two `cat >` heredocs. The script runs those
  patch scripts in a throwaway sandbox that holds the lineage's files. It also emulates `cd`
  (one `cd` into a directory that did not exist failed on the boat, so that patch is skipped,
  as bash skipped it).
* Every exported file is written out whole, or as `*.partial` with `# !!! MISSING` markers.
  Nothing was filled in by hand. **No file in this directory contains reconstructed (invented)
  code, so there are no `RECONSTRUCTED` markers.**

Checks that passed:

* All 28 shell patch scripts that changed files (plus one that only printed a check) exited 0, and each printed exactly what the transcript recorded
  (`ok`, `patched`, …).
* Line-number anchors that `grep -n` printed after specific patches match the replayed
  versions: `27: FitResult run(const double* N)`, `69:#define SINK4_SIMD 1`,
  `74:class Pool {`, `103:inline void dot4(`, `9:`/`308:` in fit_impl.hpp, and
  `174: … placeholder`.
* A later `sed -n '295,420p' src/fit_impl.hpp` view matches the replay. So do all 11 later
  partial reads of `cpp_alt/daa405e9/src/sink4.hpp` and the 6 partial reads of the
  non-finite `grid.py` variants.
* The prototype was read in full in up to three worktrees, and the copies are identical.
  Every prototype file's byte size equals the size in an `ls -la` listing on the boat.
  `kl_summary.csv` matches with CRLF line ends, because the `csv` module writes CRLF; it is
  stored here with LF.

Changes made on top of the recovered text are limited to relocating
`research/{fp4,sink4_cpp}` to `research/sink4/{fp4,cpp}`. These relocation edits are listed in
`RELOCATE` in recover.py, and each one must match exactly once:
`from research.fp4` → `from research.sink4.fp4`; repository-root depth `parents[N]` → `parents[N+1]`
(`parents[2]` → `parents[4]` in `cpp_alt/`); and the path of the reference `kl_summary.csv` in
the two `bench_kl.py` files.

## Completeness per file

Prototype (`fp4/`): **complete** — `__init__.py` (empty), `bench.py`, `cases.py`, `fp4.py`,
`grid.py`, `kde4.py`, `sink4.py`, `tune.py`, `tests/__init__.py` (empty), `tests/test_family.py`,
`tests/test_fp4.py`. These are all byte-exact.
**Missing** (listed on the boat, never displayed): `gpu_newton.py` (6179 B), `gpu_probe.py`
(9481 B), `gpu_stats.py` (7644 B). These were GPU experiments for the FP4 GEMM idea. sink4,
grid, bench, tune, kde4 and the tests do not import them, so nothing here depends on them.

Results (`results/`): **complete** — `kl_summary.csv` (the recorded KL numbers).
**Partial** — `eval_speed.csv.partial` (first 40 of 3683 bytes' worth of lines) and
`kl.csv.partial` (header + 2 rows of 92 181 B). **Missing** — `fp4_loss.csv`,
`fp4_loss_summary.csv`, `gpu_newton.csv`, `gpu_probe.csv`, `gpu_stats.csv`,
`tune_candidates.csv`, `tune_grid.csv`.

C++ (`cpp/`): **complete** — `CMakeLists.txt`, `pyproject.toml`, `src/core.hpp` (12 replayed
events), `src/fit_impl.hpp` (20), `src/model.hpp` (4), `src/module.cpp` (5),
`tests/test_parity.py`, `tests/test_robustness.py`, `bench_kl.py`, `bench_speed.py`.
`results/kl_cpp.csv` and `results/speed_cpp.csv` were written on the boat but never displayed.
Their printed tables are quoted below.

`cpp_alt/daa405e9/`: **complete** — `CMakeLists.txt`, `pyproject.toml`, `src/sink4.hpp`,
`src/module.cpp`, `tests/test_parity.py`, `bench_kl.py`. It has no `bench_speed.py`; the racer
never wrote one. Its last edit (a vectorised `B = Cc - Cr W` in the Schur block, 1796738995748)
was made seconds before the boat was lost. It was **never compiled or tested on the boat**.

`variants/nonfinite/`: three complete, mutually exclusive versions of `grid.py` plus their
tests. They come from three agents racing the same task in separate worktrees
(`runs/t3_nan/*`). Their edits never reached the `sink/*` worktrees: those still held the
original 181-line `grid.py` when the C++ racers read it, after the non-finite sessions had
started. So the prototype in `fp4/` is the version the C++ ports were checked against.
Applying the three variants one after another is impossible, because each rewrites the same
lines. Choosing one would be an editorial decision, so none was merged.

## Recorded numbers (from the transcripts)

Prototype, `results/kl_summary.csv`, KL in mnats, sink4-auto: mean over the 8 parametric cases
at n = 1e4 = 1.81; mean over the 3 mixtures at n = 1e4 = 10.8.

`cpp/` on the boat (laptop, i5-12600K, shared with another racer):

* parity: `pytest research/sink4_cpp/tests` 75 passed. A rerun after the last optimisation
  also gave 75 passed. Robustness: 7 passed.
* `bench_kl.py 8`: max |group mean difference| vs the prototype's `kl_summary.csv` = 0.0000
  mnats.
* `bench_speed.py`: fit 6–8 ms (n = 1e3–1e5, threads = 1), fit_auto 0.06–0.5 s. pdf on 1e5
  points: 1.2 ms. hinv: 2.6 ms. The prototype measured in the same run was 2.6–4.9 s per fit;
  that machine was heavily loaded.

`cpp_alt/daa405e9` on the boat: parity 15 passed, KL difference 0.0000 mnats, fit 27 ms after
its Schur rewrite.

## Verification after recovery

These runs were made on Aalto workstation `malbolge` (i5-12600K, 16 threads, Python 3.12,
numpy 2 with scipy-openblas) on 2026-12-23. Logs and the regenerated CSVs are in
`results/rerun_2026-12-23_aalto/`. They are *regenerated*, not recovered.

| check | result |
|---|---|
| `pytest research/sink4/fp4/tests` | 21 passed |
| prototype `bench kl` vs recovered `results/kl_summary.csv` | all 132 rows (11 cases × 2 n × 6 methods) agree, max \|Δ\| 6.8e-9 mnats; sink4-auto n=1e4: 1.810 (8 parametric), 10.800 (3 mixtures), as recorded |
| build `cpp/` (scikit-build-core, pybind11 3) | OK |
| `pytest research/sink4/cpp/tests` (parity + robustness) | 82 passed (75 + 7, as on the boat) |
| `cpp/bench_kl.py` vs recorded prototype summary | max \|group mean difference\| 0.0000 mnats |
| build + `pytest cpp_alt/daa405e9/tests` | builds; 15 passed. Its last edit was never compiled on the boat, and it is correct. |
| `cpp_alt/daa405e9/bench_kl.py` | 0.0000 mnats |
| `variants/nonfinite/*/tests` | 5, 5 and 29 passed |

Speed, single-threaded BLAS (`cpp/bench_speed.py`, gaussian case):

* sink4_cpp: fit 4.2 / 4.8 / 6.3 ms at n = 1e3 / 1e4 / 1e5, and fit_auto 42–48 ms (17–20 ms
  with 16 threads). On 1e5 points: pdf 0.44 ms, logpdf 1.1 ms, h 0.52 ms, hinv 2.3 ms.
* numpy prototype, same run: fit 24–32 ms, fit_auto 0.23–0.28 s. `bench eval` gives fit 29–60 ms
  and fit_auto 0.26–0.42 s.

**Mismatch with the recorded prototype speed.** The recorded figures were fit 0.28–0.5 s and
fit_auto 2.1–4 s. The recovered first 40 lines of `eval_speed.csv` also show
0.277 s for mixture-II n = 1e3, against 0.029 s here. The prototype runs about 10× faster here
with `OMP_NUM_THREADS=1`. With OpenBLAS's default 16 threads, the same fit takes 2.3 s and
fit_auto 22 s on this host, because these matrices are tiny and other jobs were loading the
machine. So prototype wall-times depend strongly on BLAS threading and load. The KL numbers
reproduce exactly, so the algorithm is unchanged. Run the prototype with single-threaded BLAS.

## sink4 on the odd-shapes benchmark

`benchmarks/odd_shapes.py --methods sink4,sink4-auto` runs the C++ module, which passed
parity. It covers six Gaussian-mixture copulas, n = 500 … 1e5 and 5 seeds, and scores each
fit on 1e5 held-out points against the exact log-density. Results are in
`benchmarks/results/odd_shapes_sink4.jsonl`. The full table is in
`benchmarks/results/odd_shapes_sink4_report.txt`. Below is KL(true‖fit) in mnats, averaged over
the 6 shapes:

| n | atomvine | atomvine-mle | tll-constant | tll-quadratic | par-itau | sink4 | sink4-auto |
|---|---|---|---|---|---|---|---|
| 500 | 147.5 | – | 101.7 | 107.1 | 246.0 | 100.6 | **66.4** |
| 2 000 | 96.3 | – | 62.0 | 62.2 | 242.9 | 63.0 | **32.1** |
| 10 000 | 63.1 | 43.0 | 35.0 | 37.2 | 242.8 | 44.1 | **16.0** |
| 100 000 | 42.2 | 29.9 | 18.1 | 22.7 | 242.9 | 28.1 | **10.1** |

sink4-auto is best or tied on every shape at n = 500 and 2 000. At n = 1e4 and 1e5 it is best
on 5 of 6 shapes. The exceptions are x-shape at 1e4 and three-cluster at 1e5, where
tll-quadratic wins. Median fit times at n = 1e5: sink4 9.7 ms, sink4-auto 64 ms, atomvine
17 ms, TLL 1.5 s. The sink4 times are from the Aalto host. The other methods' times come from
the existing 16-core-host results, so cross-host time comparisons are indicative only.
fit_auto chose (lam, q) = (0.3, 2) in 65 of 120 fits, (1, 3) in 34, (3, 4) in 20 and (3, 3) in
1. A first run, made while the host was oversubscribed, gave bit-identical KL and penalties.

## How to run

From the repository root, with atomvine installed (`uv pip install -e ".[bench]"`) plus
`pytest scipy pybind11 scikit-build-core`:

```sh
python -m pytest research/sink4/fp4/tests -q              # prototype tests
python -m research.sink4.fp4.bench kl                     # KL benchmark -> fp4/results/
uv pip install --no-build-isolation -e research/sink4/cpp # build sink4_cpp (needs AVX2)
python -m pytest research/sink4/cpp/tests -q              # parity with the prototype
python research/sink4/cpp/bench_kl.py 8                   # KL vs results/kl_summary.csv
```

To rerun the recovery:
`python research/sink4/recover/recover.py ~/.local/share/aboat/archive/b19a173da /tmp/rec --export research/sink4`.
