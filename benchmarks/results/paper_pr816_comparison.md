# Paper benchmark rerun against vinecopulib PR #816

This note records the rerun of the paper's benchmark claims against
[`vinecopulib/vinecopulib#816`](https://github.com/vinecopulib/vinecopulib/pull/816)
("perf(bicop): make tll fits several times faster" by tvatter).  The raw rows are in
`paper_pr816.jsonl` (PR build, atomvine + `pv-tll`), the vector and machine metadata
is in `paper_pr816.machine.json`, and the derived tables are in
`paper_pr816_report.txt` (rebuild with `python benchmarks/pr816_report.py`).

## Provenance

- **PR head:** `61ac552d0a9495c9b37cd55392970b88b324a53d` (`docs(tll): changes to quadratic
  fits and to the helpers of tools_stats`); **PR base:** `433c4b1ec8bcdb036d9e270299bea2820d60282c`.
- **pyvinecopulib wrapper:** version **1.0.1**, tag `f7537c23cc97a8389221f6478159324f0d64ebb8`,
  with `lib/vinecopulib` replaced by the PR head (or by the stock `4cec4ec` release tag).
  The PR base is four commits after vinecopulib 1.0.1 (`#809`, `#814`, `#815` and the version
  bump), so the PR build also carries those non-TLL changes.
- **Stock baseline on this machine:** upstream `pyvinecopulib==1.0.1` wheel from PyPI in a
  separate venv (`venv-wheel`), plus a source rebuild of the same tag for controls.  The source
  builds use `CIBUILDWHEEL=1` so they get the same `-march=x86-64-v3` release flags as the
  distributed wheel (plain source builds are substantially slower).
- **Provenance metadata:** `pr816_environment.json` records the external paths, build flags,
  machine and exact benchmark commands.
- **External work:** all clones, builds and venvs live under
  `/tmp/boats/b3ec6633e/external/pr816/`; the atomvine worktree is
  `/tmp/boats/b3ec6633e/worktrees/bench-816` on branch `v03/bench-816`.

### Build commands

```bash
# External clone/fetch (no changes to the atomvine tree)
mkdir -p /tmp/boats/b3ec6633e/external/pr816 && cd /tmp/boats/b3ec6633e/external/pr816
git clone --branch v1.0.1 https://github.com/vinecopulib/pyvinecopulib.git pv-pr816
cd pv-pr816 && git submodule update --init --recursive --depth 1 lib/vinecopulib lib/kde1d lib/wdm
cd lib/vinecopulib
git fetch --depth 50 origin pull/816/head:pr816 && git checkout pr816
cd ../..
uv venv --python /usr/bin/python3.12 ../venv-pr816
uv pip install --python ../venv-pr816/bin/python \
  "scikit-build-core>=0.5" "nanobind>=2.7" "libclang>=18,<19" "numpy>=2.0" \
  matplotlib networkx array_api_compat ninja scipy pytest SciencePlots pydot
CIBUILDWHEEL=1 EIGEN3_INCLUDE_DIR=/usr/include/eigen3 \
  Boost_INCLUDE_DIRS=/usr/include CMAKE_BUILD_PARALLEL_LEVEL=8 \
  uv pip install --python ../venv-pr816/bin/python --reinstall -e . --no-build-isolation

# The control build at the PR base (433c4b1) uses the same recipe in pv-base/venv-base.
# Stock source control: pv-stock at vinecopulib 4cec4ec/venv-stock.
# Stock wheel control: uv venv venv-wheel && uv pip install -p venv-wheel/bin/python \
#   pyvinecopulib==1.0.1 atomvine scipy matplotlib SciencePlots

# atomvine from the worktree (installed into all benchmark venvs)
cd /tmp/boats/b3ec6633e/worktrees/bench-816
uv build --wheel --no-build-isolation --python /tmp/boats/b3ec6633e/external/pr816/venv-stock/bin/python \
  --out-dir /tmp/boats/b3ec6633e/tmp/wheels .
uv pip install --python /tmp/boats/b3ec6633e/external/pr816/venv-pr816/bin/python \
  /tmp/boats/b3ec6633e/tmp/wheels/atomvine-0.1.0-cp312-cp312-linux_x86_64.whl
```

Machine: Intel Core i5-12600K, 16 logical CPUs, 31 GiB RAM, Linux, Python 3.12.3, AVX2.
The host was shared during the runs (load average about 6–20; start values are recorded in
each `.machine.json`).  Absolute wall times are therefore inflated/noisy; same-machine
stock-vs-PR ratios and seed-matched old-vs-new ratios are the reliable comparisons.

## TLL variants: functionality and speed-up

`benchmarks/tll_variants.py` checks all seven TLL variants (`constant`/`linear`/`quadratic`
with grid 30, plus 15/60 grids for constant/quadratic) on Gaussian and Clayton pairs at
n ∈ {500, 2000, 10⁴, 10⁵}: fit, `pdf`, `cdf`, `hfunc1`, `hfunc2`, `kl`, `npars`.
Both builds return identical fits: **max |KL difference| = 8.5e-16**, all pdf/cdf/h-functions
finite, and all `npars` agree to floating-point round-off.  Median fit time drops from
2.8 ms → 0.42 ms (n=500), 11.3 ms → 0.97 ms (n=2000), 67 ms → 3.4 ms (n=10⁴), and
1.59 s → 35 ms (n=10⁵): **6.7×, 11.6×, 19.9×, 44.9×** respectively.  At n=10⁵ per variant
the same-machine speed-ups are 24–123× (`tll-constant-g60` 123×, `tll-constant` 56×,
`tll-quadratic` 24×).

## Paper claims: pair copulas

Latency medians in milliseconds over the paper's 8 copulas × 10 seeds (paper grid):

| n | old paper `tll` | on-machine stock 1.0.1 `tll` | PR816 `tll` | atomvine new | stock/PR | old paper/PR |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.97 | 2.73 | 0.41 | 3.86 | 6.6× | 4.8× |
| 2000 | 7.75 | 10.76 | 0.79 | 3.43 | 13.6× | 9.8× |
| 10⁴ | 53.25 | 69.28 | 2.69 | 5.12 | 25.8× | 19.8× |
| 10⁵ | 1287.66 | 1866.97 | 29.72 | 18.01 | 62.8× | 43.3× |

Accuracy is unchanged: pv-tll pair KL agrees with the committed paper rows to
1.1e-13 over all 320 pair rows.

**What changes in the paper's claims.**  The old claim that `tll` is ~1.3 s at n=10⁵ while
atomvine is 16 ms is superseded: with PR #816 `tll` is 30 ms, so atomvine is only ~1.7×
faster at n=10⁵, and `tll` is faster than atomvine at n=500–10⁴ (0.4–2.7 ms vs 3.4–5.1 ms).
The parametric timings were not rerun in full (they dominate the 19-minute pair suite on
the old host and are unchanged by PR #816); the committed paper values remain the
parametric reference.  `PairTimepvtll*` macros drop by 4.8× (n=500) to 43× (n=10⁵) versus
the committed paper (6.6× to 63× on-machine vs stock 1.0.1).

## Paper claims: vines

Full `run.py --suite vine --methods atomvine,pv-tll --threads 10` on the PR build; the
parametric reference rows (`old P`) are the committed paper values (not rerun).  Median
fit time in seconds across the three DGPs/replications:

| d | n | old A | new A | old T | PR816 T | old P | old T/A | new T/A |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 10³ | 0.028 | 0.036 | 0.028 | 0.009 | 0.34 | 1.00 | 0.24 |
| 5 | 10⁴ | 0.034 | 0.049 | 0.221 | 0.044 | 3.79 | 6.57 | 0.89 |
| 5 | 10⁵ | 0.073 | 0.136 | 8.284 | 0.397 | 39.16 | 113.38 | 2.92 |
| 10 | 10³ | 0.134 | 0.146 | 0.090 | 0.024 | 1.77 | 0.68 | 0.16 |
| 10 | 10⁴ | 0.154 | 0.196 | 0.709 | 0.154 | 19.26 | 4.61 | 0.78 |
| 10 | 10⁵ | 0.233 | 0.471 | 25.077 | 1.518 | 196.83 | 107.58 | 3.22 |
| 20 | 10³ | 0.392 | 0.458 | 0.278 | 0.109 | 8.03 | 0.71 | 0.24 |
| 20 | 10⁴ | 0.464 | 0.524 | 2.790 | 0.558 | 89.60 | 6.01 | 1.06 |

Direct on-machine stock-vs-PR control: quick 36-fit vine grid gives median speed-ups
7.1× (d=5, n=10³), 8.9× (d=5, n=10⁴), 8.9× (d=10, n=10³), 10.6× (d=10, n=10⁴); dims
d=25/50 are 9.3×/11.7× and the full pair grid is 6.6×–62.8×.  A full 108-fit stock vine
grid was started but stopped after 5 minutes (~46/108 rows) to keep the run tractable; the
vines above use the full PR grid, the committed paper stock grid, and the same-machine
quick stock control.

**Speedup macros (median(pv method fit)/median(atomvine fit)).**  The old exact values
(`SpeedupMinpvtll`/`SpeedupMaxpvtll`/`SpeedupMedianpvtll`) were 0.60, 135.88 and 4.73
(macros 1, 136, 5).  With PR #816 they become **0.11, 4.96 and 0.77**: `tll` is now
faster than atomvine in the median setting, up to ~9× faster at small n/d=20, while
atomvine remains up to ~5× faster at d=10, n=10⁵ (and at d=20, n=10⁵, where pyvinecopulib
is skipped).  `SpeedupMinpvparametric`/`Max`/`Median` are **unchanged** (8×/1038×/113×):
PR #816 does not target parametric selection, and parametric was not rerun in full.
Held-out vine log-likelihoods for pv-tll are unchanged (max |diff| = 1.1e-10); atomvine's
gap is still smaller than pv-tll in all 24 settings where both ran.  Current-branch
atomvine vine log-likelihoods differ slightly from the committed paper rows (max 0.34
nats) because later branch commits postdate `results.jsonl`, not because of PR #816.

## High-dimensional dims, threads and kernels

- d=25: atomvine 0.78 s, PR816 `tll` 0.92 s (old 4.3 s; old atomvine 0.66 s); direct
  stock/PR on-machine speed-up **9.3×**.
- d=50: atomvine 2.68 s, PR816 `tll` 3.50 s (old 18.1 s; old atomvine 2.39 s); direct
  stock/PR on-machine speed-up **11.7×**.  TLL KL gap remains 7.251 nats; atomvine d=100
  remains 10.13 s, KL gap 0.107.  Thus `tll` is now only ~1.2–1.3× slower than atomvine
  at d=25/50 (was ~6–7×), and `Dimspvtll*` macros drop ~4.7–5.2× vs the committed paper
  (9–12× vs stock on this machine).
- Threads/kernels are atomvine-only and unaffected by PR #816.  This run under shared
  contention measured 1.064 s on 1 thread → 0.445 s on 10 (2.4×; old paper 4.2×) and AVX2
  0.570 s vs generic 0.764 s (1.34×; old paper 1.61×); these contention-limited ratios
  should not replace the paper's quiet-machine claims without a dedicated rerun.

### Secondary comparisons: suite v2, odd shapes, mixed/sink4 vines

These are on the PR816 build (same machine, shared host) and complement the paper grid:

- **suite v2.** `suite_v2_pr816.jsonl` / `suite_v2_pr816_report.txt` rerun the committed
  representative suite (648 shapes, 288 pair-eval, 270 vine-fixed, 40 vine-eval rows) with
  the PR build. Pair-odd-shape KL values are unchanged (max |diff| 2.1e-13 for TLL;
  ATOMS8/par-itau identical to round-off). Median TLL fit time at n=10⁵ across all nine
  shapes falls from 24.7 s → 0.20 s (`tll-constant`, 123×), 22.0 s → 0.40 s
  (`tll-quadratic`, 55×), 11.5 s → 0.22 s (`-g15`, 52×), 50.7 s → 0.81 s (`-g60`, 63×;
  old/new include the shared-host load difference). In the new run ATOMS8 is still faster
  than all TLL variants at that largest odd-shape n (0.109 s vs 0.20–0.81 s), while TLL
  variants are faster at smaller n and inside fixed/random/Dissmann vines on this run.
  Pair-level evaluation times are recorded in `suite_v2_pr816_report.txt`.
- **Odd shapes + sink4.** `odd_shapes_pr816.jsonl` / `odd_shapes_pr816_report.txt` cover all
  nine shapes, 5 seeds, n=500–10⁵, all methods. Accuracy is unchanged (max KL diff
  8.8e-14 for TLL, 0 for ATOMS8, 3.3e-16 for par-itau, ~3e-12 for sink4). Median fit time
  at n=10⁵: sink4 16.5 ms, ATOMS8 17.7 ms, `tll-constant` 26.1 ms, `tll-quadratic`
  54.2 ms, `tll-quadratic-g60` 129 ms, sink4-auto 83.9 ms, par-itau 1.09 s. Thus optimized
  TLL constant is now comparable to sink4/ATOMS8 (sink4 fixed still ~1.6× faster than TLL
  constant, while sink4-auto is ~3× slower than TLL constant); with stock 1.0.1 TLL was
  ~50× slower than this (old median 1.50 s).
- **Vine-level odd shapes + mixed/sink4.** `vine_odd_shapes_pr816.jsonl` /
  `vine_odd_shapes_pr816_report.txt` (8-d D-vine, one thread): TLL/par/sink4/mixed KL
  values are unchanged (max diff ≤1e-10); ATOMS8 differs slightly (up to 0.01 nat) because
  the current branch has later atomvine changes. TLL fit time drops from old 101.5 s to
  2.09 s at n=10⁵, now faster than sink4 (2.55 s) and mixed-AIC (2.44 s) and far faster
  than old stock TLL, while sink4/mixed keep the lower KL gaps (169 vs 352 mnats at n=10⁵).
  At n=2000/10⁴ TLL takes 0.05/0.25 s versus sink4 1.7/2.8 s and mixed 1.7/4.1 s.
- **Standard-suite mixed-family vines.** `vine_standard_pr816.jsonl` /
  `vine_standard_pr816_report.txt` rerun all 150 rows (full Dissmann, one thread, 6
  workers); accuracy is unchanged (max KL diff ≤4e-9). Optimized TLL at d=5, n=10⁵ takes
  1.4–2.1 s vs old stock 140 s (d=5, Gaussian AR(1): 142 s → 1.55 s), while mixed-AIC
  takes 2.5–5.0 s and par-itau 22–35 s. The old README claim that mixed is much faster
  than TLL at n=10⁵ no longer holds: mixed remains much faster than parametric at large n
  and improves accuracy on mixture/R-vine data, but optimized TLL is now faster than mixed
  on these fits too. ATOMS8-only is fastest at 0.6–1.6 s at d=5, n=10⁵.

## Patch notes for paper macros and prose

- `PairTimepvtllFZZ/TZZZ/OZZZZ/OZZZZZ` (old 2 ms / 8 ms / 53 ms / 1.3 s) → use the PR
  run values ~0.4 ms / 0.8 ms / 2.7 ms / 30 ms (P times unchanged).
- `Vine` `Speedup*` macros: replace pvtll `1/136/5` with `0.11/4.96/0.77` (or reformat
  report.py's `:.0f` to preserve decimals; narrative should say "TLL is faster in median
  settings and up to ~9× faster; atomvine is faster only at large n, up to ~5×" rather
  than "atomvine 5× faster median up to 136×").  Keep `SpeedupMedianpvparametric=113`
  (8–1038) as published; parametric is unaffected.
- `DimspvtllTF/FZ` (4.3 s / 18.1 s) → 0.92 s / 3.50 s; `Dimsatomvine*` and `Dims` d=100
  from the PR run are in `paper_pr816_report.txt`.
- Pair discussion: `PairTimepvtllOZZZZZ` is no longer 1.3 s; TLL beats atomvine at
  n ≤ 10⁴ and loses only ~1.7× at n=10⁵.
- Vine discussion: replace the claim "tll grows in proportion to n reaching 21–28 s at
  d=10, n=10⁵" with the steady-state PR values (~1.5 s at d=10, n=10⁵ under load) and
  update the speedup sentence as above; accuracy statements and KL gaps are unchanged.
- `paper_pr816_macros.txt` lists the exact old -> new values for the affected fit-time,
  dims and speed-up macros.
- Abstract/introduction/conclusion: the sentence "atomvine is \SpeedupMedianpvtll× faster
  than nonparametric tll in median (up to \SpeedupMaxpvtll× at large n)" no longer holds.
  Rewrite as "atomvine is up to ~5× faster than optimized TLL at large n, while optimized
  TLL is faster in median settings (down to ~0.1× atomvine time at small n); against
  parametric selection atomvine remains ~113× faster in the median".  The conclusion's
  "up to two orders faster than its nonparametric fits on large samples" should be
  replaced with the measured ~1.7× (pairs) / ~3–5× (large-n vines) edge for atomvine.
- `scaling_discussion.tex`: replace `tll reaches 7.25 nats there, after DimspvtllFZ` with
  the updated d=50 time (3.5 s on this host; KL gap unchanged) and note TLL is now only
  ~1.2–1.3× slower than atomvine in the dims table.
- `paper/generated/` was not overwritten because the full parametric grid was not
  rerun; `paper_pr816_report.txt` gives the exact old-vs-new values and proposed patch
  points.  Regenerating all of `paper/generated/` from `report.py` would require either
  rerunning parametric on this host or explicitly mixing provenance, and `report.py`'s
  integer speed-up formatting would need to handle ratios < 1 (and sub-ms `fmt_time`).

## Caveats

- Shared-host contention (load average recorded in the JSONL metadata files); use ratios,
  not absolute wall times, and rerun on a quiet host before changing paper numbers
  permanently.
- PR #816's base includes four post-1.0.1 vinecopulib commits (#809, #814, #815 and the
  1.1.0 cycle bump); `pv-base` at 433c4b1 is the control for separating those from the
  TLL commits.
- Full parametric pair/vine runs were skipped for runtime; parametric accuracy/timings
  are the committed paper results, and the PR build's non-TLL changes should be checked
  in a follow-up if parametric claims matter.
- The official PyPI wheel was used as the stock control for `paper_stock101_*`; source
  stocks and the PR were rebuilt with `CIBUILDWHEEL=1` (`-march=x86-64-v3`) to match it.
