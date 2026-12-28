# Benchmarks

Everything the white paper reports comes from the scripts in this folder.

| Script | What it does |
| --- | --- |
| `dgp.py` | Data-generating processes with known copula densities: Gaussian AR(1), a random parametric R-vine, and a non-simplified Gaussian mixture. Each DGP exposes its natural R-vine matrix when one exists. |
| `run.py` | The original benchmark suite against pyvinecopulib: pair copulas, vines, thread scaling, AVX2 against portable kernels, and large dimensions. Writes one JSON line per fit and resumes from where it stopped; `--methods` selects a subset of `atomvine,pv-tll,pv-parametric` and `--label` records a baseline label (plus start load average) in `.machine.json`. |
| `tune_penalty.py` | The grid search that chose the default small-sample penalty, on copulas and seeds that the benchmark suite does not use. |
| `report.py` | Turns `run.py` JSON lines into the paper's figures (`paper/figures/`) and LaTeX tables and macros (`paper/generated/`). |
| `odd_shapes.py` | Bivariate accuracy (KL from the true copula) on Gaussian-mixture copulas with unusual shapes, for ATOMS8, sink4, TLL (constant, linear, quadratic and grid-size variants) and parametric families. Includes the six original shapes and Mixture I--III of arXiv:1603.04229. |
| `structure_search.py` | Random-search structure learning (`select_structure` with the DA-MCS confidence set) against Dissmann on synthetic copulas across `(d, n, M, threads)`: wall time, held-out log-likelihood, MCS size and Dissmann-in-MCS rate. |
| `suite_v2.py` | Fair benchmark suite v2 (issue #16): pair-level odd shapes, pair-level evaluation paths, fixed/random/Dissmann vine fits with the same pair-criterion, and vine-level evaluation paths. |
| `vine_odd_shapes.py` | Vine-level comparison on true odd-shaped edges with the structure fixed for every method (8-d D-vine; ATOMS8, sink4, mixed-AIC, TLL and parametric itau). |
| `vine_standard.py` | Standard-suite comparison (Gaussian AR(1), Gaussian mixture, random parametric R-vine) with full structure selection: ATOMS8-only, mixed AIC/BIC, TLL and parametric (itau). |
| `vine_mixed_threads.py` | Thread scaling of mixed-family selection, fixed-structure fitting and `logpdf`. |
| `gpu_backend.py` | Batched CUDA/CPU-torch R-vine selection against the C++ selector (parity + timings), and differentiable `atomvine.torch` pair/vine operations on CPU and CUDA. |
| `sampling.py` | CPU sampling timings (`simulate`, `inverse_rosenblatt`, `rosenblatt`, `Bicop.simulate`, h-table build; `--threads` for scaling), accuracy against pyvinecopulib and the Python reference, round trips, thread determinism and AVX2/portable-kernel agreement; writes JSON lines and renders markdown. |
| `tll_variants.py` | Fit/evaluate every pyvinecopulib TLL variant (constant/linear/quadratic; grid 15/30/60), recording timing, KL, `npars` and finiteness checks; used to verify and time a patched pyvinecopulib build. |
| `pr816_report.py` | Summarizes the on-machine paper rerun against vinecopulib PR #816 (and stock 1.0.1 controls) from the result files under `results/`, writing `results/paper_pr816_report.txt`. |
| `sampling_gpu.py` | Batched CUDA/Triton `VineSampler` timings and accuracy against the CPU core for d ∈ {2, 5, 10, 20}, n up to 1e6, float64 and float32, device vs host paths, setup, and a 16-model same-structure batch; writes JSON lines and renders markdown. |
| `hfunc_accuracy.py`, `hfunc_vine_impact.py`, `sink4_rank_step.py` | Supporting studies for the h-function tables and the sink4 rank step. |

```bash
pip install ".[bench]"

# CI-friendly check of all four suites
python benchmarks/suite_v2.py --suite all --quick --threads 4 \
    --out benchmarks/out/v2_quick.jsonl

# Representative run on this machine (16 worker processes, one thread per fit)
python benchmarks/suite_v2.py --suite all \
    --out benchmarks/results/suite_v2.jsonl \
    --report-out benchmarks/results/suite_v2_report.txt \
    --threads 16 --overwrite \
    --shape-n 500,2000,10000,100000 --shape-seeds 3 --shape-n-test 100000 \
    --d 5 --n 2000,10000 --reps 3 \
    --eval-d 8 --eval-train-n 10000 --eval-n 10000 --eval-reps 5 --eval-threads 1

# Render a report from existing results
python benchmarks/suite_v2.py --report benchmarks/results/suite_v2.jsonl
```

Rerunning the paper suite against a patched-pyvinecopulib build (here vinecopulib PR #816;
see `results/paper_pr816_comparison.md` for build commands, exact PR head SHA and results):

```bash
# in the venv with the matching patched pyvinecopulib and atomvine installed
python benchmarks/tll_variants.py --out benchmarks/results/tll_variants_pr816.jsonl \
    --label pr816-61ac552
python benchmarks/run.py --suite all --methods atomvine,pv-tll --threads 10 \
    --out benchmarks/results/paper_pr816.jsonl --label pr816-61ac552
python benchmarks/pr816_report.py
# stock on-machine control (official pyvinecopulib 1.0.1 wheel)
python benchmarks/run.py --suite pair --methods pv-tll --threads 10 \
    --out benchmarks/results/paper_stock101_pair_tll.jsonl --label stock-1.0.1-wheel
python benchmarks/run.py --suite vine --quick --methods pv-tll --threads 10 \
    --out benchmarks/results/paper_stock101_vine_quick.jsonl --label stock-1.0.1-wheel-quick
python benchmarks/run.py --suite dims --methods pv-tll --threads 10 \
    --out benchmarks/results/paper_stock101_dims_tll.jsonl --label stock-1.0.1-wheel-dims
```

`--methods` is optional; without it `run.py` keeps its original behavior and runs all three
methods (pair, vine, dims) and the atomvine-only thread/kernel suites.  `tll_variants.py`
accepts `--ns`, `--variants` and `--label` to compare stock and patched builds under the same
keys.  The secondary suite reruns with the PR #816 build use the same grids as the committed
files and write `*_pr816` outputs:

```bash
python benchmarks/odd_shapes.py --shape-set all \
    --methods atomvine,atomvine-mle,tll-constant,tll-linear,tll-quadratic,tll-constant-g15,tll-quadratic-g15,tll-constant-g60,tll-quadratic-g60,par-itau,sink4,sink4-auto \
    --out benchmarks/results/odd_shapes_pr816.jsonl
python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes_pr816.jsonl \
    > benchmarks/results/odd_shapes_pr816_report.txt
python benchmarks/vine_odd_shapes.py --workers 4 --out benchmarks/results/vine_odd_shapes_pr816.jsonl
python benchmarks/vine_odd_shapes.py --report benchmarks/results/vine_odd_shapes_pr816.jsonl \
    > benchmarks/results/vine_odd_shapes_pr816_report.txt
python benchmarks/vine_standard.py --workers 6 --out benchmarks/results/vine_standard_pr816.jsonl
python benchmarks/vine_standard.py --report benchmarks/results/vine_standard_pr816.jsonl \
    > benchmarks/results/vine_standard_pr816_report.txt
python benchmarks/suite_v2.py --suite all --out benchmarks/results/suite_v2_pr816.jsonl \
    --report-out benchmarks/results/suite_v2_pr816_report.txt --threads 16 --overwrite \
    --shape-n 500,2000,10000,100000 --shape-seeds 3 --shape-n-test 100000 \
    --d 5 --n 2000,10000 --reps 3 \
    --eval-d 8 --eval-train-n 10000 --eval-n 10000 --eval-reps 5 --eval-threads 1
```

The stock controls for the PR #816 paper rerun are
`paper_stock101_pair_tll.jsonl`, `paper_stock101_vine_quick.jsonl`,
`paper_stock101_dims_tll.jsonl` and `tll_variants_{stock,pr816,base_433c4b1}.jsonl`; see
`results/README.md` and `results/paper_pr816_comparison.md`.

The four suites are:

- `shapes`: pair-level KL(true || fit) and fit time on the six Gaussian-mixture shapes plus the
  three mixtures of arXiv:1603.04229, for `atoms8`, `tll-constant`, `tll-quadratic`,
  `tll-quadratic-g15`, `tll-quadratic-g60` and parametric one-/two-parameter families fitted with
  `parametric_method="itau"`.
- `pair-eval`: pair-level evaluation timings for `pdf`, `cdf`, `hfunc1`, `hfunc2`, `hinv1`,
  `hinv2` on fitted copulas, recorded as median/min/mean/std over `--eval-reps`.
- `vine-fixed`: vine fits on (a) the DGP's fixed matrix, (b) a random R-vine matrix, and
  (c) each library's Dissmann structure selection. All methods share the pseudo-observations and
  pair-copula criterion (`--criterion`, default AIC). Fixed and random structures use one matrix
  for every method; Dissmann rows record each library's tree criterion (atomvine log-likelihood
  MST vs pyvinecopulib `--pv-tree-criterion`, default `tau`), so both are reported. Configurable
  with `--dgps`, `--d`, `--n`, `--reps`, `--n-test` and `--structures`.
- `vine-eval`: vine-level evaluation timings for `pdf`, `rosenblatt`, `inverse_rosenblatt` and
  `simulate` on a model fitted on a fixed structure.

Defaults use one thread per fit; `shapes` and `vine-fixed` parallelise independent jobs across
`--threads` worker processes. Evaluation timings are sequential with `--eval-threads` (default
1) so atomvine and pyvinecopulib are compared under the same thread count. Timings on a shared
machine can be noisy; record the machine and note contention when interpreting small differences.
The odd-shapes and vine suites support `--methods` overrides (for example `sink4,sink4-auto` or
`mixed` in vines). TLL grid-60 is not in the default vine method list because it is very
expensive inside a vine; pass it explicitly if needed.

The original scripts remain runnable and backward compatible:

```bash
python benchmarks/tune_penalty.py --out benchmarks/out/tune.jsonl
python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10
python benchmarks/report.py benchmarks/out/results.jsonl --paper paper
python benchmarks/odd_shapes.py --out benchmarks/results/odd_shapes.jsonl
python benchmarks/odd_shapes.py --shape-set paper --methods atoms8,tll-quadratic,tll-quadratic-g15,par-itau \
    --out benchmarks/results/odd_shapes_paper.jsonl
python benchmarks/odd_shapes.py --methods sink4,sink4-auto \
    --out benchmarks/results/odd_shapes_sink4.jsonl
python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes.jsonl \
    benchmarks/results/odd_shapes_sink4.jsonl
python benchmarks/structure_search.py --threads 4 \
    --out benchmarks/results/structure_search.jsonl
python benchmarks/structure_search.py --report benchmarks/results/structure_search.jsonl
python benchmarks/structure_search.py --threads 4 --seeds 1 \
    --out benchmarks/results/structure_search_opt.jsonl
python benchmarks/structure_search.py --report benchmarks/results/structure_search_opt.jsonl
python benchmarks/vine_standard.py --out benchmarks/results/vine_standard_mixed.jsonl --workers 6
python benchmarks/vine_standard.py --report benchmarks/results/vine_standard_mixed.jsonl
python benchmarks/vine_mixed_threads.py --out benchmarks/results/vine_mixed_threads.jsonl
python benchmarks/vine_mixed_threads.py --report benchmarks/results/vine_mixed_threads.jsonl
python benchmarks/gpu_backend.py --out benchmarks/results/gpu_backend.jsonl
python benchmarks/gpu_backend.py --report benchmarks/results/gpu_backend.jsonl
python benchmarks/sampling.py run --label new --out benchmarks/results/sampling.jsonl
python benchmarks/sampling.py report benchmarks/results/sampling.jsonl > benchmarks/results/sampling.md
python benchmarks/sampling_gpu.py run --out benchmarks/results/sampling_gpu.jsonl --threads 4 --budget 20
python benchmarks/sampling_gpu.py report benchmarks/results/sampling_gpu.jsonl > benchmarks/results/sampling_gpu.md
```

`odd_shapes.py --shape-set` selects `core` (the original six Gaussian mixtures), `paper`
(Mixture I--III from arXiv:1603.04229) or `all` (default). Its `--methods` accepts
`tll-constant`, `tll-linear`, `tll-quadratic`, `tll-constant-g15`, `tll-quadratic-g15`,
`tll-constant-g60`, `tll-quadratic-g60`, `par-itau`, `atoms8`/`atomvine`, `atomvine-mle`,
`sink4` and `sink4-auto`.

`run.py --quick` and `suite_v2.py --quick` run small grids in seconds to a minute to check the
harness.

The results behind the paper and suite v2, with a description of the machine, are kept in
[`results/`](results/).

Density values that pyvinecopulib returns as NaN (seen for some BB7 fits) are dropped from the
held-out average and counted in the `nonfinite` column, so they can be reported rather than
silently poisoning the mean.

Still open for issue #16: the optimised-kernel TLL PR (vinecopulib #816) is not in this
repository; its external rerun is stored under `results/paper_pr816*` and `tll_variants_*`.
Paper tables/figures and the limitations/related-work revision still need to be regenerated
from suite v2 (see `results/README.md`).
