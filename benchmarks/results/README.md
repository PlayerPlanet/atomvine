# Results behind the white paper

- `results.jsonl` has one JSON line per fit from `run.py`:
  `python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10`
  on atomvine 0.1.0, at commit `14681de` and later.
- `results.machine.json` describes the machine: an Intel Core Ultra 5 225 (10 cores, AVX2),
  Linux, Python 3.12.3, pyvinecopulib 1.0.1.
- `paper_pr816.jsonl`, `paper_pr816.machine.json`, `paper_pr816_report.txt`,
  `paper_pr816_comparison.md` and `paper_pr816_macros.txt` are the rerun of the paper suite
  against vinecopulib PR #816 (head `61ac552d0a9495c9b37cd55392970b88b324a53d`, pyvinecopulib
  1.0.1 wrapper) on an i5-12600K shared host. `paper_pr816.jsonl` holds the `atomvine` and
  optimized-`pv-tll` rows for pair/vine/dims/threads/kernels; parametric rows were not rerun
  and remain in `results.jsonl`. `paper_stock101_*` are on-machine stock `pyvinecopulib==1.0.1`
  controls (official wheel for full pair, quick vine and dims; full vine when completed), and
  `tll_variants_{stock,pr816,base_433c4b1}.jsonl` check all TLL variants and timings.
  Rebuild the report with `python benchmarks/pr816_report.py`.
- `core_opt_baseline.json`, `core_opt_optimized.json` and `core_opt_report.md` are the
  before/after ATOMS8 core benchmarks (`benchmarks/core_opt.py`): pair fits across four
  copulas and n = 500..10⁵, one-direction h-table build, pair evaluation (logpdf, h-functions,
  inverses, cdf) and Gaussian AR(1) vine selection at d = 5/10/20 and n = 10³/10⁴/10⁵.
  They compare the unmodified v0.3.0 wheel (`eb22f6b`) against the optimized branch on the
  i5-12600K shared host (`taskset -c 0-3`, 4 threads, median over alternating rounds; load
  averages in metadata). See the report for the tables, accuracy checks and remaining
  bottlenecks.
- `gpu_backend.jsonl` and `gpu_backend_report.txt` contain the CUDA/torch benchmark written by
  `python benchmarks/gpu_backend.py --out benchmarks/results/gpu_backend.jsonl` and its report
  (`--report`). They were measured on an RTX 3080 / i5-12600K host with torch 2.14.1+cu130,
  CUDA 13.0 and driver 580.196.11; each row embeds the machine/version metadata and the
  parity differences against the C++ reference.
- `sampling.jsonl` and `sampling.md` are the CPU fast-sampling benchmark (`benchmarks/sampling.py`):
  old atomvine, new atomvine (1 and 16 threads on this run), pyvinecopulib `tll` and
  parametric, and accuracy, round-trip, thread-determinism and AVX2/portable-kernel rows.
  They were measured on an Intel Core i5-12600K (6 P + 4 E, 16 logical CPUs, AVX2), Python
  3.12, pyvinecopulib 1.0.1, on a shared host (job-level timing noise); the white-paper suite
  in `results.jsonl` remains from the Core Ultra 5 225 machine described in
  `results.machine.json`. The GPU `VineSampler` timings are not included because GPU sampling
  is not part of the CPU branch.
- `sampling_gpu.jsonl` and `sampling_gpu.md` are the CUDA/Triton `VineSampler` benchmark
  (`benchmarks/sampling_gpu.py`): CPU 4-thread vs GPU fp64/fp32 for d ∈ {2, 5, 10, 20},
  n ∈ {1e4, 1e5, 1e6}, device and host paths, accuracy (50 000 rows), fresh-model setup and
  a 16-model same-structure batch at d = 10, n = 1e5. Measured on an RTX 3080 10 GB / i5-12600K
  host (16 logical CPUs) with torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0, driver 580.196.11,
  Python 3.12.3 and AVX2 kernels. The host was shared with other CPU work (load average ~10)
  during the run, so CPU timings are noisy/inflated; GPU device times are unaffected. Rebuild
  the report with `python benchmarks/sampling_gpu.py report benchmarks/results/sampling_gpu.jsonl`.
- `odd_shapes.jsonl` and `odd_shapes_sink4.jsonl` have one JSON line per fit for the odd-shapes
  benchmark (`benchmarks/odd_shapes.py`): the ATOMS8, TLL and parametric rows were run on a
  16-core host, the sink4 rows on an i5-12600K. `odd_shapes_sink4_report.txt` is the combined
  table, built with
  `python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes.jsonl benchmarks/results/odd_shapes_sink4.jsonl`.
- `structure_search.jsonl` has one JSON line per random-search setting and its Dissmann
  baseline, written by
  `python benchmarks/structure_search.py --threads 4 --seeds 1 --out benchmarks/results/structure_search.jsonl`
  on atomvine 0.1.0 (v0.3 branch, commit `257ed89`) with an Intel Core i5-12600K (16 logical
  CPUs, AVX2), Linux, Python 3.12.3. `structure_search_report.txt` is the summary table, built
  with
  `python benchmarks/structure_search.py --report benchmarks/results/structure_search.jsonl`.
  The host was shared with concurrent builds and tests while this grid ran, so wall-clock
  times are noisy; `threads=4` is fixed throughout the committed grid.
- `structure_search_baseline.jsonl` / `_baseline_report.txt` and
  `structure_search_opt.jsonl` / `_opt_report.txt` are an interleaved before/after rerun of
  the same command on v0.3.0 `eb22f6b` and the structure-search optimization branch
  (`--threads 4 --seeds 1`, baseline and optimized rows alternating back-to-back per
  configuration on the shared i5-12600K). `structure_search_optimization.md` records the
  comparison, parity and implementation notes.
- `suite_v2.jsonl`, `suite_v2.machine.json` and `suite_v2_report.txt` are the benchmark suite v2
  results (`benchmarks/suite_v2.py`, issue #16), run on the same i5-12600K (16 logical CPUs,
  avx2, atomvine 0.1.0, pyvinecopulib 1.0.1, Python 3.12.3) with:
  ```bash
  python benchmarks/suite_v2.py --suite all \
      --out benchmarks/results/suite_v2.jsonl \
      --report-out benchmarks/results/suite_v2_report.txt \
      --threads 16 --overwrite \
      --shape-n 500,2000,10000,100000 --shape-seeds 3 --shape-n-test 100000 \
      --d 5 --n 2000,10000 --reps 3 \
      --eval-d 8 --eval-train-n 10000 --eval-n 10000 --eval-reps 5 --eval-threads 1
  ```
  The run used 16 worker processes (one thread per fit) for `shapes` and `vine-fixed`, and
  single-thread sequential timings (`--eval-threads 1`) for the evaluation paths. Other
  processes were sharing the host during the run, so absolute timings are inflated and noisy;
  use them for ratios with care. The JSONL holds one meta row plus rows for `shapes` (648),
  `pair-eval` (288), `vine-fixed` (270) and `vine-eval` (40). `suite_v2.py --report` rebuilds the
  report from the JSONL alone. `suite_v2_pr816.jsonl` / `suite_v2_pr816_report.txt` repeat the
  same command with the PR #816 pyvinecopulib build (same grid; 1247 data rows + meta).
- `vine_odd_shapes.jsonl` and `vine_odd_shapes_report.txt` are the 8-d odd-shape D-vine
  comparison (`benchmarks/vine_odd_shapes.py`), and `sink4_rank_step.jsonl` with its report are
  the re-rank/rank-step measurements.
- `vine_standard_mixed.jsonl` and `vine_standard_mixed_report.txt` are the standard-suite
  mixed-family comparison (`benchmarks/vine_standard.py`, full Dissmann selection, 3 standard
  DGPs, d = 5 and 10, n = 1000/10 000 and n = 100 000 at d = 5, mixed AIC/BIC vs ATOMS8-only,
  TLL and parametric-itau). Run on the same i5-12600K (Linux, AVX2, 6 one-thread workers,
  shared machine; 150 data rows + metadata).
- `opt_sink4_current.jsonl`, `opt_sink4_baseline.jsonl` and `opt_sink4_report.txt` are the
  before/after measurements for the v0.3 sink4 performance pass (`benchmarks/sink4_perf.py`,
  i5-12600K, AVX2, one thread per fit, start load average 4.3 for both runs): sink4 fixed and
  automatic pair fits, point evaluation, mixed-family selection at d = 5/8/10 and thread
  scaling at d = 8. `opt_sink4_accuracy_{baseline,current}.jsonl` and
  `opt_sink4_accuracy_report.txt` are the quick `vine_standard.py` ATOMS8/mixed-AIC/sink4 rows
  from the same two builds; KL and chosen families agree to round-off.
- `vine_mixed_threads.jsonl` and `vine_mixed_threads_report.txt` are the mixed-family thread
  scaling measurements (`benchmarks/vine_mixed_threads.py`: selection and fixed-structure fits
  at d = 8, n = 5000, and mixed `logpdf` at n = 100 000, median of 3 replicates, 1–16 threads).
  The host was shared with other jobs during this run (load average about 8–12), so the
  16-thread speedups are a lower bound; timings are recorded as measured.

Rebuild every old paper table, figure and number from `run.py` with:

```bash
python benchmarks/report.py benchmarks/results/results.jsonl --paper paper
```

The `run.py` suites:

| Suite | Rows | What it covers |
| --- | --- | --- |
| `pair` | 960 | 8 copulas × n ∈ {500, 2000, 10⁴, 10⁵} × 10 replications × 3 methods |
| `vine` | 333 | 3 models × d ∈ {5, 10, 20} × n ∈ {10³, 10⁴, 10⁵}; 5 replications, 3 at n = 10⁵; pyvinecopulib skipped at d = 20, n = 10⁵ |
| `threads` | 15 | d = 10, n = 10⁵, Gaussian AR(1); 1, 2, 4, 8 and 10 threads × 3 replications |
| `kernels` | 6 | the same fit with AVX2 and with portable kernels × 3 replications |
| `dims` | 5 | Gaussian AR(1), n = 10⁴, d ∈ {25, 50, 100}; pyvinecopulib `tll` up to d = 50 |
| `structure_search` | 14 | 2 DGPs × 7 `(d, n, M)` settings, 1 seed, 4 threads: random search vs Dissmann hold-out NLL, MCS size, Dissmann-in-MCS |

The mixed-family benchmarks live in separate files: `vine_standard_mixed.jsonl` has 150 fit
rows (3 DGPs × d ∈ {5, 10} × n/seed grid × 5 methods) and `vine_mixed_threads.jsonl` has 75
timing rows plus metadata.

`test_ll` and `truth_ll` are mean log-densities on 20 000 held-out draws (50 000 for pair
copulas, where the column is `kl`). Their difference is the KL gap the paper reports.
`nonfinite` counts held-out points where a method returned a NaN density; those points are
left out of its mean.

## Suite v2 notes and remaining paper updates

- Fixed structures remove the tree-selection criterion from the comparison; random matrices show
  behaviour on an arbitrary structure; Dissmann rows report both tree criteria (atomvine
  log-likelihood MST, pyvinecopulib `tree_criterion`, default tau). The pair-family criterion is
  AIC for every method in this results file.
- The suite includes `tll` constant, quadratic, and grid sizes 15/60, plus one-/two-parameter
  parametric families fitted with `itau`. `suite_v2.jsonl` is the original stock-pyvinecopulib
  run; `suite_v2_pr816.jsonl` is the same grid/settings rerun against vinecopulib PR #816
  (TLL fit speed-ups up to ~123x on odd shapes with identical KL; see its report).
- Unusual shapes now include Mixture I--III from arXiv:1603.04229 next to the six original
  Gaussian mixtures.
- Still to do for issue #16: the paper's experiments, tables/figures (`paper/generated/`),
  limitations (ATOMS8 floor, sink4) and related-work section need a revision built on suite v2,
  and the root README's benchmark summary still points at the older `odd_shapes`/`run.py` numbers.
