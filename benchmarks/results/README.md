# Results behind the white paper

- `results.jsonl` has one JSON line per fit. It was written by
  `python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10`
  on atomvine 0.1.0, at commit `14681de` and later.
- `results.machine.json` describes the machine: an Intel Core Ultra 5 225 (10 cores, AVX2),
  Linux, Python 3.12.3, pyvinecopulib 1.0.1.
- `odd_shapes.jsonl` and `odd_shapes_sink4.jsonl` have one JSON line per fit for the odd-shapes
  benchmark (`benchmarks/odd_shapes.py`): the ATOMS8, TLL and parametric rows were run on a
  16-core host, the sink4 rows on an i5-12600K. `odd_shapes_sink4_report.txt` is the combined
  table, built with
  `python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes.jsonl benchmarks/results/odd_shapes_sink4.jsonl`.
- `vine_odd_shapes.jsonl` and `vine_odd_shapes_report.txt` are the 8-d odd-shape D-vine
  comparison (`benchmarks/vine_odd_shapes.py`), and `sink4_rank_step.jsonl` with its report are
  the re-rank/rank-step measurements.
- `vine_standard_mixed.jsonl` and `vine_standard_mixed_report.txt` are the standard-suite
  mixed-family comparison (`benchmarks/vine_standard.py`, full Dissmann selection, 3 standard
  DGPs, d = 5 and 10, n = 1000/10 000 and n = 100 000 at d = 5, mixed AIC/BIC vs ATOMS8-only,
  TLL and parametric-itau). Run on the same i5-12600K (Linux, AVX2, 6 one-thread workers,
  shared machine; 150 data rows + metadata).
- `vine_mixed_threads.jsonl` and `vine_mixed_threads_report.txt` are the mixed-family thread
  scaling measurements (`benchmarks/vine_mixed_threads.py`: selection and fixed-structure fits
  at d = 8, n = 5000, and mixed `logpdf` at n = 100 000, median of 3 replicates, 1–16 threads).
  The host was shared with other jobs during this run (load average about 8–12), so the
  16-thread speedups are a lower bound; timings are recorded as measured.

Rebuild every table, figure and number in the paper with:

```bash
python benchmarks/report.py benchmarks/results/results.jsonl --paper paper
```

The suites:

| Suite | Rows | What it covers |
| --- | --- | --- |
| `pair` | 960 | 8 copulas × n ∈ {500, 2000, 10⁴, 10⁵} × 10 replications × 3 methods |
| `vine` | 333 | 3 models × d ∈ {5, 10, 20} × n ∈ {10³, 10⁴, 10⁵}; 5 replications, 3 at n = 10⁵; pyvinecopulib skipped at d = 20, n = 10⁵ |
| `threads` | 15 | d = 10, n = 10⁵, Gaussian AR(1); 1, 2, 4, 8 and 10 threads × 3 replications |
| `kernels` | 6 | the same fit with AVX2 and with portable kernels × 3 replications |
| `dims` | 5 | Gaussian AR(1), n = 10⁴, d ∈ {25, 50, 100}; pyvinecopulib `tll` up to d = 50 |

The mixed-family benchmarks live in separate files: `vine_standard_mixed.jsonl` has 150 fit
rows (3 DGPs × d ∈ {5, 10} × n/seed grid × 5 methods) and `vine_mixed_threads.jsonl` has 75
timing rows plus metadata.

`test_ll` and `truth_ll` are mean log-densities on 20 000 held-out draws (50 000 for pair
copulas, where the column is `kl`). Their difference is the KL gap the paper reports.
`nonfinite` counts held-out points where a method returned a NaN density; those points are
left out of its mean.
