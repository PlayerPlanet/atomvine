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
- `structure_search.jsonl` has one JSON line per random-search setting and its Dissmann
  baseline, written by
  `python benchmarks/structure_search.py --threads 4 --seeds 1 --out benchmarks/results/structure_search.jsonl`
  on atomvine 0.1.0 (v0.3 branch) with an Intel Core i5-12600K (16 logical CPUs, AVX2), Linux,
  Python 3.12.3. `structure_search_report.txt` is the summary table, built with
  `python benchmarks/structure_search.py --report benchmarks/results/structure_search.jsonl`.
  The host was shared with concurrent builds and tests while this grid ran, so wall-clock
  times are noisy; `threads=4` is fixed throughout the committed grid.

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
| `structure_search` | 14 | 2 DGPs × 7 `(d, n, M)` settings, 1 seed, 4 threads: random search vs Dissmann hold-out NLL, MCS size, Dissmann-in-MCS |

`test_ll` and `truth_ll` are mean log-densities on 20 000 held-out draws (50 000 for pair
copulas, where the column is `kl`). Their difference is the KL gap the paper reports.
`nonfinite` counts held-out points where a method returned a NaN density; those points are
left out of its mean.
