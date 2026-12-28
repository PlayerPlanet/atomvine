# Benchmarks

Everything the white paper reports comes from the scripts in this folder.

| Script | What it does |
| --- | --- |
| `dgp.py` | Data-generating processes with known copula densities: Gaussian AR(1), a random parametric R-vine, and a non-simplified Gaussian mixture. |
| `run.py` | The benchmark suite against pyvinecopulib: pair copulas, vines, thread scaling, AVX2 against portable kernels, and large dimensions. Writes one JSON line per fit and resumes from where it stopped. |
| `tune_penalty.py` | The grid search that chose the default small-sample penalty, on copulas and seeds that the benchmark suite does not use. |
| `report.py` | Turns the JSON lines into the paper's figures (`paper/figures/`) and LaTeX tables and macros (`paper/generated/`). |
| `odd_shapes.py` | Bivariate accuracy (KL from the true copula) on Gaussian-mixture copulas with unusual shapes, for ATOMS8, sink4, TLL (constant and quadratic) and parametric families. |
| `vine_odd_shapes.py` | 8-d D-vine with odd-shaped edges fixed to the true structure: ATOMS8, sink4, mixed-AIC, TLL and parametric (itau). |
| `sink4_rank_step.py` | Why vine h-outputs are re-ranked before sink4 fits (re-rank vs raw h with/without the rank step). |
| `vine_standard.py` | Standard-suite comparison (Gaussian AR(1), Gaussian mixture, random parametric R-vine) with full structure selection: ATOMS8-only, mixed AIC/BIC, TLL and parametric (itau). |
| `vine_mixed_threads.py` | Thread scaling of mixed-family selection, fixed-structure fitting and `logpdf`. |

```bash
pip install ".[bench]"
python benchmarks/tune_penalty.py --out benchmarks/out/tune.jsonl
python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10
python benchmarks/report.py benchmarks/out/results.jsonl --paper paper
python benchmarks/odd_shapes.py --out benchmarks/results/odd_shapes.jsonl
python benchmarks/odd_shapes.py --methods sink4,sink4-auto \
    --out benchmarks/results/odd_shapes_sink4.jsonl
python benchmarks/odd_shapes.py --report benchmarks/results/odd_shapes.jsonl \
    benchmarks/results/odd_shapes_sink4.jsonl
python benchmarks/vine_standard.py --out benchmarks/results/vine_standard_mixed.jsonl --workers 6
python benchmarks/vine_standard.py --report benchmarks/results/vine_standard_mixed.jsonl
python benchmarks/vine_mixed_threads.py --out benchmarks/results/vine_mixed_threads.jsonl
python benchmarks/vine_mixed_threads.py --report benchmarks/results/vine_mixed_threads.jsonl
```

`run.py --quick` runs a small grid in a few minutes to check the harness.

The results behind the paper, with a description of the machine, are kept in
[`results/`](results/).

Density values that pyvinecopulib returns as NaN (seen for some BB7 fits) are dropped from the
held-out average and counted in the `nonfinite` column, so they can be reported rather than
silently poisoning the mean.
