# Benchmarks

Everything the white paper reports comes from the scripts in this folder.

| Script | What it does |
| --- | --- |
| `dgp.py` | Data-generating processes with known copula densities: Gaussian AR(1), a random parametric R-vine, and a non-simplified Gaussian mixture. |
| `run.py` | The benchmark suite against pyvinecopulib: pair copulas, vines, thread scaling, AVX2 against portable kernels, and large dimensions. Writes one JSON line per fit and resumes from where it stopped. |
| `tune_penalty.py` | The grid search that chose the default small-sample penalty, on copulas and seeds that the benchmark suite does not use. |
| `report.py` | Turns the JSON lines into the paper's figures (`paper/figures/`) and LaTeX tables and macros (`paper/generated/`). |

```bash
pip install ".[bench]"
python benchmarks/tune_penalty.py --out benchmarks/out/tune.jsonl
python benchmarks/run.py --suite all --out benchmarks/out/results.jsonl --threads 10
python benchmarks/report.py benchmarks/out/results.jsonl --paper paper
```

`run.py --quick` runs a small grid in a few minutes to check the harness.

The results behind the paper, with a description of the machine, are kept in
[`results/`](results/).

Density values that pyvinecopulib returns as NaN (seen for some BB7 fits) are dropped from the
held-out average and counted in the `nonfinite` column, so they can be reported rather than
silently poisoning the mean.
