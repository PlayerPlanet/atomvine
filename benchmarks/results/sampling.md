# Sampling benchmark

- cpu: x86_64, cpus: 16, python: 3.12.3, kernels: avx2, pyvinecopulib: 1.0.1, label: baseline
- cpu: x86_64, cpus: 16, python: 3.12.3, kernels: avx2, pyvinecopulib: 1.0.1, label: new

## Table build (first transform of a loaded model), seconds

The old code has no thread option and builds with all cores; its column is under 1T.
Calls predicted to exceed the budget are skipped (shown as `-`).

| d | baseline 1T | new 1T | new 16T |
|---|---|---|---|
| 2 | 0.00305 | 0.00702 | 0.00402 |
| 5 | 0.0176 | 0.0635 | 0.0253 |
| 10 | 0.11 | 0.242 | 0.102 |
| 20 | 0.387 | 0.831 | 0.311 |

## inverse_rosenblatt, seconds

| d | n | old atomvine 1T | atomvine 1T | atomvine 16T | pv-tll 1T | pv-tll 16T | pv-parametric 1T | pv-parametric 16T |
|---|---|---|---|---|---|---|---|---|
| 2 | 1e+04 | 0.00773 | 0.59 ms | 0.35 ms | 0.0014 | 0.00123 | 0.00665 | 0.00169 |
| 2 | 1e+05 | 0.079 | 0.00623 | 0.00142 | 0.00646 | 0.00254 | 0.0657 | 0.0109 |
| 2 | 1e+06 | 0.796 | 0.0688 | 0.0182 | 0.0765 | 0.0161 | 0.655 | 0.209 |
| 5 | 1e+04 | 0.0955 | 0.00988 | 0.00235 | 0.00884 | 0.00206 | 0.356 | 0.101 |
| 5 | 1e+05 | 0.905 | 0.0731 | 0.0156 | 0.0869 | 0.0148 | 3.54 | 1.03 |
| 5 | 1e+06 | 9.07 | 0.736 | 0.252 | 0.93 | 0.298 | 35.8 | 10.9 |
| 10 | 1e+04 | 0.429 | 0.0475 | 0.0107 | 0.0463 | 0.00795 | 1.19 | 0.329 |
| 10 | 1e+05 | 3.82 | 0.34 | 0.114 | 0.438 | 0.123 | 11.9 | 3.62 |
| 10 | 1e+06 | - | 3.46 | 1.28 | 4.57 | 1.49 | - | 36.6 |
| 20 | 1e+04 | 1.53 | 0.177 | 0.0723 | 0.207 | 0.0264 | 4.68 | 1.43 |
| 20 | 1e+05 | 15 | 1.38 | 0.629 | 2.19 | 0.631 | 47.5 | 14.6 |
| 20 | 1e+06 | - | 13.8 | 5.27 | 22.6 | 6.97 | - | - |

## rosenblatt, seconds

| d | n | old atomvine 1T | atomvine 1T | atomvine 16T | pv-tll 1T | pv-tll 16T | pv-parametric 1T | pv-parametric 16T |
|---|---|---|---|---|---|---|---|---|
| 2 | 1e+04 | 0.00133 | 0.25 ms | 0.34 ms | 0.00136 | 0.00122 | 0.00683 | 0.00156 |
| 2 | 1e+05 | 0.0137 | 0.00274 | 0.00107 | 0.00788 | 0.00321 | 0.0668 | 0.0115 |
| 2 | 1e+06 | 0.148 | 0.0331 | 0.0102 | 0.101 | 0.0435 | 0.689 | 0.27 |
| 5 | 1e+04 | 0.0224 | 0.00514 | 0.00147 | 0.0104 | 0.00212 | 0.0505 | 0.00836 |
| 5 | 1e+05 | 0.208 | 0.0342 | 0.00938 | 0.0983 | 0.019 | 0.5 | 0.126 |
| 5 | 1e+06 | 2.2 | 0.359 | 0.19 | 1.1 | 0.315 | 5.04 | 1.6 |
| 10 | 1e+04 | 0.11 | 0.0263 | 0.00712 | 0.0533 | 0.0121 | 0.254 | 0.0918 |
| 10 | 1e+05 | 0.948 | 0.171 | 0.0844 | 0.498 | 0.133 | 2.5 | 0.801 |
| 10 | 1e+06 | 10.4 | 1.76 | 0.731 | 4.87 | 1.71 | 25.1 | 8.01 |
| 20 | 1e+04 | 0.428 | 0.103 | 0.0292 | 0.237 | 0.0942 | 0.995 | 0.301 |
| 20 | 1e+05 | 4.11 | 0.761 | 0.404 | 2.43 | 0.797 | 10.2 | 3.13 |
| 20 | 1e+06 | - | 7.47 | 3.47 | 22 | 7.69 | - | 31.8 |

## simulate, seconds

| d | n | old atomvine 1T | atomvine 1T | atomvine 16T | pv-tll 1T | pv-tll 16T | pv-parametric 1T | pv-parametric 16T |
|---|---|---|---|---|---|---|---|---|
| 2 | 1e+04 | 0.00778 | 0.65 ms | 0.45 ms | 0.00157 | 0.00124 | 0.00679 | 0.00164 |
| 2 | 1e+05 | 0.0798 | 0.00654 | 0.00247 | 0.00712 | 0.00444 | 0.0663 | 0.0121 |
| 2 | 1e+06 | 0.802 | 0.0774 | 0.0261 | 0.0827 | 0.0219 | 0.705 | 0.264 |
| 5 | 1e+04 | 0.0955 | 0.0101 | 0.00248 | 0.00904 | 0.00285 | 0.356 | 0.102 |
| 5 | 1e+05 | 0.903 | 0.0748 | 0.0162 | 0.0879 | 0.0133 | 3.55 | 1.09 |
| 5 | 1e+06 | 9.08 | 0.782 | 0.276 | 0.885 | 0.3 | 36 | 10.8 |
| 10 | 1e+04 | 0.416 | 0.0471 | 0.0114 | 0.046 | 0.00825 | 1.19 | 0.323 |
| 10 | 1e+05 | 3.91 | 0.343 | 0.12 | 0.448 | 0.124 | 11.8 | 3.61 |
| 10 | 1e+06 | - | 3.46 | 1.3 | 4.64 | 1.51 | - | 36.9 |
| 20 | 1e+04 | 1.54 | 0.178 | 0.0488 | 0.207 | 0.0268 | 4.68 | 1.5 |
| 20 | 1e+05 | 14.8 | 1.4 | 0.637 | 2.19 | 0.628 | 47.4 | 14.6 |
| 20 | 1e+06 | - | 13.3 | 5.22 | 22.4 | 7.11 | - | - |

## bicop_simulate, seconds

| d | n | old atomvine 1T | atomvine 1T | atomvine 16T | pv-tll 1T | pv-parametric 1T |
|---|---|---|---|---|---|---|
| 2 | 1e+04 | 0.00832 | 0.79 ms | 0.72 ms | 0.00104 | 0.00684 |
| 2 | 1e+05 | 0.0799 | 0.00623 | 0.00208 | 0.00844 | 0.0682 |
| 2 | 1e+06 | 0.802 | 0.0688 | 0.0154 | 0.0832 | 0.692 |

## Accuracy

| impl | d | what | max abs | 99.9% | median |
|---|---|---|---|---|---|
| atomvine | 2 | core vs python reference (inverse) | 0.0e+00 | - | - |
| atomvine | 2 | core vs python reference (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 2 | rosenblatt(inverse(w)) - w | 1.6e-14 | - | - |
| atomvine | 2 | inverse(rosenblatt(x)) - x (sample) | 1.7e-15 | - | - |
| atomvine | 2 | threads 1T vs 16T (inverse) | 0.0e+00 | - | - |
| atomvine | 2 | threads 1T vs 16T (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 2 | threads 1T vs 16T (simulate) | 0.0e+00 | - | - |
| atomvine | 2 | threads 1T vs 16T (sample) | 0.0e+00 | - | - |
| atomvine | 2 | avx2 vs generic (inverse) | 2.3e-15 | - | - |
| atomvine | 2 | avx2 vs generic (rosenblatt) | 8.9e-16 | - | - |
| atomvine | 2 | hfunc1_exact(hinv1(p)) - p | 5.1e-11 | - | - |
| atomvine | 5 | core vs python reference (inverse) | 1.8e-13 | - | - |
| atomvine | 5 | core vs python reference (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 5 | rosenblatt(inverse(w)) - w | 1.4e-12 | - | - |
| atomvine | 5 | inverse(rosenblatt(x)) - x (sample) | 4.1e-13 | - | - |
| atomvine | 5 | threads 1T vs 16T (inverse) | 0.0e+00 | - | - |
| atomvine | 5 | threads 1T vs 16T (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 5 | threads 1T vs 16T (simulate) | 0.0e+00 | - | - |
| atomvine | 5 | threads 1T vs 16T (sample) | 0.0e+00 | - | - |
| atomvine | 5 | avx2 vs generic (inverse) | 2.3e-13 | - | - |
| atomvine | 5 | avx2 vs generic (rosenblatt) | 1.2e-12 | - | - |
| atomvine | 10 | core vs python reference (inverse) | 1.1e-12 | - | - |
| atomvine | 10 | core vs python reference (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 10 | rosenblatt(inverse(w)) - w | 5.2e-13 | - | - |
| atomvine | 10 | inverse(rosenblatt(x)) - x (sample) | 5.1e-12 | - | - |
| atomvine | 10 | threads 1T vs 16T (inverse) | 0.0e+00 | - | - |
| atomvine | 10 | threads 1T vs 16T (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 10 | threads 1T vs 16T (simulate) | 0.0e+00 | - | - |
| atomvine | 10 | threads 1T vs 16T (sample) | 0.0e+00 | - | - |
| atomvine | 10 | avx2 vs generic (inverse) | 6.8e-13 | - | - |
| atomvine | 10 | avx2 vs generic (rosenblatt) | 2.0e-11 | - | - |
| atomvine | 20 | core vs python reference (inverse) | 2.6e-12 | - | - |
| atomvine | 20 | core vs python reference (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 20 | rosenblatt(inverse(w)) - w | 3.1e-12 | - | - |
| atomvine | 20 | inverse(rosenblatt(x)) - x (sample) | 9.6e-12 | - | - |
| atomvine | 20 | threads 1T vs 16T (inverse) | 0.0e+00 | - | - |
| atomvine | 20 | threads 1T vs 16T (rosenblatt) | 0.0e+00 | - | - |
| atomvine | 20 | threads 1T vs 16T (simulate) | 0.0e+00 | - | - |
| atomvine | 20 | threads 1T vs 16T (sample) | 0.0e+00 | - | - |
| atomvine | 20 | avx2 vs generic (inverse) | 4.4e-12 | - | - |
| atomvine | 20 | avx2 vs generic (rosenblatt) | 6.6e-11 | - | - |
