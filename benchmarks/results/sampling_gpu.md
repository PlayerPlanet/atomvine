# Fast sampling benchmark: CPU vs CUDA (Triton)

- cpu: x86_64, cpus: 16, python: 3.12.3, kernels: avx2, gpu: NVIDIA GeForce RTX 3080, torch: 2.14.1+cu130, cuda: 13.0, triton: 3.8.0, capability: [8, 6], label: gpu

Fit times (2000 draws) and CPU table build, seconds

| d | fit (4T) | table build (4T) |
|---|---|---|
| 2 | 0.00641 | 0.00499 |
| 5 | 0.0702 | 0.0322 |
| 10 | 0.255 | 0.143 |
| 20 | 0.849 | 0.705 |

GPU setup on a fresh model (h-table build + export + device copy + guide), seconds

| d | impl | seconds | table MB | guide MB |
|---|---|---|---|---|
| 2 | gpu-fp64 | 0.163 | 2.4 | 0.1 |
| 2 | gpu-fp32 | 0.00875 | 1.2 | 0.1 |
| 5 | gpu-fp64 | 0.0684 | 33.2 | 1.4 |
| 5 | gpu-fp32 | 0.0383 | 16.6 | 1.4 |
| 10 | gpu-fp64 | 0.291 | 154.4 | 6.5 |
| 10 | gpu-fp32 | 0.288 | 77.2 | 6.5 |
| 20 | gpu-fp64 | 1.33 | 596.0 | 25.1 |
| 20 | gpu-fp32 | 2.87 | 298.0 | 25.1 |


## inverse_rosenblatt, seconds (million rows/s)

| d | n | atomvine | gpu-fp64 | gpu-fp32 |
|---|---|---|---|---|
| 2 | 1e+04 | 0.76 ms (13 M/s) | 0.25 ms (40 M/s) | 0.5 ms (20 M/s) |
| 2 | 1e+05 | 0.0043 (23 M/s) | 0.51 ms (2e+02 M/s) | 0.28 ms (3.6e+02 M/s) |
| 2 | 1e+06 | 0.0446 (22 M/s) | 0.00368 (2.7e+02 M/s) | 0.6 ms (1.7e+03 M/s) |
| 5 | 1e+04 | 0.00639 (1.6 M/s) | 0.00114 (8.8 M/s) | 0.49 ms (20 M/s) |
| 5 | 1e+05 | 0.0511 (2 M/s) | 0.00422 (24 M/s) | 0.72 ms (1.4e+02 M/s) |
| 5 | 1e+06 | 0.329 (3 M/s) | 0.0371 (27 M/s) | 0.00482 (2.1e+02 M/s) |
| 10 | 1e+04 | 0.0316 (0.32 M/s) | 0.0032 (3.1 M/s) | 0.00119 (8.4 M/s) |
| 10 | 1e+05 | 0.211 (0.47 M/s) | 0.0182 (5.5 M/s) | 0.0026 (38 M/s) |
| 10 | 1e+06 | 4.9 (0.2 M/s) | 0.164 (6.1 M/s) | 0.0212 (47 M/s) |
| 20 | 1e+04 | 0.203 (0.049 M/s) | 0.0118 (0.85 M/s) | 0.00644 (1.6 M/s) |
| 20 | 1e+05 | 0.862 (0.12 M/s) | 0.087 (1.1 M/s) | 0.0102 (9.8 M/s) |
| 20 | 1e+06 | 6.24 (0.16 M/s) | 0.583 (1.7 M/s) | 0.0789 (13 M/s) |

## rosenblatt, seconds (million rows/s)

| d | n | atomvine | gpu-fp64 | gpu-fp32 |
|---|---|---|---|---|
| 2 | 1e+04 | 0.28 ms (36 M/s) | 0.5 ms (20 M/s) | 0.52 ms (19 M/s) |
| 2 | 1e+05 | 0.00268 (37 M/s) | 0.43 ms (2.3e+02 M/s) | 0.25 ms (4e+02 M/s) |
| 2 | 1e+06 | 0.0207 (48 M/s) | 0.00334 (3e+02 M/s) | 0.61 ms (1.6e+03 M/s) |
| 5 | 1e+04 | 0.00255 (3.9 M/s) | 0.63 ms (16 M/s) | 0.29 ms (34 M/s) |
| 5 | 1e+05 | 0.0242 (4.1 M/s) | 0.00274 (36 M/s) | 0.52 ms (1.9e+02 M/s) |
| 5 | 1e+06 | 0.204 (4.9 M/s) | 0.0256 (39 M/s) | 0.00373 (2.7e+02 M/s) |
| 10 | 1e+04 | 0.018 (0.56 M/s) | 0.0015 (6.7 M/s) | 0.37 ms (27 M/s) |
| 10 | 1e+05 | 0.0917 (1.1 M/s) | 0.0112 (8.9 M/s) | 0.0016 (63 M/s) |
| 10 | 1e+06 | 1.62 (0.62 M/s) | 0.1 (10 M/s) | 0.0151 (66 M/s) |
| 20 | 1e+04 | 0.123 (0.082 M/s) | 0.00513 (1.9 M/s) | 0.00114 (8.8 M/s) |
| 20 | 1e+05 | 0.537 (0.19 M/s) | 0.0973 (1 M/s) | 0.00624 (16 M/s) |
| 20 | 1e+06 | 2.97 (0.34 M/s) | 0.375 (2.7 M/s) | 0.0544 (18 M/s) |

## simulate, seconds (million rows/s)

| d | n | atomvine | gpu-fp64 | gpu-fp32 |
|---|---|---|---|---|
| 2 | 1e+04 | 0.53 ms (19 M/s) | 0.32 ms (31 M/s) | 0.3 ms (34 M/s) |
| 2 | 1e+05 | 0.00495 (20 M/s) | 0.42 ms (2.4e+02 M/s) | 0.15 ms (6.6e+02 M/s) |
| 2 | 1e+06 | 0.0455 (22 M/s) | 0.00338 (3e+02 M/s) | 0.43 ms (2.3e+03 M/s) |
| 5 | 1e+04 | 0.00693 (1.4 M/s) | 0.8 ms (13 M/s) | 0.41 ms (25 M/s) |
| 5 | 1e+05 | 0.0547 (1.8 M/s) | 0.00398 (25 M/s) | 0.62 ms (1.6e+02 M/s) |
| 5 | 1e+06 | 0.398 (2.5 M/s) | 0.0366 (27 M/s) | 0.00446 (2.2e+02 M/s) |
| 10 | 1e+04 | 0.0323 (0.31 M/s) | 0.00302 (3.3 M/s) | 0.00107 (9.3 M/s) |
| 10 | 1e+05 | 0.208 (0.48 M/s) | 0.018 (5.6 M/s) | 0.00245 (41 M/s) |
| 10 | 1e+06 | 8.3 (0.12 M/s) | 0.149 (6.7 M/s) | 0.0207 (48 M/s) |
| 20 | 1e+04 | 0.29 (0.034 M/s) | 0.0117 (0.86 M/s) | 0.00947 (1.1 M/s) |
| 20 | 1e+05 | 0.856 (0.12 M/s) | 0.0975 (1 M/s) | 0.01 (10 M/s) |
| 20 | 1e+06 | 5.86 (0.17 M/s) | 0.58 (1.7 M/s) | 0.0772 (13 M/s) |

## inverse_rosenblatt_host, seconds (million rows/s)

| d | n | gpu-fp64 | gpu-fp32 |
|---|---|---|---|
| 2 | 1e+04 | 0.59 ms (17 M/s) | 0.58 ms (17 M/s) |
| 2 | 1e+05 | 0.00101 (99 M/s) | 0.66 ms (1.5e+02 M/s) |
| 2 | 1e+06 | 0.00789 (1.3e+02 M/s) | 0.00341 (2.9e+02 M/s) |
| 5 | 1e+04 | 0.00106 (9.4 M/s) | 0.7 ms (14 M/s) |
| 5 | 1e+05 | 0.00525 (19 M/s) | 0.00144 (70 M/s) |
| 5 | 1e+06 | 0.047 (21 M/s) | 0.011 (91 M/s) |
| 10 | 1e+04 | 0.00349 (2.9 M/s) | 0.00138 (7.3 M/s) |
| 10 | 1e+05 | 0.0202 (4.9 M/s) | 0.00408 (25 M/s) |
| 10 | 1e+06 | 0.196 (5.1 M/s) | 0.0848 (12 M/s) |
| 20 | 1e+04 | 0.0127 (0.79 M/s) | 0.0101 (0.99 M/s) |
| 20 | 1e+05 | 0.0997 (1 M/s) | 0.11 (0.91 M/s) |
| 20 | 1e+06 | 0.702 (1.4 M/s) | 0.196 (5.1 M/s) |

## Accuracy vs CPU core

| d | n | impl | what | max abs | 99.9% | median |
|---|---|---|---|---|---|---|
| 2 | 5e+04 | gpu-fp64 | inverse vs CPU | 3.1e-15 | 9.0e-16 | 0.0e+00 |
| 2 | 5e+04 | gpu-fp64 | rosenblatt vs CPU | 1.7e-15 | 7.8e-16 | 0.0e+00 |
| 2 | 5e+04 | gpu-fp64 | GPU rosenblatt(inverse(w)) - w | 1.8e-14 | 7.8e-16 | 0.0e+00 |
| 2 | 5e+04 | gpu-fp32 | inverse vs CPU | 2.5e-05 | 5.0e-07 | 1.7e-08 |
| 2 | 5e+04 | gpu-fp32 | rosenblatt vs CPU | 1.3e-05 | 1.0e-06 | 1.7e-08 |
| 2 | 5e+04 | gpu-fp32 | GPU rosenblatt(inverse(w)) - w | 8.0e-06 | 4.4e-07 | 1.8e-08 |
| 5 | 5e+04 | gpu-fp64 | inverse vs CPU | 6.0e-13 | 9.1e-15 | 6.9e-17 |
| 5 | 5e+04 | gpu-fp64 | rosenblatt vs CPU | 2.9e-12 | 2.0e-14 | 8.3e-17 |
| 5 | 5e+04 | gpu-fp64 | GPU rosenblatt(inverse(w)) - w | 7.6e-13 | 1.6e-14 | 1.1e-16 |
| 5 | 5e+04 | gpu-fp32 | inverse vs CPU | 2.8e-04 | 3.5e-06 | 5.2e-08 |
| 5 | 5e+04 | gpu-fp32 | rosenblatt vs CPU | 6.6e-04 | 1.2e-05 | 8.6e-08 |
| 5 | 5e+04 | gpu-fp32 | GPU rosenblatt(inverse(w)) - w | 1.3e-03 | 5.0e-06 | 8.1e-08 |
| 10 | 5e+04 | gpu-fp64 | inverse vs CPU | 1.4e-12 | 3.0e-14 | 2.2e-16 |
| 10 | 5e+04 | gpu-fp64 | rosenblatt vs CPU | 2.7e-12 | 2.9e-14 | 1.7e-16 |
| 10 | 5e+04 | gpu-fp64 | GPU rosenblatt(inverse(w)) - w | 6.3e-13 | 2.5e-14 | 2.2e-16 |
| 10 | 5e+04 | gpu-fp32 | inverse vs CPU | 2.4e-04 | 1.1e-05 | 1.0e-07 |
| 10 | 5e+04 | gpu-fp32 | rosenblatt vs CPU | 5.5e-04 | 1.7e-05 | 1.5e-07 |
| 10 | 5e+04 | gpu-fp32 | GPU rosenblatt(inverse(w)) - w | 3.5e-04 | 1.1e-05 | 1.9e-07 |
| 20 | 5e+04 | gpu-fp64 | inverse vs CPU | 3.5e-12 | 6.2e-14 | 3.3e-16 |
| 20 | 5e+04 | gpu-fp64 | rosenblatt vs CPU | 7.5e-12 | 8.7e-14 | 3.3e-16 |
| 20 | 5e+04 | gpu-fp64 | GPU rosenblatt(inverse(w)) - w | 4.7e-12 | 7.0e-14 | 4.4e-16 |
| 20 | 5e+04 | gpu-fp32 | inverse vs CPU | 1.0e-03 | 2.1e-05 | 1.5e-07 |
| 20 | 5e+04 | gpu-fp32 | rosenblatt vs CPU | 1.4e-03 | 4.1e-05 | 3.0e-07 |
| 20 | 5e+04 | gpu-fp32 | GPU rosenblatt(inverse(w)) - w | 9.9e-04 | 3.0e-05 | 3.4e-07 |
| 10 | 1e+05 | gpu-fp64 | batch slice 0 inverse vs CPU (k=16) | 6.9e-12 | 3.0e-14 | 2.2e-16 |
| 10 | 1e+05 | gpu-fp32 | batch slice 0 inverse vs CPU (k=16) | 1.5e-03 | 1.2e-05 | 1.0e-07 |

## Batch of same-structure models (bootstrap / scenario batch)

| d | k | n | setup fp64 | setup fp32 | CPU 4T inv | GPU fp64 inv | GPU fp32 inv | fp64 ms/model | fp32 ms/model |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 16 | 1e+05 | 1.52 | 1.21 | 4.09 (0.39 M/s) | 0.256 (6.3 M/s) | 0.0343 (47 M/s) | 16.0 ms | 2.1 ms |
