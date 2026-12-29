# Memory profile: vine fitting/selection, fixed structures, mixed-family vines, and random-search structure learning

Scope: `Vinecop.from_data` (Dissmann and fixed matrix), `Vinecop::select`,
`Vinecop::fit_structures`, `select_structure`, mixed ATOMS8/sink4 edge state, and the
Python-side structure-search payload. Measurements were taken on branch
`v03/memory-profile` at `b13e397` (based on `origin/v0.3.0`), host `intercal`,
Python 3.12.3, AVX2 kernels, 16 logical CPUs / 32 GiB RAM. The host was shared with
parallel agents; wall times were ignored and only RSS/peak numbers are interpreted.

All figures below are **MiB** (`bytes / 2**20`), rounded to 0.1 MiB unless a byte size is
exact. Each case runs in a fresh Python subprocess (no SciPy import) under
`/usr/bin/time -v`; the child also reports `psutil.Process().memory_info().rss` and
`resource.getrusage(RUSAGE_SELF).ru_maxrss`. The `/usr/bin/time -v` maximum RSS agreed
with `ru_maxrss` to within ~1%. The reproducer is
[`benchmarks/memory/selection-structure.py`](../../../benchmarks/memory/selection-structure.py).

Definitions used in the tables:

- `import`: RSS after importing NumPy, psutil and atomvine (no data yet), ~32.7 MiB.
- `data`: RSS after generating the `n x d` AR(1) Gaussian-copula pseudo-observations.
  For small arrays this is ~39.3 MiB because the first NumPy RNG/argsort calls add
  ~6.5 MiB of lazy heap; it grows by ~`n*d*8` bytes for larger data (47.7 MiB at
  `d=10, n=1e5`, 56.0 MiB at `d=20, n=1e5`).
- `peak`: maximum RSS of the child (`ru_maxrss`), or `/usr/bin/time -v` equivalent.
- `peak-data`: operation's peak increment over the live input data baseline.
- `clean-data`: RSS after deleting the returned vine/result, `gc.collect()` and
  `malloc_trim(0)`, minus the live `data` baseline. This is memory still retained by
  process statics, the h-table block pool, thread-local scratch, and allocator caches.
  The original input `u` is kept alive during this measurement.

Reproduction commands (all produce JSON lines plus a summary table):

```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python
cd /tmp/boats/bf8dc1e4c/work
$PY benchmarks/memory/selection-structure.py --suite static
$PY benchmarks/memory/selection-structure.py --suite dissmann
$PY benchmarks/memory/selection-structure.py --suite fixed
$PY benchmarks/memory/selection-structure.py --suite search
$PY benchmarks/memory/selection-structure.py --suite core
$PY benchmarks/memory/selection-structure.py --suite mixed
$PY benchmarks/memory/selection-structure.py --suite python
# or one case in this process:
$PY benchmarks/memory/selection-structure.py --case search_d20_n10000_M100_t4
```

The `d20/n1e5/M10` and heavy `M100` cases were also run individually with
`/usr/bin/time -v` because they take several seconds to tens of seconds on this shared
host; the memory numbers are the same as the script records.

---

## 1. Baseline memory metrics

### 1.1 One-time process/static overhead and h-table primitives

| Measurement | Value | Notes |
|---|---:|---|
| Python + NumPy + psutil | 28.2 MiB | before atomvine |
| + atomvine | 30.4–32.9 MiB | import baseline (`rss_import` in script; 32.7 MiB after adding psutil in child) |
| First NumPy RNG/argsort use | +6.5–6.6 MiB | lazy heap retained before the measured operation; included in `data` baseline |
| Static ATOMS8 `Model` after first pair fit | +2.5 MiB | `static_grid`: 32.61 → 35.09 MiB |
| h-table grid + static Model after first `hfunc1` | 34.8 MiB total non-pool | `static_grid` cleanup 72.00 − cold 32.61 − 2 pooled tables 4.61 |
| One h-table direction | **2,417,856 B = 2.306 MiB** | `257 * 1176 * 8`; layout: `HT_COND=384`, `HT_RUN=256`, stride `HT_MS=392`, `NS=1176` |
| Both h-table directions per copula | **4,835,712 B = 4.612 MiB** | `table_layout()` command/case |
| Block pool retained after deleting one 2-direction copula | 4.61 MiB | `static_grid`: cleanup 72.00 vs cold+static 67.39 |

The ATOMS8 grid/static Model is a one-time ~34.8 MiB cost whenever an ATOMS8 h-table is
built (and ~2.5 MiB after just a pair fit). A sink4-only fixed fit does not build the
ATOMS8 `Grid` at all (see section 1.5).

### 1.2 Single-vine fits (`Vinecop.from_data`): Dissmann vs fixed matrix

All cases are fresh processes. Fixed-matrix rows use a D-vine matrix of dimension `d`.

| Case | peak MiB | peak−data | clean−data | retained breakdown after cleanup |
|---|---:|---:|---:|---|
| Dissmann d=5, n=1k, t=4 | 93.7 | 54.3 | 53.4 | static 34.8 + pool 18.4 (4 edges×2 dirs) |
| Dissmann d=10, n=1k, t=4 | 117.9 | 78.4 | 77.2 | static 34.8 + pool 41.5 (9×2 tables) |
| Dissmann d=10, n=10k, t=1 | 117.5 | 77.2 | 76.7 | ~same |
| Dissmann d=10, n=10k, t=4 | 120.4 | 80.0 | 77.7 | ~same + small thread scratch |
| Dissmann d=10, n=10k, t=16 | 129.7 | 89.3 | 84.4 | +~6.7 MiB extra thread scratch |
| Dissmann d=10, n=100k, t=4 | 170.5 | 122.8 | 94.7 | +BatchScratch (~16 MiB for 4 threads) + ranks |
| Dissmann d=10, n=100k, t=16 | 212.3 | 164.6 | 117.4 | +22.7 MiB retained vs t=4; +41.8 peak vs t=4 |
| Dissmann d=20, n=1k, t=4 | 167.1 | 127.6 | 123.6 | static 34.8 + pool 87.6 (19×2 tables) |
| Dissmann d=20, n=10k, t=4 | 172.3 | 131.1 | 124.5 | ~same |
| Dissmann d=20, n=100k, t=4 | 242.1 | 186.8 | 138.5 | +~16 MiB BatchScratch + ~4.3 MiB final Hessians / ranks |
| Fixed d=5, n=1k, t=4 | 93.3 | 53.9 | 53.4 | identical within noise |
| Fixed d=10, n=1k, t=4 | 117.3 | 77.9 | 76.8 | identical within noise |
| Fixed d=10, n=10k, t=4 | 120.0 | 79.7 | 78.1 | identical within noise |
| Fixed d=10, n=10k, t=16 | 128.3 | 88.0 | 85.3 | identical within noise |
| Fixed d=10, n=100k, t=4 | 168.8 | 121.0 | 93.7 | identical within noise |
| Fixed d=10, n=100k, t=16 | 212.2 | 164.5 | 119.9 | identical within noise |
| Fixed d=20, n=1k, t=4 | 164.0 | 124.4 | 123.3 | identical within noise |
| Fixed d=20, n=10k, t=4 | 168.8 | 127.7 | 124.8 | identical within noise |
| Fixed d=20, n=100k, t=4 | 241.1 | 185.9 | 139.3 | identical within noise |

Key observation: **fixed-structure and Dissmann fits have the same memory profile**
(within ~1–3 MiB / measurement noise). The fixed fit does 45 fits at d=10 instead of
81, but the peak and retained memory are dominated by the static grid (~34.8 MiB), the
h-table block pool (~18–88 MiB), and thread/rank scratch (~0–40 MiB), not by the extra
candidate fits. Optimizing the number of candidate fits in `select` will barely move
RSS; the shared table and scratch costs must be addressed.

### 1.3 Random-search structure learning (`select_structure`)

Default holdout is 0.25, `include_dissmann=True`, `mcs_alpha=0.05`, `refit=True` unless
noted. `M` is `n_structures`. `search_thr` is `FitControlsVinecop.num_threads`.

| Case | peak MiB | peak−data | clean−data | notes |
|---|---:|---:|---:|---|
| d=5, n=1k, M=20, t=4 | 150.7 | 111.5 | 107.2 | pool already ~70 MiB for tiny data |
| d=10, n=1k, M=20, t=4 | 197.6 | 158.4 | 146.4 | ~146 MiB retained after cleanup |
| d=10, n=1k, M=50, t=4 | 215.3 | 176.1 | 149.3 | |
| d=10, n=1k, M=100, t=4 | 243.6 | 204.1 | 152.9 | **M=100 default** |
| d=10, n=10k, M=10, t=4 | 224.0 | 183.8 | 161.9 | |
| d=10, n=10k, M=20, t=4 | 267.6 | 227.6 | 186.0 | |
| d=10, n=10k, M=50, t=4 | 326.3 | 286.1 | 188.1 | |
| d=10, n=10k, M=100, t=4 | 422.8 | 382.7 | 191.3 | **M=100 default** |
| d=10, n=100k, M=10, t=4 | 447.2 | 399.6 | 204.6 | validation + rank arrays scale with n |
| d=20, n=1k, M=10, t=4 | 214.2 | 174.9 | 161.0 | |
| d=20, n=1k, M=100, t=4 | 353.4 | 313.8 | 187.0 | **M=100 default**, AR(1) sparse |
| d=20, n=10k, M=10, t=4 | 280.1 | 239.1 | 189.6 | |
| d=20, n=10k, M=20, t=4 | 331.8 | 290.8 | 193.9 | |
| d=20, n=10k, M=100, t=4 | 716.1 | 674.8 | 216.9 | **M=100 default**, AR(1) sparse |
| d=20, n=100k, M=10, t=4 | 750.6 | 694.5 | 255.8 | only M=10 |
| d=10, n=10k, M=50, loglik, equicorr | 382.4 | 342.0 | 231.2 | every edge non-independent |
| d=10, n=10k, M=100, loglik, equicorr | 491.8 | 451.5 | 238.1 | every edge non-independent |
| d=10, n=10k, M=20, trunc_lvl=1 | 52.4 | 12.3 | 5.0 | no h-transforms/tables |
| d=10, n=10k, M=20, trunc_lvl=2 | 240.2 | 200.0 | 187.1 | tables return immediately |
| d=10, n=10k, M=20, refit=False | 267.5 | 227.3 | 184.3 | refit costs no measurable peak |
| d=10, n=10k, M=20, mcs_alpha=None | 267.2 | 227.0 | 185.5 | MCS Python cost negligible |

Truncating to **one** tree removes the h-transform table cost entirely (52.4 MiB vs
267.6 MiB at d=10, n=10k, M=20). Truncating to 2 trees is almost as expensive as full
depth (240.2 vs 267.6 MiB) because the h-table batch/pool peaks at the first
transformation level regardless of how many later trees exist.

### 1.4 Direct `Vinecop::fit_structures` decomposition

These cases call `_core.Vinecop.fit_structures` directly on deterministic train/val
splits (75/25), same candidate structures for each comparison. Default criterion AIC,
AR(1) data unless noted.

| Case | peak MiB | peak−data | clean−data | interpretation |
|---|---:|---:|---:|---|
| d=10, n=10k, M=1, t=4, val | 95.4 | 54.8 | 52.5 | pool ~18 MiB |
| d=10, n=10k, M=10, t=4, val | 211.1 | 170.5 | 148.7 | pool grows with distinct groups |
| d=10, n=10k, M=20, t=4, val | 262.6 | 222.0 | 181.4 | |
| d=10, n=10k, M=50, t=4, val | 331.2 | 290.3 | 192.4 | clean data near pool cap |
| d=10, n=10k, M=20, t=4, **no val** | 244.9 | 204.2 | 181.1 | **validation adds +17.7 MiB peak** |
| d=10, n=10k, M=20, t=4, **same structure ×20** | 120.0 | 79.6 | 73.2 | shared groups keep pool/copies small |
| d=10, n=10k, M=20, t=4, trunc_lvl=1 | 49.8 | 9.1 | 4.3 | no tables; candidate vines still retained |
| d=10, n=10k, M=20, t=4, trunc_lvl=2 | 237.0 | 196.3 | 182.1 | tables appear |
| d=10, n=10k, M=20, t=4, trunc_lvl=3 | 250.6 | 209.9 | 181.2 | |
| d=10, n=10k, M=20, t=4, loglik equicorr | 313.1 | 272.1 | 227.2 | dense Hessian copies + all-edge tables |
| d=10, n=10k, M=50, t=4, loglik equicorr | 378.4 | 337.3 | 230.6 | |
| d=20, n=10k, M=10, t=4, val | 214.0 | 172.4 | 123.5 | |
| d=20, n=10k, M=10, t=4, **no val** | 191.3 | 149.6 | 123.9 | **validation adds +22.7 MiB peak** |
| d=20, n=10k, M=10, t=4, same structure ×10 | 171.8 | 130.7 | 119.2 | distinctness drives group/tables |
| d=20, n=100k, M=10, t=4, val | 699.6 | 643.6 | 154.3 | |
| d=20, n=100k, M=10, t=4, **no val** | 422.1 | 365.9 | 165.6 | **validation adds +277.6 MiB peak (40% of peak)** |
| d=10, n=100k, M=10, t=4, val | 408.1 | 359.7 | 172.3 | |
| d=10, n=100k, M=10, t=4, **no val** | 316.7 | 268.4 | 177.2 | **validation adds +91.3 MiB peak** |
| d=10, n=10k, trunc_lvl=1, M=1 | 46.4 | 5.5 | 4.3 | candidate base |
| d=10, n=10k, trunc_lvl=1, M=10 | 48.5 | 7.5 | 4.4 | |
| d=10, n=10k, trunc_lvl=1, M=50 | 57.0 | 16.0 | 4.8 | |
| d=10, n=10k, trunc_lvl=1, M=100 | 68.5 | 26.9 | 4.5 | **+0.234 MiB per added candidate** |

The last four rows isolate per-candidate retention with no h-tables: adding 99 candidates
(d=10, n=10k, 9 fitted tree-1 edges + 36 independence edges each, plus a 2,500-double
`val_out` per candidate) adds 22.1 MiB peak, i.e. **~234 KiB per candidate**. That is
almost entirely 9 × 21.6 KiB Hessian copies plus theta/vector allocations, not the
parallel Python/C++ machinery.

### 1.5 Mixed-family / sink4 cases

`sink4` fits use `FitControlsSink4(auto=False, lam=3.0, q=4.0)`; all edges are forced
dependent with `selection_criterion="loglik"` and equicorrelated data unless noted.

| Case | peak MiB | peak−data | clean−data | notes |
|---|---:|---:|---:|---|
| Fixed d=8, n=5k, atoms8, t=4 | 109.5 | 69.4 | 68.8 | 28 edges, pool+grid |
| Fixed d=8, n=5k, **sink4**, t=4 | 56.0 | 16.2 | 10.1 | 28 sink4 states (~6 MiB) + Scratch, no grid/tables |
| Fixed d=8, n=5k, mixed, t=4 | 115.9 | 75.9 | 74.7 | atoms8 wins loglik; table pool+grid |
| Fixed d=4, n=100k, atoms8, t=4 | 121.1 | 77.9 | 61.8 | |
| Fixed d=4, n=100k, **sink4**, t=4 | 72.8 | 29.6 | 12.2 | |
| Fixed d=4, n=100k, mixed, t=4 | 73.3 | 30.2 | 12.5 | sink4 wins loglik |
| Search d=8, n=2k, M=20, atoms8, loglik | 275.4 | 235.8 | 220.9 | all edges fitted |
| Search d=8, n=2k, M=20, **sink4**, loglik | 146.5 | 107.0 | 10.9 | **96 MiB transient sink4 states, no tables/grid** |
| Search d=8, n=2k, M=20, mixed, loglik | 282.0 | 242.3 | 226.6 | atoms8 wins; fitting both adds ~7 MiB |
| Search d=8, n=2k, M=20, mixed, aic | 146.2 | 106.5 | 11.1 | sink4 wins; no table pool/grid |
| `fit_structures` d=4, n=100k, M=1, sink4 loglik, t=1 | 60.0 | 16.2 | 4.3 | |
| `fit_structures` d=4, n=100k, M=1, sink4 loglik, t=4 | 70.6 | 26.8 | 8.1 | **+10.6 MiB for 3 extra fitting threads** |
| `fit_structures` d=4, n=100k, M=1, atoms8 loglik, t=4 | 106.5 | 62.9 | 50.3 | grid+pool dominate |

The all-sink4 search row is the cleanest isolation of sink4 edge state: peak is 146.5
MiB but after deleting the result RSS drops to 50.4 MiB (clean−data 10.9 MiB). The
~96 MiB transient is 20 candidates × unique sink4 edge states, ~448 unique groups ×
~217 KiB each, retained inside the M candidate vines although `select_structure` only
returns the winner. A sink4-only fixed fit avoids the 30 MiB ATOMS8 table grid and the
192 MiB block pool entirely.

### 1.6 Python-side payload (`select_structure`)

| Item | d=10, n=10k, M=100 | d=20, n=100k, M=100 | Notes |
|---|---:|---:|---|
| `RVineStructure` list (matrices included) | 0.10 MiB (103,368 B) | 0.33 MiB (343,368 B) | required result |
| `losses` float64 `(n_val,M)` | 2.0 MB (1.91 MiB) | 20.0 MB (19.07 MiB) | required result; n_val=n/4 |
| `u_train` + `u_val` split copies | 0.64 MiB (0.8 MB) | 16.0 MB (15.26 MiB) | contiguous C++ inputs; one `n*d*8` copy |
| `perm` int64 | 80 kB | 0.8 MB | |
| `_sampling_key` `keys` set | 0.95 MiB (998,328 B) | 3.98 MiB (4,172,208 B) | temporary during candidate sampling |
| `_edges_from_matrix` `plans` | 0.52 MiB (541,200 B) | 2.49 MiB (2,611,080 B) | temporary during `fit_structures` call |
| `_da_mcs_marg` per-candidate delta | 20 kB | 200 kB | transient per candidate; negligible |

Total Python-side working bytes at d=20, n=1e5, M=100: ~39.8 MB (losses 20 MB + split
copies 16 MB + plans 2.6 MB + structures/keys/perm), around 8% of the measured ~492 MiB
dense-search peak at n=1e4 and negligible relative to the multi-GB C++ group state at
n=1e5. `losses` is copied once from C++ (no extra copy from
`np.ascontiguousarray(losses)` when already contiguous float64).

---

## 2. Hot allocation map (file:line)

| Allocation / state | Source | Size / scaling | Where it shows up |
|---|---|---|---|
| ATOMS8 quadrature `Model` | `cpp/src/pair.cpp:62–156`, `cpp/include/atomvine/pair.hpp:69–89` | ~1.7 MiB once | first pair fit / `fit_one_edge` even for sink4-only due to zero `PairCopula` at `vine.cpp:403,429` |
| ATOMS8 h-table grid (`At`, `AtdB`, etc.) | `cpp/src/hfunc.cpp:113–200` | ~30.2 MiB arrays once (+allocator ~4.6 MiB total static non-pool 34.8 MiB) | first h-table build |
| One h-table direction | `cpp/src/hfunc.cpp:45–61,302,654–655` | `2,417,856 B` = 2.306 MiB | every prepared copula direction |
| Both directions / `Tables` | `cpp/include/atomvine/pair.hpp:420–431` | 4.612 MiB | `prepare_many` default `dir_mask=3`, `vine.cpp:1020`; `prepare_many_dirs` in `fit_structures`, `vine.cpp:583,1290` |
| H-table block pool | `cpp/include/atomvine/pair.hpp:225–274` | cached blocks up to **192 MiB** (`POOL_CAP` at :237); exact-size reuse :239–265 | retained after every selection/search; 41.5 MiB d=10 single fit, 87.6 MiB d=20 single fit, ~150–190 MiB search |
| `fit_structures` table batch | `cpp/src/vine.cpp:1273–1291` | `batch_size=64`; up to 64 copulas ×2 directions ×2.306 = **up to 295 MiB live** before release; `prepare_many_dirs` allocates all `Tables` upfront `hfunc.cpp:650–655` | peak of `select_structure`/`fit_structures`; measured 147–192 MiB typical |
| `select` per-tree tables | `cpp/src/vine.cpp:1015–1020` | all `d-1` chosen edges ×4.612 MiB: 41.5 MiB d=10, 87.6 MiB d=20 | peak of Dissmann/fixed fit; released per tree at :1045 |
| Per-fit Hessian in `PairCopula` | `cpp/src/pair.cpp:473–539`; field `pair.hpp:456` | `52²×8 = 21,632 B` per fitted copula; copied on every `PairCopula` copy (`pair.cpp:582–589`) | one vine d=20 ~4.3 MiB; M candidates d=10 dense M=100 ~97 MiB, d=20 dense M=100 ~411 MiB theoretical |
| `FitInfo` per fitted copula | `cpp/src/pair.cpp:474–539`, `pair.hpp:457` | mhat/ridge/grad 3×52×8 = 1,248 B + struct; shared per unique fit, ~1.3 KiB | retained via candidate vines; unique fits ~3.6k at d=10 M=50 dense / ~17k at d=20 M=100 |
| All M candidate `Vinecop`s | `cpp/src/vine.cpp:1129–1133`; edge copy :1414; result move :1433–1465; Python list `_core.cpp:519–522` | M full `d-1`-tree vines; each edge carries theta + Hessian + conditioning vector | M=100 d=20 sparse ~41 MiB Hessian + ~10 MiB independence/edge overhead; dense ~411 MiB Hessian + ~22 MiB `FitInfo` + edge objects |
| `GroupState` training ranks | `cpp/src/vine.cpp:1110–1115` (`GroupState`), allocated :1323–1352, :1370–1379 | `rk1,rk2`: 2 × n ×4 B per group if both sides needed | per-level unique groups; ~150–180 MB at d=20, n=1e5, M=10; scales ~M |
| `GroupState` validation columns/loss | `cpp/src/vine.cpp:1114–1115`, allocated :1334–1366, :1383–1394, :1258 | `v1,v2,z1,z2` 4 × n_val×8 B if both sides + `loss` n_val×8; total 5×n_val×8 = 40 n_val B/group | validation delta measured 277.6 MiB peak at d=20, n=1e5, M=10; scales ~M |
| Double-buffered levels (`prev_groups` + `groups`) | `cpp/src/vine.cpp:1135–1163`, move :1429 | previous + current level group vectors coexist for whole level; at d=20 level 0 has ~190 groups, level 1 up to ~1800/1840 | peak group memory ≈ 2 levels; `no val` still leaves training ranks |
| `root_v`, `root_z` validation columns | `cpp/src/vine.cpp:1096–1106` | 2 × d × n_val ×8 B | small: 8 MiB at d=20,n_val=25k |
| `u_of`, `z_of`, initial ranks | `cpp/src/vine.cpp:830–850` (`select`), `1084–1092` (`fit_structures`) | `u_of/z_of` 2×n×8 B; initial ranks d×n×4 B; per-call `col(n)` 8n per worker + radix `key,buf` 16n | small-to-moderate; transient `col`+radix up to 24n per active worker |
| `BatchScratch` thread-local | `cpp/src/vine.cpp:201–215` | 5 vectors ×8n = **40n B per active worker, never shrunk** | 4 MB/thread at n=1e5; measured +22.7 MiB retained t=4→t=16 at d=10,n=1e5; theoretical up to 64 MiB at 16 threads |
| `radix_rank` scratch | `cpp/src/vine.cpp:177–199` | `key` + `buf` = 16n B allocated/freed per call | concurrent calls across `parallel_for` tasks: up to 16n×active threads (25.6 MiB at n=1e5,16 threads) transient |
| Per-edge transform `h1,h2` | `cpp/src/vine.cpp:586` (`fit_planned` path), `1026` (`select`), `1346–1348` (`fit_structures`) | 2×n×8 B = 16n per active task | up to 1.6 MiB per edge task at n=1e5; several concurrent tasks |
| sink4 `Copula::State` | `cpp/src/sink4.cpp:980–1018,1152–1158` | `FitResult` 32 kB + Dt/cum/Icum/Id 190.5 kB ≈ **217 KiB** per fitted sink4 edge; shared_ptr copied cheaply, retained per unique fitted edge | measured 96 MiB for 448 unique groups in d=8,M=20 sink4 search; ~3.7 GiB projected for ~17k unique groups at d=20,M=100 all-sink4 |
| sink4 `fit_one_edge` buffers | `cpp/src/vine.cpp:412–417`; `sink4.cpp:1276–1290,460–470` | `u,v` 16n + inside `Copula::fit`: `pu,pv` 16n + `start/order/fill` 24n ≈ **56n B per fitting thread** | only in `fit_structures` path; `select` uses RankBins (`vine.cpp:833–834,937–941`) |
| sink4 `Scratch` thread-local | `cpp/src/sink4.cpp:519–522` | ~1.3 MB per thread that ever fits sink4; never freed | ~5 MiB at 4 threads, ~21 MiB at 16 threads retained |
| `RankBins` (sink4 in `select`) | `cpp/src/sink4.cpp:952–960`, `vine.cpp:834` | 4×n bytes once (0.4 MB at n=1e5) | good path; `fit_structures` does not use it |
| Candidate `val_out` + final `losses` | `cpp/src/vine.cpp:1132`, `1434,1462–1464` | each M×n_val×8 B; both live during transpose at end | 20 MB+20 MB at M=100, n_val=25k; duplicate at end |
| Python split/candidates/plans/keys | `src/atomvine/_search.py:231–260`; `_structure.py:105–138,235–247` | split copies n×d×8; losses n_val×M×8; plans/keys Python lists/frozensets (measured table 1.6) | ~40 MB at d=20,n=1e5,M=100; temporary keys/plans 6.6 MiB |
| Python `_da_mcs_marg` temporaries | `src/atomvine/_search.py:31–69` | `L` view no copy; per-candidate `delta` n_val×8 + square temp | ~0.4 MB transient at n_val=25k, M=100; negligible |
| `FixedPlan`/candidate structures | `cpp/src/vine.cpp:268–330,1072–1074` | per-edge conditioning vectors for all M plans; Python plans 2.6 MB at d=20,M=100 | ~1–4 MB total; not dominant |

---

## 3. Ranked findings and proposals

Ranking is by expected peak-memory reduction on the target grid (`d≤20`, `n≤1e5`,
`M≤100`) with implementation risk noted. Findings 1–4 are the substantial ones; finding
3 is the best immediate low-risk win because it applies to every fit/search, including
tiny `n=1k`.

### Finding 1 — `fit_structures` keeps per-unique-group training and validation state for all M candidates at once (up to multi-GB projected)

**What/why.** In `Vinecop::fit_structures` (`cpp/src/vine.cpp:1135–1431`), every unique
recursive edge group across all `M` candidate structures owns:
`rk1/rk2` (2×`n_train` int = up to 8 `n_train` B), `v1/v2/z1/z2` (4×`n_val` double =
32 `n_val` B), and `loss` (`n_val` double = 8 `n_val` B). `prev_groups` and `groups`
double-buffer entire levels (`:1135,:1161,:1429`), so the active set is roughly two
levels of unique groups. At `n=1e5` (train 75k, val 25k), a single group needing both
directions is `2×300,000 + 4×200,000 + 200,000 = 1.6 MB`; d=20, M=100 has up to ~1,800
unique groups at level 1 alone (~2.7 GiB for one level, more for prev+cur). Even M=10
measured 489.3 MiB of transient memory at d=20,n=1e5 (peak 699.6 MiB vs clean
210.4 MiB; see table: peak-data 643.6, clean-data 154.3); direct
validation on/off showed validation columns alone add **277.6 MiB** at d=20,n=1e5,M=10
and **91.3 MiB** at d=10,n=1e5,M=10. At d=20,n=1e4,M=100, peak is 716.1 MiB versus
clean-data 216.9 MiB (458 MiB transient). This is the dominant scaling term in random
search, and it grows linearly in M and n; default `M=100` at d=20,n=1e5 projects to
~4–5 GiB.

**Proposal 1a (biggest asymptotic win, medium-high risk): chunk candidate fits.**
Process candidates in chunks of `C` (8 or 16) in `fit_structures`, or equivalent
internal `fit_structures_best` entry point:
- For each chunk, run the existing level-synchronous dedup/fit/validate loop; at the end
  of the chunk keep only per-candidate `val_out` (or directly write into the final
  `(n_val, M)` loss matrix), fit counts/summaries, and the winning candidate's edge
  states (if needed); free all `GroupState`, `prev_groups`, and intermediate fitted
  vines.
- Share a compact tree-1 cache across chunks (only parameters/loglik/edf; no Hessian),
  since tree-1 pairs are exactly reusable; optionally a compact tree-2 cache for small
  d. Design note `docs/design/structure-search.md` §2.5–2.6 already documents this
  sharing model.
- Expected: group state scales `O(C*d*(n_train+n_val))` instead of `O(M*d*(...))`:
  at M=100, C=8 saves ~92% of the transient group memory (~4 GiB→~350 MB at
  d=20,n=1e5; ~458 MiB→~40 MB at d=20,n=1e4). At M=20,C=8 saves ~60%.
- Risks: loses tree-2+ unique-edge dedup across chunks (tree-2 sharing is small for
  d≥10 anyway, per design note); more code paths/thread scheduling; keep bitwise
  candidate results by preserving per-candidate fit order or proving independence.
- Validation: compare `losses`, best index, `fit_stats` bitwise against the single-batch
  path on `tests/test_structure.py` cases, multiple seeds/thread counts; add memory
  assertions with this reproducer; check `trunc_lvl` cases.

**Proposal 1b (immediate, medium risk): shrink per-group validation/training state.**
Even without chunking:
- Drop stored `z1/z2` normal scores from `GroupState`; `v1/v2` are the source of truth
  and `PairCopula::score_batch(v)` is deterministic SIMD code. Recompute scores from
  `v1/v2` into thread-local scratch (`2×n_val` doubles per active worker, 0.4 MB at
  n_val=25k) when a child group needs them. Removes **2 of 5** per-group validation
  arrays (~40% of validation buffer state): measured ~111 MiB of the 277.6 MiB
  validation delta at d=20,n=1e5,M=10; projected ~1.1 GiB at M=100 (plus similar at
  d=10,n=1e5).
- Stream `loss` accumulation in chunks or per group immediately into candidate
  `val_out` (e.g. validation loop over chunks of groups, then scalar/serial add to each
  occurrence or per-candidate parallel reduce) instead of holding `loss[n_val]` for
  every group: removes 1 of 5 arrays (~20%, ~55 MiB at d=20,n=1e5,M=10; ~550 MiB at
  M=100). Together with `z` removal, validation state drops ~60%.
- Risks: recomputing scores adds O(n_val) work per edge (small relative to Newton
  fit); concurrent accumulation must avoid races; keep exact float result (bitwise
  identical if same `score_batch`/order). Validate `tests/test_structure.py` batch-vs-
  fixed equality and validation loss equality.

**Proposal 1c (tiny, low risk): avoid holding both `cands[m].val_out` and
`result.losses`.** At `cpp/src/vine.cpp:1434`, the final `(n_val × M)` losses matrix is
allocated while each `Candidate::val_out` still exists. Transpose directly into a
single allocation or move/free per-candidate vectors as rows are filled; saves up to
`n_val*M*8` bytes at the final copy (20 MB at n_val=25k, M=100), though this is small
compared to 1a/1b.

### Finding 2 — All M candidate vines (and copied 21.6 KiB Hessians/FitInfo) are retained even when only the winner is used

**What/why.** `PairCopula::fit_impl` always computes and stores the 52×52 Hessian
(`cpp/src/pair.cpp:473–539`, field `pair.hpp:456`) and a shared `FitInfo` (~1.3 KiB)
even when the copula is an internal selection candidate. Copying a `PairCopula` copies
the entire Hessian (`pair.cpp:582–601`). `fit_structures` copies each fitted edge into
every candidate occurrence (`vine.cpp:1414`), stores all M `Candidate` trees
(`vine.cpp:1129–1133,1433–1465`), and the nanobind binding materializes a Python list
of all M `_core.Vinecop`s (`src/atomvine/_core.cpp:512–522`). `select_structure` then
uses only `fitted_core[best_idx]` when `refit=False`, and **none** of them when
`refit=True` (the default, which refits `best` from `u` at `src/atomvine/_search.py:270–273`).
Measured cost per added candidate at d=10, n=10k, trunc_lvl=1 (no tables, 9 fitted
tree-1 edges + 36 independence edges) is **~234 KiB peak per candidate**; dense
loglik search at d=10,n=10k,M=100 peaks at 491.8 MiB vs sparse AIC 422.8 MiB (+69 MiB
for extra Hessian copies and all-edge group/table activity). Theoretical Hessian copy
cost is `M * E * 21,632 B`: 97 MiB at d=10, M=100 all edges fitted; ~411 MiB at d=20,
M=100 + ~22 MiB unique `FitInfo`; even sparse AR(1) d=20 M=100 has 19 non-indep edges
per candidate → ~41 MiB Hessian copies. Independence edges also retain a 52-double
theta vector (`416 B` + `PairCopula`/vector overhead ≈0.5 KiB).

**Proposal 2 (medium risk): strip bulk candidate fit metadata and avoid retaining all
M vines.**
- Add an internal `fit_structures` mode (used by `select_structure`) that returns only
  the loss matrix and winner index/vine. Keep the existing public binding behavior
  intact for callers/tests that expect all M vines (or add an optional flag).
- Add a fit option (or internal variant) to not store `hessian_`/`FitInfo` for bulk
  candidate edges. `edf` still requires the Hessian during the fit, but `hess_out` can
  be discarded after `edf` is computed (`pair.cpp:473–539`); candidate selection only
  needs `theta_`, `A_`, `edf_`, `mean_loglik()`, family and sink4 state. If the caller
  asks for a best vine's pair Hessian, recompute the winner's edges or retain them only
  for the winning candidate (one extra refit of the winner on the training split when
  `refit=False` is cheap relative to M candidates).
- Expected: per candidate edge drops from ~22.3 KiB (theta+copy Hessian+object) to
  ~0.5–0.7 KiB; eliminates ~40–410 MiB of Hessian copies, ~1.3 KiB × unique fits
  FitInfo (4–22 MiB), and all edge/Hessian storage for rejected candidates. For the
  default `refit=True`, combined with returning only the winner, essentially all
  candidate tree memory disappears (beyond compact per-level edge state for loss).
- Risks: public `get_pair_copula(...).hessian`, `.fit_info`, `Vinecop.to_dict()` for
  fitted edges currently expose Hessian/FitInfo; changing defaults for
  `Vinecop.from_data` or `_core.Vinecop.fit_structures` could break API/tests
  (`tests/test_laplace.py`, `tests/test_vinecop_sink4.py`). Mitigate by applying the
  strip only in the internal search path and keeping public defaults; if `select_structure(refit=False)`
  returns a vine, either refit the winning structure on training data once or
  document/restore the fit metadata.
- Validation: `tests/test_structure.py` (`test_batch_fit_matches_fixed_select`,
  `test_batch_fit_mixed_structures_matches_fixed_select`,
  `test_batch_fit_sink4_matches_fixed_select`, `test_select_structure_refit_false`),
  plus loss/best-index bitwise comparison and a memory check for dense `loglik`
  selection.

### Finding 3 — Global h-table block pool retains up to 192 MiB forever; `fit_structures` batches up to 64 copulas live

**What/why.** `AlignedVector::BlockPool` (`cpp/include/atomvine/pair.hpp:225–274`) caches
released h-table blocks by exact size up to `POOL_CAP = 192 << 20` (`:237`) and never
trims. Every released `PairCopula::Tables` (`pair.hpp:420–431`) goes back to this pool
(`release_tables` at `hfunc.cpp:753–762`). Measured:
- deleting one 2-direction copula leaves its 4.61 MiB tables resident;
- a single d=10 selection leaves 41.5 MiB (9×2 dirs) resident, d=20 leaves 87.6 MiB
  (19×2 dirs) — measured from `clean-data` 77.2 and 123.6 MiB minus static 34.8;
- searches leave ~146–192 MiB of pool resident (e.g. d=10,n=10k,M=20 clean−data 186.0
  = static 34.8 + ~151 pool; d=20,n=10k,M=100 clean−data 216.9 = static 34.8 + ~182
  pool; dense d=10,M=50 clean−data 231.2 = static 34.8 + ~192 cap).
In addition, `fit_structures` builds tables in batches of 64 unique groups
(`cpp/src/vine.cpp:1273–1291`), and `prepare_many_dirs` allocates all `Tables` for the
batch before building (`cpp/src/hfunc.cpp:650–655`). With both directions requested,
that is up to `64×2×2.306 = 295 MiB` live at once, on top of the pool; measured
typical live/pool is ~150–192 MiB because direction flags often request one side.

**Proposal 3 (low risk, immediate): bound the pool and build batch.**
- Reduce `POOL_CAP` from 192 MiB to **16–32 MiB** (or make it configurable/trim after
  top-level selection/fit). Expected retained saving: up to `192-32 = 160 MiB`
  permanently after a search, and `192-32 = 160 MiB` after a dense fit; 41.5→~? for d10
  single fit only if all released blocks exceed cap (single d10 fit releases41.5, cap32
  frees ~9.5 MiB; d20 single fit releases87.6, cap32 saves ~55 MiB). For typical
  `select_structure` at d=10/20 this alone cuts reported `clean-data` from ~180–192 to
  ~35+32 = ~67 MiB.
- Reduce `fit_structures` `batch_size` from 64 to **8–16** (or make it adaptive to
  `num_threads`/memory budget): at 16, live table allocations are at most
  `16×2×2.306 = 73.8 MiB` vs up to 295 MiB, a worst-case peak saving of ~221 MiB; in
  observed typical searches (`~1 direction/group` per batch) live tables drop from
  ~150 MiB to ~37–74 MiB, saving ~80–110 MiB peak. `prepare_many_dirs` still shares
  the same atom grid within a 16-copula batch, so grid reuse is preserved.
- Risks: low-medium performance: smaller batches reduce atom-grid reuse and increase
  allocator churn; more `operator new`/page faults if cap rejects blocks. Measure
  `benchmarks/core_opt.py --skip-pairs` / `benchmarks/structure_search.py`
  wall/CPU times; `table_dir1_s` is ~1.4–1.5 ms per direction in the baseline, so a
  small a batch-size change should be acceptable. Keep pool lock behavior thread-safe.
- Validation: `tests/test_core_optimizations.py`, `tests/test_structure.py`, h-table
  accuracy tests; measure RSS with this script before/after and check `MAXRSS` at
  d=10/20, d=10 M=20/50, dense loglik; verify no slowdown >~10% on `structure_search.py --configs 10:10000:50`.

### Finding 4 — Validation buffers add ~40% to peak at large n; per-group duplicate `z` and `loss` are 60% of their bytes

This is the measurement detail behind Finding 1b, called out separately because its
savings are large even before chunking:

| Comparison | val peak | no-val peak | validation delta | share of val peak |
|---|---:|---:|---:|---:|
| d=10, n=10k, M=20 | 262.6 | 244.9 | +17.7 MiB | 6.7% |
| d=20, n=10k, M=10 | 214.0 | 191.3 | +22.7 MiB | 10.6% |
| d=10, n=100k, M=10 | 408.1 | 316.7 | +91.3 MiB | 22.4% |
| d=20, n=100k, M=10 | 699.6 | 422.1 | +277.6 MiB | 39.7% |

Per-group validation state is 5 arrays (`v1,v2,z1,z2,loss`), all `n_val` doubles, with
`z` = 40% and `loss` = 20% of the bytes. Proposal 1b removes 60% of that state and
scales linearly with M; combined with 1a chunking the remaining validation state is
bounded by the chunk size.

**Proposal 4 (medium risk): recompute normal scores and stream losses** — details and
expected bytes are in Proposal 1b above. Also note `root_v/root_z` and
`val_out/losses` copies are comparatively small; no need to alter them beyond the
final-transpose fix.

### Finding 5 — `fit_structures` sink4 path re-ranks already-grid pseudo-observations and allocates ~56n B/thread per fit

**What/why.** `Vinecop::select` (used by `from_data`) constructs `sink4::RankBins(n)`
once (`cpp/src/vine.cpp:833–834`), bins ranks with `counts`, calls `fit_counts`
(`:937–941`) and scores with `loglik_ranks` (`:945`). In contrast, `fit_one_edge`
(`cpp/src/vine.cpp:411–417`) — used by every unique edge in `fit_structures` when
sink4 is allowed — allocates `u(n),v(n)` and calls `sink4::Copula::fit(u,v,n,s4set)`.
That fit in turn allocates `pu,pv` and its bucket-sort arrays `start/order/fill`
(`cpp/src/sink4.cpp:1276–1290,460–470`) and redoes a rank transform even though `u_of[ra]`
is already `(rank+1)/(n+1)`. Buffers per active fitting thread:
`u,v` 16n + `pu,pv` 16n + bucket arrays 24n ≈ **56n B** (4.2 MB at n_train=75k).
Measured `core_d4_n100000_M1_t4_sink4_loglik` peak 60.0 MiB at t=1 →70.6 MiB at t=4
(+10.6 MiB for 3 extra fitting threads; plus 1.3 MiB `Scratch` per worker). In mixed
search all-atoms8/AIC cases still pay this cost transiently for every edge where sink4
is fitted (mixed loglik d=8 M=20 peak 282.0 vs atoms8-only 275.4, +6.6 MiB even though
atoms8 wins).

**Proposal 5 (low-medium risk): use the existing `RankBins`/`fit_counts` path in
`fit_structures` too.**
- Create one shared `sink4::RankBins(n)` in `fit_structures` when `ctl.family_sink4`
  (4n bytes total: 0.4 MB at n=1e5) and a per-active-thread `N[61×61]` int64 buffer
  (29.8 kB/thread), mirroring `select`.
- Replace `u/v` materialization with `sink4_bins->counts(ra, rb, n, N)` +
  `sink4::Copula::fit_counts(N, s4set)` and use `loglik_ranks(ra,rb,u_of,n)` for the
  exact log-likelihood (same as `select`). Avoids `std::vector<double> u(n),v(n)`.
- Expected savings: ~56n B/thread minus 30 kB counts and 4n shared -> ~4.2 MB per
  active thread at n=1e5: ~17 MB at 4 threads, ~67 MB at 16 threads transient; plus
  removes O(n) rank sorting per sink4 fit (large CPU win). Memory floor in `fit_structures`
  also avoids `Model::get()` if the zero-`PairCopula` construction at `vine.cpp:403,429`
  is made lazy for sink4-only paths (~2.5 MiB static Model).
- Risks: must preserve exact fit/scoring results (same `sink4::Copula` state);
  `fit_counts` is already the reference path used by `select` and
  `test_batch_fit_sink4_matches_fixed_select`; check invalid-input behavior and
  `s4set.rank` semantics (`fit_counts` implies ranks are exact grid values).
- Validation: run `test_batch_fit_sink4_matches_fixed_select`,
  `test_select_structure_sink4_family`, mixed tests; compare `to_dict`/fit_stats
  bitwise between old/new; memory script sink4 cases.

### Finding 6 — Persistent thread-local scratch retains `40n` bytes per worker (`BatchScratch`) plus per-worker `cholesky`/sink4 scratch

**What/why.**
- `BatchScratch` (`cpp/src/vine.cpp:201–215`) holds `a,b,za,zb,lp` each `n` doubles,
  grows on first use, never shrinks; each thread that runs `transform_ranks_batch` or
  validation `logpdf_z_batch` retains 40n B. At n=1e5 that is 4 MB/thread; 16 threads
  can retain up to 64 MB. Measured retained `clean-data` at d=10,n=1e5: t=4 94.7 MiB,
  t=16 117.4 MiB (+22.7 MiB for extra active threads); peak difference t=16 vs t=4 is
  +41.8 MiB (including concurrent rank/h transform buffers).
- `radix_rank` allocates 16n B `key+buf` per call (`vine.cpp:177–199`), and transform
  tasks allocate `h1,h2` 16n B per active edge (`:586,:1026,:1346–1348`), causing
  transient peaks on top of the persistent scratch.
- `kernels_avx2.cpp:528–536,594–600` retains 65 kB + 21 kB per thread (~86 kB) that
  fits; `sink4.cpp:519–522` retains ~1.3 MB per thread that ever fits sink4 (~5 MB at
  4 threads, ~21 MB at 16); `hpfunc.cpp:1303` exact-panel scratch is small and only
  used on exact g/h paths.
- WorkerPool itself spawns up to min(hw,64)-1 threads once (`vine.cpp:78–85`); their
  default stacks reserve ~8 MiB virtual each (not resident), so RSS impact is the
  scratch above, not thread creation.

**Proposal 6 (low-medium risk): trim scratch at top-level operation end and reuse
rank scratch.**
- Add an explicit `BatchScratch::shrink()` / `release()` and call it on worker threads
  after top-level `Vinecop::select`/`fit_structures` returns, or make the scratch
  scope-local to the operation with a small reusable pool; add `shrink()` for
  `sink4::Scratch` similarly (or free when no sink4 fits are active). Expected retained
  saving: up to ~16 MiB at 4 threads/64 MiB at 16 threads for BatchScratch at n=1e5;
  up to ~21 MiB for sink4 Scratch at 16 threads; ~0.4 MiB/thread for cholesky buffers.
- Reuse a thread-local `radix_rank` key/buf workspace (or allocate inside a
  per-operation arena) to avoid per-call allocations/fragmentation; peak concurrent
  `radix` memory remains unless scratch is bounded by active workers, but reduces
  allocator churn and retained arena slack. Do not retain extra `h1/h2` buffers
  unnecessarily; they can share the same workspace or be scoped.
- Risks: freeing scratch between repeated small fits adds allocation cost; keep
  persistent pool configurable / only shrink at public API boundaries, not inside
  per-tree loops. Thread-local destruction only runs at thread exit; call explicit
  shrink from the job caller/worker after job completes.
- Validation: RSS `clean-data` t=4/16 n=1e5 before/after; `test_structure.py` and
  thread-invariance tests; repeated-call perf check to ensure shrink policy does not
  regress `structure_search.py` materially.

### Finding 7 — sink4 edge state itself is ~217 KiB, dominated by derived tables kept for every candidate edge

**What/why.** `sink4::State` (`cpp/src/sink4.cpp:980–1018`) stores `FitResult` (~32 kB,
including `P` 61²×8 = 29.8 kB) plus four derived grids (`Dt[2]`, `cum[2]`, `Icum`, `Id`,
~190 kB) per fitted sink4 edge. Shared copies are cheap (`shared_ptr`), but each unique
fitted edge retains its own state; measured d=8,n=2k,M=20 all-sink4 search peaks at
146.5 MiB vs clean-data 10.9 MiB, i.e. ~96 MiB for ~448 unique sink4 groups. At d=20,
M=100 dense all-sink4, ~17k unique groups ×217 KiB ≈3.7 GiB (much of which remains in
candidate vines until result destruction).

**Proposal 7 (low-medium risk): trim `State` retained per edge and combine with
Proposal 2/1a.**
- Drop `FitResult::P` (`29.8 kB`) from `State` after `build()` and store the scalar
  `margin_error` needed by `margin_error()` (compute at build time from P before
  discarding), or recompute/derive P from `Dt` on demand. This saves ~14% of every
  `sink4::State` (~4.2 MB per 100 unique edges; ~500 MB projected at d=20,M=100 dense)
  without changing evaluation tables or results.
- Do not retain unique sink4 states for rejected candidates (Proposal 2) and chunk
  candidates (Proposal 1a); a sink4 candidate tree can keep only parameters/edf/loglik
  while fitting if its `State` is not needed for loss/transform? Note transform and
  validation of child levels need `s4` h-functions/logpdf only during the active
  level; candidate output needs it only for the winner. So this is naturally covered
  by chunking + best-only retention.
- Risks: `margin_error()` tests/round-trip values must stay identical; `State` layout
  is private. `to_dict`/from_dict uses parameters/scaling from `r.phi/a/b`, not `P`;
  preserve those. Validate `tests/test_sink4.py`, `tests/test_vinecop_sink4.py`,
  `test_batch_fit_sink4_matches_fixed_select`, and exact `margin_error()` values.

### Finding 8 — Python result/working payload is small except required outputs; a few low-value temporaries

Covered by table 1.6: losses (up to 20 MB at d=20,n=1e5,M=100), split copies (16 MB)
and structures (0.34 MB) are required/inevitable in the current API; `keys` (4.17 MB)
and `plans` (2.61 MB) are temporary during candidate construction/fitting. Minor
possible optimizations (low priority):
- `keys` can be stored as compact fixed-size integer keys/hashes instead of nested
  tuples/frozensets (saves ~4 MB at d=20,M=100, zero effect at n large).
- `plans` could be built one candidate at a time or as compact arrays in C++ after
  validating structures; saves ~2.6 MB transient at d=20,M=100.
- `u_train`/`u_val` copy could be avoided only by passing gather indices into C++
  (saves 16 MB at d=20,n=1e5 but adds API/C++ changes and random-access gather);
  16 MB is small compared to C++ group state at the same size. `perm` could be int32
  (saves 0.4 MB); not worth it.
- `select_structure`’s `refit=True` vs `refit=False` and `mcs_alpha=None` measured
  identical peak within noise; do not spend effort there.

### Optional/related: avoid `Model::get()` static init in zero-`PairCopula` path

`fit_one_edge` constructs `PairCopula(std::vector<double>(Model::get().PF,0.0),0.0)`
unconditionally at `cpp/src/vine.cpp:403` (and resets it at `:429` when sink4 wins).
This initializes the ~1.7 MiB ATOMS8 `Model` even for sink4-only selection and adds
short-lived 52-double vectors for every candidate edge; replacing with a parameterless
default/independence constructor or lazy `Model::get()` saves ~2 MiB static and small
per-edge allocations (low risk; overlaps core-fit-tables finding #6 there).

---

## 4. Already near-optimal / not worth changing

- **Fixed matrix vs Dissmann candidate count.** Fixed-structure fits use 55–100% fewer
  candidate fits (e.g. 45 vs 81 at d=10, 190 vs 361 at d=20), yet measured peak/clean
  RSS is identical within 1–3 MiB (table 1.2). Do not optimize candidate fit
  enumeration for memory; fix the shared table/scratch/group state.
- **Per-tree table release in `select` (`vine.cpp:1045`) and direction-masked
  `prepare_many_dirs` in `fit_structures` (`vine.cpp:560–584,1289–1291`).** Both
  correctly avoid keeping all trees' h-tables and only build directions needed next;
  already saves ~40–50% of table memory versus building both directions for every
  edge. Keep this; only pool sizing/batch sizing need changing.
- **`fit_structures` unique recursive edge dedup (`vine.cpp:1164–1205`) and validation
  reuse per unique group.** This is a major time win and does not itself duplicate
  stored validation/training state beyond the group fields; chunking or dropping `z`/loss
  should preserve it within a chunk.
- **Final `losses` array + structure list.** `losses` is required float64 output (MCS
  uses every row/candidate); `np.ascontiguousarray(losses, dtype=float64)` is a no-op
  copy-wise; `keys`/`plans`/`perm` are small compared to C++ search working memory at
  n large. Do not trade output dtype/API for small savings.
- **MCS implementation (`_search.py:23–69`).** O(n_val M) with a single temporary delta
  vector per candidate (0.2–0.4 MB at n_val=25k); `mcs_alpha=None` vs 0.05 had no
  measurable memory difference. Already near-optimal.
- **`trunc_lvl=1` fast path.** No h-transforms means no grid/table cost: measured
  52.4 MiB peak vs 267.6 MiB full at d=10,n=10k,M=20. This is inherent and useful as a
  user-facing memory knob; `trunc_lvl≥2` does not reduce peak proportionally because
  the first transform's tables/pool dominate. No code change needed for trunc1;
  document that trunc2+ does not sharply lower peak until table pool/batch is fixed.
- **Holdout split copies and Python `as_unit_array`.** Input validation and contiguous
  `u_train`/`u_val` are required by the current C++ signature; copying one `n*d*8` array
  is the minimum without a gather API. At d=10 n=1e5 this is 0.8 MiB; at d=20 n=1e5
  16 MiB, small versus the C++ search working set. Leave unless a gather API is added
  for other reasons.
- **Persistent worker pool thread count / virtual stacks.** The pool avoids repeated
  thread creation (`vine.cpp:35–142`) and its resident cost is captured by the
  thread-local scratch findings; reserved virtual stacks (~15×8 MiB) are not RSS and
  are not a practical memory concern for this scope.
- **`Vinecop::select` per-candidate `fitted` Hessians (single selection).** At d=20
  tree-1 there are at most 190 candidate `VineEdge`s ×~22.5 kB ≈4.3 MiB, small versus
  the 87.6 MiB tree-0 h-table pool and 34.8 MiB static grid; stripping Hessians from
  all candidate fits in `select` is lower priority than doing it for `fit_structures`
  where M multiplies the count. (Separate from final-vine Hessian retention, which is
  ~4.3 MiB at d=20 and user-visible via `Bicop.hessian`/`to_dict`.)
- **Global `sink4::FitControls` / `RankBins` in `select` (`vine.cpp:833–834`).** The
  `select` sink4 path already uses the compact rank-bin path; only `fit_structures`
  missed it (Finding 5).
