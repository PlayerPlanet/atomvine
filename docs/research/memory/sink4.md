# sink4 pair copula and mixed-family vine — memory profile (v0.3.0)

Started on branch `v03/memory-profile` at `b13e397` (base `origin/v0.3.0`), editable
install, `avx2` kernels, 16 hardware threads, Linux x86-64.  Other research agents were
running on the same host, so wall times are only incidental; all numbers below are memory
measurements taken in fresh subprocesses.

Reproducer: [`benchmarks/memory/sink4.py`](../../../benchmarks/memory/sink4.py).  Each case runs
in a new Python process via `/usr/bin/time -v`; the worker additionally records
`/proc/self/statm` RSS before/after, `VmHWM`, and a 0.5 ms sampling-thread RSS peak during the
call.  `--case sizes` prints the exact C++ struct sizes derived from the declarations.

Commands used (from the repo root; all can be rerun independently):

```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python
$PY benchmarks/memory/sink4.py --driver basics
$PY benchmarks/memory/sink4.py --driver pair_fit
$PY benchmarks/memory/sink4.py --driver eval
$PY benchmarks/memory/sink4.py --driver vine
$PY benchmarks/memory/sink4.py --driver vine_eval
$PY benchmarks/memory/sink4.py --driver vine_dict
$PY benchmarks/memory/sink4.py --driver vine_rosenblatt
# individual isolated case, e.g.:
/usr/bin/time -v $PY benchmarks/memory/sink4.py --case pair_fit --n 500000 --auto 0
```

Page-granular RSS varies by a few 100 KiB between runs (allocator state, parallel load).
Relative deltas of several MiB are repeatable; the exact byte figures are 4 KiB-page rounded
where they come from RSS and exact where they come from the struct arithmetic.

---

## 1. Baseline memory metrics

### 1.1 C++ structural sizes (`--case sizes`)

| object | bytes | where |
|---|---:|---|
| `Grid` (incl. 16 384-entry LUT = 32 768 B) | 35 728 | `cpp/src/sink4.cpp:69-128` |
| `Basis` (static, once per process) | 444 912 | `cpp/src/sink4.cpp:131-333` |
| `SinkWork` (one inside `Scratch`) | 62 464 | `cpp/src/sink4.cpp:370-373` |
| `FitResult` (phi, P, a, b, metadata) | 32 024 | `cpp/src/sink4.cpp:493-500` |
| `State` (embedded `FitResult` + evaluation tables) | 222 544 | `cpp/src/sink4.cpp:980-986` |
| `Scratch` (one per fitting thread, `thread_local`) | 1 635 048 | `cpp/src/sink4.cpp:502-521` |
| 6 auto-candidate `FitResult`s on heap | 192 144 | `cpp/src/sink4.cpp:1220-1229` |
| `State` without `Dt[1]` + `cum[1]` + `P` (proposal P1a) | 129 272 | analysis below |
| `State` also without `Icum` (proposal P1b) | 97 520 | analysis below |

`State` breakdown: `FitResult` 32 024 B (`P` alone is 29 768 B), `Dt[2]` 63 504 B,
`cum[2]` 63 504 B, `Icum` 31 752 B, `Id` 31 752 B.  `Dt[1]` and `cum[1]` are exact
transposes/aliases of data already in `Dt[0]` / `Id` (verified algebraically and numerically
in the report derivation; the exact bit pattern matches because the trapezoid operations are
performed in the same order).

### 1.2 Process baseline, instances and pair serialisation

| measurement | worker RSS / max RSS | note |
|---|---|---|
| import `atomvine.experimental` | RSS 33 087 488 B; `/usr/bin/time` 32 324 Kib | no sink4 tables yet |
| first `Sink4Bicop()` (independence) | RSS +1 085 440 B (1.04 MiB); max RSS +772 Kib | allocates static `Basis` + shared independence `State`, plus one-time Sinkhorn temporaries |
| 100 more `Sink4Bicop()` | RSS +12 288 B total | all share the static independence state |
| 100 retained `Sink4Bicop.from_dict` states | RSS 34 160 640 → 56 786 944 B (`+22 626 304 B` = 21.58 MiB) | **226 263 B / state** empirical vs 222 544 B theoretical; includes malloc/page overhead |
| `Sink4Bicop.to_dict` (fitted pair) | deep Python size 10 141 B; JSON 6 396 B | 152 parameters + 122 scaling floats as Python objects |
| `json.loads` + `Sink4Bicop.from_dict` | `tracemalloc` peak 19 759 B | transient Python lists; persistent state remains the 226 KB core object |

### 1.3 Pair fit peaks (fresh process, fixed-penalty vs automatic)

Worker constructs `Basis`/independence first, then times one `Sink4Bicop.from_data` on
`n × 2` uniform random data (uses the rank path).  `Δpeak` = sampling-thread peak minus
`rss_before`; `/usr/bin/time` max RSS is the whole process peak.

| n | auto | Δpeak (bytes / MiB) | Δ RSS after (MiB) | max RSS (KiB) |
|---:|---:|---:|---:|---:|
| 1 000 | 0 | 1 945 600 / 1.86 | 2.02 | 42 256 |
| 1 000 | 1 | 2 109 440 / 2.01 | 2.41 | 42 176 |
| 5 000 | 0 | 1 581 056 / 1.51 | 2.15 | 42 248 |
| 5 000 | 1 | 2 240 512 / 2.14 | 2.55 | 42 400 |
| 100 000 | 0 | 5 730 304 / 5.46 | 2.46 | 46 928 |
| 100 000 | 1 | 5 832 704 / 5.56 | 2.85 | 47 420 |
| 500 000 | 0 | 28 123 136 / 26.82 | 4.10 | 75 060 |
| 500 000 | 1 | 28 123 136 / 26.82 | 4.11 | 74 992 |

Binding/C++ rank-step attribution at `n = 500 000` (direct `_core.Sink4Copula.fit` with
`rank=True` vs `rank=False`):

| setting | Δpeak (bytes / MiB) | max RSS (KiB) |
|---|---:|---:|
| `rank=True` (default Python path) | 28 053 504 / 26.75 | 75 368 |
| `rank=False` (skips `pseudo_obs`) | 17 354 752 / 16.55 | 64 784 |
| difference (rank buffers) | 10.70 MB measured (24 B/obs theoretical) | 10 584 |

Repeated fits do not grow linearly: `pair_fit_repeated`, n=5 000, 10 sequential fits:
`rss_after_first ≈ 43.14 MB` vs `rss_after_repeated ≈ 43.36 MB`; holding 10 result objects
adds `2 007 040 B` (≈200.7 KB each because of heap reuse; clean measurement above is
226.3 KB).  The fixed overhead per fit at small n is the 1.635 MB `Scratch` plus
State/FitResult; at large n the 56 bytes/observation transient buffers dominate.

`fit_auto` adds a small transient over fixed: 6 heap `FitResult`s (192 144 B), exact
verification copies (up to 32–64 KB), and 6–7 fresh `nu` vectors (29 768 B each).  Measured
auto-minus-fixed peaks were ~0.2–0.7 MB for n ≤ 5 000 and lost in allocator noise at
n ≥ 100 000.

### 1.4 Pair evaluation and simulation

| case | n | ΔRSS after | Δpeak / peak RSS | max RSS (KiB) | output bytes |
|---|---:|---:|---:|---:|---:|
| `logpdf` | 1 000 000 | +8 241 152 B (7.86 MiB) | peak 65 081 344 (out 8 MB) | 63 116 | 8 000 000 |
| `loglik` | 1 000 000 | +233 472 B | **Δpeak +8 110 080 B** (8.11 MB) | 63 412 | 0 (scalar) |
| `loglik` | 200 000 | +233 472 B | Δpeak 1 708 032 B (1.71 MB) | 44 604 | 0 |
| `simulate` | 1 000 000 | +16 171 008 B (15.42 MiB, final array) | **Δpeak 40 050 688 B (38.20 MiB)** | 78 816 | 16 000 000 |

`loglik` in `src/atomvine/experimental/_sink4.py:247-249` computes
`np.sum(self.logpdf(u))`, so it allocates the full `n`-vector and throws it away.
`simulate` (`_sink4.py:260-267`) keeps `w` (16 MB), `u2` (8 MB), and `np.column_stack`
output (16 MB) live at once → 40 bytes/obs peak for a 16-byte/row result.

### 1.5 Vine fitting / selection (mixture data, n = 2 000 unless noted)

Data are 2-component AR(±0.8) Gaussian-mixture pseudo-observations; `families` are the
retained edges of the returned vine.

| case | family set | threads | ΔRSS after (MiB) | Δpeak (MiB) | max RSS (KiB) | families / fits |
|---|---|---:|---:|---:|---:|---|
| fixed matrix d=8 | sink4 | 1 | 8.16 | 8.45 | 49 284 | sink4 13, indep 15 / 28 |
| select d=8 | sink4 | 1 | 10.78 | 10.65 | 51 420 | sink4 13, indep 15 / 56 |
| select d=8 | mixed | 1 | 10.99 | 10.86 | 51 868 | sink4 13, indep 15 / 112 |
| fixed matrix d=8 | sink4 | 16 | 21.78 | 21.65 | 61 708 | 13 sink4, 15 indep / 28 |
| select d=8 | sink4 | 16 | **43.29** | 43.16 | 83 980 | 13 sink4, 15 indep / 56 |
| select d=8 | mixed | 16 | **45.72** | 45.59 | 86 476 | 13 sink4, 15 indep / 112 |
| select d=8, criterion=loglik | mixed | 1 | **65.46** | 65.33 | 106 896 | **atoms8 27, sink4 1** / 114 |
| fixed matrix d=8 (Gauss data) | mixed | 1 | 7.07 | 7.71 | 48 256 | sink4 7, indep 21 / 56 |
| select d=10 | sink4 | 1 | 14.52 | 14.38 | 55 392 | 17 sink4, 28 indep / 89 |
| select d=10 | mixed | 1 | 14.71 | 14.56 | 55 356 | 17 sink4, 28 indep / 178 |

Key observations:
- Single-thread sink4 selection retains ~11 MB for a d=8, n=2 000 vine (final 13 sink4
  states ≈ 2.9 MB + 1.635 MB `Scratch` + allocator-retained candidate state heap).
- **Multithreading adds ~34 MB over single-thread for the same returned vine**: 15 worker
  threads each keep a 1.635 MB `thread_local Scratch` (24.5 MB), plus their per-thread glibc
  arenas/allocations (~0.6 MB/worker measured).  `threads=0` (the API default) selects all 16
  hardware threads, so this is the default path on a 16-core host.
- The mixture+`loglik` mixed run selects 27 ATOMS8 edges and 1 sink4 edge and retains
  ~68.6 MB of RSS after the call, mostly ATOMS8 h-tables + the global aligned `BlockPool`
  (see cross-family finding F3), not sink4 state.

### 1.6 Mixed/sink4 vine evaluation, serialization, sampling

Fixed structure d=8, n=1 000 model, evaluated on m=300 000 rows; sink4-only has 28 sink4
edges, mixed (criterion=loglik) has 7 sink4 + 21 ATOMS8 edges:

| evaluation | threads | ΔRSS after (MiB) | Δpeak (MiB) | max RSS (KiB) | output |
|---|---:|---:|---:|---:|---:|
| sink4-only `logpdf` | 1 | 2.59 | 3.03 | 72 940 | 2.4 MB |
| sink4-only `logpdf` | 16 | 17.36 | 17.80 | 87 328 | 2.4 MB |
| mixed `logpdf` | 1 | 67.10 | 67.48 | 194 048 | 2.4 MB |
| mixed `logpdf` | 16 | 84.15 | 84.53 | 211 616 | 2.4 MB |

Serialization and sink4-vine sampling:

| case | measurement |
|---|---:|
| `Vinecop.from_dict` sink4-only d=8, n=800, 28 sink4 edges | dict deep 282 410 B, JSON 183 161 B; RSS +6 082 560 B (**5.80 MiB**, ≈217 KB/edge); Python `tracemalloc` peak 30 065 B |
| `Vinecop.from_dict` mixed d=8, n=800, 7 sink4 edges | dict deep 2 010 104 B (ATOMS8 payload dominates), JSON 1 324 250 B; RSS +659 456 B; `tracemalloc` peak 122 321 B |
| `rosenblatt` sink4-only d=4, m=100 000 | Δpeak 12 066 816 B (11.51 MiB); `tracemalloc` peak 4 835 057 B; output 3.2 MB |
| `rosenblatt` sink4-only d=8, m=100 000 | **Δpeak 47 378 432 B (45.18 MiB)**; `tracemalloc` peak 8 113 073 B; output 6.4 MB |

The sink4 `rosenblatt`/`inverse_rosenblatt`/`simulate` path uses the Python `_Sampler`
reference walk (`_plans is None` when a vine has sink4 edges; `_vinecop.py:348-351,751-899`),
which memoizes full-length arrays for every conditioning node and does `column_stack` per
transform.  ATOMS8-only vines use the C++ slot plan.

---

## 2. Hot allocation map

| location | allocation | size / lifetime |
|---|---|---|
| `cpp/src/sink4.cpp:69-128`, `131-333`, `335-338` | static `Grid` + `Basis` | 35 728 + 444 912 B, once per process; `Basis` includes `B` (15 616 B) and `T` (3 072 B) used only during construction, and `EE`/`EET` (2 × 70 272 B transposes both used in `hessian`) |
| `cpp/src/sink4.cpp:1265-1268` | static independence `State` | 222 544 B once per process; `from_data` also calls `cls()` (`_sink4.py:142`) so this is created even if only fitting |
| `cpp/src/sink4.cpp:493-500` | `FitResult` | 32 024 B per fit / per stored state; `P` 29 768 B |
| `cpp/src/sink4.cpp:980-1148` | `State` persistent tables (`Dt[2]`, `cum[2]`, `Icum`, `Id`) | 190 520 B per sink4 copula instance + 32 024 B `FitResult` = 222 544 B; built in `State::build` (`988-1018`) |
| `cpp/src/sink4.cpp:1152-1158` | `make_state` | copies `FitResult` (32 KB), then fills 190 KB evaluation tables |
| `cpp/src/sink4.cpp:370-373`, `502-521` | `SinkWork`, `Scratch`, `thread_local` | 62 464 B + 1 635 048 B; **retained forever per worker thread** (`static thread_local unique_ptr`); 16 fitting threads = 26.2 MB theoretical |
| `cpp/src/sink4.cpp:579-727` | `Fitter::hessian` scratch fields | `Y` 8 784, `PF` 29 768, `C` 18 544, `Mm` 14 884, `ZT` 18 544, `PE+EP` 1 464 doubles; plus stack `ht/row/col/te` ≈8 KB |
| `cpp/src/sink4.cpp:886-929`, `512-513` | `edf` inverse | `Lc`, `Linv`, `Binv` are three separate 23 104-double buffers (554 KB total in `Scratch`); only one is live in each phase |
| `cpp/src/sink4.cpp:737` | `std::vector<double> nu(MM)` | 29 768 B heap allocation per `Fitter::run` (6–7 times per auto fit) |
| `cpp/src/sink4.cpp:1220-1258` | auto candidates | 6 heap `FitResult`s (192 144 B), `exact`/`best_res` copies (up to 64 KB), all including `P` even for screening |
| `cpp/src/sink4.cpp:1187-1199` | `from_sinkhorn` | `TE` 5.9 KB + `S` 29.8 KB + `ones` 0.5 KB + `SinkWork` 62.5 KB heap per call (≈99 KB transient) |
| `cpp/src/sink4.cpp:1305-1319` | `from_scaling` | `TE`+`S`+`K` 65.5 KB transient per call |
| `src/atomvine/_core.cpp:408-421` (`Sink4Copula.fit`) | `std::vector<double> a(n), b(n)` | **16n B** copied from interleaved `u` before calling C++ fit |
| `cpp/src/sink4.cpp:1270-1287` | `Copula::fit` | `pu(n)`, `pv(n)` = **16n B**; `N` 29 792 B |
| `cpp/src/sink4.cpp:459-476` | `pseudo_obs` | `start(n+1)`, `order(n)`, `fill(n-1)` = **24n B**; `std::stable_sort` may add a temporary bucket buffer for tied inputs (up to ~4n B) |
| `cpp/src/sink4.cpp:479-490`, `1284-1286` | `binned_counts` + counts | `N` 29 791 B; rank path total transient **56n B** (binding 16n + pu/pv 16n + pseudo 24n) |
| `cpp/src/sink4.cpp:952-963` | `RankBins(n)` | `4n` B (`idx0,idx1,wt0,wt1`), once per sink4 vine selection (`vine.cpp:833-834`) |
| `cpp/src/vine.cpp:399-433` | `fit_one_edge` sink4 branch | `u(n)`, `v(n)` = 16n B, then calls `Copula::fit` on pseudo-observations (another 40n B of rank buffers) — fixed-plan/structure-search path only; `select` avoids this via `RankBins::counts` (`vine.cpp:935-941`) |
| `cpp/src/vine.cpp:909-955` | `Vinecop::select` candidates | `std::vector<int64_t> N(M*M)` 29 792 B allocated per candidate task; every candidate's `VineEdge` holds a full `State` until MST selection completes; `fitted` has `d(d-1)/2` candidates in tree 0 |
| `cpp/src/vine.cpp:1327-1332` | `loglik_ranks` | zero allocation; scalar `pdf` on `State` tables |
| `cpp/src/vine.cpp:1021-1049` | sink4 next-tree h-transform | per selected edge `h1(n), h2(n)` (16n B) plus `u(n), v(n)` (16n B) = 32n B transient per parallel task |
| `cpp/src/vine.cpp:1470-1560` | `Vinecop::logpdf` per-block workspace | `cols(d)` and `next(tree.size())`, each `Col` has `v1/v2` of `k` doubles; block capped at 4096 (`1494-1498`), so ≈0.96 MB per thread for d=8, plus output m doubles |
| `cpp/src/vine.cpp:1474-1479`, `cpp/include/atomvine/pair.hpp:225-272,422-434` | mixed path ATOMS8 h-tables + `BlockPool` | each `Tables` direction is `257 × 1176 × 8 = 2 417 856 B` (4.61 MiB for both); freed blocks cached in a process-global pool up to 192 MiB |
| `src/atomvine/experimental/_sink4.py:247-249` | `loglik` | holds a temporary `n`-vector from `logpdf` (8n B) |
| `src/atomvine/experimental/_sink4.py:260-267` | `simulate` | `w` 16n B + `u2` 8n B + `column_stack` 16n B live simultaneously = **40n B peak** |
| `src/atomvine/experimental/_sink4.py:274-314`, `_vinecop.py:392-539` | dict/JSON round trip | ~10 141 B deep Python dict + ~6.4 KB JSON per sink4 pair; transient 20–30 KB on load |
| `src/atomvine/_vinecop.py:774-790, 866-900` | sink4 `_Sampler` rosenblatt/sampling | memo dict of full-length arrays; `column_stack` temporaries; `memo[key] = out` never released during call |

---

## 3. Top findings (ranked by expected savings and risk)

| rank | finding | expected savings | implementation risk | refs |
|---:|---|---|---|---|
| 1 | **Compact persistent `State`** (drop redundant `Dt[1]`/`cum[1]`, drop stored `P`) | **93 272 B (-41.9%) per sink4 edge**; optional drop `Icum` for **125 024 B (-56.2%)**; e.g., 6.2 MB → 3.6–2.7 MB for a 28-edge d=8 vine; scales with every candidate state/load | low–medium | `sink4.cpp:980-1018,1342` |
| 2 | **Thread-local `Scratch` + worker retention** (trim 1.635 MB scratch and reduce per-worker arena allocations) | **0.58–0.68 MB per fitting thread (35–41%)**; at 16 threads **~9–11 MB** directly, and measured total thread penalty is **+34 MB** for d=8 select (45.4 vs 11.3 MB RSS delta); default `num_threads=0` hits this | low–medium | `sink4.cpp:502-521,579-727,886-929` |
| 3 | **Mixed-family ATOMS8 table / `BlockPool` retention** (outside sink4.cpp but dominates mixed paths with sink4) | **~69 MB** retained after mixed loglik selection (27 ATOMS8 edges, d=8, n=2 000) and **+70 MB** during mixed `logpdf` at m=300k; 4.61 MiB per ATOMS8 edge for both directions | medium; coordinate with ATOMS8 owner | `pair.hpp:225-272,422-434`; `vine.cpp:1020,1045,1474-1479` |
| 4 | **Per-observation fit buffers** (`Sink4Copula.fit` binding copy + `pseudo_obs` `fill` + `Copula::fit` pu/pv) | **-24n B** (56n → 32n, **43%**) low-risk: 12 MB at n=500k, 24 MB at n=1M; direct rank→count path reaches ~20n B (**-36n B, 64%**): 18 MB / 36 MB | low for binding+`fill`; medium for direct rank/count | `_core.cpp:408-421`; `sink4.cpp:459-476,1270-1287`; `vine.cpp:399-433` |
| 5 | **`Sink4Bicop.simulate` in-place second column** | Python-only `-16n B` (peak 40n → 24n; **16 MB at n=1M**, 40% peak reduction); core in-place reaches 16n B (**-24n B, 60%**) | very low (Python); low (core) | `_sink4.py:260-267` |
| 6 | **Selection candidate full-state deferral / lightweight density state** | **~194 KB per rejected candidate**; tree 0 peak savings ~5 MB (d=8), ~9 MB (d=10), ~23 MB (d=16) | medium | `vine.cpp:909-955,941,945`; `sink4.cpp:980-1018` |
| 7 | **Bound `Vinecop::logpdf` per-block workspace** (block cap / needed directions / contiguous slots) | **10–15 MB at 16 threads, m=300k** (measured sink4 eval extra 18.2 MB; ~15.4 MB is block buffers) | low | `vine.cpp:1494-1559` |
| 8 | **Blockwise sink4 vine `_Sampler`** for rosenblatt/inverse/simulate | **~40 MB transient at d=8, m=100k** (45.2 MiB peak for 6.4 MB output); scales as O(d² n) today | medium | `_vinecop.py:751-900` |
| 9 | **Eliminate `loglik` n-vector temporaries** (`Sink4Bicop.loglik`, `Vinecop.loglik`) | **8n B**: 8.1 MB at n=1M pair, 2.4 MB at m=300k vine | low | `_sink4.py:247-249`; `_vinecop.py:210-211` |
| 10 | **Auto-screen allocation hygiene** (`nu` in scratch; omit `P` from non-final `FitResult`s; avoid extra copies; stack/thread-local `N`) | `nu` 30 KB/fit allocation churn; **179 KB** `P` per 6-candidate auto fit; 30 KB per candidate `N` in select; lowers per-thread arenas | low–medium | `sink4.cpp:737,1220-1258`; `vine.cpp:937` |
| 11 | **Structure-search/fixed-plan fit path reuses `RankBins`/`fit_counts`** (plus rank-batch eval for sink4 transforms) | removes 56n B transient per concurrent edge in `fit_structures` (5.6 MB/thread at n=100k) and 16n B/task in `select` transform | low–medium | `vine.cpp:399-433,510,1223,1026-1034` |

---

## 4. Proposals in detail

### P1 — Compact `State` (rank 1; low–medium risk)

**What/why.** `State` stores six padded 63×63 double tables plus `FitResult.P`, but two
tables are redundant and one only serves `margin_error()`:

- `Dt[1][i,j] = P[jj,ii]/(m_jj m_ii) = Dt[0][j,i]` exactly (`sink4.cpp:996-997`).
- `cum[1][i,j] = cumtrapz_j(Dt[1][i,:]) = Id[j,i]` exactly (`sink4.cpp:1000-1007` vs
  `1012-1017`).  Both operations accumulate the same `w[b]*(D0[b,i]+D0[b+1,i])/2` terms in
  the same order, so the values are bit-identical.
- `FitResult.P` (29 768 B) is only read in `State::build` and in `Copula::margin_error()`
  (`sink4.cpp:991,1342`).  Compute the scalar margin error before discarding `P`.

Rewrite `h(1, …)`, `hinv(1, …)`, and the `h2` branch of `eval_batch` to index `Dt[0]` and
`Id` with the swapped indices (both become contiguous row reads in the hot `eval_batch` path:
e.g. `d0 = (1-s)*Dt0[j*MP+i] + s*Dt0[j*MP+i+1]`, `c0 = (1-s)*Id[j*MP+i] + s*Id[j*MP+i+1]`).
`Icum` stays for O(1) `cdf` in P1a; P1b computes `cdf` from `cum[0]`/`Id` in O(M) (~61 terms)
or lazily constructs `Icum` on the first `cdf` call.

**Expected savings.**
- P1a: remove `Dt[1]` (31 752 B), `cum[1]` (31 752 B), `P` (29 768 B) = **93 272 B/state
  (41.9%)**, 222 544 → 129 272 B theoretical (~130 KB empirical vs 226 KB measured).
- P1b: also remove `Icum` (31 752 B) = **125 024 B/state (56.2%)**, 222 544 → 97 520 B
  theoretical (~100 KB empirical).
- Per-vine: 28 sink4 edges save 2.6–3.5 MB; 66 edges (d=12) save 6.2–8.3 MB; selection
  candidate peak saves the same per candidate alive (tree 0 at d=8: 28 states shrink from
  ~6.2 MB to ~3.6 MB with P1a or ~2.7 MB with P1b).

**Risks.** P1a changes only table lookups and keeps bit-exact arithmetic; `hinv(1)` binary
search over `Id[j*MP+i]` has stride `MP` per probe (6 probes per call) rather than contiguous
rows, so benchmark `hinv2`/`hfunc2` scalar speed.  P1b makes `cdf` O(M) unless lazy; keep P1a
if `cdf` speed matters.

**Validation.** Add a bit-exact check of `pdf/logpdf/hfunc1/hfunc2/hinv1/hinv2/cdf/eval_batch`
before/after on grid points (existing `tests/test_sink4.py::test_parity_fixed_penalty`,
`test_to_dict_round_trip` use `assert_array_equal` for pdf/hinv).  Check `margin_error`
property and `test_json_roundtrip_is_bit_exact` / `test_vinecop_sink4`; rerun
`benchmarks/memory/sink4.py --driver basics --driver vine_dict`.

### P2 — Shrink per-thread `Scratch` and stop worker arena bloat (rank 2; low–medium risk)

**What/why.** Every thread that fits a sink4 edge allocates a `thread_local Scratch` of
1 635 048 B and keeps it for process life (`sink4.cpp:502-521`).  With 16 worker threads
(WorkerPool default) this alone is 26.2 MB, and each worker also touches ~0.6 MB of glibc
arena pages for `nu`, `FitResult`/`N`/`PairCopula` temporaries.  Measured d=8 select
n=2000: RSS delta **11.30 MB at t=1 vs 45.39 MB at t=16** (+34.1 MB), and fixed d=8
**8.55 MB vs 22.84 MB** for only 7 tasks/tree.

Concrete reductions inside `Scratch`:
1. **Drop `Linv` (184 832 B)**: compute the diagonal of `(Lc^{-1})^T Lc^{-1}` column-by-column
   into a 152-double (1 216 B) stack buffer, or invert the lower triangular factor in place
   after it is no longer needed.  At `sink4.cpp:908-927` the full 152×152 inverse is stored
   only to form `sum_{k>=i} Linv[k,i]^2`.
2. **Alias `Lc` with `Binv` (184 832 B)**: exact path uses `H` as `A` then needs one copy for
   `edf`; quasi path uses `Lfac=Binv` and at the end copies it to `Lc` only to build `Linv`.
   A single factor buffer suffices.  (`sink4.cpp:772,889-906`.)
3. **Shrink `PF` from 8×3721 to one 3721-double buffer (208 376 B)**: the atom loop
   (`sink4.cpp:611-646`) only needs `PF_k` while processing atom `k`; fill `Hta` and the
   `Haa` row/column for `l>=k` in that same iteration using `ddot(pf, atoms[l])` instead of
   storing all eight `P*atoms[k]` products.
4. **Overlay the Hessian-only temporaries into one arena (additional ~100 KB)**:
   `Y`, `C`, `Mm`, `ZT`, `PE`, `EP`, `PF` (65 941 doubles after step 3) are never live
   together outside `hessian`; the phase peaks are ~20k doubles (Y/G), ~22k (PF/atoms),
   and ~53.4k (C+Mm+ZT for Schur) vs 65.9k total.  Reuse `PF` for `Y`, `PE/EP` for `PET/EP`,
   and size a single arena by max live extent.
5. **Move `nu(MM)` into scratch (29 768 B)** (`sink4.cpp:737`) and avoid per-candidate heap
   allocations where possible; in `Vinecop::select` use a stack/thread-local `int64_t N[M*M]`
   instead of `std::vector` per candidate (`vine.cpp:937`).  Lower per-thread arena growth
   helps the measured extra ~0.6 MB/worker beyond the raw Scratch.

Combined: 1 635 048 → 1 058 224 B with steps 1–3 (**-576 824 B, -35.3%**), and to
~958 000 B with step 4 (**-41%**); at 16 threads saves ~9–11 MB of raw Scratch, plus reduced
arena pages.  Do not free Scratch after each job unless allocation churn is acceptable; the
worker pool persists by design (`vine.cpp:40-142`).

**Risks.** Arithmetic ordering in `hessian`/`edf` must be preserved for `test_parity_*`; the
`PF` fold changes only loop structure if `ddot(pf, atoms[l])` is done with the same kernel and
accumulation order as the current `ddot(PF + k*MM, atoms[l])` (same data, same length → exact).
Arena overlays need careful lifetime annotations.

**Validation.** Fixed-penalty parity (`test_parity_fixed_penalty` lam 3/q4 and 0.3/q2),
`test_parity_fit_auto`, thread invariance (`test_threads_do_not_change_the_fit`), and memory
rerun of `--driver vine` with threads 1/16.

### P3 — Mixed-family ATOMS8 table / `BlockPool` retention (rank 3; medium, cross-family)

**Observation.** In a mixed vine containing sink4 edges, any ATOMS8 edge still builds
`PairCopula::Tables` (`pair.hpp:422-434`): `TABLE_SIZE = (HT_RUN+1)*HT_NS = 257*1176 =
302 232` doubles = **2 417 856 B per direction**, 4.61 MiB both directions.  During selection
the tables are built for each chosen tree only to transform columns, then `release_tables()`
returns them to `AlignedVector::BlockPool` whose free list is capped at `192 << 20` bytes
(`pair.hpp:225-272`), so the process retains up to that cap instead of returning RSS.  Mixed
selection with `criterion="loglik"` (d=8, n=2 000, mixture) retained **+68.64 MiB** after the
call (110.36 MB RSS vs 41.69 MB before), even though the returned vine has only 1 sink4 state
and 27 ATOMS8 edges; mixed `logpdf` m=300k, threads=1 added **+70.36 MiB** over model setup
(21 ATOMS8 edges, tables retained on edges).  Sink4 edges themselves need no h-tables.

**What/why.** This is outside `sink4.cpp` but is the dominant memory cost whenever mixed
family vines contain ATOMS8 edges.  Coordinate with the ATOMS8/table owner: options include
releasing/discarding pool blocks after selection or when idle (or lowering `POOL_CAP`),
building only needed directions (`prepare_many_dirs` already exists), and/or lazy table
retention per edge.  For pure sink4 vines the measured cost is only the 222 KB state per
edge, so `family_set=("sink4",)` avoids this entirely.

**Validation.** Existing ATOMS8 thread-invariance/full test suite plus
`benchmarks/memory/sink4.py --driver vine` on a mixed loglik case (`vine_select ... --criterion
loglik`) and `--driver vine_eval`.

### P4 — Per-observation fit buffers (rank 4; low risk tier / medium risk full)

**What.** Current `Sink4Bicop.from_data` at n=500k peaks **28.05 MB** from the rank path
(56.1 B/obs); `rank=False` peaks 17.35 MB (32 B/obs).  The buffers are:

- `_core.cpp:414-420`: copies interleaved `u` into two `std::vector<double>` `a(n),b(n)` —
  **16n B**.
- `sink4.cpp:1276`: `pu(n),pv(n)` — **16n B**.
- `sink4.cpp:460-466`: `start(n+1)`, `order(n)`, `fill(n-1)` — **24n B**.

**Low-risk step (save 24n B = 43%):**
1. Add a C++ interleaved entry point (or strided overload) so the Python binding passes
   `CArray2.data()` straight to `Copula::fit` instead of copying into `a,b`: **-16n B**
   (8 MB at n=500k; 16 MB at n=1M).
2. Fold `fill` into `start`: after prefix sums, reuse `start` as the per-bucket cursor; after
   placement `start[k]` equals the end of bucket k, and the previous bucket's end gives the
   start, so stable-sort boundaries are recovered without an extra `n` vector: **-8n B**
   (4 MB at n=500k; 8 MB at n=1M).  (Note tied inputs can still ask `std::stable_sort` for a
   bucket-sized temporary.)

**Fuller step (medium risk, save 36n B = 64%):** exploit the fact that the fit only needs
the binned counts `N` of the pseudo-observations `(r+1)/(n+1)`.  Compute one column's rank
array (`uint32_t` when n < 2^31, 4n B) and sort the other column with reusable cursor/order
buffers (16n B), then accumulate `N` directly from paired ranks via `Grid::quarters` /
`RankBins`; no `pu/pv` double arrays and no `binned_counts` scan (peak ~20n B, or ~12n B with
32-bit indices).

**Vine fixed-plan/search path:** `fit_one_edge` (`vine.cpp:399-433`) feeds exact
pseudo-observation columns to `Copula::fit`, paying 16n (u/v) + 40n (rank) per edge.  Create
one `RankBins` per `fit_structures` call and use `counts` + `fit_counts` exactly as
`select` does (`vine.cpp:833-834,935-941`); this is the same computation because the columns
are already exact pseudo-observations (`sink4.hpp:52-56`).  Saves 56n B
per concurrent edge worker (5.6 MB/thread at n=100k) and the rank CPU.

**Validation.** `tests/test_sink4.py::test_fit_uses_ranks`, parity tests, and new checks for
ties, boundary 0/1, small n=2, and non-contiguous input; compare parameters/edf bit-for-bit
for `auto=False` (and tolerance for auto), then rerun `--driver pair_fit` and a fixed-plan
`fit_structures` memory case.

### P5 — `Sink4Bicop.simulate` in-place second column (rank 5; very low risk)

**What/why.** `_sink4.py:260-267` allocates `w = rng.random((n,2))` (16n B), then
`u2 = _core.hinv1(w)` (8n B), then `np.column_stack([w[:,0], u2])` (16n B): **40n B peak**
(measured 40.05 MB at n=1M).  The result is `w` with its second column replaced by `u2`.

**Fix.** Minimal Python-only change:

```python
w = rng.random((n, 2))
w[:, 1] = self._c.hinv1(np.ascontiguousarray(w))
return w
```

This drops `column_stack`, peak becomes 24n B (**-16n B = -40%**, 16 MB at n=1M), and the
returned array is bit-identical (same `w[:,0]` values and same `u2` values; assignment of
the second column is exact).  For an additional 8n B (peak 16n B, **-24n B = -60%**), add a
C++ `hinv1_into`/mutable map that writes the result into a caller-owned `n × 2` array,
avoiding the temporary 8n B output.

**Validation.** `test_simulate_reproducible`, `test_simulate_is_seeded_and_uniform`,
`test_boundary_values_and_empty_input`, and `--case pair_simulate --n 1000000`.

### P6 — Defer full evaluation `State` for non-selected selection candidates (rank 6; medium)

**What/why.** `Vinecop::select` fits every candidate edge and stores a full `State` in
`fitted[c]` (`vine.cpp:909-955`).  For tree 0 there are d(d−1)/2 candidates (28 at d=8, 45 at
d=10, 120 at d=16), and the full state is 222.5 KB even though only `loglik_ranks`
(`vine.cpp:945`, `1327-1332`) is needed for scoring: it only uses `Dt[0]`.  Candidate tree-0
state memory is ~6.3 MB (d=8), ~10.2 MB (d=10), ~27.1 MB (d=16); only d−1 edges per tree are
kept.

**Fix.** Split `State` construction: build the density table `Dt[0]` (and parameters/scaling)
during candidate fitting, and materialize `cum[0]`, `Id`, `Icum`, `Dt` padding only for
edges chosen into the spanning tree (after Kruskal, single-threaded loop).  A lightweight
density state is ~32 KB + small metadata (~35 KB) vs 226 KB empirical; rejected candidates
save ~190 KB each: **~5 MB at d=8**, **~9 MB at d=10**, **~23 MB at d=16** peak.  This
composes well with P1 (the state compaction already removes 42–56%).

**Risks.** Touches fit/score/eval state lifecycle; need ensure `margin_error()`, serialization
`to_dict`, `eval_batch`, and concurrent eval after selection are initialized correctly; keep
all arithmetic identical.

**Validation.** `test_fixed_structure`, `test_threads_do_not_change_result`,
`test_sink4_vine_edge_matches_direct_fit`, `test_json_roundtrip_is_bit_exact`, and memory
`--driver vine` at d=8/10/16.

### P7 — Bound `Vinecop::logpdf` per-block workspace (rank 7; low risk)

**What/why.** `vine.cpp:1493-1499` chooses `block = min(4096, ceil((m+3)/4*4))` for every
thread count.  At m=300k, threads=16, d=8, each block has `cols` (d×2×k) + `next`
((d−1)×2×k) = ~960 KB per thread, 15.4 MB total; measured sink4-only `logpdf` extra peak was
18.2 MB (out 2.4 MB) at threads=16 vs 2.72 MB at threads=1.  Mixed ATOMS8 evaluation adds
far more (P3), but the block workspace is still ~15 MB.

**Fix.** Cap the per-thread block memory (e.g. keep block ≤1024–2048 when `num_threads > 1`,
or compute `block` from a target workspace budget), and allocate the level buffers as one
contiguous slot array per block rather than `2*tree.size()` separate `std::vector`s per tree
(reduces per-thread arena churn).  For d=8, m=300k, threads=16 this drops workspace from
~15.4 MB to ~3.8 MB (**~11.5 MB saved**) with more blocks (still vectorized per row; row
results are unchanged).  Allocating `v1/v2` only for directions actually consumed by the next
tree can cut it further.

**Validation.** `test_logpdf_num_threads_do_not_change_result` (`assert_array_equal`),
`test_logpdf_matches_edges`, and `--driver vine_eval` at threads 1/16 with m=300k.

### P8 — Blockwise sink4 vine `_Sampler` (rank 8; medium)

**What/why.** For vines with sink4 edges, `_plans` is `None`, so `rosenblatt`,
`inverse_rosenblatt`, and `simulate` fall back to the Python `_Sampler`
(`_vinecop.py:348-351,751-900`).  `_cond` stacks `ua,ub` and stores full-length outputs in a
memo that lives for the whole call (`774-790`); `inverse` stacks per step and at the end
(`877-900`).  Measured sink4 d=8, m=100k `rosenblatt`: **Δpeak 47.38 MB (45.18 MiB)** for a
6.4 MB output; tracemalloc sees 8.1 MB, the rest is untracked C++/numpy buffers and
temporaries.  This is O(d² n) workspace on top of the output.

**Fix.** In `_Sampler.forward` / `inverse`, allocate the output `W`/`U` once (`n × d`), then
loop over row blocks (e.g. 4096–8192 rows): run the memoized recursion on a block, write the
block's output columns, then drop the block memo; reuse a preallocated pair buffer instead of
`np.column_stack` per `_cond` (or add C++ batch methods that fill two columns directly).
Peak becomes output (8n d) + O(block·d²), saving ~40 MB at d=8,m=100k and far more for
larger d.  A long-term alternative is adding sink4 to the C++ slot plan (`run_plan` currently
ATOMS8-only, `_vinecop.py:348-351`).

**Validation.** `test_rosenblatt_roundtrip`, `test_rosenblatt_gives_independent_uniforms`,
`test_simulate_is_seeded_and_uniform`, `test_json_roundtrip_is_bit_exact` (all exact arrays),
plus `--driver vine_rosenblatt` at d=4/8 and m=20k/100k.

### P9 — Sum log-likelihood without materializing the vector (rank 9; low risk)

**What/why.** `_sink4.py:247-249` (`np.sum(self.logpdf(u))`) and `_vinecop.py:210-211` both
create an `n`-vector only to sum it.  Measured `Sink4Bicop.loglik(1M)` peak **+8.11 MB**
despite returning a scalar; `Vinecop.loglik` at m=300k allocates 2.4 MB.

**Fix.** Add `_core.Sink4Copula.loglik` / `Vinecop.loglik` (or a C++ reduction in
`map_pairs`/`Vinecop::logpdf` with an option to accumulate) that validates once and sums in
blocks without returning the vector.  Use pairwise/block summation matching `np.sum` enough
for `approx` tests, or document tiny last-bit differences.  Savings 8n B (8 MB at n=1M pair;
2.4 MB at m=300k vine).

**Validation.** `test_fit_recovers_gaussian` (aic/bic approx), `test_sink4_vine_edge_matches_direct_fit`,
and numerical comparison of `loglik` against `np.sum(logpdf)` on random/finite inputs.

### P10 — Auto-screen `FitResult` / scratch hygiene (rank 10; low–medium risk)

**What/why.** `fit_state_from_counts` (`sink4.cpp:1220-1258`) stores six `FitResult`s,
each carrying a 29 768 B `P` matrix that screening never reads (`P` is only needed by
`make_state` for the final winner); six candidates = 179 KB of dead `P` per active auto
fit.  `exact = *res[0]` / `make_unique<FitResult>(std::move(exact))` copies 32 KB structs by
value.  Each `Fitter::run` also heap-allocates `nu(3721)` =29.8 KB (`737`) and
`Vinecop::select` allocates `N` 29.8 KB per candidate (`vine.cpp:937`).

**Fix.** Store screening results as `{phi, b, mean_loglik, edf, n}` (no `P`/`a`), keep only
the winner's `FitResult` (or rebuild `P` after choosing), reuse one `FitResult` slot; move
`nu` into `Scratch`/reuse before `model`; use stack `std::int64_t N[MM]` or thread-local in
select.  Saves ~179 KB per active auto worker (~2.9 MB at 16 threads), avoids 30 KB/candidate
allocator churn, and reduces per-thread arenas.

**Validation.** `test_auto_penalty_screen_matches_reference`, `test_parity_fit_auto`,
`test_threads_do_not_change_the_fit`, pre/post `to_dict` equality; memory `--driver vine`.

### P11 — Avoid extra copies in sink4 rank transforms and fixed-plan fits (rank 11; low–medium)

- `Vinecop::select` sink4 h-transform (`vine.cpp:1026-1034`) materializes `u(n)` and `v(n)`
  before `E.s4.eval_batch`, on top of `h1,h2`.  Add `eval_batch_ranks(ra, rb, u_of, ...)`
  analogous to `loglik_ranks` to save 16n B per selected-edge task (1.6 MB at n=100k, up to
  ~11 MB across 7 parallel edges at d=8).
- `fit_structures`/`fit_fixed_plan` already discussed in P4 (`fit_one_edge` rank buffers).
- `Vinecop::select` `h1,h2` are allocated for both directions unconditionally; compute
  `need1/need2` per tree (as `fit_fixed_plan` already does at `vine.cpp:560-571`) and skip
  the unneeded h output.

**Validation.** `test_sink4_vine_edge_matches_direct_fit`,
`test_fixed_sink4_penalty`, `test_threads_do_not_change_result`, byte-identical `to_dict`.

---

## 5. Already near-optimal / not worth changing first

- **Static `Grid` + `Basis` (35.7 + 444.9 KB once per process)**: fixed, immutable and reused
  by every fit/evaluation; `Basis` contains ~19 KB of construction-only `B`/`T` and a 70 KB
  transpose duplicate `EET`/`EE`, but these are one-time process costs (~0.44 MB), lower
  priority than per-edge/per-thread savings.
- **Independence copula sharing**: `Copula::Copula()` shares one static `State`
  (`sink4.cpp:1265-1268`); 100 independent `Sink4Bicop()` objects added only ~12 KB total.
- **`RankBins` + `fit_counts` in `Vinecop::select`**: `RankBins` is only 4n B and avoids all
  rank/pseudo-observation double arrays for every candidate edge (`vine.cpp:833-834,935-941`);
  the `select` path is already substantially leaner than `fit_one_edge`.  Packing the four
  `uint8` arrays into one `uint16` (2n B) is possible but only worth ~2n B (e.g. 0.2 MB at
  n=100k) compared with the other findings.
- **`State::eval_batch` / scalar grid evaluation**: closed-form bilinear evaluation with one
  grid lookup shared across `logpdf` and both h-functions when buffers are requested; no
  per-call workspace and no allocation in C++ (only the Python `map_pairs` output vector).
- **`Sink4Bicop` dict format**: sink4-specific Python dict is ~10 KB/edge (4.5% of the
  222 KB state), JSON ~6.4 KB; `from_dict` transient Python allocations are ~20–30 KB/edge
  and are freed immediately.  Storing scaling vectors keeps exact restoration; not worth
  changing unless JSON size itself is a requirement.
- **`from_parameters` / `from_scaling` transient buffers**: ~65–99 KB per call (`TE/S/K`,
  `SinkWork`) versus the 222 KB state; repeated loading could reuse thread-local `SinkWork`
  for a small peak reduction, but this is minor compared with P1.
- **Vector property access (`parameters`, `theta`, `gamma`)**: copies 152 doubles (1.2 KB)
  per call; irrelevant for normal use and caching would add wrapper state.
- **Sink4 direct `fit_auto` parallelism**: already sequential on the calling thread and therefore
  does not multiply the 1.6 MB fitting Scratch; parallelism comes from vine candidate edges
  (where P2 matters).

---

## 6. Reproducer map

`benchmarks/memory/sink4.py` supports `--driver basics|pair_fit|eval|vine|vine_eval|vine_dict|vine_rosenblatt|all`
and `--case <name>` for isolated runs.  `--case sizes` is pure arithmetic; all other cases
print a `RESULT {json}` line to stdout and are best run under `/usr/bin/time -v` as the driver
does.  The driver records both the outer `/usr/bin/time` max RSS and the inner sampled
RSS/`VmHWM`, so results can be cross-checked.  No production source files were modified.
