# Memory profile: ATOMS8 core pair fit, h-tables, grids/models and pair evaluation

Scope: `cpp/src/pair.cpp`, `cpp/src/hfunc.cpp`, `cpp/src/kernels_avx2.cpp`,
`cpp/src/kernels_generic.cpp`, `cpp/src/table_avx2.cpp`, `cpp/include/atomvine/pair.hpp`,
`src/atomvine/_core.cpp` (plus the Python fit wrapper in `src/atomvine/_bicop.py`), on
`v03/memory-profile` (based on `origin/v0.3.0`).

Environment: Linux x86-64, 16 logical CPUs, 31 GiB RAM, Python 3.12 venv at
`/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python`, active kernels `avx2`, table layout
`cond=384 run=256 corder=8 stride=392 cratio=1.0 quintic=1 guide=64 zclip=3.5`.

Method: every measurement runs in a fresh subprocess. The child reads `VmRSS`/`VmHWM` from
`/proc/self/status`, resets `VmHWM` (`5` -> `/proc/self/clear_refs`) immediately before the
operation, and calls `malloc_trim(0)` after dropping results to separate live buffers from
freed-heap pages. `VmHWM - VmRSS_before` is reported as the peak delta in KiB. Wall time was
not used (the host is shared with parallel jobs); memory numbers were stable to roughly
±0.2–0.5 MiB between runs, and RSS peaks can be below the sum of source-sized buffers when
glibc reuses already-resident free pages. Source-derived byte counts are exact for the
current build constants.

Reproducer:
`benchmarks/memory/core-fit-tables.py`.

Commands used throughout:

```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python
$PY benchmarks/memory/core-fit-tables.py --suite baseline --json
$PY benchmarks/memory/core-fit-tables.py --suite tables --json
$PY benchmarks/memory/core-fit-tables.py --suite pool --json
$PY benchmarks/memory/core-fit-tables.py --suite eval --json
/usr/bin/time -v $PY benchmarks/memory/core-fit-tables.py --mode tables --stage h1-cold
/usr/bin/time -v $PY benchmarks/memory/core-fit-tables.py --mode fit --n 100000 --warm --api core
```

## Baseline memory metrics

### Exact source-derived buffer sizes

| Buffer | Where | Formula | Bytes | KiB / MiB |
|---|---|---|---:|---:|
| `Model` (all static grids) | `pair.cpp:46-127`, `pair.hpp:69-89` | `NG*PF*8 + NG*PP*4 + NH*NQ*8 + NATOM*NG*8 + HqT + AtomT` | 1,776,384 | 1,734.8 KiB / 1.694 MiB |
| `Model::PhiD` double | `pair.cpp:70-71` | `2304*52*8` | 958,464 | 936.0 KiB |
| `Model::PhiF` float | `pair.cpp:104-108` | `2304*64*4` | 589,824 | 576.0 KiB |
| `Model::AtomGrid` double | `pair.cpp:112-116` | `8*2304*8` | 147,456 | 144.0 KiB |
| `Model::AtomT` float (copy of PhiF atoms) | `pair.cpp:120-124` | `8*2304*4` | 73,728 | 72.0 KiB |
| `Model::HGrid` + duplicate `HqT` | `pair.cpp:109-119` | `2 * 9*48*8` | 6,912 | 6.8 KiB |
| `SubGrid::Phi` static (first fit) | `pair.cpp:345-363` | `576*64*4` | 147,456 | 144.0 KiB |
| **`Grid::At` persistent** | `hfunc.cpp:125,184` | `(NC+1)*NATOM*NR*8 = 385*8*1025*8` | 25,256,000 | 24,664.1 KiB / 24.09 MiB |
| **`Grid::AtdB` persistent** | `hfunc.cpp:126,185` | `385*8*257*8` | 6,332,480 | 6,184.1 KiB / 6.04 MiB |
| `Grid` small vectors | `hfunc.cpp:116-124` | `Hr,lphi,wq,s,sB,HdB,dlphiB,Hc` | 140,560 | 137.3 KiB |
| `Grid` build temporary `side`/`us`/`phiB` | `hfunc.cpp:139,186,189` | `8*NR*8 + ...` | ~75,900 | transient |
| One h-table direction (`h1` or `h2`) | `hfunc.cpp:48-50,302`; `pair.hpp:60-61` | `NB*NS*8 = 257*1176*8` | 2,417,856 | 2,361.2 KiB / 2.306 MiB |
| Table padding (7/392 columns) | same | `(302232 - 385*257*3)*8` | 43,176 | 42.2 KiB / 1.79% |
| Inverse guide (one direction) | `hfunc.cpp:274-288` | `(NC+1)*(GK+1)*4 = 385*65*4` | 100,100 | 97.8 KiB |
| `CdfTable` (first `cdf`) | `hfunc.cpp:1107-1138` | `TABLE_SIZE*8` | 2,417,856 | 2,361.2 KiB / 2.306 MiB |
| Fitted copula `hessian_` | `pair.cpp:473,533` | `52*52*8` | 21,632 | 21.1 KiB |
| Fitted copula `FitInfo` (shared ptr target) | `pair.cpp:474-539`; `pair.hpp:129-137` | `theta + mhat+ridge+grad` | ~1,700 | ~1.7 KiB |

Note: one Gauss-Legendre running point count is `NR = NT*(NQT+1)+1 = 1025`; `NS = HT_MS*3`
with `HT_MS=392`. One direction 2.31 MiB; both directions 4.61 MiB; with CDF and both guides
a copula holds `2*2,417,856 + 2,417,856 + 2*100,100 = 7,453,768 B` (7.11 MiB) besides its
Fitted metadata and besides the 30.26 MiB shared `Grid`.

### Measured peak / live / retained RSS deltas

All numbers are KiB, from one `--suite` run per section. `peak` is `VmHWM` growth during the
call; `live` is trimmed `VmRSS` growth while the result is still alive; `retained` is trimmed
`VmRSS` growth after deleting results.

#### Import, model and fit

| Operation | n | API / state | peak KiB | live trimmed KiB | retained after drop KiB |
|---|---:|---|---:|---:|---:|
| Import numpy + atomvine | — | fresh process; `VmRSS=31,952` | — | — | — |
| First `PairCopula` constructor (even zero/independence) | — | `Model::get()` at `pair.cpp:219`; delta after `malloc_trim` | — | 1,916 | 1,916 |
| Fit, warm Model+SubGrid | 100 | core `_core.PairCopula.fit` | 388 | 24 | 0 |
| Fit, warm | 100 | Python `Bicop.from_data/fit` | 388 | 28 | 0 |
| Fit, warm | 1,000 | core | 376 | 24 | 0 |
| Fit, warm | 1,000 | Python | 380 | 44 | 0 |
| Fit, warm | 10,000 | core | 660 | 28 | 0 |
| Fit, warm | 10,000 | Python | 660 | 184 | 0 |
| Fit, warm | 100,000 | core | 3,304 | 24 | 0 |
| Fit, warm | 100,000 | Python (`_state.data` kept) | 3,056 | **1,592** | 4 |
| Fit, **cold** first call | 100,000 | core; includes Model 1.69 MiB + SubGrid 144 KiB | **5,476** | 2,232 | 2,204 |

Input array of `n x 2` doubles (16n bytes: 1,600,000 B at n=100k) is alive before the
baseline; fit creates `a,b` in `_core.cpp:267-268` (16n) and `zu,zv` in `pair.cpp:255-267`
(16n), i.e. **32n bytes of input-shaped temporaries** (+ ~0.65 MiB fixed workspace; see map).
The Python wrapper additionally keeps `np.array(u, copy=True)` in `_FitState.data`
(`_bicop.py:99-108`): at n=100k, `live trimmed - metadata(24 KiB) = 1,568 KiB` matches
`16n = 1,562.5 KiB`.

`/usr/bin/time -v ... --mode fit --n 100000 --warm --api core` reports whole-process
`Maximum resident set size: 45,420 kB` (includes interpreter, prewarm and input array).

#### Tables, grids and guides (fresh copula, tiny query)

| Stage | Theory bytes | peak KiB | live trimmed KiB | retained after drop KiB |
|---|---:|---:|---:|---:|
| `h1-cold`: first table, builds static `Grid` + `h1` | Grid 31,729,040 + h1 2,417,856 | **35,192** | 35,120 | 35,120 |
| `h1`: Grid already present (warm copula) | h1 2,417,856 | 2,500 | 2,364 | 2,364 |
| `h2`: Grid present, only h2 built | h2 2,417,856 | 2,656 | 2,656 | 2,656 |
| `guide`: h1 built, first `hinv1` | guide 100,100 | 96 | 96 | 0 (target dropped) |
| `cdf`: h1 built, first `cdf` | CdfTable 2,417,856 | 2,368 | 2,364 | 2,364 |

The first `hfunc1` costs ~35.1 MiB of new RSS: 30.26 MiB persistent `Grid` + 2.31 MiB h1
+ ~1.8 MiB allocator/worker-arena overhead. Every subsequent copula that only uses h1 adds
2.3 MiB; using both directions plus `cdf` adds ~7 MiB per copula. The guide is only 98 KiB and
is really lazy (not built by forward `hfunc`).

`/usr/bin/time -v ... --mode tables --stage h1-cold` reports `Maximum resident set size:
69,284 kB` (31.9 MiB import baseline + ~35.1 MiB table-path growth + interpreter).

#### Batch pair evaluation

| Operation | n | peak KiB | live trimmed KiB | output KiB | retained after drop KiB |
|---|---:|---:|---:|---:|---:|
| `logpdf` | 100,000 | **3,600** | 784 | 781.25 | 0 |
| `hfunc1` (1 thread) | 100,000 | 884 | 880 | 781.25 | 96 |
| `hinv1` (1 thread) | 100,000 | 884 | 880 | 781.25 | 96 |
| `cdf` | 100,000 | **3,156** | 784 | 781.25 | 0 |
| `logpdf` | 1,000,000 | **38,764** | 7,824 | 7,812.5 | 8 |
| `hfunc1` (1 thread) | 1,000,000 | 7,916 | 7,912 | 7,812.5 | 96 |
| `cdf` | 1,000,000 | **38,124** | 7,816 | 7,812.5 | 0 |
| `hfunc1` (16 threads) | 200,000 | 1,996 | 1,996 | 1,562.5 | 432 |

`logpdf`/`cdf` peak 40n bytes (32n temporaries + 8n output), versus 8n output + tiny scratch
for `hfunc1`. At n=1M that is ~38 MiB vs ~7.9 MiB peak. The 1-thread hfunc1 retains 96 KiB in
`thread_local PairScratch` (3 × 4096 doubles); 16 threads retained 432 KiB measured (source
ceiling 16 × 96 KiB = 1.5 MiB).

#### Multiple fitted Bicop instances (5 × n=10,000, all directions + cdf)

| Stage | RSS delta KiB |
|---|---:|
| after 5 `Bicop.from_data(u)` fits | 3,108 |
| after `hfunc1` on each (Grid + 5 h1) | 48,920 |
| after `hfunc2` on each (+5 h2) | 60,756 |
| after `cdf` on each (+5 CdfTable) | 72,576 |
| after deleting all 5 Bicops + malloc_trim | **71,888** |

After dropping the Bicops, ~35.4 MiB of the remaining RSS is the 15 table/CDF blocks retained
by the global aligned pool (plus the persistent 30.26 MiB Grid and static metadata).

#### Aligned buffer pool retention

| Scenario | live KiB | retained after drop KiB | recreated live KiB | final retained KiB |
|---|---:|---:|---:|---:|
| 4 copulas, h1 tables | 9,828 | **9,828** | 9,836 | 9,836 |
| 90 copulas, h1 tables | 213,732 | **199,548** | 213,716 | 197,168 |

Expected 4 tables = `4 * 2,417,856 = 9,671,424 B = 9,444 KiB`; 90 tables = 212,508 KiB.
The pool caches every freed block by exact size until `POOL_CAP = 192 MiB` (`pair.hpp:237`);
after 90 tables are dropped, ~192 MiB of freed table blocks remains resident for the life of
the process. Recreating the same copulas reuses those blocks (no meaningful RSS growth for
k=4; for k=90 only the 6 blocks above the cap are new while live).

## Hot allocation map

### Static grids and model construction (`pair.cpp`, `pair.hpp`)

- `pair.cpp:46-127 build_model()` builds the process-global `Model` once via
  `Model::get()` (`pair.cpp:160-163`):
  - `M.W` `pair.cpp:70`; `M.PhiD` `NG x PF` double `pair.cpp:71`;
  - temporary `ug`, `vg`, `atom_vals` `pair.cpp:72` (~190 KiB transient);
  - `M.PhiF` `NG x PP` float `pair.cpp:104`;
  - `M.HGrid` `pair.cpp:109`, `M.AtomGrid` `pair.cpp:112`;
  - duplicate `M.HqT = M.HGrid` `pair.cpp:119` (3,456 B);
  - `M.AtomT` float copy of the atom columns `pair.cpp:120-124` (73,728 B).
- `PairCopula::PairCopula` calls `Model::get()` solely to validate `theta_.size()` and
  `hessian_.size()` (`pair.cpp:219-223`); constructing even the independence copula or
  loading stored parameters pays the 1.69 MiB `Model` static.
- `SubGrid` inside `fit_impl` (`pair.cpp:345-363`) is a function-static `std::vector<int> idx`
  (576 ints) plus `std::vector<float> Phi` (`576*PP*4 = 147,456 B`), built on first fit.
- `Model::HqT` is an exact duplicate of `HGrid`; `AtomT` duplicates the float atom columns of
  `PhiF` in atom-major order for `fit_eta`.

### Pair fit (`pair.cpp`, `kernels_avx2.cpp`, `_core.cpp`)

- `_core.cpp:261-275` `PairCopula.fit` binding copies the interleaved `n x 2` input into
  `std::vector<double> a(n), b(n)` (`_core.cpp:267-268`), 16n bytes.
- `pair.cpp:250-269 PairCopula::fit` allocates `zu(n), zv(n)` (`pair.cpp:255`) when scores are
  not supplied and runs `score_batch` over all `n` (`pair.cpp:258-267`), another 16n bytes.
  `fit_impl` only reads the data in chunks of `CH=2048` (`pair.cpp:286-306`), so these full
  arrays are not needed.
- `pair.cpp:287-288` per-chunk buffers: `zu, zv, uraw, vraw` (`4*CH*8 = 65,536 B`) plus
  `hu, hv` (`2*NH*CH*8 = 294,912 B`) = **360,448 B** fixed.
- `pair.cpp:325-338` Newton workspace per fit: `s, e` (`2*2304*8 = 36,864 B`), `H, L, Cov`
  (`3*2704*8 = 64,896 B`), `Cf` (`64*64*4 = 16,384 B`), `SubGrid` inputs `esub`
  (`576*8 = 4,608 B`), `Assub` (`576*64*4 = 147,456 B`, the largest fixed fit buffer), `Th`
  (648 B), and small 52-element vectors. `pair.cpp:473-474` allocates the retained
  `hess_out` (21,632 B) and `FitInfo` (mhat/ridge/grad ~1.3 KiB). Fixed workspace ≈ 0.65 MiB
  excluding Model/SubGrid.
- `pair.cpp:576-579` `logpdf_batch` allocates full `zu(n), zv(n)` (16n).
- `pair.cpp:582-601` copy constructor copies `hessian_` (21,632 B) while sharing `info_` and
  the tables via `shared_ptr` (`pair.cpp:585-600`, `pair.hpp:461-465`).
- `kernels_avx2.cpp` `fit_mu`, `fit_as`, `fit_softmax`, `lincomb_rows`, `fit_eta`, `hermite_*`,
  `atom_sums`, `model_cov` allocate no heap on the ATOMS8 path. `model_cov_avx2`
  (`kernels_avx2.cpp:1334`) uses ~66 KiB stack (S/T/wh/Hpair). The `static thread_local`
  Cholesky/TRSM buffers at `kernels_avx2.cpp:528-535,594-600` are used by sink4, not ATOMS8
  fit; generic `model_cov_generic` (`kernels_generic.cpp:465-466`) allocates S/T vectors
  (~45 KiB) only in the non-AVX2 fallback.
- `_core.cpp` Python fit wrapper also retains the original data copy in
  `_bicop.py:97-108` (`_FitState.data`), 16n bytes per fitted `Bicop`.

### h-tables, Grid and evaluation (`hfunc.cpp`, `pair.hpp`, `table_avx2.cpp`)

- `Grid::build` (`hfunc.cpp:133-200`):
  - `G.s` `hfunc.cpp:148`; `G.Hr` / `G.lphi` `hfunc.cpp:161-162`; `G.sB`, `G.dlphiB`,
    `G.HdB` `hfunc.cpp:172-181`; `G.Hc` `hfunc.cpp:183`;
  - **`G.At.resize((NC+1)*NATOM*NR)` `hfunc.cpp:184` (25,256,000 B)**;
  - **`G.AtdB.resize((NC+1)*NATOM*NB)` `hfunc.cpp:185` (6,332,480 B)**;
  - parallel fill `parallel_for(NC+1, 0, ...)` `hfunc.cpp:191-198` using `side`
    (`8*NR*8 = 65,600 B`, `hfunc.cpp:189-190`) and `phiB` (`hfunc.cpp:186`).
- `build_guide` (`hfunc.cpp:274-288`) allocates `std::vector<float>(385*65)` = 100,100 B on
  first inverse per direction, guarded by `ensure_guide` (`hfunc.cpp:594-605`).
- `build_tables` (`hfunc.cpp:552-571`) allocates small `eta1/eta2` (2×8,200 B),
  `deta1/deta2` (2×2,056 B), `row1/row2` (2×6,168 B) and resizes `h1`/`h2` to `TABLE_SIZE`
  (`hfunc.cpp:556-557`).
- `prepare_many_dirs` (`hfunc.cpp:627-751`):
  - per-copula `Tables` objects and `h1`/`h2` resizes `hfunc.cpp:653-655` (2.31 MiB per
    direction, drawn from pool via `AlignedVector::resize`);
  - inside the parallel row loop, **per-worker scratch** `hfunc.cpp:682-685`:
    `eta = TBLK*na*NR*8 = 6*8*1025*8 = 393,600 B`, `deta = 6*8*257*8 = 98,688 B`,
    `rowsbuf = 8*257*3*8 = 49,344 B` = **541,632 B per worker** even when a single task
    (`ntask=1`) only touches one sixth of `eta`/`deta` (`TBLK=6` at `hfunc.cpp:676`);
    for 16 workers this is 8.7 MiB virtual / ~2.1 MiB touched on a single-table build.
  - `prepare_parallel` in `_core.cpp:43-48` always passes `num_threads=0` (all hardware
    threads), ignoring the `num_threads` argument of `hfunc1/hfunc2/hinv1/hinv2`; the
    persistent `WorkerPool` (`vine.cpp:35-170`) then keeps 15 worker threads alive after the
    first table build.
- `cdf_table` (`hfunc.cpp:1107-1139`) allocates a `CdfTable` and calls
  `C->c.assign(TABLE_SIZE, 0.0)` (`hfunc.cpp:1112`), zero-filling 2,417,856 B before the loop
  writes all valid entries; `phi` is 3,080 B.
- `cdf_batch` (`hfunc.cpp:1182-1195`) allocates full `zu(n), zv(n)` (`hfunc.cpp:1191`, 16n);
  `_core.cpp:320-336` also allocates `out(n), a(n), b(n)` (`_core.cpp:326`), total 40n bytes.
- `_core.cpp:276-291` `logpdf` binding allocates `out,a,b` (24n) plus `PairCopula::logpdf_batch`
  `zu,zv` (16n) = 40n peak.
- `hfunc_exact` (`hfunc.cpp:1250-1395`) uses a `thread_local std::vector<Panel>` (`hfunc.cpp:1303`)
  up to `MAX_PANELS=256` (~40 KiB max per thread) and only allocates gradient vectors
  `fa,fb,feat` (`hfunc.cpp:1364`, 1,248 B) when gradients are requested.
- `partition_weights` / `log_partition` / `log_normalizer_grad` / `log_normalizer_hessian`
  (`hfunc.cpp:1406-1462`) allocate `e(NG)` = 18,432 B per call plus `H` (21,632 B) for the
  Hessian; small, non-hot.
- `_core.cpp:223-236 model_grid` copies `PhiD` + converted `PhiF` (~1.92 MiB) to Python on
  demand; `_core.cpp:615-646 export_tables` copies each exported table (2.31 MiB per
  direction); both are explicit output APIs. `features` (`_core.cpp:191-205`) and
  `features_grad` (`_core.cpp:206-222`) return `n*52` / `3*n*52` doubles; `map_pairs_grad`
  (`_core.cpp:151-165`) allocates `val(n) + gu(2n) + gt(52n) = 440n` bytes, mostly inherent
  to the requested gradient arrays.
- `table_avx2.cpp` and the AVX2 table kernels allocate no heap (stack arrays only).

### Aligned pool (`pair.hpp`)

- `AlignedVector::resize` (`pair.hpp:201-209`) acquires uninitialised blocks via `acquire`
  (`pair.hpp:239-253`); `release` (`pair.hpp:254-271`) puts blocks `>= MIN_POOL = 4096` bytes
  into a global `BlockPool` keyed by exact byte size (`pair.hpp:225-236`), up to
  `POOL_CAP = 192 << 20` (`pair.hpp:237`). Existing blocks are never evicted; when over cap,
  only the newly released block is deleted, and the cache is only destroyed at process exit.
- `PairCopula::release_tables` (`hfunc.cpp:753-762`) resets the shared_ptrs; if a table or
  CDF buffer is freed, its block lands in this pool rather than returning to the OS.

### Adjacent worker-pool scratch (outside the assigned hot files, flagged for the lead)

- `vine.cpp:201-215` `BatchScratch` (`a,b,za,zb,lp`, 5 vectors = 40n bytes) is
  `static thread_local` per worker; selection transforms call `ensure(n)` with full sample
  size, so each worker can retain 40n bytes (e.g. 4 MB/worker at n=100k, up to ~64 MB for 16
  workers) for process life. `Vinecop::logpdf` (`vine.cpp:1542`) uses block sizes ≤4096, so
  it caps at ~160 KiB/worker.
- `sample.cpp:32-64` `PlanScratch` (`U,Z`, two arrays of `nslots*block_rows` doubles) is
  `thread_local`; `block_rows` caps scratch at 64 MiB per block (`sample.cpp:39`), so a
  multi-threaded `simulate/rosenblatt` over large n can retain a large per-worker high-water
  mark. These are likely covered by the vine/sampling memory agents; they are larger than the
  core `PairScratch` and should be included in the overall memory plan.

## Top findings and proposals (ranked by expected savings and risk)

### 1. `AlignedVector` pool retains up to 192 MiB after table churn — save up to ~192 MiB (low risk)

**What/why:** `pair.hpp:225-271` caches every freed table/CDF block by exact size, with
`POOL_CAP=192 MiB`, no eviction of old blocks and no way to trim from Python. Measured:
dropping 4 tables leaves 9,828 KiB resident (all 4 blocks of 2,361 KiB); dropping 90 tables
leaves 199,548 KiB (~195 MiB, ~192 MiB pool + overhead) resident for process lifetime. The
same effect appears after deleting 5 Bicops with all directions+cdf: 71,888 KiB remains, of
which ~35.4 MiB is 15 cached blocks. This is intentional reuse for selection (avoids page
faults), but it turns a transient high-water mark into a permanent footprint in long-lived
Python processes and after one-off evaluations. `release_tables()` already exists in C++ but
is not exposed to Python, and does not reclaim pool blocks.

**Expected savings:** up to ~192 MiB after heavy table churn; 2.31 MiB per dropped h-table,
4.61 MiB per both-directions table, 6.92 MiB with CDF; ~35 MiB after the 5-Bicop example.
In a process that only uses one copula, pool retention is small (one block) but the static
Grid remains (finding 2).

**Risks:** lowering the cap or clearing aggressively may reintroduce page-fault latency in
`Vinecop.select`/repeated table builds (selection deliberately reuses blocks across levels).
Keeping a small pool (e.g. 16–32 MiB) and trimming only at top-level end/idle points preserves
most reuse.

**Proposed change:** add an explicit pool trim/clear operation (e.g.
`AlignedVector::trim_pool()` plus `_core.trim_memory_pool()` or Python hook), evict
oldest/LRU blocks on release once the cap is reached, make `POOL_CAP` configurable or lower
default, and consider exposing `PairCopula.release_tables()` to Python. Validate with the
reproducer's `--suite pool` (RSS after drop), selection benchmark wall/allocation counts, and
existing tests (no numerical change).

### 2. Persistent `Grid` atom basis is 30.26 MiB; store two base families and reflect the other six — save 22.6 MiB exact (medium risk)

**What/why:** `Grid::At` (25,256,000 B) + `Grid::AtdB` (6,332,480 B) dominate any process that
ever builds an h-table: first `hfunc1` grows RSS by 35,120 KiB, of which `grid_bytes` is
31,729,040 B = 30,985 KiB (30.26 MiB); the rest is the 2.31 MiB h1 table + allocator. `At`
stores all 8 atoms at all 385 conditioning rows × 1025 running points, but atoms are
reflections of two base log-densities (Clayton(2) and Gumbel(2), `pair.cpp:165-181`,
`REFL` in `internal.hpp`). The conditioning grid is symmetric
(`z_{NC-a} = -z_a`, `u_{NC-a} = 1-u_a`) and the running grid is reflection-symmetric
(nodes `b -> NT-b`; GL points `(j,b) -> (NQT-1-j, NT-1-b)`, with a sign flip for the
derivative when `v -> 1-v`). Therefore storing only `q=0` and `q=4` (2 families) for every
`(a, f)` is sufficient; the other six atoms (and their derivatives) are exact index
reflections (`a -> NC-a`, `f -> refl_f(f)`, sign flip for `rv=1`). `At` shrinks
25,256,000 -> 6,314,000 B and `AtdB` 6,332,480 -> 1,583,120 B: **save 23,691,360 B =
23,136 KiB = 22.6 MiB (74.7% of Grid; 65.9% of the first-table RSS growth)**. A new
`atom_base_row` kernel can write just two families during `Grid::build`, also reducing grid
build work; table builders (`build_row_into`, `build_row_pair_into`, `prepare_many_dirs`)
materialise the 8 reflected row pointers per conditioning node into a small per-worker
scratch (65.6 KiB + 16.4 KiB) or teach the row kernels reflection indexing.

**Expected bytes/%:** Grid 31,729,040 -> ~8,037,680 B (30.26 -> 7.67 MiB, −74.7%); subtracted
from the measured first-table process growth of 35,120 KiB, leaves ~12 MiB instead of 35 MiB
(~66% lower table-path RSS). Accuracy should be unchanged mathematically (differences only
from ~1 ulp floating symmetry of `norm_cdf(z)`/GL nodes; table tolerance is 2e-6).

**Risks:** moderate implementation complexity and index/sign mistakes; `build_row_pair_into`
and `prepare_many_dirs` both need the reflection mapping; if compiled with non-default
`HT_CRATIO`/`NQT`/`NC`, assert grid symmetry or fall back to full storage. The changed grid
layout must not alter the AVX2 table kernel assumptions (those read only the table, not the
grid).

**Validation:** `tests/test_hfunc.py` table-vs-exact `<2e-6`, direction-order invariance,
`tests/test_core_optimizations.py`, bitwise comparison of generated h1/h2 tables against the
current build, and independent atom reflection unit checks at corners/GL points.

**Alternative if refactoring risk is too high:** compute atom rows on the fly per table
build instead of caching `Grid` (saves the full 30.26 MiB) — but measured first table process
CPU is ~50 ms extra (first `hfunc1` CPU ~64 ms vs ~8 ms subsequent) and selection calls
`prepare_many_dirs` repeatedly, so it trades persistent memory for repeated latency. Prefer
reflection compression when memory is the priority.

### 3. `logpdf_batch` and `cdf_batch` allocate full-size input/score temporaries (32n bytes) — save 32n peak (low/medium risk)

**What/why:** `PairCopula::logpdf_batch` (`pair.cpp:570-580`) allocates `zu(n), zv(n)`, and
`_core.cpp:276-291` copies the interleaved input into `out(n), a(n), b(n)`; total **40n bytes
peak** vs 8n output. `cdf_batch` (`hfunc.cpp:1182-1195`) and `_core.cpp:320-336` do the same.
Measured at n=100k: logpdf peak 3,600 KiB vs output 781 KiB (hfunc1 peak 884 KiB); cdf peak
3,156 KiB; at n=1M logpdf peak 38,764 KiB vs hfunc1 7,916 KiB; cdf 38,124 KiB. The table
hfunc path (`_core.cpp:96-148 map_pairs_table`) already streams 4096-row blocks with only
output + small per-thread scratch.

**Expected savings:** 32n bytes peak (40n -> ~8n): 3,200,000 B at n=100k (~2.7 MiB measured
reduction, ~75% of logpdf peak), 32 MB at n=1M (~30 MiB measured, ~80%), 320 MB at n=10M.
After fix logpdf/cdf peak should approach hfunc1's 8n output + small block scratch.

**Proposed change:** process `logpdf_batch`/`cdf_batch` in blocks of 4096 (multiple of 4) in
the C++ methods (score each block into a per-thread scratch, evaluate z-batch per block into
the output slice), and change the `_core.cpp` bindings to copy interleaved rows into block
buffers (or add interleaved/strided accessors) instead of full `a(n), b(n)`. A reusable
block-scratch struct can mirror `PairScratch` (`_core.cpp:78-91`).

**Risks:** low/medium code churn; AVX2 batch kernels have scalar tails, so block boundaries
must be multiples of 4 to keep results bitwise identical (`4096 % 4 == 0`; last block has the
same `n % 4` tail as a whole-array call). No cross-thread changes are needed if kept
serial; if parallelized, use the same block determinism rule as `Vinecop::logpdf`.

**Validation:** `tests/test_core_optimizations.py` batch-vs-scalar consistency, bitwise
comparison of blocked vs current output across sizes 1..100000 including `n % 4 != 0`,
`tests/test_hfunc.py`, and memory script `--suite eval` (`logpdf`/`cdf` peaks should drop to
~hfunc1).

### 4. `PairCopula::fit` duplicates input and normal scores (32n bytes) — save 16n–32n peak (low/medium risk)

**What/why:** the Python binding copies interleaved `u` into `a(n), b(n)` (`_core.cpp:267-268`,
16n), then `PairCopula::fit` creates full `zu(n), zv(n)` (`pair.cpp:255-267`, 16n) just to
feed a data pass that already processes rows in `CH=2048` chunks (`pair.cpp:286-306`).
Measured warm core fit peak at n=100k is 3,304 KiB (theory 32n = 3,125 KiB + fixed
workspace); first/cold fit peak 5,476 KiB (includes Model+SubGrid 1.84 MiB). At n=100k
Python fit additionally retains `_state.data` (16n) after fit (see finding 5).

**Expected savings:** eliminate `zu,zv` full arrays immediately: 16n bytes (1,562 KiB at
n=100k); with an interleaved/strided fit entry point eliminate `a,b` too: **32n bytes =
3,200,000 B at n=100k (~3.0 MiB), 32 MB at n=1M**. Fixed workspace (~0.65 MiB) remains; CH
buffers are already bounded at 2048.

**Proposed change:** in `PairCopula::fit`/`fit_impl`, score normal scores per chunk into the
existing `zu`/`zv` CH buffers using `score_batch` on each chunk (support optional `zu_in` /
`zv_in` pointers per chunk), and add a `fit_interleaved`/strided accessor (or have `_core.cpp`
copy per chunk into the existing CH buffers) instead of allocating `a(n), b(n)`. Optionally
reduce `CH` to 1024 (halves the 352 KiB data-pass scratch) if concurrent small fits matter.

**Risks:** low/medium; must preserve exact handling when only one of `zu/zv` is supplied
(current `fit` scores whichever is missing over the full array) and when `fit_ranks` is used
(vine path already avoids copies via `RankAccess`). Block scoring with 2048-row chunks
(multiple of 4) preserves AVX2/scalar-tail math; validate bitwise parameter equality.

**Validation:** compare fitted `theta`, `A`, Hessian/FitInfo and `iterations` against current
for n=100..100k including non-multiples of 4, both AVX2 and generic kernels; existing
`tests/test_bicop.py`, `tests/test_structure.py`, `tests/test_core_optimizations.py`.

### 5. Python `Bicop.fit` keeps a permanent `16n`-byte data copy (and hessian metadata) — save 16n per fitted Bicop (medium risk, API tradeoff)

**What/why:** `_bicop.py:97-108` stores `_FitState.data = np.array(u, copy=True)` (16n bytes)
for every fitted `Bicop`; measured live trimmed RSS after fit at n=100k is 1,592 KiB, of
which ~1,562.5 KiB is this copy (vs core fit live 24 KiB metadata). It is used only by
inference helpers (`covariance(margins="ranks")` `_bicop.py:395-397`, `symmetry_test`
`_bicop.py:457-465`, bootstrap/cross-validation `_bicop.py:553-554`). Fitting k copulas on
the same data multiplies this copy k times.

**Expected savings:** 16n bytes per live fitted Python `Bicop`: 1.6 MB at n=100k, 160 KB at
n=10k, 8 MB for 5 × 100k; not part of C++ core, but explains part of Python-level footprint.

**Risks:** medium (behavior/API); cannot silently drop it without breaking covariance/
bootstrap/symmetry diagnostics. Provide an explicit opt-out (`fit(..., keep_data=False)` or
`drop_fit_data()`) with clear errors from methods needing data, or document it. Keeping a
copy is defensible for statistical inference; do not change default without API review.

**Validation:** `tests/test_bicop.py` inference tests, memory script Python fit `--mode fit
--api python`, and a test that dropped data yields a helpful error from rank-covariance.

### 6. `Model` and `SubGrid` are eager process statics (1.84 MiB); constructor pays `Model::get()` — save ~1.7 MiB if no evaluation needed (low risk)

**What/why:** `PairCopula` constructor (`pair.cpp:219`) calls `Model::get()` only to get
`PF` (and validate sizes). Measured delta for a zero `PairCopula` constructor is 1,916 KiB
(theoretical `Model` 1,776,384 B = 1,694.1 KiB, plus allocator); first fit additionally
allocates static `SubGrid::Phi` 147,456 B (144 KiB) and leaves 2,204 KiB resident after the
copula is dropped. A process that merely constructs/serializes/loads independent or stored
`Bicop`s (or supplies a stored `log_normalizer`) pays this unnecessarily.

**Expected savings:** replace `Model::get().PF` in the constructor with a compile-time/constant
validation (52 parameters, 2704 Hessian entries): avoids 1,694 KiB until evaluation/fit;
`HqT` duplicate is another 3,456 B (use `HGrid` directly). `SubGrid` remains needed for fit
(144 KiB one-time); `Model` remains needed by `logpdf/features/log_partition/fit` so most
workloads still pay it eventually.

**Risks:** low; make sure error messages and validation are identical; ensure no code
accidentally relies on `Model::get()` side effects from constructor (none).

**Validation:** existing Bicop construction/serialization tests; `--mode model` should show
near-zero delta for default independence construction after the change; fit/logpdf tests
still initialize Model lazily.

### 7. Per-fit hessian/FitInfo metadata and copies (≈23 KiB per fitted copula, duplicated on copy) — save ~4 MiB for a 190-edge vine (medium risk)

**What/why:** every fit stores `hessian_` (52²×8 = 21,632 B) and a shared `FitInfo` (~1.3 KiB)
in `PairCopula` (`pair.cpp:473-539`, `pair.hpp:456-457`); copy construction copies
`hessian_` (`pair.cpp:584`) even though `info_` and tables share. For d=20 (190 edges),
~4.3 MiB of Hessians alone; candidate-tree copies during selection multiply this.
Hessian is needed by Laplace/BIC/edf and Python `hessian` property, but vine-internal edges
only need edf/loglik unless the user asks for Laplace on edges.

**Expected savings:** 21.6 KiB per fitted Bicop; ~4.1 MiB for 190 edges; optional fit
option/flag to skip storing Hessian/FitInfo for vine candidate edges could save this and
avoid copy duplication (or store hessian in a shared immutable buffer so copies are free).

**Risks:** medium (public `hessian()` returns `const std::vector<double>&`, Python properties
and Laplace rely on it; changing storage to shared_ptr needs API compatibility). Lower
priority than the big static/pool/eval allocations.

**Validation:** `tests/test_laplace.py`, Bicop `to_dict/from_dict`, vine structure tests and
selection memory check.

### 8. Table-build scratch and worker scratch: scope to actual task count / expose fewer threads (small–medium savings, low risk)

**What/why:**
- `prepare_many_dirs` allocates per-worker `eta`/`deta` for `TBLK=6` (`hfunc.cpp:676,682-685`)
  even for a single-copula, single-direction build (`ntask=1`): 541,632 B per worker vs
  ~131 KiB actually touched/needed; with 16 workers ~8.7 MiB virtual (measured first h1-cold
  peak includes ~1.2–1.8 MiB overhead over Grid+table). Size allocations `min(TBLK, ntask)`
  and allocate only actual `blk`; also consider letting `prepare_parallel` honor the
  user-supplied `num_threads` (`_core.cpp:43-48`) so first table build does not spawn/use 15
  worker threads when `num_threads=1`.
- `_core.cpp PairScratch` (`_core.cpp:78-91`) is retained per worker after batch hfunc:
  measured 96 KiB retained for 1 thread and 432 KiB for 16 threads at n=200k (source cap
  3×4096×8 = 96 KiB/worker; 1.5 MiB for 16). Bounded and small; only worth shrinking block
  size if strict memory targets.
- `hfunc_exact` `thread_local panels` (`hfunc.cpp:1303`) is up to ~40 KiB/thread only on
  exact-gradient paths; leave.

**Expected savings:** up to ~6.6 MiB virtual / ~2 MiB touched peak during single-copula
table build for the scratch sizing change (the measured first h1-cold live RSS already sits
~1.8 MiB above the exact Grid+table byte sum, reflecting allocator/worker-arena overhead);
~0.4 MiB retained worker scratch after 16-thread hfunc1 (bounded). Low absolute impact
compared with findings 1–4.

**Risks:** low; table kernels and results unchanged; verify row-major scratch indexing when
`blk < TBLK` and all table accuracy tests.

### 9. Minor exact cleanup: avoid zero-filling `CdfTable`; alias `HqT` to `HGrid` (low risk)

- `cdf_table` `assign(TABLE_SIZE, 0.0)` (`hfunc.cpp:1112`) writes 2,417,856 B before
  overwriting every valid entry; `resize(TABLE_SIZE)` (uninitialised, like h-tables) saves a
  2.4 MB memory-bandwidth pass per first CDF table (not an RSS reduction; padding is never
  read). Risk low; validate `tests/test_hfunc.py` CDF tests.
- `Model::HqT = M.HGrid` duplicate (`pair.cpp:119`) is 3,456 B; remove member/alias to
  `HGrid` in `fit_eta` calls. Trivial.
- `Model::AtomT` (73,728 B) duplicates float atoms already in `PhiF`; removing it would
  require changing `fit_eta` layout (risk/complexity for <0.1 MiB), not recommended now.
- Table padding 43,176 B per table (1.79%) is a deliberate cache-line/thread-write tradeoff
  (`HT_MS=392` vs 385 columns); not worth removing.

## Things already near-optimal or not worth changing

- **Lazy direction tables and guides work as intended:** `h1` only costs 2.31 MiB; `h2`
  adds 2.31 MiB; guides are only 97.8 KiB and only allocated on first `hinv` (measured guide
  stage 96 KiB; forward hfunc never builds it). Avoid building both directions unless both
  are needed.
- **`table_avx2.cpp` and AVX2 batch kernels are allocation-free:** no heap temporaries in
  `score_batch`, `logpdf_z_batch`, `poly_atom`, `poly_atom2`, `panel_sums`, `max_exp`,
  `atom_grid_row`, `model_cov_avx2`; only stack arrays (`model_cov_avx2` ~66 KiB stack on
  the fit path, acceptable). The sink4-only `thread_local` Cholesky/TRSM buffers
  (`kernels_avx2.cpp:528-535,592-600`) are not reached by ATOMS8 fit.
- **`hfunc1/hfunc2/hinv1/hinv2` batch path is near memory-optimal:** map_pairs_table streams
  4096-row blocks with three persistent scratch buffers (`_core.cpp:78-148`, 96 KiB/worker
  cap) and only allocates the output array n×8 bytes. Measured peak ≈ output (884 KiB at
  n=100k, 7,916 KiB at n=1M). No full-size input copy; good template for fixing logpdf/cdf.
- **Pair-fit data pass and Newton workspace are reused:** chunk buffers and matrix/vector
  workspaces are allocated once per fit; AVX2 kernels do not allocate. Fixed workspace
  (~0.65 MiB) and `SubGrid` (144 KiB) are reasonable; only the full-size data copies in
  finding 4 are worth removing.
- **`Model` shared read-only statics:** once built, `Model` (1.69 MiB) is shared by all
  copulas and threads with no per-copula copies; only the eager constructor trigger (finding
  6) and the tiny `HqT` duplicate are avoidable.
- **Fitted metadata is modest** (Hessian 21.6 KiB + FitInfo ~1.7 KiB) relative to the 2.3–4.6
  MiB tables; only impactful at many-edge vines (finding 7).
- **Float32 tables/Grid compression is not a recommended quick win:** the recent core report
  (`benchmarks/results/core_opt_report.md:207-209`) records that float32 tables did not meet
  the 2e-6 h-function accuracy budget; storing the atom grid/tables in float32 would need a
  dedicated accuracy validation and is riskier than the exact reflection compression in
  finding 2.
- **Exact-path (`hfunc_exact`) temporaries are small** per call (`fa/fb/feat` 1.2 KiB) plus a
  per-thread panel vector capped at 40 KiB; not a memory hotspot compared with table/grid
  allocations. `density_grid` (512 KiB output), `model_grid` (~1.9 MiB explicit export) and
  `export_tables` (~4.6 MiB explicit export) are user-requested outputs, not hidden peaks.
