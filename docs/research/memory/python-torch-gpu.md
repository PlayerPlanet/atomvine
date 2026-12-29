# Memory profile: Python-facing inference, autodiff, Laplace/Bayes, GPU selection and torch backend

Branch: `v03/memory-profile` based on `origin/v0.3.0` (`b13e397`). Scope: `src/atomvine/_bicop.py`,
`_inference.py`, `_laplace.py`, `_autodiff.py`, `_util.py`, `gpu/*`, `torch/*`, `numpyro.py`,
`pymc.py`, `_core.cpp`, and the related tests/design docs.

Environment: Python 3.12.3, NumPy/SciPy installed, **PyTorch is not installed**. All CPU
measurements were taken with `benchmarks/memory/python-torch-gpu.py` in fresh subprocesses using
`/proc/self/status` `VmRSS`/`VmHWM`; no `scipy.stats` import was used for the data generators so
the import baseline is the real `atomvine` import, not SciPy's ~50 MB. Numbers below are MB =
MiB (`VmRSS` kB / 1024) unless bytes are explicitly shown. Torch/GPU tensor sizes and peak
allocations are exact dimension formulas from the code; they are marked **(static)** rather than
measured.

Reproducer:

```bash
/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python benchmarks/memory/python-torch-gpu.py --all
/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python benchmarks/memory/python-torch-gpu.py --scenario static
```

Only `benchmarks/memory/python-torch-gpu.py` and this report were written; no production files were
edited and nothing was committed.

---

## Baseline memory metrics

### Process / import baseline and fixed caches

| Command / scenario | RSS after | Peak delta / retained | Exact allocations / notes |
|---|---:|---:|---|
| `--scenario import --what atomvine` | 31.23 MB | +16.45 MB over 14.77 MB interpreter | Import of `atomvine` only, 0.059 s; `gpu`, `pymc`, `numpyro`, `jax`, `torch` not loaded. |
| `--scenario import --what gpu` | 65.64 MB | +50.86 MB over interpreter | **Loads `scipy.special`** (`scipy_special_loaded: true`) via `gpu/_model.py:16-19`; ~34.4 MB more than `import atomvine`. |
| `--scenario import --what scipy_special` | 63.79 MB | +48.99 MB over interpreter | Standalone cost of the import `gpu/_model.py` performs eagerly. |
| `--scenario import --what integrations` | 31.92 MB | +17.11 MB | `import atomvine.pymc, atomvine.numpyro`; `pymc/pytensor/jax/numpyro` all false (lazy imports preserved). |
| `--scenario gpu_model` | 71.52 MB | peak +10.76 MB | Retained `Model` arrays total **5,192,512 B** (4.95 MiB): `Phi` 958,464 B, `W` 18,432 B, `gAtom` **4,194,304 B (4 MiB)**, `gHg` 18,432 B, `ij/ik` 352 B each, etc. |
| `--scenario grid` `grid()` | 35.07 MB | +3.89 MB | `_inference.grid()` caches `PhiF`+`PhiD` as float64: 958,464 + 958,464 + 18,432 = **1,935,360 B** (1.85 MiB) plus Python/C++ model-grid overhead. |
| `grid` `model_moments(0)` | — | peak +2.16 MB, retained +0.92 MB | `NG=2304`, `PF=52`: `s,e,p` ~18 kB each, `d` 958 kB, `(d*p[:,None])` temp 958 kB, `cov` 21.6 kB. |
| `grid` `exact_log_partition_grid()` default `nodes=160` | — | retained +13.14 MB, peak +13.14 MB | `f` = **10,917,504 B** (`shape (26244, 52)`, 10.41 MiB), `w` = 209,952 B; returned arrays set read-only. |
| `grid` `exact_log_partition_grid` cache 4 entries (`160,120,100,80`) | 61.98 MB | total +30.8 MB since first | `lru_cache(maxsize=4)` at `_inference.py:493`; each `nodes` value retains a full `(nodes+2)^2 x 52` float64 feature grid. |
| `--scenario fit --n 50000` | 43.22 MB after fit | +4.02 MB over data-only RSS | C++ fit 0.005 s. `Bicop._state.data` retains **800,000 B** (`n x 2 x 8`), MAP Hessian 21,632 B. |
| same, `Bicop.to_dict()` | — | — | Python heap 91,281 B; JSON **59,033 B**, of which almost all is the 52x52 Hessian list (2,704 Python floats). |

### NumPy inference / tests / Laplace / serialization

| Command | Peak delta (HWM − pre-RSS) | Retained | Notes |
|---|---:|---:|---|
| `--scenario inference --op cov_ranks --n 20000 --reps 2` | **65.8 MB** (rep1: 55.3 MB; allocator plateau) | +11.3 MB first call, ~0 after repeat | `Bicop.covariance(margins="ranks")`. |
| `--scenario inference --op cov_ranks --n 100000` | **322.7 MB** (HWM 368.29 MB) | +6.39 MB | Linear in `n`; 0.393 s. Dominated by `_core.features_grad` + `rank_corrected_scores` temporaries. |
| `--scenario inference --op cov_known --n 20000` | 17.87 MB | +3.25 MB | `_core.features` (`n*52*8` = 8.3 MB) + `psi - mean` copy + `J`; compare with ranks above. |
| `--scenario inference --op cov_hessian --n 20000` | 3.85 MB | +2.93 MB | Only `model_moments` grid arrays (52x2304); no `n x 52` data allocation. |
| `--scenario inference --op standard_errors --n 20000` | 65.73 MB | +11.32 MB | Calls full `covariance(ranks)`. |
| `--scenario inference --op wald --n 20000` | 65.98 MB | +11.64 MB | Calls full `covariance(ranks)`. |
| `--scenario inference --op diagnostics --n 20000` | 3.81 MB | +3.18 MB | `model_moments` + two 52x52 `eigvalsh`. |
| `--scenario inference --op independence --n 20000` | 13.32 MB | +11.8 MB first | `_hermite_cols` (`_core.features` 8.3 MB + 14-column `column_stack`) then `one_step_gain` calls `_core.features` again. |
| `--scenario inference --op one_step_gain --n 20000` | 7.77 MB | +4.83 MB | One `_core.features(u)` (8.3 MB) then `.mean(axis=0)`. |
| `--scenario inference --op symmetry --n 5000` (`n_boot=2`) | **45.04 MB** | +39.6 MB first | Includes one-time C++ thread-pool startup (~35 MB; fresh `Bicop(theta).simulate(5000)` adds 34.7 MB), null pair h-table (2.42 MB + 0.10 MB guide), and per-bootstrap `rank_corrected_scores`; repeat call adds ~5.8 MB peak, no further retained growth. |
| `--scenario laplace --op post --n 3000` | 0.73 MB | +0.73 MB | Stores 3 arrays = **43,680 B** (`mean` 416 B, `covariance` 21,632 B, `precision` 21,632 B); transient copies add only ~0.7 MB. |
| `--scenario laplace --op logpdf_bands --n 3000 --n-draws 1000 --n-points 2000` | **33.13 MB** | +3.73 MB | Values matrix `[1000, 2000]` f64 = **16,000,000 B**; `np.quantile` copies it for partition another 16 MB. |
| `--scenario laplace --op band --n 3000 --n-draws 1000 --n-points 100` | 4.91 MB | +4.41 MB | 1,000 `Bicop(theta)` constructions + statistic values; per-draw arrays are tiny for 100 points. |
| `--scenario laplace --op mi_holdout --n 3000` | 13.30 MB | +13.30 MB | Almost entirely the one-time `exact_log_partition_grid` 11.13 MB cache. |
| `--scenario vine --d 5 --n 100 --op dict` | 1.09 MB | +1.09 MB | 10 edges, `json_bytes` 607,961, Python deep size **914,286 B** (91.4 kB/edge), vs structure-only **4,207 B**; `hessian` present on every edge dict. |
| `--scenario vine --d 5 --n 100 --op export` (all 10 edges, both directions) | **73.95 MB** over pre-export RSS | +27.78 MB after deleting returned arrays | One h-table direction = **2,417,856 B** (2.42 MB, `TSZ=302,232` doubles). `export_tables` returned 20 arrays = **48,357,120 B**; C++ `PairCopula` retains both h1/h2 tables after `prepare_many` (up to 48.36 MB total for 10 edges; fit already retained some, export added the missing direction). |

### Static torch / GPU selector footprint at representative sizes (no torch installed)

All numbers below are calculated from exact dimensions in `gpu/_torch.py`, `torch/*.py` and the
core table layout (`table_layout()`: `NC=384, NT=256, MS=392, NS=1176, NB=257, TSZ=302232,
NA=385, GK=65`).

| Component | Dimensions / worst case | Memory |
|---|---|---:|
| `_torch._model_tensors` resident per device (`gpu/_torch.py:87-110`) | `phi` f64 0.91 MiB + `phi32` 0.46 MiB + **`psi` f32 [2304, 52*52] 23.77 MiB** + `g_atom` 4.00 MiB + small | **30,617,760 B (29.20 MiB)/device**; lru_cache(maxsize=4) worst **116.8 MiB** |
| `psi` host build temporary (`gpu/_torch.py:95`) | `[2304, 52, 52]` float64 intermediate before float32 copy | **49,840,128 B (47.53 MiB)** peak per cache miss |
| `_stat_table_tensors` (`gpu/_torch.py:164-179`) | `u_of` + `G[n,9]` + `T[n,6]` | n=100k: **6.80 MB f32**, **12.80 MB f64** per entry; x4 cache worst 27.2/51.2 MB |
| GPU selector `hermite_stats` `pg` (`gpu/_torch.py:204-206`) | `[NH=9, 2d, n]` plus a permuted/reshape copy | d=20,n=100k: **288 MB f32 / 576 MB f64** peak (144/288 MB each copy) |
| GPU selector `atom_stats` (`gpu/_torch.py:289,304`) | `tv=[6,2d,n]` + two chunk gathers `[6,chunk,n]` | d=20,n=100k f32: `tv` 96 MB + `ta+tb` **614.4 MB** (f64 192 MB + **1228.8 MB**); plus several `[chunk,n]` (51/102 MB) intermediates |
| GPU selector h-tables / `table_eval` / re-rank (`gpu/_selection.py:477-501`) | `e=d-1` edges, `256x256` f64 tables, ~12 `[e,n]` temporaries | d=20,n=100k: h-tables returned 19.9 MB (~50 MB with temporaries), `table_eval` ~182 MB, stale prior-level locals ~80.7 MB, `cols0` 16 MB, re-rank copy ~30 MB |
| torch `_features` (`torch/_pair.py:125-134`) | ~150 elements/point peak (2x9 Hermite + 3x44 indexed/product + atom/cat temporaries) | **1200 B/point f64, 600 B/point f32** (n=100k: ~120 MB f64 before graph) |
| torch h-functions (`torch/_pair.py:249-276`) | broadcast `[m]` against `[m, 192]` quadrature nodes, then full `_features` on `m*192` points | m=chunk 8192 f64: **1.76 GiB** (f32 0.88 GiB); m=1000: **220 MiB**; `_conditional_cdf:320` cat keeps autograd graph over all chunks: n=10k **2.15 GiB**, n=100k **21.5 GiB** saved forward activations |
| `torch.Vinecop.logpdf` with default `checkpoint=True` (`torch/_vine.py:246-258`) | saves edge h1/h2 columns (~2*n*8 bytes/edge) | d=10,n=100k,E=45: **68.7 MiB**; d=20,E=190: **289.9 MiB** (without checkpoint it saves full h-function graphs per edge, dramatically more) |
| `torch.Vinecop` source dict (`torch/_vine.py:127,174`) | `vine.to_dict()` retains every edge's 52x52 Hessian list | ~91.4 kB/edge Python heap: d=10 45 edges ~4.1 MB, d=20 190 edges ~17.4 MB retained; structure-only equivalent ~4 kB total |
| `torch.VineSampler` tables (`torch/_sampling.py:378-395`) | per (vine, edge, direction): `TSZ=302232` doubles (f64 2.418 MB, f32 1.209 MB); guide 385*65*4 = 100.1 kB/edge | d=5 E<=10: device 12.1 f32 /24.2 f64 MB, host buf same, export arrays **48.4 MB**, C++ retained **48.4 MB**; d=10 E<=45: device 54.4/108.8 MB, export/C++ 217.6 MB, buf 54.4/108.8 MB; d=20 E<=190: device **229.7/459.4 MB**, guides 19.3 MB, host buf **229.7/459.4 MB**, export arrays **918.8 MB**, C++ retained **918.8 MB** |
| `VineSampler._build_guides` (`torch/_sampling.py:414`) | chunk=32, H `[32, 385, 257]` f64 + q/idx `[32,385,65]` | H **25.3 MB** + q/idx 6.4 MB each + temporaries (~50 MB per chunk) |
| `VineSampler` row state (`torch/_sampling.py:487-488,520-540`) | U+Z = `2*nslots*K*chunk_rows*dtype`; `_Comb`/gather [P,8] with P up to `1<<20` when K=1 | default `chunk_rows=1<<20`: U+Z **128 MB** at d=5/nslots=8 (f64), ~200–400 MB at d=10/d=20; `_Comb` transients ~64 MB idx +64 MB values +33/64 MB weighted per C call |
| `torch.Vinecop.to_torchvinecopulib` (`torch/_vine.py:430-482`) | grid `g x g`, full `_features` on `g^2` points | g=128: ~18.8 MiB f64 peak; g=256: ~75 MiB |
| PPL/autodiff Bicop (`_core.cpp:151-165,357-363`) | `logpdf_grad` always allocates `val[n]` + `gu[2n]` + **`gt[n,52]`** | `gt` = 416*n B: 0.42 MB at n=1k, 4.16 MB at n=10k, **41.6 MB at n=100k** per call (discarded by `_autodiff.py:30`) |

---

## Hot allocation map (file:line)

### NumPy inference / covariance / independence / symmetry

- `_inference.py:50-55` `grid()`: `_core.model_grid()` returns float64 `PhiD` and `PhiF` (promoted
  from C++ float32) each 2304x52 = 958 kB, plus `w` 18 kB; cached forever.
- `_inference.py:58-70` `model_moments`: allocates `s,e,p` (2304 each), `d` 958 kB, and the
  temporary `d * p[:,None]` 958 kB before `d.T @ ...`; peak ~2.2 MB.
- `_inference.py:332-358` `rank_corrected_scores`: `_core.features_grad` returns **three** `n x 52`
  arrays (`f,du,dv`, 3*416n B); `psi = f.copy()` (416n); per column `d[order]` copy, `np.cumsum`
  result, `/ n` temporary, `tail`, `cs[first]` gather, and `(d * x[:,None]).sum` temporary — peak
  ≈8–9 `n x 52` arrays = ~330 MB at n=100k (measured 322.7 MB). `cols` is sliced **after** the C++
  call (`_inference.py:343-345`), so symmetry's 8–28 columns still pay for all 52 feature
  derivatives and copy subsets out while the full arrays are alive.
- `_bicop.py:395` `covariance(margins="ranks")` discards the returned `f` but cannot avoid it;
  `_bicop.py:400-401` subtracts `psi.mean` with a temporary full-size array; `standard_errors`
  (`:408-414`) and `wald_test` (`:416-445`) call `covariance` again, repeating the whole peak.
- `_inference.py:364-376` `_hermite_cols`: `_core.features(u)` full `n x 52` array (416n B), then
  builds `a,b` `n x 7` copies via `column_stack`; `independence_test` then calls `one_step_gain`
  (`:471`), which invokes `_core.features(u)` a second time (`:481`).
- `_inference.py:379-393` `score_statistic`: `ac/bc` copies `n x 7`, `a[:,ja]*b[:,kb]` n x 28 temp,
  covariance 28x28; small vs rank correction.
- `_inference.py:406-471` bootstrap permutations call `score_statistic(a, b[rng.permutation(n)],
  pairs)` allocating a permuted `n x 7` copy per iteration; freed each iteration (peak, not
  accumulation).
- `_inference.py:474-485` `one_step_gain`: `_core.features(u)` full `n x 52` + `.mean(axis=0)`;
  uses `s0` cached 52x52 from `model_moments(0)`.
- `_inference.py:493-513` `exact_log_partition_grid`: constructs 162x162 points, calls
  `_core.features` on 26,244 rows -> 10.92 MB float64 array (plus 0.21 MB `ww`), cached with
  `lru_cache(maxsize=4)` keyed only by `nodes`; default calls from `mi_lower_bound` trigger it once.
- `_inference.py:539-546` `_symmetry_statistic`: calls `rank_corrected_scores(u, cols)` with only
  8–28 relevant columns (`max_degree=4`: 8 exchangeability / 10 radial; `max_degree=8`: 28 / 20),
  but still allocates full 52-feature/grad arrays; `X.T @ X` is `|cols|^2` tiny.
- `_inference.py:549-610` `symmetry_test`: `both = np.vstack([u, image])` 2n copy; per bootstrap
  `null.simulate(n)` (C++ h-inverse, builds lazy h-table for `null`), `to_pseudo_obs` (two argsorts
  in `_util.py:24-31`), then `_symmetry_statistic`; peak per iteration is temporary, the ~35 MB
  one-time C++ thread-pool/h-table init dominates first-call RSS.

### Bicop / Laplace / Bayes wrappers / nanobind boundary

- `_bicop.py:91-109` `Bicop.fit`: `as_unit_array` (may already copy if input not contiguous
  float64) then `np.array(u, copy=True)` into `_FitState.data` (16n B; 1.6 MB n=100k). `parameters`,
  `hessian`, `mhat`, `ridge` copy out C++ vectors into new NumPy arrays (52/2704 doubles).
- `_bicop.py:71-81` / `:335,358` / `:587-596`: Python `.tolist()` conversions (52 floats; 2,704
  Hessian floats ≈ 90 kB Python objects) across the nanobind `std::vector<double>` boundary.
- `_laplace.py:38-68` `LaplacePosterior`: copies `mean,covariance,precision`; `_from_bicop` requests
  `bicop.hessian` (C++ vector -> NumPy 21.6 kB copy), multiplies by `nobs` (new array), symmetrizes
  (temporary), calls `np.linalg.inv`, symmetrizes again, then `cls` copies all three arrays again.
  Final retained storage is only 43,680 B; all copies are tiny (tens of kB).
- `_laplace.py:70-83` properties recompute `standard_error`/`correlation` temporaries (52x52).
- `_laplace.py:96-107` `sample`: `rng.multivariate_normal(mean, cov, size=n_draws)` allocates
  `n_draws x 52` (416n B; small) and may factor the 52x52 covariance internally.
- `_laplace.py:103-150` `draw_bicops` / `band` / `logpdf_bands`: `draw_bicops` builds a list of
  `Bicop` Python/C++ objects (`Bicop(theta)` runs `PairCopula.log_partition` to get normalizer for
  every draw); `band` materializes `values` (`n_draws` x shape of statistic); `logpdf_bands`
  allocates `values[n_draws, n]` (8*n_draws*n B) and then `np.quantile` makes a full working copy
  for partitioning (another 8*n_draws*n B) -> measured 33.1 MB for 1000x2000; linear in `n` (1.6 GB
  at n=100k with defaults). `logpdf_bands` also calls `Bicop(theta)` and `as_unit_array(u)` inside
  the draw loop (validation scan and C++ a/b copies per call, 24n B transient per call).
- `_bicop.py:503-564` `mi_lower_bound`: crossfit fits one `Bicop` per fold (each retains its own
  `_state.data`), calls `_dv_terms` -> `logpdf(u)` + cached `exact_log_partition_grid` (11.13 MB).
- `_util.py:6-21` `as_unit_array`: `np.ascontiguousarray` only copies when conversion/layout needs
  it; then `u.min()`/`u.max()` full scans (no allocation). `_core` repeats `check_unit` scans.
- `_core.cpp:27-38` `to_numpy`/`to_numpy2` move a `std::vector<double>` into a capsule-owned buffer
  — no extra copy beyond the C++ result vector; `_core.cpp:58-73` `map_pairs` allocates only `n`
  output; `_core.cpp:77-91` `PairScratch` is 3*4096 doubles = 98 kB per thread, bounded.
- `_core.cpp:96-148` `map_pairs_table`: allocates `out[n]` + thread-local `a,b,z` blocks of 4096
  (98 kB/worker), normal scores computed in blocks; good.
- `_core.cpp:206-221` `features_grad`: allocates `f, du, dv` = **3*n*52*8 = 1248n B** (124.8 MB at
  n=100k) always.
- `_core.cpp:261-274,276-291,320-336`: `PairCopula.fit`, `.logpdf`, `.cdf` each allocate two
  `n`-vectors copying the interleaved `u` columns (`a,b`) plus output (`fit` also has fit state);
  at n=100k each call transients ~1.6–2.4 MB (two input copies plus output).
- `_core.cpp:357-363` + `:151-165`: `PairCopula.logpdf_grad` always allocates `val[n]`, `gu[2n]`,
  and **`gt[n*52]`** (416n B = 41.6 MB n=100k) even when the caller only needs the `u` gradient.
- `_core.cpp:541-570` `Vinecop.logpdf_grad`: copies each tree's `rows*52` gradient slice into a new
  `std::vector` (up to 416*n_edges B extra) before moving into NumPy; table path (`:572-588`,
  `logpdf_grad_table`) avoids `grad_theta` when `wrt_data` only.
- `_core.cpp:615-646` `Vinecop.export_tables`: `prepare_many(pcs, ..., num_threads)` called with
  default `dir_mask=3`** builds **both** h1/h2 tables and installs them in each `PairCopula`; then
  for every edge it copies both `T.h1` and `T.h2` into new NumPy arrays and returns the whole list
  (2*E*2.418 MB at f64; 918.8 MB for d=20 all 190 edges).
- `_core.cpp:389-393,378-385,490-653`: property bindings return fresh arrays/vectors; `fit_info`
  copies mhat/ridge vectors (52 doubles).

### PPL wrappers (`_autodiff.py`, `pymc.py`, `numpyro.py`)

- `_autodiff.py:29-31`: for `Bicop`, calls `model.logpdf_grad(u)` (allocates `lp[n]`, `gu[n,2]`,
  **`gt[n,52]`**) and discards `gt`. At n=100k this is 41.6 MB wasted per PPL evaluation.
- `_autodiff.py:32-34`: for `Vinecop` table path returns `lp[n]` + `gu[n,d]` (8*n*d B = 8 MB at
  n=100k,d=10); no `grad_theta`.
- `pymc.py:85-93` `CopulaGradOp.perform`: calls `copula_logpdf_grad_u`, keeps `gu`, discards `lp`.
- `pymc.py:111-125` `CopulaLogpOp.perform`: calls `copula_logpdf_grad_u`, keeps scalar `lp.sum()`,
  discards `gu` (`8nd`). Its `pullback`/`grad` (`:121-131`) builds a **new** `CopulaGradOp` each time
  (graph construction only; small Python objects), so a forward+backward evaluation runs the full
  copula gradient twice and materializes discarded arrays twice.
- `pymc.py:60-70` `_release_models` + `WeakSet`: compiled PyTensor caches can keep Ops/models alive;
  cleanup is only registered at interpreter exit.
- `numpyro.py:46-91` `_make_logpdf`: creates a fresh `jax.custom_vjp` + `jax.pure_callback` per call
  to `copula_logpdf`; `host` (`:49-53`) always calls `copula_logpdf_grad_u` (so a value-only
  NumPyro log-density still computes and returns the `[n,d]` gradient residual; Bicop also pays
  `gt`), and `callback` returns both scalar logp and full gradient through `pure_callback`;
  float32 path casts outputs (`:70-75`). Graph residuals retain `gu` for reverse mode.
- `pymc.py:178-214`, `numpyro.py:94-155`: wrappers keep inputs/outputs as needed by PyTensor/JAX;
  eager optional-dependency imports are lazy and measured at 31.92 MB baseline.

### GPU selector (static)

- `gpu/_model.py:16-19`: eager `from scipy.special import erfc` (fallback `math.erfc` exists at
  `:40-43`), pulling ~34 MB of SciPy into `atomvine.gpu` / `torch._pair` imports; `Model` arrays
  `gAtom` 4 MiB at `:246`, construction loop `:213-250`.
- `gpu/_torch.py:87-110` `_model_tensors`: caches per device; line `95` builds `psi` as full
  `[2304, 52, 52]` float64 NumPy temp (49.84 MB), then copies to float32 on device (23.77 MiB).
  `lru_cache(maxsize=4)` can retain 4x29.20 MiB = 116.8 MiB device copies across devices/models.
- `gpu/_torch.py:113-122` `_ridge` cache tiny (52 doubles); `:164-179` `_stat_table_tensors`
  caches `u_of/G/T` per `(n,model,device,dtype)` with maxsize=4; building `hermite(z_of).T.copy()`
  transiently duplicates ~14 MB at n=100k f64.
- `gpu/_torch.py:149-161` `rank_columns`: `_tensor` copies NumPy input (`np.array(copy=True)` at
  `:65`) into x `[n,d]` f64 (16 MB d=20,n=100k), clamp/multiply/int64 q temporaries, argsort int64
  perm, ranks, contiguous transpose -> several `8*n*d` tensors (~64–100 MB transient at d=20).
- `gpu/_torch.py:194-213` `hermite_stats`: `pg = g[:, cols]` (`[9, 2d, n]`), then
  `permute(1,0,2).reshape(...)` materializes a second copy `[2d*9, n]` (144 MB each at d=20,n=100k
  f32; 288 MB each f64), holds both simultaneously; `gram = (pg @ pg.T).to(float64)` then gathers
  `p x 44` (small).
- `gpu/_torch.py:265-318` `atom_stats`: `tv = tables.T[:, cols]` `[6,2d,n]` (96 MB f32/192 MB f64
  d=20,n=100k); per chunk `fn(tv[:,ia], tv[:,ib])` gathers two `[6,chunk,n]` tensors = 614 MB f32 /
  1229 MB f64 at chunk=128; compiled path pads tails to fixed chunk (`:298-303`), so short higher
  trees still allocate full chunk; inside `_atom_chunk_impl` (`:224-243`) each atom allocates
  `[chunk,n]` intermediates (log/arg/term) in addition.
- `gpu/_torch.py:331-374` `Newton`: holds references to cached model tensors/Psi, allocates
  `ridge/ridge2/hess_diag` tiny; `objective` (`:355-370`) allocates `[p,NG]` logits/softmax
  (~3.5 MB f64 p=190) and line search `e1` repeatedly; `hessian` (`:372-374`) creates `[p,2704]`
  float32 then float64 (~2/4 MB p=190) and `[p,52,52]` (~4.1 MB) matrices; peak ~20 MB.
- `gpu/_torch.py:455-474` `h_tables`: allocates `th[e,9,9]`, `t1[e,256,9]`, then `dens[e,256,256]`
  f64 = 524 kB/edge, then `hu_given_v`/`hv_given_u` copies/cumsums/divisions; all `e` chosen
  edges at once -> at d=20 tree 0 `e=19`: returned hu,hv = 19.9 MB, transient ~50 MB.
- `gpu/_torch.py:477-500` `table_eval`: `[e,n]` f64 intermediates (`ap,k,fr,bp,b0,fb,bl,bh`, col
  `hi`, `lo` and products) ~12 arrays = 182 MB at d=20,n=100k; `flat = table.reshape(-1)` view.
- `gpu/_selection.py:336-341` `cols0`, `StatTables`, `Newton`; `:354-361` Python candidate lists;
  `:367` `cols = torch.stack((ranks1,ranks2),dim=1).reshape(-1,n)` allocates `[2d,n]` int64 (32 MB
  d=20,n=100k); `:378` pairs; `:406` Newton; `:408-448` small host/MST arrays; `:477-483`
  `theta = fit.parameters[chosen_t].clone()` doubles an already-copied advanced-index tensor (tiny);
  `:485` h_tables; `:487-495` `ua/ub` gathers + h1/h2 each `[e,n]` (15–30 MB each at d=20,n=100k);
  `:497-501` stack/transpose/contiguous + rank_columns of `[n,2e]` (additional ~60–90 MB);
  `:337,343` `cols0` local kept alive for whole `select` while `ranks1/ranks2` alias it; prior
  iteration `hu,hv,ua,ub,h1,h2` locals are not cleared before the next level's stats (~80.7 MB at
  d=20,n=100k); `:507-515` CPU fallback runs while GPU locals/caches still referenced.

### torch differentiable pair / autograd (static)

- `torch/_pair.py:55-64` `_model`: cached per `(device,dtype)`, copies `Phi/W/ij/ik/amu/asd`
  (float64 phi 0.96 MB; ~1 MB per dtype/device, `log_w` derived).
- `torch/_pair.py:86-90` `_hermite`: builds 9-term list (`9*n` elements), stack makes another copy;
  under autograd each recurrence step saves intermediates (`z` and previous terms).
- `torch/_pair.py:93-122` `_atom_values`: for each of 8 atoms computes `torch.log(cu)`,
  `torch.log(cv)`, `torch.log(arg/a2/x/y/...)` fresh (≈32 log/clamp ops per point); each forward
  intermediate is a `[...]` tensor and under autograd each op saves tensors, so graph memory is
  several multiples of the forward activation; output list of 8 then `stack` copy.
- `torch/_pair.py:125-134` `_features`: holds `hu`, `hv` (2*9*n elements), builds indexed
  `hu[...,ij]`/`hv[...,ik]` (2*44*n) and product (44*n), computes atoms (8*n + intermediates),
  subtracts/divides, then `cat` (52*n) while Hermite result (44*n) and atoms (8*n) live. Peak
  ~150 elements/point = 1200 B/pt f64 (derived in script static); no-grad frees after return,
  autograd saves operands for every elementwise op.
- `torch/_pair.py:137-147` `log_partition`: `theta @ phi.T` -> `[P,2304]` logits (18.4 kB per row
  of `theta`), `logsumexp` softmax saved for backward; tiny relative to `_features`.
- `torch/_pair.py:150-182` `logpdf`: `broadcast_tensors` views; `phi = _features(u,v)` (full
  feature map); `einsum` output `[P,...]` retains `phi` for backward; when `log_normalizer is None`,
  recomputes `log_partition(theta)` per call (small logits but graph node per edge/call).
- `torch/_pair.py:197-207` `_composite_rule`: caches nodes/log-weights `[panels*nodes]` (192*8 B
  f64 = 1.5 kB/entry) maxsize=8; negligible.
- `torch/_pair.py:223-236` `_clip_densities`: full_like `cond` endpoints and calls `logpdf` on `m`
  points (not `m*192`); small.
- `torch/_pair.py:239-257` `_log_total`: `s` is an expanded `[m,1] -> [m,192]` view, then
  `torch.special.ndtr(s)` materializes `[m,192]`; `_log_density` broadcasts `cond[m,1]` and
  `ndtr(s)[m,192]` and calls `logpdf` -> `_features` on **`m*192` points**. `log_phi` and
  `logsumexp` are `[m,192]` (25 MB at m=8192 before features).
- `torch/_pair.py:260-284` `_log_partial`: `s = -ZCLIP + width[:,None]*s_nodes[None,:]` is a
  freshly allocated `[m,192]` tensor (not a view), plus `ndtr(s)` `[m,192]` and `_features` on
  `m*192` points; repeated every Newton iteration in `_hinv_solve`.
- `torch/_pair.py:287-321` `_conditional_cdf`: flatten/broadcast views; `block(lo,hi)` computes
  `_log_total` + `_log_partial` on `m<=chunk` rows; when `n>chunk`, `torch.cat([block(...)])
  builds all block outputs and, with autograd enabled, the **graphs of all chunks stay alive**
  until backward (chunking bounds per-block temporary peak, not total saved activations). Default
  `chunk=8192`; `n_panels*n_nodes = 192`.
- `torch/_pair.py:379-425` `_hinv_solve`: forward equation solves under `torch.no_grad()` in
  `_Hinv.forward:451-471` chunked over rows; per Newton iteration allocates `_log_partial` on
  `m*192` points (`m=chunk`), plus `_clip_densities`; `coarse` rule uses 8 nodes.
- `torch/_pair.py:428-506` `_Hinv`: `forward` saves `cond, y, theta` via `ctx.save_for_backward`
  (`:472`); `backward` (`:480-506`) calls `_conditional_cdf` with grad enabled on the **entire**
  `n` (all chunks' graphs) to get `slope` (with `retain_graph=True`) and then input/theta grads;
  peak at n=10k/100k is the full `n*192` feature graph (static: 2.15/21.5 GiB f64 forward
  activations), plus second `autograd.grad` traversal.
- `torch/_pair.py:608-649` `Bicop`: tiny; stores parameter tensor and optional normalizer.

### torch vine / sampling (static)

- `torch/_vine.py:111-168` `Vinecop.__init__`: keeps `_source_trees` full serialized dict (`:127`),
  converts edge params to Python lists then `torch.tensor` (`:131-155`), builds `_by_nodeset`
  duplicating node-set keys (`:157-167`).
- `torch/_vine.py:172-175` `from_vinecop`: calls `vine.to_dict()` producing hessian-laden dicts
  for every edge (measured ~91 kB/edge Python heap) and then retains `_source_trees`; structure-only
  is ~4 kB for d=5. `to_dict` itself creates transient Python float lists (2,704 per edge).
- `torch/_vine.py:202-260` `logpdf`: `cols` list of `(u[:,j],u[:,j],(j,j))` views; each tree
  computes edge `logpdf`, `hfunc1`, `hfunc2` (`step` closure `:246-251`) and accumulates `total`;
  `next_cols` holds two `[n]` tensors per edge; `checkpoint` (`:253-254`, default True) saves
  inputs rather than full h-function graph, but h outputs from all trees are still retained by
  autograd/checkpoint inputs (~16nE B; d=20,n=100k,E=190 ~290 MiB). Without checkpoint, each
  edge's full `n*192` h-function graph is retained.
- `torch/_vine.py:267-300` `_conditional`: memoises conditional CDF `[n]` tensors by
  `(var, frozenset)`; `rosenblatt` (`:316-331`) keeps `U`, `memo`, `W` (all `[n]` tensors) for the
  call; `inverse_rosenblatt` (`:333-398`) keeps `U`, `memo`, `p` and composes `hinv1/hinv2`
  (each with implicit-function backward graph).
- `torch/_vine.py:401-523` `to_torchvinecopulib`: `axis`, `grid_u/v` views; per edge
  `uu.reshape(-1)`/`vv.reshape(-1)` force contiguous copies of `g^2`; `logpdf` on `g^2` points
  (full `_features`, measured static 18.8 MiB at g=128, 75 MiB at g=256); per-edge `pdf_grid`,
  cdf/h grids `[g,g]` copied into target `bcp` buffers (small vs features).
- `torch/_vine.py:526-557` `to_vinecop`: copies source edge dicts, per-edge
  `parameters.cpu().numpy().tolist()` and `log_partition(theta)` scalar recompute; transient Python
  lists per edge; small for d<=20 but avoidable batch.
- `torch/_sampling.py:29-42` constants: actual table layout gives `TSZ = 257*1176 = 302,232` doubles
  per table direction (2.418 MB f64 / 1.209 MB f32), `GUIDE_SIZE=25,025` float32 (100 kB/edge).
- `torch/_sampling.py:295-375` `VineSampler.__init__`: `_export` builds `tab` `[K,E,TSZ]` and
  `gde` `[K,E,GK+1,NA]` on device (`:380-381`), and `_levels_dev` copies schedule arrays; stores
  `keys/remap` small.
- `torch/_sampling.py:378-396` `_export`: allocates full host `buf[E,TSZ]` in target dtype (even
  when device is CPU), calls `v._v.export_tables(edges)` returning **both** h1/h2 NumPy arrays for
  every edge simultaneously (`arrs` dict), then fills `buf` row by row and copies `buf` into
  device `tab[k]`. Peak host = `arrs` (2*E tables) + `buf` (E tables) + C++ retained tables; per
  vine in a batch loop; device `tab` scales with K.
- `torch/_sampling.py:398-430` `_build_guides`: per chunk of 32 edges allocates `H` view+cumulative
  `[c,NA,NB]` contiguous (`:414`, 25.3 MB at f64), `q` `[c,NA,GK+1]` (6.4 MB), `idx` int64
  (6.4 MB), `h0,h1,den,safe,frac,pos` `[c*NA, GK+1]` temporaries; guide values written to `gde`.
- `torch/_sampling.py:441-455` `_as_input`: finite and range checks create boolean masks of input
  shape; no persistent allocation beyond `x`.
- `torch/_sampling.py:465-482` `_run`: if `n > chunk_rows`, allocates full `out=empty_like(x)`
  plus per-chunk result; if `n <= chunk_rows`, returns `_run_chunk(...).contiguous()` which
  duplicates the output layout once (res `[d,K,m]` permuted -> contiguous copy).
- `torch/_sampling.py:484-512` `_run_chunk`: allocates `U`,`Z` `[nslots, K*m]` dtype (2*N*nslots
  elements), `model`/`rows` arange `[K*m]`, result gather `U[out_idx]` and permute; `N=K*m` scales
  with batch size K; default chunk_rows=1<<20.
- `torch/_sampling.py:514-540` `_levels_torch`: `step = max(1, (1<<20)//max(1,K*m))`; each op
  block builds `tid`/`c`/`a` `[nb,K*m]` int64 index tensors (up to 1<<20 elements each = 8 MB per
  tensor, ~5–6 tensors) and calls `eval_torch`/`inverse_torch`; `_Comb` (`:163-171`) constructs
  `base` `[N]` int64 (8 MB), `w=_stencil` `[N,8]` f64 (64 MB at N=1<<20), and each `__call__`
  allocates `idx [N,8]` int64 (64 MB) and gathers `T[idx] [N,8]` f64 (64 MB) before multiplying
  and summing; `inverse_torch` calls `C(...)` ~13 times per block sequentially -> ~200 MB
  transient per call plus 64 MB persistent `w`; batched K>1 multiplies N (and if K*m>1<<20,
  `step` becomes 1 and block points exceed the nominal budget).
- `torch/_triton.py:293-360`: no extra per-row global buffers; launches read/write the preallocated
  `U/Z` slot storage and small `C/levels/remap` tensors. Near-optimal for memory on CUDA.

---

## Top findings, ranked by expected memory savings vs risk

| # | Finding (main refs) | Memory at a reference size | Proposed change | Expected saving | Risk |
|---:|---|---|---|---|---:|
| 1 | torch h-functions broadcast full 52-feature map over 192 quadrature nodes; autograd chunks retain all graphs (`torch/_pair.py:125-134,239-284,287-321,379-506`) | default chunk 8192: **1.76 GiB** f64 /0.88 GiB f32 peak; m=1000: 220 MiB; full graph n=10k 2.15 GiB, n=100k 21.5 GiB | Lower default `chunk` to ~256–512; compute log-density without materializing 44 Hermite columns over `[m,192]` (accumulate per Hermite term); checkpoint per block in `_conditional_cdf` and compute inverse backward per block | 1.5–1.7 GiB immediate peak at default chunk; multi-GB autograd graph; still touch more for n large | Low for chunk default; medium-high for factorized/checkpointed autograd |
| 2 | `VineSampler` exports both h-directions for every edge, keeps all NumPy arrays + full host buffer + both C++ tables; device tables scale K (`torch/_sampling.py:378-396`, `_core.cpp:615-646`) | d=5 measured: export peak **+73.95 MB**, returned 48.36 MB arrays, C++ retains 48.36 MB; d=20 worst: device **459 MB** f64/230 MB f32, host buf 459 MB, export arrays 919 MB, C++ 919 MB, guides 19 MB; K vines multiplies device tables | Direction-aware/streaming export binding (only needed direction, chunk edges straight into staging buffer/device), optionally release C++ tables after export (`release_tables` exists), guard/auto-chunk `K`, keep f32 path from f64 staging | d=20 f64: ~1.4 GB host peak + ~0.9 GB C++ retained (plus f32 halves device tables); d=5 host peak from 74 MB to ~25 MB | Low for direction/streaming; medium for release (lazy rebuild changes CPU state/caches) |
| 3 | GPU selector atom chunk gathers `tv[:,ia]`/`tv[:,ib]` of `[6,chunk,n]` plus full `tv=[6,2d,n]` (`gpu/_torch.py:265-318`) | d=20,n=100k,chunk=128: `ta+tb` **614 MB f32 /1.23 GB f64**, `tv` 96/192 MB; compiled path pads tails to full chunk; per-atom `[chunk,n]` intermediates | Cap effective chunk by elements (`chunk_pairs*n <= 2–4M`, fixed per selection) or tile rows in `atom_stats`; gather directly from `tables.T` for pair columns instead of full `tv` | ~450–540 MB f32 (up to ~1.1 GB f64) at d=20,n=100k + 96–192 MB tv | Low-medium: adaptive chunk changes compile cache shape; row tiling changes reduction order slightly |
| 4 | GPU selector `hermite_stats` gathers all columns then permutes/reshapes a second full copy (`gpu/_torch.py:194-213`) | d=20,n=100k: `pg` **288 MB f32 /576 MB f64** peak (144/288 MB each copy) | Accumulate Gram in column blocks (e.g. 2–4 columns), writing only needed block cross-products; dedupe identical columns at level 0 (`ranks1 is ranks2`) | ~260–550 MB peak at d=20,n=100k; ~half at level 0 from dedupe | Medium: changes GEMM summation order; validate parity tolerances |
| 5 | GPU selector per-level temporary heap: `table_eval`, all-edge `h_tables`, re-rank copies, stale prior-level locals, `cols0`; `rank_columns` copies (`gpu/_selection.py:337-343,477-501`, `_torch.py:149-161,455-500`) | d=20,n=100k: h_tables returned 19.9 MB (~50 MB transient), `table_eval` ~182 MB, stale locals **80.7 MB**, `cols0` 16 MB, re-rank ~60–90 MB, rank_columns ~64 MB transient | `del` per-level locals and `cols0` after use; chunk `table_eval` over edges/rows; build h-tables per edge/block and evaluate immediately; reuse/release `rank_columns` buffers; avoid `_tensor` NumPy copy on CPU | ~100–300 MB peak at d=20,n=100k | Low for deletes/edge chunking; medium for h-table/table_eval row chunking |
| 6 | NumPy covariance / rank-corrected scores allocate `features_grad` 3×`n×52`, `f.copy()`, and multiple full-size temporaries; subset cols sliced only after full C++ call (`_inference.py:332-358`, `_core.cpp:206-221`) | measured **322.7 MB** peak at n=100k (65.8 MB at n=20k); ~8–9 `n×52` arrays live; `standard_errors`/`wald` repeat; symmetry per bootstrap computes all 52 even for 8–28 cols | In-place use of `f` as `psi`, `np.cumsum(..., out=...)`, `/=` in place, `x @ d` instead of `(d*x[:,None]).sum`, avoid `cs[first]` temp via `take`/chunk; add `features_grad` column/subset path in C++; reuse `_core.features` between `_hermite_cols` and `one_step_gain` | ~110–140 MB at n=100k (~35–45% reduction, peak ~180–220 MB) for covariance; 2–6x lower symmetry bootstrap feature memory; ~8 MB at n=20k independence | Low for temp elimination/in-place (check rounding); medium for C++ subset API |
| 7 | Bicop `logpdf_grad` computes/writes `gt[n,52]` that `_autodiff` discards; PyMC/NumPyro forward and backward each recompute full gradient and discard half (`_core.cpp:151-165,357-363`, `_autodiff.py:29-34`, `pymc.py:85-131`, `numpyro.py:49-90`) | `gt` **41.6 MB** at n=100k per Bicop call; Vinecop `gu` 8 MB n=100k,d=10; PyTensor forward+backward do two full calls | Add `wrt_theta`/`wrt_data` flags to Bicop/Vinecop bindings (skip `gt`/`lp` allocation); have PyMC `CopulaLogpOp.perform` call logpdf-only and `CopulaGradOp` grad-only; combine logp+grad outputs in one Op or cache per input; for NumPyro avoid discarding Bicop `gt` | 41.6 MB per Bicop PPL call; 8 MB per Vinecop forward/backward; roughly halves peak host allocations per HMC step | Low for C++ flags and logp-only call; medium for Op fusion/caching |
| 8 | torch `_atom_values` recomputes directional logs/reciprocals per atom; `_features` keeps ~150 elements/point and a large autograd graph (`torch/_pair.py:86-134`) | ~1200 B/point f64 forward peak (120 MB n=100k), several × for graph; ~32 log/clamp ops per point | Precompute 4 directional logs (`log(u),log(1-u),log(v),log(1-v)`) and their second logs/reciprocals once, reuse across all 8 atoms; share clamped `u,v`; optionally build Hermite products into preallocated chunked buffers | ~20–40% lower atom forward/graph memory; faster too | Medium: must preserve clamp_min semantics and exact values; validate `gradcheck` and finite differences |
| 9 | GPU model/torch static caches & eager SciPy import (`gpu/_model.py:16-19`, `gpu/_torch.py:87-122,164-179`) | `atomvine.gpu` import **65.64 MB** vs `atomvine` 31.23 MB (SciPy.special +34 MB); `psi` build temp **49.84 MB** per cache miss; model tensor cache worst 116.8 MiB; stat-table cache worst 51.2 MiB | Remove eager `scipy.special.erfc` import, use existing `math.erfc` vectorized fallback (only ~304 calls at model build); build `psi` in row chunks casting each to float32; cap/evict caches or shrink maxsize | ~34 MB RSS every gpu/torch process; ~44 MB peak per device cache miss; bounded cache savings 50–100 MB worst case | Low: same math (chunked f64->f32 identical); scipy removal behavior change only import cost |
| 10 | `VineSampler` row chunk default is large and batched K multiplies it; `_Comb` materializes `[N,8]` index/value/weight temporaries (`torch/_sampling.py:163-171,295-375,484-540`) | default `chunk_rows=1<<20`: U+Z ~128 MB at d=5 (nslots 8), 200–400 MB at d=10/20; `_Comb`/gather ~200–300 MB transient per call; K batch multiplies all | Scale `chunk_rows` down by `K` and cap `K*chunk_rows*nslots`; lower default e.g. `1<<18` or auto budget; combine 8 stencil nodes in a loop over `CO=8` accumulating `[N]` outputs instead of `[N,8]` gathers | ~2–4x lower sampler peak, especially batched K; ~64 MB persistent `w` + ~130–190 MB per C call at P=1M | Medium-low: loop order changes tiny floating sum; test CPU-core tolerance 1e-10; no schedule change |
| 11 | `LaplacePosterior.logpdf_bands` stores `[n_draws,n]` and `np.quantile` copies it (`_laplace.py:131-150`) | 33.1 MB measured for 1000x2000 (16 MB values +16 MB quantile copy); 1.6 GB at n=100k defaults | Chunk rows of `u` for bands (compute draws once, loop row blocks, quantiles per block) and use `overwrite_input=True` for `np.quantile`; optionally stream `band` statistic per chunk | ~2x at measured size; bounds `logpdf_bands` to `O(n_draws*block_n)` (~8–32 MB) independent of n | Low: same per-row values, quantile identical with overwrite; validate test_laplace |
| 12 | `torch.Vinecop.from_vinecop` retains full `vine.to_dict()` including per-edge Hessians (`torch/_vine.py:172-175`, `_bicop.py:587-596`) | measured 914 kB Python heap for d=5/10 edges vs 4.2 kB structure-only (~91 kB/edge); d=20 ~17.4 MB retained + transient | Add compact edge serialization / `include_hessian=False` or build torch trees from `vine._edges` and parameters directly; keep full `to_dict` API unchanged | ~17 MB retained + peak at d=20; almost all dict heap | Low |
| 13 | `exact_log_partition_grid` caches 4 full feature grids (`_inference.py:493-513`) | default **11.13 MB**; 4 nodes values measured +30.8 MB | `maxsize=1` (or cache only default `nodes=160`); optionally compute log-partition via contracted features without retaining full grid if cache reused rarely | ~19–25 MB if multiple node counts used | Low (recompute when non-default nodes) |
| 14 | GPU fallback keeps GPU locals/caches alive during CPU refit (`gpu/_selection.py:507-515`); `GpuEdge.theta` `.clone()` redundant (`:477`) | fallback frame can retain 100s MB GPU tensors/tables; clone [e,52] tiny | Delete/free GPU tensors and `tables` before `_cpu_fallback`, drop `.clone()` on advanced-index result | dependent on failure path; avoids doubling peak during fallback | Low |
| 15 | `torch/_pair._Hinv`/`Vinecop` graph retention (`torch/_pair.py:472,480-506`; `torch/_vine.py:321-398`) | inverse backward full `n*192` graph (n=10k 2.15 GiB, n=100k 21.5 GiB); rosenblatt/inverse memo `[n]` per edge/tree | Chunk inverse backward per row block with per-block `autograd.grad` accumulating theta gradient; release memo entries after last use | Bounds inverse autograd memory to one chunk; large for n>=10k | Medium-high: gradient accumulation order/extra code, need gradcheck/finite-difference validation |

---

## Detailed proposals

### 1. Bound torch h-function quadrature memory (highest priority)

**What:** In `_conditional_cdf` (`torch/_pair.py:287-321`), `_log_total`/`_log_partial`
(`:239-284`) evaluate `logpdf(cond[:,None], ndtr(s)[m,192], theta, ...)` which calls `_features`
on `m*192` points. `_features` peaks at ~150 elements/point (f64 1200 B): m=8192 gives ~1.76 GiB
f64 (~0.88 GiB f32); even m=1000 gives ~220 MiB. `_Hinv.forward:451-471` is under `no_grad`, but
its per-Newton-iteration `_log_partial` has the same chunk peak. With autograd, `_conditional_cdf`
line 320 `torch.cat` keeps every chunk's graph alive, so saved activations scale with full `n`
(static ~2.15 GiB at n=10k, ~21.5 GiB at n=100k), and `_Hinv.backward:484` calls
`_conditional_cdf` on full `n`.

**What to change, in increasing scope:**
1. Reduce the default `chunk` from 8192 to ~256–512 (or introduce a point budget
   `chunk = max(1, budget // (n_panels*n_nodes))`); this is exact-equivalent, only changes block
   partitioning. At chunk=256 f64 peak estimate is ~55 MiB; at 512 ~110 MiB. The API already
   accepts `chunk` and tests `test_hfunc_chunking_is_exact` check chunk independence.
2. Avoid materializing the 44-column Hermite tensor for all `m*192` quadrature points. Since
   `u` (`cond`) is constant across the quadrature dimension, compute `hu = _hermite(zu)` for
   `m` points (`9m`) and `hv = _hermite(zv)` for `[m,192,9]`, then contract `theta` with the
   separable Hermite basis by accumulating over the 44 `(j,k)` terms into `[m,192]` (and compute
   atom terms with the broadcast `u,v` without concatenating a 52-column feature matrix). This
   removes the 3x44-feature temporaries; `_log_density`/`_features` need a contraction helper
   rather than a materialized feature map.
3. When gradients are required, wrap each block of `_conditional_cdf` in
   `torch.utils.checkpoint` (or a custom VJP) so the backward pass recomputes one chunk at a time
   instead of retaining all `n*192` graphs; for `_Hinv.backward`, compute slope and input/theta
   gradients per row block and accumulate theta grads.
4. Reuse `cond` features across `_log_total` and `_log_partial` (both evaluate the same `cond`).

**Expected savings:** Step 1 alone cuts the default forward/no-grad peak from ~1.76 GiB to
~55–110 MiB; step 2 reduces forward peak further and speeds h-functions; step 3 turns the
multi-GiB inverse/vine autograd peak into O(block) graph memory. Step 2 also reduces compute
(each `cond` feature computed once per point instead of per quadrature node).

**Risks:** Step 1 no numerical change; possible small wall-time increase from shorter blocks
(more kernel launches); avoid changing compile shapes in hot loops. Step 2 must preserve exact
quadrature result (reduction order changes at roundoff ~1e-14; existing tests compare to CPU exact
at 1e-10/1e-13). Step 3 changes autograd memory/time trade-off (recompute) and must preserve
finite-difference/gradcheck tolerances; `hinv` currently deliberately forward no-grad and backward
implicit-function, so per-block accumulation must preserve that.

**Validation:** `tests/test_torch_pair.py` (`test_hfunc_chunking_is_exact`, hfunc/inverse gradcheck,
CPU exact comparisons), `tests/test_torch_vine.py` (checkpoint on/off parity, gradient tests);
add a memory assertion/probe on chunk=default vs small; run on CUDA and CPU CI.

### 2. Stream/direction-filtered h-table export in `VineSampler`

**What:** `VineSampler._export` calls `v._v.export_tables(edges, num_threads)` once per vine with
all edges. The binding (`_core.cpp:615-646`) calls `PairCopula::prepare_many(..., dir_mask=3)`:
it builds **both** h1 and h2 tables in each C++ `PairCopula` and returns both as fresh NumPy arrays
for every edge simultaneously. `_export` then allocates a second full host buffer `buf[E,TSZ]`
and copies it to device `tab[k]`. `TSZ=302,232` doubles (2.42 MB) per direction per edge (actual
layout: `NC=384`, `NS=1176`, `NB=257`). Measured d=5 all-10-edges export: 48.36 MB returned
arrays, **+73.95 MB peak**, +27.78 MB retained after deleting arrays (fit already had some tables;
full both-direction C++ retention is 48.36 MB). For d=20 all-190-edges worst case: 919 MB returned
arrays, 459 MB host buffer, 919 MB C++ retained, 459 MB device f64 (230 MB f32) per vine, plus
19 MB guides; K vines multiply device tables/guides and export loop.

**What to change:**
1. Add a direction-aware export binding (or change `export_tables` to accept per-edge direction
   requests / expose `prepare_many_dirs`): for each edge export only the direction required by
   the schedule (`keys` is `(tree, edge, direction)`); omit `h2` when only `h1` is needed. This
   halves returned arrays and C++ table memory for the common one-direction-per-edge case.
2. Stream/chunk the export into the device table rather than holding all `arrs` and a full `buf`:
   export batches of edges (e.g. 8–16) and copy each batch/edge into a preallocated `tab` slice or
   a small pinned staging ring; on CPU copy directly. Keep the existing single large transfer for
   small total sizes if transfer overhead matters, and use a size threshold.
3. After copying tables to device, release or make optional the C++ tables retained on the
   `Vinecop` (`PairCopula::release_tables` already exists and rebuilds lazily); avoid silently
   doubling memory just because `VineSampler` was constructed.
4. Add a guard/auto-chunk for `K` vines and document worst-case table bytes; consider building
   float32 tables on device directly from the float64 export without a float64 full staging buffer
   (currently C++ returns float64 even for `torch.float32`, then `buf` casts).

**Expected savings:** d=20 f64: ~1.38 GB host peak down to tens of MB; ~919 MB C++ retained can
be released; device tables remain 459 MB f64 / 230 MB f32 (f32 path halves device). d=5 measured
host peak from ~74 MB to ~20–30 MB. For K>1 batched vines, prevents K-fold growth of host export
and C++ retained memory.

**Risks:** Direction-aware export must match the schedule's direction mapping (`h_tables` h1/h2
indexing in `_sampling.py:390-393`); `release_tables` means a later CPU call recomputes tables
(lazy behavior already supported, but check no caller relies on table identity/caching); streaming
changes H2D transfer count/timing (only memory goal here).

**Validation:** `tests/test_torch_sampling.py` (table parity, batch of vines, float32), measure
`table_bytes/guide_bytes` and process peak before/after; add a test that exports a mixed-direction
vine and checks only requested tables are retained.

### 3. GPU selector: cap atom chunk / avoid full `tv` gather

**What:** `atom_stats` (`gpu/_torch.py:289,304`) does `tv = tables.T[:, cols]` (6 x 2d x n) and then
for each chunk gathers `tv[:, ia]` and `tv[:, ib]`, each shape `[6, chunk, n]` (stat dtype). At
d=20,n=100k,chunk=128,f32 this is 614.4 MB just for `ta+tb` (1.23 GB f64), plus 96/192 MB `tv` and
several `[chunk,n]` ~51 MB temporaries in `_atom_chunk_impl`. With `compile=True`, short tail
levels are padded to fixed `chunk` (`:298-303`), so even small tail trees pay full chunk memory.

**Proposal:** Compute an effective chunk size once per selection from the row count and a point
budget, e.g. `eff_chunk = max(1, min(chunk_pairs, budget_elems // max(n, 1)))` with
`budget_elems` ~2–4M (at n=100k, eff_chunk=16–32 -> ta+tb ~77–154 MB f32; at n=10k, 128 still
fits ~61 MB f32). Keep it fixed for the whole selection so `torch.compile` still sees one shape
per selection (note: changing between selections with different `n` creates new compiled graph
entries — bound compile cache or use row tiling to keep fixed shape). Alternatively tile `n` inside
`atom_stats` into fixed row blocks (e.g. 4096) and accumulate atom sums, which keeps the compiled
shape independent of `n` and bounds `[6,chunk,rowblock]` memory; this changes summation order over
rows (small float differences, within existing GPU tolerances `1e-5` mean log-likelihood / `5e-3`
density). Also gather pair columns directly from `tables.T` per chunk (`T[:, cols[pair_idx]]`)
instead of materializing `tv[6,2d,n]`, saving 96–192 MB at d=20,n=100k.

**Risks:** Compile shape/cache if adaptive chunk varies across `n`; row tiling changes floating
reduction order; tests compare selected edges and parameters within documented tolerances
(`tests/test_gpu_selection.py:test_full_depth_matches_cpu`, CUDA tests). Direct per-chunk gather
needs careful index mapping from `(tree,edge)` pairs to `cols` rows; verify identical atom stats
on reference for random pair lists.

**Validation:** Compare `GpuSelector` output with CPU reference and eager/compiled parity
(`tests/test_gpu_selection.py`, `ATOMVINE_TEST_COMPILE=1`), plus a helper memory assertion on
`atom_stats` shapes; check `stat_dtype` f32/f64 tolerance tests.

### 4. GPU selector: chunked Hermite Gram instead of full `pg` + reshape copy

**What:** `hermite_stats` (`gpu/_torch.py:194-213`):
```python
pg = g[:, cols]                      # [NH=9, nc=2d, n]
pg = pg.permute(1, 0, 2).reshape(nc * NH, n)  # materializes a second copy
gram = (pg @ pg.T).to(torch.float64)
```
At d=20,n=100k this holds 144 MB f32 (288 MB f64) + another 144/288 MB copy simultaneously.
`cols` at level 0 is `torch.stack((ranks1,ranks2))` where `ranks1 is ranks2` (`_selection.py:343,367`)
so half the columns are duplicates.

**Proposal:** Process columns in blocks `B` (e.g. 2–4 columns): gather `g[:, cols_block]` shape
`[9,B,n]`, transpose/reshape to `[B*9,n]` once, and accumulate block rows of the Gram matrix
against previously gathered blocks (or compute only needed `(j,k)` pair products per candidate).
Peak becomes `O(B*9*n*stat_dtype)` (~14–29 MB f32 at d=20,n=100k for B=4) plus Gram result ≤1–2 MB.
Also dedupe level-0 duplicate columns / build distinct column list once.

**Risks:** GEMM block sum order changes `mhat` at ~1e-7–1e-6 level (float32), which is within
documented tolerances; tests compare edge sets and parameters. Need to preserve `g[:, cols]`
semantics for non-contiguous column indices; block output matrix indexing must match `flat` lookup
in `hermite_stats`. Validation: run GPU selection parity tests and compare `hermite_stats` against
reference on random rank/candidate inputs.

### 5. GPU selector: release per-level temporaries and chunk table evaluation

**What:** In `select` (`gpu/_selection.py:336-501`), variables from one tree (`hu,hv,ua,ub,h1,h2,
theta,norm,...`) remain bound while the next tree allocates its `[2d,n]` cols, stats and Newton;
at d=20,n=100k ~80.7 MB of prior h-tables / `[e,n]` arrays stay live (plus `cols0` 16 MB for the
whole call because `ranks1=ranks2=cols0` aliases but `cols0` name persists). `table_eval`
materializes ~12 `[e,n]` f64 temporaries (~182 MB at d=20,n=100k); `h_tables` builds all
`e` tables simultaneously (~50 MB transient + 20 MB returned); rerank stack/transpose creates
~60–90 MB transients; `rank_columns` creates multiple `[2e,n]` f64/int64 arrays (~30–60 MB).

**Proposal:** (a) `del hu, hv, ua, ub, h1, h2` at the end of each level and drop the `cols0` alias
once `ranks1/ranks2` no longer need it (an extra local name retains previous buffers past the
point they are replaced); (b) drop the redundant `.clone()` at `:477` (advanced index already
copies); (c) chunk `table_eval` over edge blocks (e.g. 4–8 edges) or row blocks so its intermediate
arrays are bounded, and evaluate/write h columns edge-block-wise; (d) build h-tables in edge blocks
and immediately interpolate rather than returning all `e` tables at once; (e) in `rank_columns`,
process columns in blocks or reuse buffers; avoid `_tensor` copy when input is writable CPU NumPy
(but keep safe copy for read-only/non-CPU). (f) on the rare fallback path, delete large GPU locals
before `_cpu_fallback`.

**Risks:** Deleting locals is low risk; edge/row chunking in `table_eval` changes summation/index
order only trivially (interpolation identical per point), but must preserve shapes and masking;
chunking h-tables changes no values. Validation: `test_gpu_selection.py` full-depth/truncated/
mixed-independence parity and `test_two_trees_match_cpu`; compare `h_tables`/`table_eval` outputs
to current implementation on random parameters.

### 6. Python covariance / rank-corrected scores memory

**What:** `rank_corrected_scores` (`_inference.py:332-358`) is the dominant Python-facing
inference allocation: measured 65.8 MB at n=20k and 322.7 MB at n=100k. `_core.features_grad`
returns `f,du,dv` (3×416n B = 119 MB at n=100k); `psi=f.copy()` adds 39.7 MB; each column loop
allocates `d[order]`, `cumsum(...)`, division result, `tail`, `cs[first]` gather, and
`(d*x[:,None]).sum` (another ~5×39.7 MB), with only the peak alive at once. `covariance` discards
`f`; `symmetry_test` calls it with `cols` subset but `:343-345` computes all 52 columns first and
slices after the full C++ allocation.

**Proposal:**
- When the caller does not need `f` (covariance), return/use `psi` in place (no `f.copy()`):
  compute the rank correction into `f` or a single working array; in `_symmetry_statistic`, compute
  `f.mean(axis=0)` before modifying f or add a mode returning `(mean, psi)`.
- In each column loop, avoid duplicate temporaries: `tmp = d[order]`; reverse view; `np.cumsum(tmp,
  axis=0, out=...)` if writable; scale in place; replace `(d * x[:,None]).sum(axis=0)` with
  `x @ d` (BLAS gemv, output only 52 doubles); replace `tail[order] = cs[first]` with a direct
  `np.take`/chunked assignment to avoid the `cs[first]` full gather temporary if possible.
- Add a C++ `features_grad` variant taking a column subset (or bool mask) and directly returning
  only selected columns; for `symmetry_test` default degree 4 this reduces feature arrays from 52
  to 8–10 columns (and degree 8 20–28), and `rank_corrected_scores` no longer copies full arrays
  before slicing. For covariance all 52 columns are needed, so the in-place/gemv changes are the
  main win there.
- Reuse the `_core.features(u)` result from `_hermite_cols` in `one_step_gain` (its feature mean)
  to avoid the second full `n×52` allocation in `independence_test`.

**Expected savings:** n=100k covariance peak from ~323 MB to roughly ~180–220 MB (remove f
copy and ~3–4 temporaries; `features_grad` 119 MB + ~2 working arrays remain), ~110–140 MB saved;
symmetry per-bootstrap feature allocation reduced ~5–6x at degree 4. At n=20k covariance ~66 MB ->
~35–45 MB. `standard_errors`/`wald_test` inherit the same reduction per call.

**Risks:** Low for in-place/reordered same arithmetic, except `x @ d` may use BLAS order and differ
by ~1e-16 from sum; tests compare covariance/wald to tolerance (`test_guarantees.py`,
`test_inference`). `cumsum` with `out` on reversed views must be checked for writable/stride
support in supported NumPy versions. C++ subset API must preserve exact float64 feature bit values
for selected columns and thread safety.

**Validation:** `tests/test_guarantees.py` (rank-corrected scores, covariance, wald),
`tests/test_bicop.py`/inference tests; add a unit comparing `rank_corrected_scores` values before
and after on random data and a tracemalloc/VmHWM regression check at n=20k/100k.

### 7. PPL/autodiff: stop computing discarded `gt` / gradients

**What:** `_autodiff.copula_logpdf_grad_u` calls `Bicop.logpdf_grad` for Bicop, whose C++ binding
`_core.cpp:151-165` always allocates `val[n]`, `gu[2n]`, `gt[n*52]` (41.6 MB at n=100k) even though
`_autodiff.py:30` discards `gt`. PyMC's `CopulaLogpOp.perform` (`pymc.py:111-119`) computes full
`lp+gu` and discards `gu`; its `grad` uses a separate `CopulaGradOp` (`:121-131`) that computes
full `lp+gu` and discards `lp`; forward+backward therefore does two full evaluations and allocates
both outputs. NumPyro's callback (`numpyro.py:49-77`) always returns full `gu` via `pure_callback`
and computes Bicop `gt` discarded.

**Proposal:**
- Add `wrt_theta: bool = True` (and maybe `wrt_data`) to `PairCopula.logpdf_grad` binding /
  wrapper, or a gradient-only path that avoids writing `gt` when not requested; call it from
  `_autodiff` for Bicop and from PyMC grad op. Keep default `True` for public `Bicop.logpdf_grad`
  (`test_hfunc.py:test_logpdf_grad` expects 3 outputs). For Vinecop, `logpdf_grad_table` already
  accepts `wrt_data`; add/use a logp-only wrapper for forward (`pymc.py` can call `model.logpdf(u)`
  instead of `copula_logpdf_grad_u`; for Bicop too). In `_autodiff`, consider a `logpdf_only`
  function for callers that do not need the gradient.
- For PyMC, expose an Op with two outputs (`lp`, `gu`) or cache `(lp,gu)` for the current input
  so forward and gradient share one C++ call; at minimum stop discarding arrays and separate
  logp-only/grad-only ops.
- For NumPyro, keep the `custom_vjp` contract (fwd must return `gu` residual if grad is requested),
  but on Bicop use the no-`gt` path; consider caching the custom_vjp wrapper per model/method so
  repeated `copula_logpdf` calls do not recreate callback objects/jaxprs; provide value-only helper
  if users only evaluate log-density.

**Expected savings:** Bicop `gt` 41.6 MB at n=100k per call (and 4.2 MB n=10k); PyMC forward saves
`gu` 8 MB (Vinecop d=10) or 41.6 MB (Bicop) per call; roughly halves duplicate host allocations per
PyTensor leapfrog when both logp and grad are evaluated. On GPU, avoids host/device copies of
unused gradient in NumPyro value-only paths.

**Risks:** Low for optional C++ flags/logp-only calls (preserve default outputs and signatures).
Op fusion/caching in PyTensor needs care with graph cloning/compiled caches and model lifetime
(the existing `WeakSet`/atexit code in `pymc.py:60-70`); validate `tests/test_bayes_ops.py` and
`tests/test_hfunc.py:test_logpdf_grad`/`test_logpdf_grad_is_score`. NumPyro/JAX not installed here;
test in optional-extra environment.

### 8. torch `_atom_values`/`_features`: share directional feature computations

**What:** `torch/_pair.py:93-122` recomputes `log(uu)`, `log(vv)`, `clamp_min`, `1/(cu*cu)` and
logs for each of the 8 atoms; `torch.log` appears ~32 times per point. Under autograd each op
saves operands, multiplying graph memory; forward also keeps `hu`,`hv`, indexed arrays, atom list,
stack and `cat` simultaneously (~150 elements/point peak, 1200 B/pt f64).

**Proposal:** Compute the four reflected/clamped directions once (`uu`, `1-uu`, `vv`, `1-vv`), their
logs `lu0,lu1,lv0,lv1`, second logs `llu0/1,llv0/1`, and reciprocals once; derive Clayton and
Gumbel atom values from these arrays, preserving current `clamp_min(1e-300)` placement. Build
atoms into a preallocated `[...,8]` buffer or list using slices rather than `torch.stack`; optionally
compute the Hermite product feature block in chunks of the 44 terms and contract directly with
`theta` when the caller only needs `value` (shared with proposal 1). Reuse `hu`/`hv` without
keeping intermediate indexed copies alive.

**Expected savings:** Reduces atom forward activations and autograd saved tensors substantially
(tens of MB per n=100k single pair eval; graph percentage improvement); exact estimate depends on
PyTorch allocator/graph; also removes repeated compute.

**Risks:** Medium: numerical equivalence around clamps/tails must match existing values within
1e-12; autograd graph shape changes; validate `gradcheck` (hfunc/inverse/Bicop), finite-difference
gradient tests, and `test_torch_pair.py` value tests.

### 9. GPU/torch model caches and SciPy import

**What:** (a) `gpu/_model.py:16-19` eagerly imports `scipy.special.erfc` at module import; measured
`import atomvine.gpu` RSS 65.64 MB vs `atomvine` 31.23 MB, and `scipy.special` alone is 63.79 MB.
The module already has a pure-`math.erfc` fallback (`:40-43`). (b) `gpu/_torch.py:95` builds `psi`
as a 49.84 MB float64 host temporary then converts to 23.77 MiB float32 device tensor; `_model_tensors`
is lru-cached maxsize=4 (up to 116.8 MiB device resident). (c) `_stat_table_tensors` caches up to
four `(n,model,device,dtype)` entries (up to 51.2 MiB f64 at n=100k).

**Proposal:**
- Remove the eager SciPy import; use the existing `np.vectorize(math.erfc, ...)` fallback (or
  `math.erfc` loop over the 48/256/3840 scalar calls at model construction). The only SciPy use
  is `erfc` evaluation for model constants; pure-Python vectorized cost is negligible. This saves
  ~34 MB RSS for every user importing `atomvine.gpu` or `atomvine.torch` (and makes the optional
  dependency genuinely optional at runtime).
- Build `psi` in row chunks (e.g. 256 grid rows), compute `Phi[chunk,:,None]*Phi[chunk,None,:]`
  in float64 and cast each chunk to float32 torch tensor; peak drops from ~50 MB to ~5.5 MB while
  producing identical float32 values.
- Bound cache sizes or key tables more tightly (`maxsize=2`, or cache `StatTables` by `n` with a
  memory budget), and document retained bytes; for `_model_tensors`, only one device/dtype per
  selection is normally used but multi-GPU processes accumulate up to 4 copies.

**Risks:** Low: SciPy removal changes no numerical results (verify `norm_cdf` values match to
1e-15 across model construction/selection tests); chunked float64 product cast to float32 is
bitwise same per element; reducing cache size can cause rebuild cost if users alternate `n`/dtype,
not correctness.

**Validation:** import RSS check (`atomvine.gpu` without SciPy); `test_gpu_selection.py` parity;
`gpu/_reference.py` comparisons; check `default_model()` arrays match current exactly.

### 10. `VineSampler` row chunk and `_Comb` temporaries

**What:** `VineSampler.__init__` default `chunk_rows=1<<20`; `_run_chunk` allocates U/Z of
`2*nslots*K*chunk_rows*elem` (128 MB for d=5,nslots=8 at default, ~200–400 MB for d=10/20; K
multiplies). `_levels_torch` `_Comb`/gathers materialize `[N,8]` index/value/weight tensors
(64 MB each at `N=1<<20` f64, 33 MB f32 weighted), and `inverse_torch` repeats ~13 gathers per
block; `step = max(1, (1<<20)//max(1,K*m))` exceeds the nominal point budget when `K*m > 1<<20`.

**Proposal:** Auto-scale `chunk_rows = min(chunk_rows, max(1, budget_rows // max(1, K)))` with a
moderate default (e.g. `1<<18`), and/or tile rows inside `_run_chunk`; in `_Comb`, compute the
8-node Lagrange combination by looping over `k` and accumulating into a `[N]` output, avoiding
`[N,8]` intermediate gathers and `self.w` persistent 64 MB; keep `_triton` path unchanged (it
already keeps registers only). Ensure `_run` avoids the extra `.contiguous()` copy when the
output can be returned in the desired layout (or allocate output directly and write transposed).

**Expected savings:** 2–4x lower device/host peak for large `n`/K; at default K=1,N=1M removes
~64 MB persistent `self.w` and ~130–190 MB per `C()` call. For batched K prevents quadratic
blow-up of row storage and `_levels_torch` block points.

**Risks:** Medium-low: changing sum order over 8 stencil terms changes last-bit rounding; sampling
tests compare CPU core to 1e-10 (`test_torch_sampling.py:test_matches_cpu_core`, float32 median
1e-5); `_Comb` output must stay identical for `inverse_torch` Newton tolerances. Chunk size is
user-visible default but does not change results. Validate CPU torch + Triton CUDA tests, batch
vines test, and memory probe.

### 11. Laplace `logpdf_bands` streaming and quantile copy

**What:** `LaplacePosterior.logpdf_bands` (`_laplace.py:131-150`) allocates `values[n_draws,n]`
(8*n_draws*n bytes; 16 MB measured for 1000x2000) then `np.quantile` partitions a copy (another
16 MB), so peak 33.1 MB measured. Defaults n_draws=1000 scale linearly with `len(u)`; n=100k ->
~1.6 GB. `band` similarly materializes all draw results; `draw_bicops` builds all Bicop objects.

**Proposal:** Draw parameter vectors once (`self.sample`), then loop over blocks of rows of `u`
(e.g. 1024–4096 rows), construct `Bicop(theta)` once per draw or vectorize pair evaluation across
rows, fill a block `values[n_draws, block_n]` and compute quantiles per block; use
`np.quantile(..., overwrite_input=True)` on block buffers. For `band`, if the statistic returns
arrays, chunk the input rows analogously; for scalar statistics no matrix needed beyond values.
Also avoid `self.correlation`/`standard_error` repeated allocations if called often (cache
optional; tiny).

**Expected savings:** At measured 1000x2000, peak 33 MB -> ~16 MB with `overwrite_input=True`
alone (saves quantile copy), and bounded to `O(n_draws*block_n)` (~8–32 MB) for arbitrarily large
`n` with row chunking (vs 1.6 GB at n=100k).

**Risks:** Low: chunking changes draw/row loop order only; quantile with overwrite returns same
values (destroys temporary `values` only); must preserve output dtypes/shapes and reproducibility
with `seeds`. Validate `tests/test_laplace.py` (`test_laplace_posterior_api` shapes, `logpdf_bands`,
`band`) and compare chunks vs unchunked.

### 12. Compact torch `Vinecop.from_vinecop` serialization

**What:** `torch._vine.Vinecop.from_vinecop` (`torch/_vine.py:172-175`) calls `vine.to_dict()`, which
for every fitted edge embeds the full 52x52 Hessian list (`_bicop.py:587-596`). Measured d=5/10
edges deep memory 914,286 B vs structure-only 4,207 B (~91 kB/edge); at d=20/190 edges ~17.4 MB
retained in `_source_trees` plus transient copying. The torch `__init__` only needs structure
(`a,b,s,var_a,var_b,conditioning`) and `parameters`/`log_normalizer` from `pair_copula`.

**Proposal:** Add an internal compact edge iterator/serializer (e.g. `Vinecop._to_torch_trees()` or
`to_dict(include_hessian=False)` / strip `pair_copula` to parameters+log_normalizer) and have
`torch.Vinecop.from_vinecop` use it; keep public `Vinecop.to_dict()` format unchanged. Also build
`params` tensor directly from `pair_copula.parameters` arrays instead of `.tolist()` per edge
(small transient, optional).

**Risks:** Low: structure/parameter values must remain identical; tests
`tests/test_torch_vine.py` (full/truncated, independent edges, `to_vinecop` roundtrip) cover.

### 13. Exact partition grid cache and small caches

**What:** `_inference.exact_log_partition_grid` (`_inference.py:493-513`) caches up to 4 full
feature grids (`nodes` dependent): default 11.13 MB measured, 4 entries +30.8 MB. `_model_tensors`
and `_stat_table_tensors` lru caches retain multiple large device tables (29.2 MiB/model and up to
51.2 MiB/stat table at n=100k f64).

**Proposal:** Set `exact_log_partition_grid` `maxsize=1` (or cache only nodes=160; recompute rare
other values), and add a bounded cache/size guard to `_model_tensors`/`_stat_table_tensors`
(e.g. maxsize 1–2 or explicit budget) with documentation. Low effort; savings depend on usage
patterns. Risk: extra recomputation time when alternating node counts/n; no numerical change.
Validate `tests/test_guarantees.py` MI tests and GPU selection tests.

---

## Things already near-optimal or not worth changing

- **C++/NumPy ownership moves:** `_core.cpp:27-38` moves `std::vector<double>` into NumPy capsules
  (no extra copy beyond result vector); `map_pairs`/`features`/`features_grad`/`logpdf` output
  buffers are moved, not copied twice. `PairScratch` and `map_pairs_table` block buffers are bounded
  at 4096 rows (~98 kB/worker) and discarded after each block; good.
- **`as_unit_array` / `to_pseudo_obs`:** `_util.py:6-21` only copies on dtype/layout conversion
  (`ascontiguousarray` is identity for contiguous float64); min/max validation scans but allocates
  nothing. `to_pseudo_obs` rank arrays are small (3 x int64 per input element) and required for
  stable ties; not a priority.
- **`fit_diagnostics` / `refine` / `cov_hessian`:** measured peak ~3.8 MB at n=20k, dominated by the
  52x2304 model grid and 52x52 eigendecompositions; grid is cached. `refine` uses the same
  `model_moments` plus small solves. No meaningful memory optimization beyond caching already done.
- **`_laplace.py` core arrays and copies:** stored `mean/covariance/precision` are only 43.7 kB;
  redundant `.copy()`/symmetrization in `_from_bicop` are tens of kB transient — negligible unless
  called in a tight loop. `sample()` output is inherently `n_draws x 52` (416 B/draw).
- **`independence_test` / `one_step_gain`:** peak 13.3 MB / 7.8 MB at n=20k, dominated by one/two
  `n x 52` feature arrays; only the duplicate `_core.features` call between them is worth a small
  cleanup. `score_statistic` rank checks are tiny.
- **`LaplacePosterior.band` with small statistics:** peak ~4.9 MB for 1000 draws x 100 points;
  only `logpdf_bands` (large `n`) needs the matrix/quantile fix.
- **`torch.Vinecop.logpdf` checkpoint default True:** this is the right default; without it each
  edge retains an `n x 192` h-function graph. The remaining ~16nE bytes of edge outputs are the
  cost of differentiable intermediates; only a full forward-replay (O(E^2) time) tradeoff would
  reduce it further. Keep default and document the formula.
- **`torch/_triton.py`:** no extra per-row global allocations; kernels read/write preallocated
  `U/Z` and small constant/level tensors. Good as-is.
- **`torch/_pair._composite_rule`:** tiny cached nodes/log-weights (≤1.5 kB/entry); no concern.
- **`gpu/_reference.py`:** explicitly the NumPy debug/reference twin, not a hot path; leave it.
- **`gpu/_torch._ridge` / `_composite_rule` small caches:** negligible bytes.
- **`torch/_pair.Bicop` wrapper:** only stores a 52-element parameter tensor and normalizer; no
  cache of activations; fine.
- **Standalone `atomvine.pymc` / `atomvine.numpyro` imports:** already lazy (measured 31.92 MB,
  no optional modules loaded), matching `tests/test_bayes_ops.py:test_integration_modules_do_not_import_optional_dependencies`.

---

## Validation notes / targeted tests

This environment has no torch, PyMC, JAX or NumPyro, so GPU/torch and PPL paths were assessed
statically and with `tests/test_bayes_ops.py` confirmed to skip optional integrations. For changes
above, run only targeted tests (avoid full suite per agent constraints):

```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python
# NumPy / inference / Laplace changes:
$PY -m pytest tests/test_laplace.py tests/test_guarantees.py -q
# Torch changes (CI with torch; CPU at minimum, CUDA for Triton/compile):
$PY -m pytest tests/test_torch_pair.py -q
$PY -m pytest tests/test_torch_vine.py -q
$PY -m pytest tests/test_torch_sampling.py -q
$PY -m pytest tests/test_gpu_selection.py -q          # CPU torch parity
$PY -m pytest tests/test_bayes_ops.py -q             # if pymc/jax extras installed
```

Useful assertions to add with each optimization: memory-bounded `chunk` hfunc/inverse values match
the current implementation to 1e-13; `GpuSelector` edge sets/parameters match CPU within the
existing tolerances; `VineSampler` table bytes and process/device allocations match the formulas
in `--scenario static`; covariance/wald numbers match before/after within ~1e-12; Laplace band
shapes/values match chunked vs unchunked.
