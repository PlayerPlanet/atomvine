# Random-search structure learning

Status: design note, nothing implemented. Read with `cpp/src/vine.cpp`,
`src/atomvine/_vinecop.py` and `src/atomvine/_controls.py` on `main`, and with
`docs/design/gpu-selection.md` on `collect/issue-4` (draft PR #7).

## Summary

- Vatter and Nagler (arXiv:2510.20035) sample vine structures at random, fit each on
  a training split, and keep the one with the best held-out log-likelihood. A
  discrete-argmin test (Kim and Ramdas, 2025) turns the held-out losses into a
  model confidence set (MCS), with a stated asymptotic guarantee. On six UCI
  datasets (d = 6 to 13) this beats Dissmann's algorithm, and averaging the vines in
  the MCS does better still. The price is M full fits instead of one greedy selection.
- Pfeifer and Kovács (arXiv:2512.14399) score a truncated vine by the "weight" of
  its first cherry tree after truncation. The weight is a sum of k-nearest-neighbour
  information-content estimates and needs no pair-copula fit. They build truncated
  vines greedily on that score. Against Brechmann's truncated Dissmann algorithm the
  in-sample log-likelihood comes out mixed (0.96 to 1.03 of Brechmann's). They report
  no held-out evaluation and no runtimes.
- atomvine is well placed for the first paper. A fit on a fixed structure needs
  d(d-1)/2 pair fits, each costing a few milliseconds. By the estimate in section 3,
  100 random candidates at d = 10, n = 100 000 take about 6–7 s on the 10-thread
  benchmark machine. pyvinecopulib with `tll` takes 25 s for one Dissmann fit at that
  size and an estimated 10+ minutes for the same search.
- Recommended first version (section 5.3): `Vinecop.from_data(..., matrix=)`
  (fitting a given structure, which atomvine lacks today), a uniform structure
  sampler, a C++ batch fit over candidates with a tree-1 cache, hold-out scoring and
  DA-MCS in NumPy. Leave out CV, ensembles, GPU and Trunc-Opt.

---

## 1. The papers

### 1.1 arXiv:2510.20035: Vatter and Nagler, "Throwing Vines at the Wall: Structure Learning via Random Search"

Verified on arxiv.org: title and authors (Thibault Vatter, Thomas Nagler) match. v1 is
from 22 Oct 2025 and v3 (current) from 19 May 2026. Section and equation numbers below
come from the arXiv HTML full text. The text read was the current HTML (v3 by the
listing), but the retrieval tool did not state the version, so check numbers against
v3 before quoting them in a paper.

**Problem (§1, §2.3).** There are 2^{(d-3)(d-2)/2-1} d! regular vines on d variables,
so exhaustive search stops being possible after a few variables. Greedy heuristics
(Dissmann et al. 2013; Kraus and Czado 2017) are still the default. Earlier
alternatives were either no better (information-criterion trees, tests of the
simplifying assumption, sampling of variable orders) or cost about as much as
exhaustive search (MCMC, neural networks).

**Setup (§3.1).** Let L be a loss, here the negative log-likelihood −log f(Z), or −log
f(Y | X) for regression. R′(V) is the expected out-of-sample loss of the density fitted
on D_train with structure V, *conditional on the training set*. The goal is a structure
that fits well, not recovery of a "true" one. The paper does not assume the data come
from a vine.

**Algorithm 1, hold-out random search (§3.2).**

1. Split D into D_train and D_val, with n_val = ⌊ηn⌋.
2. Draw candidate structures Θ = {V_1, …, V_M}.
3. For each V, fit f̂_{V,D_train} and compute R_val(V) = mean over D_val of L(f̂, z).
4. Return V̂ = argmin R_val(V).

The cost is O(M n d²). Candidates are independent, so the work parallelises over the
M candidates, and also over pair copulas within a tree. Truncating at a fixed level
makes the d dependence linear. Structures are drawn **uniformly over all R-vines**
with the algorithm of Joe et al. (2011) (Joe 2014, §6.13), which pyvinecopulib ships as
`RVineStructure.simulate`/`sample`. Any other sampler is allowed, including one that
looks at the training data, and the theory still holds. On cross-validation the paper
says it "naturally extends to cross-validation, [but] the additional computational
budget is better invested in evaluating more random candidates" (§3.2). Vatter's
advice to the user, to select by cross-validation, is the same idea. The paper's own
method and guarantees use a single hold-out split.

**Model confidence set (§3.3, Definition 3.1).** Let Θ* = argmin_{V∈Θ} R′(V). Several
candidates may be optimal, and Θ* is random through the training data.

> **Definition 3.1.** An α-level MCS is a random set Θ̂ ⊆ Θ with P′(V ∈ Θ̂) ≥ 1 − α,
> ∀V ∈ Θ*.

The guarantee is *marginal*: it holds for each optimal model separately. The stronger
uniform version, Θ* ⊆ Θ̂ with high probability, is set aside because it is harder to
achieve and tends to give larger sets (§3.3).

**The DA-MCS-marg procedure (§3.4, Algorithm 2, Appendix A.1, Algorithm A.3).** It uses
the per-observation validation losses L_{i,m} = L(f̂_{V_m,D_train}, Z_i) for
i = 1..n_val and m = 1..M, and the differences Δ^{(i)}_{m,k} = L_{i,m} − L_{i,k}. For
each candidate r:

1. Split the validation indices in order into I_1 = {1, …, ⌊N/2⌋} and
   I_2 = {⌊N/2⌋+1, …, N}.
2. On I_1, pick the strongest competitor m̂_{−r} = argmin_{m≠r} Σ_{i∈I_1} L_{i,m},
   breaking ties by the smallest index.
3. On I_2, compute T̂_r = (1/σ̂_{r,m̂}) · |I_2|^{−1/2} Σ_{i∈I_2} Δ^{(i)}_{r,m̂_{−r}}, where
   σ̂² is the sample variance of those differences on I_2.
4. Keep r in the set when T̂_r ≤ Φ^{−1}(1 − α).

This is a one-sided test of H_{0,r}: R′(V_r) ≤ min_W R′(W), inverted into a set. Done
naively it costs O(n_val M²). Appendix A.2 brings it to O(n_val M): compute the column
sums on I_1 once, keep the two smallest, and set m̂_{−r} to the smallest unless r is
the smallest, in which case use the second smallest. The paper uses α = 0.05.

**Proposition 3.2 (guarantees).** Assume lim sup_n max_V E′|L(f̂_{V,D_train}, Z)|³ < ∞.
Then (i) lim inf_n P′(V ∈ Θ̂) ≥ 1 − α for every V ∈ Θ*, and (ii) for every V* ∈ Θ* and
every a_n → ∞, P′(∃V ∈ Θ̂ : R′(V) − R′(V*) > a_n/√n) → 0. Both statements are
asymptotic in n, conditional on the training data, and assume **fixed M and d**.
Appendix B proves them with a Berry–Esseen bound for the Student statistic (Bentkus and
Götze), using that m̂_{−r}, chosen on I_1, is independent of the I_2 losses.

**MCS ensembles (§3.5).** The ensemble is f̂_Θ̂(z) = |Θ̂|^{−1} Σ_{V∈Θ̂} f̂_{V,D}(z). For a
loss convex in f (such as the NLL), Jensen's inequality gives R(f̂_Θ̂) ≤ mean R′ ≤
R′(V*) + O_P(a_n/√n). Regression applies the estimating-equation method of Nagler and
Vatter (2024) to the mixture on a grid of y values. Note that f̂_{V,D} in the
ensemble is the fit on all of D. In the reference code, survivors are refitted on the
full training set (Appendix C.2, step 4).

**Experiments (§4, Appendix D).**

- Data: six UCI datasets: Energy (n = 768, p = 8), Concrete (1030, 8), Airfoil (1503, 5),
  Wine (4898, 12), CCPP (9568, 5) and California housing (20 640, 8). For density
  estimation the label is stacked onto the features, so d = p + 1 runs from 6 to 13.
  Each dataset is split 80/20 into train and test; methods that need validation split
  the training part 75/25. Results are averaged over 10 seeds.
- Model: Kde1d margins, all pair copulas `tll` (pyvinecopulib), single-family.
- Baselines: Dissmann (|τ| MST) and Kraus and Czado (2017b) for density; Kraus/D-vine
  regression (`vinereg`) for regression. MCMC and neural methods are left out on cost
  and generality grounds.
- Methods: RS-B(M) is the best single vine; RS-E(M) is the MCS mixture, with
  M ∈ {50, 100, 500} and α = 0.05.
- Test NLL (Table 1): RS-E(500) is best on all six datasets, for example Energy −0.28
  against 1.95 for Dissmann and Concrete 6.49 against 7.14. **RS-B is worse than
  Dissmann on Wine (8.51 against 8.49 at every M).** Wine is the dataset with the
  largest d (13). On Wine, Dissmann is inside the 95% MCS in every replication (Fig. 3).
- Regression RMSE, MAE and CRPS (Tables 2–4) show the same pattern. Ensembling helps
  most for regression.
- Local perturbation sampler (App. D.3): each tree is drawn from P(T) ∝ Π|τ_jk| with
  Wilson's algorithm. This is pyvinecopulib's `tree_algorithm="random_weighted"`. It does
  slightly *worse* than uniform sampling (Table 6). The authors add that greedy methods
  can "fail catastrophically" when tree 1 is weak and the later trees are strong.
- Runtime (§4.5, App. D.2): training CPU time grows linearly in M. RS-B adds no
  inference cost; RS-E inference grows with the MCS size. One vine on Concrete takes
  0.357 s to train and 0.006 s for inference on one core. California takes about
  6.1 s per vine to train (`tll`, n ≈ 12 000 after the splits). The authors say that
  size needs cheaper pair fits, for example a coarse TLL grid before the MCS and a refit
  of the survivors (App. D.2). That is the bottleneck atomvine removes.
- Code: the `vinesforests` package, built on scikit-learn and pyvinecopulib, with
  `VineForestDensity`/`VineForestRegressor` and `da_mcs_marg` in `mcs.py` (App. C). It
  is in the supplementary material, not on PyPI as far as we know.

**Limitations (§5, and our reading).**

- Cost is M fits. The paper calls this modest for moderate d and says truly
  high-dimensional problems need truncation, sparsity or better samplers, which it
  leaves to future work.
- Theory holds for fixed M and d; letting both grow with n is open.
- Uniform sampling has only been tested at d ≤ 13. Its weakest result is at the largest
  d. Uniform random vines at d = 50 are almost never close to a good tree 1, so do not
  assume uniform search works there.
- The guarantee is marginal and asymptotic. The DA test halves the validation set, once
  to choose the competitor and once to test, which costs power.
- Choosing the minimum among M validation losses is optimistically biased, so the
  validation loss of the winner is not a test score.
- An MCS mixture is not a vine. It has no Rosenblatt transform and no single R-vine
  matrix, and cannot be converted to pyvinecopulib.
- All experiments use one pair family (`tll`) and one marginal model.

### 1.2 arXiv:2512.14399: Pfeifer and Kovács, "Trunc-Opt vine building algorithms"

Verified on arxiv.org: title and authors (Dániel Pfeifer, Edith Alice Kovács) match.
v1 is from 16 Dec 2025 and is the only version. **The arXiv listing has no journal
reference.** The brief describes it as "Information Sciences 2026", which the arXiv page
does not confirm; we did not check the publisher. Notation: the paper writes n for the
number of variables and m for the number of samples. Below we keep d and n for
consistency with the rest of this note.

**Idea (§1, §3).** A vine truncated at level t−1 is a regular t-order cherry-tree copula
(Theorem 2, from Kovács and Szántai 2016, 2017). Analytically, then, the truncated vine
is fixed by the *first tree after truncation*. Theorem 4 (§4.1) shows the converse:
every regular k-order cherry-tree distribution equals some vine truncated at level k−1.
Earlier truncated-vine algorithms (Brechmann et al. 2012; Brechmann and Czado 2013)
grow from tree 1 by |τ| and do not use conditional independences.

**Score (§2.1, §3, §4.2).** The information content is I(X) = Σ H(X_i) − H(X), which is
the mutual information when there are two variables. For a cherry-junction tree with
clusters 𝒦, separators 𝒮 and multiplicities ν_S, Theorem 3 (eq. 10) gives

KL(c^{ch}, c) = Σ H(U_i) − H(U) − ( Σ_{K∈𝒦} I(U_K) − Σ_{S∈𝒮} (ν_S − 1) I(U_S) ).

Here Σ H(U_i) = 0. (Eq. 3 prints I(X) where I(X_S) is meant in the separator term;
eq. 10 has it right.) Only the bracket depends on the structure, which gives

> **Definition 6 (§4.2, eq. 13).** The weight of a truncated vine at level t−1, defined
> by the first cherry tree after truncation (V, 𝒦, 𝒮, ℳ), is
> w(c^{ch}_t) := Σ_{K∈𝒦_t} I(U_K) − Σ_{S∈𝒮_t} (ν_S − 1) I(U_S).

The weight is in bits (log₂). The larger the weight, the smaller the KL divergence.
It is the KL of the *cherry-tree copula*, built from the true joint copulas of the
clusters. It is not the KL of a fitted simplified vine with some pair family, so it
ignores both pair-fit error and violations of the simplifying assumption.

**Estimator (§5.1).** I(U_K) is estimated with the k-NN divergence estimator of Wang et
al. (2009) against a fixed uniform grid Z on [0,1]^{|K|} with ⌈n^{1/|K|}⌉^{|K|} points
(eq. 14, k = 5), using KD-trees (§5.1.3). A heuristic correction for dimension bias
(§5.1.4) randomly drops a fraction 1 − √(|K|/t) of the rows before estimating a
|K|-dimensional content. Asymptotic unbiasedness is inherited from Wang et al.; the paper
gives no variance analysis.

**Algorithms (§5.2).** All three are in §5.2; the HTML numbers them 1–3.

- One-step neighbourhood matrix (Alg. 1): A_st = Ne(s) ∩ Ne(t) \ {s, t} when it has
  L − 2 elements.
- "t-neighborhood cherry" (Alg. 2): G_2 is the maximum spanning tree on pairwise MI
  (Dissmann's tree 1 with MI weights). For L = 3..t, clusters are added one at a time.
  The first is argmax I(U_K) over admissible K; after that the gain is
  I(U_{(i,A_ij,j)}) − I(U_{(i,A_ij)}), a conditional-MI increment, restricted to clusters
  that touch vertices already found. The output is G_2..G_t, the clusters and per-level
  weights. The authors present this as "top-down" in spirit, but it is still greedy,
  level by level. What changes is the score: information gain without any fit, in place
  of |τ| or fitted log-likelihood. Theorem 5 (§5.3) shows each level is a regular cherry
  tree, so the result is a valid truncated vine.
- Cherry-to-vine matrix encoding (Alg. 3): uses the perfect elimination ordering of
  Pfeifer and Kovács (2024) to produce a truncated R-vine matrix that VineCopula and
  vinecopulib can read. It can optionally complete the full vine.

**Cost (§5.4).** Alg. 2 is O(d³ t² n log(tn)) and dominated by the k-NN information
contents. Alg. 3 is O((d−t)³) when t² ≤ d − t. The grids limit t: "for truncation
levels t > 20 … the program became infeasible to run on 4 GB RAM" (§6.3).

**Experiments (§6, App. A).**

- Data: Telescope (d = 10, n = 19 020), Red Wine (11, 1599), Abalone (7, 4177) and WDBC
  (30, 569), with discrete columns dropped.
- Protocol: for each t = 3..min(d, 20), build the TruncOpt structure, then select
  parametric families with `RVineCopSelect` (VineCopula) on that matrix. The baseline
  is `RVineStructureSelect` with `trunclevel = t−1`, `treecrit = "tau"` and
  `selectioncrit = "logLik"`. (§6.3 says this "returns a vine truncated to level t".
  The off-by-one between "level t−1" and "t-order cherry" is not fully consistent in
  the text.) Both methods are compared on the weight and on **in-sample**
  log-likelihood.
- Results (App. A): TruncOpt/Brechmann log-likelihood ratios are 0.971–0.978 on
  Telescope (TruncOpt worse at every t), 0.965–1.009 on Red Wine, 0.958–0.983 on Abalone
  (worse everywhere), and 0.979–1.029 on WDBC (better for t ≥ 6). TruncOpt usually wins
  on weight, the score it optimises. The weights jump around with t (WDBC: 34.6 at
  t = 10, 204.2 at t = 9; Red Wine Brechmann: 0.118 at t = 5), which suggests a noisy
  estimator.
- Missing: no held-out likelihood, no timing, no baseline other than Brechmann, no
  simulated data with a known truncated structure, no repetitions.

**What to take from it.** (a) The structure of a truncated vine has an equivalence
class: what matters for KL is its top cherry tree. (b) A fit-free score built from
cluster-level information contents, which are *keyed by variable sets* and can be
cached exactly across candidates. (c) A deterministic candidate generator for
truncated structures. Do not take its k-NN estimator, its in-sample evaluation, or the
claim that it is better than greedy truncation: the paper's own numbers do not
support that claim on log-likelihood.

---

## 2. What fits atomvine

### 2.1 Why atomvine and random search go together

On `main`, `Vinecop::select` (`cpp/src/vine.cpp`) fits *every admissible pair* in each
tree and keeps a maximum spanning tree on fitted mean log-likelihood. Each fit costs one
pass to collect sufficient statistics plus a fixed Newton solve on a 48×48 grid.
Measured with the 0.1.0 wheel on the Gaussian AR(1) DGP, `fit_stats["candidate_fits"]`
is 81, 361 and 2401 at d = 10, 20 and 50. That is (d−1)², because tree 1 is a path and
each later tree then has only m − 1 candidates; general data give more. A fit with a
*given* structure needs exactly d(d−1)/2 pair fits, about **55% of the fits of one
Dissmann selection** in the AR(1) case and less for general data. Per fit:

| n | atomvine pair fit (median, benchmark) | `tll` | parametric selection |
|---:|---:|---:|---:|
| 10³ | ≈ 5 ms | ≈ 4.5 ms | ≈ 0.14 s |
| 10⁴ | 6.3 ms | 53 ms | 1.2 s |
| 10⁵ | 16 ms | 1.29 s | 12.8 s |

These are from `benchmarks/results/results.jsonl` on `main`, the `pair` suite. The 10³
row interpolates between 500 and 2000. The odd-shapes run on `origin/bench/odd-shapes`
gives 16.6 ms for atomvine against 1.50 s for `tll` at n = 10⁵.

At n ≥ 10⁴ a candidate structure costs atomvine roughly what one or two `tll` *pair*
fits cost. At n = 10³ there is no advantage: `tll` is as fast per pair, as the README
says.

### 2.2 Prerequisite: fitting a given structure

atomvine cannot fit a structure given in advance (README: "atomvine does not do …
structures given in advance (`from_structure`)"). Random search needs that, and it is
useful on its own for the fairness experiments in section 4. Proposed, following
pyvinecopulib 1.0 (checked against `pyvinecopulib==1.0.1`):

- `Vinecop.from_data(u, controls=None, *, structure=None, matrix=None)`: the same
  keyword names as `pyvinecopulib.Vinecop.from_data`. `matrix` is an R-vine matrix in the
  vinecopulib convention atomvine already writes (`Vinecop.matrix`). `structure` takes
  an `atomvine.RVineStructure`, or a `pyvinecopulib.RVineStructure` duck-typed through
  its `.matrix`.
- `atomvine.RVineStructure`: a minimal class with `matrix`, `dim`, `trunc_lvl`,
  `from_matrix`, and `sample(d, natural_order=False, seeds=[])` implementing Joe (2014)
  Algorithm 13, as `pv.RVineStructure.sample` does (pyvinecopulib's docstring notes a
  typo on line 6 of the book's version). `simulate` is the deprecated alias in
  pyvinecopulib; keep it for parity.
- In C++: `Vinecop::fit_structure(data, n, d, trees_spec, ctl)`, which reuses the body of
  `select` without the candidate enumeration and MST. Rank columns, the `fit_ranks`
  call, per-edge independence by AIC/BIC on edf, h-transform and re-ranking stay as they
  are.

### 2.3 Proposed API for the search

The search returns more than one model (a set, losses, diagnostics), and it needs a
validation split. Pushing it entirely into `FitControlsVinecop` and `from_data` would
hide that. Proposal:

1. **pyvinecopulib-compatible knobs in `FitControlsVinecop`**, for one randomised
   tree-wise fit (no search):
   - `tree_algorithm: str = "mst_kruskal"`, which takes `"random_weighted"` or
     `"random_unweighted"`. These are pyvinecopulib's names and meanings: Wilson's
     algorithm per tree, with weights proportional to the edge criterion, or uniform.
     atomvine's Kruskal is the default; accept `"mst_prim"` as a synonym.
   - `seeds: list[int] = []`.
   - Note: `"random_unweighted"` is uniform *per tree, given the earlier trees*. It is
     **not** uniform over R-vines. The paper uses the latter (`RVineStructure.sample`).
     The docs should say so.
2. **A separate entry point** for the search:

   ```python
   res = av.select_structure(            # name open; see section 5.2
       u,
       n_structures=100,                 # M
       sampler="uniform",                # "uniform" (Joe), "random_weighted", "random_unweighted"
       holdout=0.25,                     # eta; validation fraction
       mcs_alpha=0.05,                   # None to skip the MCS
       include_dissmann=True,            # candidate 0 is the greedy fit
       trunc_lvl=None,                   # fit depth of every candidate
       refit=True,                       # refit the winner (and MCS members) on all of u
       controls=av.FitControlsVinecop(), # pair-fit options, threads, criterion
       seed=0,
   )
   res.best           # Vinecop (refitted if refit=True)
   res.mcs            # indices into res.structures
   res.losses         # (n_val, M) per-observation NLL, float64
   res.structures     # list of RVineStructure
   res.dissmann_in_mcs
   ```

   Optionally, a shortcut `FitControlsVinecop(structure_search="random", n_structures=…,
   holdout=…, seeds=…)` could make `Vinecop.from_data` return `res.best`. That keeps the
   one-call workflow and the pyvinecopulib-style constructor. `cv_folds` is left out of
   v1 (section 5.2).
3. **MCS ensembles** come later as `av.VinecopMixture` with `logpdf`, `pdf`, `loglik`
   and `simulate` (pick a component, then sample it). It cannot offer `rosenblatt`,
   `inverse_rosenblatt` or `to_pyvinecopulib`, and should not pretend to.

### 2.4 Sampling candidates

- **Uniform over R-vines** (Joe 2014, Alg. 13): the paper's default, needs no data.
  Use it for d ≲ 15, where the paper has evidence.
- **Dissmann-perturbed** (Wilson, weights ∝ |weight|). In atomvine the natural weight
  is the fitted tree-1 mean log-likelihood (a plug-in mutual information), not |τ|. It
  is cheap because tree-1 fits are cached (section 2.5). It needs a temperature, since
  products of raw weights are too flat or too peaked. App. D.3 found it slightly worse
  than uniform at d ≤ 13; for d ≥ 20 it is probably needed.
- **Always include the Dissmann structure** as candidate 0. The MCS then answers "is
  greedy good enough here?" (Fig. 3 of the paper), and `include_dissmann=True` means
  random search can only add candidates, never lose the greedy one.
- **Truncated candidates**: sample a full structure and fit only its first k trees, as
  pyvinecopulib does with `structure` plus `trunc_lvl`. This is not uniform over
  truncated vines, because many full vines share a k-truncation. Deduplicate candidates
  by their first k trees (as sets of labelled edges) before fitting. Two truncated
  candidates with the same first k trees give *identical* fits in atomvine, not merely
  equivalent ones.
- **Reproducibility**: candidate m uses seed `hash(seed, m)`, independent of thread
  scheduling, so results stay bitwise reproducible on CPU (the v0.2.0 guarantee in
  `gpu-selection.md`).

### 2.5 Caching and sharing pair fits

In atomvine an edge's fit depends on (i) the two rank columns it is fitted on and
(ii) the fit controls. The columns are produced by the h-functions of the edges below
it, then re-ranked (`radix_rank` in `vine.cpp`). So a fit can be reused exactly when the
**whole sub-vine that produces both input columns** is identical.

| tree | input columns | cache key | reuse across candidates |
|---|---|---|---|
| 1 | ranks of u_a, u_b | {a, b} | **exact and frequent**: there are only d(d−1)/2 pairs. All of them are fitted anyway by tree 1 of Dissmann, so precompute them once. |
| 2 | h(a\|c), h(b\|c) from tree-1 fits (a,c), (b,c) | label {a,b \| c} | **exact**: the tree-1 fits are unique per pair, so the label fixes the inputs. There are d(d−1)(d−2)/2 labels (360 at d = 10, 3420 at d = 20). Reuse is frequent once M(d−2) is comparable to that count. |
| ≥ 3 | u_{a\|D} depends on *which* sub-vine on D ∪ {a} produced it (for D = {c, e} it can come from edge (a,e\|c) or (a,c\|e)) | the conditioned pair plus a canonical hash of the edge sets of both sub-vines | **exact but rare** under uniform sampling. Common under local perturbation of one structure. |

So the brief's statement that pairs recur "only in tree 1" is too strict. Labels in
tree 2 also recur exactly, because tree-1 fits are unique. From tree 3 on, the same
*label* does not imply the same fit, and caching must key on the sub-vine. The
per-edge independence decision (AIC/BIC on edf) depends only on that edge's fit and is
cached along with it.

What is *not* reusable:

- Fits across different training sets: hold-out splits, CV folds, or bootstrap samples
  each need their own cache.
- Fits with different `FitControlsBicop`, or a different family set (section 2.7).
  The controls belong in the key.
- The refit on all of u after selection, which is a new training set.
- Validation log-densities, which are per candidate. They do decompose *per edge*,
  though: an edge's contribution to the validation loss is a function of its cached
  fit and its validation input columns. Those columns are themselves defined by the
  sub-vine, so per-edge validation contributions can be cached under the same key. For
  trees 1 and 2 this makes a candidate's validation loss partly a sum of cached
  vectors.

Memory: a tree-1 cache holds d(d−1)/2 pair copulas of 52 parameters, plus their
256×256 h-tables if `prepare()` is kept (512 KiB each in double, about 23 MiB at d = 10
and 0.6 GiB at d = 50). Keep h-tables in an LRU, or recompute them. A tree-2 cache at
d = 20 holds up to 3420 fits. Store parameters and recompute tables on demand.

Savings: at d = 10, trees 1 and 2 hold 9 + 8 = 17 of 45 edges (38%); at d = 50, 97 of
1225 (8%). Caching matters most at small d, and much less than truncation at large d.

### 2.6 Threading

- Parallelise **across candidates** (`parallel_for` over M), with each candidate fitted
  single-threaded. Within-selection threading on `main` is poor at deep levels, where a
  tree has only m − 1 candidates. Local measurements give a 1→10-thread speedup of only
  2.9–4.4 for Dissmann. Candidate-level parallelism has no barriers between levels.
  Assume 85% efficiency on 10 threads; this is an estimate to measure.
- Do the tree-1 (and optional tree-2) cache fills first, with the existing
  within-level `parallel_for`. After that the cache is read-only, so it needs no locks.
  Lazily filled tree-2 entries need either a pre-pass over all candidates' tree-2 labels
  (simplest: collect, deduplicate, fit) or a sharded map.
- Validation `logpdf` processes rows in blocks of 4096 (`Vinecop::logpdf`). For
  n_val < 4096 it is one block on one thread, which is fine inside a candidate-parallel
  loop.
- From Python: one C++ call, `fit_structures(u_train, structures, ctl) →
  list[Vinecop]` plus an (n_val × M) loss matrix, with the GIL released. Do not loop
  over candidates in Python.

### 2.7 More than one family

ATOMS8 has an approximation floor on multimodal copulas
(`benchmarks/results/odd_shapes_report.txt` on `origin/bench/odd-shapes`). For
example, at n = 10⁵ the three-cluster KL is 0.061 against 0.007 for `tll`. A second
family (sink4) is being recovered separately. The search must not hard-wire ATOMS8:

- The candidate fit should call the same per-edge routine as `from_data`, so a future
  `family_set=[atoms8, sink4]` with per-edge AIC selection flows through unchanged.
- Cache keys include the family set and controls (section 2.5).
- The selection loss is held-out log-likelihood of the whole vine, which works for any
  family. That is a plus over Dissmann-on-ATOMS8-loglik, where a pair that ATOMS8 fits
  badly is under-weighted in the MST. The README already notes that "with one family,
  structure selection ranks edges by the ATOMS8 fit".
- Evaluation (section 4) should include an odd-shapes vine, where tree-level ranking by
  ATOMS8 is most likely to mislead.

### 2.8 Truncation and Trunc-Opt

- **Choosing the truncation level costs no extra fits.** `logpdf` is a sum over trees.
  Keep per-tree validation contributions L_{i,m,t}. For a candidate fitted to depth K,
  the validation loss of every truncation k ≤ K is then a cumulative sum. Two uses:
  pick k for each candidate, or enter the pairs (structure, k) into the MCS as
  candidates. Proposition 3.2 assumes a fixed candidate set, so declare the set of k
  values before looking at the data. Nested candidates are highly correlated, which the
  DA test allows (it uses differences).
- atomvine's per-edge independence already gives data-driven sparsity in deep trees
  (README: AR(1), d = 50, held-out error 1.98 → 0.05 nats), so full-depth candidates
  are less risky than with `tll`.
- **Trunc-Opt's weight (Def. 6) as a fit-free pre-filter.** For a k-truncated
  candidate, compute w from the information contents of the (k+1)-clusters and
  k-separators of its tree k+1. Those quantities are keyed by *variable set*, so they
  are shared exactly across candidates and across the levels of one candidate. Then fit
  only the top fraction of candidates by w. This is a screening step, not a selector:
  the weight ignores the simplifying assumption and pair-family error, and in the paper
  it did not track log-likelihood well.
- **A cheaper atomvine stand-in for the weight.** For k = 1, Σ over tree-1 edges of the
  cached mean log-likelihood *is* a plug-in of Σ I(U_{ab}). For k = 2, under the
  simplifying assumption, I(U_{abc}) = I(a,c) + I(b,c) + I(a,b | c), and the cached
  tree-2 fit estimates the last term. So with the tree-1 and tree-2 caches, the
  training log-likelihood of a 2-truncated candidate already gives a Trunc-Opt-style
  score with no k-NN estimator. Start there. Add the paper's k-NN estimator only if this
  turns out to be too biased.
- **Trunc-Opt as a candidate generator.** Algorithm 2 is deterministic and gives one
  structure per t. A randomised version (pick clusters with probability ∝
  exp(gain/temperature)) would be a third sampler. Defer it.

---

## 3. Cost estimates

**All numbers in this section are estimates**, built from measured parts:

- Dissmann wall time T_D on the benchmark machine (10-core Intel Core Ultra 5 225,
  10 threads, from `results.jsonl`, `vine` and `dims` suites).
- The 1→10-thread speedup s_w of Dissmann: 3.65 measured on the benchmark machine at
  d = 10, n = 10⁵. The other cells use the ratio measured locally with the 0.1.0 PyPI
  wheel on a Windows machine that is 3–5× slower in absolute terms. Only *ratios* are
  taken from that machine.
- Candidate fits K = (d−1)² per Dissmann run (AR(1), measured), so the per-fit cost is
  c_f = T_D · s_w / K.
- A full-depth candidate costs d(d−1)/2 fits plus validation `logpdf` on n/4 rows. The
  validation cost, as a fraction of single-thread Dissmann time, is measured locally:
  about 0.5% at n = 10³, 4% at 10⁴ and 10–17% at 10⁵.
- M candidates run on 10 threads at an assumed 85% efficiency.

T_D for d = 50 at n = 10³ and 10⁵ was not run on the benchmark machine. It is scaled
from the d = 50, n = 10⁴ benchmark (2.39 s) by local ratios. The GPU note's CPU figure
of 5.07 s at d = 50, n = 10⁵ (8 threads, another machine) is consistent with the 7 s
used here. Training on 75% of the data, as in the paper, would make everything slightly
cheaper; we ignore that.

### 3.1 Full-depth candidates, uniform sampling, no cache

| d | n | Dissmann T_D (10 thr) | per pair fit c_f | one candidate (wall, 10 thr) | **M = 100** | **M = 500** |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10³ | 0.13 s | 4.8 ms | 0.026 s | **2.6 s** | 13 s |
| 10 | 10⁴ | 0.15 s | 5.7 ms | 0.033 s | **3.3 s** | 17 s |
| 10 | 10⁵ | 0.23 s | 10.5 ms | 0.072 s | **7.2 s** | 36 s |
| 20 | 10³ | 0.39 s | 3.6 ms | 0.081 s | **8 s** | 41 s |
| 20 | 10⁴ | 0.46 s | 5.0 ms | 0.12 s | **12 s** | 59 s |
| 20 | 10⁵ | 0.89 s | 10.8 ms | 0.30 s | **30 s** | 2.5 min |
| 50 | 10³ | ≈1.7 s | 3.0 ms | 0.43 s | **43 s** | 3.6 min |
| 50 | 10⁴ | 2.39 s | 4.0 ms | 0.62 s | **62 s** | 5.1 min |
| 50 | 10⁵ | ≈7.0 s | 11.7 ms | 2.0 s | **3.4 min** | 17 min |

With tree-1 and tree-2 caches (precompute included), M = 100 drops to about 1.8 / 2.4 /
5.6 s at d = 10 and stays about the same at d = 50 (−3%). Caching is a small-d
optimisation.

### 3.2 Truncated candidates (k = 3 trees), tree-1 cache

| d | n | one candidate (wall) | M = 500 |
|---:|---:|---:|---:|
| 10 | 10⁵ | 0.027 s | 14 s |
| 20 | 10⁵ | 0.062 s | 31 s |
| 50 | 10⁴ | 0.049 s | 25 s |
| 50 | 10⁵ | 0.17 s | 86 s |

At d = 50 truncation is what makes search affordable: with tree 1 cached, a
3-truncated candidate has 47 + 46 = 93 fits against 1225.

### 3.3 How many candidates

The paper uses M ∈ {50, 100, 500}. Test NLL keeps improving with M (Table 1, Fig. 1),
and RS-B(50) already beats Dissmann on five of six datasets with d ≤ 13. The paper does
not say how many candidates higher d needs. Expect M to grow quickly with d under
uniform sampling, which is why section 2.4 recommends a data-driven sampler at d ≥ 20.
**Default proposal: M = 100**, plus Dissmann as candidate 0.

### 3.4 Comparison: the same search with `tll`

A d = 10 candidate is 45 `tll` pair fits. Single-thread estimates: 0.2 s at n = 10³,
2.4 s at 10⁴ and 58 s at 10⁵. On 10 threads M = 100 then takes about 2.4 s, 28 s and
**11 min**. So atomvine gives no speed advantage at n = 10³, about 8× at n = 10⁴ and
about 100× at n = 10⁵. The paper's own California run (6.1 s per vine on one core) fits
this.

### 3.5 What the GPU selector could add

`atomvine.gpu` (draft PR #7) does *level-synchronous* batched work: sufficient
statistics as GEMMs, batched damped Newton, h-table interpolation, re-ranking. Random
search maps onto it if the batch at level t becomes "every uncached edge at level t
across a chunk of candidates" instead of "every admissible pair in one tree".

- Batch sizes become large (C × (d−1−t) edges for a chunk of C candidates). The GPU note
  shows that this is where the GPU wins (2.8–4× at d = 50–100, n = 10⁴) and where it
  loses (d ≲ 20, launch overhead at deep levels with small batches). Batching across
  candidates removes the small-batch problem at deep levels.
- Memory: each node keeps two int32 rank columns of length n. A chunk of C = 64
  candidates at d = 50, n = 10⁵ needs about 64 × 50 × 2 × 4 × 10⁵ B ≈ 2.6 GB at the
  first level, which fits a 12 GB card. Chunk by candidates.
- Validation scoring could use `atomvine.torch.Vinecop.logpdf` batched over candidates.
  It matches CPU `logpdf` to about 1e-7.
- **Estimate**: 2–4× over the CPU numbers in 3.1 at d ≥ 50, n ≥ 10⁴, and no gain at
  d ≤ 20. The `torch.compile` warm-up (3–6 s) pays off here because the search calls the
  same kernels many times. This is not measured; it depends on refactoring the selector
  from "one tree" to "edge list per level".
- `atomvine.torch.Vinecop` also makes a later step possible: refining an MCS member's
  parameters jointly by gradient, or the ensemble's weights. That is out of scope.

---

## 4. Evaluation plan

The plan has to answer the vinecopulib authors' fairness points: separate
pair-copula quality from structure selection, use held-out log-likelihood, and report
pdf/rosenblatt/inverse-rosenblatt runtime, not only fit time. The paper's own text
admits the first gap: "For the R-vine it points at the greedy structure selection …
We have not separated the two effects further" (`paper/sections/vine_discussion.tex`).

**E0. Prerequisite.** `from_data(..., matrix=)` in atomvine (section 2.2).

**E1. Pair quality at a fixed structure.** For each DGP with a known structure (the
`benchmarks/dgp.py` Gaussian AR(1) and random parametric R-vine, plus an odd-shapes
vine with mixture pair copulas from `odd_shapes.py`), fit atomvine, `tll` and
parametric selection **on the true structure**. Report held-out log-likelihood and KL
to the truth. This isolates the pair family; no selection is involved.

**E2. Pair quality on the same random structures.** Draw R = 50 structures with
`RVineStructure.sample(d, seeds=[s])`, shared by all methods. Fit each method on each
structure. Report the paired distribution of held-out log-likelihood differences.
This answers "is atomvine better only on structures it chose itself?".

**E3. Selection, method by method.** Compare Dissmann against RS-B(M) and RS-E(M)
(when implemented), for M ∈ {50, 100, 500}, for atomvine and for `tll`. Include
pyvinecopulib-`tll` random search: either the paper's `vinesforests` code if it can be
obtained, or `pv.Vinecop.from_data(u_train, structure=…)` over the same seeded
structures. Also run with Dissmann as candidate 0, and with the oracle (true) structure
as an upper bound. The 2×2 of {atomvine, tll} × {Dissmann, RS} separates "better pairs"
from "better structures".

**E4. Paper replication.** The six UCI datasets of §4.1 with the same splits (80/20,
then 75/25 for validation), 10 seeds, and Kde1d margins for every method, so that only
the copula differs. Report test NLL next to Table 1, and how often Dissmann is in the
95% MCS (Fig. 3). Add the paper's adversarial case (weak tree 1, strong later trees,
App. D.3), where greedy is expected to fail.

**E5. Dimension.** d ∈ {10, 20, 50} with the AR(1) and random R-vine DGPs. Compare
uniform with Dissmann-perturbed samplers, and full depth with k ∈ {2, 3, 5}. The
question is where uniform search stops beating Dissmann. The paper's Wine result
(d = 13) suggests early.

**Metrics, all on an untouched test set** (never used for validation or MCS):

- Mean held-out log-likelihood and KL to the truth where it is known; standard errors
  over seeds.
- Optimism of the winner: validation NLL minus test NLL for RS-B.
- MCS size, Dissmann ∈ MCS rate, overlap of tree-1 edges with the truth.
- **Runtime**, same machine and the same 10 threads for every method: fit, `pdf`,
  `rosenblatt`, `inverse_rosenblatt` and `simulate` at n ∈ {10³, 10⁴, 10⁵}. atomvine's
  `rosenblatt` and `inverse_rosenblatt` go through a Python-level `_Sampler`
  (`_vinecop.py`), unlike its C++ `logpdf`. They may be slower than pyvinecopulib's, and
  that must be reported as measured. For RS-E, pdf cost scales with the MCS size, and
  Rosenblatt is not available. Report it as "n/a", not as a fast number.
- Wall and CPU time both, to show how much a method relies on parallelism.

---

## 5. Risks, open questions, first version

### 5.1 Risks

- **Uniform sampling at high d.** The evidence covers d ≤ 13 only, and the largest-d
  dataset is where RS-B lost. At d ≥ 20 uniform candidates will rarely contain a good
  tree 1. Mitigation: a data-driven sampler, Dissmann as candidate 0, truncation.
- **Winner's curse.** With large M the best validation loss is optimistic. Test only on
  a separate split; the MCS is the principled answer.
- **Smaller training set.** The hold-out costs 25% of the data. Refitting the winner on
  all of u is cheap in atomvine (one candidate) and should be the default, but then the
  selected model is evaluated on a different fit than the one validated.
- **Guarantee scope.** The guarantee is marginal, asymptotic, for fixed M and d, and
  conditional on the training split. It does not carry over to K-fold CV, where the
  losses come from different fits. A data-driven sampler is allowed only if it uses
  D_train alone (§3.2). That includes the Dissmann candidate and any cached tree-1
  weights, so the cache must be built on D_train.
- **Pseudo-observations.** `to_pseudo_obs` on the full sample, followed by a split,
  leaks rank information into validation. The effect is small, but the protocol should
  rank within the training split and map validation points through the training ECDF,
  or (as the paper does) use fitted margins.
- **Train/validation mismatch on `main`.** Training re-ranks transformed columns at
  each tree, while `logpdf` feeds raw h-values. This does not hurt selection, since
  every candidate is treated the same way, but it is a source of small train/test
  differences worth knowing about.
- **Memory** of the tree-2 cache and h-tables at d ≥ 20 (section 2.5).
- **Name collision.** pyvinecopulib's `"random_unweighted"` is uniform per tree, not
  uniform over vines.
- **Family floor.** Until sink4 lands, ATOMS8's floor on multimodal pairs caps what any
  structure can achieve on such data. The search improves structure, not pair fits.

### 5.2 Open questions

1. Name and placement: `av.select_structure(...)` returning a result object, a
   `structure_search=` option in `FitControlsVinecop`, or both. The proposal is both,
   with `from_data` returning only the refitted best.
2. Hold-out against `cv_folds`. Follow the paper: hold-out plus MCS, CV deferred. Should
   `cv_folds` come later for RS-B only, without MCS?
3. Default M (100 proposed) and holdout (0.25, the paper's).
4. Should truncation levels enter the MCS as candidates, or be fixed per call?
5. Ensemble (RS-E) as `VinecopMixture`: worth the API surface without Rosenblatt?
6. Sampler for d ≥ 20: temperature-scaled Wilson on cached tree-1 log-likelihood,
   randomised Trunc-Opt, or local moves around the incumbent.
7. Does the paper's `vinesforests` code exist publicly, for E3/E4? Otherwise we rebuild
   the `tll` baseline on pyvinecopulib directly.

### 5.3 Recommended minimal first version

**Scope**

1. `Vinecop.from_data(u, controls, *, structure=None, matrix=None)`, with a C++
   `fit_structure`.
2. A minimal `av.RVineStructure` with `sample(d, natural_order=False, seeds=[])` (Joe
   2014, Alg. 13) and `matrix`.
3. A C++ `fit_structures(u_train, structures, ctl)` that runs in parallel across
   candidates, plus `logpdf` on u_val, returning per-observation losses (n_val × M).
   Pre-fill a tree-1 cache. Defer tree-2 caching.
4. `av.select_structure(u, n_structures=100, holdout=0.25, mcs_alpha=0.05,
   include_dissmann=True, trunc_lvl=None, refit=True, controls=None, seed=0)`, with
   DA-MCS-marg in NumPy at O(n_val M) (Appendix A.2), about 30 lines.
5. Tests:
   - the sampler is uniform at d = 4 (2^0 · 4! = 24 vines; chi-square test);
   - `fit_structure` on the Dissmann matrix reproduces `from_data` bitwise;
   - the MCS matches a naive O(n_val M²) reference;
   - seeds give identical results across thread counts.

**Out of scope for v1:** CV, the ensemble object, per-candidate truncation selection,
tree-2 and deeper caches, the GPU path, the Trunc-Opt weight, `FitControlsVinecop`
shortcuts.

**Estimated cost of v1 on the benchmark machine (10 threads), M = 100, full depth**

| | atomvine v1 (estimate) | pyvinecopulib `tll` Dissmann (measured) |
|---|---|---|
| d = 10, n = 10⁴ | ≈ 3 s | 0.7 s |
| d = 10, n = 10⁵ | ≈ 6–7 s | 25 s |
| d = 20, n = 10⁴ | ≈ 12 s | 2.8 s |

So at d = 10, n = 10⁵, a 100-candidate random search in atomvine should finish in about
a quarter of the time pyvinecopulib's `tll` needs for one greedy fit. Run E1–E3 at
d = 10 before going further. Whether to invest in samplers, caching beyond tree 1, or
the GPU path should depend on E5.

## References

- T. Vatter, T. Nagler. *Throwing Vines at the Wall: Structure Learning via Random
  Search.* arXiv:2510.20035 (v1 Oct 2025, v3 May 2026).
- D. Pfeifer, E. A. Kovács. *Trunc-Opt vine building algorithms.* arXiv:2512.14399
  (v1 Dec 2025). Journal publication not verified.
- I. Kim, A. Ramdas (2025). Discrete argmin inference, the DA test used in 2510.20035 §3.4
  and App. A. Cited there, not read here.
- H. Joe (2014). *Dependence Modeling with Copulas*, §6.13 (Algorithm 13, random R-vine
  sampling).
- J. Dissmann, E. Brechmann, C. Czado, D. Kurowicka (2013). Selecting and estimating
  regular vine copulae. CSDA 59.
- E. Kovács, T. Szántai (2017). On the connection between cherry-tree copulas and
  truncated R-vine copulas. Kybernetika 53.
- Q. Wang, S. Kulkarni, S. Verdú (2009). Divergence estimation via k-NN distances. IEEE
  Trans. IT 55.
