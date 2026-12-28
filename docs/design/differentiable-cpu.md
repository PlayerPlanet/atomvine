# Differentiable vine log-likelihood on the CPU

Status: the exact-path reference implementation exists (`Vinecop.loglik_grad`,
`Vinecop.logpdf_grad` exact path, C++ `Vinecop::logpdf_grad`), matching the pair-level pieces
(`Bicop.hfunc1_grad`, `hfunc2_grad`, `logpdf_grad`, C++ `PairCopula::hfunc{1,2}_exact`,
`logpdf_grad`, `log_normalizer_grad`, `log_partition`). The reverse pass through the tables
(path 1) is implemented for gradients in the uniform inputs (`Vinecop.logpdf_grad(...,
method="table", wrt_theta=False)` and C++ `Vinecop::logpdf_grad_table`), which is the fast
HMC path used by the PyMC/JAX integrations; the table-based parameter gradient (scattering
adjoints into the table build) is still to do.

## Goal

HMC (and Laplace approximations, MAP fits with structure held fixed) need

    L(Θ) = Σ_i log c_vine(u_i; Θ),   ∇_Θ L,

for a vine with fixed structure and pair parameters Θ = (θ_e) ∈ R^{52 E}. Each edge e in tree t
contributes log c_e(a_ei, b_ei; θ_e), where a_ei, b_ei are h-transforms computed by edges of
tree t − 1, which depend on their own θ and inputs, and so on down to the data. So ∇_{θ_e} L
gets a direct term from edge e and indirect terms from every later edge that consumes e's
h-outputs.

## Pieces per edge (available now)

For a point (u, v) and edge parameters θ (52), with features f(u, v) and the model's
log-partition A(θ):

- `logpdf_grad`: log c = θ·f − A(θ); ∂/∂θ = f − ∇A (∇A = model feature means, one 2304 × 52
  pass per edge, shared by all points), ∂/∂u, ∂/∂v analytic (Hermite derivatives times
  dz/du = 1/φ(z), atom derivatives; zero beyond the clip).
- `hfunc{1,2}_grad`: h and ∂h/∂θ, ∂h/∂u, ∂h/∂v of the normalised conditional CDF. A(θ) cancels:
  ∂h/∂θ = [∫^x g f − h ∫ g f] / N, ∂h/∂(run) = c(u, v) / ∫₀¹ c, ∂h/∂(cond) from ∂_cond η.

## Reverse mode over the vine

Forward pass (tree by tree, as `Vinecop::logpdf`): for every edge keep the inputs
(a_ei, b_ei) of each point (2 doubles); the h-outputs feed the next tree. Nothing else needs to be
stored.

Backward pass (trees in reverse order). Adjoints ā live on the h-output columns (two per edge,
the same columns the forward pass produces). For edge e in tree t and point i:

    w1 = ā[h1 output of e]_i,   w2 = ā[h2 output of e]_i          (0 in the last tree)
    θ̄_e   += ∂log c/∂θ + w1 ∂h1/∂θ + w2 ∂h2/∂θ
    ā[input a] += ∂log c/∂u + w1 ∂h1/∂u + w2 ∂h2/∂u
    ā[input b] += ∂log c/∂v + w1 ∂h1/∂v + w2 ∂h2/∂v

where "input a" is the h-output column of the tree t − 1 edge that produced a (the vine's
`use_side1` bookkeeping says which side). Inputs in tree 0 are data: their adjoints are the data
gradient ∇_u L if wanted, otherwise dropped. Edges within a tree are independent, so the backward
pass parallelises over edges within a tree and over point blocks, like the forward pass; the
per-edge θ̄ is a reduction over points. Memory is O(E n) doubles (the inputs and two adjoints per
edge), never O(52 E n): the 52-vectors are contracted with the scalar adjoints on the fly.

Truncated vines: edges above the truncation level are independence and contribute nothing.
Independence edges inside the vine have no parameters but still pass adjoints (h1 = v, h2 = u).

## Cost

Measured per point on zem (one thread): table h 0.18 µs, exact h 37 µs, `hfunc*_grad` 89 µs,
`logpdf_grad` 0.6 µs. A d-dimensional full vine has E = d(d − 1)/2 edges, all but the top one
with h-outputs; the backward pass needs both h-gradients of those (an upper bound: an output that
no later edge reads has a zero adjoint and can be skipped):

| d, n | edges with h-outputs | exact h-grad work (1 thread) | wall time, 10 threads |
|---|---|---|---|
| 5, 10³ | 9 | 1.6 s | 0.16 s |
| 10, 10³ | 44 | 7.8 s | 0.8 s |
| 10, 10⁴ | 44 | 78 s | 7.8 s |
| 20, 10⁴ | 189 | 340 s | 34 s |

That is fine for checking gradients and small models, too slow for HMC beyond d ≈ 5 (HMC needs
10³–10⁴ gradient evaluations). Two ways down:

1. **Reverse mode through the tables (recommended for HMC).** Evaluate h by the tables in the
   forward pass (0.18 µs per point) and back-propagate through them: the table entry adjoints
   are scattered from the point adjoints (O(1) per point: the 8 × 2 stencil weights and the
   quintic Hermite basis), then pushed back through the row normalisation, the cumulative sum and
   the exp to adjoints η̄ on the (385 × 1025) grid of each direction, and finally contracted with
   the features: θ̄_Hermite = Hcᵀ η̄ Hr (two small GEMMs, 9 × 385 × 1025) and
   θ̄_atom,q = Σ η̄ ⊙ At_q. The cost per edge is about two table builds (~30 ms at one thread, less
   in the batched builder) plus O(n) for the scatter: for d = 10, n = 10⁴ about 44 × 30 ms plus
   the forward pass ≈ 1.3 s at one thread, ~0.15 s at 10 threads. This is the exact gradient of the
   tabulated likelihood (table h agrees with the exact h to ≤ 8e-7 on fitted copulas), which is
   what HMC wants: a consistent gradient of the target it evaluates. ∂h/∂(cond) is the derivative
   of the Lagrange interpolant and ∂h/∂(run) that of the quintic, both available in closed form.
2. **Cheaper exact quadrature.** The exact path spends most of its time in the 8 atoms (about 20
   transcendental functions per node) at ~120–250 adaptive nodes. A fixed 48-node rule is accurate
   to ~1e-8 for fitted copulas (the torch notes, §5.6) and would cut the cost 3–4×; vectorising
   the atoms over nodes (AVX2 log) another 2–4×. Useful for a reference and small d, but it
   stays 50–100× more expensive than path 1.

## API

Implemented:

    lp, grad = vine.loglik_grad(u, num_threads=0)          # grad: list per tree of (edges, 52)
    lp, grad, grad_u = vine.loglik_grad(u, wrt_data=True)

    lp_rows, grad_u, grad_theta = vine.logpdf_grad(u)      # exact reference path
    lp_rows, grad_u = vine.logpdf_grad(u, method="table", wrt_theta=False)
    # method="table" provides the fast uniform-input gradient; parameter gradients still use
    # method="exact"

`grad` and `grad_theta` are indexed like `vine.pair_copulas`: `grad[t][e]` differentiates
with respect to `vine.get_pair_copula(t, e).parameters`, with `(d - 1 - t, 52)` rows per tree
and zero rows for independent edges and trees above `trunc_lvl`. `grad_u` is `(n, d)`. The
exact forward pass uses quadrature h-functions and the backward pass the exact pair gradients,
with O(E n) working memory; in the `d = 5, n = 1000` benchmark the reference path takes ~1.3 s
on one thread (~0.4 s with parallel point blocks), versus 5–13 ms for `loglik`. The table path
evaluates and differentiates the tabulated h-functions (including the closed-form Lagrange
stencil derivative in the conditioning score and the quintic derivative in the running score)
and is the O(E n) path used for HMC; independent and truncated edges pass adjoints as
described above. A table-based backward pass for parameter gradients and
`set_parameters(params)` for proposals remain future work.

Proposed but not implemented:

    vine.set_parameters(params)                             # same structure, new Θ; recomputes A(θ_e)

`Bicop.log_partition` (exposed as `Bicop(parameters)` computing `log_normalizer`) is already
there for proposals in θ. The Laplace approximation uses the MAP Hessian retained by the fit
(`Bicop.hessian`, `Bicop.laplace()`), not the gradient path.
