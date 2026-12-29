"""ATOMS-HS: mixed Hermite + localised-spline grid minimum-information pair copula.

Experimental research preview of the family proposed in
``docs/research/next-exponential-family.md``. The density is a bilinear interpolant on a
normal-score grid, with an orthonormal parity-adapted mixed basis (Hermite modes plus
low-roughness cubic B-spline residuals), double-centred Clayton/Gumbel tail atoms, and
Sinkhorn potentials enforcing exact uniform margins. The fit is the convex penalised dual,
profiled by Sinkhorn-Newton.
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .. import _core
from .._util import as_unit_array
from ._sink4 import ExperimentalWarning, _warn_experimental

#: Default natural parameters of ATOMS-HS: q = 8 (4 Hermite + 4 spline residuals) and 8 atoms.
NPARS_ATOMS_HS = 72
_DEFAULT_M = 65
_DEFAULT_Z = 4.5
_DEFAULT_Q = 8
_DEFAULT_D_HERM = 4
_DEFAULT_N_KNOTS = 17
_DEFAULT_ATOMS = 8

#: The (lam, power) penalties that ``FitControlsAtomsHS(auto=True)`` chooses from.
CANDIDATES = ((3.0, 4.0), (3.0, 3.0), (1.0, 3.0), (3.0, 2.0), (1.0, 2.0), (0.3, 2.0))
_ALLOWED_ATOMS = (0, 8, 16, 24)


def _validate_basis(
    M: int, Z: float, q: int, d_herm: int, n_knots: int, atoms: int
) -> tuple[int, float, int, int, int, int]:
    """Validate/normalise a basis configuration (same contract as the C++ Config)."""
    for name, val in (("M", M), ("q", q), ("d_herm", d_herm), ("n_knots", n_knots)):
        if isinstance(val, bool) or not isinstance(val, numbers.Integral):
            raise ValueError(f"{name} must be an integer")
    if isinstance(atoms, bool):
        atoms = 8 if atoms else 0
    if not isinstance(atoms, numbers.Integral):
        raise ValueError("atoms must be 0, 8, 16 or 24")
    M, q, d_herm, n_knots, atoms = int(M), int(q), int(d_herm), int(n_knots), int(atoms)
    try:
        Z = float(Z)
    except (TypeError, ValueError):
        raise ValueError("Z must be a finite positive number") from None
    if M < 5 or M > 401:
        raise ValueError("M must be between 5 and 401")
    if not (math.isfinite(Z) and 0.0 < Z <= 10.0):
        raise ValueError("Z must be finite and in (0, 10]")
    if q < 1 or q > 32:
        raise ValueError("q must be in [1, 32]")
    if d_herm < 0 or d_herm > q:
        raise ValueError("d_herm must be in [0, q]")
    if n_knots < 4 or n_knots > 201:
        raise ValueError("n_knots must be between 4 and 201")
    if atoms not in _ALLOWED_ATOMS:
        raise ValueError("atoms must be 0, 8, 16 or 24")
    if q > M - 1:
        raise ValueError("q must be smaller than M")
    if q - d_herm > n_knots + 1:
        raise ValueError("too many spline residual modes; increase n_knots or q/d_herm")
    return M, Z, q, d_herm, n_knots, atoms


def _nominal_npars(M: int, Z: float, q: int, d_herm: int, n_knots: int, atoms: int) -> int:
    return q * q + atoms


def _to_core_config(spec) -> _core.AtomsHSConfig:
    """Build an AtomsHSConfig from None, a FitControlsAtomsHS, or a mapping."""
    if spec is None:
        M, Z, q, d_herm, n_knots, atoms = _validate_basis(
            _DEFAULT_M, _DEFAULT_Z, _DEFAULT_Q, _DEFAULT_D_HERM, _DEFAULT_N_KNOTS, _DEFAULT_ATOMS
        )
    elif isinstance(spec, FitControlsAtomsHS):
        M, Z, q, d_herm, n_knots, atoms = _validate_basis(
            spec.M, spec.Z, spec.q, spec.d_herm, spec.n_knots, spec.atoms
        )
        if spec.r is not None and int(spec.r) != q - d_herm:
            raise ValueError("r must equal q - d_herm")
    elif isinstance(spec, dict):
        allowed = {"M", "Z", "zmax", "q", "d_herm", "n_knots", "atoms", "r"}
        unknown = set(spec) - allowed
        if unknown:
            raise ValueError(f"unknown basis configuration key(s): {sorted(unknown)}")
        z = spec.get("Z", spec.get("zmax", _DEFAULT_Z))
        if "Z" in spec and "zmax" in spec and float(spec["Z"]) != float(spec["zmax"]):
            raise ValueError("basis configuration has conflicting Z and zmax")
        M, Z, q, d_herm, n_knots, atoms = _validate_basis(
            spec.get("M", _DEFAULT_M),
            z,
            spec.get("q", _DEFAULT_Q),
            spec.get("d_herm", _DEFAULT_D_HERM),
            spec.get("n_knots", _DEFAULT_N_KNOTS),
            spec.get("atoms", _DEFAULT_ATOMS),
        )
        if "r" in spec and spec["r"] is not None and int(spec["r"]) != q - d_herm:
            raise ValueError("basis configuration r must equal q - d_herm")
    else:
        raise ValueError("basis configuration must be a dictionary or FitControlsAtomsHS")
    c = _core.AtomsHSConfig()
    c.M = M
    c.zmax = Z
    c.q = q
    c.d_herm = d_herm
    c.n_knots = n_knots
    c.atoms = atoms
    return c


@dataclass
class FitControlsAtomsHS:
    """Options for fitting an :class:`AtomsHSBicop`.

    Parameters
    ----------
    auto:
        Fit all six penalties in :data:`CANDIDATES` and keep the one with the best AIC
        (binned log-likelihood minus twice the effective degrees of freedom). Leave
        ``lam`` and ``power`` unset.
    lam:
        Penalty strength for ``auto=False`` (default 3.0). Basis coefficient ``Theta_ij``
        gets ridge weight ``(lam / n) * (rho_i + rho_j) ** power``; atom weights get
        ``lam / n``.
    power:
        Penalty power for ``auto=False`` (default 4.0).
    M, Z:
        Grid nodes per axis (default 65) and normal-score range ``[-Z, Z]`` (default 4.5).
    q, d_herm, r:
        Total 1-D basis functions per axis (default 8), Hermite modes among them
        (default 4), and spline residuals (default ``r = q - d_herm = 4``; if supplied it
        must equal ``q - d_herm``). Set ``d_herm=0`` for a pure spline basis or
        ``d_herm=q`` for Hermite only.
    n_knots:
        Breakpoints of the clamped cubic B-spline space (default 17, symmetric in z).
    atoms:
        Tail-atom dictionary size: 0 (none), 8 (Clayton(2)/Gumbel(2) in four corners,
        default), 16 (adds stronger Clayton(8)/Gumbel(5)) or 24 (also adds weaker
        Clayton(0.5)/Gumbel(1.2)). ``False``/``True`` are accepted as 0/8.
    num_threads:
        Kept for API compatibility; fits and evaluations are deterministic on the calling
        thread.
    """

    auto: bool = True
    lam: float | None = None
    power: float | None = None
    M: int = _DEFAULT_M
    Z: float = _DEFAULT_Z
    q: int = _DEFAULT_Q
    d_herm: int = _DEFAULT_D_HERM
    r: int | None = None
    n_knots: int = _DEFAULT_N_KNOTS
    atoms: int = _DEFAULT_ATOMS
    num_threads: int = 1

    def __post_init__(self) -> None:
        q_ok = isinstance(self.q, numbers.Integral) and not isinstance(self.q, bool)
        d_ok = isinstance(self.d_herm, numbers.Integral) and not isinstance(self.d_herm, bool)
        if self.r is None:
            if q_ok and d_ok:
                self.r = int(self.q) - int(self.d_herm)
        elif isinstance(self.r, numbers.Integral) and not isinstance(self.r, bool):
            if q_ok and d_ok and int(self.r) != int(self.q) - int(self.d_herm):
                raise ValueError("r must equal q - d_herm")
            self.r = int(self.r)
        else:
            raise ValueError("r must be an integer or None")

    @property
    def zmax(self) -> float:
        """Alias of ``Z``."""
        return float(self.Z)

    @property
    def atom_count(self) -> int:
        """Alias of ``atoms``."""
        return int(self.atoms) if not isinstance(self.atoms, bool) else (8 if self.atoms else 0)

    def _basis_dict(self) -> dict:
        M, Z, q, d_herm, n_knots, atoms = _validate_basis(
            self.M, self.Z, self.q, self.d_herm, self.n_knots, self.atoms
        )
        if self.r is not None and int(self.r) != q - d_herm:
            raise ValueError("r must equal q - d_herm")
        return {
            "M": M,
            "Z": Z,
            "q": q,
            "d_herm": d_herm,
            "n_knots": n_knots,
            "atoms": atoms,
        }

    def _to_core(self) -> _core.AtomsHSFitSettings:
        if self.auto and (self.lam is not None or self.power is not None):
            raise ValueError("lam and power are chosen by auto=True; set auto=False to fix them")
        if not isinstance(self.num_threads, numbers.Integral) or isinstance(
            self.num_threads, bool
        ):
            raise ValueError("num_threads must be an integer")
        if int(self.num_threads) < 0:
            raise ValueError("num_threads must be non-negative")
        s = _core.AtomsHSFitSettings()
        s.automatic = bool(self.auto)
        s.lam = 3.0 if self.lam is None else float(self.lam)
        s.power = 4.0 if self.power is None else float(self.power)
        if not (
            math.isfinite(s.lam)
            and s.lam >= 0
            and math.isfinite(s.power)
            and s.power >= 0
        ):
            raise ValueError("lam and power must be finite and non-negative")
        s.config = _to_core_config(self)
        s.num_threads = int(self.num_threads)
        return s


class AtomsHSBicop:
    """An ATOMS-HS pair copula (experimental research preview).

    A grid minimum-information copula on a normal-score grid ``z in [-Z, Z]`` with hat
    masses ``m``: node density ``D_ab = exp(alpha_a + beta_b + Theta . e (x) e +
    gamma . psi - A)``, where ``e`` is an orthonormal parity-adapted mixed Hermite +
    cubic B-spline-residual basis, ``psi`` are double-centred Clayton/Gumbel tail atoms,
    and Sinkhorn potentials make both margins exactly uniform. The density is bilinear
    between neighbouring uniform-scale nodes, so :meth:`cdf`, the h-functions and their
    inverses are exact and closed-form.

    Create one with :meth:`from_data`, or from stored parameters with
    ``AtomsHSBicop(parameters=..., basis=...)``. With no arguments it is the independence
    copula (default basis). Input arrays are ``n x 2`` pseudo-observations in ``[0, 1]``;
    NaN, infinite or out-of-range values raise ``ValueError``.
    """

    family = "atoms_hs"

    def __init__(
        self,
        parameters: Sequence[float] | np.ndarray | None = None,
        *,
        basis: FitControlsAtomsHS | dict | None = None,
        _core_obj: _core.AtomsHSCopula | None = None,
        _info: dict | None = None,
    ) -> None:
        _warn_experimental()
        self._info = _info
        if _core_obj is not None:
            self._c = _core_obj
            return
        if parameters is None:
            if basis is None:
                self._c = _core.AtomsHSCopula()
            else:
                cfg = _to_core_config(basis)
                npars = _nominal_npars(cfg.M, cfg.zmax, cfg.q, cfg.d_herm, cfg.n_knots, cfg.atoms)
                self._c = _core.AtomsHSCopula.from_parameters(
                    np.zeros(npars, dtype=float).tolist(), cfg
                )
        else:
            cfg = _to_core_config(basis)
            expected = _nominal_npars(cfg.M, cfg.zmax, cfg.q, cfg.d_herm, cfg.n_knots, cfg.atoms)
            phi = _as_parameters(parameters, expected)
            if cfg.atoms == 0 and expected != cfg.q * cfg.q:
                pass
            self._c = _core.AtomsHSCopula.from_parameters(phi.tolist(), cfg)

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def from_data(cls, data: np.ndarray, controls: FitControlsAtomsHS | None = None) -> AtomsHSBicop:
        """Fit to an ``n x 2`` array of pseudo-observations in ``[0, 1]``."""
        b = cls()
        b.fit(data, controls)
        return b

    def fit(self, data: np.ndarray, controls: FitControlsAtomsHS | None = None) -> None:
        """Fit in place to an ``n x 2`` array of pseudo-observations.

        The fit uses the column ranks, ``(rank + 1) / (n + 1)``: pseudo-observations from
        :func:`atomvine.to_pseudo_obs` pass through unchanged, other data in ``[0, 1]`` are
        rank-transformed first.
        """
        u = as_unit_array(data, 2)
        if u.shape[0] < 2:
            raise ValueError("need at least 2 observations")
        c = _core.AtomsHSCopula.fit(u, (controls or FitControlsAtomsHS())._to_core())
        self._c = c
        self._info = {
            "lam": c.lam,
            "power": c.power,
            "edf": c.edf,
            "nobs": c.nobs,
            "loglik": c.loglik,
            "iterations": c.iterations,
            "sinkhorn_sweeps": c.sinkhorn_sweeps,
            "objective": c.objective,
            "grad_inf": c.grad_inf,
        }

    # ---- properties --------------------------------------------------------------------
    @property
    def basis_config(self) -> dict:
        """The basis/grid configuration as a plain dictionary."""
        cfg = self._c.config
        return {
            "M": int(cfg.M),
            "Z": float(cfg.zmax),
            "q": int(cfg.q),
            "d_herm": int(cfg.d_herm),
            "n_knots": int(cfg.n_knots),
            "atoms": int(cfg.atoms),
        }

    @property
    def M(self) -> int:
        return int(self._c.config.M)

    @property
    def Z(self) -> float:
        return float(self._c.config.zmax)

    @property
    def zmax(self) -> float:
        """Alias of :attr:`Z`."""
        return self.Z

    @property
    def q(self) -> int:
        return int(self._c.config.q)

    @property
    def d_herm(self) -> int:
        return int(self._c.config.d_herm)

    @property
    def r(self) -> int:
        return self.q - self.d_herm

    @property
    def n_knots(self) -> int:
        return int(self._c.config.n_knots)

    @property
    def atoms(self) -> int:
        return int(self._c.config.atoms)

    @property
    def atom_count(self) -> int:
        """Alias of :attr:`atoms`."""
        return self.atoms

    @property
    def parameters(self) -> np.ndarray:
        """The natural parameters: ``Theta`` (q x q, row-major), then atom weights."""
        return np.asarray(self._c.parameters)

    @property
    def theta(self) -> np.ndarray:
        """Coefficients of the tensor mixed basis, a q x q matrix."""
        return self.parameters[: self.q * self.q].reshape(self.q, self.q)

    @property
    def gamma(self) -> np.ndarray:
        """Weights of the tail atoms (empty when the atom dictionary is disabled)."""
        return self.parameters[self.q * self.q :]

    @property
    def edf(self) -> float:
        """Effective degrees of freedom of the penalised fit (NaN if not fitted)."""
        return float(self._info["edf"]) if self._info else math.nan

    @property
    def npars(self) -> float:
        """Number of parameters used by :meth:`aic` and :meth:`bic`.

        The effective degrees of freedom of the fit; the nominal parameter count
        ``q*q + atoms`` if the copula was not fitted.
        """
        return self.edf if self._info else float(self._c.npars)

    @property
    def penalty(self) -> tuple[float, float] | None:
        """The ``(lam, power)`` penalty of the fit (chosen by AIC when ``auto=True``)."""
        if not self._info:
            return None
        return (float(self._info["lam"]), float(self._info["power"]))

    @property
    def nobs(self) -> int:
        """Number of observations of the fit (0 if not fitted)."""
        return int(self._info["nobs"]) if self._info else 0

    @property
    def fit_iterations(self) -> int:
        """Newton iterations used by the last fit."""
        return int(self._info["iterations"]) if self._info else 0

    @property
    def sinkhorn_sweeps(self) -> int:
        """Sinkhorn sweeps over all Newton iterations of the last fit."""
        return int(self._info["sinkhorn_sweeps"]) if self._info else 0

    @property
    def objective(self) -> float:
        """Penalised dual objective at the fit optimum (NaN if not fitted)."""
        return float(self._info["objective"]) if self._info else math.nan

    @property
    def grad_inf(self) -> float:
        """Largest absolute gradient entry at the fit optimum (NaN if not fitted)."""
        return float(self._info["grad_inf"]) if self._info else math.nan

    @property
    def fit_loglik(self) -> float:
        """Binned fit log-likelihood ``n * mean_loglik`` (NaN if not fitted)."""
        return float(self._info["loglik"]) if self._info else math.nan

    @property
    def margin_error(self) -> float:
        """Largest relative deviation of the grid margins from uniform (about 1e-12)."""
        return float(self._c.margin_error)

    @property
    def is_independence(self) -> bool:
        """True if all natural parameters are exactly zero."""
        return bool(self._c.is_independence)

    @property
    def reflection_signs(self) -> np.ndarray:
        """1-D parity signs ``+1`` (even) / ``-1`` (odd) of the ordered basis."""
        return np.asarray(self._c.reflection_signs)

    @property
    def basis_rho(self) -> np.ndarray:
        """Roughness scores of the ordered 1-D basis functions."""
        return np.asarray(self._c.basis_rho)

    @property
    def basis_E(self) -> np.ndarray:
        """Basis values at the grid nodes, shape ``(q, M)``."""
        return np.asarray(self._c.basis_E)

    @property
    def grid_z(self) -> np.ndarray:
        """Normal-score grid nodes ``z`` (length ``M``)."""
        return np.asarray(self._c.grid_z)

    @property
    def grid_u(self) -> np.ndarray:
        """Uniform-scale grid nodes ``Phi(z)`` (length ``M``)."""
        return np.asarray(self._c.grid_u)

    @property
    def grid_m(self) -> np.ndarray:
        """Hat-function grid masses (length ``M``, summing to 1)."""
        return np.asarray(self._c.grid_m)

    def fit_diagnostics(self) -> dict:
        """Convergence/margin certificate of the fitted copula."""
        if not self._info:
            raise ValueError(
                "fit_diagnostics needs a copula fitted with fit / from_data "
                "(parameter-built copulas carry no fit summary)"
            )
        info = self._info
        grad_inf = float(info["grad_inf"])
        margin = self.margin_error
        return {
            "converged": bool(grad_inf <= 1e-6 and margin <= 1e-9),
            "grad_inf": grad_inf,
            "margin_error": margin,
            "penalty": self.penalty,
            "edf": float(info["edf"]),
            "objective": float(info["objective"]),
            "iterations": int(info["iterations"]),
            "sinkhorn_sweeps": int(info["sinkhorn_sweeps"]),
            "nobs": int(info["nobs"]),
            "fit_loglik": float(info["loglik"]),
        }

    # ---- evaluation (all take an n x 2 array) ------------------------------------------
    def pdf(self, u: np.ndarray) -> np.ndarray:
        """Copula density."""
        return self._c.pdf(as_unit_array(u, 2))

    def logpdf(self, u: np.ndarray) -> np.ndarray:
        """Log of the copula density."""
        return self._c.logpdf(as_unit_array(u, 2))

    def cdf(self, u: np.ndarray) -> np.ndarray:
        """Copula distribution function ``C(u1, u2)``, exact for the bilinear grid density."""
        return self._c.cdf(as_unit_array(u, 2))

    def hfunc1(self, u: np.ndarray) -> np.ndarray:
        """h(u2 | u1) = P(U2 <= u2 | U1 = u1)."""
        return self._c.hfunc1(as_unit_array(u, 2))

    def hfunc2(self, u: np.ndarray) -> np.ndarray:
        """h(u1 | u2) = P(U1 <= u1 | U2 = u2)."""
        return self._c.hfunc2(as_unit_array(u, 2))

    def hinv1(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc1` in the second argument (closed form)."""
        return self._c.hinv1(as_unit_array(u, 2))

    def hinv2(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc2` in the first argument (closed form)."""
        return self._c.hinv2(as_unit_array(u, 2))

    def eval_batch(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(logpdf, hfunc1, hfunc2)`` in one shared grid lookup pass."""
        return self._c.eval_batch(as_unit_array(u, 2))

    def loglik(self, u: np.ndarray) -> float:
        """Total log-likelihood of the data."""
        return float(np.sum(self.logpdf(u)))

    def aic(self, u: np.ndarray) -> float:
        """``-2 loglik + 2 npars`` with :attr:`npars` the effective degrees of freedom."""
        return -2.0 * self.loglik(u) + 2.0 * self.npars

    def bic(self, u: np.ndarray) -> float:
        """``-2 loglik + log(n) npars`` with :attr:`npars` the effective degrees of freedom."""
        n = np.asarray(u).shape[0]
        return -2.0 * self.loglik(u) + math.log(n) * self.npars

    # ---- exact D4 symmetries -----------------------------------------------------------
    def _transformed(self, ops: tuple[str, ...]) -> AtomsHSBicop:
        c = self._c
        for op in ops:
            if op == "reflect_u":
                c = c.reflected(0)
            elif op == "reflect_v":
                c = c.reflected(1)
            elif op == "swap":
                c = c.transposed()
            else:
                raise ValueError(f"unknown symmetry operation {op!r}")
        return AtomsHSBicop(_core_obj=c, _info=dict(self._info) if self._info else None)

    def rotated(self, degrees: int) -> AtomsHSBicop:
        """The copula rotated counter-clockwise by ``degrees`` (0, 90, 180 or 270).

        pyvinecopulib convention: 90 gives density ``c(u2, 1 - u1)``, 180
        ``c(1 - u1, 1 - u2)`` and 270 ``c(1 - u2, u1)``. Exact and without refitting:
        the parity-adapted basis and double-centred atom dictionary transform by a signed
        permutation of the parameters (and a transpose).
        """
        ops = {
            0: (),
            90: ("reflect_v", "swap"),
            180: ("reflect_u", "reflect_v"),
            270: ("reflect_u", "swap"),
        }
        if degrees not in ops:
            raise ValueError("degrees must be 0, 90, 180 or 270")
        return self._transformed(ops[degrees])

    def reflected(self, axis: str) -> AtomsHSBicop:
        """The copula of ``(1 - U1, U2)`` (``axis="u1"``) or of ``(U1, 1 - U2)``."""
        if axis not in ("u1", "u2"):
            raise ValueError("axis must be 'u1' or 'u2'")
        return self._transformed(("reflect_u",) if axis == "u1" else ("reflect_v",))

    def transposed(self) -> AtomsHSBicop:
        """The copula of ``(U2, U1)``: density ``c(u2, u1)``."""
        return self._transformed(("swap",))

    def simulate(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Draw ``n`` samples by inverting the conditional distribution."""
        if n < 0:
            raise ValueError("n must be non-negative")
        rng = np.random.default_rng(list(seeds) if seeds else None)
        w = rng.random((n, 2))
        u2 = self._c.hinv1(np.ascontiguousarray(w))
        return np.column_stack([w[:, 0], u2])

    def sample(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Alias of :meth:`simulate`."""
        return self.simulate(n, seeds)

    # ---- (de)serialisation -------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-serialisable state. :meth:`from_dict` restores the copula bit for bit.

        Besides the parameters and basis configuration it stores the Sinkhorn scaling
        vectors, so the margins need not be solved again, and the fit summary.
        """
        cfg = self.basis_config
        return {
            "family": self.family,
            "basis": dict(cfg, r=int(cfg["q"] - cfg["d_herm"])),
            "parameters": self.parameters.tolist(),
            "scaling": [list(self._c.scaling_a), list(self._c.scaling_b)],
            "fit": None if self._info is None else {k: _plain(v) for k, v in self._info.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> AtomsHSBicop:
        if not isinstance(d, dict):
            raise ValueError("an atoms_hs copula dictionary must be a JSON object")
        if d.get("family") != "atoms_hs":
            raise ValueError(f"unsupported family {d.get('family')!r}")
        if "parameters" not in d:
            raise ValueError("atoms_hs dictionary is missing 'parameters'")
        cfg = _to_core_config(d.get("basis")) if "basis" in d else _to_core_config(None)
        expected = _nominal_npars(cfg.M, cfg.zmax, cfg.q, cfg.d_herm, cfg.n_knots, cfg.atoms)
        phi = _as_parameters(d["parameters"], expected).tolist()
        sc = d.get("scaling")
        if sc is not None:
            if not isinstance(sc, (list, tuple)) or len(sc) != 2:
                raise ValueError(f"scaling must be two vectors of {cfg.M} entries")
            try:
                a, b = (np.asarray(x, dtype=float) for x in sc)
            except (TypeError, ValueError):
                raise ValueError(f"scaling must be two vectors of {cfg.M} entries") from None
            if a.shape != (cfg.M,) or b.shape != (cfg.M,):
                raise ValueError(f"scaling must be two vectors of {cfg.M} entries")
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError("scaling entries must be finite")
            core = _core.AtomsHSCopula.from_scaling(phi, a.tolist(), b.tolist(), cfg)
        else:
            core = _core.AtomsHSCopula.from_parameters(phi, cfg)
        info = d.get("fit")
        if info is not None and not isinstance(info, dict):
            raise ValueError("atoms_hs 'fit' must be a dictionary or null")
        return cls(_core_obj=core, _info=dict(info) if info else None)

    def __repr__(self) -> str:
        cfg = self.basis_config
        head = (
            f"<atomvine.experimental.AtomsHSBicop atoms_hs, M={cfg['M']}, Z={cfg['Z']:g}, "
            f"q={cfg['q']}, d_herm={cfg['d_herm']}, atoms={cfg['atoms']}"
        )
        if not self._info:
            return head + ", not fitted>"
        lam, power = self.penalty
        return f"{head}, edf={self.edf:.1f}, lam={lam:g}, power={power:g}>"


def _as_parameters(parameters: Sequence[float] | np.ndarray, n: int) -> np.ndarray:
    try:
        phi = np.asarray(parameters, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError("parameters must be a numeric sequence") from None
    if phi.shape != (n,):
        raise ValueError(f"expected {n} parameters, got {np.asarray(parameters).size}")
    if not np.all(np.isfinite(phi)):
        raise ValueError("parameters must be finite")
    return phi


def _plain(x):
    """A JSON-safe Python scalar (NaN becomes None)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (np.floating, np.integer)):
        return _plain(x.item())
    return x


__all__ = [
    "AtomsHSBicop",
    "ExperimentalWarning",
    "FitControlsAtomsHS",
    "NPARS_ATOMS_HS",
]
