#!/usr/bin/env python3
"""Parity checks: ATOMS8 in atomvine vs. the research vinecopulib Bicop family.

Run with a Python environment that has both editable packages installed, e.g.

    python docs/research/issue17/parity_atoms8.py --output parity_results.json

The script fits both implementations on fixed pseudo-observation datasets and
compares fitted natural parameters, log-likelihood, and the evaluation path
(pdf/cdf/hfunc1/hfunc2/hinv1/hinv2).  It also checks same-parameter evaluation
(so fit-kernel drift is separated from evaluation drift), JSON round-trip,
flip symmetry, h-inverse round-trips, and an ATOMS8-only vine fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student_t


def make_datasets(n: int = 1200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    z = rng.standard_normal((n, 2))

    rho = 0.6
    zg = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]])
    gaussian = norm.cdf(zg)

    df = 4.0
    chi = rng.chisquare(df, size=n)
    zt = zg * np.sqrt(df / chi)[:, None]
    student = student_t.cdf(zt, df)

    theta = 2.0
    v1 = rng.uniform(1e-4, 1 - 1e-4, size=n)
    v2 = rng.uniform(1e-4, 1 - 1e-4, size=n)
    u2 = (1.0 + v1 ** (-theta) * (v2 ** (-theta / (1.0 + theta)) - 1.0)) ** (
        -1.0 / theta
    )
    clayton = np.column_stack([v1, u2])

    return {"gaussian_rho0.6": gaussian, "student_t4_rho0.6": student, "clayton_theta2": clayton}


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    absd = np.abs(a - b)
    rel = absd / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)
    return {"max_abs": float(absd.max()), "max_rel": float(rel.max())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--generic-atomvine", action="store_true",
                        help="force atomvine's generic scalar kernels before fitting")
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--n-eval", type=int, default=2000)
    args = parser.parse_args()

    import atomvine as av
    from atomvine import _core
    import pyvinecopulib as pv

    if args.generic_atomvine:
        _core.set_kernels("generic")
    kernel_name = _core.kernel_name()

    controls = pv.FitControlsBicop(family_set=[pv.families.atoms8], num_threads=1)
    datasets = make_datasets(args.n)
    rng_eval = np.random.default_rng(7)
    eval_u = rng_eval.uniform(0.01, 0.99, size=(args.n_eval, 2))
    eval_u2 = rng_eval.uniform(0.01, 0.99, size=(args.n_eval, 2))

    out: dict[str, object] = {
        "n": args.n,
        "n_eval": args.n_eval,
        "atomvine_kernels": kernel_name,
        "datasets": {},
    }

    for name, u in datasets.items():
        avb = av.Bicop.from_data(u)
        pvb = pv.Bicop.from_data(u, controls)
        pa = np.asarray(avb.parameters)
        pp = pvb.parameters.ravel()
        ll_a = float(avb.loglik(u))
        ll_p = float(pvb.loglik(u))

        rec: dict[str, object] = {
            "parameters": diff_stats(pa, pp),
            "loglik_atomvine": ll_a,
            "loglik_pyvinecopulib": ll_p,
            "loglik_abs_diff": float(abs(ll_a - ll_p)),
            "atomvine_edf": float(avb.edf),
            "pyvinecopulib_npars_edf": float(pvb.npars),
            "eval": {},
        }

        for method, inp in (
            ("pdf", eval_u),
            ("cdf", eval_u),
            ("hfunc1", eval_u),
            ("hfunc2", eval_u),
            ("hinv1", eval_u),
            ("hinv2", eval_u),
        ):
            va = getattr(avb, method)(inp)
            vp = getattr(pvb, method)(inp)
            rec["eval"][method] = diff_stats(va, vp)

        # Same-parameter evaluation: both recompute the log-normaliser from the
        # 52-vector, isolating evaluation-path differences from the fit.
        av_same = av.Bicop(parameters=pp)
        pv_same = pv.Bicop.from_family(
            pv.families.atoms8, parameters=pp.reshape(-1, 1)
        )
        same = {}
        for method in ("pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
            va = getattr(av_same, method)(eval_u)
            vp = getattr(pv_same, method)(eval_u)
            same[method] = diff_stats(va, vp)
        rec["same_parameters_eval"] = same

        # Structural checks through the pyvinecopulib Bicop facade.
        roundtrip = pv.Bicop.from_json(pvb.to_json())
        rec["json_roundtrip_pdf"] = diff_stats(pvb.pdf(eval_u), roundtrip.pdf(eval_u))
        rec["flip_pdf_vs_swapped"] = diff_stats(
            pvb.flip().pdf(eval_u), pvb.pdf(eval_u[:, ::-1])
        )
        rec["flip_hfunc1_vs_hfunc2_swapped"] = diff_stats(
            pvb.flip().hfunc1(eval_u), pvb.hfunc2(eval_u[:, ::-1])
        )
        rec["hinv1_roundtrip"] = diff_stats(
            pvb.hfunc1(np.column_stack([eval_u[:, 0], pvb.hinv1(eval_u)])), eval_u[:, 1]
        )
        rec["hinv2_roundtrip"] = diff_stats(
            pvb.hfunc2(np.column_stack([pvb.hinv2(eval_u), eval_u[:, 1]])), eval_u[:, 0]
        )
        out["datasets"][name] = rec

    # A small 3-d vine fit using only the research family, plus JSON roundtrip.
    rng3 = np.random.default_rng(3)
    n3 = 600
    z3 = rng3.standard_normal((n3, 3))
    z3[:, 1] = 0.5 * z3[:, 0] + np.sqrt(0.75) * z3[:, 1]
    z3[:, 2] = 0.3 * z3[:, 0] - 0.4 * z3[:, 1] + np.sqrt(0.75) * z3[:, 2]
    u3 = norm.cdf(z3)
    vc = pv.Vinecop.from_data(
        u3, controls=pv.FitControlsVinecop(family_set=[pv.families.atoms8], num_threads=2)
    )
    vc2 = pv.Vinecop.from_json(vc.to_json())
    out["vine3d"] = {
        "families": [[c.family_name for c in tree] for tree in vc.pair_copulas],
        "loglik": float(vc.loglik(u3)),
        "roundtrip_loglik_abs_diff": float(abs(vc.loglik(u3) - vc2.loglik(u3))),
        "roundtrip_pdf": diff_stats(vc.pdf(u3[:50]), vc2.pdf(u3[:50])),
    }

    # Tolerance gates used by the prototype (default AVX2 atomvine kernels).
    ok = True
    for rec in out["datasets"].values():
        ok &= rec["parameters"]["max_abs"] < 1e-4
        ok &= rec["loglik_abs_diff"] < 1e-3
        for method in ("pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
            ok &= rec["eval"][method]["max_abs"] < 1e-3
            ok &= rec["same_parameters_eval"][method]["max_abs"] < 1e-9
        ok &= rec["json_roundtrip_pdf"]["max_abs"] < 1e-5
        ok &= rec["flip_pdf_vs_swapped"]["max_abs"] < 1e-5
        ok &= rec["hinv1_roundtrip"]["max_abs"] < 1e-8
        ok &= rec["hinv2_roundtrip"]["max_abs"] < 1e-8
    ok &= out["vine3d"]["roundtrip_loglik_abs_diff"] < 1e-5
    ok &= out["vine3d"]["roundtrip_pdf"]["max_abs"] < 1e-5
    out["tolerance_gates_pass"] = bool(ok)

    text = json.dumps(out, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
