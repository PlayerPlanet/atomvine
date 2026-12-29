"""Memory reproducers for the sink4 pair copula and mixed-family vine paths.

Every measurement runs in a fresh subprocess so RSS/HWM are not polluted by earlier
allocations.  The driver wraps each worker with ``/usr/bin/time -v`` and also records the
worker's own RSS before/after plus a sampling-thread peak during the timed call.

Usage:
  python benchmarks/memory/sink4.py --list
  python benchmarks/memory/sink4.py --case pair_fit --n 100000 --auto 0
  python benchmarks/memory/sink4.py --driver pair_fit_states
  python benchmarks/memory/sink4.py --all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

warnings.simplefilter("ignore", FutureWarning)

from atomvine.experimental import FitControlsSink4, Sink4Bicop  # noqa: E402

import atomvine as av  # noqa: E402

PAGE = os.sysconf("SC_PAGE_SIZE")


def rss_bytes() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE


def hwm_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


class RssSampler:
    """Poll RSS while a call runs (best-effort peak, catches C++/numpy transients)."""

    def __init__(self) -> None:
        self.peak = rss_bytes()
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop:
            r = rss_bytes()
            if r > self.peak:
                self.peak = r
            time.sleep(0.0005)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop = True
        self.thread.join()
        return False


def deep_size(obj, seen=None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(deep_size(x, seen) for x in obj)
    return size


def gauss_mixture_copula(d: int, n: int, seed: int = 101) -> np.ndarray:
    """Two AR(rho) / AR(-rho) Gaussian mixture components on the copula scale."""
    rng = np.random.default_rng(seed)
    i = np.arange(d)
    R1 = 0.8 ** np.abs(i[:, None] - i[None, :])
    R2 = (-0.8) ** np.abs(i[:, None] - i[None, :])
    L1 = np.linalg.cholesky(R1)
    L2 = np.linalg.cholesky(R2)
    comp = rng.random(n) < 0.5
    z = rng.standard_normal((n, d))
    z = np.where(comp[:, None], z @ L1.T, z @ L2.T)
    return np.ascontiguousarray(av.to_pseudo_obs(z))


def gauss_copula(d: int, n: int, seed: int = 101, rho: float = 0.6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    i = np.arange(d)
    R = rho ** np.abs(i[:, None] - i[None, :])
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    return np.ascontiguousarray(av.to_pseudo_obs(z))


def vine_data(kind: str, d: int, n: int) -> np.ndarray:
    return gauss_mixture_copula(d, n) if kind == "mixture" else gauss_copula(d, n)


def dvine_matrix(d: int) -> np.ndarray:
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def pair_data(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).random((n, 2))


def core_sizes() -> dict:
    M = 61
    MM = M * M
    MP = M + 2
    MPM = MP * MP
    KE = 12
    NEE = KE * KE
    NATOMS = 8
    NPHI = 152
    NMM = 2 * M
    d = 8
    grid = (61 + 61 + 63 + 62 + 62 + 61) * d + 16384 * 2
    basis = grid + (32 * 61 + 12 + 12 * 32 + 12 * 61 + 61 * 12 + NEE * 61 * 2 + NATOMS * MM) * d
    sinkwork = (2 * MM + 6 * M) * d
    scratch_fields = {
        "S": MM, "P": MM, "TE": KE * M, "SinkWork": 2 * MM + 6 * M, "a+b": 2 * M,
        "Pacc": MM, "Y": NEE * M, "H": NPHI * NPHI, "PF": NATOMS * MM,
        "PE+EP": 2 * M * KE, "C": NMM * NPHI, "Mm": NMM * NMM, "ZT": NPHI * NMM,
        "Lc": NPHI * NPHI, "Linv": NPHI * NPHI, "Binv": NPHI * NPHI, "gr": NPHI,
    }
    scratch = sum(scratch_fields.values()) * d
    fitresult = (NPHI + MM + 2 * M + 4 + 2) * d + 3 * 4  # arrays+4 doubles+2 doubles+3 ints
    fitresult = ((fitresult + 7) // 8) * 8
    state = fitresult + 8 + (2 * MPM + 2 * MPM + 2 * MPM) * d  # FitResult + bool + Dt,cum,Icum,Id
    return {
        "Grid_bytes": grid,
        "Basis_bytes": basis,
        "SinkWork_bytes": sinkwork,
        "Scratch_bytes": scratch,
        "Scratch_fields_doubles": scratch_fields,
        "FitResult_bytes": fitresult,
        "State_bytes": state,
        "State_parts": {
            "FitResult": fitresult,
            "Dt_both": 2 * MPM * d,
            "cum_both": 2 * MPM * d,
            "Icum": MPM * d,
            "Id": MPM * d,
            "Dt1_transpose": MPM * d,
            "P_in_FitResult": MM * d,
            "Icum_plus_Id": 2 * MPM * d,
        },
        "auto_6_FitResults": 6 * fitresult,
    }


def run_case(args) -> dict:
    case = args.case
    out: dict = {"case": case}
    if args.params:
        out["params"] = args.params

    if case == "import":
        out["rss"] = rss_bytes()
        out["kernel"] = av.kernel_name()
        return out

    if case == "indep":
        before = rss_bytes()
        b = Sink4Bicop()
        after = rss_bytes()
        many = [Sink4Bicop() for _ in range(100)]
        after_many = rss_bytes()
        out.update(rss_before=before, rss_after=after, rss_after_100=after_many,
                   n=100, held=len(many))
        return out

    if case == "states_from_dict":
        base = Sink4Bicop()
        d = base.to_dict()
        del base
        count = args.count
        before = rss_bytes()
        objs = [Sink4Bicop.from_dict(d) for _ in range(count)]
        after = rss_bytes()
        out.update(count=count, rss_before=before, rss_after=after,
                   bytes_per_state=(after - before) / count)
        return out

    if case == "pair_setup":
        x = pair_data(args.n)
        out.update(n=args.n, rss=rss_bytes(), x_bytes=x.nbytes)
        return out

    if case == "pair_fit":
        x = pair_data(args.n)
        b0 = Sink4Bicop()  # force Basis/independence before timing
        del b0
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            b = Sink4Bicop.from_data(
                x, FitControlsSink4(auto=bool(args.auto), num_threads=args.threads)
            )
            secs = time.perf_counter() - t0
        out.update(
            n=args.n, auto=int(args.auto), threads=args.threads, rss_before=before,
            rss_after=rss_bytes(), peak_sampled=s.peak, hwm=hwm_bytes(), seconds=secs,
            edf=float(b.edf), iterations=int(b.fit_iterations), nobs=int(b.nobs),
        )
        return out

    if case == "pair_fit_repeated":
        x = pair_data(args.n)
        ctl = FitControlsSink4(auto=False, num_threads=1)
        before = rss_bytes()
        b = Sink4Bicop.from_data(x, ctl)
        rss1 = rss_bytes()
        for _ in range(args.count - 1):
            b = Sink4Bicop.from_data(x, ctl)
        rssN = rss_bytes()
        held = [Sink4Bicop.from_data(x, ctl) for _ in range(10)]
        rss_held = rss_bytes()
        out.update(
            n=args.n, count=args.count, rss_before=before, rss_after_first=rss1,
            rss_after_repeated=rssN, rss_after_10_held=rss_held,
            retained_10=(rss_held - rssN), n_held=len(held),
        )
        return out

    if case == "pair_eval":
        b = Sink4Bicop()  # independence state, cheap setup
        n = args.n
        q = np.random.default_rng(2).random((n, 2))
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            if args.op == "loglik":
                val = b.loglik(q)
            else:
                val = getattr(b, args.op)(q)
            secs = time.perf_counter() - t0
        out.update(
            n=n, op=args.op, rss_before=before, rss_after=rss_bytes(),
            peak_sampled=s.peak, hwm=hwm_bytes(), seconds=secs,
            output_bytes=int(getattr(val, "nbytes", 0)),
        )
        return out

    if case == "pair_fit_core":
        x = pair_data(args.n)
        b0 = Sink4Bicop()
        del b0
        s = FitControlsSink4(auto=False, num_threads=1)._to_core()
        s.rank = bool(args.rank)
        import atomvine._core as core

        before = rss_bytes()
        with RssSampler() as samp:
            t0 = time.perf_counter()
            c = core.Sink4Copula.fit(x, s)
            secs = time.perf_counter() - t0
        out.update(
            n=args.n, rank=int(args.rank), rss_before=before, rss_after=rss_bytes(),
            peak_sampled=samp.peak, hwm=hwm_bytes(), seconds=secs,
        )
        return out

    if case == "pair_simulate":
        b = Sink4Bicop()
        np.random.default_rng(0).random((2, 2))  # pay numpy RNG one-time setup
        n = args.n
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            x = b.simulate(n, seeds=(1, 2))
            secs = time.perf_counter() - t0
        out.update(
            n=n, rss_before=before, rss_after=rss_bytes(), peak_sampled=s.peak,
            hwm=hwm_bytes(), seconds=secs, shape=list(x.shape), out_bytes=x.nbytes,
        )
        return out

    if case == "pair_dict":
        x = pair_data(1000)
        b = Sink4Bicop.from_data(x, FitControlsSink4(auto=False))
        d = b.to_dict()
        js = json.dumps(d)
        deep = deep_size(d)
        tracemalloc.start()
        d2 = json.loads(js)
        c = Sink4Bicop.from_dict(d2)
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out.update(
            dict_deep_bytes=deep, json_bytes=len(js), json_load_tracemalloc_peak=peak,
            json_load_tracemalloc_cur=cur, params_len=len(d["parameters"]),
            scaling_entries=[len(d["scaling"][0]), len(d["scaling"][1])],
        )
        return out

    if case == "sizes":
        out.update(core_sizes())
        return out

    if case == "vine_setup":
        u = vine_data(args.data, args.d, args.n)
        out.update(d=args.d, n=args.n, data=args.data, rss=rss_bytes(), u_bytes=u.nbytes)
        return out

    if case == "vine_fixed_fit":
        u = vine_data(args.data, args.d, args.n)
        M = dvine_matrix(args.d)
        fams = ("sink4",) if args.family == "sink4" else ("atoms8", "sink4")
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            v = av.Vinecop.from_data(
                u,
                av.FitControlsVinecop(family_set=fams, num_threads=args.threads),
                matrix=M,
            )
            secs = time.perf_counter() - t0
        fam_counts = {}
        for tree in v.families:
            for f in tree:
                fam_counts[f] = fam_counts.get(f, 0) + 1
        out.update(
            d=args.d, n=args.n, family=args.family, threads=args.threads,
            rss_before=before, rss_after=rss_bytes(), peak_sampled=s.peak, hwm=hwm_bytes(),
            seconds=secs, families=fam_counts,
            candidate_fits=int(v._v.candidate_fits),
        )
        return out

    if case == "vine_select":
        u = vine_data(args.data, args.d, args.n)
        fams = ("sink4",) if args.family == "sink4" else ("atoms8", "sink4")
        ctl = av.FitControlsVinecop(family_set=fams, num_threads=args.threads)
        if args.criterion:
            ctl = av.FitControlsVinecop(
                family_set=fams, num_threads=args.threads, selection_criterion=args.criterion
            )
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            v = av.Vinecop.from_data(u, ctl)
            secs = time.perf_counter() - t0
        fam_counts = {}
        for tree in v.families:
            for f in tree:
                fam_counts[f] = fam_counts.get(f, 0) + 1
        out.update(
            d=args.d, n=args.n, family=args.family, threads=args.threads,
            rss_before=before, rss_after=rss_bytes(), peak_sampled=s.peak, hwm=hwm_bytes(),
            seconds=secs, families=fam_counts,
            candidate_fits=int(v._v.candidate_fits),
        )
        return out

    if case == "vine_eval":
        u = vine_data(args.data, args.d, args.n)
        M = dvine_matrix(args.d)
        fams = ("sink4",) if args.family == "sink4" else ("atoms8", "sink4")
        v = av.Vinecop.from_data(
            u,
            av.FitControlsVinecop(
                family_set=fams, num_threads=1, selection_criterion="loglik"
            ),
            matrix=M,
        )
        q = np.random.default_rng(5).random((args.m, args.d))
        before = rss_bytes()
        with RssSampler() as s:
            t0 = time.perf_counter()
            lp = v.logpdf(q, num_threads=args.threads)
            secs = time.perf_counter() - t0
        out.update(
            d=args.d, n=args.n, m=args.m, family=args.family, threads=args.threads,
            rss_before=before, rss_after=rss_bytes(), peak_sampled=s.peak, hwm=hwm_bytes(),
            seconds=secs, out_bytes=lp.nbytes,
        )
        return out

    if case == "vine_dict":
        u = vine_data(args.data, args.d, args.n)
        M = dvine_matrix(args.d)
        fams = ("sink4",) if args.family == "sink4" else ("atoms8", "sink4")
        v = av.Vinecop.from_data(
            u,
            av.FitControlsVinecop(
                family_set=fams, num_threads=1, selection_criterion="loglik"
            ),
            matrix=M,
        )
        n_sink4 = sum(f == "sink4" for tree in v.families for f in tree)
        tracemalloc.start()
        d = v.to_dict()
        js = json.dumps(d)
        tracemalloc.stop()
        deep = deep_size(d)
        before = rss_bytes()
        d2 = json.loads(js)
        tracemalloc.start()
        v2 = av.Vinecop.from_dict(d2)
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out.update(
            d=args.d, n=args.n, family=args.family, n_sink4=n_sink4,
            dict_deep_bytes=deep, json_bytes=len(js),
            rss_before_load=before, rss_after_load=rss_bytes(),
            load_tracemalloc_peak=peak,
        )
        return out

    if case == "vine_rosenblatt":
        u = vine_data(args.data, args.d, args.n)
        M = dvine_matrix(args.d)
        v = av.Vinecop.from_data(
            u,
            av.FitControlsVinecop(
                family_set=("sink4",), num_threads=1, selection_criterion="loglik"
            ),
            matrix=M,
        )
        q = np.random.default_rng(6).random((args.m, args.d))
        before = rss_bytes()
        tracemalloc.start()
        with RssSampler() as s:
            t0 = time.perf_counter()
            w = v.rosenblatt(q)
            secs = time.perf_counter() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out.update(
            d=args.d, n=args.n, m=args.m, threads=1, rss_before=before,
            rss_after=rss_bytes(), peak_sampled=s.peak, hwm=hwm_bytes(),
            seconds=secs, out_bytes=w.nbytes, tracemalloc_peak=peak,
        )
        return out

    raise SystemExit(f"unknown case {case}")


def parse_maxrss(stderr: str) -> int | None:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    return int(m.group(1)) if m else None


def run_one(case: str, **kw) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", case]
    for k, v in kw.items():
        if v is None:
            continue
        if isinstance(v, bool):
            v = int(v)
        cmd += [f"--{k}", str(v)]
    tcmd = ["/usr/bin/time", "-v"] + cmd
    r = subprocess.run(tcmd, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"{case} failed:\n{r.stderr[-2000:]}\n{r.stdout[-1000:]}")
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    if not line:
        raise RuntimeError(f"{case}: no RESULT line: {r.stdout[-1000:]}")
    res = json.loads(line[-1][7:])
    res["time_maxrss_kb"] = parse_maxrss(r.stderr)
    return res


def mib(x):
    return round(x / (1024 * 1024), 3) if isinstance(x, (int, float)) else x


def driver(which: str) -> None:
    results = []
    if which == "sizes":
        results.append(run_one("sizes"))
    elif which == "basics":
        results.append(run_one("import"))
        results.append(run_one("indep"))
        results.append(run_one("sizes"))
        results.append(run_one("states_from_dict", count=100))
        results.append(run_one("pair_dict"))
    elif which == "pair_fit":
        for n in (1000, 5000, 100000, 500000):
            results.append(run_one("pair_setup", n=n))
            for auto in (0, 1):
                results.append(run_one("pair_fit", n=n, auto=auto, threads=1))
        for rank in (1, 0):
            results.append(run_one("pair_fit_core", n=500000, rank=rank))
        results.append(run_one("pair_fit_repeated", n=5000, count=10))
    elif which == "eval":
        for op in ("logpdf", "hfunc1", "hinv1", "cdf", "loglik"):
            results.append(run_one("pair_setup", n=200000))
            results.append(run_one("pair_eval", n=200000, op=op))
        for n in (1000000,):
            for op in ("logpdf", "loglik"):
                results.append(run_one("pair_eval", n=n, op=op))
        results.append(run_one("pair_simulate", n=1000000))
    elif which == "vine":
        results.append(run_one("vine_setup", d=8, n=2000))
        for threads in (1, 16):
            results.append(
                run_one("vine_fixed_fit", d=8, n=2000, family="sink4", threads=threads)
            )
            results.append(
                run_one("vine_select", d=8, n=2000, family="sink4", threads=threads)
            )
            results.append(
                run_one("vine_select", d=8, n=2000, family="mixed", threads=threads)
            )
        results.append(
            run_one("vine_fixed_fit", d=8, n=2000, data="gauss", family="mixed", threads=1)
        )
        results.append(
            run_one(
                "vine_select", d=8, n=2000, data="mixture", family="mixed", threads=1,
                criterion="loglik",
            )
        )
        results.append(run_one("vine_select", d=10, n=2000, family="sink4", threads=1))
        results.append(run_one("vine_select", d=10, n=2000, family="mixed", threads=1))
    elif which == "vine_eval":
        for threads in (1, 16):
            for fam in ("sink4", "mixed"):
                results.append(
                    run_one("vine_eval", d=8, n=1000, m=300000, family=fam, threads=threads)
                )
    elif which == "vine_dict":
        for fam in ("sink4", "mixed"):
            results.append(run_one("vine_dict", d=8, n=800, family=fam))
    elif which == "vine_rosenblatt":
        for d, m in ((4, 20000), (8, 20000)):
            results.append(run_one("vine_rosenblatt", d=d, n=800, m=m))
    elif which == "all":
        for w in ("basics", "pair_fit", "eval", "vine", "vine_eval", "vine_dict", "vine_rosenblatt"):
            driver(w)
        return
    else:
        raise SystemExit(f"unknown driver {which}")
    print(json.dumps(results, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--driver")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--m", type=int, default=100000)
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--auto", type=int, default=1)
    ap.add_argument("--atoms", type=int, default=1)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--family", default="sink4")
    ap.add_argument("--criterion", default="")
    ap.add_argument("--data", default="mixture")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--op", default="logpdf")
    ap.add_argument("--params", default="")
    a = ap.parse_args()
    if a.list:
        print("cases: import indep sizes states_from_dict pair_setup pair_fit pair_fit_core "
              "pair_fit_repeated pair_eval pair_simulate pair_dict vine_setup vine_fixed_fit "
              "vine_select vine_eval vine_dict vine_rosenblatt")
        return
    if a.driver:
        driver(a.driver)
        return
    if not a.case:
        ap.error("pass --case, --driver or --list")
    res = run_case(a)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
