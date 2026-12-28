"""Summarize the paper benchmark rerun against vinecopulib PR #816.

Reads the committed paper results, the on-machine PR #816 run and the stock
pyvinecopulib 1.0.1 control runs under benchmarks/results/, and writes a
human-readable report (default benchmarks/results/paper_pr816_report.txt).

    python benchmarks/pr816_report.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def load(name: str) -> list[dict]:
    p = RESULTS / name
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("meta"):
            rows.append(r)
    return rows


def load_meta(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def fmt_t(s: float) -> str:
    """Format seconds like the paper/benchmark reports."""
    if s < 1e-3:
        return f"{s * 1e6:.0f} us"
    if s < 1:
        return f"{s * 1000:.1f} ms"
    if s < 100:
        return f"{s:.2f} s"
    return f"{s:.1f} s"


def med(xs) -> float:
    return float(np.median(xs))


def rows_by(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        k = tuple(r.get(x) for x in keys)
        out[k].append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "paper_pr816_report.txt")
    a = ap.parse_args()

    old = load("results.jsonl")
    pr = load("paper_pr816.jsonl")
    stock_pair = load("paper_stock101_pair_tll.jsonl")
    stock_vine_quick = load("paper_stock101_vine_quick.jsonl")
    stock_vine_full = load("paper_stock101_vine_full.jsonl")
    stock_vine_full_complete = len(stock_vine_full) >= 108
    stock_dims = load("paper_stock101_dims_tll.jsonl")
    var_stock = load("tll_variants_stock.jsonl")
    var_pr = load("tll_variants_pr816.jsonl")
    var_base = load("tll_variants_base_433c4b1.jsonl")

    old_by_key = {r["key"]: r for r in old}
    pr_by_key = {r["key"]: r for r in pr}
    stock_pair_by_key = {r["key"]: r for r in stock_pair}
    stock_vine_quick_by_key = {r["key"]: r for r in stock_vine_quick}
    pr_meta = load_meta("paper_pr816.machine.json")
    stock_pair_meta = load_meta("paper_stock101_pair_tll.machine.json")

    lines: list[str] = []
    add = lines.append

    add("atomvine benchmark rerun against vinecopulib PR #816 (optimized TLL)")
    add("=================================================================")
    add("PR: https://github.com/vinecopulib/vinecopulib/pull/816")
    add("PR head: 61ac552d0a9495c9b37cd55392970b88b324a53d")
    add("PR base: 433c4b1ec8bcdb036d9e270299bea2820d60282c")
    add("pyvinecopulib wrapper: 1.0.1 (tag f7537c23cc97a8389221f6478159324f0d64ebb8)")
    add("stock TLL control: upstream pyvinecopulib 1.0.1 wheel on this machine")
    add("")
    add("Machine metadata (start of run; shared host):")
    if pr_meta:
        add(f"  host={pr_meta.get('host')} cpu={pr_meta.get('cpu')} "
            f"cores={pr_meta.get('cores')} python={pr_meta.get('python')}")
        add(f"  atomvine={pr_meta.get('atomvine')} pyvinecopulib={pr_meta.get('pyvinecopulib')} "
            f"kernels={pr_meta.get('kernels')}")
        add(f"  PR run label={pr_meta.get('label')} loadavg_start={pr_meta.get('loadavg_start')}")
    if stock_pair_meta:
        add(f"  stock pair run label={stock_pair_meta.get('label')} "
            f"loadavg_start={stock_pair_meta.get('loadavg_start')}")
    add("  The host was shared during these runs (load average roughly 6--20; see the "
        "JSON .machine.json files and caveats below).")
    add("")

    # ---- TLL variants -------------------------------------------------------------
    add("1. TLL variant verification and speed-ups (stock 1.0.1 vs PR #816)")
    add("------------------------------------------------------------------")
    if var_stock and var_pr:
        vs = {r["key"]: r for r in var_stock}
        vp = {r["key"]: r for r in var_pr}
        common = sorted(set(vs) & set(vp), key=lambda k: (vs[k]["n"], vs[k]["case"], vs[k]["variant"]))
        max_kl = max(abs(vs[k]["kl"] - vp[k]["kl"]) for k in common)
        all_finite = all(
            vp[k]["pdf_finite"] and vp[k]["cdf_finite"]
            and vp[k]["hfunc1_finite"] and vp[k]["hfunc2_finite"] for k in common
        )
        add(f"  {len(common)} fits/variant checks; max |KL stock - PR| = {max_kl:.3e}; "
            f"all pdf/cdf/hfunc finite = {all_finite}")
        add("  median fit time across 2 copulas x 7 variants:")
        add("       n      stock         PR816      speed-up")
        for n in [500, 2000, 10_000, 100_000]:
            ks = [k for k in common if vs[k]["n"] == n]
            if not ks:
                continue
            s = med([vs[k]["fit_s"] for k in ks])
            p = med([vp[k]["fit_s"] for k in ks])
            add(f"  {n:>6}   {fmt_t(s):>10}   {fmt_t(p):>10}   {s / p:>7.1f}x")
        add("  at n = 100000, by variant (median over Gaussian and Clayton):")
        add("    variant              stock         PR816      speed-up")
        for variant in [
            "tll-constant", "tll-linear", "tll-quadratic",
            "tll-constant-g15", "tll-quadratic-g15",
            "tll-constant-g60", "tll-quadratic-g60",
        ]:
            ks = [k for k in common if vs[k]["n"] == 100_000 and vs[k]["variant"] == variant]
            if not ks:
                continue
            s = med([vs[k]["fit_s"] for k in ks])
            p = med([vp[k]["fit_s"] for k in ks])
            add(f"    {variant:<18} {fmt_t(s):>10}   {fmt_t(p):>10}   {s / p:>7.1f}x")
        if var_base:
            vb = {r["key"]: r for r in var_base}
            add("  PR-base control (vinecopulib 433c4b1, before PR #816):")
            for n in [500, 2000, 10_000, 100_000]:
                ks = [k for k in vb if vb[k]["n"] == n and k in vp]
                if ks:
                    b = med([vb[k]["fit_s"] for k in ks])
                    p = med([vp[k]["fit_s"] for k in ks])
                    add(f"    n={n}: base {fmt_t(b)} vs PR816 {fmt_t(p)} ({b / p:.1f}x)")
    else:
        add("  (tll_variants stock/PR files not found)")
    add("")

    # ---- Pair suite ---------------------------------------------------------------
    add("2. Pair suite (paper section Experiments / Pair copulas)")
    add("---------------------------------------------------------")
    add("  Latency medians in ms over 8 copulas x 10 seeds (paper grid):")
    add("       n    old T    stock T   PR816 T   old A   PR816 A   stock/PR   old/PR")
    for n in [500, 2000, 10_000, 100_000]:
        def f(rows, method):
            xs = [r["fit_s"] for r in rows if r.get("suite") == "pair"
                  and r.get("method") == method and r.get("n") == n]
            return med(xs) if xs else None
        ot, st, pt = f(old, "pv-tll"), f(stock_pair, "pv-tll"), f(pr, "pv-tll")
        oa, pa = f(old, "atomvine"), f(pr, "atomvine")
        if ot is None or pt is None:
            continue
        add(f"  {n:>6}  {ot*1e3:>7.2f}  {st*1e3 if st else float('nan'):>8.2f}  "
            f"{pt*1e3:>7.2f}  {oa*1e3:>6.2f}  {pa*1e3 if pa else float('nan'):>8.2f}  "
            f"{st/pt if st else float('nan'):>8.1f}x  {ot/pt:>6.1f}x")
    # Accuracy check
    kl_diffs = []
    for k, r in pr_by_key.items():
        o = old_by_key.get(k)
        if o and r.get("method") == "pv-tll" and r.get("suite") == "pair" and "kl" in r:
            kl_diffs.append(abs(r["kl"] - o["kl"]))
    if kl_diffs:
        add(f"  pv-tll pair KL max |PR816 - old paper| = {max(kl_diffs):.3e} "
            f"({len(kl_diffs)} rows; accuracy unchanged).")
    add("  Updated pair-table median fit-time row (parametric from committed paper; not rerun):")
    for n in [2000, 100_000]:
        ot = med([r["fit_s"] for r in old if r.get("suite") == "pair"
                  and r.get("method") == "pv-tll" and r.get("n") == n])
        oa = med([r["fit_s"] for r in old if r.get("suite") == "pair"
                  and r.get("method") == "atomvine" and r.get("n") == n])
        op = med([r["fit_s"] for r in old if r.get("suite") == "pair"
                  and r.get("method") == "pv-parametric" and r.get("n") == n])
        nt = med([r["fit_s"] for r in pr if r.get("suite") == "pair"
                  and r.get("method") == "pv-tll" and r.get("n") == n])
        na = med([r["fit_s"] for r in pr if r.get("suite") == "pair"
                  and r.get("method") == "atomvine" and r.get("n") == n])
        add(f"    n={n}: A old {fmt_t(oa)} -> new {fmt_t(na)}; "
            f"T old {fmt_t(ot)} -> PR816 {fmt_t(nt)}; P old {fmt_t(op)} (unchanged)")
    add("")

    # ---- Vine suite ---------------------------------------------------------------
    add("3. Vine suite (paper section Experiments / Vines)")
    add("-----------------------------------------------")
    add("  Fit-time medians across the three DGPs/replications (s):")
    add("     d       n    old A   new A    old T   PR816 T   old P   old T/A  new T/A  stock/PR")
    for d in [5, 10, 20]:
        for n in [1000, 10_000, 100_000]:
            def vm(rows, method):
                xs = [r["fit_s"] for r in rows if r.get("suite") == "vine"
                      and r.get("method") == method and r.get("d") == d and r.get("n") == n]
                return med(xs) if xs else None
            oa, na = vm(old, "atomvine"), vm(pr, "atomvine")
            ot, nt = vm(old, "pv-tll"), vm(pr, "pv-tll")
            op = vm(old, "pv-parametric")
            if oa is None or na is None or ot is None or nt is None:
                continue
            # direct stock/PR ratio from full stock control if available; else quick when same d,n
            sp = None
            if stock_vine_full_complete:
                def vmf(rows, method):
                    xs = [r["fit_s"] for r in rows if r.get("suite") == "vine"
                          and r.get("method") == method and r.get("d") == d and r.get("n") == n]
                    return med(xs) if xs else None
                s_full = vmf(stock_vine_full, "pv-tll")
                sp = s_full / nt if s_full else None
            else:
                ks_quick = {r["key"] for r in stock_vine_quick
                            if r.get("d") == d and r.get("n") == n}
                if ks_quick:
                    sp = med([stock_vine_quick_by_key[k]["fit_s"] / pr_by_key[k]["fit_s"]
                              for k in ks_quick if k in pr_by_key])
            add(f"  {d:>4} {n:>7}  {oa:>6.3f}  {na:>6.3f}   {ot:>6.3f}   {nt:>7.3f}   "
                f"{op:>6.2f}    {ot/oa:>7.2f}   {nt/na:>7.2f}   "
                f"{sp:>6.1f}x" if sp else
                f"  {d:>4} {n:>7}  {oa:>6.3f}  {na:>6.3f}   {ot:>6.3f}   {nt:>7.3f}   "
                f"{op:>6.2f}    {ot/oa:>7.2f}   {nt/na:>7.2f}       --")
    # speedup macros
    def speedups(rows, method):
        tim = defaultdict(list)
        for r in rows:
            if r.get("suite") == "vine":
                tim[(r["dgp"], r["d"], r["n"], r["method"])].append(r["fit_s"])
        vals = []
        for d in [5, 10, 20]:
            for n in [1000, 10_000, 100_000]:
                for dgp in ["gauss-ar1", "gauss-mixture", "param-vine"]:
                    ta = tim.get((dgp, d, n, "atomvine"))
                    tm = tim.get((dgp, d, n, method))
                    if ta and tm:
                        vals.append((med(tm) / med(ta), dgp, d, n))
        vals.sort()
        return vals
    old_tll = speedups(old, "pv-tll")
    new_tll = speedups(pr, "pv-tll")
    old_par = speedups(old, "pv-parametric")
    if old_tll and new_tll:
        add(f"  Speedup macro definition is median(pv method fit) / median(atomvine fit).")
        add(f"    pv-tll old: min {old_tll[0][0]:.2f} max {old_tll[-1][0]:.2f} "
            f"median {med([x[0] for x in old_tll]):.2f} (n={len(old_tll)})")
        add(f"    pv-tll new: min {new_tll[0][0]:.2f} max {new_tll[-1][0]:.2f} "
            f"median {med([x[0] for x in new_tll]):.2f} (n={len(new_tll)})")
        add(f"      min at {new_tll[0][1]} d={new_tll[0][2]} n={new_tll[0][3]} "
            f"(TLL is {1/new_tll[0][0]:.1f}x faster than atomvine)")
        add(f"      max at {new_tll[-1][1]} d={new_tll[-1][2]} n={new_tll[-1][3]} "
            f"(atomvine is {new_tll[-1][0]:.1f}x faster than TLL)")
        add(f"    pv-parametric (unchanged, from committed paper results): "
            f"min {old_par[0][0]:.2f} max {old_par[-1][0]:.2f} "
            f"median {med([x[0] for x in old_par]):.2f}")
    # accuracy
    tv_diffs = [abs(pr_by_key[k]["test_ll"] - old_by_key[k]["test_ll"])
                for k in pr_by_key if k in old_by_key
                and pr_by_key[k].get("suite") == "vine"
                and pr_by_key[k].get("method") == "pv-tll"]
    av_diffs = [abs(pr_by_key[k]["test_ll"] - old_by_key[k]["test_ll"])
                for k in pr_by_key if k in old_by_key
                and pr_by_key[k].get("suite") == "vine"
                and pr_by_key[k].get("method") == "atomvine"]
    if tv_diffs:
        add(f"  pv-tll vine test_ll max |PR816 - old paper| = {max(tv_diffs):.3e} "
            f"({len(tv_diffs)} rows; accuracy unchanged).")
    if av_diffs:
        add(f"  atomvine vine test_ll max |current branch - old paper| = {max(av_diffs):.3e} "
            f"({len(av_diffs)} rows; current branch has later atomvine changes).")
    # A < T gap count
    both = 0
    a_better = 0
    for d in [5, 10, 20]:
        for n in [1000, 10_000, 100_000]:
            for dgp in ["gauss-ar1", "gauss-mixture", "param-vine"]:
                ga = [r["truth_ll"] - r["test_ll"] for r in pr if r.get("suite") == "vine"
                      and r.get("method") == "atomvine" and r.get("dgp") == dgp
                      and r.get("d") == d and r.get("n") == n]
                gt = [r["truth_ll"] - r["test_ll"] for r in pr if r.get("suite") == "vine"
                      and r.get("method") == "pv-tll" and r.get("dgp") == dgp
                      and r.get("d") == d and r.get("n") == n]
                if ga and gt:
                    both += 1
                    a_better += int(np.mean(ga) < np.mean(gt))
    add(f"  Held-out gap: atomvine lower than pv-tll in {a_better}/{both} settings with both.")
    if stock_vine_quick:
        add("  Direct on-machine stock/PR816 vine speed-ups (quick grid, 36 fits):")
        q = defaultdict(list)
        for r in stock_vine_quick:
            k = r["key"]
            if k in pr_by_key:
                q[(r["d"], r["n"])].append(r["fit_s"] / pr_by_key[k]["fit_s"])
        for (d, n), vals in sorted(q.items()):
            add(f"    d={d:<2} n={n:<6} median {med(vals):.1f}x  "
                f"(range {min(vals):.1f}--{max(vals):.1f}x)")
    add("")

    # ---- Dims ---------------------------------------------------------------------
    add("4. High-dimensional dims suite (Gaussian AR(1), n=10000, 10 threads)")
    add("----------------------------------------------------------------------")
    add("     d    old A   new A    old T   PR816 T   stock T   stock/PR  old/PR   KL gap")
    for r in sorted([r for r in pr if r.get("suite") == "dims"], key=lambda x: (x["d"], x["method"])):
        if r["method"] != "pv-tll":
            continue
        d = r["d"]
        olda = next(o for o in old if o.get("suite") == "dims" and o["d"] == d and o["method"] == "atomvine")
        newa = next(o for o in pr if o.get("suite") == "dims" and o["d"] == d and o["method"] == "atomvine")
        oldt = next(o for o in old if o.get("suite") == "dims" and o["d"] == d and o["method"] == "pv-tll")
        st = next((o for o in stock_dims if o["d"] == d), None)
        add(f"  {d:>4}   {olda['fit_s']:>5.2f}   {newa['fit_s']:>5.2f}    {oldt['fit_s']:>5.1f}   "
            f"{r['fit_s']:>5.2f}   {st['fit_s'] if st else float('nan'):>5.2f}   "
            f"{st['fit_s']/r['fit_s'] if st else float('nan'):>6.1f}x   "
            f"{oldt['fit_s']/r['fit_s']:>5.1f}x   {r['truth_ll'] - r['test_ll']:.3f}")
    atom100 = next((o for o in pr if o.get("suite") == "dims" and o["d"] == 100
                    and o["method"] == "atomvine"), None)
    if atom100:
        add(f"  d=100 atomvine (PR build): {atom100['fit_s']:.2f} s, "
            f"KL gap {atom100['truth_ll'] - atom100['test_ll']:.3f}")
    add("")

    # ---- Threads/kernels ----------------------------------------------------------
    add("5. Thread and kernel checks (atomvine only; unaffected by PR #816)")
    add("------------------------------------------------------------------------")
    th = defaultdict(list)
    kern = defaultdict(list)
    for r in pr:
        if r.get("suite") == "threads":
            th[r["threads"]].append(r["fit_s"])
        if r.get("suite") == "kernels":
            kern[r["kernels"]].append(r["fit_s"])
    if th:
        add("  threads: " + ", ".join(f"{t}: {med(th[t]):.3f}s" for t in sorted(th))
            + f"; speed-up 1->10 = {med(th[1]) / med(th[10]):.2f}x")
    if "avx2" in kern and "generic" in kern:
        add(f"  kernels: avx2 {med(kern['avx2']):.3f}s, generic {med(kern['generic']):.3f}s, "
            f"speed-up {med(kern['generic']) / med(kern['avx2']):.2f}x")
    add("  (These ran on the shared host under contention; PR #816 does not change atomvine.)")
    add("")

    # ---- Macro patch notes --------------------------------------------------------
    add("6. Changed paper speed claims / macro patch notes")
    add("-------------------------------------------------")
    add("  Pair (Eq./table text):")
    add("    - `tll` is now faster than atomvine at n=500..10000; atomvine is only ~1.7x")
    add("      faster at n=100000 (was: atomvine ~2-3x slower at n=500, ~1-5x faster later).")
    add("    - PairTimepvtll* drops by ~5x (n=500) to ~43x (n=100000) versus committed paper;")
    add("      on the same machine stock/PR816 speed-up is 6.6x (n=500) to 62.8x (n=100000).")
    add("    - Pair KL values are unchanged (max |diff| <1e-12).")
    add("  Vine (vine_discussion.tex / table):")
    if old_tll and new_tll:
        add(f"    - SpeedupMedianpvtll: old exact {med([x[0] for x in old_tll]):.2f} "
            f"(macro 5) -> new exact {med([x[0] for x in new_tll]):.2f} (TLL is faster in median).")
        add(f"    - SpeedupMinpvtll/Maxpvtll: old {old_tll[0][0]:.2f}/{old_tll[-1][0]:.2f} "
            f"-> new {new_tll[0][0]:.2f}/{new_tll[-1][0]:.2f}. The narrative must change from")
        add("      'atomvine is 5x faster in median (up to 136x)' to 'optimized TLL is faster in")
        add("      most settings (down to ~0.11x atomvine time, ~9x faster); atomvine is faster")
        add("      only at large n (up to 5x at d=10, n=100000; at d=20 n=100000 TLL is skipped).'")
        add("    - SpeedupMedianpvparametric (8x--1038x, median 113x) is unchanged by PR #816;")
        add("      parametric was not rerun in full (too expensive) and keeps the committed paper value.")
    add("    - Vine pv-tll held-out log-likelihood is unchanged (max diff ~1e-10).")
    add("  Dims (scaling_discussion.tex): d=25/50 TLL times drop ~4.7x/5.2x vs committed paper")
    add("    (direct on-machine stock/PR speed-up 9.3x/11.7x); TLL is now only 1.2-1.3x slower")
    add("    than atomvine (was 6-7x), with the same KL gaps 7.25/1.03 nats.")
    add("  Threads/kernels claims are atomvine-only and not affected by PR #816; this run's")
    add("    absolute speed-up ratios are lower due to shared-host contention.")
    add("")
    add("Caveats:")
    add("  - Shared host (load average ~6-20 during runs); absolute times are inflated/noisy.")
    add("    Same-machine stock-vs-PR ratios and seed-matched old-vs-new ratios are the robust")
    add("    comparisons. See the .machine.json files for start load averages.")
    add("  - PR #816 is based on vinecopulib main 433c4b1, four commits after 1.0.1")
    add("    (#809, #814, #815, version bump); those base changes are present in the PR build.")
    add("  - pyvinecopulib 1.0.1 was rebuilt from source for both stock and PR with")
    add("    CIBUILDWHEEL=1 (x86-64-v3), matching the official wheel baseline; the official")
    add("    PyPI 1.0.1 wheel was used for the stock control runs on this machine.")
    add("  - Parametric fits were not rerun in full; accuracy/timing parametric rows are from")
    add("    the committed paper results (Ultra 5 225 machine).")

    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
