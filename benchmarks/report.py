"""Turn benchmarks/out/results.jsonl into the white paper's figures and tables.

    python benchmarks/report.py benchmarks/out/results.jsonl --paper paper

Writes paper/figures/*.pdf and paper/generated/results.tex (LaTeX macros and table bodies),
so every number in the paper comes from the raw results.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scienceplots  # noqa: E402,F401  (registers the "science" styles)

# SciencePlots "science" style with Paul Tol's colour-blind-safe "bright" cycle; markers keep the
# series apart in greyscale print. LaTeX text rendering matches the paper's fonts; pass
# --no-latex where no TeX installation is available.
STYLES = ["science", "bright"]
_BRIGHT = ["#4477AA", "#EE6677", "#228833"]
STYLE = {
    "atomvine": dict(color=_BRIGHT[0], marker="o", label="atomvine (ATOMS8)"),
    "pv-tll": dict(color=_BRIGHT[1], marker="s", label="pyvinecopulib tll"),
    "pv-parametric": dict(color=_BRIGHT[2], marker="^", label="pyvinecopulib parametric"),
}
METHODS = list(STYLE)


def use_style(latex: bool) -> None:
    plt.style.use(STYLES + ([] if latex else ["no-latex"]))
    plt.rcParams.update({"lines.markersize": 3, "legend.frameon": False, "pdf.fonttype": 42})


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def macro_name(*parts: str) -> str:
    """LaTeX macro names may only contain letters."""
    out = ""
    for p in parts:
        for ch in str(p):
            if ch.isalpha():
                out += ch
            elif ch.isdigit():
                out += "ZOTTFFSSEN"[int(ch)]  # digits spelled as letters: 0->Z, 1->O, ...
    return out


def fmt_time(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.0f}\\,ms"
    if s < 100:
        return f"{s:.1f}\\,s"
    return f"{s:.0f}\\,s"


def fmt_n(n: int) -> str:
    return {
        300: "300",
        500: "500",
        1000: "$10^3$",
        2000: "2000",
        3000: "3000",
        10_000: "$10^4$",
        100_000: "$10^5$",
    }.get(n, str(n))


# ---- pair suite -------------------------------------------------------------------------
PAIR_LABEL = {
    "gaussian": "Gaussian",
    "student": "Student $t_4$",
    "clayton": "Clayton",
    "gumbel": "Gumbel",
    "frank": "Frank",
    "joe": "Joe",
    "bb1": "BB1",
    "clayton-270": "Clayton $270^\\circ$",
}


def pair_outputs(rows, fig_dir: Path, macros: list[str]) -> str:
    agg = defaultdict(list)
    tim = defaultdict(list)
    for r in rows:
        agg[(r["case"], r["n"], r["method"])].append(r["kl"])
        tim[(r["n"], r["method"])].append(r["fit_s"])
    cases = [c for c in PAIR_LABEL if any(k[0] == c for k in agg)]
    ns = sorted({k[1] for k in agg})
    if not cases:
        return ""

    # Figure: KL against n, one panel per case.
    ncol = 4
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.5, 1.35 * nrow), sharex=True)
    for ax, case in zip(np.ravel(axes), cases, strict=False):
        for m in METHODS:
            xs = [n for n in ns if agg.get((case, n, m))]
            ys = [max(np.mean(agg[(case, n, m)]), 1e-5) for n in xs]
            if xs:
                st = STYLE[m]
                ax.plot(xs, ys, color=st["color"], marker=st["marker"], label=st["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(PAIR_LABEL[case])
    for ax in np.ravel(axes)[len(cases) :]:
        ax.set_visible(False)
    for ax in np.ravel(axes)[-ncol:]:
        ax.set_xlabel("$n$")
    fig.supylabel("KL divergence to the truth (nats)")
    handles, labels = np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "pair_kl.pdf", bbox_inches="tight")
    plt.close(fig)

    # Table: KL at the largest and a small n, plus median fit times.
    n_show = [n for n in (2000, 100_000) if n in ns] or ns[-1:]
    lines = []
    for case in cases:
        cells = [PAIR_LABEL[case]]
        for n in n_show:
            vals = {m: np.mean(agg[(case, n, m)]) for m in METHODS if agg.get((case, n, m))}
            best = min(vals.values()) if vals else None
            for m in METHODS:
                if m not in vals:
                    cells.append("--")
                    continue
                s = f"{vals[m] * 1000:.1f}"
                cells.append(f"\\textbf{{{s}}}" if vals[m] == best else s)
        lines.append(" & ".join(cells) + r" \\")
    time_cells = ["median fit time"]
    for n in n_show:
        for m in METHODS:
            t = tim.get((n, m))
            time_cells.append(fmt_time(float(np.median(t))) if t else "--")
    lines.append(r"\midrule")
    lines.append(" & ".join(time_cells) + r" \\")
    # \ensuremath, so the macros work both in text and inside $...$.
    for name, n_val in (("PairNlarge", n_show[-1]), ("PairNsmall", n_show[0])):
        macros.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{fmt_n(n_val).strip('$')}}}}}")
    for n in ns:
        for m in METHODS:
            t = tim.get((n, m))
            if t:
                macros.append(
                    f"\\newcommand{{\\{macro_name('PairTime', m, n)}}}"
                    f"{{{fmt_time(float(np.median(t)))}}}"
                )
    for case in cases:
        for n in ns:
            for m in METHODS:
                v = agg.get((case, n, m))
                if v:
                    macros.append(
                        f"\\newcommand{{\\{macro_name('PairKL', case, m, n)}}}"
                        f"{{{np.mean(v) * 1000:.2f}}}"
                    )
    return "\n".join(lines)


# ---- vine suite -------------------------------------------------------------------------
DGP_LABEL = {
    "gauss-ar1": "Gaussian AR(1)",
    "param-vine": "Random parametric R-vine",
    "gauss-mixture": "Gaussian mixture (non-simplified)",
}
DGP_SHORT = {
    "gauss-ar1": "Gaussian AR(1)",
    "param-vine": "parametric R-vine",
    "gauss-mixture": "Gaussian mixture",
}


def vine_outputs(rows, fig_dir: Path, macros: list[str]) -> str:
    gap = defaultdict(list)
    tim = defaultdict(list)
    for r in rows:
        k = (r["dgp"], r["d"], r["n"], r["method"])
        gap[k].append(r["truth_ll"] - r["test_ll"])
        tim[k].append(r["fit_s"])
    # One row per (d, n): fit time (median over all models and replications), then the KL gap
    # of each method for each model side by side.
    lines = []
    speedups = []
    dgps = [g for g in DGP_LABEL if any(k[0] == g for k in gap)]
    settings = sorted({(k[1], k[2]) for k in gap})
    for d, n in settings:
        cells = [str(d), fmt_n(n)]
        for m in METHODS:
            t = [x for g in dgps for x in tim.get((g, d, n, m), [])]
            cells.append(fmt_time(float(np.median(t))) if t else "--")
        for dgp in dgps:
            vals = {m: np.mean(gap[(dgp, d, n, m)]) for m in METHODS if gap.get((dgp, d, n, m))}
            best = min(vals.values()) if vals else None
            for m in METHODS:
                if m not in vals:
                    cells.append("--")
                    continue
                s = f"{vals[m]:.3f}" if vals[m] < 1 else f"{vals[m]:.2f}"
                cells.append(f"\\textbf{{{s}}}" if np.isclose(vals[m], best) else s)
            ta = tim.get((dgp, d, n, "atomvine"))
            for m in ("pv-tll", "pv-parametric"):
                tm = tim.get((dgp, d, n, m))
                if ta and tm:
                    speedups.append((m, float(np.median(tm)) / float(np.median(ta))))
        lines.append(" & ".join(cells) + r" \\")
        if n == max(nn for dd, nn in settings if dd == d) and d != settings[-1][0]:
            lines.append(r"\addlinespace")
    macros.append(
        "\\newcommand{\\VineDGPHeads}{"
        + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DGP_SHORT[g]}}}" for g in dgps)
        + "}"
    )
    for m in ("pv-tll", "pv-parametric"):
        s = [x for mm, x in speedups if mm == m]
        if s:
            macros.append(f"\\newcommand{{\\{macro_name('SpeedupMin', m)}}}{{{min(s):.0f}}}")
            macros.append(f"\\newcommand{{\\{macro_name('SpeedupMax', m)}}}{{{max(s):.0f}}}")
            macros.append(
                f"\\newcommand{{\\{macro_name('SpeedupMedian', m)}}}{{{np.median(s):.0f}}}"
            )

    # Figure: fit time against n (log-log), d = 10, per DGP.
    dgps = [g for g in DGP_LABEL if any(k[0] == g and k[1] == 10 for k in tim)]
    if dgps:
        fig, axes = plt.subplots(1, len(dgps), figsize=(6.5, 2.0), sharey=True)
        for ax, dgp in zip(np.atleast_1d(axes), dgps, strict=False):
            for m in METHODS:
                xs = sorted({k[2] for k in tim if k[0] == dgp and k[1] == 10 and k[3] == m})
                ys = [np.median(tim[(dgp, 10, n, m)]) for n in xs]
                if xs:
                    st = STYLE[m]
                    ax.plot(xs, ys, color=st["color"], marker=st["marker"], label=st["label"])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("$n$")
            ax.set_title(DGP_LABEL[dgp].replace(" (non-simplified)", ""))
        np.atleast_1d(axes)[0].set_ylabel("fit time, d = 10 (s)")
        h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(fig_dir / "vine_time.pdf", bbox_inches="tight")
        plt.close(fig)
    return "\n".join(lines)


# ---- threads, kernels, dims ---------------------------------------------------------------
def scaling_outputs(rows_t, rows_k, rows_d, fig_dir: Path, macros: list[str]) -> str:
    th = defaultdict(list)
    for r in rows_t:
        th[r["threads"]].append(r["fit_s"])
    if th:
        ts = sorted(th)
        med = [float(np.median(th[t])) for t in ts]
        fig, ax = plt.subplots(figsize=(3.1, 2.1))
        ax.plot(
            ts,
            [med[0] / m for m in med],
            color=STYLE["atomvine"]["color"],
            marker="o",
            label="measured",
        )
        ax.plot(ts, ts, color="0.5", linestyle="--", linewidth=0.8, label="linear")
        ax.set_xlabel("threads")
        ax.set_ylabel("speed-up over 1 thread")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "threads.pdf", bbox_inches="tight")
        plt.close(fig)
        macros.append(f"\\newcommand{{\\ThreadsOne}}{{{fmt_time(med[0])}}}")
        macros.append(f"\\newcommand{{\\ThreadsMax}}{{{fmt_time(med[-1])}}}")
        macros.append(f"\\newcommand{{\\ThreadsMaxN}}{{{ts[-1]}}}")
        macros.append(f"\\newcommand{{\\ThreadsSpeedup}}{{{med[0] / med[-1]:.1f}}}")
    kern = defaultdict(list)
    for r in rows_k:
        kern[r["kernels"]].append(r["fit_s"])
    if "avx2" in kern and "generic" in kern:
        a, g = float(np.median(kern["avx2"])), float(np.median(kern["generic"]))
        macros.append(f"\\newcommand{{\\KernAVX}}{{{fmt_time(a)}}}")
        macros.append(f"\\newcommand{{\\KernGeneric}}{{{fmt_time(g)}}}")
        macros.append(f"\\newcommand{{\\KernSpeedup}}{{{g / a:.2f}}}")
    lines = []
    for r in sorted(rows_d, key=lambda r: (r["d"], METHODS.index(r["method"]))):
        lines.append(
            f"{r['d']} & {STYLE[r['method']]['label']} & {fmt_time(r['fit_s'])} & "
            f"{r['truth_ll'] - r['test_ll']:.3f} \\\\"
        )
        macros.append(
            f"\\newcommand{{\\{macro_name('Dims', r['method'], r['d'])}}}{{{fmt_time(r['fit_s'])}}}"
        )
    return "\n".join(lines)


def tune_outputs(path: Path, macros: list[str]) -> str:
    """Mean KL (milli-nats) over the tuning copulas for no penalty and a few settings."""
    if not path.exists():
        return ""
    kl = defaultdict(list)
    for r in load(path):
        kl[(r["lam"], r["q"], r["n"])].append(r["kl"])
    ns = sorted({k[2] for k in kl})
    show = [(0.0, 0.0), (3.0, 1.0), (3.0, 2.0), (3.0, 3.0), (10.0, 3.0)]
    lines = []
    for lam, q in show:
        if (lam, q, ns[0]) not in kl:
            continue
        head = "none" if lam == 0 else f"$\\lambda={lam:g},\\ q={q:g}$"
        cells = [f"{np.mean(kl[(lam, q, n)]) * 1000:.1f}" for n in ns]
        if (lam, q) == (3.0, 3.0):
            head += " (default)"
        lines.append(" & ".join([head, *cells]) + r" \\")
    macros.append("\\newcommand{\\TuneNs}{" + " & ".join(fmt_n(n) for n in ns) + "}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--paper", type=Path, default=Path("paper"))
    ap.add_argument("--tune", type=Path, default=Path("benchmarks/out/tune.jsonl"))
    ap.add_argument("--no-latex", action="store_true", help="render figure text without TeX")
    a = ap.parse_args()
    use_style(latex=not a.no_latex)
    rows = load(a.results)
    by = defaultdict(list)
    for r in rows:
        by[r["suite"]].append(r)
    fig_dir = a.paper / "figures"
    gen = a.paper / "generated"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)

    machine_path = a.results.with_suffix(".machine.json")
    macros = ["% Generated by benchmarks/report.py -- do not edit."]
    if machine_path.exists():
        mach = json.loads(machine_path.read_text())
        macros.append(f"\\newcommand{{\\BenchCPU}}{{{mach['cpu']}}}")
        macros.append(f"\\newcommand{{\\BenchCores}}{{{mach['cores']}}}")
        macros.append(f"\\newcommand{{\\BenchPV}}{{{mach['pyvinecopulib']}}}")
    (gen / "pair_table.tex").write_text(pair_outputs(by["pair"], fig_dir, macros) + "\n")
    (gen / "vine_table.tex").write_text(vine_outputs(by["vine"], fig_dir, macros) + "\n")
    (gen / "dims_table.tex").write_text(
        scaling_outputs(by["threads"], by["kernels"], by["dims"], fig_dir, macros) + "\n"
    )
    (gen / "tune_table.tex").write_text(tune_outputs(a.tune, macros) + "\n")
    (gen / "results.tex").write_text("\n".join(macros) + "\n")
    counts = {k: len(v) for k, v in by.items()}
    print("rows per suite:", counts)


if __name__ == "__main__":
    main()
