"""Memory-footprint reproducer for CPU sampling plans / Rosenblatt and the torch VineSampler.

No torch install is needed: GPU/torch paths are accounted analytically from the exact table
layout, schedules and formulas in ``src/atomvine/torch/_sampling.py`` / ``_triton.py``.
CPU measurements run in isolated subprocesses (``psutil`` RSS, ``VmHWM`` reset via
``/proc/self/clear_refs``, ``malloc_trim``) so the numbers are not polluted by earlier calls.

Usage (run from the repository root, with the project's Python):

    python benchmarks/memory/sampling-gpu.py all
    python benchmarks/memory/sampling-gpu.py cpu-child --d 20 --n 1000000 --threads 16 --op inverse
    python benchmarks/memory/sampling-gpu.py export-child --d 20 --dtype float64
    python benchmarks/memory/sampling-gpu.py gpu

The model is a 1500-row, 4-dof equicorrelated-t pseudo-observation sample rank-transformed to
uniforms (the same dense structure as ``tests/test_sampling.py``; no scipy/pyvinecopulib).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import ctypes

import numpy as np

import atomvine as av

MIB = 1 << 20
TSZ = None  # filled from _core.table_layout()


def tsz() -> int:
    global TSZ
    if TSZ is None:
        L = av._core.table_layout()
        TSZ = (int(L["run"]) + 1) * 3 * int(L["stride"])
    return TSZ


def t_pseudo_obs(n: int, d: int, seed: int = 0, nu: float = 4.0) -> np.ndarray:
    """Rank-transformed multivariate-t sample: t-copula pseudo-observations (numpy only)."""
    rng = np.random.default_rng(seed)
    R = np.full((d, d), 0.5) + 0.5 * np.eye(d)
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    w = np.sqrt(nu / rng.chisquare(nu, size=(n, 1)))
    return av.to_pseudo_obs(z * w)


def fit_payload(d: int, seed: int = 0) -> str:
    v = av.Vinecop.from_data(
        t_pseudo_obs(1500, d, d), controls=av.FitControlsVinecop(num_threads=4)
    )
    return json.dumps(v.to_dict())


# ---- child-side memory helpers -------------------------------------------------------------
def rss() -> int:
    import psutil

    return psutil.Process().memory_info().rss


def hwm() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return rss()


def reset_peak() -> None:
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5\n")
    except OSError:
        pass


def trim() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def mb(x: float) -> float:
    return round(float(x) / 1e6, 1)


def plan_stats(v: av.Vinecop) -> dict:
    """Exact plan metadata and table-direction usage (matching _sampling._schedule keys)."""
    out = {}
    for which in ("forward", "inverse"):
        ops, nslots, in_z, out_slots = v._plans[which]
        dirs = set()
        edges = set()
        for row in ops:
            kind, t, e = int(row[0]), int(row[1]), int(row[2])
            direction = 1 if kind in (0, 2) else 2  # hfunc1/hinv1 -> h1, hfunc2/hinv2 -> h2
            dirs.add((t, e, direction))
            edges.add((t, e))
        # count slots that ever hold/read a normal score
        z_slots = set()
        for j in range(v.dim):
            if in_z[j]:
                z_slots.add(j)  # input values are initially in slots 0..d-1
        for row in ops:
            kind = int(row[0])
            out_slot = int(row[5])
            # in the core, h-inverses always write Z for the output slot; hfuncs write if out_z
            if kind >= 2 or int(row[6]):
                z_slots.add(out_slot)
        out[which] = {
            "ops": int(len(ops)),
            "nslots": int(nslots),
            "dirs_used": len(dirs),
            "edges_touched": len(edges),
            "in_z": int(sum(in_z)),
            "z_slots": len(z_slots),
        }
    union_dirs = set()
    for which in ("forward", "inverse"):
        ops = v._plans[which][0]
        for row in ops:
            kind, t, e = int(row[0]), int(row[1]), int(row[2])
            union_dirs.add((t, e, 1 if kind in (0, 2) else 2))
    edges = sorted({(t, e) for t, e, _ in union_dirs})
    out["keys"] = len(union_dirs)
    out["edges"] = len(edges)
    out["table_build_dirs"] = 2 * len(edges)  # run_plan -> prepare_many default dir_mask=3
    return out


def block_rows(n: int, nslots: int, num_threads: int) -> tuple[int, int, int]:
    nt = num_threads if num_threads > 0 else (os.cpu_count() or 1)
    nt = max(1, nt)
    per_thread = (n + nt - 1) // nt
    slots = max(1, nslots)
    memory_cap = max(1024, (64 * MIB) // (16 * slots))
    total_cap = max(1024, (256 * MIB) // (16 * slots * nt))
    rows = min(per_thread, memory_cap, total_cap, 131072)
    block = max(1024, (rows + 3) // 4 * 4)
    stride = min(block, max(1, n))
    nblocks = (n + block - 1) // block
    return block, stride, nblocks


def cpu_child(args) -> None:
    payload = sys.stdin.read()
    d, n, threads, op = args.d, args.n, args.threads, args.op
    v = av.Vinecop.from_dict(json.loads(payload))
    stats = plan_stats(v)
    trim()
    baseline = rss()
    reset_peak()
    # Phase 1: first transform on 2 rows triggers the table build (both directions of every
    # touched edge via run_plan -> PairCopula::prepare_many(dir_mask=3)).
    v.inverse_rosenblatt(np.full((2, d), 0.5), num_threads=threads)
    table_peak = hwm()
    table_rss = rss()
    trim()
    table_retained = rss()

    # Phase 2: measured op with tables already built.
    if op in ("inverse", "rosenblatt"):
        w = np.random.default_rng(123).random((n, d))
        trim()
        base_op = rss()
        reset_peak()
        if op == "inverse":
            res = v.inverse_rosenblatt(w, num_threads=threads)
        else:
            res = v.rosenblatt(w, num_threads=threads)
        peak_op = hwm()
        rss_op = rss()
        out_bytes = res.nbytes
        del res
        del w
    else:  # simulate
        trim()
        base_op = rss()
        reset_peak()
        res = v.simulate(n, seeds=[1], num_threads=threads)
        peak_op = hwm()
        rss_op = rss()
        out_bytes = res.nbytes
        del res
    trim()
    rss_retained = rss()

    # Worst-case plan scratch prediction (block schedule in cpp/src/sample.cpp: per-block 64 MiB
    # and total 256 MiB across active workers; scratch is call-local and released on return).
    inv_stats = stats["inverse"]
    fwd_stats = stats["forward"]
    which = "forward" if op == "rosenblatt" else "inverse"
    nslots = stats[which]["nslots"]
    block, stride, nblocks = block_rows(n, nslots, threads)
    nt = threads if threads > 0 else (os.cpu_count() or 1)
    used_workers = min(max(1, nt), nblocks)
    predicted_scratch = used_workers * 16 * nslots * stride

    rec = dict(
        mode="cpu",
        d=d,
        n=n,
        threads=threads,
        op=op,
        stats=stats,
        block_rows=block,
        stride=stride,
        nblocks=nblocks,
        used_workers=used_workers,
        baseline_mb=mb(baseline),
        table_peak_mb=mb(table_peak),
        table_delta_mb=mb(table_rss - baseline),
        table_retained_delta_mb=mb(table_retained - baseline),
        op_base_mb=mb(base_op),
        op_peak_mb=mb(peak_op),
        op_peak_delta_mb=mb(peak_op - base_op),
        op_end_delta_mb=mb(rss_op - base_op),
        out_mb=mb(out_bytes),
        retained_after_drop_mb=mb(rss_retained - base_op),
        predicted_scratch_mb=mb(predicted_scratch),
        inverse_nslots=inv_stats["nslots"],
        forward_nslots=fwd_stats["nslots"],
    )
    print("RESULT " + json.dumps(rec))


def export_child(args) -> None:
    payload = sys.stdin.read()
    d, dtype = args.d, args.dtype
    v = av.Vinecop.from_dict(json.loads(payload))
    stats = plan_stats(v)
    keys = sorted(
        {
            (int(r[1]), int(r[2]), 1 if int(r[0]) in (0, 2) else 2)
            for which in ("forward", "inverse")
            for r in v._plans[which][0]
        }
    )
    edges = sorted({(t, e) for t, e, _ in keys})
    trim()
    baseline = rss()
    reset_peak()
    t0 = time.perf_counter()
    arrs_list = v._v.export_tables(edges, 4)
    dt_export = time.perf_counter() - t0
    arrs = dict(zip(edges, arrs_list, strict=True))
    list_bytes = sum(a.nbytes for pair in arrs_list for a in pair if a is not None)
    rss_arrs = rss()
    peak_arrs = hwm()
    dt = np.float32 if dtype == "float32" else np.float64
    buf = np.empty((len(keys), tsz()), dtype=dt)
    buf_total_bytes = buf.nbytes
    t0 = time.perf_counter()
    for i, (t, e, direction) in enumerate(keys):
        h1, h2 = arrs[(t, e)]
        buf[i] = h1 if direction == 1 else h2
    dt_fill = time.perf_counter() - t0
    rss_buf = rss()
    peak_buf = hwm()
    del arrs_list, arrs
    trim()
    rss_del_arrs = rss()
    del buf
    trim()
    rss_del_buf = rss()
    del v
    trim()
    rss_del_v = rss()
    table_bytes_dev = len(keys) * tsz() * np.dtype(dt).itemsize
    guide_bytes_dev = len(keys) * 0
    L = av._core.table_layout()
    guide_bytes_dev = len(keys) * (int(L["guide"]) + 1) * (int(L["cond"]) + 1) * 4
    rec = dict(
        mode="export",
        d=d,
        dtype=dtype,
        keys=len(keys),
        edges=len(edges),
        export_table_build_dirs=2 * len(edges),
        stats=stats,
        baseline_mb=mb(baseline),
        export_arrays_mb=mb(list_bytes),
        export_seconds=round(dt_export, 3),
        fill_seconds=round(dt_fill, 3),
        peak_arrs_mb=mb(peak_arrs),
        arrs_delta_mb=mb(rss_arrs - baseline),
        buf_mb=mb(buf_total_bytes),
        buf_total_mb=mb(buf_total_bytes),
        peak_buf_mb=mb(peak_buf),
        buf_delta_mb=mb(rss_buf - baseline),
        after_del_arrs_delta_mb=mb(rss_del_arrs - baseline),
        after_del_buf_delta_mb=mb(rss_del_buf - baseline),
        after_del_v_delta_mb=mb(rss_del_v - baseline),
        device_table_mb=mb(table_bytes_dev),
        device_guide_mb=mb(guide_bytes_dev),
    )
    print("RESULT " + json.dumps(rec))



def bicop_child(args) -> None:
    payload = sys.stdin.read()
    d, n, threads, op = args.d, args.n, args.threads, args.op
    v = av.Vinecop.from_dict(json.loads(payload))
    pc = v.get_pair_copula(0, 0)
    swapped = type(pc).__name__ == "_Swapped"
    trim()
    baseline = rss()
    reset_peak()
    tiny = np.full((2, 2), 0.5)
    # tiny call builds the h-tables (both directions via core's table install)
    (pc.hinv1(tiny, num_threads=threads) if op in ("hinv1", "simulate") else pc.hfunc1(tiny, num_threads=threads))
    table_peak = hwm()
    table_rss = rss()
    trim()
    table_retained = rss()
    if op in ("hinv1", "hfunc1"):
        w = np.random.default_rng(7).random((n, 2))
        trim()
        base_op = rss()
        reset_peak()
        res = pc.hinv1(w, num_threads=threads) if op == "hinv1" else pc.hfunc1(w, num_threads=threads)
        peak_op = hwm()
        out_bytes = res.nbytes
        del res, w
    else:
        trim()
        base_op = rss()
        reset_peak()
        res = pc.simulate(n, seeds=[7], num_threads=threads)
        peak_op = hwm()
        out_bytes = res.nbytes
        del res
    trim()
    rss_retained = rss()
    rec = dict(
        mode="bicop",
        d=d,
        n=n,
        threads=threads,
        op=op,
        swapped=swapped,
        baseline_mb=mb(baseline),
        table_peak_mb=mb(table_peak),
        table_delta_mb=mb(table_rss - baseline),
        op_base_mb=mb(base_op),
        op_peak_mb=mb(peak_op),
        op_peak_delta_mb=mb(peak_op - base_op),
        out_mb=mb(out_bytes),
        retained_after_drop_mb=mb(rss_retained - base_op),
    )
    print("RESULT " + json.dumps(rec))

# ---- GPU/torch analytic accounting (no torch needed) ---------------------------------------
def load_sampling_module():
    """Import atomvine/torch/_sampling.py with a tiny torch stub to get _schedule/constants."""
    import importlib.util
    import types

    fake = types.ModuleType("torch")
    fake.float64 = object()
    fake.float32 = object()
    fake.Tensor = object
    sys.modules.setdefault("torch", fake)
    pkg = types.ModuleType("atomvine.torch")
    pkg.__path__ = [os.path.join(os.path.dirname(av.__file__), "torch")]
    sys.modules.setdefault("atomvine.torch", pkg)
    path = os.path.join(os.path.dirname(av.__file__), "torch", "_sampling.py")
    spec = importlib.util.spec_from_file_location("atomvine.torch._sampling", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["atomvine.torch._sampling"] = mod
    spec.loader.exec_module(mod)
    return mod


def gpu_accounting(ds=(2, 5, 10, 20), batches=((10, 16, 100_000), (10, 16, 1_000_000), (20, 16, 1_000_000))) -> None:
    from atomvine._vinecop import _Sampler

    S = load_sampling_module()
    NA = S.NA
    TSZ_ = S.TSZ
    GUIDE_SIZE = S.GUIDE_SIZE
    records = []
    for d in ds:
        v = av.Vinecop.from_dict(json.loads(fit_payload(d)))
        sampler = _Sampler(v)
        progs = {}
        for which, inverse in (("inverse", True), ("forward", False)):
            steps, out = sampler.program(inverse)
            progs[which] = S._schedule(d, steps, out)
        keys: dict = {}
        for sched in progs.values():
            for k in sched.table_keys:
                keys.setdefault(k, len(keys))
        edges = sorted({(t, e) for t, e, _ in keys})
        E = len(keys)
        nslots_inv = progs["inverse"].nslots
        nslots_fwd = progs["forward"].nslots
        t64 = E * TSZ_ * 8
        t32 = E * TSZ_ * 4
        g = E * GUIDE_SIZE * 4
        steps_total = sum(len(ev) + len(iv) for ev, iv in progs["inverse"].levels)
        levels_inv = sum(1 for ev, iv in progs["inverse"].levels if len(ev) or len(iv))
        levels_fwd = sum(1 for ev, iv in progs["forward"].levels if len(ev) or len(iv))
        # schedule/constant device bytes: all level op arrays (input and inverse schedules)
        ops_bytes = 0
        for sched in progs.values():
            for ev, iv in sched.levels:
                ops_bytes += ev.size * 8 + iv.size * 8
        rec = dict(
            mode="gpu",
            d=d,
            keys=E,
            edges=len(edges),
            nonindep_edges=sum(
                1 for tr in v._v.trees for e in tr if not e.pair_copula.is_independence
            ),
            table_build_dirs=2 * len(edges),
            fwd_ops=sum(len(e) + len(i) for e, i in progs["forward"].levels),
            inv_ops=sum(len(e) + len(i) for e, i in progs["inverse"].levels),
            fwd_levels=levels_fwd,
            inv_levels=levels_inv,
            inv_nslots=nslots_inv,
            fwd_nslots=nslots_fwd,
            table_mb_fp64=mb(t64),
            table_mb_fp32=mb(t32),
            guide_mb=mb(g),
            levels_dev_kb=round(ops_bytes / 1024, 1),
            export_cpp_tables_mb=mb(2 * len(edges) * TSZ_ * 8),
            export_arrays_mb=mb(2 * len(edges) * TSZ_ * 8),
            # guide build transient per chunk=32 (GPU tensors): H + ~8 [c,NA,GK+1] arrays
            guide_chunk_peak_mb=mb(
                32 * NA * (S.NT + 1) * 8 + 8 * 32 * NA * (S.GK + 1) * 8
            ),
            # torch fallback transient for K*m rows (=N): one [N,8] double tensor per temp;
            # _stencil holds ~6 such tensors simultaneously, _Comb holds ~3.
            torch_fallback_temp_per_row_bytes=6 * 8 * 8 + 3 * 8 * 8,
        )
        records.append(rec)
        for Bd, K, n in batches:
            if Bd != d:
                continue
            for dtype, item, tbytes in (("fp64", 8, t64), ("fp32", 4, t32)):
                N = K * n
                uz = 2 * nslots_inv * N * item
                io3 = 3 * K * n * d * item  # x + intermediate gather + contiguous out
                val_bool = 4 * K * n * d  # current _as_input bool temporaries
                table = K * tbytes
                guides = K * g
                # current default chunk_rows=1<<20 per model: n<=chunk_rows -> one chunk N=K*n
                peak = table + guides + uz + io3 + val_bool
                # proposed: cap total chunk rows at 1<<20 (so m = chunk//K) and skip res temp
                m = max(1, min(n, (1 << 20) // K))
                Nc = K * m
                uz_c = 2 * nslots_inv * Nc * item
                # tiled simulate/no w full: output K*n*d + chunk input 2*K*m*d + chunk U/Z
                peak_prop = table + guides + uz_c + 2 * K * n * d * item + 2 * K * m * d * item
                records.append(
                    dict(
                        mode="batch",
                        d=Bd,
                        K=K,
                        n=n,
                        dtype=dtype,
                        table_mb=mb(table),
                        guide_mb=mb(guides),
                        uz_current_mb=mb(uz),
                        peak_current_mb=mb(peak),
                        peak_chunk_total_rows_1m_mb=mb(peak_prop),
                        full_w_simulate_mb=mb(K * n * d * item),
                    )
                )
        # single-model runtime peak at n=1e6 for fp64/fp32
        for dtype, item, tbytes in (("fp64", 8, t64), ("fp32", 4, t32)):
            n = 1_000_000
            N = n
            uz = 2 * nslots_inv * N * item
            io3 = 3 * n * d * item
            val_bool = 4 * n * d
            peak = tbytes + g + uz + io3 + val_bool
            records.append(
                dict(
                    mode="single",
                    d=d,
                    n=n,
                    dtype=dtype,
                    table_mb=mb(tbytes),
                    guide_mb=mb(g),
                    uz_mb=mb(uz),
                    io_res_out_mb=mb(io3),
                    validation_bool_mb=mb(val_bool),
                    peak_current_est_mb=mb(peak),
                )
            )
    for r in records:
        print("GPU " + json.dumps(r))


# ---- parent orchestration -------------------------------------------------------------------
def child(mode: str, payload: str, extra: list[str], timeout: int = 300) -> dict:
    cmd = [sys.executable, __file__, mode, *extra]
    res = subprocess.run(cmd, input=payload, text=True, capture_output=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd} failed:\n{res.stderr}")
    for line in res.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"no result from {cmd}: {res.stdout}\n{res.stderr}")


def fmt(x, nd=1):
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def run_all() -> None:
    dims = [2, 5, 10, 20]
    payloads = {d: fit_payload(d) for d in dims}
    print("models fitted; stats (json):")
    for d in dims:
        v = av.Vinecop.from_dict(json.loads(payloads[d]))
        st = plan_stats(v)
        print(
            json.dumps(
                {"d": d, "nonindep_edges": sum(1 for tr in v._v.trees for e in tr if not e.pair_copula.is_independence), **st}
            )
        )
        del v

    rows = []
    # inverse grid: d x n x threads (1, 4, 16)
    for d in dims:
        for n in (10_000, 100_000, 1_000_000):
            for th in (1, 4, 16):
                r = child(
                    "cpu-child",
                    payloads[d],
                    ["--d", str(d), "--n", str(n), "--threads", str(th), "--op", "inverse"],
                )
                rows.append(r)
                print(
                    f"CPU inverse d={d} n={n} T={th}: table={r['table_delta_mb']:.1f}MB "
                    f"peak={r['op_peak_delta_mb']:.1f}MB retained={r['retained_after_drop_mb']:.1f}MB "
                    f"out={r['out_mb']:.1f}MB",
                    flush=True,
                )
    # rosenblatt / simulate selected grid
    for op in ("rosenblatt", "simulate"):
        for d in dims:
            for n in (100_000, 1_000_000):
                for th in (1, 16):
                    r = child(
                        "cpu-child",
                        payloads[d],
                        ["--d", str(d), "--n", str(n), "--threads", str(th), "--op", op],
                    )
                    rows.append(r)
                    print(
                        f"CPU {op} d={d} n={n} T={th}: peak_delta={r['op_peak_delta_mb']:.1f}MB "
                        f"retained={r['retained_after_drop_mb']:.1f}MB out={r['out_mb']:.1f}MB",
                        flush=True,
                    )
    # export host memory for d=2,5,10,20 fp64 and d=10,20 fp32
    for d, dtype in [(2, "float64"), (5, "float64"), (10, "float64"), (20, "float64"),
                     (10, "float32"), (20, "float32")]:
        r = child(
            "export-child",
            payloads[d],
            ["--d", str(d), "--dtype", dtype],
        )
        rows.append(r)
        print(
            f"EXPORT d={d} {dtype}: arrays={r['export_arrays_mb']:.1f}MB buf={r['buf_total_mb']:.1f}MB "
            f"peak_abs={r['peak_buf_mb']:.1f}MB peak_delta={r['buf_delta_mb']:.1f}MB "
            f"after_del_v={r['after_del_v_delta_mb']:.1f}MB device_table={r['device_table_mb']:.1f}MB",
            flush=True,
        )
    print("\nALL_CPU_JSON_BEGIN")
    for r in rows:
        print(json.dumps(r))
    print("ALL_CPU_JSON_END")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpu-child")
    c.add_argument("--d", type=int, required=True)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--threads", type=int, required=True)
    c.add_argument("--op", choices=["inverse", "rosenblatt", "simulate"], default="inverse")
    b = sub.add_parser("bicop-child")
    b.add_argument("--d", type=int, required=True)
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--threads", type=int, required=True)
    b.add_argument("--op", choices=["hinv1", "hfunc1", "simulate"], default="hinv1")
    e = sub.add_parser("export-child")
    e.add_argument("--d", type=int, required=True)
    e.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    sub.add_parser("gpu")
    sub.add_parser("all")
    args = ap.parse_args()
    if args.cmd == "cpu-child":
        cpu_child(args)
    elif args.cmd == "bicop-child":
        bicop_child(args)
    elif args.cmd == "export-child":
        export_child(args)
    elif args.cmd == "gpu":
        gpu_accounting()
    elif args.cmd == "all":
        run_all()


if __name__ == "__main__":
    main()
