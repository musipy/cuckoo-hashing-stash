"""
make_figures_L.py -- progress-report experiments and figures, in class notation
(m = total cells in the single table A, displacement cap L).

Usage (from code/):   python make_figures_L.py               # full run
                      python make_figures_L.py --quick       # small smoke test
                      python make_figures_L.py --plots-only  # redraw figures from existing CSVs

Writes ../results/*.csv and ../figures/*.{pdf,png}.

Experiment A (main sweep): m in {2^10..2^14}, load alpha = n/(2m) in
  {0.30, 0.35, 0.40, 0.425, 0.45, 0.475, 0.49}, MaxLoop = 500.
  Each trial builds a table with an unbounded stash and records the final
  stash size S.  Because keys are only inserted, S equals the maximum stash
  occupancy, and a table with stash capacity s would have needed a rehash
  iff S > s.  So one run gives the failure rate for every s at once.
  We also record the cuckoo-graph excess E (stash size needed if one always
  stashes a cycle edge, as in the KMW analysis) and kicks per insertion.
Experiment B (kick-limit sensitivity): m = 2^14, alpha in {0.45, 0.475, 0.49},
  MaxLoop in {25, 50, 100, 200, 500, 1000}.
"""
import argparse
import csv
import os
import time

import numpy as np

# NOTE (Nov 2026 refactor): this script produced the progress-report CSVs, which
# use the OLD units (m = cells PER TABLE, alpha = n/(2m)).  It now imports the
# frozen pre-refactor kernel so it still reproduces those files exactly.  The
# single-table code (m = total cells) lives in cuckoo_stash.py; new
# experiments are in run_final.py.
from old_two_table import run_trials, kutzelnigg_c, clopper_pearson

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
SMAX = 3                                   # stash sizes 0..SMAX reported
MS = [2**k for k in range(10, 15)]
ALPHAS = [0.30, 0.35, 0.40, 0.425, 0.45, 0.475, 0.49]
MAXLOOP = 500   # see Experiment B: 100 is too small near alpha=0.5 for m=2^14
BASE_SEED = 20261017


def sweep(budget):
    rows, hist = [], []
    for mi, m in enumerate(MS):
        T = budget // m                     # same total work per m
        for ai, a in enumerate(ALPHAS):
            n = int(round(2 * a * m))
            seed = BASE_SEED + 1000 * mi + ai
            t0 = time.time()
            S, K, E, W = run_trials(seed, T, n, m, MAXLOOP)
            eps = 1 - n / m
            row = dict(m=m, alpha=a, n=n, eps=round(eps, 6), max_loop=MAXLOOP,
                       trials=T, kicks_per_insert=K.sum() / (T * n),
                       max_walk=int(W.max()),
                       kutz_pred_s0=kutzelnigg_c(eps) / m)
            for s in range(SMAX + 1):
                k = int((S > s).sum()); lo, hi = clopper_pearson(k, T)
                row[f"fail_s{s}"] = k; row[f"p_s{s}"] = k / T
                row[f"lo_s{s}"] = lo; row[f"hi_s{s}"] = hi
                row[f"excess_fail_s{s}"] = int((E > s).sum())
            row["online_gt_excess"] = int((S > E).sum())
            row["online_lt_excess"] = int((S < E).sum())
            rows.append(row)
            for v in range(int(max(S.max(), E.max())) + 1):
                hist.append(dict(m=m, alpha=a, trials=T, value=v,
                                 count_stash=int((S == v).sum()),
                                 count_excess=int((E == v).sum())))
            print(f"m={m:6d} a={a:.3f} T={T:8d} "
                  + " ".join(f"s{s}:{row[f'fail_s{s}']}" for s in range(SMAX + 1))
                  + f"  kicks/ins={row['kicks_per_insert']:.4f} ({time.time()-t0:.1f}s)",
                  flush=True)
    return rows, hist


def maxloop_sweep(T):
    rows = []
    m = 2**14
    for a in [0.45, 0.475, 0.49]:
        n = int(round(2 * a * m))
        for L in [25, 50, 100, 200, 500, 1000]:
            S, K, E, W = run_trials(BASE_SEED + 77, T, n, m, L)  # same seeds => same graphs
            rows.append(dict(m=m, alpha=a, n=n, max_loop=L, trials=T,
                             p_stash_gt0=(S > 0).mean(), p_excess_gt0=(E > 0).mean(),
                             mean_S=S.mean(), mean_E=E.mean(),
                             kicks_per_insert=K.sum() / (T * n)))
            print(f"maxloop a={a} L={L}: P(S>0)={rows[-1]['p_stash_gt0']:.4f} "
                  f"P(E>0)={rows[-1]['p_excess_gt0']:.4f}", flush=True)
    return rows


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def read_csv(name):
    def conv(v):
        try:
            return int(v)
        except ValueError:
            return float(v)
    with open(os.path.join(RES, name), encoding="utf-8", newline="") as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def fit_slopes(rows, min_count=5):
    """Log-log least-squares slope of P(S>s) vs m for each (alpha, s), using
    only points with at least `min_count` failures; also the local slope
    between the two largest m that both have >= min_count failures.
    Done for the online stash S and for the graph excess E."""
    out = []
    for key, name in (("fail_s", "stash"), ("excess_fail_s", "excess")):
        for a in ALPHAS:
            for s in range(SMAX + 1):
                pts = sorted((r["m"], r[f"{key}{s}"] / r["trials"]) for r in rows
                             if r["alpha"] == a and r[f"{key}{s}"] >= min_count)
                if len(pts) >= 3:
                    x = np.log2([p[0] for p in pts]); y = np.log2([p[1] for p in pts])
                    out.append(dict(quantity=name, alpha=a, s=s, points=len(pts),
                                    m_min=pts[0][0], m_max=pts[-1][0],
                                    slope_fit=round(float(np.polyfit(x, y, 1)[0]), 3),
                                    slope_last_two=round(float(y[-1] - y[-2]), 3),
                                    predicted=-(s + 1)))
    return out


def plots(rows, hist, mrows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    cols = ["C0", "C1", "C2", "C3"]

    # Fig 1: failure probability vs load, for m = 2^10 and 2^14
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, m in zip(axes, [2**10, 2**14]):
        R = [r for r in rows if r["m"] == m]
        al = np.array([r["alpha"] for r in R])
        for s in range(SMAX + 1):
            p = np.array([r[f"p_s{s}"] for r in R]); k = np.array([r[f"fail_s{s}"] for r in R])
            lo = np.array([r[f"lo_s{s}"] for r in R]); hi = np.array([r[f"hi_s{s}"] for r in R])
            nz = k > 0
            ax.errorbar(al[nz], p[nz], yerr=[p[nz] - lo[nz], hi[nz] - p[nz]], fmt="o-",
                        color=cols[s], ms=3, lw=1, capsize=2, label=f"$s={s}$")
            ax.plot(al[~nz], hi[~nz], "v", color=cols[s], ms=4, mfc="none")
        eps = 1 - 2 * al
        ax.plot(al, kutzelnigg_c(eps) / m, "k--", lw=0.8, label="Kutzelnigg")
        ax.set_yscale("log"); ax.set_xlabel("load $\\alpha=n/m$")
        ax.set_title(f"$m=2^{{{int(np.log2(m))+1}}}$, $T={R[0]['trials']:,}$ trials")
        ax.grid(alpha=0.3, which="both", lw=0.3)
    axes[0].set_ylabel("$\\Pr[S>s]$ (rehash needed)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fail_vs_load.{ext}"))
    plt.close(fig)

    # Fig 2: scaling with m at fixed load
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, a in zip(axes, [0.40, 0.45]):
        R = sorted([r for r in rows if r["alpha"] == a], key=lambda r: r["m"])
        mm = np.array([r["m"] for r in R])
        for s in range(SMAX + 1):
            p = np.array([r[f"p_s{s}"] for r in R]); k = np.array([r[f"fail_s{s}"] for r in R])
            lo = np.array([r[f"lo_s{s}"] for r in R]); hi = np.array([r[f"hi_s{s}"] for r in R])
            nz = k > 0
            ax.errorbar(2*mm[nz], p[nz], yerr=[p[nz] - lo[nz], hi[nz] - p[nz]], fmt="o-",
                        color=cols[s], ms=3, lw=1, capsize=2, label=f"$s={s}$")
            ax.plot(2*mm[~nz], hi[~nz], "v", color=cols[s], ms=4, mfc="none")
            if s == 0:     # Kutzelnigg's asymptotic c(eps)/m
                ax.plot(2*mm, kutzelnigg_c(1 - 2 * a) / mm, "k--", lw=0.8,
                        label="Kutzelnigg")
            elif nz.any():  # reference slope -(s+1) through first nonzero point
                i0 = np.argmax(nz)
                ax.plot(2*mm, p[i0] * (mm / mm[i0]) ** (-(s + 1)), ":", color=cols[s], lw=0.8)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("table size $m$ (total cells)")
        ax.set_title(f"$\\alpha={a}$ (dotted: slope $-(s+1)$ for $s\\geq 1$)", fontsize=8.5)
        ax.grid(alpha=0.3, which="both", lw=0.3)
    axes[0].set_ylabel("$\\Pr[S>s]$"); axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fail_vs_m.{ext}"))
    plt.close(fig)

    # Fig 3: kicks per insertion and the cap L effect
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    for i, m in enumerate(MS):
        R = [r for r in rows if r["m"] == m]
        ax.plot([r["alpha"] for r in R], [r["kicks_per_insert"] for r in R], "o-",
                ms=3, lw=1, label=f"$m=2^{{{int(np.log2(m))+1}}}$")
    ax.set_xlabel("load $\\alpha$"); ax.set_ylabel("mean kicks per insertion")
    ax.legend(fontsize=7); ax.grid(alpha=0.3, lw=0.3)
    ax = axes[1]
    for i, a in enumerate([0.45, 0.475, 0.49]):
        R = [r for r in mrows if r["alpha"] == a]
        L = [r["max_loop"] for r in R]
        ax.plot(L, [r["p_stash_gt0"] for r in R], "o-", color=cols[i], ms=3, lw=1,
                label=f"$\\alpha={a}$: $\\Pr[S>0]$")
        ax.axhline(R[0]["p_excess_gt0"], color=cols[i], ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("displacement cap $L$"); ax.set_ylabel("$\\Pr[S>0]$, $m=2^{15}$")
    ax.set_title("dashed: $\\Pr[E>0]$ (graph needs a stash)", fontsize=8)
    ax.legend(fontsize=6.5); ax.grid(alpha=0.3, which="both", lw=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"kicks_maxloop.{ext}"))
    plt.close(fig)


def summary_figure(rows, mrows):
    """Compact 3-panel figure used in the progress report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5})
    cols = ["C0", "C1", "C2", "C3"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.05))

    def series(ax, R, xkey):
        x = np.array([r[xkey] for r in R])
        for s in range(SMAX + 1):
            p = np.array([r[f"p_s{s}"] for r in R]); k = np.array([r[f"fail_s{s}"] for r in R])
            lo = np.array([r[f"lo_s{s}"] for r in R]); hi = np.array([r[f"hi_s{s}"] for r in R])
            nz = k > 0
            ax.errorbar(x[nz], p[nz], yerr=[p[nz] - lo[nz], hi[nz] - p[nz]], fmt="o-",
                        color=cols[s], ms=2.5, lw=0.9, capsize=1.5, label=f"$s={s}$")
            ax.plot(x[~nz], hi[~nz], "v", color=cols[s], ms=3.5, mfc="none")
        return x

    m = 2**10
    R = [r for r in rows if r["m"] == m]
    al = series(axes[0], R, "alpha")
    axes[0].plot(al, kutzelnigg_c(1 - 2 * al) / m, "k--", lw=0.7, label="Kutzelnigg")
    axes[0].set_xlabel("load $\\alpha=n/m$"); axes[0].set_ylabel("$\\Pr[S>s]$")
    axes[0].set_title("(a) $m=2^{11}$, $T\\approx 2.1\\times10^6$", fontsize=7.5)
    axes[0].legend(fontsize=5.5, loc="upper left", ncol=2, handlelength=1.5, columnspacing=0.8)

    a = 0.45
    R = sorted([r for r in rows if r["alpha"] == a], key=lambda r: r["m"])
    mm = series(axes[1], [dict(r, m2=2*r["m"]) for r in R], "m2") // 2
    axes[1].plot(2*mm, kutzelnigg_c(1 - 2 * a) / mm, "k--", lw=0.7)
    for s in range(1, SMAX + 1):
        p0 = R[0][f"p_s{s}"]
        axes[1].plot(2*mm, p0 * (mm / mm[0]) ** (-(s + 1)), ":", color=cols[s], lw=0.7)
    axes[1].set_xscale("log", base=2); axes[1].set_xlabel("$m$ (total cells)")
    axes[1].set_title("(b) $\\alpha=0.45$; dotted: slope $-(s+1)$", fontsize=7.5)

    for i, a in enumerate([0.45, 0.475, 0.49]):
        R = [r for r in mrows if r["alpha"] == a]
        axes[2].plot([r["max_loop"] for r in R], [r["p_stash_gt0"] for r in R], "o-",
                     color=cols[i], ms=2.5, lw=0.9, label=f"$\\alpha={a}$")
        axes[2].axhline(R[0]["p_excess_gt0"], color=cols[i], ls="--", lw=0.7)
    axes[2].set_xscale("log"); axes[2].set_xlabel("displacement cap $L$")
    axes[2].set_ylabel("$\\Pr[S>0]$")
    axes[2].set_title("(c) $m=2^{15}$; dashed: $\\Pr[E>0]$", fontsize=7.5)
    axes[2].legend(fontsize=6)
    for ax in axes:
        ax.set_yscale("log"); ax.grid(alpha=0.3, which="both", lw=0.3)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"summary_3panel.{ext}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plots-only", action="store_true",
                    help="redraw figures from existing CSVs")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    if args.plots_only:
        plots(read_csv("sweep.csv"), read_csv("stash_hist.csv"), read_csv("maxloop.csv"))
        summary_figure(read_csv("sweep.csv"), read_csv("maxloop.csv"))
        return
    budget = 2**22 if args.quick else 2**31   # trials(m) = budget / m
    run_trials(1, 64, 100, 128, 100)          # JIT warm-up
    t0 = time.time()
    rows, hist = sweep(budget)
    mrows = maxloop_sweep(2000 if args.quick else 40000)
    slopes = fit_slopes(rows)
    write_csv(os.path.join(RES, "sweep.csv"), rows)
    write_csv(os.path.join(RES, "stash_hist.csv"), hist)
    write_csv(os.path.join(RES, "maxloop.csv"), mrows)
    if slopes:
        write_csv(os.path.join(RES, "slopes.csv"), slopes)
    plots(rows, hist, mrows)
    summary_figure(rows, mrows)
    print(f"done in {time.time()-t0:.0f}s")
    for s in slopes:
        print(s)


if __name__ == "__main__":
    main()
