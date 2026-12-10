"""
analyze_final.py -- fits, tables and figures for results/final/ (run from code/).

  python analyze_final.py            # reads ../results/final/*.csv
                                     # writes ../results/final/{largem_slopes,
                                     #   largem_local_slopes, largem_tail_model}.csv,
                                     #   tables.md and ../figures/final/*.{pdf,png}
  python analyze_final.py --quick    # same, but reads the smoke-test files
                                     #   ../results/final/*_quick.csv and writes
                                     #   ../results/final/quick/ and ../figures/final/quick/
                                     #   (the real results and figures are not touched)

Slope fits.  For each (alpha, s) we fit a Poisson regression
    k_i ~ Poisson(T_i * exp(a + b * ln m_i))
to the failure counts k_i = #{trials with S > s} over m_i (zero counts are
used as data, not dropped).  b is the log-log slope of Pr[S > s] vs m; theory
for very large m predicts b = -(s+1).  95% CIs: (1) profile likelihood
(likelihood-ratio, chi^2_1), (2) parametric bootstrap (2000 resamples from the
fitted model, percentile interval).  Fits are reported for all m and for
m >= 2^14 / 2^16.  Local slopes between neighbouring m use
SE = sqrt(1/k1 + 1/k2)/ln 2 per doubling.
"""
import csv
import math
import os

import numpy as np
from scipy.stats import chi2, poisson
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "..", "results", "final")    # where the experiment CSVs are
RES = IN                                             # where analysis CSVs / tables.md go
FIG = os.path.join(HERE, "..", "figures", "final")
TAG = ""                                             # "_quick" in quick mode


def use_quick():
    """Quick mode: read *_quick.csv inputs, write to results/final/quick and
    figures/final/quick."""
    global RES, FIG, TAG
    TAG = "_quick"
    RES = os.path.join(IN, "quick")
    FIG = os.path.join(FIG, "quick")
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)


def in_name(name):
    """Map a canonical input file name to the *_quick version in quick mode."""
    if not TAG:
        return name
    stem, ext = os.path.splitext(name)
    return stem + TAG + ext
SMAX = 3
RNG = np.random.default_rng(20261117)


def rd(name):
    p = os.path.join(IN, in_name(name))
    if not os.path.exists(p):
        return []
    out = []
    for r in csv.DictReader(open(p, encoding="utf-8", newline="")):
        d = {}
        for k, v in r.items():
            try:
                d[k] = int(v)
            except ValueError:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
        out.append(d)
    return out


def wr(name, rows):
    if not rows:
        return
    with open(os.path.join(RES, name), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------ Poisson GLM
def glm_fit(x, k, T, b_fixed=None):
    """Max-likelihood (a, b) for k ~ Poisson(T exp(a + b x)); if b_fixed is
    given only a is fitted. Returns (a, b, loglik)."""
    x = np.asarray(x, float); k = np.asarray(k, float); T = np.asarray(T, float)
    if b_fixed is not None:
        b = b_fixed
        a = math.log(max(k.sum(), 1e-300) / (T * np.exp(b * x)).sum())
        mu = T * np.exp(a + b * x)
        return a, b, float((k * np.log(mu) - mu).sum())
    a, b = math.log(max(k.sum(), 0.5) / T.sum()), 0.0
    for _ in range(100):
        mu = T * np.exp(a + b * x)
        g = np.array([(k - mu).sum(), ((k - mu) * x).sum()])
        H = np.array([[mu.sum(), (mu * x).sum()], [(mu * x).sum(), (mu * x * x).sum()]])
        step = np.linalg.solve(H, g)
        a += step[0]; b += step[1]
        if np.abs(step).max() < 1e-10:
            break
    mu = T * np.exp(a + b * x)
    return a, b, float((k * np.log(mu) - mu).sum())


def profile_ci(x, k, T, b_hat, ll_hat, level=0.95):
    crit = chi2.ppf(level, 1) / 2
    f = lambda b: ll_hat - glm_fit(x, k, T, b)[2] - crit
    lo = hi = float("nan")
    try:
        lo = brentq(f, b_hat - 20, b_hat)
    except ValueError:
        pass
    try:
        hi = brentq(f, b_hat, b_hat + 20)
    except ValueError:
        pass
    return lo, hi


def boot_ci(x, k, T, a, b, B=2000):
    mu = np.asarray(T, float) * np.exp(a + b * np.asarray(x, float))
    bs = []
    for _ in range(B):
        kk = RNG.poisson(mu)
        if (kk > 0).sum() < 2:
            continue
        bs.append(glm_fit(x, kk, T)[1])
    bs = np.array(bs)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(bs)


def fit_slopes(P):
    out, local = [], []
    for al in sorted({r["alpha"] for r in P}):
        R = sorted([r for r in P if r["alpha"] == al], key=lambda r: r["m"])
        for q, key in (("S", "fail_s"), ("E", "excess_fail_s")):
            for s in range(SMAX + 1):
                for mmin in (2**11, 2**14, 2**16):
                    RR = [r for r in R if r["m"] >= mmin]
                    m = np.array([r["m"] for r in RR], float)
                    k = np.array([r[f"{key}{s}"] for r in RR], float)
                    T = np.array([r["trials"] for r in RR], float)
                    if (k > 0).sum() < 3:
                        continue
                    x = np.log(m)
                    a, b, ll = glm_fit(x, k, T)
                    lo, hi = profile_ci(x, k, T, b, ll)
                    blo, bhi, nb = boot_ci(x, k, T, a, b) if q == "S" else (float("nan"),) * 3
                    # goodness of fit (Poisson deviance)
                    mu = T * np.exp(a + b * x)
                    dev = 2 * float(np.sum(np.where(k > 0, k * np.log(np.maximum(k, 1) / mu), 0) - (k - mu)))
                    out.append(dict(quantity=q, alpha=al, s=s, m_min=int(m.min()),
                                    m_max=int(m.max()), points=len(m),
                                    points_nonzero=int((k > 0).sum()),
                                    total_failures=int(k.sum()),
                                    slope=round(b, 3), ci_profile_lo=round(lo, 3),
                                    ci_profile_hi=round(hi, 3),
                                    ci_boot_lo=round(blo, 3), ci_boot_hi=round(bhi, 3),
                                    deviance=round(dev, 2), dof=len(m) - 2,
                                    predicted=-(s + 1)))
            if q == "S":
                for s in range(SMAX + 1):
                    for r1, r2 in zip(R[:-1], R[1:]):
                        k1, k2 = r1[f"fail_s{s}"], r2[f"fail_s{s}"]
                        if k1 >= 5 and k2 >= 5:
                            sl = math.log2((k2 / r2["trials"]) / (k1 / r1["trials"])) / math.log2(r2["m"] / r1["m"])
                            se = math.sqrt(1 / k1 + 1 / k2) / math.log(2)
                            local.append(dict(alpha=al, s=s, m1=r1["m"], m2=r2["m"],
                                              k1=k1, k2=k2, local_slope=round(sl, 3),
                                              ci_lo=round(sl - 1.96 * se, 3),
                                              ci_hi=round(sl + 1.96 * se, 3),
                                              predicted=-(s + 1)))
    return out, local


def tail_model(P):
    """Independent-components Poisson model: if bad components (keys > cells)
    were independent and each had excess exactly 1, the number of them would
    be ~ Poisson(lam), lam = mean number of bad components, and
    Pr[S >= s+1] ~ Pr[Poisson(lam) >= s+1]  (a model-based estimate; it ignores
    single components with excess >= 2)."""
    out = []
    for r in sorted(P, key=lambda r: (r["alpha"], r["m"])):
        lam = r["mean_bad_components"]
        row = dict(alpha=r["alpha"], m=r["m"], trials=r["trials"], lam=lam)
        for s in range(SMAX + 1):
            row[f"direct_p_s{s}"] = r[f"p_s{s}"]
            row[f"direct_k_s{s}"] = r[f"fail_s{s}"]
            row[f"model_p_s{s}"] = float(poisson.sf(s, lam))
        out.append(row)
    return out


# ------------------------------------------------------------ plotting
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    return plt


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")


def plot_largem(P, slopes):
    from cuckoo_stash import kutzelnigg_c
    plt = setup()
    alphas = sorted({r["alpha"] for r in P})
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.5 * len(alphas), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, al in zip(axes, alphas):
        R = sorted([r for r in P if r["alpha"] == al], key=lambda r: r["m"])
        m = np.array([r["m"] for r in R], float)
        for s in range(SMAX + 1):
            k = np.array([r[f"fail_s{s}"] for r in R]); p = np.array([r[f"p_s{s}"] for r in R])
            lo = np.array([r[f"lo_s{s}"] for r in R]); hi = np.array([r[f"hi_s{s}"] for r in R])
            nz = k > 0
            ax.errorbar(m[nz], p[nz], yerr=[p[nz] - lo[nz], hi[nz] - p[nz]], fmt="o-",
                        ms=3, lw=1, capsize=2, color=f"C{s}", label=f"$s={s}$")
            ax.plot(m[~nz], hi[~nz], "v", mfc="none", color=f"C{s}", ms=5)
            f = [x for x in slopes if x["quantity"] == "S" and x["alpha"] == al
                 and x["s"] == s and x["m_min"] == 2**11]
            if f:
                f = f[0]; xx = np.log(m); kk = np.array([r[f"fail_s{s}"] for r in R], float)
                TT = np.array([r["trials"] for r in R], float)
                a, b, _ = glm_fit(xx, kk, TT)
                ax.plot(m, np.exp(a + b * xx), "--", color=f"C{s}", lw=0.7)
        ax.plot(m, 2 * kutzelnigg_c(1 - 2 * al) / m, "k:", lw=0.9,
                label="Kutzelnigg $2c(\\varepsilon)/m$")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("$m$ (total cells in $A$)")
        ax.set_title(f"$\\alpha=n/m={al}$, $L=500$")
        ax.grid(alpha=0.3, which="both", lw=0.3)
    axes[0].set_ylabel("Pr[rehash] = Pr[$S>s$]")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.text(0.5, -0.02, "solid: measured (95% Clopper-Pearson); dashed: Poisson-regression fit; "
             "hollow triangles: zero failures (95% upper bound)", ha="center", fontsize=7)
    save(fig, "largem_fail_vs_m")
    plt.close(fig)

    # slope summary
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    mk = {2**11: "o", 2**14: "s", 2**16: "^"}
    off = {(0.4, 2**11): -0.2, (0.4, 2**14): -0.13, (0.4, 2**16): -0.06,
           (0.45, 2**11): 0.06, (0.45, 2**14): 0.13, (0.45, 2**16): 0.2}
    for f in slopes:
        if f["quantity"] != "S":
            continue
        xo = f["s"] + off.get((f["alpha"], f["m_min"]), 0)
        c = "C0" if f["alpha"] == 0.4 else "C3"
        ax.errorbar(xo, f["slope"], yerr=[[f["slope"] - f["ci_profile_lo"]],
                                          [f["ci_profile_hi"] - f["slope"]]],
                    fmt=mk[f["m_min"]], color=c, ms=4, capsize=2, lw=1)
    ax.plot([-0.4, 3.4], [-0.6, -4.4], "k:", lw=0.8)
    ax.text(2.3, -3.5, "theory $-(s+1)$", fontsize=7)
    for al, c in ((0.4, "C0"), (0.45, "C3")):
        ax.plot([], [], "o", color=c, label=f"$\\alpha={al}$")
    for mm, s_ in mk.items():
        ax.plot([], [], s_, color="gray", label=f"fit over $m\\geq 2^{{{int(math.log2(mm))}}}$")
    ax.set_xticks(range(SMAX + 1)); ax.set_xlabel("stash size $s$")
    ax.set_ylabel("fitted slope of log Pr[$S>s$] vs log $m$")
    ax.legend(fontsize=6.5, loc="lower left"); ax.grid(alpha=0.3, lw=0.3)
    save(fig, "largem_slopes")
    plt.close(fig)

    # stash-size distribution
    H = rd("largem_hist.csv")
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.5 * len(alphas), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, al in zip(axes, alphas):
        for i, m in enumerate(sorted({h["m"] for h in H if h["alpha"] == al})):
            hh = sorted([h for h in H if h["alpha"] == al and h["m"] == m], key=lambda h: h["value"])
            v = np.array([h["value"] for h in hh]); c = np.array([h["count_stash"] for h in hh], float)
            T = hh[0]["trials"]
            tail = np.array([c[v >= j].sum() for j in v]) / T
            ax.plot(v, tail, "o-", ms=3, lw=1, label=f"$m=2^{{{int(math.log2(m))}}}$",
                    color=plt.cm.viridis(i / 8))
        ax.set_yscale("log"); ax.set_xlabel("stash size $j$")
        ax.set_title(f"$\\alpha={al}$, unlimited stash, $L=500$")
        ax.grid(alpha=0.3, lw=0.3)
    axes[0].set_ylabel("Pr[$S \\geq j$]"); axes[0].legend(fontsize=6, ncol=2)
    save(fig, "largem_stash_tail")
    plt.close(fig)


def plot_hashfam(Hf):
    plt = setup()
    cfgs = sorted({(r["m"], r["alpha"]) for r in Hf})
    fams = ["ideal", "tabulation", "linear"]; kss = ["random", "seq", "cube"]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(3.3 * len(cfgs), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (m, al) in zip(axes, cfgs):
        xs, labels = [], []
        for gi, ks in enumerate(kss):
            for fi, fam in enumerate(fams):
                r = [r for r in Hf if r["m"] == m and r["alpha"] == al
                     and r["family"] == fam and r["keyset"] == ks]
                if not r:
                    continue
                r = r[0]; x0 = gi * 4 + fi
                for s in range(SMAX + 1):
                    p = r[f"p_s{s}"]; hi = r[f"hi_s{s}"]
                    if r[f"fail_s{s}"] > 0:
                        ax.plot(x0, p, "o", color=f"C{s}", ms=4)
                    else:
                        ax.plot(x0, hi, "v", mfc="none", color=f"C{s}", ms=4)
                xs.append(x0); labels.append(f"{fam[:3]}\n{ks}")
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6)
        ax.set_yscale("log"); ax.grid(alpha=0.3, lw=0.3, axis="y")
        ax.set_title(f"$m=2^{{{int(math.log2(m))}}}$, $\\alpha={al}$, $L=500$", fontsize=8)
    axes[0].set_ylabel("Pr[rehash] = Pr[$S>s$]")
    for s in range(SMAX + 1):
        axes[0].plot([], [], "o", color=f"C{s}", label=f"$s={s}$")
    axes[0].legend(fontsize=6, loc="upper left")
    fig.text(0.5, -0.03, "ideal = SplitMix64 stand-in for fully random; tab = simple tabulation; "
             "lin = ((ax+b) mod p) mod (m/2). Hollow triangles: zero failures (95% upper bound).",
             ha="center", fontsize=6.5)
    save(fig, "hashfam_rehash")
    plt.close(fig)


def plot_dynamic(D, Ser):
    plt = setup()
    cfgs = sorted({(r["m"], r["alpha"]) for r in D})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ci, (m, al) in enumerate(cfgs):
        R = sorted([r for r in D if r["m"] == m and r["alpha"] == al], key=lambda r: r["s"])
        s = np.array([r["s"] for r in R]); k = np.array([r["rehashes"] for r in R])
        p = np.array([r["rehash_per_op"] for r in R]); lo = np.array([r["lo"] for r in R])
        hi = np.array([r["hi"] for r in R]); nz = k > 0
        c = f"C{ci}"; lab = f"$m=2^{{{int(math.log2(m))}}}$, $\\alpha={al}$"
        axes[0].errorbar(s[nz] + 0.05 * ci, p[nz], yerr=[p[nz] - lo[nz], hi[nz] - p[nz]],
                         fmt="o-", color=c, ms=3, capsize=2, lw=1, label=lab)
        axes[0].plot(s[~nz] + 0.05 * ci, hi[~nz], "v", mfc="none", color=c, ms=5)
        ms_ = np.array([r["mean_stash"] for r in R])
        axes[1].plot(s[s >= 1], ms_[s >= 1], "o-", color=c, ms=3, lw=1, label=lab)
    axes[0].set_yscale("log"); axes[0].set_xlabel("stash size $s$"); axes[0].set_xticks(range(4))
    axes[0].set_ylabel("rehashes per delete+insert round")
    axes[0].grid(alpha=0.3, lw=0.3); axes[0].legend(fontsize=6)
    axes[1].set_yscale("log"); axes[1].set_xlabel("stash size $s$"); axes[1].set_xticks(range(1, 4))
    axes[1].set_ylabel("mean stash occupancy (keys)")
    axes[1].grid(alpha=0.3, lw=0.3)
    fig.suptitle("Insert/delete steady state, $L=500$ (hollow: zero rehashes, 95% upper bound)",
                 fontsize=8)
    save(fig, "dynamic_rehash_and_stash")
    plt.close(fig)

    # occupancy over time
    fig, axes = plt.subplots(1, len(cfgs), figsize=(3.0 * len(cfgs), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (m, al) in zip(axes, cfgs):
        for s in range(1, SMAX + 1):
            S = sorted([r for r in Ser if r["m"] == m and r["alpha"] == al and r["s"] == s],
                       key=lambda r: r["op"])
            if not S:
                continue
            ax.plot([r["op"] for r in S], [r["mean_stash"] for r in S], lw=0.8,
                    color=f"C{s}", label=f"$s={s}$")
        ax.set_title(f"$m=2^{{{int(math.log2(m))}}}$, $\\alpha={al}$", fontsize=8)
        ax.set_xlabel("round (delete + insert)"); ax.grid(alpha=0.3, lw=0.3)
    axes[0].set_ylabel("stash occupancy\n(mean over trials)"); axes[0].legend(fontsize=6)
    save(fig, "dynamic_stash_over_time")
    plt.close(fig)


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |\n"
    return s


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="analyze the *_quick smoke-test CSVs; write to "
                         "results/final/quick/ and figures/final/quick/")
    if ap.parse_args().quick:
        use_quick()
    md = []
    P = rd("largem_points.csv")
    if P:
        slopes, local = fit_slopes(P)
        wr("largem_slopes.csv", slopes); wr("largem_local_slopes.csv", local)
        tm = tail_model(P); wr("largem_tail_model.csv", tm)
        plot_largem(P, slopes)
        e = lambda v: f"{v:.2e}"
        rows = []
        for r in sorted(P, key=lambda r: (r["alpha"], r["m"])):
            d = dict(alpha=r["alpha"], m=f"2^{int(math.log2(r['m']))}", T=r["trials"])
            for s in range(SMAX + 1):
                k = r[f"fail_s{s}"]
                d[f"s={s}"] = f"{r[f'p_s{s}']:.2e} ({k})" if k else f"<= {r[f'hi_s{s}']:.1e} (0)"
            d["S>E"] = r["S_gt_E"]; d["kicks/ins"] = f"{r['kicks_per_insert']:.4f}"
            d["max walk"] = r["max_walk"]
            rows.append(d)
        md.append("## (a) Pr[S>s] (count)\n\n" + md_table(rows, list(rows[0].keys())))
        md.append("## (a) slopes\n\n" + md_table(
            [f for f in slopes if f["quantity"] == "S"],
            ["alpha", "s", "m_min", "m_max", "points_nonzero", "total_failures", "slope",
             "ci_profile_lo", "ci_profile_hi", "ci_boot_lo", "ci_boot_hi", "deviance", "dof", "predicted"]))
        md.append("## (a) local slopes\n\n" + md_table(local, list(local[0].keys())) if local else "")
        md.append("## (a) tail model\n\n" + md_table(
            tm, ["alpha", "m", "lam"] + [f"{a}_p_s{s}" for s in range(SMAX + 1) for a in ("direct", "model")],
            {c: e for c in ["lam"] + [f"{a}_p_s{s}" for s in range(4) for a in ("direct", "model")]}))
    Hf = rd("hashfam_points.csv")
    if Hf:
        plot_hashfam(Hf)
        rows = []
        for r in Hf:
            d = dict(m=f"2^{int(math.log2(r['m']))}", alpha=r["alpha"], family=r["family"],
                     keys=r["keyset"], T=r["trials"])
            for s in range(SMAX + 1):
                k = r[f"fail_s{s}"]
                d[f"s={s}"] = f"{r[f'p_s{s}']:.2e} ({k})" if k else f"<= {r[f'hi_s{s}']:.1e} (0)"
            d["mean S"] = f"{r['mean_stash']:.3g}"; d["kicks/ins"] = f"{r['kicks_per_insert']:.4f}"
            d["max walk"] = r["max_walk"]; d["S>E"] = r["S_gt_E"]
            rows.append(d)
        md.append("## (b) hash families\n\n" + md_table(rows, list(rows[0].keys())))
    D = rd("dynamic_points.csv")
    if D:
        plot_dynamic(D, rd("dynamic_series.csv"))
        cols = ["m", "alpha", "s", "total_ops", "rehashes", "rehash_per_op", "lo", "hi",
                "trials_with_rehash", "extra_failed_rebuilds", "fill_rehashes", "mean_stash",
                "frac_stash_eq0", "frac_stash_eq1", "frac_stash_eq2", "frac_stash_eq3",
                "insert_kicks_per_op", "stash_retry_kicks_per_op", "stash_moved_back", "all_checks_ok"]
        g = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
        md.append("## (c) dynamic\n\n" + md_table(D, cols, {c: g for c in cols}))
    open(os.path.join(RES, "tables.md"), "w", encoding="utf-8", newline="\n").write("\n\n".join(md))
    print("\n\n".join(md))


if __name__ == "__main__":
    main()
