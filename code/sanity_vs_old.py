"""Statistical sanity check: does the single-table code (m = total cells,
fresh seeds) reproduce the progress-report numbers in ../results/sweep.csv
(two tables of m_old cells each, so m = 2*m_old, same alpha = n/m)?

For each (m, alpha) we run T trials with NEW seeds and compare Pr[S > s]
with the old estimate by a two-proportion z-test (exact-ish for these
sizes).  Writes ../results/final/sanity_vs_old.csv and a log.
Usage: python sanity_vs_old.py [--trials-log2 20]"""
import argparse, csv, os, time
import numpy as np
from cuckoo_stash import run_trials

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
p = argparse.ArgumentParser(); p.add_argument("--trials-log2", type=int, default=20)
a = p.parse_args()
old = list(csv.DictReader(open(os.path.join(RES, "sweep.csv"), encoding="utf-8", newline="")))
rows = []
t0 = time.time()
for r in old:
    m_old = int(r["m"]); alpha = float(r["alpha"])
    if m_old > 4096:
        continue
    m = 2 * m_old; n = int(r["n"]); T = 2**a.trials_log2; T0 = int(r["trials"])
    assert n == int(round(alpha * m))
    S, K, E, W, C = run_trials(777000 + m + int(alpha * 1000), T, n, m, 500)
    for s in range(4):
        k1 = int((S > s).sum()); k0 = int(r[f"fail_s{s}"])
        p1, p0 = k1 / T, k0 / T0
        pp = (k1 + k0) / (T + T0)
        se = np.sqrt(pp * (1 - pp) * (1 / T + 1 / T0)) if pp > 0 else 0
        z = (p1 - p0) / se if se > 0 else 0.0
        rows.append(dict(m_total=m, m_old_per_table=m_old, alpha=alpha, n=n, s=s,
                         new_trials=T, new_fail=k1, new_p=p1, old_trials=T0,
                         old_fail=k0, old_p=p0, z=round(z, 3)))
    kn = K.sum() / (T * n)
    rows[-1]["new_kicks_per_insert"] = kn
    print(f"m={m} a={alpha} new p_s0={(S>0).mean():.3e} old={int(r['fail_s0'])/T0:.3e} "
          f"kicks new={kn:.4f} old={float(r['kicks_per_insert']):.4f}", flush=True)
out = os.path.join(RES, "final", "sanity_vs_old.csv")
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
zs = np.array([r["z"] for r in rows if r["new_fail"] + r["old_fail"] >= 5])
msg = (f"{len(zs)} comparisons with >=5 total failures: max|z|={np.abs(zs).max():.2f}, "
       f"#|z|>2: {(np.abs(zs)>2).sum()}, #|z|>3: {(np.abs(zs)>3).sum()}, "
       f"mean z={zs.mean():.2f}, sd z={zs.std():.2f}; {time.time()-t0:.0f}s")
print(msg)
with open(os.path.join(RES, "final", "sanity_vs_old_log.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(msg + "\n")
