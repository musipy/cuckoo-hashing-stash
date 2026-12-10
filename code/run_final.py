"""
run_final.py -- experiments for the final report (single-table code).

Notation (Lecture 8 / report): one table A of m cells (m = TOTAL cells),
h1 -> [0,m/2), h2 -> [m/2,m), n = round(alpha*m) keys, cap L, stash size s.

Sub-commands (run from code/; outputs go to ../results/final/):

  python run_final.py largem  [--alphas 0.45 0.40] [--kmin 11 --kmax 19]
                              [--work-small 36 --work-mid 37 --work-large 38]
      Experiment (a): static builds with an unbounded stash, so one build
      gives Pr[rehash] = Pr[S > s] for every s at once.  Trials per point
      T(m) = 2^work / m (fixed, so the run is reproducible).  Appends one row
      per (alpha, m) to largem_points.csv (resumable: finished points are
      skipped) and stash/excess histograms to largem_hist.csv.

  python run_final.py hashfam [--ms 12 15] [--alphas 0.40 0.45] [--work 34]
      Experiment (b): ideal (SplitMix64) vs simple tabulation vs linear
      ((a x + b) mod p) mod (m/2), on sequential / random / cube key sets.

  python run_final.py dynamic [--ms 12 14] [--alphas 0.40 0.45] [--ops 24]
                              [--trials 64]
      Experiment (c): fill to alpha*m keys, then 2^ops rounds of
      (delete random key, insert new key) per trial, with a real stash of
      size s = 0..3 and rehashing on overflow.

  python run_final.py --quick <cmd>   tiny smoke-test sizes (writes separate
  python run_final.py <cmd> --quick   *_quick files; --quick works before or
                                      after the sub-command)

All runs are seeded (BASE_SEED + fixed offsets) and the trial -> seed map
does not depend on thread count or batch size.
"""
import argparse
import csv
import os
import platform
import sys
import time

import numpy as np

from cuckoo_stash import (run_trials, run_dynamic, clopper_pearson,
                          kutzelnigg_c, FAMILY_NAMES, KEYSET_NAMES)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "final")
BASE_SEED = 20261117
SMAX = 3
BATCH_CELLS = 2**31          # cells per batch -> bounds memory


def log(msg, path):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def append_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def batched(seed, T, n, m, L, family=0, keyset=0):
    """Run T trials in batches; return aggregated statistics."""
    bs = max(64, BATCH_CELLS // m)
    hS = np.zeros(64, np.int64); hE = np.zeros(64, np.int64)
    hC = np.zeros(64, np.int64)
    kicks = 0; maxwalk = 0; gt = 0; lt = 0; sumS = 0
    done = 0
    while done < T:
        b = min(bs, T - done)
        S, K, E, W, C = run_trials(seed, b, n, m, L, family, keyset, done)
        hS += np.bincount(np.minimum(S, 63), minlength=64)
        hE += np.bincount(np.minimum(E, 63), minlength=64)
        hC += np.bincount(np.minimum(C, 63), minlength=64)
        kicks += int(K.sum()); maxwalk = max(maxwalk, int(W.max()))
        gt += int((S > E).sum()); lt += int((S < E).sum()); sumS += int(S.sum())
        done += b
    return dict(hS=hS, hE=hE, hC=hC, kicks=kicks, maxwalk=maxwalk,
                s_gt_e=gt, s_lt_e=lt, sumS=sumS)


def point_row(T, n, m, L, st, extra):
    row = dict(extra)
    row.update(m=m, n=n, alpha_exact=n / m, L=L, trials=T,
               kicks_per_insert=st["kicks"] / (T * n), max_walk=st["maxwalk"],
               mean_stash=st["sumS"] / T,
               kutz_pred_s0=2 * kutzelnigg_c(1 - 2 * n / m) / m)
    for s in range(SMAX + 1):
        k = int(st["hS"][s + 1:].sum()); lo, hi = clopper_pearson(k, T)
        row[f"fail_s{s}"] = k; row[f"p_s{s}"] = k / T
        row[f"lo_s{s}"] = lo; row[f"hi_s{s}"] = hi
        row[f"excess_fail_s{s}"] = int(st["hE"][s + 1:].sum())
    # components with keys > cells: mean count and Pr[C >= 1]
    row["mean_bad_components"] = float((st["hC"] * np.arange(64)).sum() / T)
    row["S_gt_E"] = st["s_gt_e"]; row["S_lt_E"] = st["s_lt_e"]
    return row


# ---------------------------------------------------------------- (a)
def cmd_largem(a, tag):
    pts = os.path.join(OUT, f"largem_points{tag}.csv")
    hst = os.path.join(OUT, f"largem_hist{tag}.csv")
    lg = os.path.join(OUT, f"run_log_largem{tag}.txt")
    done = {(r["alpha"], r["m"]) for r in read_rows(pts)}
    log(f"largem start: alphas={a.alphas} k={a.kmin}..{a.kmax} L={a.L} "
        f"work=2^{a.work_small}/2^{a.work_mid}/2^{a.work_large} "
        f"python={sys.version.split()[0]} numpy={np.__version__} "
        f"cpus={os.cpu_count()} {platform.platform()}", lg)
    t_all = time.time()
    for ai, al in enumerate(a.alphas):
        for k in range(a.kmin, a.kmax + 1):
            m = 2**k
            if (str(al), str(m)) in done:
                log(f"skip alpha={al} m=2^{k} (already in csv)", lg); continue
            w = a.work_small if k <= 13 else (a.work_mid if k <= 16 else a.work_large)
            T = max(64, 2**w // m)
            n = int(round(al * m))
            seed = BASE_SEED + 1000 * int(round(al * 1000)) + k
            t0 = time.time()
            st = batched(seed, T, n, m, a.L)
            dt = time.time() - t0
            row = point_row(T, n, m, a.L, st, dict(alpha=al, seed=seed))
            row["seconds"] = round(dt, 1)
            append_rows(pts, [row])
            append_rows(hst, [dict(alpha=al, m=m, trials=T, value=v,
                                   count_stash=int(st["hS"][v]),
                                   count_excess=int(st["hE"][v]),
                                   count_bad_components=int(st["hC"][v]))
                              for v in range(64)
                              if st["hS"][v] or st["hE"][v] or st["hC"][v]])
            log(f"alpha={al} m=2^{k} n={n} T={T} "
                + " ".join(f"s{s}:{row[f'fail_s{s}']}" for s in range(SMAX + 1))
                + f" S>E:{row['S_gt_E']} kicks/ins={row['kicks_per_insert']:.4f}"
                f" maxwalk={row['max_walk']} ({dt:.0f}s)", lg)
    log(f"largem done in {time.time() - t_all:.0f}s", lg)


# ---------------------------------------------------------------- (b)
def cmd_hashfam(a, tag):
    pts = os.path.join(OUT, f"hashfam_points{tag}.csv")
    lg = os.path.join(OUT, f"run_log_hashfam{tag}.txt")
    done = {(r["family"], r["keyset"], r["alpha"], r["m"]) for r in read_rows(pts)}
    log(f"hashfam start: ms={a.ms} alphas={a.alphas} L={a.L} work=2^{a.work}", lg)
    t_all = time.time()
    for k in a.ms:
        m = 2**k
        T = max(64, 2**a.work // m)
        for al in a.alphas:
            n = int(round(al * m))
            for fam in (0, 1, 2):
                for ks in (0, 1, 2):
                    key = (FAMILY_NAMES[fam], KEYSET_NAMES[ks], str(al), str(m))
                    if key in done:
                        continue
                    # same seed for all families -> same key sets (random keys)
                    seed = BASE_SEED + 500000 + 1000 * int(round(al * 1000)) + k
                    t0 = time.time()
                    st = batched(seed, T, n, m, a.L, fam, ks)
                    row = point_row(T, n, m, a.L, st,
                                    dict(family=FAMILY_NAMES[fam],
                                         keyset=KEYSET_NAMES[ks], alpha=al,
                                         seed=seed))
                    row["seconds"] = round(time.time() - t0, 1)
                    append_rows(pts, [row])
                    log(f"{key} T={T} " + " ".join(
                        f"s{s}:{row[f'fail_s{s}']}" for s in range(SMAX + 1))
                        + f" meanS={row['mean_stash']:.5f}"
                        f" kicks/ins={row['kicks_per_insert']:.4f}"
                        f" maxwalk={row['max_walk']} S>E:{row['S_gt_E']}"
                        f" ({row['seconds']}s)", lg)
    log(f"hashfam done in {time.time() - t_all:.0f}s", lg)


# ---------------------------------------------------------------- (c)
def cmd_dynamic(a, tag):
    pts = os.path.join(OUT, f"dynamic_points{tag}.csv")
    ser = os.path.join(OUT, f"dynamic_series{tag}.csv")
    lg = os.path.join(OUT, f"run_log_dynamic{tag}.txt")
    done = {(r["alpha"], r["m"], r["s"]) for r in read_rows(pts)}
    ops = 2**a.ops
    log(f"dynamic start: ms={a.ms} alphas={a.alphas} L={a.L} ops/trial=2^{a.ops}"
        f" trials={a.trials} nsamp={a.nsamp}", lg)
    t_all = time.time()
    for k in a.ms:
        m = 2**k
        for al in a.alphas:
            n = int(round(al * m))
            for s in range(SMAX + 1):
                if (str(al), str(m), str(s)) in done:
                    continue
                seed = BASE_SEED + 900000 + 1000 * int(round(al * 1000)) + k
                t0 = time.time()
                R, X, F, K, U, OK, RK, H, SER = run_dynamic(seed, a.trials, m, n, a.L,
                                                        s, ops, a.nsamp, True)
                dt = time.time() - t0
                tot = a.trials * ops
                r = int(R.sum()); lo, hi = clopper_pearson(r, tot)
                h = H.sum(axis=0)
                row = dict(alpha=al, m=m, n=n, s=s, L=a.L, trials=a.trials,
                           ops_per_trial=ops, total_ops=tot, rehashes=r,
                           rehash_per_op=r / tot, lo=lo, hi=hi,
                           ops_per_rehash=(tot / r) if r else float("inf"),
                           trials_with_rehash=int((R > 0).sum()),
                           extra_failed_rebuilds=int(X.sum()),
                           fill_rehashes=int(F.sum()),
                           kicks_per_op=float(K.sum() + RK.sum()) / tot,
                           insert_kicks_per_op=float(K.sum()) / tot,
                           stash_retry_kicks_per_op=float(RK.sum()) / tot,
                           stash_moved_back=int(U.sum()),
                           mean_stash=float((h * np.arange(s + 1)).sum()) / tot,
                           all_checks_ok=int(OK.all()), seed=seed,
                           seconds=round(dt, 1))
                for v in range(SMAX + 1):
                    row[f"frac_stash_eq{v}"] = (h[v] / tot) if v <= s else 0.0
                append_rows(pts, [row])
                every = max(1, ops // a.nsamp)
                append_rows(ser, [dict(alpha=al, m=m, s=s, op=j * every,
                                       mean_stash=float(SER[:, j].mean()),
                                       frac_nonempty=float((SER[:, j] > 0).mean()))
                                  for j in range(a.nsamp)])
                log(f"dyn alpha={al} m=2^{k} s={s}: rehash={r} per-op={r/tot:.3g}"
                    f" meanS={row['mean_stash']:.4g} kicks/op={row['kicks_per_op']:.4f}"
                    f" fillfail={row['fill_rehashes']} ok={row['all_checks_ok']}"
                    f" ({dt:.0f}s)", lg)
    log(f"dynamic done in {time.time() - t_all:.0f}s", lg)


def main():
    quick_help = "tiny smoke-test sizes (writes separate *_quick files)"
    # --quick is accepted both before and after the sub-command.  The
    # sub-command copy uses SUPPRESS so it does not overwrite a --quick that
    # was given before the sub-command.
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help=quick_help)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("largem")
    q.add_argument("--quick", action="store_true", default=argparse.SUPPRESS,
                   help=quick_help)
    q.add_argument("--alphas", type=float, nargs="+", default=[0.45, 0.40])
    q.add_argument("--kmin", type=int, default=11)
    q.add_argument("--kmax", type=int, default=19)
    q.add_argument("--L", type=int, default=500)
    q.add_argument("--work-small", type=int, default=36)
    q.add_argument("--work-mid", type=int, default=37)
    q.add_argument("--work-large", type=int, default=38)
    q = sub.add_parser("hashfam")
    q.add_argument("--quick", action="store_true", default=argparse.SUPPRESS,
                   help=quick_help)
    q.add_argument("--ms", type=int, nargs="+", default=[12, 15])
    q.add_argument("--alphas", type=float, nargs="+", default=[0.40, 0.45])
    q.add_argument("--L", type=int, default=500)
    q.add_argument("--work", type=int, default=34)
    q = sub.add_parser("dynamic")
    q.add_argument("--quick", action="store_true", default=argparse.SUPPRESS,
                   help=quick_help)
    q.add_argument("--ms", type=int, nargs="+", default=[12, 14])
    q.add_argument("--alphas", type=float, nargs="+", default=[0.40, 0.45])
    q.add_argument("--L", type=int, default=500)
    q.add_argument("--ops", type=int, default=24)
    q.add_argument("--trials", type=int, default=64)
    q.add_argument("--nsamp", type=int, default=200)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = ""
    if a.quick:
        tag = "_quick"
        if a.cmd == "largem":
            a.kmin, a.kmax, a.work_small, a.work_mid, a.work_large = 11, 13, 26, 26, 26
        elif a.cmd == "hashfam":
            a.ms, a.work = [11], 24
        else:
            a.ms, a.ops, a.trials = [11], 14, 8
    run_trials(1, 64, 100, 256, 100, 0, 0, 0)   # JIT warm-up
    {"largem": cmd_largem, "hashfam": cmd_hashfam, "dynamic": cmd_dynamic}[a.cmd](a, tag)


if __name__ == "__main__":
    main()
