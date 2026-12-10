"""
reproduce.py -- one command that reproduces the final-report experiments,
tables and figures (cross-platform: plain Python, no shell needed).

Usage (from the project root, with the dependencies installed):

  python reproduce.py            full run:
                                   1. unit tests            (python -m pytest -q)
                                   2. experiment (a)        run_final.py largem
                                   3. experiment (b)        run_final.py hashfam
                                   4. experiment (c)        run_final.py dynamic   (2^24 rounds)
                                   5. fits, tables, figures analyze_final.py
                                 The experiment steps are resumable: points that
                                 are already in results/final/*.csv are skipped.
                                 On a fresh clone that includes results/final/,
                                 steps 2-4 therefore skip everything and only the
                                 tests and the analysis run.  To recompute the
                                 data from scratch, move results/final/*_points.csv
                                 and *_hist.csv / dynamic_series.csv aside first.
                                 From scratch, (a) took about 53 h on 8 cores.

  python reproduce.py --quick    smoke test (seconds to about a minute):
                                   runs the tests, the three experiments with
                                   tiny sizes (writes results/final/*_quick.*)
                                   and analyze_final.py --quick (writes
                                   results/final/quick/ and figures/final/quick/).
                                   The real results and figures are not touched.

  python reproduce.py --skip-tests   do not run the unit tests.

Uses the Python that runs this script (sys.executable).
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")


def run(args):
    cmd = [sys.executable] + args
    print("\n=== " + " ".join(["python"] + args), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=CODE, check=True)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke-test sizes; writes *_quick outputs only")
    ap.add_argument("--skip-tests", action="store_true", help="skip the unit tests")
    a = ap.parse_args()
    q = ["--quick"] if a.quick else []
    times = []
    t_all = time.time()
    if not a.skip_tests:
        times.append(("tests", run(["-m", "pytest", "-q"])))
    times.append(("(a) largem", run(["run_final.py"] + q + ["largem"])))
    times.append(("(b) hashfam", run(["run_final.py"] + q + ["hashfam"])))
    times.append(("(c) dynamic", run(["run_final.py"] + q + ["dynamic"])))
    times.append(("analysis", run(["analyze_final.py"] + q)))
    print("\n=== summary" + (" (quick)" if a.quick else ""))
    for name, dt in times:
        print(f"  {name:<12} {dt:8.1f} s")
    print(f"  {'total':<12} {time.time() - t_all:8.1f} s")
    if a.quick:
        print("quick outputs: results/final/*_quick.* , results/final/quick/ , figures/final/quick/")
    else:
        print("outputs: results/final/tables.md and figures/final/*.{pdf,png}")


if __name__ == "__main__":
    main()
