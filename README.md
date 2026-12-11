# Cuckoo Hashing with a Stash: CSCI 6220 research project

Harika Muthalraj, CSCI 6220 Randomized Algorithms (Prof. Alex Gittens), RPI, Fall 2026.

This project studies cuckoo hashing with a stash. We use the class notation: there is
**one table A[1:m]** with m cells and **n keys** (load α = n/m). Each key has two
candidate cells, **h1(x)** in the first half of A and **h2(x)** in the second half.
An insertion stops after at most **L** displacements (L = 500 in all experiments), and
the key left over goes to a **stash of s extra cells**. If the stash is full, the table
has to be rehashed. The code simulates this and measures the rehash probability
Pr[S > s], where S is the stash size a build ends up needing, for three experiments:
(a) how it falls as m grows, (b) different hash families and key sets, and
(c) mixed inserts and deletes.

- **Final paper (PDF):** [`CSCI 6220 Final Paper Harika Muthalraj.pdf`](CSCI%206220%20Final%20Paper%20Harika%20Muthalraj.pdf)
- **Code:** https://github.com/musipy/cuckoo-hashing-stash
- **Talk recording:** https://rpi.box.com/s/n2ocx3wc3wwhdmrcivshevt261wwwn5y
- **Presentation slides (PDF):** [`CSCI 6220 Presentation Slides Harika Muthalraj.pdf`](CSCI%206220%20Presentation%20Slides%20Harika%20Muthalraj.pdf)

## Setup

Tested with Python 3.13 (3.13.5 on Linux x86_64, 3.13.0 on macOS arm64).

```bash
cd RAResearchProject
python3 -m venv .venv
# macOS / Linux:
.venv/bin/pip install -r code/requirements.txt
# Windows:
.venv\Scripts\pip install -r code\requirements.txt
```

`code/requirements.txt` pins the tested versions: numpy 2.5.5, numba 0.68.1,
scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0.

In the commands below, `python` means the venv's Python
(`.venv/bin/python`, or `.venv\Scripts\python` on Windows).

## Data

All data is synthetic. Keys and hash functions are generated inside the code from
fixed seeds, so there is **nothing to download**. The trial-to-seed map does not
depend on the thread count, so reruns give the same counts. "Ideal" hashing is a
seeded SplitMix64 mixer used as a stand-in for fully random hashing.

## Reproduce

**Everything with one command**, from the project root:

```bash
python reproduce.py            # tests + (a) + (b) + (c) + analysis
python reproduce.py --quick    # smoke test (tested: about 20 s on Linux x86_64)
```

(`sh reproduce.sh` does the same thing on macOS/Linux.)

The experiment steps are resumable: a point already in `results/final/*_points.csv`
is skipped. So on a copy that already has `results/final/`, the full command only
runs the tests and the analysis. To recompute the data from scratch, move the
`results/final` data CSVs aside first.

**Per experiment**, from `code/`:

| Step | Command | Time in the original run (8 cores, Linux) |
|---|---|---|
| Tests | `python -m pytest -q` | seconds |
| (a) rehash probability vs m | `python run_final.py largem` | 190,256 s (about 53 h) |
| (b) hash families | `python run_final.py hashfam` | 5,002 s (about 1.4 h) |
| (c) insert/delete steady state | `python run_final.py dynamic` (default `--ops 24`, i.e. 2^24 rounds per trial) | 265 s (about 4.5 min) |
| Fits, tables, figures | `python analyze_final.py` | seconds |

**Quick (smoke) mode:** add `--quick`, before or after the sub-command:

```bash
cd code
python run_final.py --quick largem
python run_final.py hashfam --quick
python run_final.py --quick dynamic
python analyze_final.py --quick
```

Quick mode writes separate `*_quick` files in `results/final/`, and
`analyze_final.py --quick` writes to `results/final/quick/` and
`figures/final/quick/`. The real results and figures are not touched.

## Which command makes which output

| Output | Made by |
|---|---|
| `results/final/largem_points.csv`, `largem_hist.csv` | `run_final.py largem` |
| `results/final/hashfam_points.csv` | `run_final.py hashfam` |
| `results/final/dynamic_points.csv`, `dynamic_series.csv` | `run_final.py dynamic` |
| `results/final/largem_slopes.csv`, `largem_local_slopes.csv`, `largem_tail_model.csv`, `tables.md` | `analyze_final.py` |
| `figures/final/largem_fail_vs_m`, `largem_slopes`, `largem_stash_tail`, `hashfam_rehash`, `dynamic_rehash_and_stash`, `dynamic_stash_over_time` (PDF + PNG) | `analyze_final.py` |
| `results/final/sanity_vs_old.csv` | `sanity_vs_old.py` (optional check: new single-table code vs. old progress-report code) |
| Progress-report figures `figures/summary_3panel`, `fail_vs_load`, `fail_vs_m`, `kicks_maxloop` | `make_figures_L.py --plots-only` (redraws from the saved CSVs) |

## File map

```
README.md                 this file
reproduce.py              one-command reproduction (full or --quick)
reproduce.sh              thin shell wrapper around reproduce.py
.gitignore
code/
  cuckoo_stash.py         single-table cuckoo hashing with stash (numba kernels)
  run_final.py            experiments (a), (b), (c)
  analyze_final.py        slope fits, tables.md, figures/final
  sanity_vs_old.py        optional old-vs-new sanity check
  test_cuckoo_stash.py    unit tests (13)
  requirements.txt        pinned dependencies
  make_figures_L.py       progress-report figures (class notation)
  old_two_table.py        original two-table version (used by tests and make_figures_L.py)
results/
  final/                  final-report data, tables.md, SUMMARY.md, logs
  *.csv                   progress-report data
figures/
  final/                  final-report figures (PDF + PNG)
  *.pdf, *.png            progress-report figures
```

## Tests

```bash
cd code
python -m pytest -q
```
