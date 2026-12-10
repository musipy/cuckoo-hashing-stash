"""OLD (pre-refactor version, used by the equivalence test and make_figures_L.py): two tables T1,T2 of m cells each.
cuckoo_stash.py -- Cuckoo hashing with a constant-size stash (CSCI 6220 project).

Two tables T1, T2 of m cells each, n keys, one hash function per table.
Insertion follows Pagh & Rodler (2004) with a kick limit MaxLoop:

    * if T1[h1(x)] or T2[h2(x)] is empty, put x there;
    * otherwise evict the occupant of T1[h1(x)], move the evicted key to its
      slot in the other table, and so on (alternating tables);
    * if MaxLoop evictions happen without finding an empty cell, the key that
      is currently "nestless" goes into the stash (Kirsch, Mitzenmacher &
      Wieder 2010).  Only if the stash already holds s keys do we declare a
      failure, which in a real table would trigger a full rehash.

So the stash does not replace the kick limit: MaxLoop still detects a stuck
insertion; the stash only changes what happens next (stash the key instead of
rehashing right away).

Lookup checks T1[h1(x)], T2[h2(x)] and the s stash cells: at most 2 + s
probes, i.e. worst-case O(1) for constant s.

Hash functions
--------------
The analysis we compare against assumes fully random hash functions.  We
approximate that with a seeded 64-bit mixer (SplitMix64 finalizer): for trial
seed `sd`, h_j(x) = reduce(mix64(sd + golden*(2x + j)), m), where `reduce`
is the multiply-high range reduction (no modulo bias for power-of-two m).
A new seed is used for every trial, so different trials see independent
pseudo-random hash functions.  This is a stand-in for full randomness, not a
hash family with proven guarantees; testing explicit families (e.g. simple
tabulation) is left for the final report.

Contents
--------
* CuckooStash        -- readable pure-Python reference implementation
* simulate_trial     -- numba kernel: build one table, return (S, kicks, excess)
* run_trials         -- numba-parallel driver over many independent trials
* cuckoo_graph_excess helper (inside the kernel): sum over components of
  max(0, #edges - #vertices), which is the stash size the KMW analysis needs
  when the stashed key is always a cycle edge (their Lemma 2.2).
* kutzelnigg_c       -- constant c(eps) in Kutzelnigg's 1 - c(eps)/m + O(1/m^2)
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - fallback keeps the module importable
    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap if not (a and callable(a[0])) else a[0]
    prange = range

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def mix64_py(z: int) -> int:
    """SplitMix64 finalizer (pure Python, used by the reference class)."""
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def hash_py(seed: int, x: int, j: int, m: int) -> int:
    """h_j(x) in {0..m-1} for trial seed `seed` (j = 0 or 1)."""
    z = mix64_py(seed + GOLDEN * (2 * x + j))
    return ((z >> 32) * m) >> 32


@njit(cache=True, inline="always")
def _mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def _hash(seed, x, j, m):
    z = _mix64(seed + np.uint64(GOLDEN) * np.uint64(2 * x + j))
    return np.int64(((z >> np.uint64(32)) * np.uint64(m)) >> np.uint64(32))


# ---------------------------------------------------------------------------
# Reference implementation (clear, slow; used in tests and for exposition)
# ---------------------------------------------------------------------------
class CuckooStash:
    """Two-table cuckoo hash set with a kick limit and a bounded stash.

    Parameters
    ----------
    m        : cells per table
    s        : stash capacity (s = 0 is plain cuckoo hashing)
    max_loop : kick limit (MaxLoop) per insertion
    h1, h2   : callables key -> {0..m-1}
    """

    def __init__(self, m, s, max_loop, h1, h2):
        self.m, self.s, self.max_loop = m, s, max_loop
        self.h = (h1, h2)
        self.T = [[None] * m, [None] * m]
        self.stash: list = []
        self.kicks = 0          # total evictions so far

    def lookup(self, x) -> bool:
        """At most 2 + s probes."""
        return (self.T[0][self.h[0](x)] == x or self.T[1][self.h[1](x)] == x
                or x in self.stash)

    def insert(self, x) -> bool:
        """Insert x. Returns False iff the stash overflows (=> rehash needed)."""
        if self.lookup(x):
            return True
        for j in (0, 1):                       # free cell among the 2 choices?
            p = self.h[j](x)
            if self.T[j][p] is None:
                self.T[j][p] = x
                return True
        j = 0
        for _ in range(self.max_loop):          # eviction walk
            p = self.h[j](x)
            x, self.T[j][p] = self.T[j][p], x    # place x, pick up occupant
            self.kicks += 1
            j ^= 1                              # occupant goes to other table
            p = self.h[j](x)
            if self.T[j][p] is None:
                self.T[j][p] = x
                return True
        # MaxLoop reached: the nestless key goes to the stash if there is room
        if len(self.stash) < self.s:
            self.stash.append(x)
            return True
        return False                            # stash overflow -> rehash


# ---------------------------------------------------------------------------
# Fast kernel
# ---------------------------------------------------------------------------
@njit(cache=True)
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True)
def simulate_trial(seed, n, m, max_loop, h1buf, h2buf, t1, t2, parent, nedge):
    """Insert keys 0..n-1 with an unbounded stash.

    Returns (S, kicks, excess, maxwalk):
      S       final stash size = max stash occupancy (no deletions), so a
              table with stash capacity s fails iff S > s;
      kicks   total evictions over all n insertions;
      excess  sum over components of the cuckoo graph of max(0, E_c - V_c):
              the stash size needed if we always stash a cycle edge
              (KMW Lemma 2.2), i.e. an "ideal" offline stash requirement;
      maxwalk longest eviction walk of a successful insertion.
    Scratch arrays are passed in to avoid reallocating per trial.
    """
    for x in range(n):
        h1buf[x] = _hash(seed, x, 0, m)
        h2buf[x] = _hash(seed, x, 1, m)
    for i in range(m):
        t1[i] = -1
        t2[i] = -1
    S = 0
    kicks = 0
    maxwalk = 0
    for key in range(n):
        x = key
        if t1[h1buf[x]] < 0:
            t1[h1buf[x]] = x
            continue
        if t2[h2buf[x]] < 0:
            t2[h2buf[x]] = x
            continue
        placed = False
        j = 0
        walk = 0
        while walk < max_loop:
            if j == 0:
                p = h1buf[x]
                y = t1[p]
                t1[p] = x
            else:
                p = h2buf[x]
                y = t2[p]
                t2[p] = x
            x = y
            walk += 1
            j ^= 1
            if j == 0:
                p = h1buf[x]
                if t1[p] < 0:
                    t1[p] = x
                    placed = True
                    break
            else:
                p = h2buf[x]
                if t2[p] < 0:
                    t2[p] = x
                    placed = True
                    break
        kicks += walk
        if placed:
            if walk > maxwalk:
                maxwalk = walk
        else:
            S += 1  # nestless key x goes to the stash

    # cuckoo graph excess via union-find on 2m vertices
    for v in range(2 * m):
        parent[v] = v
        nedge[v] = 0
    for x in range(n):
        a = _find(parent, h1buf[x])
        b = _find(parent, m + h2buf[x])
        if a != b:
            parent[b] = a
    for x in range(n):
        nedge[_find(parent, h1buf[x])] += 1
    # count vertices per root, reuse h-buffers? use a second pass with nedge
    excess = 0
    # vertices per root: decrement nedge by one per vertex
    for v in range(2 * m):
        nedge[_find(parent, v)] -= 1
    for v in range(2 * m):
        if parent[v] == v and nedge[v] > 0:
            excess += nedge[v]
    return S, kicks, excess, maxwalk


@njit(parallel=True, cache=True)
def run_trials(base_seed, trials, n, m, max_loop):
    """Run `trials` independent builds in parallel. Trial t uses seed
    mix64(base_seed + t*GOLDEN), so results do not depend on thread count."""
    S = np.empty(trials, np.int64)
    K = np.empty(trials, np.int64)
    E = np.empty(trials, np.int64)
    W = np.empty(trials, np.int64)
    nchunks = 64
    for c in prange(nchunks):
        h1buf = np.empty(n, np.int64)
        h2buf = np.empty(n, np.int64)
        t1 = np.empty(m, np.int64)
        t2 = np.empty(m, np.int64)
        parent = np.empty(2 * m, np.int64)
        nedge = np.empty(2 * m, np.int64)
        for t in range(c, trials, nchunks):
            sd = _mix64(np.uint64(base_seed) + np.uint64(t) * np.uint64(GOLDEN))
            a, b, e, w = simulate_trial(sd, n, m, max_loop, h1buf, h2buf,
                                        t1, t2, parent, nedge)
            S[t] = a
            K[t] = b
            E[t] = e
            W[t] = w
    return S, K, E, W


# ---------------------------------------------------------------------------
# Theory helpers
# ---------------------------------------------------------------------------
def kutzelnigg_c(eps):
    """Kutzelnigg (2006), Thm 1: with n = (1-eps) m keys in two tables of size
    m, Pr[cuckoo graph has a complex component] = c(eps)/m + O(1/m^2)."""
    eps = np.asarray(eps, dtype=float)
    return ((2 * eps**2 - 5 * eps + 5) * (1 - eps) ** 3
            / (12 * (2 - eps) ** 2 * eps**3))


def clopper_pearson(k, T, conf=0.95):
    """Two-sided exact binomial CI; for k = 0 the upper end is the
    one-sided (1 - (1-conf)/2) bound."""
    from scipy.stats import beta
    a = 1 - conf
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, T - k + 1)
    hi = 1.0 if k == T else beta.ppf(1 - a / 2, k + 1, T - k)
    return lo, hi
