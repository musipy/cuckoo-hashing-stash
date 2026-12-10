"""
cuckoo_stash.py -- Cuckoo hashing with a constant-size stash (CSCI 6220 project).

Notation follows Lecture 8 (and the progress report):

    * ONE table A of m cells (A[1:m] in the notes, A[0:m] here, 0-indexed);
    * n keys, load alpha = n/m < 1/2;
    * two candidate cells per key:  h1(x) in [0, m/2)   (first half of A)
                                    h2(x) in [m/2, m)   (second half of A),
      so h1(x) != h2(x) always and the cuckoo graph is bipartite;
    * displacement cap L per insertion;
    * a stash of s extra cells.

Insertion (Algorithm 1 of the report):
    if A[h1(x)] or A[h2(x)] is empty, put x there; otherwise c <- h1(x) and
    repeat up to L times: swap x <-> A[c]; c <- other cell of (new) x
    (= h1(x)+h2(x)-c); if A[c] is empty, put x there and stop.
    After L displacements the key in hand goes to the stash if |stash| < s,
    otherwise we must rehash.  The stash does not replace the cap L: L
    detects a stuck insertion, the stash only changes what happens next.

Lookup reads A[h1(x)], A[h2(x)] and the s stash cells: at most 2 + s probes.

Hash families (per-trial random parameters, derived from the trial seed)
-------------------------------------------------------------------------
FAM_IDEAL  (0)  "ideal" stand-in for fully random hashing: a seeded 64-bit
                SplitMix64 mixer, h_j(x) = reduce(mix64(seed+GOLDEN*(2x+j))),
                reduce(z, r) = ((z>>32)*r)>>32  (no bias for power-of-two r).
                This is exactly the hashing used for the progress report.
FAM_TAB    (1)  simple tabulation (Patrascu & Thorup 2012): 32-bit key split
                into 4 bytes, h_j(x) = T_j0[b0] ^ T_j1[b1] ^ T_j2[b2] ^ T_j3[b3]
                with 8 independent tables of 256 random 64-bit words, then
                reduce to m/2.
FAM_LINEAR (2)  weak contrast family: h_j(x) = ((a_j x + b_j) mod p) mod (m/2),
                p = 2^31 - 1, a_j in [1,p), b_j in [0,p).  Keys must be < p.

Key sets
--------
KEYS_SEQ    (0) x = 0, 1, ..., n-1                (what the report used)
KEYS_RANDOM (1) x = perm31(i), i < n: a seeded pseudo-random bijection of
                [0, 2^31), so keys are distinct and "random-looking"
                (31-bit keys, so they are valid for all three families)
KEYS_CUBE   (2) the first n points of the cube [k]^3 (k = ceil(n^(1/3))),
                one coordinate per byte: x = c0 + 256 c1 + 65536 c2.  This is
                the kind of structured set that Patrascu & Thorup use to show
                simple tabulation can make cuckoo hashing fail with
                probability about n^(-1/3).

Contents
--------
* CuckooStash      readable pure-Python reference (single table, insert,
                   lookup, delete with stash re-insertion); used in tests
* simulate_trial   numba kernel: one static build with an unbounded stash ->
                   (S, kicks, E, maxwalk, C)
* run_trials       numba-parallel driver over many independent trials
* run_dynamic      numba-parallel insert/delete steady-state experiment with a
                   real stash of capacity s and rehashing
* clopper_pearson, kutzelnigg_c  helpers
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
P31 = (1 << 31) - 1

FAM_IDEAL, FAM_TAB, FAM_LINEAR = 0, 1, 2
FAMILY_NAMES = {FAM_IDEAL: "ideal", FAM_TAB: "tabulation", FAM_LINEAR: "linear"}
KEYS_SEQ, KEYS_RANDOM, KEYS_CUBE = 0, 1, 2
KEYSET_NAMES = {KEYS_SEQ: "seq", KEYS_RANDOM: "random", KEYS_CUBE: "cube"}


# ---------------------------------------------------------------------------
# Hashing: pure-Python versions (reference / tests)
# ---------------------------------------------------------------------------
def mix64_py(z: int) -> int:
    """SplitMix64 finalizer."""
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def reduce_py(z: int, r: int) -> int:
    return ((z >> 32) * r) >> 32


def hash_py(seed: int, x: int, j: int, r: int) -> int:
    """Ideal-family h_j(x) in {0..r-1} (j = 0 or 1), before the half offset."""
    return reduce_py(mix64_py(seed + GOLDEN * (2 * x + j)), r)


def cells_py(seed: int, x: int, m: int):
    """(h1(x), h2(x)) as cells of the single table A[0:m] (ideal family)."""
    half = m // 2
    return hash_py(seed, x, 0, half), half + hash_py(seed, x, 1, half)


def perm31_py(seed: int, i: int) -> int:
    """Seeded bijection of [0, 2^31) (xor-shift / odd-multiply rounds)."""
    M = (1 << 31) - 1
    k = mix64_py(seed ^ 0x5DEECE66D)
    x = i & M
    for r in range(3):
        kr = mix64_py(k + r)
        x ^= kr & M
        x = (x * ((kr >> 31) | 1)) & M
        x ^= x >> 15
        x = (x * 0x2C1B3C6D) & M
        x ^= x >> 12
    return x


# ---------------------------------------------------------------------------
# Hashing: numba versions
# ---------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _mix64(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def _reduce(z, r):
    return np.int64(((z >> np.uint64(32)) * np.uint64(r)) >> np.uint64(32))


@njit(cache=True, inline="always")
def _hash(seed, x, j, r):
    """Ideal-family hash in {0..r-1}; identical to the pre-refactor _hash."""
    z = _mix64(seed + np.uint64(GOLDEN) * np.uint64(2 * x + j))
    return _reduce(z, r)


@njit(cache=True)
def _perm31(seed, i):
    M = np.uint64(P31)
    k = _mix64(seed ^ np.uint64(0x5DEECE66D))
    x = np.uint64(i) & M
    for r in range(3):
        kr = _mix64(k + np.uint64(r))
        x ^= kr & M
        x = (x * ((kr >> np.uint64(31)) | np.uint64(1))) & M
        x ^= x >> np.uint64(15)
        x = (x * np.uint64(0x2C1B3C6D)) & M
        x ^= x >> np.uint64(12)
    return np.int64(x)


@njit(cache=True)
def make_keys(seed, n, keyset, keys):
    """Fill keys[0:n] according to the key set (see module docstring)."""
    if keyset == 0:
        for i in range(n):
            keys[i] = i
    elif keyset == 1:
        ks = _mix64(seed ^ np.uint64(0xA5A5A5A5A5A5A5A5))
        for i in range(n):
            keys[i] = _perm31(ks, i)
    else:
        k = 1
        while k * k * k < n:
            k += 1
        i = 0
        for c2 in range(k):
            for c1 in range(k):
                for c0 in range(k):
                    if i < n:
                        keys[i] = c0 + 256 * c1 + 65536 * c2
                        i += 1


@njit(cache=True)
def fill_hashes(seed, n, m, family, keys, h1buf, h2buf, tab):
    """h1buf[i] = h1(keys[i]) in [0,m/2), h2buf[i] = h2(keys[i]) in [m/2,m).
    `tab` is scratch of size 2*4*256 for tabulation."""
    half = m // 2
    if family == 0:
        for i in range(n):
            x = keys[i]
            h1buf[i] = _hash(seed, x, 0, half)
            h2buf[i] = half + _hash(seed, x, 1, half)
    elif family == 1:
        z = seed ^ np.uint64(0x1234567890ABCDEF)
        for t in range(2048):
            z += np.uint64(GOLDEN)
            tab[t] = _mix64(z)
        for i in range(n):
            x = np.uint64(keys[i])
            v1 = np.uint64(0)
            v2 = np.uint64(0)
            for c in range(4):
                b = np.int64((x >> np.uint64(8 * c)) & np.uint64(255))
                v1 ^= tab[c * 256 + b]
                v2 ^= tab[1024 + c * 256 + b]
            h1buf[i] = _reduce(v1, half)
            h2buf[i] = half + _reduce(v2, half)
    else:
        p = np.uint64(P31)
        z1 = _mix64(seed ^ np.uint64(0x0F0F0F0F0F0F0F0F))
        z2 = _mix64(z1 + np.uint64(GOLDEN))
        z3 = _mix64(z2 + np.uint64(GOLDEN))
        z4 = _mix64(z3 + np.uint64(GOLDEN))
        a1 = np.uint64(1) + z1 % (p - np.uint64(1))
        b1 = z2 % p
        a2 = np.uint64(1) + z3 % (p - np.uint64(1))
        b2 = z4 % p
        uh = np.uint64(half)
        for i in range(n):
            x = np.uint64(keys[i])
            h1buf[i] = np.int64(((a1 * x + b1) % p) % uh)
            h2buf[i] = half + np.int64(((a2 * x + b2) % p) % uh)


# ---------------------------------------------------------------------------
# Reference implementation (clear, slow; used in tests and for exposition)
# ---------------------------------------------------------------------------
class CuckooStash:
    """Single-table cuckoo hash set A[0:m] with displacement cap L and a
    stash of capacity s.

    h1 : key -> [0, m/2),  h2 : key -> [m/2, m)   (callables)
    """

    def __init__(self, m, s, L, h1, h2):
        assert m % 2 == 0
        self.m, self.s, self.L = m, s, L
        self.h1, self.h2 = h1, h2
        self.A = [None] * m
        self.stash: list = []
        self.kicks = 0          # total displacements so far

    def cells(self, x):
        c1, c2 = self.h1(x), self.h2(x)
        assert 0 <= c1 < self.m // 2 <= c2 < self.m
        return c1, c2

    def lookup(self, x) -> bool:
        """At most 2 + s probes."""
        c1, c2 = self.cells(x)
        return self.A[c1] == x or self.A[c2] == x or x in self.stash

    def _walk(self, x):
        """Algorithm 1 without the stash step: returns None if x (or whatever
        key ends up in hand) was placed, else the key left in hand after L
        displacements."""
        c1, c2 = self.cells(x)
        for c in (c1, c2):
            if self.A[c] is None:
                self.A[c] = x
                return None
        c = c1
        for _ in range(self.L):
            x, self.A[c] = self.A[c], x          # swap x <-> A[c]
            self.kicks += 1
            a, b = self.cells(x)
            c = a + b - c                        # other cell of the key in hand
            if self.A[c] is None:
                self.A[c] = x
                return None
        return x

    def insert(self, x) -> bool:
        """Insert x. Returns False iff the stash overflows (=> rehash needed).
        On False the key in hand is NOT stored; the caller must rehash."""
        if self.lookup(x):
            return True
        y = self._walk(x)
        if y is None:
            return True
        if len(self.stash) < self.s:
            self.stash.append(y)
            return True
        self.in_hand = y
        return False

    def delete(self, x, reinsert_stash=True) -> bool:
        """Remove x. If it freed a table cell, try to move stash keys back
        into the table (a failed try leaves a key -- maybe a different one --
        in the stash, so the stash never grows)."""
        c1, c2 = self.cells(x)
        if self.A[c1] == x:
            self.A[c1] = None
        elif self.A[c2] == x:
            self.A[c2] = None
        elif x in self.stash:
            self.stash.remove(x)
            return True
        else:
            return False
        if reinsert_stash:
            for _ in range(len(self.stash)):
                y = self.stash.pop(0)
                z = self._walk(y)
                if z is not None:
                    self.stash.append(z)
        return True


# ---------------------------------------------------------------------------
# Fast kernels
# ---------------------------------------------------------------------------
@njit(cache=True)
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True)
def build_table(h1buf, h2buf, n, m, L, A):
    """Insert keys 0..n-1 (by index; cells in h1buf/h2buf) into the single
    table A[0:m] with an unbounded stash.  Returns (S, kicks, maxwalk)."""
    for i in range(m):
        A[i] = -1
    S = 0
    kicks = 0
    maxwalk = 0
    for key in range(n):
        x = key
        if A[h1buf[x]] < 0:
            A[h1buf[x]] = x
            continue
        if A[h2buf[x]] < 0:
            A[h2buf[x]] = x
            continue
        placed = False
        c = h1buf[x]
        walk = 0
        while walk < L:
            y = A[c]
            A[c] = x
            x = y
            walk += 1
            c = h1buf[x] + h2buf[x] - c      # other cell of the key in hand
            if A[c] < 0:
                A[c] = x
                placed = True
                break
        kicks += walk
        if placed:
            if walk > maxwalk:
                maxwalk = walk
        else:
            S += 1  # key in hand goes to the stash
    return S, kicks, maxwalk


@njit(cache=True)
def graph_excess(h1buf, h2buf, n, m, parent, nedge):
    """Cuckoo graph on the m cells of A, one edge per key.  Returns
    (E, C): E = sum over components of max(0, keys - cells), the smallest
    stash that makes all keys fit; C = number of components with keys > cells."""
    for v in range(m):
        parent[v] = v
        nedge[v] = 0
    for x in range(n):
        a = _find(parent, h1buf[x])
        b = _find(parent, h2buf[x])
        if a != b:
            parent[b] = a
    for x in range(n):
        nedge[_find(parent, h1buf[x])] += 1
    for v in range(m):
        nedge[_find(parent, v)] -= 1
    excess = 0
    ncomp = 0
    for v in range(m):
        if parent[v] == v and nedge[v] > 0:
            excess += nedge[v]
            ncomp += 1
    return excess, ncomp


@njit(cache=True)
def simulate_trial(seed, n, m, L, family, keyset, keys, h1buf, h2buf, A,
                   parent, nedge, tab):
    """One static build (keys only inserted) with an unbounded stash.

    Returns (S, kicks, E, maxwalk, C):
      S       final stash size = max stash occupancy (no deletions), so a
              table with stash capacity s needs a rehash iff S > s;
      kicks   total displacements over the n insertions;
      E       cuckoo-graph excess (see graph_excess);
      maxwalk longest displacement walk of a successful insertion;
      C       number of components with more keys than cells.
    """
    make_keys(seed, n, keyset, keys)
    fill_hashes(seed, n, m, family, keys, h1buf, h2buf, tab)
    S, kicks, maxwalk = build_table(h1buf, h2buf, n, m, L, A)
    E, C = graph_excess(h1buf, h2buf, n, m, parent, nedge)
    return S, kicks, E, maxwalk, C


@njit(cache=True)
def trial_seed(base_seed, t):
    """Seed of global trial index t (same formula as before the refactor)."""
    return _mix64(np.uint64(base_seed) + np.uint64(t) * np.uint64(GOLDEN))


@njit(parallel=True, cache=True)
def run_trials(base_seed, trials, n, m, L, family=0, keyset=0, start=0):
    """Run trials t = start .. start+trials-1 in parallel.  Trial t uses seed
    mix64(base_seed + t*GOLDEN), so results do not depend on thread count or
    on how a run is split into batches.  Returns arrays S, K, E, W, C."""
    S = np.empty(trials, np.int64)
    K = np.empty(trials, np.int64)
    E = np.empty(trials, np.int64)
    W = np.empty(trials, np.int64)
    C = np.empty(trials, np.int64)
    nchunks = 64
    for c in prange(nchunks):
        keys = np.empty(n, np.int64)
        h1buf = np.empty(n, np.int64)
        h2buf = np.empty(n, np.int64)
        A = np.empty(m, np.int64)
        parent = np.empty(m, np.int64)
        nedge = np.empty(m, np.int64)
        tab = np.empty(2048, np.uint64)
        for t in range(c, trials, nchunks):
            sd = trial_seed(base_seed, start + t)
            a, b, e, w, cc = simulate_trial(sd, n, m, L, family, keyset, keys,
                                            h1buf, h2buf, A, parent, nedge, tab)
            S[t] = a
            K[t] = b
            E[t] = e
            W[t] = w
            C[t] = cc
    return S, K, E, W, C


# ---------------------------------------------------------------------------
# Dynamic (insert/delete) workload, ideal hashing, real stash of capacity s
# ---------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _cell(seed, x, j, half):
    if j == 0:
        return _hash(seed, x, 0, half)
    return half + _hash(seed, x, 1, half)


@njit(cache=True)
def _walk(seed, x, m, L, A):
    """Algorithm 1 without the stash step on the live table A (keys >= 0,
    empty = -1).  Returns (-1, kicks) if placed, else (key in hand, kicks)."""
    half = m // 2
    c1 = _cell(seed, x, 0, half)
    if A[c1] < 0:
        A[c1] = x
        return -1, 0
    c2 = _cell(seed, x, 1, half)
    if A[c2] < 0:
        A[c2] = x
        return -1, 0
    c = c1
    for k in range(L):
        y = A[c]
        A[c] = x
        x = y
        a = _cell(seed, x, 0, half)
        b = _cell(seed, x, 1, half)
        c = a + b - c
        if A[c] < 0:
            A[c] = x
            return -1, k + 1
    return x, L


@njit(cache=True)
def _rebuild(seed0, attempt, live, n, m, L, s, A, stash):
    """Rehash: pick fresh hash functions until all n live keys fit in table +
    stash.  Returns (new seed, number of failed builds, stash size, kicks)."""
    fails = 0
    kicks = 0
    while True:
        seed = _mix64(seed0 + np.uint64(attempt + fails + 1) * np.uint64(0xD1B54A32D192ED03))
        for i in range(m):
            A[i] = -1
        ns = 0
        ok = True
        for i in range(n):
            y, k = _walk(seed, live[i], m, L, A)
            kicks += k
            if y >= 0:
                if ns < s:
                    stash[ns] = y
                    ns += 1
                else:
                    ok = False
                    break
        if ok:
            return seed, fails, ns, kicks
        fails += 1


@njit(cache=True)
def dynamic_trial(seed0, m, n, L, s, ops, nsamp, reinsert, hist, series):
    """Fill to n = alpha*m keys, then `ops` rounds of (delete a uniformly
    random live key, insert a brand-new key).  A real stash of capacity s is
    used; when it overflows the whole table is rebuilt with new hash functions
    (a rehash).  hist[k] += number of rounds that end with k stashed keys;
    series[j] = stash size at the end of round j*ops//nsamp.
    Returns (rehashes during rounds, extra failed rebuilds, fill rehashes,
             kicks of new-key inserts, ok (1 if the final consistency check
             passes), stash keys moved back into the table, kicks spent on
             trying to move stash keys back after deletions)."""
    live = np.empty(n, np.int64)
    A = np.empty(m, np.int64)
    stash = np.empty(s + 1, np.int64)
    for i in range(n):
        live[i] = i
    nextkey = n
    attempt = 0
    # --- fill phase: build with key set 0..n-1 ---
    seed, fill_fail, ns, _k = _rebuild(seed0, -1, live, n, m, L, s, A, stash)
    attempt = fill_fail + 1
    half = m // 2
    rng = _mix64(seed0 ^ np.uint64(0xC0FFEE))
    rehash = 0
    extra = 0
    kicks = 0
    rkicks = 0
    unst = 0
    every = max(1, ops // nsamp)
    for op in range(ops):
        # delete a uniformly random live key
        rng = _mix64(rng + np.uint64(GOLDEN))
        idx = np.int64((rng >> np.uint64(11)) % np.uint64(n))
        x = live[idx]
        c1 = _cell(seed, x, 0, half)
        c2 = _cell(seed, x, 1, half)
        freed = True
        if A[c1] == x:
            A[c1] = -1
        elif A[c2] == x:
            A[c2] = -1
        else:
            freed = False
            for t in range(ns):
                if stash[t] == x:
                    stash[t] = stash[ns - 1]
                    ns -= 1
                    break
        if freed and reinsert and ns > 0:
            t = 0
            cnt = ns
            for _r in range(cnt):
                y = stash[t]
                z, k = _walk(seed, y, m, L, A)
                rkicks += k
                if z < 0:
                    stash[t] = stash[ns - 1]
                    ns -= 1
                    unst += 1
                else:
                    stash[t] = z
                    t += 1
        # insert a fresh key
        x = nextkey
        nextkey += 1
        live[idx] = x
        z, k = _walk(seed, x, m, L, A)
        kicks += k
        if z >= 0:
            if ns < s:
                stash[ns] = z
                ns += 1
            else:
                rehash += 1
                seed, f, ns, k2 = _rebuild(seed0, attempt, live, n, m, L, s, A, stash)
                attempt += f + 1
                extra += f
        hist[ns] += 1
        if op % every == 0 and op // every < series.shape[0]:
            series[op // every] = ns
    # end-of-run consistency check: every live key is in A[h1], A[h2] or the
    # stash, and the table + stash hold exactly n keys
    ok = 1
    stored = ns
    for i in range(m):
        if A[i] >= 0:
            stored += 1
    if stored != n:
        ok = 0
    for i in range(n):
        x = live[i]
        if A[_cell(seed, x, 0, half)] != x and A[_cell(seed, x, 1, half)] != x:
            found = False
            for t in range(ns):
                if stash[t] == x:
                    found = True
            if not found:
                ok = 0
    return rehash, extra, fill_fail, kicks, ok, unst, rkicks


@njit(parallel=True, cache=True)
def run_dynamic(base_seed, trials, m, n, L, s, ops, nsamp, reinsert=True):
    R = np.zeros(trials, np.int64)
    X = np.zeros(trials, np.int64)
    F = np.zeros(trials, np.int64)
    K = np.zeros(trials, np.int64)
    U = np.zeros(trials, np.int64)
    OK = np.zeros(trials, np.int64)
    RK = np.zeros(trials, np.int64)
    H = np.zeros((trials, s + 1), np.int64)
    SER = np.zeros((trials, nsamp), np.int64)
    for t in prange(trials):
        sd = trial_seed(base_seed, t)
        r, x, f, k, ok, u, rk = dynamic_trial(sd, m, n, L, s, ops, nsamp, reinsert,
                                          H[t], SER[t])
        R[t] = r
        X[t] = x
        F[t] = f
        K[t] = k
        U[t] = u
        OK[t] = ok
        RK[t] = rk
    return R, X, F, K, U, OK, RK, H, SER


# ---------------------------------------------------------------------------
# Theory / statistics helpers
# ---------------------------------------------------------------------------
def kutzelnigg_c(eps):
    """Kutzelnigg (2006), Thm 1: two tables of size m/2 each (= our single
    table of m cells), n = (1-eps) m/2 keys, i.e. eps = 1 - 2 alpha:
    Pr[cuckoo graph has a complex component] = c(eps)/(m/2) + O(1/m^2)."""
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
