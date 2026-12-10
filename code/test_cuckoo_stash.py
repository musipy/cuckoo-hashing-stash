"""Tests for the single-table implementation (run: python -m pytest -q)."""
import numpy as np
import pytest

import cuckoo_stash as cs
from cuckoo_stash import (CuckooStash, cells_py, hash_py, mix64_py, perm31_py,
                          simulate_trial, run_trials, run_dynamic, trial_seed,
                          kutzelnigg_c, GOLDEN, P31)


def scratch(n, m):
    return dict(keys=np.empty(n, np.int64), h1buf=np.empty(n, np.int64),
                h2buf=np.empty(n, np.int64), A=np.empty(m, np.int64),
                parent=np.empty(m, np.int64), nedge=np.empty(m, np.int64),
                tab=np.empty(2048, np.uint64))


def kernel(seed, n, m, L, family=0, keyset=0):
    b = scratch(n, m)
    out = simulate_trial(np.uint64(seed), n, m, L, family, keyset, b["keys"],
                         b["h1buf"], b["h2buf"], b["A"], b["parent"],
                         b["nedge"], b["tab"])
    return out, b


# ---------------------------------------------------------------- reference
def test_kernel_matches_reference_class():
    rng = np.random.default_rng(1)
    for _ in range(300):
        m = int(rng.choice([32, 64, 128]))           # total cells
        n = int(rng.integers(m // 4, 3 * m // 4))     # includes overloaded cases
        L = int(rng.integers(4, 40))
        seed = int(rng.integers(0, 2**63))
        (S, K, E, W, C), _ = kernel(seed, n, m, L)
        tab = CuckooStash(m, s=10**9, L=L,
                          h1=lambda x: cells_py(seed, x, m)[0],
                          h2=lambda x: cells_py(seed, x, m)[1])
        for x in range(n):
            assert tab.insert(x)
        assert len(tab.stash) == S and tab.kicks == K
        assert sum(v is not None for v in tab.A) + len(tab.stash) == n
        assert all(tab.lookup(x) for x in range(n))
        assert not any(tab.lookup(x) for x in range(n, n + 50))
        assert 0 <= E <= S and C <= E      # E is the minimum possible stash


def test_single_array_halves():
    for fam in (0, 1, 2):
        for ks in (0, 1, 2):
            m, n = 1024, 400
            _, b = kernel(99 + fam, n, m, 100, fam, ks)
            assert (b["h1buf"] >= 0).all() and (b["h1buf"] < m // 2).all()
            assert (b["h2buf"] >= m // 2).all() and (b["h2buf"] < m).all()


# ------------------------------------------------- equivalence with old code
def test_bitwise_equal_to_old_two_table():
    """Same seeds: single table of m cells == old two tables of m/2 cells."""
    legacy = pytest.importorskip("old_two_table")
    for (m, a, L) in [(2048, 0.40, 500), (2048, 0.49, 50), (4096, 0.45, 100)]:
        n = int(round(a * m))
        S, K, E, W, C = run_trials(12345, 3000, n, m, L)
        S0, K0, E0, W0 = legacy.run_trials(12345, 3000, n, m // 2, L)
        assert (S == S0).all() and (K == K0).all()
        assert (E == E0).all() and (W == W0).all()


def test_batches_reproducible():
    n, m = 400, 1024
    S, K, E, W, C = run_trials(7, 1000, n, m, 100, 1, 1, 0)
    S1, K1, *_ = run_trials(7, 600, n, m, 100, 1, 1, 0)
    S2, K2, *_ = run_trials(7, 400, n, m, 100, 1, 1, 600)
    assert (np.concatenate([S1, S2]) == S).all()
    assert (np.concatenate([K1, K2]) == K).all()


# ------------------------------------------------------------------- excess
def _excess_py(h1, h2, m):
    parent = list(range(m))
    def f(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for a, b in zip(h1, h2):
        ra, rb = f(a), f(b)
        if ra != rb:
            parent[rb] = ra
    from collections import Counter
    E = Counter(f(a) for a in h1)
    V = Counter(f(v) for v in range(m))
    ex = [max(0, E[r] - V[r]) for r in V]
    return sum(ex), sum(e > 0 for e in ex)


def test_excess_matches_python():
    rng = np.random.default_rng(7)
    for _ in range(200):
        m = int(rng.choice([16, 32, 64])); n = int(rng.integers(m // 4, m))
        fam = int(rng.integers(0, 3)); ks = int(rng.integers(0, 3))
        seed = int(rng.integers(0, 2**63))
        out, b = kernel(seed, n, m, 30, fam, ks)
        assert (out[2], out[4]) == _excess_py(b["h1buf"][:n], b["h2buf"][:n], m)


def test_excess_pigeonhole():
    (S, K, E, W, C), _ = kernel(123, 40, 32, 50)
    assert E >= 40 - 32


# ----------------------------------------------------------- hash families
def test_ideal_hash_matches_python():
    seed, m, n = 2**40 + 17, 256, 100
    _, b = kernel(seed, n, m, 50, 0, 0)
    for x in range(n):
        assert (b["h1buf"][x], b["h2buf"][x]) == cells_py(seed, x, m)


def test_keysets():
    seed, n, m = 555, 3000, 8192
    _, b = kernel(seed, n, m, 50, 0, 1)
    ks = b["keys"][:n]
    assert len(set(ks.tolist())) == n and ks.max() < 2**31
    kseed = mix64_py(seed ^ 0xA5A5A5A5A5A5A5A5)
    assert ks.tolist() == [perm31_py(kseed, i) for i in range(n)]
    _, b = kernel(seed, n, m, 50, 0, 2)
    ks = b["keys"][:n]
    assert len(set(ks.tolist())) == n
    k = int(np.ceil(n ** (1 / 3) - 1e-9))
    assert all((x & 255) < k and ((x >> 8) & 255) < k and (x >> 16) < k for x in ks)


def test_tabulation_matches_python():
    seed, m, n = 31337, 512, 200
    _, b = kernel(seed, n, m, 50, 1, 1)
    z = (seed ^ 0x1234567890ABCDEF)
    T = []
    for _ in range(2048):
        z = (z + GOLDEN) & cs.MASK64
        T.append(mix64_py(z))
    for i in range(n):
        x = int(b["keys"][i]); v1 = v2 = 0
        for c in range(4):
            byte = (x >> (8 * c)) & 255
            v1 ^= T[c * 256 + byte]; v2 ^= T[1024 + c * 256 + byte]
        assert b["h1buf"][i] == cs.reduce_py(v1, m // 2)
        assert b["h2buf"][i] == m // 2 + cs.reduce_py(v2, m // 2)


def test_linear_matches_python():
    seed, m, n = 4242, 512, 200
    _, b = kernel(seed, n, m, 50, 2, 0)
    z1 = mix64_py(seed ^ 0x0F0F0F0F0F0F0F0F)
    z2 = mix64_py(z1 + GOLDEN); z3 = mix64_py(z2 + GOLDEN); z4 = mix64_py(z3 + GOLDEN)
    a1, b1, a2, b2 = 1 + z1 % (P31 - 1), z2 % P31, 1 + z3 % (P31 - 1), z4 % P31
    for x in range(n):
        assert b["h1buf"][x] == ((a1 * x + b1) % P31) % (m // 2)
        assert b["h2buf"][x] == m // 2 + ((a2 * x + b2) % P31) % (m // 2)


# ------------------------------------------------------------ dynamic case
def test_reference_insert_delete():
    rng = np.random.default_rng(3)
    for trial in range(30):
        m, s, L = 64, int(rng.integers(0, 4)), 20
        seed = int(rng.integers(0, 2**63))
        t = CuckooStash(m, s, L, lambda x: cells_py(seed, x, m)[0],
                        lambda x: cells_py(seed, x, m)[1])
        live, nxt = [], 0
        for _ in range(28):
            if not t.insert(nxt):
                break
            live.append(nxt); nxt += 1
        else:
            for _ in range(500):
                x = live.pop(int(rng.integers(len(live))))
                assert t.delete(x) and not t.lookup(x)
                assert len(t.stash) <= s
                if not t.insert(nxt):
                    break                      # would trigger a rehash
                live.append(nxt); nxt += 1
                assert all(t.lookup(y) for y in live)
                assert sum(v is not None for v in t.A) + len(t.stash) == len(live)


def test_dynamic_kernel_consistent():
    for s in (0, 1, 3):
        R, X, F, K, U, OK, RK, H, SER = run_dynamic(11, 16, 1024, 450, 100, s,
                                                5000, 50, True)
        assert (OK == 1).all()
        assert (H.sum(axis=1) == 5000).all()
        R2, *_ = run_dynamic(11, 16, 1024, 450, 100, s, 5000, 50, True)
        assert (R == R2).all()          # deterministic


def test_kutzelnigg_positive():
    assert kutzelnigg_c(0.2) > 0
