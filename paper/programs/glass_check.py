"""Finite checks for the paper "How long can local thermal matter keep a density of slow modes?".

Run:  python -I -B glass_check.py        (Python 3.8 or later, with numpy)

Most checks are computed by two engines that are written separately:
  engine A  numpy: symmetrized generators built from energy differences, full symmetric eigendecomposition;
  engine B  rate matrices built from Gibbs weights; spectral gaps by a plain-Python Cholesky factorization with
            inverse iteration, or the Jacobi method for small matrices; heat kernels by Taylor series with scaling and
            squaring; exact Fraction, integer and Decimal arithmetic where stated.
Shared or single computations: the engines share the model's inputs (the Hamiltonian, the rates, the skeleton and the
cells) and the routine n_sym that builds the cell projections P_c from a Gibbs law. In part [2] the frozen-cell gap
mu_* is estimated numerically by enumerating all exterior words; engine A compares the ordered eigenvalues, engine B
attempts a Cholesky factorization of D - mu_* N + 1e-9 I (a shifted numerical form check), and the inequality rows are
evaluated on engine A's values with engine B's values as a cross-check. The Metropolis gaps of part [1] and the
inequality "gap above (3.2)" use engine A only. In part [4] the illustrative bottleneck set, its boundary and the exact
Rayleigh quotient are computed once. The program does not check the results imported in the paper.
The program stops with an AssertionError if a check fails.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
from decimal import Decimal, getcontext  # noqa: E402
from fractions import Fraction  # noqa: E402
from operator import mul  # noqa: E402

import numpy as np  # noqa: E402

LOG2 = math.log(2.0)
OK = True


def check(cond, msg):
    global OK
    if not cond:
        OK = False
        raise AssertionError(msg)


def yes(cond):
    return "yes" if cond else "NO"


# ======================================================================================================== engines
# Binary configurations are integers; bit i is site i. For spins, bit 1 = +1. For East, bit 1 = occupied.

def engine_a_sym(n_sites, energy, beta, dyn, upd, constraint=None, rate=1.0):
    """Engine A: symmetrized nonnegative generator S = Pi^(1/2) D Pi^(-1/2) from energy differences.
    upd: list of sites that carry a clock. dyn: 'hb' (heat bath) or 'met' (Metropolis)."""
    N = 1 << n_sites
    E = np.array([energy(x) for x in range(N)], dtype=float)
    S = np.zeros((N, N))
    for x in range(N):
        for i in upd:
            if constraint is not None and not constraint(x, i):
                continue
            y = x ^ (1 << i)
            delta = E[y] - E[x]
            if dyn == "hb":
                r = rate / (1.0 + math.exp(beta * delta)) if beta * delta < 700 else 0.0
                off = rate / (2.0 * math.cosh(beta * delta / 2.0)) if abs(beta * delta) < 1400 else 0.0
            else:
                r = rate * min(1.0, math.exp(-beta * delta))
                off = rate * math.exp(-beta * abs(delta) / 2.0)
            S[x, x] += r
            S[x, y] -= off
    return S, E


def engine_a_pi(E, beta):
    w = np.exp(-beta * (E - E.min()))
    return w / w.sum()


def engine_b_rates(n_sites, energy, beta, dyn, upd, constraint=None, rate=1.0):
    """Engine B: jump rates from Gibbs weights. Returns (weights list, dict of rates {(x, y): r})."""
    N = 1 << n_sites
    energies = [energy(x) for x in range(N)]
    emin = min(energies)
    w = [math.exp(-beta * (e - emin)) for e in energies]
    rates = {}
    for x in range(N):
        for i in upd:
            if constraint is not None and not constraint(x, i):
                continue
            y = x ^ (1 << i)
            if dyn == "hb":
                r = rate * w[y] / (w[x] + w[y])
            else:
                r = rate * min(1.0, w[y] / w[x])
            rates[(x, y)] = r
    return w, rates


def engine_b_generator(N, rates):
    G = np.zeros((N, N))
    for (x, y), r in rates.items():
        G[x, y] += r
        G[x, x] -= r
    return G


def engine_b_sym_lists(N, w, rates, shift):
    """Symmetrized generator from weights, as Python lists, plus shift * u u^T with u = sqrt(pi)."""
    tot = sum(w)
    u = [math.sqrt(v / tot) for v in w]
    A = [[shift * u[i] * u[j] for j in range(N)] for i in range(N)]
    for (x, y), r in rates.items():
        A[x][x] += r
        A[x][y] -= r * math.sqrt(w[x] / w[y])
    return A


def cholesky_lists(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for j in range(n):
        Lj = L[j]
        s = A[j][j] - sum(v * v for v in Lj[:j])
        if s <= 0.0:
            raise ValueError("matrix not positive definite")
        d = math.sqrt(s)
        Lj[j] = d
        for i in range(j + 1, n):
            Li = L[i]
            Li[j] = (A[i][j] - sum(map(mul, Li[:j], Lj[:j]))) / d
    return L


def jacobi_eigvals(A, max_sweeps=80):
    """Eigenvalues of a small symmetric matrix by the cyclic Jacobi method (plain Python), ascending."""
    a = [row[:] for row in A]
    n = len(a)
    for sweep in range(max_sweeps):
        off = sum(a[i][j] * a[i][j] for i in range(n) for j in range(i + 1, n))
        if off == 0.0:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if apq == 0.0:
                    continue
                g = 100.0 * abs(apq)
                if sweep > 3 and abs(a[p][p]) + g == abs(a[p][p]) and abs(a[q][q]) + g == abs(a[q][q]):
                    a[p][q] = a[q][p] = 0.0
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = 1.0 / (abs(theta) + math.sqrt(theta * theta + 1.0))
                if theta < 0:
                    t = -t
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = a[q][p] = 0.0
    return sorted(a[i][i] for i in range(n))


def _orthonormalize(vecs):
    out = []
    for v in vecs:
        w = v[:]
        for _ in range(2):
            for u in out:
                c = sum(map(mul, u, w))
                w = [x - c * y for x, y in zip(w, u)]
        nw = math.sqrt(sum(x * x for x in w))
        out.append([x / nw for x in w])
    return out


def smallest_eig_lists(A, m=6, seed=7, iters=300, tol=1e-14):
    """Smallest eigenvalue of a symmetric positive definite matrix: Cholesky factorization, then block inverse
    iteration with Rayleigh-Ritz on a block of m vectors (Ritz values of A^{-1}, solved by plain-Python Jacobi)."""
    n = len(A)
    L = cholesky_lists(A)
    LT = [[L[k][i] for k in range(n)] for i in range(n)]

    def solve(x):
        y = [0.0] * n
        for i in range(n):
            y[i] = (x[i] - sum(map(mul, L[i][:i], y[:i]))) / L[i][i]
        z = [0.0] * n
        for i in range(n - 1, -1, -1):
            z[i] = (y[i] - sum(map(mul, LT[i][i + 1:], z[i + 1:]))) / L[i][i]
        return z
    rng = random.Random(seed)
    X = _orthonormalize([[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(m)])
    lam_old = None
    lam = None
    for it in range(iters):
        Y = [solve(x) for x in X]
        H = [[0.5 * (sum(map(mul, X[i], Y[j])) + sum(map(mul, X[j], Y[i]))) for j in range(m)] for i in range(m)]
        lam = 1.0 / jacobi_eigvals(H)[-1]
        X = _orthonormalize(Y)
        if lam_old is not None and it >= 4 and abs(lam - lam_old) <= tol * lam:
            break
        lam_old = lam
    return lam


def gap_b(N, w, rates):
    """Engine B spectral gap of an irreducible reversible generator. Small spaces: Jacobi on the symmetrized
    generator. Larger spaces: deflate the constant mode by a shift, then block inverse iteration."""
    if N <= 64:
        return jacobi_eigvals(engine_b_sym_lists(N, w, rates, 0.0))[1]
    shift = 1.0 + 2.0 * max(sum(r for (x, y), r in rates.items() if x == z) for z in range(N))
    return smallest_eig_lists(engine_b_sym_lists(N, w, rates, shift))


def expm_generator(G, t):
    """Engine B heat kernel exp(t G) by Taylor series with scaling and squaring."""
    A = t * G
    nrm = np.abs(A).sum(axis=1).max()
    m = max(0, int(math.ceil(math.log2(nrm / 0.25)))) if nrm > 0.25 else 0
    A = A / (2.0 ** m)
    E = np.eye(G.shape[0])
    term = np.eye(G.shape[0])
    for k in range(1, 40):
        term = term @ A / k
        E = E + term
    for _ in range(m):
        E = E @ E
    return E


def mutual_info(pi, K):
    Kc = np.clip(K, 0.0, None)
    J = pi[:, None] * Kc
    ratio = np.where(Kc > 0, Kc / pi[None, :], 1.0)
    return float(np.sum(J * np.log(ratio)))


def slope(xs, ys):
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    return sum((a - xm) * (b - ym) for a, b in zip(xs, ys)) / sum((a - xm) ** 2 for a in xs)


# ========================================================================================== [1] frozen Ising cells

def square_cell(a):
    """Cell a x a in Z^2: internal bonds, and exterior neighbour slots (site, slot index)."""
    sites = [(r, c) for r in range(a) for c in range(a)]
    idx = {s: k for k, s in enumerate(sites)}
    bonds = []
    ext = []
    for (r, c) in sites:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (r + dr, c + dc)
            if nb in idx:
                if idx[(r, c)] < idx[nb]:
                    bonds.append((idx[(r, c)], idx[nb]))
            else:
                ext.append(idx[(r, c)])
    return len(sites), bonds, ext


def ising_cell_energy(bonds, ext, word):
    """word: tuple of +-1 for the exterior slots, or None for the free cell."""
    def energy(x):
        s = [1 if (x >> i) & 1 else -1 for i in range(64)]
        e = -sum(s[i] * s[j] for i, j in bonds)
        if word is not None:
            e -= sum(s[i] * word[k] for k, i in enumerate(ext))
        return e
    return energy


def part1():
    print("[1] Frozen Ising cells, heat bath, unit clock per site (J0 = 8, b = 1)")
    betas = [1.5, 2.0, 2.5, 3.0]
    results = {}
    for a, analytic in ((2, 200), (3, 296)):
        v, bonds, ext = square_cell(a)
        N = 1 << v
        energy = ising_cell_energy(bonds, ext, None)
        ga, gb = [], []
        for beta in betas:
            S, _ = engine_a_sym(v, energy, beta, "hb", range(v))
            ga.append(float(np.linalg.eigvalsh(S)[1]))
            w, rates = engine_b_rates(v, energy, beta, "hb", range(v))
            gb.append(gap_b(N, w, rates))
        rel = max(abs(x - y) / x for x, y in zip(ga, gb))
        sa = slope(betas, [-math.log(g) for g in ga])
        sb = slope(betas, [-math.log(g) for g in gb])
        # analytic lower bound (5): gap >= delta e^{-12 b beta J0 l^{d-1}} / v, delta = e^{-beta J0}/q
        bound_ok = all(-math.log(g) <= math.log(v) + math.log(2) + 8 * beta + 12 * 8 * a * beta
                       for g, beta in zip(ga, betas))
        check(rel < 1e-4 and abs(sa - sb) < 1e-4 and bound_ok, "cell %d" % a)
        results[a] = (ga, gb, sa, sb, rel, analytic)
        print("    %dx%d free cell, gap at beta = 1.5, 2, 2.5, 3:" % (a, a))
        print("      A: " + "  ".join("%.6e" % x for x in ga))
        print("      B: " + "  ".join("%.6e" % x for x in gb))
        print("      fitted slope of log(1/gap): %.6f (A) %.6f (B); slope of bound (3.2): %d"
              % (sa, sb, analytic))
        print("      max relative difference A/B %.1e; every gap above (3.2) (A): %s"
              % (rel, yes(bound_ok)))
        if a == 2:
            # the total spin M satisfies D M = (1 - tanh 2 beta) M on the free 2x2 cell
            exact2 = all(abs(g - 2.0 / (1.0 + math.exp(4 * beta))) <= 1e-9 * g for g, beta in zip(ga, betas))
            check(exact2, "2x2 formula")
            print("      gap = 1 - tanh(2 beta) = 2/(1 + e^(4 beta)), the total-spin eigenvalue (A): %s"
                  % yes(exact2))
    # 2x2: every exterior word (8 exterior slots, 256 words) at each beta; the free cell attains the minimum
    v, bonds, ext = square_cell(2)
    N = 1 << v
    worst = 0.0
    free_min = True
    for beta in betas:
        S, _ = engine_a_sym(v, ising_cell_energy(bonds, ext, None), beta, "hb", range(v))
        gfree = float(np.linalg.eigvalsh(S)[1])
        for word in itertools.product((-1, 1), repeat=len(ext)):
            en = ising_cell_energy(bonds, ext, word)
            S, _ = engine_a_sym(v, en, beta, "hb", range(v))
            g1 = float(np.linalg.eigvalsh(S)[1])
            w, rates = engine_b_rates(v, en, beta, "hb", range(v))
            g2 = gap_b(N, w, rates)
            Sm, _ = engine_a_sym(v, en, beta, "met", range(v))
            gm = float(np.linalg.eigvalsh(Sm)[1])
            worst = max(worst, abs(g1 - g2) / g1)
            free_min = free_min and g1 >= gfree * (1 - 1e-9) and gm >= g1 * (1 - 1e-9)
    check(free_min and worst < 1e-6, "2x2 words")
    print("    2x2 cell, all 256 exterior words, beta = 1.5, 2, 2.5, 3 (1024 cases):")
    print("      gap >= free gap, and Metropolis gap >= heat-bath gap: %s" % yes(free_min))
    print("      max relative difference A/B %.1e" % worst)
    # 3x3: three exterior words at beta = 3
    v, bonds, ext = square_cell(3)
    N = 1 << v
    gfree = results[3][0][-1]
    words = {"all plus": tuple([1] * 12), "alternating": tuple((-1) ** k for k in range(12)),
             "half plus": tuple([1] * 6 + [-1] * 6)}
    line = []
    ok3 = True
    for name, word in words.items():
        en = ising_cell_energy(bonds, ext, word)
        S, _ = engine_a_sym(v, en, 3.0, "hb", range(v))
        g1 = float(np.linalg.eigvalsh(S)[1])
        w, rates = engine_b_rates(v, en, 3.0, "hb", range(v))
        g2 = gap_b(N, w, rates)
        ok3 = ok3 and g1 >= gfree and abs(g1 - g2) / g1 < 1e-4
        line.append("%s %.3e" % (name, g1))
    check(ok3, "3x3 words")
    print("    3x3 cell at beta = 3, gap with exterior words (A):")
    print("      " + ", ".join(line))
    print("      all >= free gap, A and B agree to 1e-4: %s" % yes(ok3))


# ============================================================================================ [2] whole tori

def torus_sites(dims):
    return list(itertools.product(*[range(L) for L in dims]))


def torus_bonds(dims):
    sites = torus_sites(dims)
    idx = {s: k for k, s in enumerate(sites)}
    bonds = set()
    for s in sites:
        for j, L in enumerate(dims):
            if L < 2:
                continue
            t = list(s)
            t[j] = (t[j] + 1) % L
            a, b = idx[s], idx[tuple(t)]
            bonds.add((min(a, b), max(a, b)))
    return sites, idx, sorted(bonds)


def skeleton(dims, ell, b):
    """Cut every axis of length > ell into ceil(L/ell) intervals (ell, ..., ell, remainder); mark the leading b
    sites of each interval. Returns (skeleton sites, list of cells as lists of site indices)."""
    sites = torus_sites(dims)
    marked_axis = []
    interval_of = []
    for L in dims:
        if L <= ell:
            marked_axis.append(set())
            interval_of.append([0] * L)
            continue
        m = -(-L // ell)
        lengths = [ell] * (m - 1) + [L - ell * (m - 1)]
        pos, marks, iv = 0, set(), []
        for k, length in enumerate(lengths):
            for p in range(length):
                if p < b:
                    marks.add(pos + p)
                iv.append(k)
            pos += length
        marked_axis.append(marks)
        interval_of.append(iv)
    S = [k for k, s in enumerate(sites) if any(s[j] in marked_axis[j] for j in range(len(dims)))]
    cells = {}
    for k, s in enumerate(sites):
        if k in S:
            continue
        key = tuple(interval_of[j][s[j]] for j in range(len(dims)))
        cells.setdefault(key, []).append(k)
    return S, list(cells.values())


def cell_frozen_gaps(n, energy, beta, dyn, cell, alpha_rate):
    """Frozen-cell gaps of the single-site generator, estimated numerically over every exterior word: engines A and B."""
    outside = [i for i in range(n) if i not in cell]
    v = len(cell)
    gmin_a = gmin_b = float("inf")
    for word in range(1 << len(outside)):
        base = 0
        for k, i in enumerate(outside):
            if (word >> k) & 1:
                base |= 1 << i

        def en(xc, base=base):
            x = base
            for k, i in enumerate(cell):
                if (xc >> k) & 1:
                    x |= 1 << i
            return energy(x)
        S, _ = engine_a_sym(v, en, beta, dyn, range(v), rate=alpha_rate)
        gmin_a = min(gmin_a, float(np.linalg.eigvalsh(S)[1]))
        w, rates = engine_b_rates(v, en, beta, dyn, range(v), rate=alpha_rate)
        gmin_b = min(gmin_b, gap_b(1 << v, w, rates))
    return gmin_a, gmin_b


def n_sym(n, pi, S_sites, cells):
    """Symmetrized N = sum_c (I - P_c), P_c = conditional expectation given the configuration outside c."""
    N = 1 << n
    M = np.zeros((N, N))
    for cell in cells:
        mask = 0
        for i in cell:
            mask |= 1 << i
        groups = {}
        for x in range(N):
            groups.setdefault(x & ~mask, []).append(x)
        P = np.zeros((N, N))
        for key, xs in groups.items():
            tot = sum(pi[x] for x in xs)
            for x in xs:
                for y in xs:
                    P[x, y] = math.sqrt(pi[x] * pi[y]) / tot
        M += np.eye(N) - P
    return M


def n_spectrum(S_sites, cells):
    vals = []
    for r in range(len(cells) + 1):
        for A in itertools.combinations(range(len(cells)), r):
            mult = 2 ** len(S_sites)
            for c in A:
                mult *= 2 ** len(cells[c]) - 1
            vals += [float(r)] * mult
    return sorted(vals)


def theorem_a_rhs(s, beta, J0, b, d, q, alpha):
    CB = 2 * d * b * math.log(q) + 1
    x = 2 * CB / s
    return 12 * b * J0 * beta * x ** (d - 1) + beta * J0 + 2 * d * math.log(x) + math.log(q * math.log(q) / alpha)


def part2():
    print("[2] Whole tori: trace bound (3.7), information (3.8), volume (3.9), ceiling (2.2)")
    systems = [
        ("paramagnet ring, heat bath", (6,), 0.0, "hb", 2, "para"),
        ("Ising 2x4, heat bath", (2, 4), 1.0, "hb", 2, "ising"),
        ("Ising 2x4, Metropolis", (2, 4), 1.0, "met", 2, "ising"),
        ("Ising 2x5, heat bath", (2, 5), 2.0, "hb", 3, "ising"),
    ]
    times = [0.25, 1.0, 4.0, 16.0, 64.0]
    for name, dims, beta, dyn, ell, kind in systems:
        d = len(dims)
        b = 1
        sites, idx, bonds = torus_bonds(dims)
        n = len(sites)
        if kind == "para":
            bonds = []

        def energy(x, bonds=bonds):
            return -sum((1 if (x >> i) & 1 else -1) * (1 if (x >> j) & 1 else -1) for i, j in bonds)
        deg = [0] * n
        for i, j in bonds:
            deg[i] += 1
            deg[j] += 1
        J0 = 2 * max(deg)
        alpha = 1.0
        S_sites, cells = skeleton(dims, ell, b)
        N = 1 << n
        # engine A
        SD, E = engine_a_sym(n, energy, beta, dyn, range(n))
        pi = engine_a_pi(E, beta)
        lam, V = np.linalg.eigh(SD)
        lam = np.clip(lam, 0.0, None)
        SN = n_sym(n, pi, S_sites, cells)
        nu = np.linalg.eigvalsh(SN)
        nu_exact = n_spectrum(S_sites, cells)
        spec_ok = np.allclose(np.sort(nu), nu_exact, atol=1e-9)
        mu_a = mu_b = float("inf")
        for cell in cells:
            ga, gb = cell_frozen_gaps(n, energy, beta, dyn, cell, 1.0)
            mu_a, mu_b = min(mu_a, ga), min(mu_b, gb)
        mu = mu_a
        dom_a = bool(np.all(lam >= mu * np.sort(nu) - 1e-10))
        # engine B
        w, rates = engine_b_rates(n, energy, beta, dyn, range(n))
        G = engine_b_generator(N, rates)
        wt = np.array(w) / sum(w)
        sq = np.sqrt(wt)
        SB = -(sq[:, None] * G) / sq[None, :]
        SB = (SB + SB.T) / 2.0
        SNB = n_sym(n, wt, S_sites, cells)
        try:
            np.linalg.cholesky(SB - mu_b * SNB + 1e-9 * np.eye(N))
            dom_b = True
        except np.linalg.LinAlgError:
            dom_b = False
        # analytic comparison constant mu_l of (6)
        delta = math.exp(-beta * J0) / 2.0
        mu_l = alpha * delta * ell ** (-d) * math.exp(-12 * b * beta * J0 * ell ** (d - 1))
        rows_ok = True
        disc = 0.0
        thmA_ok = True
        report = None
        zmodes = int(np.sum(lam < 1e-12))
        pos = lam[lam >= 1e-12]

        def logtr(u):
            return math.log(zmodes) + math.log1p(float(np.sum(np.exp(-u * pos))) / zmodes)
        for t in times:
            trA = float(np.sum(np.exp(-t * lam)))
            tr2A = float(np.sum(np.exp(-2 * t * lam)))
            KA = (V * np.exp(-t * lam)) @ V.T
            KA = KA * (np.sqrt(pi)[None, :] / np.sqrt(pi)[:, None])
            IA = mutual_info(pi, KA)
            KB = expm_generator(G, t)
            trB = float(np.trace(KB))
            hsB = float(np.sum(wt[:, None] * KB ** 2 / wt[None, :]))
            IB = mutual_info(wt, KB)
            disc = max(disc, abs(math.log(trA) - math.log(trB)), abs(math.log(tr2A) - math.log(hsB)), abs(IA - IB))
            block2 = len(S_sites) * LOG2 + sum(math.log1p((2 ** len(c) - 1) * math.exp(-2 * t * mu)) for c in cells)
            blockl = len(S_sites) * LOG2 + sum(math.log1p((2 ** len(c) - 1) * math.exp(-2 * t * mu_l)) for c in cells)
            M = ell ** d
            vw = len(S_sites) / n * LOG2 + (n - len(S_sites)) / (n * M) * (2 ** M - 1) * math.exp(-2 * t * mu)
            sBK2 = logtr(2 * t) / n
            rows_ok = rows_ok and IA <= logtr(2 * t) + 1e-9 and logtr(2 * t) <= block2 + 1e-9 \
                and block2 <= blockl + 1e-9 and sBK2 <= vw + 1e-9
            s = logtr(t) / n
            seq = IA / n
            thmA_ok = thmA_ok and math.log(t) < theorem_a_rhs(s, beta, J0, b, d, 2, alpha)
            if seq > 0:
                thmA_ok = thmA_ok and math.log(2 * t) < theorem_a_rhs(seq, beta, J0, b, d, 2, alpha)
            if t == 1.0:
                report = (IA, math.log(tr2A), block2)
        zero = int(np.sum(lam < 1e-12))
        first = float(min(x for x in lam if x >= 1e-12))
        check(spec_ok and dom_a and dom_b and rows_ok and thmA_ok and disc < 1e-8 and mu_a >= mu_l
              and abs(mu_a - mu_b) < 1e-9, name)
        print("    %s, beta = %g, l = %d:" % (name, beta, ell))
        print("      n = %d, |S| = %d, cells of %s sites, J0 = %d, zero modes %d"
              % (n, len(S_sites), " and ".join(str(len(c)) for c in cells), J0, zero))
        print("      least positive eigenvalue of D %.4e; mu_* = %.6f (A) %.6f (B)" % (first, mu_a, mu_b))
        print("      mu_l of (3.5) = %.1e <= mu_*: %s" % (mu_l, yes(mu_a >= mu_l)))
        print("      t = 1: I(X0;X1) = %.6f <= log tr K_2 = %.6f <= (3.7) = %.6f" % report)
        print("      spectrum of N as counted: %s; lambda_j(D) >= mu_* lambda_j(N) for all j (A): %s"
              % (yes(spec_ok), yes(dom_a)))
        print("      shifted form check, Cholesky of D - mu_* N + 1e-9 I (B): %s" % yes(dom_b))
        print("      t = 1/4,1,4,16,64: (3.7), (3.8), (3.9), (2.2) hold (A): %s; A/B %.1e"
              % (yes(rows_ok and thmA_ok), disc))


# ============================================================================================ [3] slow refresh

def part3():
    print("[3] Slow refresh (one fair spin, H = 0, refresh rate eps): the rate comparison is needed")
    for eps in (1e-1, 1e-3, 1e-6):
        t = 1.0 / eps
        # engine A: eigenvalues of D = eps (I - G) for one fair spin
        D = eps * np.array([[0.5, -0.5], [-0.5, 0.5]])
        sA = math.log(float(np.sum(np.exp(-t * np.linalg.eigvalsh(D)))))
        # engine B: Taylor exponential of the rate matrix
        sB = math.log(float(np.trace(expm_generator(-D, t))))
        rhs1 = theorem_a_rhs(sA, 0.0, 0.0, 1, 1, 2, 1.0)
        rhse = theorem_a_rhs(sA, 0.0, 0.0, 1, 1, 2, eps)
        check(abs(sA - sB) < 1e-10 and abs(sA - math.log1p(math.exp(-1))) < 1e-10 and math.log(t) < rhse, "refresh")
        print("    eps = %.0e: s_BK(1/eps) = %.6f (A) %.6f (B); log t = %5.2f;"
              % (eps, sA, sB, math.log(t)))
        print("      right side of (2.2) with alpha = 1: %.2f, with alpha = eps: %.2f" % (rhs1, rhse))


# ==================================================================================================== [4] East

def east_constraint_forced(x, i):
    return i == 0 or ((x >> (i - 1)) & 1) == 0


def east_energy(x, L):
    return L - bin(x & ((1 << L) - 1)).count("1")  # number of vacancies


def reachable(L, k):
    full = (1 << L) - 1
    seen = {full}
    stack = [full]
    while stack:
        x = stack.pop()
        for i in range(L):
            if east_constraint_forced(x, i):
                y = x ^ (1 << i)
                if L - bin(y).count("1") <= k and y not in seen:
                    seen.add(y)
                    stack.append(y)
    return seen


def east_block(k, qv, with_gap):
    L = 2 ** k
    full = (1 << L) - 1
    V = reachable(L, k)
    rightmost_only = full ^ (1 << (L - 1))
    bd = set()
    for x in V:
        for i in range(L):
            if east_constraint_forced(x, i):
                y = x ^ (1 << i)
                if y not in V:
                    bd.add(y)
    vac = sorted({L - bin(y).count("1") for y in bd})
    # exact Rayleigh quotient of 1_A, A = complement of V (computed once, in Fractions)
    q = qv
    p = 1 - q
    table = [q ** nv * p ** (L - nv) for nv in range(L + 1)]

    def prob(x):
        return table[L - bin(x).count("1")]
    flow = Fraction(0)
    for x in V:
        for i in range(L):
            if east_constraint_forced(x, i):
                y = x ^ (1 << i)
                if y not in V:
                    flow += prob(x) * (p if (x >> i) & 1 == 0 else q)
    piV = sum(prob(x) for x in V)
    piA = 1 - piV
    R = flow / (piA * piV)
    # the probability conditions used in the proof of Lemma 6.1: q L <= 1/2, and the two words
    words = q * L <= Fraction(1, 2) and prob(rightmost_only) >= q / 2 and prob(full) >= Fraction(1, 2)
    res = {"L": L, "k": k, "outside": rightmost_only not in V, "bd": len(bd), "vac": vac,
           "R": R, "masses": words and piA >= q / 2 and piV >= Fraction(1, 2)}
    if with_gap:
        beta = math.log(float(p / q))
        en = (lambda x, L=L: east_energy(x, L))
        S, _ = engine_a_sym(L, en, beta, "hb", range(L), constraint=east_constraint_forced)
        ga = float(np.linalg.eigvalsh(S)[1])
        w, rates = engine_b_rates(L, en, beta, "hb", range(L), constraint=east_constraint_forced)
        gb = gap_b(1 << L, w, rates)
        # engine A float Rayleigh quotient
        res.update(ga=ga, gb=gb)
    return res


def ring_forced_traces(n, blk, qv, times):
    beta = math.log((1 - qv) / qv)
    en = (lambda x: east_energy(x, n))

    def ring_c(x, i):
        return ((x >> ((i - 1) % n)) & 1) == 0
    firsts = set(range(0, n, blk))

    def forced_c(x, i):
        return i in firsts or ((x >> (i - 1)) & 1) == 0
    Sr, _ = engine_a_sym(n, en, beta, "hb", range(n), constraint=ring_c)
    Sf, _ = engine_a_sym(n, en, beta, "hb", range(n), constraint=forced_c)
    lr = np.clip(np.linalg.eigvalsh(Sr), 0, None)
    lf = np.clip(np.linalg.eigvalsh(Sf), 0, None)
    dom = bool(np.all(lf >= lr - 1e-10))
    zero = int(np.sum(lr < 1e-12))
    full = (1 << n) - 1
    isolated = bool(np.all(Sr[full] == 0) and np.all(Sr[:, full] == 0))
    _, rr = engine_b_rates(n, en, beta, "hb", range(n), constraint=ring_c)
    _, rf = engine_b_rates(n, en, beta, "hb", range(n), constraint=forced_c)
    Gr = engine_b_generator(1 << n, rr)
    Gf = engine_b_generator(1 << n, rf)
    blocks = [list(range(s, min(s + blk, n))) for s in range(0, n, blk)]
    ok = dom and isolated and zero == 2
    disc = 0.0
    for t in times:
        trA = float(np.sum(np.exp(-t * lr)))
        trfA = float(np.sum(np.exp(-t * lf)))
        trB = float(np.trace(expm_generator(Gr, t)))
        trfB = float(np.trace(expm_generator(Gf, t)))
        prod = 1.0
        for bl in blocks:
            Lb = len(bl)
            _, rbl = engine_b_rates(Lb, (lambda x, Lb=Lb: east_energy(x, Lb)), beta, "hb", range(Lb),
                                    constraint=east_constraint_forced)
            prod *= float(np.trace(expm_generator(engine_b_generator(1 << Lb, rbl), t)))
        disc = max(disc, abs(trA - trB) / trA, abs(trfA - trfB) / trfA, abs(trfB - prod) / prod)
        ok = ok and trA >= trfA * (1 - 1e-12)
    return ok, dom, zero, isolated, disc


def part4():
    print("[4] East model: forced blocks, ring comparison, and the separation (Theorem D)")
    print("    forced blocks of length 2^k; illustrative bottleneck V^c, V = words reachable with <= k")
    print("    vacancies (not the set of Lemma 6.1, whose set and count are imported, not checked here)")
    print("      k  q        |bd|  vac   gap (A)    gap (B)    Rayleigh   ok")
    for k, qv, with_gap in ((1, Fraction(1, 4), True), (1, Fraction(1, 16), True), (2, Fraction(1, 8), True),
                            (2, Fraction(1, 32), True), (3, Fraction(1, 16), True), (3, Fraction(1, 64), True),
                            (4, Fraction(1, 32), False), (4, Fraction(1, 128), False), (5, Fraction(1, 64), False)):
        r = east_block(k, qv, with_gap)
        ok = r["outside"] and r["vac"] == [k + 1] and r["masses"]
        g = "   %-9s  %-9s" % ("-", "-")
        if with_gap:
            ok = ok and abs(r["ga"] - r["gb"]) <= 1e-9 * r["ga"] and r["ga"] <= float(r["R"]) * (1 + 1e-12)
            g = "   %.3e  %.3e" % (r["ga"], r["gb"])
        check(ok, "east block %d" % k)
        print("      %d  %-7s %5d  %3d%s  %.3e  %s"
              % (k, qv, r["bd"], r["vac"][0], g, float(r["R"]), yes(ok)))
    for n, blk in ((8, 4), (8, 2)):
        ok, dom, zero, iso, disc = ring_forced_traces(n, blk, 0.2, [1.0, 4.0, 16.0, 64.0])
        check(ok and disc < 1e-9, "ring")
        print("    ring n = %d, blocks of %d, q = 0.2:" % (n, blk))
        print("      forced eigenvalues >= ring eigenvalues: %s; two zero modes, frozen word isolated: %s"
              % (yes(dom), yes(zero == 2 and iso)))
        print("      tr ring >= tr forced = product of blocks, t = 1,4,16,64: %s; A/B %.1e"
              % (yes(ok), disc))
    # Lemma 6.1: lambda <= 4 L q^(k-1) Z with Z <= 2^(3(k+1)+C(k,2))/k!, against 1/t_beta = 2^(-b*^2/3).
    # Exact, at integer b*: engine A with the exact q = 1/(1+2^b*), as one integer inequality after cubing;
    # engine B with q <= 2^-b* and integer exponents.
    exact_a = exact_b = True
    marg_a = marg_b = float("inf")
    arg_a = None
    for B in range(64, 401):
        k = B - 1
        e1 = 2 + k + 3 * (k + 1) + k * (k - 1) // 2          # log2 of 4 L 2^(3(k+1)+C(k,2))
        lhs = 2 ** (3 * e1 + B * B)
        rhs = math.factorial(k) ** 3 * (1 + 2 ** B) ** (3 * (k - 1))
        exact_a = exact_a and lhs <= rhs
        m_a = (math.log2(rhs) - math.log2(lhs)) / 3
        if m_a < marg_a:
            marg_a, arg_a = m_a, B
        e2 = 3 * (e1 - B * (k - 1)) + B * B                   # log2 of (bound with q = 2^-b*)^3 2^(b*^2)
        f3 = math.factorial(k) ** 3
        exact_b = exact_b and (e2 <= 0 or (1 << e2) <= f3)
        marg_b = min(marg_b, (3 * math.log2(math.factorial(k)) - e2) / 3)
    # real b* on a grid, with q <= 2^-b*: the bound, the middle term -b*^2/2 + 9b*/2 + 2 - log2 k!, and -b*^2/3;
    # engine A in floating point, engine B in 50-digit decimals
    getcontext().prec = 50
    ln2 = Decimal(2).ln()
    lfact = {}
    viol_a = viol_b = 0
    marg_g = float("inf")
    for i in range(0, 33601):
        b = 64.0 + i / 100.0
        k = math.floor(b) - 1
        val = 2 + k - b * (k - 1) + 3 * (k + 1) + k * (k - 1) / 2 - math.lgamma(k + 1) / LOG2
        mid = -b * b / 2 + 4.5 * b + 2 - math.lgamma(k + 1) / LOG2
        if not (val <= mid + 1e-9 and mid <= -b * b / 3):
            viol_a += 1
        marg_g = min(marg_g, -b * b / 3 - val)
        bD = Decimal(6400 + i) / 100
        if k not in lfact:
            lfact[k] = Decimal(math.factorial(k)).ln() / ln2
        valD = 2 + k - bD * (k - 1) + 3 * (k + 1) + Decimal(k * (k - 1)) / 2 - lfact[k]
        midD = -bD * bD / 2 + Decimal("4.5") * bD + 2 - lfact[k]
        if not (valD <= midD and midD <= -bD * bD / 3):
            viol_b += 1
    check(exact_a and exact_b and viol_a == 0 and viol_b == 0 and abs(marg_a - marg_b) < 1e-6 and arg_a == 64,
          "exponent")
    print("    Lemma 6.1: log2(4 L q^(k-1) 2^(3(k+1)+C(k,2))/k!) <= -b*^2/3")
    print("      exact, every integer b* = 64..400: q = 1/(1+2^b*) (A): %s; q <= 2^-b* (B): %s"
          % (yes(exact_a), yes(exact_b)))
    print("      least margin %.1f bits (A) %.1f bits (B), at b* = 64" % (marg_a, marg_b))
    print("      real b* = 64..400, step 0.01, through -b*^2/2 + 9b*/2 + 2 - log2 k!:")
    print("      violations %d (A, floating point) %d (B, 50 digits); least margin %.1f bits"
          % (viol_a, viol_b, marg_g))
    # numbers at b* = 64, engine A: floats; engine B: 50-digit Decimal
    bstar = 64
    beta = bstar * LOG2
    k = bstar - 1
    CB = 2 * LOG2 + 1
    logt = beta * beta / (3 * LOG2)
    east = math.log(math.log1p(math.exp(-1))) - k * LOG2
    ceil = math.log(2 * CB) - (logt - 13 * beta - math.log(2 * LOG2)) / 2
    getcontext().prec = 50
    ln2 = Decimal(2).ln()
    betaD = bstar * ln2
    CBD = 2 * ln2 + 1
    logtD = betaD * betaD / (3 * ln2)
    eastD = (1 + (-Decimal(1)).exp()).ln().ln() - k * ln2
    ceilD = (2 * CBD).ln() - (logtD - 13 * betaD - (2 * ln2).ln()) / 2
    check(abs(Decimal(repr(east)) - eastD) < Decimal("1e-9") and abs(Decimal(repr(ceil)) - ceilD) < Decimal("1e-9")
          and east > ceil, "numbers")
    print("    b* = 64: beta = %.4f, log t_beta = %.2f" % (beta, logt))
    print("      East, log s_BK(t_beta) >= %.4f (A) %.4f (B)" % (east, float(eastD)))
    print("      Theorem A, d = 1, b = 1, J0 = 1, q = 2, alpha = 1: log s < %.4f (A) %.4f (B)"
          % (ceil, float(ceilD)))


# ========================================================================================= [5] module identities

def part5():
    print("[5] Check register and its weight (Lemma B.4), exact rational arithmetic")
    ok = True
    for r in (Fraction(2), Fraction(3), Fraction(7, 2)):
        for m in range(13):
            s = [-1] * m + [1] * (12 - m)
            brute = Fraction(0)
            for a in itertools.product((-1, 1), repeat=12):
                if math.prod(a) != 1:
                    continue
                e = sum(x * y for x, y in zip(a, s))
                brute += r ** e if e >= 0 else 1 / r ** (-e)
            closed = ((r + 1 / r) ** 12 + math.prod(s) * (r - 1 / r) ** 12) / 2
            ok = ok and brute == closed
    check(ok, "check identity")
    print("    sum over the 2^11 even assignments = [(r+1/r)^12 + (prod s)(r-1/r)^12]/2")
    print("      at r = 2, 3, 7/2 and all 13 sign classes (A: enumeration, B: closed form): %s" % yes(ok))
    worst_a = Fraction(0)
    worst_b = 0.0
    ok = True
    for i in range(1, 2001):
        r = 1 + Fraction(i, 100)
        th = (r * r - 1) / (r * r + 1)
        lam = (1 - th ** 12) / (1 + th ** 12)
        ratio = lam / (24 / (r * r))
        ok = ok and ratio <= 1
        worst_a = max(worst_a, ratio)
        x = math.log(float(r))
        lamf = (1 - math.tanh(x) ** 12) / (1 + math.tanh(x) ** 12)
        worst_b = max(worst_b, lamf / (24 * math.exp(-2 * x)))
    check(ok and abs(float(worst_a) - worst_b) < 1e-12, "lambda bound")
    print("    lambda = (1 - tanh^12 x)/(1 + tanh^12 x) <= 24 e^(-2x) at e^x = 1.01..21: %s" % yes(ok))
    print("      largest ratio %.6f (A, exact) %.6f (B, floating point)" % (float(worst_a), worst_b))


def main():
    print("Finite checks for the paper on how long local thermal matter keeps slow modes")
    print("=" * 84)
    part1()
    part2()
    part3()
    part4()
    part5()
    print("=" * 84)
    print("All checks passed." if OK else "SOME CHECK FAILED")


if __name__ == "__main__":
    main()
