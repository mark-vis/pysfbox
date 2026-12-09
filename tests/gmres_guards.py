"""Guards for the restarted GMRES of the matrix-free Newton-Krylov solver
(`newtonkrylov._gmres`), whose Krylov basis is a list of contiguous
vectors. Also run by tests/run_tests.py as the 'gmres_guards' case (~1 s).

    python tests/gmres_guards.py

1. Same algorithm: on small dense operators the package GMRES agrees with
   the former implementation (kept below as `_gmres_dense_basis`: the
   preallocated (n, restart+1) basis) in matvec count and, to round-off,
   in the solution and the reported residual -- a converging solve, full
   restart cycles, a happy breakdown (b in a 3-dimensional invariant
   subspace) and a singular operator (the pivot-scale break, also at the
   very first column).
2. Memory: the basis grows with the columns actually used, not with
   `restart`. A well-conditioned n = 200000 solve at restart 150 (~5
   matvecs) must peak far below the 151 basis vectors (242 MB) the
   preallocated basis took (tracemalloc sees NumPy's allocations).
"""
import os
import sys
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from pysfbox import newtonkrylov  # noqa: E402

FAILS = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
    if not ok:
        FAILS.append(what)


def _gmres_dense_basis(matvec, b, tol, restart, maxouter):
    """The implementation before 2 Dec 2026, verbatim except this docstring:
    the Krylov basis preallocated as a C-order (n, restart+1) array."""
    n = b.size
    bnorm = np.linalg.norm(b)
    if bnorm == 0.0:
        return np.zeros(n), 0.0
    x = np.zeros(n)
    for _ in range(maxouter):
        r = b - matvec(x)
        beta = np.linalg.norm(r)
        if beta / bnorm <= tol:
            return x, beta / bnorm
        m = restart
        Q = np.zeros((n, m + 1))
        H = np.zeros((m + 1, m))
        Q[:, 0] = r / beta
        cs = np.zeros(m)
        sn = np.zeros(m)
        e1 = np.zeros(m + 1)
        e1[0] = beta
        k = 0
        broke = False
        anorm = 0.0
        for k in range(m):
            w = matvec(Q[:, k])
            anorm = max(anorm, np.linalg.norm(w))
            for i in range(k + 1):
                H[i, k] = Q[:, i] @ w
                w = w - H[i, k] * Q[:, i]
            H[k + 1, k] = np.linalg.norm(w)
            if H[k + 1, k] > 1e-14:
                Q[:, k + 1] = w / H[k + 1, k]
            for i in range(k):
                t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
                H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                H[i, k] = t
            denom = np.hypot(H[k, k], H[k + 1, k])
            if not denom > 1e-12 * anorm:
                broke = True
                break
            cs[k] = H[k, k] / denom
            sn[k] = H[k + 1, k] / denom
            H[k, k] = cs[k] * H[k, k] + sn[k] * H[k + 1, k]
            H[k + 1, k] = 0.0
            e1[k + 1] = -sn[k] * e1[k]
            e1[k] = cs[k] * e1[k]
            if abs(e1[k + 1]) / bnorm <= tol:
                k += 1
                broke = True
                break
        if not broke:
            k = m
        y = np.zeros(k)
        for i in range(k - 1, -1, -1):
            y[i] = (e1[i] - H[i, i + 1:k] @ y[i + 1:k]) / H[i, i]
        x = x + Q[:, :k] @ y
    r = b - matvec(x)
    return x, np.linalg.norm(r) / bnorm


def _run(gmres, A, b, tol, restart, maxouter):
    count = [0]

    def matvec(v):
        count[0] += 1
        return A @ v
    x, rel = gmres(matvec, b, tol, restart, maxouter)
    return x, rel, count[0]


def same_algorithm():
    print("1. package GMRES == the former dense-basis GMRES")
    rng = np.random.default_rng(20261202)
    n = 300
    cases = {}
    # converging, nonsymmetric, well conditioned
    cases["converging (tol 1e-10)"] = (
        np.eye(n) + 0.3 * rng.standard_normal((n, n)) / np.sqrt(n),
        rng.standard_normal(n), 1e-10, 40, 5)
    # harder spectrum: several full restart cycles at restart 10
    A = np.diag(np.linspace(0.05, 3.0, n)) + 0.05 * rng.standard_normal(
        (n, n)) / np.sqrt(n)
    cases["full restart cycles (restart 10)"] = (
        A, rng.standard_normal(n), 1e-9, 10, 30)
    # happy breakdown: b in an invariant subspace of dimension 3
    D = np.diag(np.r_[1.0, 2.0, 3.0, np.linspace(4.0, 9.0, n - 3)])
    b = np.zeros(n)
    b[:3] = rng.standard_normal(3)
    cases["happy breakdown (3-dim subspace)"] = (D, b, 1e-14, 40, 2)
    # singular operator: a null direction stops the cycle at the pivot test
    S = np.eye(n)
    S[0, 0] = 0.0
    cases["singular operator (pivot break)"] = (
        S, rng.standard_normal(n), 1e-12, 40, 3)
    # break at the very first column (k = 0: empty update)
    cases["zero operator (break at k = 0)"] = (
        np.zeros((n, n)), rng.standard_normal(n), 1e-8, 40, 2)
    for name, (A, b, tol, restart, maxouter) in cases.items():
        x0, r0, c0 = _run(_gmres_dense_basis, A, b, tol, restart, maxouter)
        x1, r1, c1 = _run(newtonkrylov._gmres, A, b, tol, restart, maxouter)
        dx = np.max(np.abs(x1 - x0)) / max(np.max(np.abs(x0)), 1e-300)
        ok = (c1 == c0 and np.all(np.isfinite(x1)) and dx <= 1e-12
              and abs(r1 - r0) <= 1e-12 + 1e-8 * abs(r0))
        check(ok, f"{name}: matvecs {c1} vs {c0}, |dx|/|x| {dx:.1e}, "
                  f"rel. residual {r1:.2e} vs {r0:.2e}")


def basis_memory():
    print("2. Krylov basis memory scales with the used columns")
    n, restart = 200_000, 150
    rng = np.random.default_rng(7)
    d = 1.0 + 0.1 * rng.random(n)          # diagonal, well conditioned
    b = rng.standard_normal(n)
    count = [0]

    def matvec(v):
        count[0] += 1
        return d * v
    tracemalloc.start()
    x, rel = newtonkrylov._gmres(matvec, b, 1e-6, restart, 1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    vec = 8 * n
    ok = rel <= 1e-6 and peak <= 4 * (count[0] + 1) * vec + 1_000_000
    check(ok, f"n {n}, restart {restart}: {count[0]} matvecs, peak "
              f"{peak / 1e6:.1f} MB vs {(restart + 1) * vec / 1e6:.0f} MB "
              "for a preallocated basis")


if __name__ == "__main__":
    same_algorithm()
    basis_memory()
    if FAILS:
        print(f"{len(FAILS)} FAIL(s)")
        sys.exit(1)
    print("all GMRES guards pass")
