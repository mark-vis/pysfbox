"""Guard for the identity-row skip in SFNewton.updatpos (9 Dec 2026).

updatpos skips a row when w[I] == v[I] == 0: the C arithmetic is then the
identity. This script keeps the former loop verbatim (no skip) and checks
that the package's updatpos gives the SAME factors, w and v (array_equal
with NaN positions: value-equal; a skipped row may keep a -0.0 that the C
arithmetic would turn into +0.0) on
  1. random LDL factors with w/v carrying scattered and long runs of exact
     zeros (also zero in only one of w/v, and -0.0),
  2. the non-finite corners where the full arithmetic must poison the
     factors: alpha = inf, a NaN or inf in w, an inf in the factors, and a
     zero pivot on a skippable row;
and that the skip actually happens (a far-field-like case where most rows
are identity rows runs faster than the former loop).

Exit 0 = PASS. Suite case `updatpos_skip_guard`. Run after touching
SFNewton.updatpos.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pysfbox.sfnewton import SFNewton  # noqa: E402


def updatpos_ref(l, w, v, nvar, alpha):
    """The loop before the skip (pysfbox/sfnewton.py of v1.5.0)."""
    H = l.reshape(nvar, nvar)
    for I in range(nvar):
        vai = v[I]
        wai = w[I]
        d = H[I, I]
        bb = d + (alpha * wai) * vai
        H[I, I] = bb
        d /= bb
        c = vai * alpha / bb
        b = wai * alpha / bb
        alpha *= d
        if I + 1 < nvar:
            row = H[I, I + 1:]
            col = H[I + 1:, I]
            new_row = row * d + c * w[I + 1:]
            new_col = col * d + b * v[I + 1:]
            w[I + 1:] -= wai * row
            v[I + 1:] -= vai * col
            row[:] = new_row
            col[:] = new_col


def run_both(l, w, v, n, alpha):
    l1, w1, v1 = l.copy(), w.copy(), v.copy()
    l2, w2, v2 = l.copy(), w.copy(), v.copy()
    updatpos_ref(l1, w1, v1, n, alpha)
    SFNewton.updatpos(l2, w2, v2, n, alpha)
    return (np.array_equal(l1, l2, equal_nan=True)
            and np.array_equal(w1, w2, equal_nan=True)
            and np.array_equal(v1, v2, equal_nan=True)), (l2, w2, v2)


def factors(rng, n, quiet=None):
    """Random LDL^T factors (unit-free storage as in sfnewton: D on the
    diagonal, L below, the column copy above). Rows in the boolean mask
    `quiet` are the variables that never moved: their off-diagonal factor
    entries are 0, so zeros in w/v on those rows stay 0 through the update
    and the skip is really taken."""
    L = np.tril(rng.normal(size=(n, n)), -1) + np.diag(rng.uniform(0.5, 2, n))
    L[np.triu_indices(n, 1)] = rng.normal(size=n * (n - 1) // 2)
    if quiet is not None:
        L[quiet, :] = 0.0
        L[:, quiet] = 0.0
        q = np.where(quiet)[0]
        L[q, q] = rng.uniform(0.5, 2, q.size)
    return L.ravel().copy()


def main():
    np.seterr(all="ignore")          # the poisoned corners warn by design
    rng = np.random.default_rng(20261209)
    fails = 0

    def check(ok, label):
        nonlocal fails
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        fails += not ok

    # 1. random factors with zeros in w and v: on quiet rows (skip taken)
    # and on generic rows (zero now, filled in by earlier rows)
    n_cases = 0
    ok_all = True
    for n in (1, 2, 7, 40, 150):
        for pattern in ("quiet", "quiet_tail", "quiet_head", "generic",
                        "w_only", "v_only", "negzero", "all"):
            for _ in range(4):
                m = rng.random(n) < 0.5
                if pattern == "quiet_tail":
                    m[:] = False
                    m[n // 3:] = True
                elif pattern == "quiet_head":
                    m[:] = False
                    m[: 2 * n // 3] = True
                quiet = m if pattern.startswith("quiet") or pattern in (
                    "negzero", "all") else None
                l = factors(rng, n, quiet)
                w = rng.normal(size=n)
                v = rng.normal(size=n)
                if pattern in ("quiet", "quiet_tail", "quiet_head",
                               "generic"):
                    w[m] = 0.0
                    v[m] = 0.0
                elif pattern == "w_only":
                    w[m] = 0.0
                elif pattern == "v_only":
                    v[m] = 0.0
                elif pattern == "negzero":
                    w[m] = -0.0
                    v[m] = 0.0
                else:
                    w[:] = 0.0
                    v[:] = 0.0
                alpha = float(rng.uniform(0.01, 10.0))
                ok, _ = run_both(l, w, v, n, alpha)
                ok_all &= ok
                n_cases += 1
    check(ok_all, f"random factors with zero rows == former loop "
                  f"({n_cases} cases, value-equal)")

    # 2. non-finite corners, on rows the skip would otherwise take
    n = 30
    quiet = np.arange(n) >= 10
    l = factors(rng, n, quiet)
    w = rng.normal(size=n)
    v = rng.normal(size=n)
    w[quiet] = 0.0
    v[quiet] = 0.0
    ok, (l2, _, _) = run_both(l, w, v, n, np.inf)
    check(ok and np.isnan(l2.reshape(n, n)[20, 20]),
          "alpha = inf: quiet rows poisoned as before")
    ok, (l2, _, _) = run_both(l, w, v, n, np.nan)
    check(ok and np.isnan(l2.reshape(n, n)[20, 20]),
          "alpha = nan: quiet rows poisoned as before")
    big = l.copy()
    big.reshape(n, n)[0, 0] = 1e-300           # alpha overflows mid-loop
    ok, _ = run_both(big, w, v, n, 1e10)
    check(ok, "alpha overflowing to inf mid-loop: == former loop")
    for label, (which, i, j, val) in (
            ("NaN in w on an active row", ("w", 5, None, np.nan)),
            ("inf in w on an active row", ("w", 5, None, np.inf)),
            ("inf in v on an active row", ("v", 7, None, -np.inf)),
            ("inf in an off-diagonal factor", ("l", 2, 4, np.inf)),
            ("inf pivot on a quiet row", ("l", 15, 15, np.inf))):
        wc, vc, lc = w.copy(), v.copy(), l.copy()
        if which == "l":
            lc.reshape(n, n)[i, j] = val
        else:
            {"w": wc, "v": vc}[which][i] = val
        ok, _ = run_both(lc, wc, vc, n, 0.7)
        check(ok, f"{label}: == former loop")
    # w/v overflowing to inf on an ACTIVE row after the skip has been
    # switched on: a later quiet row must see the
    # overflow and be poisoned like the former loop (H[2, 3] NaN)
    n4 = 4
    l4 = np.eye(n4)
    l4[1, 3] = l4[3, 1] = 1e300
    w4 = np.array([0.0, 1e300, 0.0, 1.0])
    v4 = np.array([0.0, 1.0, 0.0, 1.0])
    ok, (l2, _, _) = run_both(l4.ravel(), w4, v4, n4, 0.5)
    check(ok and np.isnan(l2.reshape(n4, n4)[2, 3]),
          "w overflowing on an active row after a skip: == former loop")
    lc = l.copy()
    lc.reshape(n, n)[15, 15] = 0.0
    ok, _ = run_both(lc, w.copy(), v.copy(), n, 0.7)
    check(ok, "zero pivot on a quiet row: == former loop")

    # 3. the skip pays: 90 % quiet rows (the far field of a large box)
    n = 600
    quiet = np.arange(n) >= 60
    l = factors(rng, n, quiet)
    w = rng.normal(size=n)
    v = rng.normal(size=n)
    w[quiet] = 0.0
    v[quiet] = 0.0

    def best(fn):
        t = np.inf
        for _ in range(3):
            lc, wc, vc = l.copy(), w.copy(), v.copy()
            t0 = time.perf_counter()
            fn(lc, wc, vc, n, 0.5)
            t = min(t, time.perf_counter() - t0)
        return t

    t_ref, t_new = best(updatpos_ref), best(SFNewton.updatpos)
    ok, _ = run_both(l, w, v, n, 0.5)
    check(ok and t_new < 0.8 * t_ref,
          f"n 600, 90 % identity rows: {t_ref * 1e3:.1f} -> "
          f"{t_new * 1e3:.1f} ms, value-equal")

    print(f"updatpos_skip_guard: {'all checks passed' if not fails else f'{fails} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
