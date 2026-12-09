"""Dense finite-difference Newton with Levenberg-Marquardt damping (pure NumPy).

PySFBox extension (30 Sep 2026); no Namics counterpart.  A damped-Picard
warmup into the Newton basin, then Newton steps on a DENSE Jacobian
assembled column by column from finite differences of the residual
(n_var + 1 residual evaluations per Jacobian), with one SVD per Jacobian
giving the Levenberg-Marquardt step

    dx(lam) = -V diag(s / (s^2 + lam^2)) U^T g

for ANY damping lam in O(n^2), a damping ladder from the pure (truncated)
Newton step to heavily damped steps, and a backtracking line search on
||g||.  A step that reduces ||g|| is accepted and the Jacobian rebuilt
there; when no ladder rung reduces ||g|| the iterate is nudged by one
damped-Picard step and the Jacobian rebuilt.

Why it exists: variable-size segments (``seg_size``) make the per-site chi
of a small solvent large (chi_site = chi'/v for a per-molecule chi'), so
the polymer -> solvent block of the Jacobian carries entries of order
chi = 10-50 where the classic problem has order 1.  The pseudohessian
quasi-Newton, which starts from the identity and learns the Hessian from
secant pairs under a deltamax step cap, stalls there (measured 30 Sep
2026: v = 0.04-0.2 collapsed brushes, max|g| stuck at 0.2-7 after
6000-40000 iterations, deltamax 0.02-2, jfnk, chi-continuation and fjc-3
refinement all failing), while an exact-Jacobian LM Newton converges in a
few dozen steps.  System.solve runs it as the rescue stage for sized
systems and as the opt-in ``method : newton`` for any problem.

Like JFNK it is a ROOT FINDER: it does not branch-follow, so it is never
the cold primary of the default cascade.
"""
import numpy as np

from . import progress

# the damped-Picard warmup into the Newton basin (the Anderson stage's
# 0.02 step on the clipped residual) stops at this max|g|
NEWTON_BASIN = 0.1
WARM_STEP = 0.02
# the FD Jacobian costs n_var + 1 residual evaluations and O(n^2) memory
# for the SVD; beyond this the matrix-free JFNK stage is the right tool
DENSE_MAX_VARS = 3000
# Levenberg-Marquardt damping ladder, relative to the largest singular value
LADDER = (0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0)
# accepted steps carried by Broyden secant updates before the next exact
# finite-difference rebuild of the Jacobian
BROYDEN_MAX = 25


def fd_jacobian(residual, x, g=None):
    """Forward-difference Jacobian J[i, j] = d g_i / d x_j of a residual
    function, one residual evaluation per column.  The step per column is
    sqrt(eps_machine) * (1 + |x_j|), the JFNK JVP convention."""
    x = np.asarray(x, dtype=float)
    if g is None:
        g = np.asarray(residual(x), dtype=float).ravel()
    n = x.size
    J = np.empty((g.size, n))
    sq = np.sqrt(np.finfo(float).eps)
    for j in range(n):
        h = sq * (1.0 + abs(x[j]))
        xp = x.copy()
        xp[j] += h
        J[:, j] = (np.asarray(residual(xp), dtype=float).ravel() - g) / h
    return J


def solve_dense_newton(residual, x0, tolerance=1e-7, maxit=200, deltamax=0.1,
                       verbose=False, label="dense Newton", warm_maxit=3000,
                       x_alt=None):
    """Damped-Picard warmup + dense FD-Jacobian Levenberg-Marquardt Newton.

    Returns (x, iterations, max|g|, converged) with the conventions of the
    other solver stages (iterations = warmup + Newton steps).  The two
    budgets are separate because the costs differ by n_var: a warmup step
    is one residual evaluation, a Newton step is n_var + 1 of them (the
    Jacobian) plus the line search.  deltamax is a hint for the step cap,
    not a straitjacket: a Newton step near the solution must not be
    crippled by a Picard-scale deltamax."""
    x = np.array(x0, dtype=float).ravel().copy()

    def err_of(xv):
        g = np.asarray(residual(xv), dtype=float).ravel()
        e = float(np.abs(g).max()) if np.all(np.isfinite(g)) else np.inf
        return g, e

    g, err = err_of(x)
    best_x, best_err = x.copy(), err
    # damped-Picard warmup into the Newton basin (no-op for good guesses)
    wit = 0
    warm_budget = int(warm_maxit)
    while err >= NEWTON_BASIN and wit < warm_budget and np.isfinite(err):
        x = x - WARM_STEP * np.clip(g, -1.0, 1.0)
        g, err = err_of(x)
        wit += 1
        progress.update(f"{label} warmup", wit, err)
        if err < best_err:
            best_x, best_err = x.copy(), err
    if verbose and wit:
        print(f"    {label} warmup: {wit} damped-Picard steps to "
              f"max|g| = {err:.2e}")
    if x_alt is not None:
        # a second candidate start (the stalled quasi-Newton's iterate):
        # take whichever has the smaller residual -- measured 30 Sep 2026
        # on a v = 0.04 brush: pseudohessian stall 16.4 vs x0 warmup 32
        xa = np.array(x_alt, dtype=float).ravel()
        ga, erra = err_of(xa)
        # only when it is MUCH better: the warmed x0 sits in the Newton
        # basin more reliably than a quasi-Newton's drift point (the v =
        # 0.04 brush converged from the warmed x0 at max|g| 32 and crept
        # from the stall iterate at 16)
        if erra < 0.1 * err:
            x, g, err = xa, ga, erra
            if verbose:
                print(f"    {label}: starting from the alternative iterate "
                      f"(max|g| = {erra:.2e})")
        if err < best_err:
            best_x, best_err = x.copy(), err
    step_cap = max(10.0 * float(deltamax), 2.0)
    it, stale_J, stall, prev_k = 0, True, 0, 0
    nrm = float(np.linalg.norm(g))
    U = sv = Vt = None
    J, since_rebuild, n_rebuild = None, 0, 0
    while err >= tolerance and it < int(maxit):
        it += 1
        accepted = False
        if stale_J:
            # the finite-difference Jacobian costs n_var + 1 residual
            # evaluations: rebuild it only when the secant-updated one has
            # failed (no ladder rung reduced ||g||) or aged BROYDEN_MAX
            # accepted steps; in between, Broyden's rank-1 update
            # J <- J + (y - J s) s^T / s^T s keeps the secant condition on
            # the last accepted step and costs one O(n^2) update plus an
            # O(n^3) SVD (0.1 s at n = 1200 vs ~10 s for the FD rebuild).
            J = fd_jacobian(residual, x, g)
            n_rebuild += 1
            stale_J, since_rebuild = False, 0
            if not np.all(np.isfinite(J)):
                break
            # Marquardt's column scaling: the SVD (hence the damping
            # lam^2 I below) is taken on J D^-1 with D = column norms, so
            # the damped step penalises every VARIABLE by its own
            # sensitivity, not in raw field units. Measured 30 Sep 2026 on
            # a v = 0.04 brush: polymer columns of norm ~50-180 next to
            # solvent columns of norm ~1 -- with lam^2 I the damped steps
            # crept along solvent-heavy soft directions (max|g| plateau
            # 0.3-0.8 for hundreds of steps); the root is unchanged.
            D = np.maximum(np.linalg.norm(J, axis=0), 1e-8)
            try:
                U, sv, Vt = np.linalg.svd(J / D)
            except np.linalg.LinAlgError:
                break                         # keep the best iterate so far
        gU = U.T @ g
        s0 = sv[0] if sv[0] > 0 else 1.0
        # every ladder rung at the full step first (one residual each,
        # negligible next to the n_var + 1 of a Jacobian) and take the
        # BEST ||g|| decrease -- accepting the first rung that decreased
        # ||g|| at all let heavily damped micro-steps creep for hundreds
        # of iterations (max|g| plateau at 0.7-0.8, 30 Sep 2026); the
        # backtracking line search is the fallback when no full step helps
        cands = []
        for k in range(len(LADDER)):
            lam_k = LADDER[k] * s0
            if lam_k == 0.0:
                keep = sv > 1e-13 * s0
                f = np.where(keep, 1.0 / np.where(keep, sv, 1.0), 0.0)
            else:
                f = sv / (sv * sv + lam_k * lam_k)
            dx = -(Vt.T @ (f * gU)) / D       # back to raw field units
            step = np.abs(dx).max()
            if step > step_cap:
                dx *= step_cap / step
            cands.append(dx)
            gt, errt = err_of(x + dx)
            nrmt = float(np.linalg.norm(gt))
            if np.isfinite(nrmt) and nrmt < (1.0 - 1e-4) * nrm:
                if not accepted or nrmt < best_nrm:
                    best = (dx, gt, errt, nrmt, k)
                    best_nrm = nrmt
                    accepted = True
        if accepted:
            dx, gt, errt, nrmt, k = best
            s_vec, y_vec = dx, gt - g
            x = x + dx
            g, err, nrm = gt, errt, nrmt
            prev_k = k
        else:
            for k, dx in enumerate(cands):
                for t in (0.5, 0.25, 0.1):
                    gt, errt = err_of(x + t * dx)
                    nrmt = float(np.linalg.norm(gt))
                    if np.isfinite(nrmt) and nrmt < (1.0 - 1e-4 * t) * nrm:
                        s_vec, y_vec = t * dx, gt - g
                        x = x + t * dx
                        g, err, nrm = gt, errt, nrmt
                        accepted, prev_k = True, k
                        break
                if accepted:
                    break
        if accepted:
            stall = 0
            since_rebuild += 1
            # secant updates only in the ENDGAME (max|g| < NEWTON_BASIN):
            # far from the root the Broyden-carried Jacobian misdirects the
            # damped steps (measured 30 Sep 2026: two cold v = 0.04 brushes
            # that converge with exact rebuilds stalled at max|g| 0.7-0.8
            # with updates throughout), while near the root it is the
            # 10x saving that makes the rescue cheap
            if err >= NEWTON_BASIN or since_rebuild >= BROYDEN_MAX:
                stale_J = True
            else:
                ss = float(s_vec @ s_vec)
                Jn = J + np.outer(y_vec - J @ s_vec, s_vec) / ss if ss > 0 \
                    else None
                if Jn is not None and np.all(np.isfinite(Jn)):
                    try:
                        Dn = np.maximum(np.linalg.norm(Jn, axis=0), 1e-8)
                        U, sv, Vt = np.linalg.svd(Jn / Dn)
                        J, D = Jn, Dn
                    except np.linalg.LinAlgError:
                        stale_J = True        # the update went bad: rebuild
                else:
                    stale_J = True
        elif not stale_J and since_rebuild > 0:
            # the secant-updated Jacobian produced no acceptable step:
            # rebuild it exactly before giving up on this iterate
            stale_J = True
            it -= 1
            continue
        else:
            # no direction reduced ||g||: nudge with a damped-Picard step
            # and rebuild the Jacobian there
            x = x - WARM_STEP * np.clip(g, -1.0, 1.0)
            g, err = err_of(x)
            nrm = float(np.linalg.norm(g))
            stale_J = True
            stall += 1
            if stall > 100 or not np.isfinite(err):
                break
        if err < best_err:
            best_x, best_err = x.copy(), err
        progress.update(label, it, err)
        if verbose and it % 10 == 0:
            print(f"    {label} it {it:4d}  max|g| = {err:.3e}")
    progress.clear()
    if err > best_err:
        x, err = best_x, best_err
    ok = err < tolerance
    if verbose:
        print(f"    {label}: {wit}+{it} it ({n_rebuild} FD Jacobians), "
              f"max|g| = {err:.2e}, converged={ok}")
    return x, wit + it, err, ok
