"""Matrix-free Jacobian-free Newton-Krylov (JFNK) solver -- pure NumPy.

PySFBox extension; no Namics counterpart. JFNK gives Newton-like
(superlinear) convergence WITHOUT ever forming the Jacobian: each Newton
step solves J delta = -g with GMRES, and the Jacobian-vector product is a
finite difference of the residual,

    J(x) v  ~=  (g(x + eps v) - g(x)) / eps ,

so only residual EVALUATIONS are needed (no matrix, no autodiff). A
backtracking line search on max|g| makes it robust far from the solution.

It is a ROOT FINDER: it does not follow a branch the way the pseudohessian
does, so System.solve runs it only on request (`newton : method : jfnk`,
or `jfnk-warm` for warm continuation steps), always backed by the default
cascade. An optional right preconditioner (`newton : jfnk_precond :
local`, System._local_precond) changes the Krylov path, never the root.

This is the standard Jacobian-free Newton-Krylov method (Knoll & Keyes
2004); the residual here is System.residual (the SF fixed-point map g).
"""

import numpy as np

from . import progress


def _gmres(matvec, b, tol, restart, maxouter):
    """Restarted GMRES(restart) for matvec(x) = b, x0 = 0. Pure NumPy Arnoldi
    with Givens rotations. Returns (x, relative_residual). Solves to `tol`
    relative to ||b|| or until the Krylov budget is spent (an inexact Newton
    step only needs a modest reduction).

    The Krylov basis Q is a LIST of contiguous length-n vectors, appended as
    the Arnoldi process builds them: memory scales with the columns actually
    used (typically ~5-10 per call), not with `restart`."""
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
        Q = [r / beta]                   # orthonormal Krylov basis vectors
        H = np.zeros((m + 1, m))
        cs = np.zeros(m)
        sn = np.zeros(m)
        e1 = np.zeros(m + 1)
        e1[0] = beta
        k = 0
        broke = False
        anorm = 0.0                      # largest |J q| seen: the pivot scale
        for k in range(m):
            w = matvec(Q[k])
            anorm = max(anorm, np.linalg.norm(w))
            for i in range(k + 1):
                H[i, k] = Q[i] @ w
                w = w - H[i, k] * Q[i]
            H[k + 1, k] = np.linalg.norm(w)
            # next basis vector (a zero vector at a happy breakdown)
            Q.append(w / H[k + 1, k] if H[k + 1, k] > 1e-14 else np.zeros(n))
            # apply previous Givens rotations to the new column
            for i in range(k):
                t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
                H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                H[i, k] = t
            # new rotation to zero H[k+1,k]
            denom = np.hypot(H[k, k], H[k + 1, k])
            if not denom > 1e-12 * anorm:
                # singular column (Q_k in a null direction of J, e.g. a soft
                # interface/translation mode) or a non-finite matvec: the
                # rotation would be 0/0 = NaN, or a round-off pivot would
                # blow the step up along the null direction. Keep the k
                # columns built so far and stop this cycle.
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
            k = m                        # a full cycle completed all m columns
        # back-substitution over the k x k triangular system
        y = np.zeros(k)
        for i in range(k - 1, -1, -1):
            y[i] = (e1[i] - H[i, i + 1:k] @ y[i + 1:k]) / H[i, i]
        x = x + sum(y[i] * Q[i] for i in range(k))
    r = b - matvec(x)
    return x, np.linalg.norm(r) / bnorm


def solve_jfnk(residual, x0, tolerance=1e-7, maxit=200, restart=30,
               krylov_tol=0.1, verbose=False, precond=None):
    """Jacobian-free Newton-Krylov. `residual(x) -> g` is the fp64 map whose
    root is sought; the Jacobian-vector products are forward differences of
    it. `precond` may be a callable precond(x) -> m_inv (v -> M^-1 v),
    rebuilt every Newton step at the current iterate
    (System._local_precond); right preconditioning cannot change the root.
    Returns (x, iterations, max|g|, converged)."""
    x = np.array(x0, dtype=float)
    g = residual(x)
    gnorm = float(np.max(np.abs(g)))
    n = x.size
    it = 0                           # maxit < 1: no step
    for it in range(1, maxit + 1):
        if gnorm < tolerance or not np.isfinite(gnorm):
            break
        g_flat = g.ravel()
        xn = np.linalg.norm(x)

        def matvec(v, _g=g_flat, _xn=xn):
            vn = np.linalg.norm(v)
            if vn == 0.0:
                return np.zeros_like(v)
            eps = np.sqrt(np.finfo(float).eps) * (1.0 + _xn) / vn
            return (residual(x + eps * v.reshape(x.shape)).ravel() - _g) / eps

        if callable(precond):
            # physics preconditioner rebuilt at the CURRENT iterate (the
            # caller evaluates its local Jacobian blocks at x)
            m_inv_x = precond(x)
            y_k, _ = _gmres(lambda v: matvec(m_inv_x(v)), -g_flat,
                            krylov_tol, restart,
                            maxouter=max(1, n // restart // 4 + 1))
            delta = m_inv_x(y_k).reshape(x.shape)
        else:
            delta, _ = _gmres(matvec, -g_flat, krylov_tol, restart,
                              maxouter=max(1, n // restart // 4 + 1))
            delta = delta.reshape(x.shape)

        # backtracking line search on max|g| (the map is not a gradient)
        alpha, g_new, gn_new = 1.0, None, None
        for _ls in range(12):
            trial = x + alpha * delta
            g_try = residual(trial)
            gn_try = float(np.max(np.abs(g_try)))
            if np.isfinite(gn_try) and gn_try < (1.0 - 1e-4 * alpha) * gnorm:
                g_new, gn_new = g_try, gn_try
                break
            alpha *= 0.5
        if g_new is None:                    # no descent: damped Picard step
            alpha = 0.1
            step = alpha * (-g)
            g_new = residual(x + step)
            gn_new = float(np.max(np.abs(g_new)))
            x = x + step
        else:
            x = x + alpha * delta
        g, gnorm = g_new, gn_new
        progress.update("jfnk", it, gnorm, alpha)
        if verbose and (it <= 5 or it % 10 == 0):
            print(f"    jfnk it {it}: max|g| = {gnorm:.2e}, alpha = {alpha:.2g}")
    progress.clear()
    return x, it, gnorm, gnorm < tolerance
