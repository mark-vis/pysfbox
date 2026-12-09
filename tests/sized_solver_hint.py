"""Guards on the sized-system solver hint (`system._sized_solver_hint`,
1 Dec 2026): when the explicit JFNK stage (`method : jfnk` / `jfnk-warm`)
stalls on a SIZED (seg_size) system without `jfnk_precond : local`, one
note per START points at the preconditioner; an unconverged sized solve
carries the same advice in its error. Advice only -- the cascade and every
converged number are unchanged. Born from a toluene/methanol brush whose
stalled JFNK steps cost ~7 min each in the fallbacks (looked like a hang)
and that ran in ~2 min with the preconditioner.

    python tests/sized_solver_hint.py

Checks (~10 s), on the sized collapsed brush of tests/varsize_collapsed_brush.in
with the JFNK budget cut to one Newton step so the stage stalls on purpose:
  1. two starts, each a 3-step chi scan: exactly 2 notes (once per start,
     not once per scan step), and every state still converges (rescue).
  2. the same with `jfnk_precond : local`: no note.
  3. the same system UNSIZED (seg_size line removed): no note.
  4. a sized solve that cannot converge (iterationlimit 3): the
     RuntimeError names `jfnk_precond : local`.

Run after touching the hint, System.solve's JFNK stage or the per-start
note reset (runner._reset_start_notes).
"""
import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pysfbox.runner import run_file                         # noqa: E402

BASE = """lat : flat : gradients : 1
lat : flat : n_layers : 60
lat : flat : geometry : planar
lat : flat : lattice_type : hexagonal
lat : flat : lowerbound : surface
lat : flat : upperbound : mirror
mon : Surf : freedom : frozen
mon : Surf : frozen_range : lowerbound
mon : X : freedom : pinned
mon : X : pinned_range : 1;1
mon : A : freedom : free
mon : S : freedom : free
mon : S : seg_size : 0.585
mon : A : chi_S : 9.5
mon : X : chi_S : 9.5
mol : solv : composition : (S)1
mol : solv : freedom : solvent
mol : poly1 : freedom : restricted
mol : poly1 : composition : (X)1(A)10
mol : poly1 : theta : 2.0
mol : poly2 : freedom : restricted
mol : poly2 : composition : (X)1(A)60
mol : poly2 : theta : 6.0
newton : isaac : method : jfnk
newton : isaac : jfnk_maxit : 1
newton : isaac : tolerance : 1e-7
newton : isaac : iterationlimit : 1000
output : kal : append : false
kal : sys : noname : free_energy
var : mon-A : scan : chi_S
var : mon-A : scale : linear
var : mon-A : step : -0.1
var : mon-A : end_value : 9.3
start
mon : A : chi_S : 9.0
mon : X : chi_S : 9.0
var : mon-A : scan : chi_S
var : mon-A : scale : linear
var : mon-A : step : -0.1
var : mon-A : end_value : 8.8
start
"""

NOTE = "on a sized (seg_size) system"
failures = 0


def check(label, ok, detail=""):
    global failures
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail
                                                       else ""))
    failures += not ok


def run(text):
    """Run an input in a temp dir; return (stdout, exception or None)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "hint.in")
        with open(path, "w") as f:
            f.write(text)
        buf, exc = io.StringIO(), None
        with contextlib.redirect_stdout(buf):
            try:
                run_file(path)
            except RuntimeError as e:
                exc = e
        return buf.getvalue(), exc


# 1. stalled JFNK on a sized system: one note per start
out, exc = run(BASE)
n_note = out.count(NOTE)
check("1. sized, bare JFNK stalls: one note per start", exc is None
      and n_note == 2 and "jfnk_precond : local" in out,
      f"{n_note} notes, exception {exc!r}")

# 2. with the preconditioner: silent
out, exc = run(BASE.replace("newton : isaac : jfnk_maxit : 1",
                            "newton : isaac : jfnk_maxit : 1\n"
                            "newton : isaac : jfnk_precond : local"))
check("2. jfnk_precond : local: no note", exc is None
      and out.count(NOTE) == 0, f"{out.count(NOTE)} notes, {exc!r}")

# 3. unsized: silent
out, exc = run(BASE.replace("mon : S : seg_size : 0.585\n", ""))
check("3. unsized system: no note", out.count(NOTE) == 0,
      f"{out.count(NOTE)} notes")

# 4. unconverged sized solve: the error carries the advice. The rescue
# stages run with budgets >= 3000 and converge this brush, so every stage
# is patched to report a stall (the error path itself is what is tested).
import numpy as np                                          # noqa: E402
import pysfbox.newtonkrylov as NK                           # noqa: E402
import pysfbox.system as S                                  # noqa: E402


def _stall(*args, **kw):
    x0 = args[1] if len(args) > 1 and isinstance(args[1], np.ndarray) \
        else None
    return x0, 1, 1.0, False


def _stall_method(self, x0, *args, **kw):
    return (x0 if x0 is not None else np.zeros(self.n_var())), 1, 1.0, False


single = BASE.split("var : mon-A")[0] + "start\n"
saved = {k: getattr(S.System, k) for k in (
    "_solve_pseudohessian", "_solve_dense_newton", "_solve_anderson",
    "_newton_polish")}
saved_jfnk = NK.solve_jfnk
try:
    for k in saved:
        setattr(S.System, k, _stall_method)
    NK.solve_jfnk = _stall
    out, exc = run(single)
    unsized_out, unsized_exc = run(single.replace(
        "mon : S : seg_size : 0.585\n", ""))
finally:
    for k, v in saved.items():
        setattr(S.System, k, v)
    NK.solve_jfnk = saved_jfnk
check("4. sized non-convergence error names the preconditioner",
      exc is not None and "jfnk_precond : local" in str(exc),
      repr(exc)[:300])
check("5. unsized non-convergence error unchanged",
      unsized_exc is not None and "jfnk_precond" not in str(unsized_exc)
      and "smaller deltamax" in str(unsized_exc), repr(unsized_exc)[:300])

print(f"{'all checks passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
