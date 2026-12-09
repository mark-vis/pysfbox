"""Guards on the solver cascade's opt-in stages and newton keys: the dense
Newton (`method : newton`, the sized-system rescue), JFNK, the newton key
ranges, and the `var : ... : extrapolate` switch.

  1. Out-of-range newton keys raise a ValueError naming the key
     (tolerance <= 0, deltamax <= 0, m < 0 or fractional, jfnk_maxit < 1,
     iterationlimit < 0 or fractional, krylov_tol outside (0, 1),
     krylov_restart < 10, an unknown jfnk_precond); valid edge values still
     run; newtonkrylov.solve_jfnk with maxit 0 returns instead of raising.
  2. method : newton above the FD-Jacobian cap (a 2-D graft patch, 6348
     unknowns) prints one note and runs the default cascade: the same
     iteration count as without the method line.
  3. The no-convergence error of a sized system does not recommend
     `method : newton` when the dense Newton already ran (the default
     cascade's rescue, or method : newton itself); it still names
     `jfnk_precond : local`.
  4. A propagator death (FloatingPointError) in the Anderson stage, or in
     the method : newton primary, falls through to the next stage instead
     of aborting the solve.
  5. The sized dense-Newton rescue converges the collapsed brush of
     tests/varsize_collapsed_brush.in, where the pseudohessian alone
     stalls; an unsized system never runs it.
  6. `var : ... : extrapolate : false`: a growing-droplet theta scan then
     needs exactly the iterations of the same ladder written as start
     blocks (each step from the previous solution); with the default
     secant predictor it needs more; a non-boolean value raises.
  7. System.solve refuses an unknown method name.

Run after touching System.solve's cascade, _solve_dense_newton,
densenewton.py, newtonkrylov.py or runner._newton_options. ~10 s.

    python tests/solver_cascade_guards.py
"""
import contextlib
import io
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np                                          # noqa: E402
import pysfbox.system as S                                  # noqa: E402
from pysfbox import newtonkrylov                            # noqa: E402
from pysfbox.inputreader import read_input                  # noqa: E402
from pysfbox.runner import run_file                         # noqa: E402

SIZED = os.path.join(HERE, "varsize_collapsed_brush.in")
ADS = os.path.join(HERE, "adsorption_small.in")
failures = 0

# a genuinely 2-D graft patch: 44 x 44 sites, 6348 unknowns, above the
# dense Newton's FD-Jacobian cap (3000) and the pseudohessian's (4000)
BRUSH2D = """lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 44
lat : NN : n_layers_y : 44
lat : NN : lowerbound_x : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1,10;1,20
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.5
mol : brush : composition : (G)1(A)30
mol : brush : freedom : restricted
mol : brush : theta : 12
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-9
output : kal : append : false
kal : mol : brush : theta
"""

# issue #33: an oil droplet grown by a theta scan; the interface moves
# through the lattice, so the secant predictor seeds badly
DROPLET = """lat : NN : geometry : spherical
lat : NN : n_layers : 60
lat : NN : lowerbound : mirror
mon : O : freedom : pinned
mon : O : pinned_range : 1;6
mon : W : freedom : free
mon : O : chi_W : 1.0
mol : oil : composition : (O)200
mol : oil : freedom : restricted
mol : oil : theta : 700
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-7
output : kal : append : false
kal : mol : oil : theta
kal : sys : NN : iterations
start
mon : O : freedom : free
start
"""


def check(label, ok, detail=""):
    global failures
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail
                                                       else ""))
    failures += not ok


def system(path_or_text):
    if os.path.exists(path_or_text):
        return S.System(read_input(path_or_text)[0])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.in")
        with open(path, "w") as f:
            f.write(path_or_text)
        return S.System(read_input(path)[0])


def solve(path_or_text, cls=None, **kw):
    """(iterations or exception, captured stdout) of one System.solve."""
    S._WARN_NOTES.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            sysm = system(path_or_text)
            if cls is not None:
                sysm.__class__ = cls
            _x, it, _err = sysm.solve(**kw)
        except Exception as e:                          # noqa: BLE001
            it = e
    return it, buf.getvalue()


def run_text(text):
    """(stdout, exception or None, {kal file: text}) of one input file."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.in")
        with open(path, "w") as f:
            f.write(text)
        buf, exc = io.StringIO(), None
        with contextlib.redirect_stdout(buf):
            try:
                run_file(path)
            except Exception as e:                      # noqa: BLE001
                exc = e
        kal = {}
        for name in os.listdir(d):
            if name.endswith(".kal"):
                with open(os.path.join(d, name)) as f:
                    kal[name] = f.read()
        return buf.getvalue(), exc, kal


# 1. range checks on the newton keys
print("1. newton key ranges")
with open(ADS) as f:
    ads = f.read()
base = ads.replace("newton : isaac : iterationlimit : 5000\n", "")
for line, key in (("tolerance : 0", "tolerance"),
                  ("tolerance : -1e-7", "tolerance"),
                  ("deltamax : 0", "deltamax"),
                  ("deltamax : -0.1", "deltamax"),
                  ("m : -2", "m"), ("m : 2.5", "m"),
                  ("jfnk_maxit : 0", "jfnk_maxit"),
                  ("jfnk_maxit : -1", "jfnk_maxit"),
                  ("iterationlimit : 0.5", "iterationlimit"),
                  ("iterationlimit : -10", "iterationlimit"),
                  ("krylov_tol : 1.5", "krylov_tol"),
                  ("krylov_tol : 0", "krylov_tol"),
                  ("krylov_restart : 5", "krylov_restart"),
                  ("jfnk_precond : global", "jfnk_precond")):
    text = base.replace("newton : isaac : deltamax : 0.1\n",
                        f"newton : isaac : {line}\n")
    _out, exc, _k = run_text(text)
    check(f"`{line}` raises a ValueError naming the key",
          isinstance(exc, ValueError) and f": {key} :" in str(exc),
          repr(exc)[:160])
_out, exc, _k = run_text(base.replace(
    "newton : isaac : deltamax : 0.1\n",
    "newton : isaac : iterationlimit : 1e3\nnewton : isaac : m : 0\n"
    "newton : isaac : jfnk_maxit : 1\n"))
check("valid edge values (iterationlimit 1e3, m 0, jfnk_maxit 1) run",
      exc is None, repr(exc))
try:
    _x, itk, _e, okk = newtonkrylov.solve_jfnk(lambda x: x - 1.0,
                                               np.zeros(3), maxit=0)
    check("solve_jfnk(maxit=0) returns without a step", itk == 0
          and not okk)
except Exception as e:                                  # noqa: BLE001
    check("solve_jfnk(maxit=0) returns without a step", False, repr(e))

# 2. method : newton above the cap -> note + the default cascade
print("2. method : newton above the FD-Jacobian cap")
it_def, _ = solve(BRUSH2D, tolerance=1e-9)
it_nw, out_nw = solve(BRUSH2D, tolerance=1e-9, method="newton")
check("note + the default cascade",
      isinstance(it_nw, int) and it_nw == it_def
      and out_nw.count("method : newton skipped") == 1,
      f"default {it_def}, newton {it_nw} iterations, "
      f"{out_nw.count('method : newton skipped')} notes")

# 3. the sized error advice. Every stage reports a stall (the rescues
# converge this brush; the error path is what is tested).
print("3. sized no-convergence advice")


def _stall_method(self, x0, *args, **kw):
    return (x0 if x0 is not None else np.zeros(self.n_var())), 1, 1.0, False


def _stall(*args, **kw):
    return args[1], 1, 1.0, False


saved = {k: getattr(S.System, k) for k in (
    "_solve_pseudohessian", "_solve_dense_newton", "_solve_anderson",
    "_newton_polish")}
saved_jfnk = newtonkrylov.solve_jfnk
errors = {}
try:
    for k in saved:
        setattr(S.System, k, _stall_method)
    newtonkrylov.solve_jfnk = _stall
    for meth in ("pseudohessian", "newton", "jfnk"):
        errors[meth], _ = solve(SIZED, tolerance=1e-7, iterationlimit=100,
                                method=meth)
finally:
    for k, v in saved.items():
        setattr(S.System, k, v)
    newtonkrylov.solve_jfnk = saved_jfnk
for meth, exc in errors.items():
    check(f"after the dense Newton ran (method {meth}): no `method : "
          f"newton` advice, names jfnk_precond",
          isinstance(exc, RuntimeError)
          and "first try `method : newton`" not in str(exc)
          and "(or `method : newton`)" not in str(exc)
          and "would not help" in str(exc)
          and "jfnk_precond : local" in str(exc), repr(exc)[:300])


# 4. a propagator death in Anderson / the method : newton primary
print("4. propagator death falls through")


class DiesInAnderson(S.System):
    def _solve_anderson(self, *a, **k):
        calls = [0]
        base_res = self.residual

        def r(x):
            calls[0] += 1
            if calls[0] == 3:
                raise FloatingPointError("propagator died (guard hook)")
            return base_res(x)
        self.residual = r
        try:
            return super()._solve_anderson(*a, **k)
        finally:
            del self.residual            # back to the class method


class DiesInNewton(S.System):
    def _solve_dense_newton(self, *a, **k):
        raise FloatingPointError("propagator died (guard hook)")


for cls, kw, label in (
        (DiesInAnderson, dict(method="anderson", iterationlimit=30),
         "Anderson stage"),
        (DiesInNewton, dict(method="newton", iterationlimit=1000),
         "method : newton primary")):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _x, it6, err6 = cls(read_input(ADS)[0]).solve(tolerance=1e-7,
                                                          **kw)
        check(f"a FloatingPointError in the {label} falls through",
              err6 < 1e-6, f"{it6} iterations, max|g| {err6:.1e}")
    except Exception as e:                              # noqa: BLE001
        check(f"a FloatingPointError in the {label} falls through",
              False, repr(e)[:200])

# 5. the sized rescue: runs on a sized system, never on an unsized one
print("5. sized dense-Newton rescue")
it_s, out_s = solve(SIZED, tolerance=1e-7, verbose=True)
check("the collapsed sized brush converges through the dense-Newton rescue",
      isinstance(it_s, int) and "dense Newton rescue" in out_s
      and "Anderson fallback" not in out_s, f"{it_s}")
it_u, out_u = solve(ADS, tolerance=1e-7, verbose=True)
check("an unsized system never runs the rescue",
      isinstance(it_u, int) and "dense Newton" not in out_u, f"{it_u}")

# 6. var : ... : extrapolate
print("6. var : extrapolate")
values = (1100, 1500, 1900, 2300)
scan = ("var : mol-oil : scan : theta\nvar : mol-oil : step : 400\n"
        f"var : mol-oil : end_value : {values[-1]}\n")


def iterations(kal):
    """The iteration column of every row of the one .kal file."""
    (text,) = kal.values()
    rows = [ln.split("\t") for ln in text.splitlines()[1:] if ln.strip()]
    return [int(float(r[-1])) for r in rows]


# the scan's first row is the start value itself (700), like the ladder's
ladder = DROPLET + "".join(f"mol : oil : theta : {v}\nstart\n"
                           for v in (700,) + values)
_o, e1, k1 = run_text(ladder)
_o, e2, k2 = run_text(DROPLET + scan + "var : mol-oil : extrapolate : "
                      "false\nstart\n")
_o, e3, k3 = run_text(DROPLET + scan + "start\n")
if e1 or e2 or e3:
    check("the three droplet runs", False, repr(e1 or e2 or e3)[:200])
else:
    it_ladder, it_off, it_on = (iterations(k1)[2:], iterations(k2)[2:],
                                iterations(k3)[2:])
    check("extrapolate : false == the start-block ladder, step by step",
          it_off == it_ladder, f"{it_off} vs {it_ladder}")
    check("the default secant predictor differs from 3rd step on",
          it_on[:2] == it_off[:2] and it_on[2:] != it_off[2:],
          f"{it_on} vs {it_off}")
_o, e4, _k = run_text(DROPLET + scan + "var : mol-oil : extrapolate : "
                      "maybe\nstart\n")
check("extrapolate : maybe raises", isinstance(e4, ValueError)
      and "var : extrapolate" in str(e4), repr(e4)[:160])

# 7. unknown method names at the System level
print("7. System.solve method names")
it7, _ = solve(ADS, method="JFNK")
check("System.solve(method='JFNK') raises a ValueError",
      isinstance(it7, ValueError) and re.search("unknown method", str(it7))
      is not None, repr(it7)[:160])

print(f"{'all checks passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
