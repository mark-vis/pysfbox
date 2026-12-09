"""Thermodynamic identities for POLYDISPERSE restricted molecules (4 Oct 2026).

Run from the repo root:  python tests/poly_thermo_identities.py

Background. A polydisperse restricted molecule is a mixture of restricted
species, one per chain length.
Its translational free energy is sum_n n_n ln(theta_n / GN_n), and the
molecule's mu is the number average of the per-length mu_n. Until 4 Oct
2026 the code set lnGN = 0 for every polydisperse molecule (a "mixture
convention" placeholder). That leaves the Legendre closure F = Omega +
sum n mu intact (F and mu shift by the same constant) but breaks every
DERIVATIVE identity and every comparison between two states: the shift is
state dependent. Measured: dG/dn vs mu off by 4.6 kT on a grafted
Schulz-Zimm brush, and a monodisperse co-grafted population's exchange
identity shifted by 1.03 kT (found on a mixed-solvent brush).

Identities checked (G = F - sum_free mu_i n_i, the potential at fixed
reservoir and fixed restricted amounts):
  1. exchange: dG/dn = mu for a theta scan of the grafted polydisperse
     molecule;
  2. exchange for a MONODISPERSE molecule co-grafted with a polydisperse one;
  3. Legendre closure F = Omega + sum n mu (grafted);
  4. (6 Oct 2026, review finding 28) Legendre for FLOATING restricted poly
     under SZ PDI 2 / lognormal / normal cuts / flory, whose realized Nn
     differs from the declared block length, to 1e-8 -- the old "~1e-4
     unexplained" gap was mu built on the declared blocks over the
     realized Nn (0.07 kT/chain at SZ 2, 0.3 at normal 1.5);
  5. a COPOLYMER (E)1(A)6 Poisson with an intramolecular chi_EA against
     the explicit per-length enumeration (one restricted monodisperse
     molecule per length, theta_n = theta f_n n/Nn): F, Omega and
     mu == <mu_n> to 1e-7 (the quadratic chi term needs <c_j c_k/n>).
Finite differences use the trapezoid rule on 0.05-0.25 steps; tolerances
are set ~10x above that discretisation error and ~100x below the bug.

NOT covered (documented gaps): FREE polydisperse molecules still use the
placeholder (their reported n = theta/Nn counts the BULK number-average
length, so no single lnGN makes F and mu exact; mu then depends on the box
size); their F and mu columns print NiN.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

HEAD_1D = """lat : NN : geometry : planar
lat : NN : n_layers : 60
lat : NN : lowerbound : surface
lat : NN : lattice_type : hexagonal
mon : X : freedom : pinned
mon : X : pinned_range : 1;1
"""
COMMON = """mon : A : freedom : free
mon : S : freedom : free
mon : T : freedom : free
mon : A : chi_S : 1.2
mon : A : chi_T : 0.2
mon : X : chi_S : 1.2
mon : X : chi_T : 0.2
mol : S : composition : (S)1
mol : S : freedom : solvent
mol : S2 : composition : (T)1
mol : S2 : freedom : free
mol : S2 : phibulk : 0.2
newton : n : tolerance : 1e-10
output : kal : append : false
kal : mol : S : mu
kal : mol : S : n
kal : mol : S2 : mu
kal : mol : S2 : n
kal : sys : NN : free_energy
kal : sys : NN : grand_potential
"""
TWO_POP = """mol : short : composition : (X)1(A)10
mol : short : freedom : restricted
mol : short : theta : 1
mol : long : composition : (X)1(A)40
mol : long : freedom : restricted
mol : long : theta : 3
mol : long : dispersity : 1.3
kal : mol : short : mu
kal : mol : short : n
kal : mol : long : mu
kal : mol : long : n
"""


def theta_scan(mol, v0, step):
    return (f"var : mol-{mol} : scan : theta\n"
            f"var : mol-{mol} : step : {step}\n"
            f"var : mol-{mol} : end_value : {v0 + 3 * step:.6g}\n")


FLOATING = """lat : NN : n_layers : 60
lat : NN : geometry : planar
lat : NN : lowerbound : surface
lat : NN : upperbound : mirror
mon : W : freedom : frozen
mon : W : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : 0.6
mon : A : chi_W : -1
mon : S : freedom : free
mol : pol : composition : (A)50
mol : pol : freedom : restricted
mol : pol : theta : 5
mol : pol : dispersity : 2.0
mol : S : composition : (S)1
mol : S : freedom : solvent
newton : n : tolerance : 1e-11
output : kal : append : false
kal : mol : pol : n
kal : mol : pol : mu
kal : mol : S : n
kal : mol : S : mu
kal : sys : NN : free_energy
kal : sys : NN : grand_potential
start
mol : pol : distribution : lognormal
start
mol : pol : distribution : normal
mol : pol : dispersity : 1.5
start
mol : pol : distribution : flory
start
"""

COPOLY_HEAD = """lat : NN : n_layers : 40
lat : NN : geometry : planar
lat : NN : lowerbound : surface
lat : NN : upperbound : mirror
mon : W : freedom : frozen
mon : W : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : 0.8
mon : A : chi_W : -0.6
mon : E : freedom : free
mon : E : chi_A : 1.0
mon : E : chi_S : -0.3
mon : S : freedom : free
mol : S : composition : (S)1
mol : S : freedom : solvent
newton : n : tolerance : 1e-12
output : kal : append : false
kal : sys : NN : free_energy
kal : sys : NN : grand_potential
kal : mol : S : mu
"""


def check_enumeration(tol):
    """Polydisperse copolymer vs its explicit per-length enumeration."""
    theta = 3.0
    poly_txt = COPOLY_HEAD + (f"mol : pol : composition : (E)1(A)6\n"
                              f"mol : pol : freedom : restricted\n"
                              f"mol : pol : theta : {theta}\n"
                              "mol : pol : distribution : poisson\n"
                              "kal : mol : pol : mu\nstart\n")
    poly = {k: v[0] for k, v in run(poly_txt).items()}
    sys.path.insert(0, REPO)
    from pysfbox.inputreader import read_input
    from pysfbox.system import System
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.in")
        with open(path, "w") as fh:
            fh.write(poly_txt)
        m = System(read_input(path)[-1]).molecules["pol"]
    f, Nn = m.f, m.Nn
    ns = [n for n in range(len(f)) if f[n] > 0]
    txt = COPOLY_HEAD
    for n in ns:
        txt += (f"mol : L{n} : composition : (E)1(A){n - 1}\n"
                f"mol : L{n} : freedom : restricted\n"
                f"mol : L{n} : theta : {float(theta * f[n] * n / Nn)!r}\n"
                f"kal : mol : L{n} : mu\n")
    enum = {k: v[0] for k, v in run(txt + "start\n").items()}
    mu_avg = sum(f[n] * enum[f"mol:L{n}:mu"] for n in ns) / f[ns].sum()
    worst = max(abs(poly["sys:NN:free_energy"] - enum["sys:NN:free_energy"]),
                abs(poly["sys:NN:grand_potential"]
                    - enum["sys:NN:grand_potential"]),
                abs(poly["mol:pol:mu"] - mu_avg))
    ok = worst < tol
    print(f"{'PASS' if ok else 'FAIL'}  copolymer poly vs per-length "
          f"enumeration ({len(ns)} lengths): max |dF|,|dOmega|,|dmu| = "
          f"{worst:.2e} (tol {tol:g})")
    return ok


def run(text):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "case.in")
        with open(path, "w") as fh:
            fh.write(text)
        env = dict(os.environ, PYTHONPATH=REPO, PYSFBOX_NO_PROGRESS="1")
        subprocess.run([sys.executable, "-m", "pysfbox", path], cwd=d,
                       env=env, check=True, capture_output=True)
        lines = open(os.path.join(d, "case.kal")).read().split("\n")
    names = lines[0].split()
    rows = [[np.nan if t == "NiN" else float(t) for t in l.split()]
            for l in lines[1:] if l.strip()]
    a = np.array(rows)
    return {n: a[:, i] for i, n in enumerate(names)}


def G_of(c):
    G = c["sys:NN:free_energy"].copy()
    for s in ("S", "S2"):
        G -= np.nan_to_num(c[f"mol:{s}:n"] * c[f"mol:{s}:mu"])
    return G


def check_exchange(label, c, mol, tol):
    G, n, mu = G_of(c), c[f"mol:{mol}:n"], c[f"mol:{mol}:mu"]
    worst = 0.0
    for a, b in zip(range(len(n) - 1), range(1, len(n))):
        lhs = (G[b] - G[a]) / (n[b] - n[a])
        rhs = 0.5 * (mu[a] + mu[b])
        worst = max(worst, abs(lhs - rhs))
    ok = worst < tol
    print(f"{'PASS' if ok else 'FAIL'}  {label}: max |dG/dn - mu| = "
          f"{worst:.2e} (tol {tol:g})")
    return ok


def check_legendre(label, c, mols, tol):
    s = c["sys:NN:grand_potential"].copy()
    for m in mols:
        s += np.nan_to_num(c[f"mol:{m}:n"] * c[f"mol:{m}:mu"])
    worst = float(np.max(np.abs(c["sys:NN:free_energy"] - s)))
    ok = worst < tol
    print(f"{'PASS' if ok else 'FAIL'}  {label}: max |F - Omega - sum n mu|"
          f" = {worst:.2e} (tol {tol:g})")
    return ok


def main():
    results = []
    c = run(HEAD_1D + COMMON + TWO_POP + theta_scan("long", 3, 0.05))
    results.append(check_exchange("grafted poly, theta scan", c, "long",
                                  1e-3))
    results.append(check_legendre("grafted poly, Legendre", c,
                                  ("short", "long", "S", "S2"), 1e-5))
    c = run(HEAD_1D + COMMON + TWO_POP + theta_scan("short", 1, 0.05))
    results.append(check_exchange("mono co-grafted with poly", c, "short",
                                  1e-3))
    c = run(FLOATING)
    results.append(check_legendre("floating poly, SZ2/lognormal/normal/"
                                  "flory, Legendre", c, ("pol", "S"), 1e-8))
    results.append(check_enumeration(1e-7))
    print(f"{sum(results)}/{len(results)} identities hold")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
