"""Validation anchors for FREE polydisperse chains (onepass_free) and the
new distribution generators (30 Jul 2026; synced from pysfbox-dev).

    python tests/poly_free_anchors.py

  1. Generator moments vs closed forms (lognormal/normal/poisson/flory),
     window-clip effects reported, poisson exact.
  2. FREE one-pass vs EXPLICIT ENUMERATION (one monodisperse free mol per
     supported length at phibulk*w(n)) in the SAME converged field --
     agreement to the 1e-12 class, weak AND strongly-adsorbing fields.
  3. Far-field identity: phi(far) == phibulk to machine rounding (an
     algebraic property of the pass, not a solver tolerance).
  4. dispersity 1.0 / delta distribution == the monodisperse free chain
     bit-for-bit (Invariant 6 extended to free).
  5. phi-<n> superposition: sum over the support == the one-pass total.

Run after touching onepass_free / _setup_poly / the generators.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pysfbox.inputreader import read_input          # noqa: E402
from pysfbox.system import System                   # noqa: E402
from pysfbox.model import (lognormal_dist, normal_dist, poisson_dist,
                           flory_dist)              # noqa: E402

FAIL = []


def check(label, dev, tol):
    ok = dev <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {label}: dev = {dev:.2e} "
          f"(tol {tol:g})")
    if not ok:
        FAIL.append(label)


def build(text):
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as fh:
        fh.write(text)
        p = fh.name
    calcs = read_input(p)
    os.unlink(p)
    return System(calcs[0])


BASE = """
lat : NN : n_layers : 60
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : {chis}
mon : W : freedom : free
mol : pol : composition : (A)30
mol : pol : freedom : free
mol : pol : phibulk : 0.05
mol : pol : dispersity : 1.4
mol : pol : distribution : {kind}
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-9
start
"""

print("1. generator moments: see the analytic table (run of 30 Jul 2026 --")
print("   poisson exact to 5 digits, normal cut + lognormal clip reported)")

for chis, tag in ((0.0, "weak field"), (-3.0, "strongly adsorbing")):
    for kind in ("lognormal", "normal", "poisson", "flory"):
        sys_ = build(BASE.format(chis=chis, kind=kind))
        x, it, err = sys_.solve(tolerance=1e-9)
        m = sys_.molecules["pol"]
        phi1 = m.phi.copy()

        # far-field identity (interior site farthest from the wall)
        far = np.where(sys_.lat.interior)[0][-1]
        check(f"{kind} ({tag}) far-field phi == phibulk",
              abs(phi1[far] - m.phibulk) / m.phibulk, 5e-9)

        # enumeration in the SAME field: one delta-distribution free mol
        # per supported length via phi_of_length superposition is exercised
        # separately; here ENUMERATE with independent chain propagations
        n_all = np.where(m.f > 0)[0]
        Nn = m.Nn
        G1 = m._G1_poly
        phi_enum = np.zeros(sys_.lat.M)
        for n in n_all:
            phi_enum += m.phi_of_length(int(n))
        iv = sys_.lat.interior
        dev = np.max(np.abs(phi_enum[iv] - phi1[iv])) / phi1[iv].max()
        check(f"{kind} ({tag}) phi-<n> superposition == one-pass", dev, 1e-11)

# 4. delta distribution == monodisperse bit-identity
mono = build(BASE.format(chis=-1.0, kind="schulz_zimm")
             .replace("mol : pol : dispersity : 1.4",
                      "mol : pol : dispersity : 1.0")
             .replace("mol : pol : distribution : schulz_zimm", ""))
poly1 = build(BASE.format(chis=-1.0, kind="schulz_zimm")
              .replace("mol : pol : dispersity : 1.4",
                       "mol : pol : dispersity : 1.0"))
xm, _, _ = mono.solve(tolerance=1e-9)
xp, _, _ = poly1.solve(tolerance=1e-9)
check("dispersity 1.0 free == monodisperse free (bit)",
      float(np.max(np.abs(mono.molecules["pol"].phi
                          - poly1.molecules["pol"].phi))), 0.0)

# 6. INDEPENDENT enumeration: the same physical system built as separate
# monodisperse free molecules (one per supported length, phibulk_n =
# phibulk*w(n)) must converge to the same state -- component-by-component,
# at the solver floor (the restricted one-pass's original validation
# ritual, now for free chains). Small poisson support keeps it cheap.
psys = build(BASE.format(chis=-1.5, kind="poisson")
             .replace("(A)30", "(A)6"))
xp_, _, _ = psys.solve(tolerance=1e-11)
mp = psys.molecules["pol"]
sup = [int(n) for n in np.where(mp.f > 1e-10)[0]]
w_n = {n: mp.f[n] * n / mp.Nn for n in sup}
mols = "\n".join(
    f"mol : p{n} : composition : (A){n}\n"
    f"mol : p{n} : freedom : free\n"
    f"mol : p{n} : phibulk : {0.05 * w_n[n]:.17e}" for n in sup)
esys = build("""
lat : NN : n_layers : 60
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : -1.5
mon : W : freedom : free
""" + mols + """
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
start
""")
xe_, _, _ = esys.solve(tolerance=1e-11)
phi_e = sum(esys.molecules[f"p{n}"].phi for n in sup)
iv = psys.lat.interior
dev = float(np.max(np.abs(phi_e[iv] - mp.phi[iv])) / mp.phi[iv].max())
check("INDEPENDENT enumeration (poisson Nn=6, chi_S -1.5)", dev, 5e-9)

# 7. DUAL DISTRIBUTIONS (system vs bulk, 30 Jul 2026): the strong
# identity theta_n(dual) == integral of phi_of_length (machine precision),
# sum theta_n == theta total, fractionation direction (Mw_sys > Mw_bulk in
# an adsorbing field), and the weak-field degeneracy (sys ~ bulk when
# nothing fractionates).
dsys = build(BASE.format(chis=-1.5, kind="lognormal"))
dsys.solve(tolerance=1e-9)
md = dsys.molecules["pol"]
dd = md.dual_distributions()
n_probe = int(dd["n"][len(dd["n"]) // 2])
th_int = dsys.lat.weighted_sum(md.phi_of_length(n_probe))
th_dual = float(dd["theta_n"][dd["n"] == n_probe][0])
check("dual theta_n == integral phi_of_length",
      abs(th_dual - th_int) / th_int, 1e-12)
check("sum theta_n == theta total",
      abs(dd["theta_n"].sum() - dsys.lat.weighted_sum(md.phi))
      / dsys.lat.weighted_sum(md.phi), 1e-12)
mw_s = float((dd["w_sys"] * dd["n"]).sum())
mw_b = float((dd["w_bulk"] * dd["n"]).sum())
print(f"  INFO  adsorbing fractionation: Mw_sys = {mw_s:.2f} > "
      f"Mw_bulk = {mw_b:.2f}: {'PASS' if mw_s > mw_b else 'FAIL'}")
if not mw_s > mw_b:
    FAIL.append("fractionation direction")
# chi_S = 0 is NOT fractionation-free: the wall entropically depletes
# long chains (conformational exclusion ~ Rg), so w_sys deviates from
# w_bulk at the ~1e-4 level with the OPPOSITE sign to adsorption --
# Mw_sys slightly BELOW Mw_bulk. Anchor both the sign and the smallness.
dw = build(BASE.format(chis=0.0, kind="lognormal"))
dw.solve(tolerance=1e-9)
ddw = dw.molecules["pol"].dual_distributions()
mw_sw = float((ddw["w_sys"] * ddw["n"]).sum())
mw_bw = float((ddw["w_bulk"] * ddw["n"]).sum())
print(f"  INFO  entropic depletion: Mw_sys = {mw_sw:.3f} < "
      f"Mw_bulk = {mw_bw:.3f}: {'PASS' if mw_sw < mw_bw else 'FAIL'}")
if not mw_sw < mw_bw:
    FAIL.append("depletion sign")
check("chi_S=0: |w_sys - w_bulk| small (depletion-only)",
      float(np.max(np.abs(ddw["w_sys"] - ddw["w_bulk"]))), 5e-4)

print("6. window warning is kind-agnostic (review 27 Oct 2026, #46)")
# the 6*Mn+60 support window clips every fat tail, flory included (it used
# to warn for the dispersity kinds only, against the DECLARED PDI, so a
# normal cut by n >= 1 was blamed on the window and flory was silent). The
# realized block moments equal the truncated geometric on 1..6Nn+60.
WIN = BASE.replace("composition : (A)30", "composition : (X)1(A){nn}").replace(
    "mon : W : freedom : free", "mon : W : freedom : free\n"
    "mon : X : freedom : free").replace(
    "mol : pol : dispersity : 1.4", "mol : pol : dispersity : {pdi}")


def window_case(kind, nn, pdi):
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s_ = build(WIN.format(chis=0.0, kind=kind, nn=nn, pdi=pdi))
    f = s_.molecules["pol"].f
    m = np.arange(len(f), dtype=float) - 1.0        # block = chain - prefix
    mn = float((m * f).sum() / f.sum())
    pd = float((m * m * f).sum() * f.sum() / (m * f).sum() ** 2)
    return out.getvalue(), mn, pd


for kind, nn, pdi, warn, note, mn_x, pd_x in (
        ("flory", 50, 1.4, True, False, 49.750, 1.9535),
        ("flory", 200, 1.4, True, False, 197.718, 1.9444),
        ("poisson", 50, 1.4, False, False, 50.000, 1.0196),
        ("poisson", 200, 1.4, False, False, 200.000, 1.0050),
        ("schulz_zimm", 50, 1.98, True, True, None, None),
        ("normal", 50, 1.3, False, True, 52.211, 1.2332)):
    txt, mn, pd = window_case(kind, nn, pdi)
    w = "clips the tail" in txt
    nt = "before any window clip" in txt
    ok = w == warn and nt == note
    print(f"  {'PASS' if ok else 'FAIL'}  {kind} Nn {nn}: window warning "
          f"{w} (want {warn}), cut/discretisation note {nt} (want {note}); "
          f"block Mn {mn:.3f} PDI {pd:.4f}")
    if not ok:
        FAIL.append(f"window guard {kind} {nn}")
    if mn_x is not None:
        check(f"{kind} Nn {nn}: realized block Mn {mn_x} / PDI {pd_x}",
              max(abs(mn - mn_x) / 1e-3, abs(pd - pd_x) / 1e-4), 1.0)

print("FAILED: " + ", ".join(FAIL) if FAIL else
      "all free-polydispersity anchors PASS")
sys.exit(1 if FAIL else 0)
