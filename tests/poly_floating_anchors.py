"""Validation anchors for THETA-SPECIFIED FLOATING RESTRICTED polydisperse
chains (30 Jul 2026; synced from pysfbox-dev).

    python tests/poly_floating_anchors.py

  1. Ideal/uniform limit: phi uniform = theta/V and implied phibulk =
     theta/V to machine rounding (and the u = 0 guess is already the exact
     fixed point -- the lag-free signature).
  2. INDEPENDENT ENUMERATION (the decisive anchor): the same physical
     system built as one MONODISPERSE restricted floating molecule per
     supported length (theta_n = theta*w(n)), each using the pre-existing
     validated monodisperse implied-bulk path, converges to the same state
     -- total phi, per-length phi, implied bulks, species references.
  3. FREE <-> RESTRICTED DUALITY: solve free poly at phibulk p; declare the
     realized SYSTEM distribution + theta* as a restricted molecule -> the
     same state, implied phibulk == p. (Declaring the free case's f would
     pin the WRONG side -- the distributions must correspond.)
  4. Dual-output consistency: sum_n phib_n == m.phibulk; theta_exc,n =
     theta_n - phib_n*V sums to theta_exc (the micelle fractionation
     corollary's bookkeeping).
  5. Consistency of the one-pass with phi_of_length superposition in the
     converged field.

Run after touching onepass_brush / _compute_phi_poly / _update_bulk's
poly branches.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pysfbox.inputreader import read_input          # noqa: E402
from pysfbox.system import System                   # noqa: E402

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
lat : NN : n_layers : 50
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : {chis}
mon : W : freedom : free
mol : pol : composition : (A)20
mol : pol : freedom : {freedom}
mol : pol : {amount}
mol : pol : dispersity : 1.4
mol : pol : distribution : {kind}
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
start
"""

# ---- 1. ideal/uniform limit --------------------------------------------
s = build("""
lat : NN : n_layers : 40
lat : NN : geometry : planar
mon : A : freedom : free
mon : W : freedom : free
mol : pol : composition : (A)30
mol : pol : freedom : restricted
mol : pol : theta : 2.0
mol : pol : dispersity : 1.4
mol : W : composition : (W)1
mol : W : freedom : solvent
start
""")
x, it, err = s.solve(tolerance=1e-11)
m = s.molecules["pol"]
V = s.lat.volume
check("uniform limit: phi == theta/V everywhere",
      float(np.max(np.abs(m.phi[s.lat.iv] - 2.0 / V)) / (2.0 / V)), 1e-13)
check("uniform limit: implied phibulk == theta/V",
      abs(m.phibulk - 2.0 / V) / (2.0 / V), 1e-13)
print(f"  INFO  uniform limit converged in {it} iterations "
      f"(0 = the lag-free signature)")

# ---- 2. independent enumeration ----------------------------------------
# poisson (small support) keeps the enumerated system affordable
psys = build(BASE.format(chis=-1.5, freedom="restricted",
                         amount="theta : 1.2", kind="poisson")
             .replace("(A)20", "(A)6"))
psys.solve(tolerance=1e-11)
mp = psys.molecules["pol"]
sup = [int(n) for n in np.where(mp.f > 1e-10)[0]]
th_n = {n: 1.2 * mp.f[n] * n / mp.Nn for n in sup}
mols = "\n".join(
    f"mol : p{n} : composition : (A){n}\n"
    f"mol : p{n} : freedom : restricted\n"
    f"mol : p{n} : theta : {th_n[n]:.17e}" for n in sup)
esys = build("""
lat : NN : n_layers : 50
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
esys.solve(tolerance=1e-11)
phi_e = sum(esys.molecules[f"p{n}"].phi for n in sup)
iv = psys.lat.interior
check("ENUMERATION: total phi (poisson Nn=6, chi_S -1.5)",
      float(np.max(np.abs(phi_e[iv] - mp.phi[iv])) / mp.phi[iv].max()),
      5e-9)
pb_e = sum(esys.molecules[f"p{n}"].phibulk for n in sup)
check("ENUMERATION: implied phibulk sum",
      abs(pb_e - mp.phibulk) / mp.phibulk, 5e-9)
# per-length phi against the enumerated components, in the ONE-PASS field
dev_len = max(
    float(np.max(np.abs(mp.phi_of_length(n)[iv]
                        - esys.molecules[f"p{n}"].phi[iv]))
          / max(esys.molecules[f"p{n}"].phi[iv].max(), 1e-300))
    for n in sup)
check("ENUMERATION: per-length phi_of_length", dev_len, 5e-8)
# per-length implied bulk vs the dual output
dd = mp.dual_distributions()
pb_dual = {int(n): p for n, p in zip(dd["n"], dd["phib_n"])}
dev_pb = max(abs(pb_dual[n] - esys.molecules[f"p{n}"].phibulk)
             / esys.molecules[f"p{n}"].phibulk for n in sup)
check("ENUMERATION: per-length implied bulk (dual)", dev_pb, 5e-8)
# species bulk references
dev_seg = max(abs(psys.phibulk_seg[k] - esys.phibulk_seg[k])
              for k in psys.phibulk_seg)
check("ENUMERATION: phibulk_seg references", dev_seg, 1e-10)

# ---- 2b. DIBLOCK enumeration: exercises the prefix branch of the bulk
# species split (phibulk_seg[pre] += cb) that homopolymers cannot see ----
dsys = build(BASE.format(chis=-1.5, freedom="restricted",
                         amount="theta : 1.2", kind="poisson")
             .replace("mol : pol : composition : (A)20",
                      "mol : pol : composition : (E)1(A)6")
             .replace("mon : W : freedom : free",
                      "mon : W : freedom : free\nmon : E : freedom : free\n"
                      "mon : E : chi_S : -0.5"))
dsys.solve(tolerance=1e-11)
md = dsys.molecules["pol"]
supd = [int(n) for n in np.where(md.f > 1e-10)[0]]
thd = {n: 1.2 * md.f[n] * n / md.Nn for n in supd}
molsd = "\n".join(
    f"mol : p{n} : composition : (E)1(A){n - 1}\n"
    f"mol : p{n} : freedom : restricted\n"
    f"mol : p{n} : theta : {thd[n]:.17e}" for n in supd)
edsys = build("""
lat : NN : n_layers : 50
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : -1.5
mon : W : freedom : free
mon : E : freedom : free
mon : E : chi_S : -0.5
""" + molsd + """
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
start
""")
edsys.solve(tolerance=1e-11)
phi_ed = sum(edsys.molecules[f"p{n}"].phi for n in supd)
check("DIBLOCK enumeration: total phi",
      float(np.max(np.abs(phi_ed[iv] - md.phi[iv])) / md.phi[iv].max()),
      5e-9)
dev_segd = max(abs(dsys.phibulk_seg[k] - edsys.phibulk_seg[k])
               for k in dsys.phibulk_seg)
check("DIBLOCK enumeration: phibulk_seg (prefix split)", dev_segd, 1e-10)
check("DIBLOCK enumeration: implied phibulk",
      abs(sum(edsys.molecules[f"p{n}"].phibulk for n in supd)
          - md.phibulk) / md.phibulk, 5e-9)

# ---- 2c. CHARGED enumeration: a floating restricted polyelectrolyte
# (charged backbone, NEUTRAL prefix, salt + neutralizer) vs per-length
# monodisperse enumeration -- validates the field-dependent bulk-CHARGE
# split in _update_bulk (A = cb*(v_pre+v_term) + (pb-(P+S)cb)*v_b) ----
CH = """
lat : NN : n_layers : 40
lat : NN : geometry : planar
lat : NN : lowerbound : surface
lat : NN : bondlength : 3e-10
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : E : freedom : free
mon : A : freedom : free
mon : A : valence : -0.3
mon : A : chi_S : -1.0
mon : Na : freedom : free
mon : Na : valence : 1
mon : Cl : freedom : free
mon : Cl : valence : -1
mon : W : freedom : free
{mols}
mol : salt : composition : (Na)1
mol : salt : phibulk : 0.01
mol : salt : freedom : free
mol : neut : composition : (Cl)1
mol : neut : freedom : neutralizer
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
start
"""
csys = build(CH.format(mols="""
mol : pe : composition : (E)1(A)6
mol : pe : freedom : restricted
mol : pe : theta : 0.8
mol : pe : dispersity : 1.2
mol : pe : distribution : poisson
"""))
csys.solve(tolerance=1e-11)
mc = csys.molecules["pe"]
supc = [int(n) for n in np.where(mc.f > 1e-10)[0]]
thc = {n: 0.8 * mc.f[n] * n / mc.Nn for n in supc}
molsc = "\n".join(
    f"mol : p{n} : composition : (E)1(A){n - 1}\n"
    f"mol : p{n} : freedom : restricted\n"
    f"mol : p{n} : theta : {thc[n]:.17e}" for n in supc)
ecsys = build(CH.format(mols=molsc))
ecsys.solve(tolerance=1e-11)
phi_ec = sum(ecsys.molecules[f"p{n}"].phi for n in supc)
ivc = csys.lat.interior
check("CHARGED enumeration: total phi (PE diblock, salt+neutralizer)",
      float(np.max(np.abs(phi_ec[ivc] - mc.phi[ivc])) / mc.phi[ivc].max()),
      5e-9)
check("CHARGED enumeration: neutralizer bulk (exact-A split)",
      abs(csys.molecules["neut"].phibulk
          - ecsys.molecules["neut"].phibulk)
      / ecsys.molecules["neut"].phibulk, 5e-9)
check("CHARGED enumeration: psi profile",
      float(np.max(np.abs(csys.psi[ivc] - ecsys.psi[ivc]))
            / max(np.abs(ecsys.psi[ivc]).max(), 1e-12)), 5e-8)

# ---- 3. free <-> restricted duality ------------------------------------
fsys = build(BASE.format(chis=-2.0, freedom="free",
                         amount="phibulk : 0.03", kind="lognormal"))
fsys.solve(tolerance=1e-11)
mf = fsys.molecules["pol"]
theta_star = float(fsys.lat.weighted_sum(mf.phi))
ddf = mf.dual_distributions()
# restricted twin: declare theta* and the free case's REALIZED SYSTEM
# distribution (f_sys scattered onto the support)
rsys = build(BASE.format(chis=-2.0, freedom="restricted",
                         amount=f"theta : {theta_star:.17e}",
                         kind="lognormal"))
mr = rsys.molecules["pol"]
f_new = np.zeros(len(mr.f))
f_new[ddf["n"]] = ddf["f_sys"]
mr.f = f_new
mr.Nn = float(np.dot(np.arange(len(f_new)), f_new))
mr.N = mr.Nn
rsys.solve(tolerance=1e-11)
check("DUALITY: restricted(theta*, f_sys) reproduces free(phibulk) phi",
      float(np.max(np.abs(mr.phi[iv] - mf.phi[iv])) / mf.phi[iv].max()),
      1e-8)
check("DUALITY: implied phibulk == declared free phibulk",
      abs(mr.phibulk - 0.03) / 0.03, 1e-8)

# ---- 4. dual-output consistency + theta_exc bookkeeping ----------------
asys = build(BASE.format(chis=-2.0, freedom="restricted",
                         amount="theta : 1.0", kind="lognormal"))
asys.solve(tolerance=1e-11)
ma = asys.molecules["pol"]
dda = ma.dual_distributions()
check("dual: sum phib_n == implied phibulk",
      abs(dda["phib_n"].sum() - ma.phibulk) / ma.phibulk, 1e-10)
check("dual: sum theta_n == theta",
      abs(dda["theta_n"].sum() - 1.0), 1e-10)
tex_n = dda["theta_n"] - dda["phib_n"] * asys.lat.volume
check("theta_exc,n sums to theta_exc (micelle-fractionation corollary)",
      abs(tex_n.sum() - ma.get_theta_exc())
      / max(abs(ma.get_theta_exc()), 1e-10), 1e-9)

# ---- 5. superposition in the converged field ---------------------------
sup_a = [int(n) for n in np.where(ma.f > 0)[0]]
phi_sup = sum(ma.phi_of_length(n) for n in sup_a)
check("phi_of_length superposition == one-pass",
      float(np.max(np.abs(phi_sup[iv] - ma.phi[iv])) / ma.phi[iv].max()),
      1e-12)

# ---- 6. the *_bulk side of a GRAFTED brush (review 27 Oct 2026, #72) ----
# A pinned restricted poly brush has kal phibulk 0, yet Mn_bulk/PDI_bulk
# (theta_n/GN_n, normalised) are the length distribution of the reservoir
# in exchange equilibrium through a length-independent anchoring: the same
# chains made FLOATING and adsorbed by their G end (chi_S -> -inf) converge
# onto the pinned values as their real phibulk vanishes.
print("6. grafted brush *_bulk == the limit of an end-adsorbed reservoir")
GRAFT = """
lat : L : gradients : 1
lat : L : n_layers : 30
lat : L : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
{gmon}
mon : A : freedom : free
mon : A : chi_W : 0.4
mon : W : freedom : free
mol : pol : composition : (G)1(A)15
mol : pol : freedom : restricted
mol : pol : theta : 2
mol : pol : dispersity : 1.3
mol : W : composition : (W)1
mol : W : freedom : solvent
start
"""
res = {}
for tag, gmon in (("pinned", "mon : G : freedom : pinned\n"
                              "mon : G : pinned_range : 1;1"),
                  ("floating", "mon : G : freedom : free\n"
                               "mon : G : chi_S : -100")):
    sg = build(GRAFT.format(gmon=gmon))
    sg.solve(tolerance=1e-10)
    res[tag] = {p: sg.get_value("mol", "pol", p)[1]
                for p in ("phibulk", "Mn", "Mn_bulk", "PDI_bulk")}
    print(f"  INFO  {tag}: " + ", ".join(f"{k} {v:.6g}"
                                         for k, v in res[tag].items()))
pin, flo = res["pinned"], res["floating"]
check("pinned kal phibulk == 0", abs(pin["phibulk"]), 0.0)
check("floating end-adsorbed phibulk < 1e-4", flo["phibulk"], 1e-4)
check("Mn_bulk(floating) == Mn_bulk(pinned) (rel)",
      abs(flo["Mn_bulk"] - pin["Mn_bulk"]) / pin["Mn_bulk"], 5e-4)
check("PDI_bulk(floating) == PDI_bulk(pinned)",
      abs(flo["PDI_bulk"] - pin["PDI_bulk"]), 1e-4)
check("the reservoir is enriched in long chains (Mn_bulk > Mn + 5)",
      0.0 if pin["Mn_bulk"] > pin["Mn"] + 5 else 1.0, 0.0)

print("FAILED: " + ", ".join(FAIL) if FAIL else
      "all floating-restricted-poly anchors PASS")
sys.exit(1 if FAIL else 0)
