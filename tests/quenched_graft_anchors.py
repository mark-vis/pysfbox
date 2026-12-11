#!/usr/bin/env python
"""Quenched-grafting anchors (the quenched-grafting theory note of the
development tree; PySFBox extension, no Namics counterpart -- validation
is by independent enumeration and exact identities, not the C++ oracle).

Checks (each prints its number):
  1  single-site graft_sites quenched == single-site-range annealed pinned:
     identical compute_phi/residual at a fixed random x (machine precision)
     and the same end-to-end fixed point (incl. lnGN/F/GP);
  2  multi-site quenched == the explicit k-molecule enumeration (k pinned
     mon types, the old workaround): machine-tier at a matched random x,
     and total phi/F/GP at the independently converged states;
  3  field-independence: first-segment density at each graft site ==
     theta_s/(Q*L(s)) at a RANDOM potential (eq 4.4; NB the 1/Q -- theta_s
     counts all N segments of the chains at s), 1D spherical AND 2D flat;
  4  theta closure sum_s int L*phi = theta at the same random x;
  5  good-solvent laterally-uniform 2D quenched == the 1D brush at the
     solver floor (the nd_scf_reduction pattern);
  7  the raison d'etre: 2D poor solvent, ANNEALED range pinning converges
     to a laterally NON-uniform graft-segment density (migration), while
     QUENCHED holds exactly theta_s/(Q*L(s));
  8  gates raise instructively (non-terminal/multiple pinned, a
     polydisperse quenched chain, the delta role, graft_sites outside
     pinned_range / with annealed grafting, a non-restricted molecule);
  9  BRANCHED molecules (theory section 9, 25 Sep 2026): single-site
     quenched tree == annealed tree (machine precision, random x and
     converged); three sites == the 3-molecule enumeration; the
     field-independent root density theta_s/(N L) and closure; re-rooting
     (pinned LAST, inner graft node) == the re-written composition; a
     tandem comb; y-uniform 2D == 1-D; the gate (two pinned nodes).

(Check numbers follow the development tree's harness; its checks 6 and the
engine parts of 8/9 cover features outside this release.)

Run:  python tests/quenched_graft_anchors.py     (from the repo root)
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from pysfbox.inputreader import read_input                     # noqa: E402
from pysfbox.system import System                              # noqa: E402

TMP = tempfile.mkdtemp(prefix="quench_anchors_")


def build(text, name="case.in"):
    p = os.path.join(TMP, name)
    with open(p, "w") as fp:
        fp.write(text)
    return System(read_input(p)[0])


def match_x(src, dst, x, seg_map=None):
    """Map a species-stacked x from system `src` onto system `dst`,
    matching iteration species by name (seg_map renames dst -> src)."""
    M = src.lat.M
    u = x.reshape(len(src.it_species), M)
    rows = {sp.name: u[i] for i, sp in enumerate(src.it_species)}
    out = np.zeros((len(dst.it_species), M))
    for i, sp in enumerate(dst.it_species):
        key = (seg_map or {}).get(sp.name, sp.name)
        out[i] = rows[key]
    return out.ravel()


ok = True


def check(num, label, value, tol):
    global ok
    good = value <= tol
    ok &= good
    print(f"  [{num}] {label}: {value:.3e}  "
          f"({'OK' if good else f'FAIL, tol {tol:g}'})")
    return good


# ---------------------------------------------------------------- check 1
print("check 1: single-site quenched == single-site annealed")
B1 = """
lat : NN : n_layers : 25
lat : NN : lowerbound : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1;1
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.8
mol : brush : composition : (G)1(A)20
mol : brush : freedom : restricted
mol : brush : theta : 3
{extra}
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
sa = build(B1.format(extra=""))
sq = build(B1.format(extra="mol : brush : grafting : quenched\n"
                           "mol : brush : graft_sites : 1"))
x = 0.3 * np.random.default_rng(0).standard_normal(sa.n_var())
ga = sa.residual(x.copy()); pa = sa.molecules["brush"].phi.copy()
gq = sq.residual(x.copy()); pq = sq.molecules["brush"].phi.copy()
check("1", "phi dev at random x", float(np.abs(pa - pq).max()), 1e-14)
check("1", "residual dev at random x", float(np.abs(ga - gq).max()), 1e-13)
check("1", "lnGN dev at random x",
      abs(sa.molecules["brush"].lnGN - sq.molecules["brush"].lnGN), 1e-12)
sa.solve(tolerance=1e-10)
sq.solve(tolerance=1e-10)
check("1", "converged phi dev",
      float(np.abs(sa.molecules["brush"].phi
                   - sq.molecules["brush"].phi).max()), 1e-9)
check("1", "converged F dev", abs(sa.free_energy() - sq.free_energy()),
      1e-9)
check("1", "converged GP dev",
      abs(sa.grand_potential() - sq.grand_potential()), 1e-9)

# ---------------------------------------------------------------- check 2
print("check 2: multi-site quenched == k-molecule enumeration (spherical)")
B2Q = """
lat : NN : n_layers : 25
lat : NN : geometry : spherical
mon : G : freedom : pinned
mon : G : pinned_range : 1;3
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.8
mol : brush : composition : (G)1(A)15
mol : brush : freedom : restricted
mol : brush : theta : 5
mol : brush : grafting : quenched
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
s2q = build(B2Q)
m2q = s2q.molecules["brush"]
lat2 = s2q.lat
idx2 = m2q._graft_idx
w2 = lat2.L[idx2] / lat2.L[idx2].sum()
lines = ["lat : NN : n_layers : 25",
         "lat : NN : geometry : spherical",
         "mon : A : freedom : free",
         "mon : W : freedom : free",
         "mon : A : chi_W : 0.8"]
for k, z in enumerate((1, 2, 3)):                # graft layers of range 1;3
    lines += [f"mon : G{k} : freedom : pinned",
              f"mon : G{k} : pinned_range : {z};{z}",
              f"mol : b{k} : composition : (G{k})1(A)15",
              "mol : b%d : freedom : restricted" % k,
              f"mol : b{k} : theta : {float(5.0 * w2[k]):.17g}"]
lines += ["mol : W : composition : (W)1", "mol : W : freedom : solvent"]
s2e = build("\n".join(lines))
# matched random field (species by name; every Gk row = the G row)
x2 = 0.4 * np.random.default_rng(1).standard_normal(s2q.n_var())
xe = match_x(s2q, s2e, x2, seg_map={"G0": "G", "G1": "G", "G2": "G"})
s2q.compute_phis(x2.reshape(len(s2q.it_species), lat2.M))
s2e.compute_phis(xe.reshape(len(s2e.it_species), lat2.M))
phi_e = sum(m.phi for nm, m in s2e.molecules.items() if nm.startswith("b"))
check("2", "phi dev at matched random x",
      float(np.abs(m2q.phi - phi_e).max()), 1e-13)
s2q_conv = build(B2Q)
s2e_conv = build("\n".join(lines), name="enum.in")
s2q_conv.solve(tolerance=1e-11)
s2e_conv.solve(tolerance=1e-11)
phi_e = sum(m.phi for nm, m in s2e_conv.molecules.items()
            if nm.startswith("b"))
check("2", "converged total-phi dev",
      float(np.abs(s2q_conv.molecules["brush"].phi - phi_e).max()), 1e-9)
check("2", "converged F dev",
      abs(s2q_conv.free_energy() - s2e_conv.free_energy()), 1e-8)
check("2", "converged GP dev",
      abs(s2q_conv.grand_potential() - s2e_conv.grand_potential()), 1e-8)
# Legendre on the quenched state: F = Omega + sum n*mu (GN_eff booking)
leg = abs(s2q_conv.free_energy()
          - s2q_conv.grand_potential()
          - sum(m.get_theta() / m.Q * s2q_conv.chemical_potential(m)
                for m in s2q_conv.molecules.values()))
check("2", "quenched Legendre F = GP + sum n*mu", leg, 1e-8)

# ------------------------------------------------------------ checks 3 + 4
print("check 3+4: field-independence + theta closure at a random x")
m2q = s2q.molecules["brush"]                     # state at the random x2
th_s = m2q.theta * w2
ref = th_s / (m2q.Q * lat2.L[idx2])
check("3", "1D spherical first-seg == theta_s/(Q L) rel dev",
      float(np.abs(m2q.phi_per_seg["G"][idx2] / ref - 1.0).max()), 1e-13)
check("4", "1D spherical theta closure",
      abs(lat2.weighted_sum(m2q.phi) - m2q.theta), 1e-12)
B3 = """
lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 12
lat : NN : n_layers_y : 10
lat : NN : lowerbound_x : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1,1;1,8
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.7
mol : brush : composition : (G)1(A)9
mol : brush : freedom : restricted
mol : brush : theta : 4
mol : brush : grafting : quenched
mol : brush : graft_sites : 1,2;1,3 + 1,6;1,6
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
s3 = build(B3)
x3 = 0.5 * np.random.default_rng(2).standard_normal(s3.n_var())
s3.compute_phis(x3.reshape(len(s3.it_species), s3.lat.M))
m3 = s3.molecules["brush"]
idx3 = m3._graft_idx
assert len(idx3) == 3, "graft_sites union should select 3 sites"
th3 = m3.theta * s3.lat.L[idx3] / s3.lat.L[idx3].sum()
ref3 = th3 / (m3.Q * s3.lat.L[idx3])
check("3", "2D flat first-seg == theta_s/(Q L) rel dev",
      float(np.abs(m3.phi_per_seg["G"][idx3] / ref3 - 1.0).max()), 1e-13)
check("4", "2D flat theta closure",
      abs(s3.lat.weighted_sum(m3.phi) - m3.theta), 1e-12)

# ---------------------------------------------------------------- check 5
print("check 5: laterally-uniform 2D quenched == 1D brush (reduction)")
B5_1D = """
lat : NN : n_layers : 30
lat : NN : lowerbound : surface
mon : G : freedom : pinned
mon : G : pinned_range : firstlayer
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.5
mol : brush : composition : (G)1(A)25
mol : brush : freedom : restricted
mol : brush : theta : 2.5
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
B5_2D = """
lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 30
lat : NN : n_layers_y : 6
lat : NN : lowerbound_x : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1,1;1,6
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.5
mol : brush : composition : (G)1(A)25
mol : brush : freedom : restricted
mol : brush : theta : 15
mol : brush : grafting : quenched
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
s51 = build(B5_1D); s51.solve(tolerance=1e-10)
s52 = build(B5_2D); s52.solve(tolerance=1e-10)
p1 = s51.molecules["brush"].phi[s51.lat.iv]
p2 = s52.molecules["brush"].phi.reshape(s52.lat.pdims)[s52.lat.iv]
check("5", "2D lateral nonuniformity",
      float(np.abs(p2 - p2[:, :1]).max()), 1e-8)
check("5", "2D quenched vs 1D brush profile dev",
      float(np.abs(p2[:, 0] - p1).max()), 1e-8)

# ---------------------------------------------------------------- check 7
print("check 7: 2D poor solvent -- annealed migrates, quenched cannot")
B7 = """
lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 14
lat : NN : n_layers_y : 12
lat : NN : lowerbound_x : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1,1;1,6
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 1.2
mol : brush : composition : (G)1(A)8
mol : brush : freedom : restricted
mol : brush : theta : 6
{extra}
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
s7a = build(B7.format(extra="")); s7a.solve(tolerance=1e-9)
s7q = build(B7.format(extra="mol : brush : grafting : quenched"))
s7q.solve(tolerance=1e-9)
m7 = s7q.molecules["brush"]
idx7 = m7._graft_idx
ga7 = s7a.molecules["brush"].phi_per_seg["G"][idx7]
mig = float(ga7.max() / ga7.min() - 1.0)
good = mig > 0.10
ok &= good
print(f"  [7] annealed graft-density migration max/min - 1 = {mig:.3f}  "
      f"({'OK (nonuniform, the sliding)' if good else 'FAIL: expected'} "
      f"> 0.10)")
th7 = m7.theta * s7q.lat.L[idx7] / s7q.lat.L[idx7].sum()
ref7 = th7 / (m7.Q * s7q.lat.L[idx7])
check("7", "quenched graft density == theta_s/(Q L) rel dev",
      float(np.abs(m7.phi_per_seg["G"][idx7] / ref7 - 1.0).max()), 1e-12)

# ---------------------------------------------------------------- check 8
print("check 8: gates raise instructively")
QLINES = ("mol : brush : freedom : restricted\n"
          "mol : brush : theta : 2\n"
          "mol : brush : grafting : quenched\n")
HEAD = """
lat : NN : n_layers : 12
mon : G : freedom : pinned
mon : G : pinned_range : 1;2
mon : A : freedom : free
mon : W : freedom : free
"""
TAIL = "mol : W : composition : (W)1\nmol : W : freedom : solvent\n"


def expect_raise(num, label, text, exc, needle):
    global ok
    try:
        s = build(text, name="gate.in")
        # some gates (engines) only fire at solve/setup time
        raise AssertionError("no exception")
    except exc as e:
        good = needle in str(e)
        ok &= good
        print(f"  [{num}] {label}: raises {exc.__name__} "
              f"({'OK' if good else 'FAIL: message lacks ' + repr(needle)})")
    except Exception as e:                        # noqa: BLE001
        ok = False
        print(f"  [{num}] {label}: FAIL -- wrong exception "
              f"{type(e).__name__}: {e}")


expect_raise("8", "non-terminal pinned",
             HEAD + "mol : brush : composition : (A)3(G)1(A)3\n"
             + QLINES + TAIL, NotImplementedError, "TERMINAL")
expect_raise("8", "multiple pinned occurrences",
             HEAD + "mol : brush : composition : (G)2(A)5\n"
             + QLINES + TAIL, NotImplementedError, "exactly ONE")
expect_raise("8", "polydisperse quenched chain",
             HEAD + "mol : brush : composition : (G)1(A)10\n"
             + QLINES + "mol : brush : dispersity : 1.2\n" + TAIL,
             NotImplementedError, "polydisperse")
expect_raise("8", "graft_sites outside pinned_range",
             HEAD + "mol : brush : composition : (G)1(A)6\n"
             + QLINES + "mol : brush : graft_sites : 5\n" + TAIL,
             ValueError, "outside")
expect_raise("8", "graft_sites with annealed grafting",
             HEAD + "mol : brush : composition : (G)1(A)6\n"
             + "mol : brush : freedom : restricted\n"
             + "mol : brush : theta : 2\n"
             + "mol : brush : graft_sites : 1\n" + TAIL,
             ValueError, "grafting : quenched")
expect_raise("8", "non-restricted quenched",
             HEAD + "mol : bad : composition : (A)6\n"
             + "mol : bad : freedom : free\n"
             + "mol : bad : phibulk : 0.01\n"
             + "mol : bad : grafting : quenched\n" + TAIL,
             NotImplementedError, "restricted")
DELTA = (HEAD + "mol : brush : composition : (G)1(A)6\n" + QLINES
         + "mol : O : composition : (A)3\n"
         + "mol : O : freedom : restricted\n"
         + "mol : O : theta : 1\n" + TAIL
         + "sys : NN : constraint : delta\n"
         + "sys : NN : delta_range : (5)\n"
         + "sys : NN : delta_molecules : brush;W\n"
         + "sys : NN : phi_ratio : 1\n")
expect_raise("8", "delta role on a quenched molecule", DELTA,
             NotImplementedError, "delta_molecules")
# ---------------------------------------------------------------- check 9
print("check 9: BRANCHED molecules (theory section 9, 25 Sep 2026)")
H9 = """
lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 12
lat : NN : n_layers_y : 9
lat : NN : lowerbound_x : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1,1;1,9
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.8
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
T9 = "(G)1(A)2[(A)2](A)2[(A)1](A)1"          # 9 segments, two side chains


def mol9(comp, extra="", theta=4.0):
    return (f"mol : b : composition : {comp}\nmol : b : freedom : "
            f"restricted\nmol : b : theta : {theta:.17g}\n{extra}")


Q3 = ("mol : b : grafting : quenched\n"
      "mol : b : graft_sites : 1,2;1,2 + 1,5;1,5 + 1,8;1,8\n")
# 9a: single-site quenched tree == single-site annealed tree
s9a = build(H9.replace("1,1;1,9", "1,4;1,4") + mol9(T9), name="9a_a.in")
s9q = build(H9 + mol9(T9, "mol : b : grafting : quenched\n"
                         "mol : b : graft_sites : 1,4;1,4\n"), name="9a_q.in")
x9 = 0.3 * np.random.default_rng(9).standard_normal(s9a.n_var())
ga = s9a.residual(x9.copy()); pa = s9a.molecules["b"].phi.copy()
gq = s9q.residual(x9.copy()); pq = s9q.molecules["b"].phi.copy()
check("9a", "single-site tree: phi dev at random x",
      float(np.abs(pa - pq).max()), 1e-14)
check("9a", "single-site tree: residual dev at random x",
      float(np.abs(ga - gq).max()), 1e-13)
check("9a", "single-site tree: lnGN dev",
      abs(s9a.molecules["b"].lnGN - s9q.molecules["b"].lnGN), 1e-12)
s9a.solve(tolerance=1e-10)
s9q.solve(tolerance=1e-10)
check("9a", "single-site tree: converged F dev",
      abs(s9a.free_energy() - s9q.free_energy()), 1e-9)
check("9a", "single-site tree: converged GP dev",
      abs(s9a.grand_potential() - s9q.grand_potential()), 1e-9)
# 9b: three sites == the 3-molecule enumeration (matched x + converged)
s9b = build(H9 + mol9(T9, Q3), name="9b_q.in")
enum9 = H9.replace("mon : G : freedom : pinned\n"
                   "mon : G : pinned_range : 1,1;1,9\n", "")
for k, y in enumerate((2, 5, 8)):
    enum9 += (f"mon : G{k} : freedom : pinned\n"
              f"mon : G{k} : pinned_range : 1,{y};1,{y}\n"
              f"mol : b{k} : composition : {T9.replace('(G)', f'(G{k})')}\n"
              f"mol : b{k} : freedom : restricted\n"
              f"mol : b{k} : theta : {4.0 / 3.0:.17g}\n")
s9e = build(enum9, name="9b_e.in")
M9 = s9b.lat.M
x9b = 0.4 * np.random.default_rng(10).standard_normal(s9b.n_var())
xe9 = match_x(s9b, s9e, x9b, seg_map={"G0": "G", "G1": "G", "G2": "G"})
s9b.compute_phis(x9b.reshape(-1, M9))
s9e.compute_phis(xe9.reshape(-1, M9))
phi_e9 = sum(m.phi for nm, m in s9e.molecules.items() if nm.startswith("b"))
check("9b", "3-site tree == enumeration: phi dev at matched x",
      float(np.abs(s9b.molecules["b"].phi - phi_e9).max()), 1e-13)
# 9c: field-independent root density + closure at that random x
m9 = s9b.molecules["b"]
idx9 = m9._graft_idx
L9 = s9b.lat.L
check("9c", "root density == theta_s/(N L) rel dev at random x",
      float(np.abs(m9.phi_per_seg["G"][idx9]
                   / (m9.theta / 3.0 / (m9.N * L9[idx9])) - 1.0).max()),
      1e-13)
check("9c", "theta closure at random x",
      abs(s9b.lat.weighted_sum(m9.phi) - m9.theta), 1e-12)
s9b2 = build(H9 + mol9(T9, Q3), name="9b_q2.in")
s9e2 = build(enum9, name="9b_e2.in")
s9b2.solve(tolerance=1e-11)
s9e2.solve(tolerance=1e-11)
phi_e9 = sum(m.phi for nm, m in s9e2.molecules.items()
             if nm.startswith("b"))
check("9b", "3-site tree == enumeration: converged phi dev",
      float(np.abs(s9b2.molecules["b"].phi - phi_e9).max()), 1e-9)
check("9b", "3-site tree == enumeration: converged F dev",
      abs(s9b2.free_energy() - s9e2.free_energy()), 1e-8)
check("9b", "3-site tree == enumeration: converged GP dev",
      abs(s9b2.grand_potential() - s9e2.grand_potential()), 1e-8)
leg9 = abs(s9b2.free_energy() - s9b2.grand_potential()
           - sum(m.get_theta() / m.Q * s9b2.chemical_potential(m)
                 for m in s9b2.molecules.values()))
check("9b", "quenched tree Legendre F = GP + sum n*mu", leg9, 1e-8)
# 9d: re-rooting -- pinned LAST and an INNER graft node equal the explicitly
# re-written composition (bit-level: same edge products, same walk)
Q2 = ("mol : b : grafting : quenched\n"
      "mol : b : graft_sites : 1,2;1,2 + 1,7;1,7\n")
for lbl, comp_in, comp_ref in (
        ("pinned LAST", "(A)3[(A)2](A)3(G)1", "(G)1(A)4[(A)2](A)2"),
        ("INNER graft node", "(A)2(G)1[(A)3](A)2", "(G)1[(A)2][(A)3](A)2")):
    sr1 = build(H9 + mol9(comp_in, Q2), name="9d_1.in")
    sr2 = build(H9 + mol9(comp_ref, Q2), name="9d_2.in")
    xr = 0.3 * np.random.default_rng(11).standard_normal(sr1.n_var())
    g1 = sr1.residual(xr.copy()); g2 = sr2.residual(xr.copy())
    check("9d", f"re-rooting {lbl}: phi dev",
          float(np.abs(sr1.molecules["b"].phi
                       - sr2.molecules["b"].phi).max()), 1e-14)
    check("9d", f"re-rooting {lbl}: residual dev",
          float(np.abs(g1 - g2).max()), 1e-13)
# 9e: a comb with a TANDEM backbone (the group-repeat sugar of the
# branched 2-D brushes this port was made for), 1-D, one
# site quenched == annealed
H9c = """
lat : NN : n_layers : 30
lat : NN : lowerbound : surface
mon : G : freedom : pinned
mon : G : pinned_range : 1;1
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.5
mol : W : composition : (W)1
mol : W : freedom : solvent
"""
COMB9 = "(G)1((A)1[(A)3[(A)1][(A)1](A)1](A)1)8"
sca = build(H9c + mol9(COMB9), name="9e_a.in")
scq = build(H9c + mol9(COMB9, "mol : b : grafting : quenched\n"),
            name="9e_q.in")
xc = 0.3 * np.random.default_rng(12).standard_normal(sca.n_var())
check("9e", "tandem comb, one site: quenched == annealed residual dev",
      float(np.abs(sca.residual(xc.copy()) - scq.residual(xc.copy())).max()),
      1e-13)
# 9f: y-uniform 2D quenched tree == the 1-D quenched tree at the solver
# floor (3 sites across y, theta x 3; lnGN_eff = lnGN_1D + ln 3 exactly)
H9f1 = H9c.replace("1;1", "1;1") + mol9("(G)1(A)3[(A)2](A)2",
                                        "mol : b : grafting : quenched\n")
H9f2 = """
lat : NN : gradients : 2
lat : NN : geometry : flat
lat : NN : n_layers_x : 30
lat : NN : n_layers_y : 3
lat : NN : lowerbound_x : surface
lat : NN : lowerbound_y : mirror
lat : NN : upperbound_y : mirror
mon : G : freedom : pinned
mon : G : pinned_range : 1,1;1,3
mon : A : freedom : free
mon : W : freedom : free
mon : A : chi_W : 0.5
mol : W : composition : (W)1
mol : W : freedom : solvent
""" + mol9("(G)1(A)3[(A)2](A)2", "mol : b : grafting : quenched\n",
           theta=12.0)
sf1 = build(H9f1, name="9f_1.in")
sf2 = build(H9f2, name="9f_2.in")
sf1.solve(tolerance=1e-11)
sf2.solve(tolerance=1e-11)
check("9f", "y-uniform 2D == 1-D: F/NY dev",
      abs(sf2.free_energy() / 3.0 - sf1.free_energy()), 1e-9)
check("9f", "y-uniform 2D == 1-D: GP/NY dev",
      abs(sf2.grand_potential() / 3.0 - sf1.grand_potential()), 1e-9)
check("9f", "y-uniform 2D == 1-D: lnGN_eff - ln NY dev",
      abs(sf2.molecules["b"].lnGN - np.log(3.0) - sf1.molecules["b"].lnGN),
      1e-9)
# 9h: gates
expect_raise("9h", "two pinned nodes in a tree",
             HEAD + "mol : brush : composition : (G)1(A)3[(G)1(A)2](A)2\n"
             + QLINES + TAIL, NotImplementedError, "exactly ONE")

print()
print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
