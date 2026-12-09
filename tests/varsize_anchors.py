"""Validation anchors for VARIABLE SEGMENT SIZE (`mon : X : seg_size`;
synced from pysfbox-dev, 9 Dec 2026). Sections 1-7: sized SINGLE-SEGMENT
molecules; section 8: mixed-size linear chains.

  1. v = 1 reduction: declaring `seg_size : b` changes nothing, bit-level.
  2. Uniform ideal mixture: 0-iteration self-consistency, phi = theta/V,
     and mu == the sized-FH closed form ln phi + 1 - Q sum phi_j/Q_j at
     machine precision, for v = 8 and v = 1/8 species.
  3. dF/dtheta == the EXCHANGE potential mu_i/Q_i - mu_s/Q_s by finite
     difference (incompressible box: added volume expels solvent).
  4. Legendre F = Omega + sum n mu on an inhomogeneous sized case
     (wall + chi), and on a CHARGED sized-ion case.
  5. FLORY-HUGGINS PHASE BEHAVIOR (Mark's anchor): two monomeric species
     with v_A = 8, v_W = 1 demix exactly like FH with r_i = v_i --
     coexistence compositions from a step-seeded SCF interface match the
     independently hand-solved sized-FH binodal (equal mu_A AND mu_W).
     The critical point sits at chi_c = (1/sqrt(v_A)+1/sqrt(v_W))^2/2
     = 0.9161, phi_c,A = 1/(1+sqrt(8)) = 0.2612 -- size asymmetry the
     v = 1 code cannot produce.
  6. Sized monomer vs v-mer chain: same Q -> identical bulk ideal mu;
     different interface structure (the chain has conformational
     entropy) -- both signs asserted.
  7. Charged sized ions: electroneutral bulk with the per-volume charge
     bookkeeping; Legendre closes.
  8. Mixed-size chains (per-bond uniform-projection stencils): the
     m = fjc / m = 1 stencil identifications, the ideal chain (uniform,
     GN = V, sized-FH mu), an independent brute-force propagator (dense
     stencil matrices) for GN and the full phi profile, the exchange
     dF/dtheta, and FJC 5 vs 9 refinement consistency.

Run after touching seg_size handling (model.Segment / Molecule.Q and
_mixed_bond_stencils, lattice.bond_weights, system.compute_phis G1
exponents, _electrostatics, the thermodynamic layer):

    python tests/varsize_anchors.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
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


# ---- 1. v = 1 reduction (bit-level) ------------------------------------
PLAIN = """
lat : NN : n_layers : 40
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : -1.0
mon : A : chi_W : 0.5
mon : W : freedom : free
mol : pol : composition : (A)20
mol : pol : freedom : restricted
mol : pol : theta : 2.0
mol : W : composition : (W)1
mol : W : freedom : solvent
start
"""
a = build(PLAIN)
b = build(PLAIN.replace("mon : W : freedom : free",
                        "mon : W : freedom : free\nmon : W : seg_size : b"))
a.solve(tolerance=1e-9)
b.solve(tolerance=1e-9)
check("v=1 reduction: seg_size 'b' is bit-identical",
      float(np.max(np.abs(a.segments["A"].phi - b.segments["A"].phi))), 0.0)
check("v=1 reduction: identical F",
      abs(a.free_energy() - b.free_energy()), 0.0)

# ---- 2. uniform ideal mixture, big AND small species -------------------
for slin, tag in (("2", "v=8"), ("0.5", "v=1/8")):
    s = build(f"""
lat : NN : n_layers : 30
lat : NN : geometry : planar
mon : A : freedom : free
mon : A : seg_size : {slin}
mon : W : freedom : free
mol : big : composition : (A)1
mol : big : freedom : restricted
mol : big : theta : 6.0
mol : W : composition : (W)1
mol : W : freedom : solvent
start
""")
    x, it, err = s.solve(tolerance=1e-11)
    mA, mW = s.molecules["big"], s.molecules["W"]
    V = s.lat.volume
    phiA = 6.0 / V
    S2 = phiA / mA.Q + (1 - phiA) / mW.Q
    check(f"uniform ideal ({tag}): phi == theta/V, 0-it "
          f"(got {it} its)",
          float(np.max(np.abs(mA.phi[s.lat.iv] - phiA))) + it, 1e-14)
    check(f"uniform ideal ({tag}): mu_A == sized FH",
          abs(s.chemical_potential(mA)
              - (np.log(phiA) + 1 - mA.Q * S2)), 1e-12)
    check(f"uniform ideal ({tag}): mu_W == sized FH",
          abs(s.chemical_potential(mW)
              - (np.log(1 - phiA) + 1 - mW.Q * S2)), 1e-12)

# ---- 3 + 4. exchange dF/dtheta + Legendre (neutral wall case) ----------
WALL = """
lat : NN : n_layers : 30
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : seg_size : 0.5
mon : A : chi_S : -1.0
mon : A : chi_W : 0.4
mon : W : freedom : free
mol : dis : composition : (A)1
mol : dis : freedom : restricted
mol : dis : theta : {th}
mol : W : composition : (W)1
mol : W : freedom : solvent
start
"""
th0, dth = 1.5, 1e-5
Fs = []
for th in (th0 - dth, th0 + dth):
    s = build(WALL.format(th=th))
    s.solve(tolerance=1e-12)
    Fs.append(s.free_energy())
s = build(WALL.format(th=th0))
s.solve(tolerance=1e-12)
md, mw = s.molecules["dis"], s.molecules["W"]
fd = (Fs[1] - Fs[0]) / (2 * dth)
exch = s.chemical_potential(md) / md.Q - s.chemical_potential(mw) / mw.Q
check("dF/dtheta == exchange potential mu_d/Q_d - mu_w/Q_w",
      abs(fd - exch) / abs(exch), 1e-7)
n_mu = sum(s.lat.weighted_sum(m.phi) / m.Q * s.chemical_potential(m)
           for m in s.molecules.values())
check("Legendre F = GP + sum n mu (sized displacer + wall)",
      abs(s.free_energy() - s.grand_potential() - n_mu), 1e-10)

# ---- 5. FLORY-HUGGINS PHASE BEHAVIOR -----------------------------------
# MILD quench on purpose (chi/chi_c = 1.09): the SF lattice's coexistence
# equals the FH binodal up to the INTERFACE-PINNING lattice artifact (the
# discrete interface breaks translational invariance; documented in the
# Namics manual as "a lattice artefact ... most notable in the grand
# potential", their motivation for fjc refinement). Measured 30 Jul 2026:
# the artifact exists at v = 1 too (chi/chi_c = 1.2 monomer-monomer:
# rel 1.1e-3, omega imbalance 2.9e-4) and grows with quench depth (sharp
# interfaces); at chi/chi_c = 1.09 it is < 1e-5 and the omega imbalance
# < 1e-7, while CHEMICAL equilibrium (shared-C) is exact at 1e-16 and
# dF/dtheta == exchange mu at 1e-9 on the SAME states -- the artifact is
# mechanical/discretization, never thermodynamic bookkeeping.
qA, qW, chi = 8.0, 1.0, 1.0       # chi_c = 0.9161


def mu_pair(phi):
    Ssum = phi / qA + (1 - phi) / qW
    muA = np.log(phi) + 1 - qA * Ssum + qA * chi * (1 - phi) ** 2
    muW = np.log(1 - phi) + 1 - qW * Ssum + qW * chi * phi ** 2
    return muA, muW


def binodal():
    """Hand-rolled 2x2 Newton on equal-mu conditions (pure numpy)."""
    lo, hi = 0.05, 0.75            # starting guesses either side of phi_c
    for _ in range(400):
        f = np.array([mu_pair(lo)[0] - mu_pair(hi)[0],
                      mu_pair(lo)[1] - mu_pair(hi)[1]])
        eps = 1e-8
        J = np.zeros((2, 2))
        for j, (dl, dh) in enumerate(((eps, 0.0), (0.0, eps))):
            fp = np.array([mu_pair(lo + dl)[0] - mu_pair(hi + dh)[0],
                           mu_pair(lo + dl)[1] - mu_pair(hi + dh)[1]])
            J[:, j] = (fp - f) / eps
        step = np.linalg.solve(J, -f)
        step = np.clip(step, -0.05, 0.05)
        lo, hi = float(np.clip(lo + step[0], 1e-6, 0.9999)), \
            float(np.clip(hi + step[1], 1e-6, 0.9999))
        if np.max(np.abs(f)) < 1e-13:
            break
    return lo, hi


phi_lo, phi_hi = binodal()
print(f"  INFO  sized-FH binodal (v_A=8, v_W=1, chi={chi}): "
      f"phi_A' = {phi_lo:.8f}, phi_A'' = {phi_hi:.8f} "
      f"(chi_c = {(1/np.sqrt(qA) + 1/np.sqrt(qW))**2/2:.4f}, "
      f"phi_c = {1/(1+np.sqrt(qA/qW)):.4f})")

DEMIX = """
lat : NN : n_layers : 200
lat : NN : geometry : planar
mon : A : freedom : free
mon : A : seg_size : 2
mon : A : chi_W : 1.0
mon : W : freedom : free
mol : big : composition : (A)1
mol : big : freedom : restricted
mol : big : theta : {th}
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
newton : n : iterationlimit : 40000
start
"""
sd = build(DEMIX.format(th=70.0))            # mean phi between the branches
# step seed: A-rich left, A-poor right (u_A low left; u_W opposite)
M = sd.lat.M
x0 = np.zeros(sd.n_var())
step = np.where(np.arange(M) < M // 2, -0.4, 0.4)
x0[:M] = step * sd.ksam                       # species A block
x0[M:2 * M] = -step * sd.ksam                 # species W block
xs, it, err = sd.solve(x0=x0, tolerance=1e-11, iterationlimit=40000)
mA = sd.molecules["big"]
iv = np.where(sd.lat.interior)[0]
phi_left = mA.phi[iv[3]]                      # far field, left slab
phi_right = mA.phi[iv[-4]]                    # far field, right slab
lo_s, hi_s = sorted((phi_left, phi_right))
check("FH binodal: SCF coexistence phi' (dilute branch)",
      abs(lo_s - phi_lo) / phi_lo, 5e-5)
check("FH binodal: SCF coexistence phi'' (dense branch)",
      abs(hi_s - phi_hi) / phi_hi, 5e-5)
gpd = sd.grand_potential_density()
print(f"  INFO  interface-pinning artifact indicator: omega imbalance "
      f"{gpd[iv[3]] - gpd[iv[-4]]:.1e} (mild quench -> ~1e-7)")
# mu equality across the interface comes free (one System); the sharp
# check: the coexistence mu equals the analytic binodal mu
muA_b, muW_b = mu_pair(phi_lo)
check("FH binodal: mu_A at coexistence",
      abs(sd.chemical_potential(mA) - muA_b) / abs(muA_b), 5e-5)

# ---- 6. sized monomer vs v-mer chain -----------------------------------
CH = """
lat : NN : n_layers : 40
lat : NN : geometry : planar
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
{sized}
mon : W : freedom : free
mol : oct : composition : {comp}
mol : oct : freedom : restricted
mol : oct : theta : 4.0
mol : W : composition : (W)1
mol : W : freedom : solvent
start
"""
s_mono = build(CH.format(sized="mon : A : seg_size : 2",
                         comp="(A)1"))
s_chain = build(CH.format(sized="", comp="(A)8"))
s_mono.solve(tolerance=1e-11)
s_chain.solve(tolerance=1e-11)
m1, m8 = s_mono.molecules["oct"], s_chain.molecules["oct"]
assert m1.Q == m8.Q == 8.0
mu1 = s_mono.chemical_potential(m1)
mu8 = s_chain.chemical_potential(m8)
# same Q, chi-free, same theta -> the IDEAL bulk mu parts agree; lnGN
# differs by the chain's conformational entropy near the wall. In the
# BULK (uniform far field) both reduce to ln phib + 1 - Q sum phi/Q --
# compare via the closed form at each one's own realized phibulk.
for tag, ss, mm, mu in (("monomer", s_mono, m1, mu1),
                        ("chain", s_chain, m8, mu8)):
    pb = mm.phibulk
    S6 = sum(m.phibulk / m.Q for m in ss.molecules.values())
    check(f"v-mer pair ({tag}): mu == sized FH at its own bulk",
          abs(mu - (np.log(pb) + 1 - mm.Q * S6)) / abs(mu), 1e-8)
d1 = s_mono.lat.weighted_sum(m1.phi * np.arange(len(m1.phi))) \
    / s_mono.lat.weighted_sum(m1.phi)
d8 = s_chain.lat.weighted_sum(m8.phi * np.arange(len(m8.phi))) \
    / s_chain.lat.weighted_sum(m8.phi)
print(f"  INFO  wall depletion, mean position: sized monomer {d1:.3f} vs "
      f"8-mer chain {d8:.3f} (chain depletes more: "
      f"{'PASS' if d8 > d1 else 'FAIL'} -- conformational entropy)")
if not d8 > d1:
    FAIL.append("v-mer structure sign")

# ---- 7. charged sized ions + Legendre ----------------------------------
ION = """
lat : NN : n_layers : 40
lat : NN : geometry : planar
lat : NN : lowerbound : surface
lat : NN : bondlength : 3e-10
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : P : freedom : free
mon : P : valence : -0.5
mon : P : chi_S : -1.0
mon : Na : freedom : free
mon : Na : valence : 1
mon : Na : seg_size : 0.6
mon : Cl : freedom : free
mon : Cl : valence : -1
mon : Cl : seg_size : 0.6
mon : W : freedom : free
mol : pe : composition : (P)30
mol : pe : freedom : restricted
mol : pe : theta : 1.2
mol : salt : composition : (Na)1
mol : salt : phibulk : 0.01
mol : salt : freedom : free
mol : neut : composition : (Cl)1
mol : neut : freedom : neutralizer
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-9
start
"""
si = build(ION)
si.solve(tolerance=1e-9)
# electroneutral bulk: sum over molecules of phibulk * charge_per_b3 == 0
Abulk = sum(m.phibulk * m.charge_per_seg() for m in si.molecules.values())
check("charged sized ions: electroneutral bulk (per-volume charge)",
      abs(Abulk), 1e-12)
n_mu = sum(si.lat.weighted_sum(m.phi) / m.Q * si.chemical_potential(m)
           for m in si.molecules.values())
dev_leg = abs(si.free_energy() - si.grand_potential() - n_mu)
check("Legendre F = GP + sum n mu (charged sized ions)", dev_leg, 5e-7)

# ---- 8. MIXED-SIZE CHAINS (per-bond stencils) ---------------------------
# 8a. bond-weight identifications: m = fjc == the planar-FJC weights,
# m = 1 == hexagonal; rows close exactly
from pysfbox.lattice import Lattice1D                # noqa: E402
latm = Lattice1D(20, geometry="planar", fjc=2)
check("bond stencil m=fjc == planar-FJC weights",
      float(np.max(np.abs(latm.bond_weights(2.0)
                          - np.array([.125, .25, .25, .25, .125])))), 0.0)
check("bond stencil m=1 == hexagonal",
      float(np.max(np.abs(latm.bond_weights(1.0)
                          - np.array([.25, .5, .25])))), 0.0)

# 8b. ideal mixed chain: uniform, GN = V, mu == sized FH, 0 iterations
MIX = """
lat : NN : n_layers : 30
lat : NN : geometry : planar
lat : NN : lattice_type : hexagonal
lat : NN : FJC_choices : 5
mon : A : freedom : free
mon : D : freedom : free
mon : D : seg_size : 0.5
mon : W : freedom : free
mol : chain : composition : (A)3(D)4(A)3
mol : chain : freedom : restricted
mol : chain : theta : 3.0
mol : W : composition : (W)1
mol : W : freedom : solvent
start
"""
sm = build(MIX)
mm = sm.molecules["chain"]
x, it, err = sm.solve(tolerance=1e-11)
V = sm.lat.volume
check(f"ideal mixed chain: uniform + 0-it (got {it})",
      float(np.max(np.abs(mm.phi[sm.lat.iv] - 3.0 / V))) + it, 1e-13)
check("ideal mixed chain: GN == V", abs(mm.GN - V) / V, 1e-12)
S8 = sum(m.phibulk / m.Q for m in sm.molecules.values())
check("ideal mixed chain: mu == sized FH (Q = 6.5)",
      abs(sm.chemical_potential(mm)
          - (np.log(mm.phibulk) + 1 - mm.Q * S8)), 1e-12)

# 8c. INDEPENDENT brute-force propagator (explicit stencil matrices) in a
# nontrivial converged field: GN and the full phi profile
WMIX = """
lat : NN : n_layers : 30
lat : NN : geometry : planar
lat : NN : lattice_type : hexagonal
lat : NN : FJC_choices : 5
lat : NN : lowerbound : surface
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : A : chi_S : -1.5
mon : A : chi_W : 0.5
mon : D : freedom : free
mon : D : seg_size : 0.5
mon : W : freedom : free
mol : chain : composition : (A)3(D)3(A)3
mol : chain : freedom : restricted
mol : chain : theta : 1.5
mol : W : composition : (W)1
mol : W : freedom : solvent
newton : n : tolerance : 1e-11
start
"""
sw = build(WMIX)
sw.solve(tolerance=1e-11)
mw8 = sw.molecules["chain"]
lat8 = sw.lat
G1d = {name: np.exp(-np.clip(seg.size * sw._u_current[i], -200, 200))
       * sw.gmask[name]
       for i, (name, seg) in enumerate(
           (s.name, s) for s in sw.it_segs)}


def stencil_matrix(w):
    """Dense (M, M) one-step operator for a bond stencil, with the same
    surface/mirror ghost rules as set_bounds + bond_average."""
    M = lat8.M
    T = np.zeros((M, M))
    for i in range(lat8.fjc, M - lat8.fjc):
        K = (len(w) - 1) // 2
        for d in range(-K, K + 1):
            j = i + d
            # ghost reads: fold per the boundary rule
            if j < lat8.fjc:                       # lower ghost
                if lat8.lowerbound == "surface":
                    continue                       # 0
                j = 2 * lat8.fjc - 1 - j           # mirror
            elif j >= M - lat8.fjc:                # upper ghost
                if lat8.upperbound == "surface":
                    continue
                j = 2 * (M - lat8.fjc) - 1 - j
            T[i, j] += w[K + d]
    return T


seqm = [s.name for s in mw8.seq]
sizes = [s.size for s in mw8.seq]
gf = G1d[seqm[0]].copy()
for s in range(1, len(seqm)):
    m_span = (sizes[s - 1] ** (1 / 3) + sizes[s] ** (1 / 3)) / 2 * lat8.fjc
    T = stencil_matrix(lat8.bond_weights(m_span))
    gf = G1d[seqm[s]] * (T @ gf)
GN_bf = lat8.weighted_sum(gf)
check("brute-force DP: GN matches the propagator",
      abs(GN_bf - mw8.GN) / mw8.GN, 1e-10)
# full phi by brute-force forward x backward
N8 = len(seqm)
GF = [None] * N8
GF[0] = G1d[seqm[0]].copy()
for s in range(1, N8):
    m_span = (sizes[s - 1] ** (1 / 3) + sizes[s] ** (1 / 3)) / 2 * lat8.fjc
    GF[s] = G1d[seqm[s]] * (
        stencil_matrix(lat8.bond_weights(m_span)) @ GF[s - 1])
GB = [None] * N8
GB[N8 - 1] = G1d[seqm[N8 - 1]].copy()
for s in range(N8 - 2, -1, -1):
    m_span = (sizes[s] ** (1 / 3) + sizes[s + 1] ** (1 / 3)) / 2 * lat8.fjc
    GB[s] = G1d[seqm[s]] * (
        stencil_matrix(lat8.bond_weights(m_span)) @ GB[s + 1])
C8 = mw8.theta / (mw8.Q * GN_bf)
phi_bf = np.zeros(lat8.M)
for s in range(N8):
    g1 = G1d[seqm[s]]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi_bf += sizes[s] * C8 * np.where(g1 > 0, GF[s] * GB[s] / g1, 0.0)
iv8 = lat8.interior
check("brute-force DP: full phi profile",
      float(np.max(np.abs(phi_bf[iv8] - mw8.phi[iv8]))
            / mw8.phi[iv8].max()), 1e-10)

# 8d. exchange dF/dtheta for the mixed chain
th0, dth = 1.5, 1e-5
F8 = []
for th in (th0 - dth, th0 + dth):
    st = build(WMIX.replace("theta : 1.5", f"theta : {th}"))
    st.solve(tolerance=1e-12)
    F8.append(st.free_energy())
fd8 = (F8[1] - F8[0]) / (2 * dth)
ex8 = (sw.chemical_potential(mw8) / mw8.Q
       - sw.chemical_potential(sw.molecules["W"])
       / sw.molecules["W"].Q)
check("mixed chain: dF/dtheta == exchange potential",
      abs(fd8 - ex8) / abs(ex8), 1e-6)

# 8e. refinement consistency: same physical chain at FJC 5 vs FJC 9 --
# adsorbed amount converges (profiles live on different grids; theta_exc
# is the grid-free observable)
tex = {}
for FJCc in (5, 9):
    st = build(WMIX.replace("FJC_choices : 5", f"FJC_choices : {FJCc}"))
    st.solve(tolerance=1e-11)
    tex[FJCc] = st.molecules["chain"].get_theta_exc()
print(f"  INFO  refinement: theta_exc(FJC5) = {tex[5]:.6f}, "
      f"theta_exc(FJC9) = {tex[9]:.6f} "
      f"(rel diff {abs(tex[5] - tex[9]) / abs(tex[5]):.1e} -- "
      "discretization-level, not a bug indicator)")
# ABSOLUTE measure: the volume-fraction bulk split moved theta_exc from
# 0.119 to 0.064 (it was measured against a wrong bulk before) while the
# FJC5-FJC9 difference stayed ~3e-3; a relative tolerance would have
# tightened by 2x for no physical reason
check("refinement consistency: |d theta_exc| FJC5 vs FJC9 (same physics)",
      abs(tex[5] - tex[9]), 5e-3)

print("FAILED: " + ", ".join(FAIL) if FAIL else
      "all variable-monomer-size anchors PASS")
sys.exit(1 if FAIL else 0)
