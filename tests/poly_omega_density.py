"""Per-length translational term of the grand-potential density for
POLYDISPERSE molecules (6 Oct 2026).

Run from the repo root:  python tests/poly_omega_density.py

Background. A polydisperse molecule is a mixture of species, one per chain
length, so the translational part of the grand-potential density is
-sum_n (phi_n(z) - phib_n)/n. Until 6 Oct 2026 System.grand_potential_density
booked -(phi(z) - phibulk)/Nn with the SAMPLE number-average Nn. The total
over a closed box was right for grafted/floating molecules (up to a bulk
constant for floating ones), but the split by site was wrong wherever the
local length distribution differs from the sample's: in a two-phase box the
short chains partition into the other phase, so omega_lower != omega_upper
and gamma_coex came out too high (found by a collaborator on a
Schulz-Zimm host pair). The fix: Molecule.chain_density() = sum_n phi_n/n
(one extra one-pass with f_n -> f_n/n) and Molecule.bulk_chain_density()
(the per-length implied bulk _poly_cb for a floating restricted molecule),
used by grand_potential_density AND the bulk term of chemical_potential.

Checks:
  1. chain_density vs explicit sum over phi_of_length(n)/n, the three
     poly modes (floating restricted, free, grafted);
  2. grafted totals unchanged (sum_z L nu = theta/Nn exactly);
  3. two-phase box (tests/poly_twophase_coex.in): per-length exchange
     equilibrium between the plateaus (ln(phiL_n/phiR_n)/n independent of
     n) and plateau equality of the grand-potential density.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
os.environ.setdefault("PYSFBOX_NO_PROGRESS", "1")

from pysfbox.inputreader import read_input          # noqa: E402
from pysfbox.runner import run_file                 # noqa: E402
from pysfbox.system import System                   # noqa: E402

failures = 0


def check(ok, msg):
    global failures
    print(("PASS  " if ok else "FAIL  ") + msg)
    failures += not ok


def nu_explicit(m):
    nu = np.zeros(m.lat.M)
    for n in np.where(m.f > 0)[0]:
        nu += m.phi_of_length(int(n)) / n
    return nu


# 1 + 2: chain_density against per-length enumeration
for case in ["poly_floating.in", "poly_free.in", "poly_brush.in"]:
    s = System(read_input(os.path.join(REPO, "tests", case))[0])
    s.solve(tolerance=1e-11)
    for m in s.molecules.values():
        if not m.poly:
            continue
        nu = m.chain_density()
        err = np.abs(nu - nu_explicit(m)).max() / np.abs(nu).max()
        check(err < 1e-12, f"{case}: chain_density vs sum_n phi_n/n, "
              f"rel err {err:.1e}")
        if m.freedom == "restricted" and m.phibulk == 0:
            tot = s.lat.weighted_sum(nu)
            rel = abs(tot - m.theta / m.Nn) / (m.theta / m.Nn)
            check(rel < 1e-6, f"{case}: grafted total sum L nu = theta/Nn, "
                  f"rel err {rel:.1e}")

# 3: two-phase box with a fractionating polydisperse phase former
here = os.getcwd()
tmp = tempfile.mkdtemp(prefix="poly_omega_")
src = open(os.path.join(REPO, "tests", "poly_twophase_coex.in")).read()
src = "\n".join(l for l in src.split("\n")
                if not l.startswith(("pro :", "kal :")))
open(os.path.join(tmp, "box.in"), "w").write(src)
os.chdir(tmp)
try:
    s = run_file("box.in", verbose=False)
finally:
    os.chdir(here)
m = s.molecules["polA"]
iL, iR = s.lat.fjc, s.lat.M - s.lat.fjc - 1
sup = [int(n) for n in np.where(m.f > 0)[0] if n <= 300]
r = np.array([np.log(m.phi_of_length(n)[iL] / m.phi_of_length(n)[iR]) / n
              for n in sup])
check(np.ptp(r) < 1e-8, f"two-phase box: per-length exchange equilibrium, "
      f"spread of ln(phiL/phiR)/n = {np.ptp(r):.1e}")
om = s.grand_potential_density()
d = float(om[iL] - om[iR])
check(abs(d) < 1e-9, f"two-phase box: omega(lower) - omega(upper) = {d:.1e}")
nu = m.chain_density()
print(f"      local Nn: lower plateau {m.phi[iL] / nu[iL]:.1f}, upper "
      f"{m.phi[iR] / nu[iR]:.1f}, sample {m.Nn:.1f}")
shutil.rmtree(tmp)

print(f"{'all checks pass' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
