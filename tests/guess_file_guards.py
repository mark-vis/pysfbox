#!/usr/bin/env python
"""Guards for `sys : initial_guess : file` (PySFBox extension).

Runs as a suite case of tests/run_tests.py.

The regression suite compares converged OUTPUT, so it cannot express
"this input must RAISE" or "this seed must be exactly None". Those two
guarantees are Invariant-2 promises made in REFERENCE.md, and both were
broken in the feature's first cut (found in review, 31 Jul 2026):

  1. N-D lattices SILENTLY skipped the file guess. The `gradients > 1`
     early return in initial_guess() fired before the kind dispatch, so a
     declared guess was dropped without a word -- and a mistyped
     guess_inputfile went unnoticed because the path was never opened.
     REFERENCE.md said it raises. Now it does.
     N-D file seeds are SUPPORTED now: the guard is the N-D contract --
     a same-grid .pro seeds a near-converged state, a grid mismatch
     raises naming the grid, a bogus path raises.

  2. The no-match fallback PRINTED "cold-starting instead" and then built
     a seed from all-zero densities anyway. That is not the u = 0 cold
     field it resembles: FROZEN walls keep their mask-derived phi, so
     _chi_u_int still emits the wall's chi coupling (max|x0| = 5 on the
     chi_Si = -6 wall below) and _presolve_psi would solve Poisson on the
     wall charge alone. Now the fallback returns None (a real cold start)
     and leaves every stored profile untouched.

Three more guards for the seed COMPLETIONS (an 11k-variable charged +
weak droplet's file seed had max|g| = 5.4 and a 23-min solver failure
because the reconstruction dropped alpha(z), left psi unconverged, and
ignored the beta column):

  3. The psi pre-solve must actually SOLVE its linear system: the seeded
     psi block satisfies _psi_residual at the fixed seed phi to near
     machine precision (the old 500-sweep Jacobi cap could not cover a
     large grid; now a direct affine solve).
  4. A .pro of the SAME system's converged state must reconstruct into a
     NEAR-CONVERGED seed (alpha completion): without alpha the weak-case
     seed below sits at max|g| ~ 1; with it, well under 0.1.
  5. A delta-constrained system must CONSUME the source's sys beta column
     into the seed's beta block (an active pin cold-started at beta = 0
     is a self-inflicted jolt).

Two more (from a user's report):

  6. With a FLOATING restricted molecule the chi part of the seed and
     alpha must share ONE reference bulk: _guess_alpha takes it from the
     file's far-field site, _chi_u_int used the stale pre-propagation
     self.phibulk_seg (hosts 0, solvent fill-up ~1). Every species then
     carried c_i = sum_p chi_ip (phi_p^far - phi_p^stale), N-fold on long
     chains (two-phase box, chi_AW = chi_BW = 0.5: seed max|g| 1.6 from
     the converged .pro of the same system). With one reference every
     seeded field is 0 at the far-field site.

  7. A FAILED file seed retried COLD that lands on the uniform root must
     WARN (and repeat it in an end-of-file summary): on the first
     calculation no previous state exists, so the runner's uniform-state
     notes never fired and the row read as a clean 1-iteration
     convergence (same report).

Run after touching System.initial_guess / _apply_phi_seed / _guess_alpha /
_presolve_psi / read_pro.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pysfbox.inputreader import read_input, set_value   # noqa: E402
from pysfbox.system import System                       # noqa: E402

TESTS = HERE


def parse_input_text(text, tmpdir, name="guard_input.in"):
    """Write `text` to a scratch .in and parse it (read_input takes a
    path)."""
    path = os.path.join(tmpdir, name)
    with open(path, "w") as fp:
        fp.write(text)
    return read_input(path)

# a 1-gradient input with a FROZEN, strongly adsorbing wall (chi_Si = -6):
# the case where a zeroed-phi "cold" seed is provably not cold
NEUTRAL_IN = os.path.join(TESTS, "guess_from_pro.in")
NEUTRAL_SEED = "guess_from_pro.seed.pro"
# a 2-gradient input (any will do; this one is small)
ND_IN = os.path.join(TESTS, "brush2d_flat.in")
# its own converged profile (the nd_guess_from_pro.in regression fixture)
ND_SEED = "nd_guess_from_pro.seed.pro"


def _fail(msg):
    print(f"  FAIL  {msg}")
    return 1


def _ok(msg):
    print(f"  ok    {msg}")
    return 0


def check_nd_contract():
    """N-D `initial_guess : file`: a .pro on
    THIS grid must seed a near-converged state; a grid MISMATCH (here a
    1-gradient .pro) must raise naming the grid; a NONEXISTENT path must
    raise rather than silently cold-start."""
    fails = 0

    def _built(path):
        settings = read_input(ND_IN)[0]
        set_value(settings, "sys", "NN", "initial_guess", "file")
        set_value(settings, "sys", "NN", "guess_inputfile", path)
        return System(settings, base_dir=TESTS)

    built = _built(ND_SEED)
    if built.lat.gradients <= 1:
        return _fail(f"{ND_IN} is not N-D; pick another input")
    try:
        x0 = built.initial_guess()
    except Exception as e:                           # noqa: BLE001
        fails += _fail(f"N-D + its own converged .pro raised "
                       f"{type(e).__name__}: {e}")
    else:
        if x0 is None:
            fails += _fail("N-D + its own converged .pro returned None "
                           "(silent cold start)")
        else:
            peak = float(np.abs(built.residual(x0)).max())
            if peak > 0.1:
                fails += _fail(f"N-D converged-state seed has max|g| = "
                               f"{peak:.3g} > 0.1")
            else:
                fails += _ok(f"N-D + its own converged .pro seeds to "
                             f"max|g| = {peak:.3g}")

    for label, path, exc, needle in (
            ("a 1-gradient .pro (grid mismatch)", NEUTRAL_SEED,
             ValueError, "grid does not match"),
            ("a NONEXISTENT path", "DOES_NOT_EXIST.pro",
             FileNotFoundError, "DOES_NOT_EXIST")):
        built = _built(path)
        try:
            got = built.initial_guess()
        except exc as e:
            if needle not in str(e):
                fails += _fail(f"N-D + {label}: message unclear: {e}")
            else:
                fails += _ok(f"N-D + {label}: raises {exc.__name__}")
            continue
        except Exception as e:                       # noqa: BLE001
            fails += _fail(f"N-D + {label}: wrong exception type "
                           f"{type(e).__name__}: {e}")
            continue
        fails += _fail(f"N-D + {label}: did NOT raise (returned "
                       f"{'None' if got is None else 'a seed'}) -- the "
                       "silent-skip bug is back")
    return fails


def check_no_match_is_really_cold(tmp_pro):
    """When no mon-level phi column matches, initial_guess() must return
    None AND leave every stored profile untouched."""
    fails = 0
    settings = read_input(NEUTRAL_IN)[0]
    set_value(settings, "sys", "NN", "guess_inputfile",
              os.path.basename(tmp_pro))
    built = System(settings, base_dir=os.path.dirname(tmp_pro))

    frozen = [s for s in built.segments.values() if s.freedom == "frozen"]
    if not frozen:
        fails += _fail(f"{NEUTRAL_IN} has no frozen wall; this check needs "
                       "one (it is what makes a zeroed seed non-cold)")
    before = {s.name: s.phi.copy() for s in built.segments.values()}

    got = built.initial_guess()
    if got is not None:
        fails += _fail("no-match fallback returned a seed "
                       f"(max|x0| = {np.abs(got).max():.3g}) instead of "
                       "None -- it promises 'cold-starting instead'")
    else:
        fails += _ok("no-match fallback returns None (a real cold start)")

    drift = max((np.abs(s.phi - before[s.name]).max()
                 for s in built.segments.values()), default=0.0)
    if drift > 0.0:
        fails += _fail(f"no-match fallback mutated stored profiles "
                       f"(max drift {drift:.3g}); it must leave the System "
                       "exactly as built")
    else:
        fails += _ok("no-match fallback leaves stored profiles untouched")
    return fails


def check_zeroed_seed_would_not_be_cold(tmp_pro):
    """The POSITIVE control for the check above: prove that had we built a
    seed from the all-zero densities, it would NOT have been the cold u = 0
    field -- so returning None is a real behavioural fix, not cosmetics."""
    settings = read_input(NEUTRAL_IN)[0]
    set_value(settings, "sys", "NN", "guess_inputfile",
              os.path.basename(tmp_pro))
    built = System(settings, base_dir=os.path.dirname(tmp_pro))
    lat = built.lat
    for s in built.it_segs:                       # what the old code did
        s.phi = np.zeros(lat.M)
        for st in s.states:
            st.phi = np.zeros(lat.M)
    phitot = sum((s.phi for s in built.segments.values()),
                 np.zeros(lat.M))
    x0 = built._chi_u_int(phitot).ravel()
    peak = float(np.abs(x0).max())
    if peak == 0.0:
        return _fail("the zeroed-phi seed IS all-zero here, so this input "
                     "cannot demonstrate the bug -- use a case with a "
                     "chi-coupled frozen wall")
    return _ok(f"positive control: a zeroed-phi seed would give "
               f"max|x0| = {peak:.3g} != 0 (frozen wall chi leaks in), "
               "confirming the old fallback was not a cold start")


def check_psi_presolve_solves():
    """The seeded psi block must satisfy _psi_residual at the fixed seed
    phi to near machine precision (direct affine solve, not a truncated
    Jacobi sweep)."""
    settings = read_input(os.path.join(TESTS, "guess_from_pro_charged.in"))[0]
    built = System(settings, base_dir=TESTS)
    x0 = built.initial_guess()
    if x0 is None:
        return _fail("charged file guess returned None (fixture missing?)")
    lat, S = built.lat, len(built.it_species)
    psi = x0[S * lat.M:(S + 1) * lat.M]
    phitot = sum((s.phi for s in built.segments.values()), np.zeros(lat.M))
    g = built._psi_residual(psi, lat.set_mirror_bounds(psi), phitot)
    peak = float(np.abs(g).max())
    if peak > 1e-8:
        return _fail(f"psi pre-solve left max|g_psi| = {peak:.3g} > 1e-8 "
                     "-- the linear system is not being solved")
    return _ok(f"psi pre-solve solves its linear system "
               f"(max|g_psi| = {peak:.3g})")


def check_seed_near_converged():
    """A .pro of the SAME system's converged state must reconstruct into a
    near-converged seed: alpha (and psi/beta where present) are part of
    the state, not optional garnish. The weak/multistate case is the
    richest committed fixture; without the alpha completion its seed sits
    at max|g| ~ 1."""
    settings = read_input(os.path.join(TESTS, "guess_from_pro_weak.in"))[0]
    built = System(settings, base_dir=TESTS)
    x0 = built.initial_guess()
    if x0 is None:
        return _fail("weak file guess returned None (fixture missing?)")
    peak = float(np.abs(built.residual(x0)).max())
    if peak > 0.1:
        return _fail(f"converged-state seed has max|g| = {peak:.3g} > 0.1 "
                     "-- the alpha/psi completion regressed")
    return _ok(f"converged-state .pro reconstructs to max|g| = {peak:.3g}")


def check_delta_beta_consumed(tmpdir):
    """A delta-constrained calculation must consume the source's sys beta
    column into the seed's beta block."""
    calcs = read_input(os.path.join(TESTS, "delta_critical_ratio.in"))
    settings = next((s for s in calcs
                     if System(s, base_dir=TESTS).constraintfields), None)
    if settings is None:
        return _fail("no delta-constrained calculation in "
                     "delta_critical_ratio.in")
    built = System(settings, base_dir=tmpdir)
    lat, S = built.lat, len(built.it_species)
    names = [sp.name for sp in built.it_species]
    beta_src = 0.01 * np.arange(1, lat.MX + 1)
    tmp_pro = os.path.join(tmpdir, "delta_beta_seed.pro")
    with open(tmp_pro, "w") as fp:
        fp.write("x\t" + "\t".join(f"mon:{n}:phi" for n in names)
                 + "\tsys:NN:beta\n")
        for z, b in zip(lat.z_phys, beta_src):
            fp.write(f"{z:.6e}\t"
                     + "\t".join(f"{1.0 / len(names)!r}" for _ in names)
                     + f"\t{float(b)!r}\n")
    set_value(settings, "sys", "NN", "initial_guess", "file")
    set_value(settings, "sys", "NN", "guess_inputfile",
              os.path.basename(tmp_pro))
    built = System(settings, base_dir=tmpdir)
    x0 = built.initial_guess()
    if x0 is None or x0.size != built.n_var():
        return _fail("delta file guess returned no full-size seed")
    beta_blk = x0[S * lat.M:(S + 1) * lat.M]     # uncharged: beta is last
    got = beta_blk[lat.iv]
    if not np.array_equal(got, beta_src):
        return _fail(f"beta block does not carry the source column "
                     f"(max dev {np.abs(got - beta_src).max():.3g})")
    return _ok("sys beta column is consumed into the seed's beta block")


def check_offset_roundtrip(tmpdir):
    """The .pro coordinate column includes offset_first_layer (21 Aug
    2026, matching Namics LGrad1.cpp:243): a same-system seed from an
    offset lattice must round-trip, and an offset MISMATCH must raise
    instead of silently seeding a shifted geometry -- the coordinate
    column catches it, exactly like n_layers/FJC_choices."""
    from pysfbox.output import write_pro
    settings = read_input(
        os.path.join(TESTS, "cylindrical_offset_brush.in"))[0]
    built = System(settings, base_dir=tmpdir)
    built.solve()
    tmp_pro = os.path.join(tmpdir, "offset_seed.pro")
    write_pro(tmp_pro, [("mon", "A", "phi"), ("mon", "P", "phi"),
                        ("mon", "W", "phi")], built)
    first = float(open(tmp_pro).readlines()[1].split("\t")[0])
    want = built.lat.offset + 0.5
    if abs(first - want) > 1e-9:
        return _fail(f"first .pro coordinate is {first}, want the physical "
                     f"radius offset + 0.5 = {want}")
    set_value(settings, "sys", "NN", "initial_guess", "file")
    set_value(settings, "sys", "NN", "guess_inputfile", "offset_seed.pro")
    seeded = System(settings, base_dir=tmpdir)
    x0 = seeded.initial_guess()
    if x0 is None:
        return _fail("offset same-system seed returned None")
    peak = float(np.abs(seeded.residual(x0)).max())
    if peak > 0.1:
        return _fail(f"offset seed has max|g| = {peak:.3g} > 0.1")
    set_value(settings, "lat", "NN", "offset_first_layer", "5")
    mismatched = System(settings, base_dir=tmpdir)
    try:
        mismatched.initial_guess()
    except ValueError as err:
        if "offset" not in str(err):
            return _fail("offset mismatch raised, but the message does "
                         f"not name the offset: {err}")
        return _ok(f"offset .pro round-trips (seed max|g| = {peak:.3g}) "
                   "and an offset mismatch raises naming the offset")
    return _fail("an offset-mismatched source did not raise")


FLOATING_TEXT = """lat : L : gradients : 1
lat : L : geometry : flat
lat : L : n_layers : 60
lat : L : lowerbound : mirror
lat : L : upperbound : mirror
mon : A : freedom : free
mon : B : freedom : free
mon : W : freedom : free
mon : P : freedom : free
mon : A : chi_W : 0.5
mon : B : chi_W : 0.5
mon : B : chi_A : 0.1
mon : P : chi_W : 0.46
mol : hA : composition : (A)50
mol : hA : freedom : restricted
mol : hA : theta : {tA}
mol : hB : composition : (B)50
mol : hB : freedom : restricted
mol : hB : theta : {tB}
mol : pol : composition : (P)100
mol : pol : freedom : free
mol : pol : phibulk : 1e-4
mol : water : composition : (W)1
mol : water : freedom : solvent
sys : NN : initial_guess : file
sys : NN : guess_inputfile : {seed}
start
"""


def check_floating_one_reference(tmpdir):
    """Two restricted, unpinned hosts A50/B50 demixing in W plus a free
    P100, seeded from a synthetic two-phase tanh profile: every seeded
    field must vanish at the far-field site (one reference bulk for chi
    and alpha). Positive control: the stale reference the chi part used
    before 3 Nov 2026 puts ~0.15 kT there."""
    seed = os.path.join(tmpdir, "floating_seed.pro")
    text = FLOATING_TEXT.format(tA=1, tB=1, seed="floating_seed.pro")
    lat = System(parse_input_text(text, tmpdir)[-1], base_dir=tmpdir).lat
    z = np.asarray(lat.z_phys, dtype=float).ravel() + lat.offset
    t = 0.5 * (1 - np.tanh((z - 30.0) / 3.0))
    pA = 0.15 * t + 1e-3 * (1 - t)
    pB = 1e-3 * t + 0.15 * (1 - t)
    pP = np.full_like(z, 1e-4)
    with open(seed, "w") as fp:
        fp.write("x\tmon:A:phi\tmon:B:phi\tmon:P:phi\tmon:W:phi\n")
        for row in zip(z, pA, pB, pP, 1 - pA - pB - pP):
            fp.write("\t".join(f"{v:.17g}" for v in row) + "\n")
    text = FLOATING_TEXT.format(tA=float(pA.sum()), tB=float(pB.sum()),
                                seed="floating_seed.pro")
    built = System(parse_input_text(text, tmpdir)[-1], base_dir=tmpdir)
    x0 = built.initial_guess()
    if x0 is None:
        return _fail("floating-restricted file guess returned None")
    M, S = built.lat.M, len(built.it_species)
    z_far = int(np.flatnonzero(np.asarray(built.lat.interior,
                                          dtype=bool).ravel())[-1])
    peak = max(abs(x0[i * M + z_far]) for i in range(S))
    # the offset the stale reference puts on each row, relative to the
    # solvent's (the species mean elimination keeps exactly this part)
    from pysfbox.system import _species_chi
    off = [sum(_species_chi(si, p) * (float(p.phi[z_far])
                                      - built.phibulk_seg.get(p.seg.name, 0.0)
                                      * p.alphabulk)
               for p in built.partners if p.seg.freedom != "frozen")
           for si in built.it_species]
    iW = [sp.name for sp in built.it_species].index(
        built.solvent.seq[0].name)
    ctrl = max(abs(c - off[iW]) for c in off)
    if peak > 1e-10:
        return _fail(f"seeded fields at the far-field site reach "
                     f"{peak:.3g} (> 1e-10): chi part and alpha use "
                     "different reference bulks")
    if ctrl < 0.1:
        return _fail(f"positive control lost: the stale reference moves "
                     f"u_int only by {ctrl:.3g} at the far field")
    return _ok(f"floating restricted seed: max|x(z_far)| = {peak:.2g} "
               f"(the stale chi reference would put {ctrl:.3g} there)")


def check_failed_seed_uniform_warns(tmpdir):
    """Run the floating two-phase box of check 6 through run_file with the
    SEEDED solve forced to fail: the cold retry lands on the uniform root
    (u = 0 is exact for restricted molecules in a wall-free box) and must
    print the WARNING and the end-of-file summary. Controls: the same
    forced failure without a file seed, and the committed guess_from_pro
    fixture solved normally, stay silent."""
    import contextlib
    import io
    import shutil
    from pysfbox import runner
    from pysfbox.system import System as _S

    seed = os.path.join(tmpdir, "floating_seed.pro")    # from check 6
    tA = tB = None
    with open(seed) as fp:
        rows = [ln.split("\t") for ln in fp.read().splitlines()[1:]]
    tA = sum(float(r[1]) for r in rows)
    tB = sum(float(r[2]) for r in rows)
    out = ("output : kal : append : false\n"
           "kal : sys : NN : grand_potential\n")

    def run(text, name, fail_seeded):
        path = os.path.join(tmpdir, name)
        with open(path, "w") as fp:
            fp.write(text.replace("start\n", out + "start\n"))
        real = _S.solve

        def solve(self, x0=None, **kw):
            if fail_seeded and x0 is not None:
                raise RuntimeError("forced seeded failure (guard)")
            return real(self, x0=x0, **kw)
        buf = io.StringIO()
        _S.solve = solve
        try:
            with contextlib.redirect_stdout(buf):
                runner.run_file(path)
        finally:
            _S.solve = real
        return buf.getvalue()

    text = FLOATING_TEXT.format(tA=tA, tB=tB, seed="floating_seed.pro")
    log = run(text, "floating_fail.in", True)
    if "COLD" not in log:
        return _fail("forced seeded failure did not retry cold")
    if "WARNING the file seed" not in log:
        return _fail("cold retry onto the uniform root after a failed "
                     "file seed printed no WARNING")
    if "landed on the uniform root after a failed file seed" not in log:
        return _fail("no end-of-file summary of the uniform-root start")
    plain = text.replace("sys : NN : initial_guess : file\n", "") \
        .replace("sys : NN : guess_inputfile : floating_seed.pro\n", "")
    if "WARNING" in run(plain, "floating_cold.in", True):
        return _fail("a plain cold start (no file seed) warned")
    for f in ("guess_from_pro.in", NEUTRAL_SEED):
        shutil.copy(os.path.join(TESTS, f), tmpdir)
    with open(os.path.join(tmpdir, "guess_from_pro.in")) as fp:
        ok_text = fp.read()
    if "WARNING" in run(ok_text, "guess_ok.in", False):
        return _fail("a successful file seed warned")
    return _ok("failed file seed + cold retry onto the uniform root warns "
               "(and summarises); cold start and good seed stay silent")


def main():
    import tempfile
    print(__doc__.strip().splitlines()[0])
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        # a well-formed .pro on THIS grid whose only column is a sys
        # profile -> parses fine, matches no mon-level species
        src = os.path.join(TESTS, NEUTRAL_SEED)
        with open(src) as fp:
            rows = [ln.rstrip("\n").split("\t") for ln in fp if ln.strip()]
        tmp_pro = os.path.join(tmp, "no_mon_columns.pro")
        with open(tmp_pro, "w") as fp:
            fp.write("x\tsys:NN:alpha\n")
            for r in rows[1:]:
                fp.write(f"{r[0]}\t0\n")
        fails += check_nd_contract()
        fails += check_no_match_is_really_cold(tmp_pro)
        fails += check_zeroed_seed_would_not_be_cold(tmp_pro)
        fails += check_psi_presolve_solves()
        fails += check_seed_near_converged()
        fails += check_delta_beta_consumed(tmp)
        fails += check_offset_roundtrip(tmp)
        fails += check_floating_one_reference(tmp)
        fails += check_failed_seed_uniform_warns(tmp)
    print(f"{'FAILED' if fails else 'all guards passed'} "
          f"({fails} failure(s))")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
