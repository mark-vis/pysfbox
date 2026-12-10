"""Guards for the 1-gradient propagation stencil written in place.

    python tests/site_average_guards.py

Also run by tests/run_tests.py as the 'site_average_guards' case (~0.1 s).

1. `Lattice1D.site_average` and `propagate` (plain, with `out=`, with an
   upper ghost value, with a mixed-size `bond_w`) equal the former forms
   (kept below verbatim as `_old_site_average_1d` / `_old_propagate_1d`)
   BIT FOR BIT, ghost entries included, on planar/cylindrical/spherical
   lattices at fjc 1, 2, 3 (incl. offsets and surface bounds) and the
   hexagonal planar lattice; raw fields with arbitrary ghost values too.
2. The refined channel cache is rebuilt when LAM is replaced, and a wrong
   channel in the cache is caught by the same comparison (the check has
   teeth).
3. `LatticeND.propagate(..., out=)` (the chain sweep passes its stored
   row) stores exactly the plain call's result and returns that buffer.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from pysfbox.lattice import Lattice1D  # noqa: E402
from pysfbox.latticend import LatticeND  # noqa: E402

FAILS = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
    if not ok:
        FAILS.append(what)


# -- the former 1-gradient stencil (pysfbox/lattice.py of v1.5.0),
#    verbatim up to `self` -> `lat` -------------------------------------------
def _old_site_average_1d(lat, f_with_bounds):
    out = np.zeros(lat.M)
    if lat.fjc == 1:
        out[1:-1] = (lat.l_1[1:-1] * f_with_bounds[:-2]
                     + lat.l0[1:-1] * f_with_bounds[1:-1]
                     + lat.l1[1:-1] * f_with_bounds[2:])
        return out
    f, fjc, M = f_with_bounds, lat.fjc, lat.M
    for c in range(lat.FJC):
        d = c - fjc                       # neighbour offset
        if d == 0:
            out += lat.LAM[c] * f
        elif d > 0:
            out[:-d] += lat.LAM[c][:-d] * f[d:]
        else:
            out[-d:] += lat.LAM[c][-d:] * f[:d]
    return out


def _old_propagate_1d(lat, gs, G1, lower_value=0.0, upper_value=None,
                      bond_w=None):
    lv = lower_value if lat.lowerbound == "surface" else None
    gb = lat.set_bounds(gs, lower_value=lv, upper_value=upper_value)
    if bond_w is None:
        return G1 * _old_site_average_1d(lat, gb)
    return G1 * lat.bond_average(gb, bond_w)


def lattices_1d():
    S, M = "surface", "mirror"
    for fjc in (1, 2, 3):
        yield f"planar fjc {fjc}", Lattice1D(17, fjc=fjc)
        yield f"planar fjc {fjc} surface|surface", Lattice1D(
            17, fjc=fjc, lowerbound=S, upperbound=S)
        yield f"cylindrical fjc {fjc}", Lattice1D(
            15, "cylindrical", fjc=fjc)
        yield f"cylindrical fjc {fjc} offset 2.5 surface", Lattice1D(
            15, "cylindrical", fjc=fjc, offset_first_layer=2.5,
            lowerbound=S, upperbound=M)
        yield f"spherical fjc {fjc}", Lattice1D(13, "spherical", fjc=fjc)
        yield f"spherical fjc {fjc} offset 4", Lattice1D(
            13, "spherical", fjc=fjc, offset_first_layer=4.0,
            upperbound=S)
    yield "planar hexagonal fjc 1", Lattice1D(17, lattice_type="hexagonal")


def main():
    rng = np.random.default_rng(20261209)
    print("1. Lattice1D site_average / propagate (in place) == the former "
          "forms, bit for bit")
    n = 0
    for name, lat in lattices_1d():
        ok = True
        for _ in range(2):
            fb = rng.standard_normal(lat.M)       # raw ghosts too
            ok &= np.array_equal(lat.site_average(fb),
                                 _old_site_average_1d(lat, fb))
            gs, G1 = rng.random(lat.M), rng.random(lat.M)
            old = _old_propagate_1d(lat, gs, G1)
            ok &= np.array_equal(lat.propagate(gs, G1), old)
            buf = np.full(lat.M, np.nan)
            got = lat.propagate(gs, G1, out=buf)
            ok &= got is buf and np.array_equal(buf, old)
            ok &= np.array_equal(
                lat.propagate(gs, G1, upper_value=0.3, out=buf),
                _old_propagate_1d(lat, gs, G1, upper_value=0.3))
            if lat.geometry == "planar":
                bw = lat.bond_weights(0.7 * lat.fjc)   # span m <= fjc
                buf = np.full(lat.M, np.nan)
                lat.propagate(gs, G1, bond_w=bw, out=buf)
                ok &= np.array_equal(buf, _old_propagate_1d(
                    lat, gs, G1, bond_w=bw))
                ok &= np.array_equal(lat.propagate(gs, G1, bond_w=bw),
                                     _old_propagate_1d(lat, gs, G1,
                                                       bond_w=bw))
        check(ok, f"{name} (M {lat.M})")
        n += 1
    check(n >= 19, f"{n} 1-gradient lattices compared")

    print("2. refined channel cache: rebuilt on a new LAM; a wrong channel "
          "is caught")
    lat = Lattice1D(13, "spherical", fjc=2)
    fb = rng.random(lat.M)
    lat.site_average(fb)                          # builds the cache
    lat.LAM = lat.LAM * 1.5                       # replaced -> rebuilt
    check(np.array_equal(lat.site_average(fb), _old_site_average_1d(lat, fb)),
          "refined channel cache rebuilt after LAM is replaced")
    lat = Lattice1D(13, "spherical", fjc=2)
    lat.site_average(fb)
    good = lat._channel_list
    lat._channel_list = good[::-1][:1] + good[1:]    # wrong channel order
    caught = not np.array_equal(lat.site_average(fb),
                                _old_site_average_1d(lat, fb))
    lat._channel_list = good
    check(caught, "a wrong channel in the refined cache is caught")

    print("3. LatticeND propagate(out=) == the plain call")
    S, M, P = "surface", "mirror", "periodic"
    for name, lat in (("2D flat surface|mirror", LatticeND(
                          (9, 7), bounds=[(S, M), (P, P)])),
                      ("2D cylindrical", LatticeND((8, 6), "cylindrical")),
                      ("3D flat", LatticeND((6, 5, 7)))):
        gs, G1 = rng.random(lat.M), rng.random(lat.M)
        buf = np.full(lat.M, np.nan)
        got = lat.propagate(gs, G1, out=buf)
        check(got is buf and np.array_equal(buf, lat.propagate(gs, G1)),
              f"{name}: out= stores the plain result")

    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
