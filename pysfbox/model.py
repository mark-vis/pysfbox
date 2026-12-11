"""Segments, molecules, and chain propagation: linear multiblock and branched
chains (brackets, @dend, @comb), charged segments, on the one- and N-gradient
lattices, with log-domain renormalised propagators. Mirrors the corresponding
Namics classes (segment.cpp, molecule.cpp, mol_linear.cpp, mol_branched.cpp,
mol_comb.cpp, mol_dendrimer.cpp).
"""

import math
import re

import numpy as np

from .inputreader import last, _suggest


class AmountDomainError(ValueError):
    """A molecule amount outside its domain, refused when the System is
    built: a free phibulk outside 0..1, or a negative restricted theta/n.
    A ValueError like before; its own class so the regula-falsi search can
    tell a PROBE that left the domain (try the other direction, shorten
    the step) from any other build error."""


# ---------------------------------------------------------------- segments
class Segment:
    def __init__(self, name, params, lat):
        self.name = name
        self.lat = lat
        self.freedom = str(last(params, "freedom", "free")).strip()
        # Namics validates the freedom against its option list (segment.cpp
        # :1066-1075); an unchecked value used to fall through to an
        # ordinary FREE segment -- a misspelled 'pined' brush floated away
        # and a 'Frozen' wall vanished, silently (review 6 Oct 2026, #25)
        if self.freedom in ("tagged", "clamp"):
            raise NotImplementedError(
                f"mon {name}: freedom : {self.freedom} is not yet ported to "
                "PySFBox; use the C++ Namics (or freedom : pinned for a "
                "grafted segment)")
        if self.freedom not in ("free", "pinned", "frozen"):
            raise ValueError(
                f"mon {name}: freedom '{self.freedom}' not recognized "
                "(choose free, pinned or frozen; case matters)"
                + _suggest(self.freedom.lower(),
                           ("free", "pinned", "frozen")))
        self.chi = {}  # chi[other_name] = value
        for p, v in params.items():
            pk = p.replace(" ", "")          # accept chi_X / chi-X / "chi - X"
            if pk.startswith("chi_") or pk.startswith("chi-"):
                self.chi[pk[4:]] = float(v[-1])
                if pk[4:] == name and self.chi[name] != 0.0:
                    # chi is an EXCHANGE parameter: chi_AA = 0 by
                    # definition (Namics refuses it too, system.cpp:1790)
                    raise ValueError(
                        f"mon {name} : chi_{name} : {v[-1]} -- the "
                        "self-interaction chi must be 0 (chi is an exchange "
                        "parameter between DIFFERENT segment types)")
        # electrostatics (cf. Namics segment.cpp:1078-1113): valence in units
        # of e, relative permittivity (default 80, water-like), and an
        # optional fixed dimensionless surface potential e*psi0/kT on FROZEN
        # segments (mutually exclusive with valence, as in Namics)
        self.valence = float(last(params, "valence", 0.0))
        self.epsilon = float(last(params, "epsilon", 80.0))
        # variable segment size: `mon : X : seg_size : l | b | <real>`.
        # 'b' = the classic bond-sized segment (default), 'l' = the refined
        # grit size b/fjc, a number = the LINEAR size in units of b. The
        # segment is stored by its VOLUME v = s^3 (in b^3), which is what
        # the theory needs (packing, counting, Poisson source); v = 1
        # leaves every path bit-identical. Single-segment molecules carry
        # any size; a chain of mixed sizes is checked in Molecule.
        ss = last(params, "seg_size")
        if ss is None:
            self.size = 1.0
        else:
            ss = str(ss).strip().lower()
            if ss == "b":
                s_lin = 1.0
            elif ss == "l":
                s_lin = 1.0 / lat.fjc
                if lat.fjc == 1:
                    print(f"  note: mon {name}: seg_size 'l' equals 'b' at "
                          "FJC_choices 3 (fjc = 1); no effect")
            else:
                s_lin = float(ss)
                if not s_lin > 0:
                    raise ValueError(
                        f"mon {name}: seg_size must be positive "
                        f"(got {s_lin})")
            self.size = s_lin ** 3
        if self.size != 1.0 and self.freedom == "frozen":
            print(f"  warning: mon {name}: seg_size on a FROZEN segment "
                  "is ignored (a wall has no translational "
                  "thermodynamics; its chi coupling is volume-based "
                  "already)")
            self.size = 1.0
        psi0 = last(params, "e.psi0/kT")
        self.fixed_psi0 = psi0 is not None
        self.psi0 = float(psi0) if self.fixed_psi0 else 0.0
        if self.fixed_psi0:
            if self.freedom != "frozen":
                raise ValueError(
                    f"mon {name}: e.psi0/kT requires freedom : frozen "
                    "(as in Namics)")
            if self.valence != 0.0:
                raise ValueError(
                    f"mon {name}: valence and e.psi0/kT are mutually "
                    "exclusive (as in Namics)")
        self.range_mask = np.zeros(lat.M)   # 1 on pinned/frozen layers
        self.on_lower_surface = False
        self.on_upper_surface = False
        self.surface_face = None            # (axis, 'lo'|'hi') for ND walls
        self.in_ghost = False               # wall lives in a ghost layer
        if self.freedom in ("frozen", "pinned"):
            # the range keyword must MATCH the freedom (Namics
            # segment.cpp:306-312/388-395). It used to be picked by presence,
            # frozen_range first, so a leftover frozen_range line (or a
            # frozen start converted to pinned -- settings accumulate) put
            # the graft on the frozen range, silently (review 27 Oct 2026,
            # #25). A stale other-freedom line from an earlier start is
            # ignored here; the first start refuses it (_check_first_start)
            key = f"{self.freedom}_range"
            rng = last(params, key)
            if rng is None:
                other = ("pinned_range" if self.freedom == "frozen"
                         else "frozen_range")
                raise ValueError(
                    f"mon {name}: freedom {self.freedom} requires a {key}"
                    + (f" (found {other}; the range keyword must match the "
                       "freedom)" if last(params, other) is not None
                       else ""))
            self._set_range(rng)
        if self.in_ghost and (self.valence != 0.0 or self.fixed_psi0):
            # the Poisson rows are interior-only: a charge (or an electrode)
            # in the ghost layer never reaches them, and the wall ran as a
            # NEUTRAL one (review 6 Oct 2026, #4; Namics refuses it,
            # system.cpp:1213-1215)
            what = ("valence" if self.valence != 0.0 else "e.psi0/kT")
            raise ValueError(
                f"mon {name}: a charged wall ({what}) cannot sit in the "
                "boundary (ghost) layer -- its charge would never enter "
                "the Poisson equation; put it on the first interior layer, "
                "frozen_range : 1;1 (or the last: n;n)")
        self.phi = np.zeros(lat.M)
        self.phibulk = 0.0
        # internal states (weak charges); attached by System from the
        # `state : NAME : mon : <this>` blocks. Empty = ordinary segment.
        self.states = []

    def mean_valence(self):
        """Bulk-average valence: sum_s alphabulk_s * v_s for a multistate
        segment (Namics vbar), the plain valence otherwise."""
        if self.states:
            return sum(st.alphabulk * st.valence for st in self.states)
        return self.valence

    def _set_range(self, rng):
        # ranges are given in physical layers; with fjc>1 each physical layer
        # spans fjc refined sites, so [lo;hi] -> refined [lo*fjc, (hi+1)*fjc-1]
        # (cf. Namics segment.cpp: r[0]*=fjc; r[3]=(r[3]+1)*fjc-1).
        lat = self.lat
        if getattr(lat, "gradients", 1) > 1:
            # 2D/3D box grammar 'xlo,ylo[,zlo];xhi,yhi[,zhi]' with Namics'
            # per-axis tokens (a full face in the ghost plane 0 / n+1 is a
            # wall in the boundary layer), or 'lowerbound'/'upperbound' (the
            # first axis) / 'lowerbound_y', ... -- LatticeND.parse_range
            self.range_mask, self.surface_face = lat.parse_range(rng)
            if self.surface_face is not None:
                axis, end = self.surface_face
                self.on_lower_surface = (axis == 0 and end == "lo")
                self.on_upper_surface = (axis == 0 and end == "hi")
                if not np.any(self.range_mask):
                    # a wall in the GHOST band only (lowerbound_y, '1,0;nx,0',
                    # ...; an interior face box keeps its own layer)
                    self._check_ghost_wall(
                        "lower" if end == "lo" else "upper",
                        lat.bounds[axis][0 if end == "lo" else 1], axis=axis)
            return
        fjc = lat.fjc
        n = lat.MX // fjc                    # physical layers
        r = rng.strip().lower().rstrip(";")  # Namics tolerates 'lowerbound;'
        if r == "lowerbound":
            self.on_lower_surface = True       # lives in the ghost layers
        elif r == "upperbound":
            self.on_upper_surface = True
        elif r in ("firstlayer", "first_layer"):
            self.range_mask[fjc:2 * fjc] = 1.0
        elif r in ("lastlayer", "last_layer"):
            self.range_mask[lat.MX:lat.MX + fjc] = 1.0
        else:
            try:
                lo, hi = (int(x) for x in r.split(";"))
            except ValueError:
                raise ValueError(
                    f"mon {self.name}: range '{rng}' not understood (1-"
                    "gradient grammar 'lo;hi' in layers, or lowerbound, "
                    "upperbound, firstlayer, lastlayer)") from None
            # Namics' coordinate window 0..n+1 (segment.cpp:494-516): the
            # ghost coordinates 0 and n+1 ARE the boundary walls (as
            # 'lowerbound'/'upperbound'); anything else outside used to
            # slice silently into a ghost or an empty mask (review 6 Oct
            # 2026, #36)
            if not 0 <= lo <= hi <= n + 1:
                raise ValueError(
                    f"mon {self.name}: range '{rng}' is outside the lattice "
                    f"(need 0 <= lo <= hi <= {n + 1}; layers 1..{n} are "
                    f"the interior, 0 and {n + 1} the boundary walls)")
            if lo == 0:
                self.on_lower_surface = True
                lo = 1
            if hi == n + 1:
                self.on_upper_surface = True
                hi = n
            if lo <= hi:
                self.range_mask[lo * fjc:(hi + 1) * fjc] = 1.0
        if self.on_lower_surface:
            self._check_ghost_wall("lower", lat.lowerbound)
        if self.on_upper_surface:
            self._check_ghost_wall("upper", lat.upperbound)

    def _check_ghost_wall(self, side, bound, axis=None):
        """A range in the GHOST layer (lowerbound/upperbound, or coordinate
        0/n+1) is a solid wall only if the lattice bound on that face is
        'surface': with a mirror (or periodic) bound the free species fill
        the same ghost by reflection, so the wall's layer is occupied twice
        and chains reflect off it instead of losing those steps (review 6
        Oct 2026, #10; Namics refuses it, segment.cpp:478-487). `axis` is
        the face's axis on an N-D lattice (the advice names its keys)."""
        self.in_ghost = True
        if self.freedom != "frozen":
            raise ValueError(
                f"mon {self.name}: a {self.freedom} range cannot lie in the "
                f"{side} boundary (ghost) layer -- only a frozen wall can; "
                "use interior layers")
        if bound != "surface":
            if axis is None:
                key, alt = f"{side}bound", "1;1"
            else:
                # N-D: the per-axis bound key and an interior face box
                lat = self.lat
                key = f"{side}bound_{'xyz'[axis]}"
                lay = ("1" if side == "lower" else str(lat.dims[axis]))
                lo = ["1" if b != axis else lay
                      for b in range(lat.gradients)]
                hi = [str(lat.dims[b]) if b != axis else lay
                      for b in range(lat.gradients)]
                alt = f"{','.join(lo)};{','.join(hi)}"
            raise ValueError(
                f"mon {self.name}: frozen wall at the {side} boundary needs "
                f"'lat : ... : {key} : surface' (got '{bound}'); "
                "alternatively put the wall on an interior layer, e.g. "
                f"frozen_range : {alt}")

    def chi_with(self, other):
        # chi table is symmetric; defined on either side, default 0
        if other.name in self.chi:
            return self.chi[other.name]
        return other.chi.get(self.name, 0.0)


# Potential clip applied in System.compute_phis (G1 = exp(-clip(u))), shared
# here because the composition-law overflow cap must account for 1/G1.
U_CLIP = 200.0
# Lazy-renormalisation drift budget for the propagators: a stored row is
# renormalised only when its maximum leaves [1/BIG, BIG] (see compute_phi).
BIG = 1e30
def _propagator_death(name, s, m):
    """The message of a propagator row that died (max 0 or not finite)."""
    what = "underflowed to 0" if np.isfinite(m) else "overflowed"
    return (
        f"mol {name}: propagator died at segment {s} (the row {what} at "
        "every site the segment can occupy). Unless this is a wild solver "
        "transient (the cascade retries; then a smaller deltamax helps), the "
        "chain's statistical weight spans more than double precision's "
        "~1e308 range INSIDE one propagator row: lazy renormalisation keeps "
        "a row's maximum finite, not its far tail. Typical case: a long, "
        "strongly charged chain in a large low-salt cell, whose own field "
        "makes the weight near the chain e^-700 below the weight at the "
        "field-free cell edge -- then a pinned or masked segment finds only "
        "zeros. Try a smaller cell, more salt, or a shorter chain.")


def _u_clip_of(G1, mons):
    """The 1/G1 headroom a composition law must allow for these segment
    types: U_CLIP (G1 = exp(-clip(u, +-U_CLIP)) * mask >= exp(-U_CLIP)
    wherever it is positive), unless some positive G1 is smaller -- a
    delta-modified G1 (exp(-+beta) on top of the clip), a
    fractional site mask (partially frozen sites), many internal states
    with tiny bulk fractions. Then its own -ln min G1, so the overflow
    bound holds for every G1 actually divided by (26 Oct 2026 review).
    Returns the constant U_CLIP itself in the normal case (the caps stay
    bit-identical)."""
    lo = np.inf
    for mon in set(mons):
        g = G1[mon]
        pos = g[g > 0]
        if pos.size:
            lo = min(lo, float(pos.min()))
    if not lo < np.exp(-U_CLIP):
        return U_CLIP
    return float(-np.log(lo))


def _composition_caps(N, u_clip):
    """(cap, slack) of a composition law summing N terms whose result is
    divided by a G1 >= exp(-u_clip) (u_clip = 0: no division, tree nodes).
    `slack` is the overflow headroom of one term exp(e) * P(z), P the
    product of stored rows: exp(slack) * exp(u_clip) * N < DBL_MAX ~
    exp(709) with a margin of 10. `cap` = slack - 2 ln BIG is the GLOBAL
    bound on e, safe for every row because a stored product is <= BIG^2;
    rows within it run the classic scalar-weight path. The expression order
    is the historical cap's, so `cap` is bit-identical to it."""
    cap = 709.0 - 2.0 * np.log(BIG) - u_clip - np.log(N) - 10.0
    slack = 709.0 - u_clip - np.log(N) - 10.0
    return cap, slack


def _beyond_rows(e, A, B, slack):
    """Composition-law terms exp(e[k]) * A[k] * B[k] for k rows BEYOND the
    global cap (e (k,), A/B (k, M) nonnegative stored rows), exact and
    overflow-safe: each term is clipped only at its EXACT bound
    e + ln max_z(A B) <= slack, which a physical state never reaches
    (phi <= 1 and 1/G1 <= exp(U_CLIP) keep e + ln max_z(A B) <= U_CLIP,
    and <= 0 for a tree node, far below slack ~ 700 - U_CLIP - ln N); only
    a wild transient can, and there the clip is an overflow guard, not a
    truncation of real mass.

    Two tiers. (1) Scalar weight: exp(ee) * (A B) with the bounded
    exponent ee <= slack -- one product per site, like the classic path.
    Its only inexactness is the underflow of the stored product's tail,
    absolute error <= exp(slack) * 2^-1074 per term: below 1e-19 in phi
    even after N terms and the 1/G1 division. (2) Rows whose exponent
    still exceeds slack -- their stored product max_z(A B) is < 1, it may
    even underflow to zero although the physical term is O(1) -- run per
    site in the log domain, exp(e + ln A + ln B), bounded by the per-site
    maximum of ln A + ln B (NOT by ln max_z(A B), which is -inf once the
    product underflows, 26 Oct 2026 review). Zeros stay exact zeros."""
    P = A * B
    w, lg = _beyond_weights(e, P, slack)
    out = w[:, None] * P
    if lg.size:
        out[lg] = _log_tier(e[lg], A[lg], B[lg], slack)
    return out


def _beyond_weights(e, P, slack):
    """Tier (1) of _beyond_rows: the scalar weights exp(min(e, bound)) of
    rows beyond the global cap, bound = slack - ln max_z P (P the stored
    product rows), and the indices of the rows that need tier (2) (their
    bounded exponent still exceeds slack; weight 0 here)."""
    with np.errstate(divide="ignore"):
        lnp = np.log(P.max(axis=1))             # -inf: product underflowed
    ee = np.minimum(e, slack - lnp)
    lg = np.flatnonzero(ee > slack)
    w = np.exp(np.minimum(ee, slack))
    w[lg] = 0.0
    return w, lg


def _log_tier(e, A, B, slack):
    """Tier (2) of _beyond_rows: exp(e + ln A + ln B) per site, bounded at
    e + max_z(ln A + ln B) <= slack."""
    with np.errstate(divide="ignore"):
        t = np.log(A) + np.log(B)
    e2 = np.minimum(e, slack - t.max(axis=1))
    return np.exp(e2[:, None] + t)


def _composition_law(runs, e, Gf, Gb, N, u_clip=U_CLIP):
    """Linear-chain composition law before the 1/G1 division:
    per_seg[mon] = sum_{s in mon's runs} exp(e[s]) * Gf~[s] * Gb~[s], with
    e[s] = lnC + Lf[s] + Lb[s] the per-segment log prefactor and Gf~/Gb~
    the stored (renormalised) propagator rows.

    Overflow safety (invariant 4): every intermediate stays below DBL_MAX
    ~ exp(709) even on the wildest transient. Rows within the GLOBAL cap
    (_composition_caps: stored products <= BIG^2, 1/G1 <= exp(U_CLIP), at
    most N terms) take the classic path -- the scalar weight
    W[s] = exp(e[s]) and one weighted matrix product per same-type run,
    bit-identical to the code before 26 Oct 2026, which applied this cap to
    EVERY row.

    That global cap is NOT a bound on physical states: it assumes the worst
    case max_z Gf~[s] Gb~[s] = BIG^2, but the renormalisation only bounds a
    row's MAXIMUM, not where it sits. When the forward and backward rows
    peak in different places -- a long, strongly self-charged chain pinned
    in the centre of a large field-free cell; a dilute graft inside a
    crowded slab -- max_z Gf~ Gb~ is tiny and the physical W exceeds the
    cap (e^640 vs e^356 for the 170-mer of tests/composition_cap_slab.in).
    The old clip there silently removed mass: phi too small, alpha absorbed
    it, the residual converged and theta came out wrong (28 % low in that
    test). Rows beyond the
    global cap therefore go to _beyond_rows: a scalar weight bounded by the
    exact per-row overflow bound, and per site in the log domain where even
    that does not suffice (the stored product underflows), so neither the
    scalar weight nor an underflowing product can lose mass. Cost: zero on
    the classic path; one product per site of the rows beyond it, logs only
    for rows whose exponent exceeds the per-row headroom. u_clip: the 1/G1
    headroom (_u_clip_of)."""
    cap, slack = _composition_caps(N, u_clip)
    W = np.exp(np.clip(e, -745.0, cap))
    hi = np.flatnonzero(e > cap)
    lg = hi[:0]
    if hi.size:
        # tier (1) folds into the matrix products below (their weight is
        # bounded at the exact per-row bound); tier (2) rows get weight 0
        # there and are added from the log domain
        W[hi], k = _beyond_weights(e[hi], Gf[hi] * Gb[hi], slack)
        lg = hi[k]
    per_seg = {}
    for mon, run in runs:
        contrib = W[run] @ (Gf[run] * Gb[run])
        per_seg[mon] = per_seg.get(mon, 0.0) + contrib
    if lg.size:
        rows = _log_tier(e[lg], Gf[lg], Gb[lg], slack)
        for mon, run in runs:
            k = (lg >= run.start) & (lg < run.stop)
            if k.any():
                per_seg[mon] = per_seg[mon] + rows[k].sum(axis=0)
    return per_seg


# ---------------------------------------------------------------- molecules
_BLOCK = re.compile(r"\(\s*([A-Za-z0-9_]+)\s*\)\s*(\d+)")


def parse_composition(comp):
    """Linear multi-block compositions like (X)1(A)100(G)1 -> [(mon, n)...].
    Branched/ring/dendrimer syntax is rejected with a clear message (the
    branched path lives in parse_architecture / Molecule._compute_phi_tree)."""
    if any(tok in comp for tok in ("[", "@")):
        raise NotImplementedError(
            f"composition '{comp}': branched syntax reached the linear parser "
            "(branched architectures — brackets, @dend, @comb — are handled by "
            "parse_architecture)")
    blocks = _BLOCK.findall(comp)
    if not blocks or _BLOCK.sub("", comp).strip():
        raise ValueError(f"cannot parse composition '{comp}'")
    return [(mon, int(n)) for mon, n in blocks]


# ------------------------------------------------------- branched (trees)
class TreeSeg:
    """One segment of a branched molecule: a node in the architecture tree.
    `children` holds both the backbone continuation and any side chains --
    the tree is rooted at the first segment of the composition string and
    makes no backbone/side distinction."""

    __slots__ = ("mon", "children")

    def __init__(self, mon):
        self.mon = mon
        self.children = []


def _parse_seq(s, pos, segments, mol_name):
    """Recursive-descent parse of a composition sequence starting at pos.
    Returns (first_seg, last_seg, next_pos); stops at ']' or end of string.

    Grammar (cf. Namics molecule.cpp Decomposition):
        seq     := item+
        item    := run | group | bracket
        run     := '(' NAME ')' INT              chain of INT segments
        group   := '(' seq ')' INT               the whole group INT times
        bracket := '[' seq ']'                   side chain on the PRECEDING
                                                 segment
    """
    first = tail = None

    def attach(seg):
        nonlocal first, tail
        if tail is None:
            first = seg
        else:
            tail.children.append(seg)
        tail = seg

    n = len(s)
    while pos < n:
        c = s[pos]
        if c == "]":
            break
        if c == "[":
            if tail is None:
                raise ValueError(
                    f"mol {mol_name}: side chain '[' with nothing to attach "
                    f"to in '{s}'")
            sub_first, _, pos = _parse_seq(s, pos + 1, segments, mol_name)
            if pos >= n or s[pos] != "]":
                raise ValueError(f"mol {mol_name}: unbalanced '[' in '{s}'")
            pos += 1
            if sub_first is None:                # '[(B)0]' or '[]'
                raise ValueError(
                    f"mol {mol_name}: empty side chain in '{s}' (a bracket "
                    "holds no segment; every run count inside it is 0)")
            tail.children.append(sub_first)      # side chain: tail unchanged
            continue
        if c != "(":
            raise ValueError(
                f"mol {mol_name}: cannot parse composition '{s}' at '{s[pos:]}'")
        m = re.match(r"\(\s*([A-Za-z0-9_#]+)\s*\)\s*(\d+)", s[pos:])
        if m:                                    # plain run (A)12
            mon, cnt = m.group(1), int(m.group(2))
            if mon not in segments:
                raise ValueError(f"mol {mol_name}: unknown mon '{mon}'")
            for _ in range(cnt):
                attach(TreeSeg(mon))
            pos += m.end()
            continue
        # group repeat ((O)1(C)2)5 -- parse the inner seq, then repeat
        depth, j = 1, pos + 1
        while j < n and depth:
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            j += 1
        if depth:
            raise ValueError(f"mol {mol_name}: unbalanced '(' in '{s}'")
        inner = s[pos + 1:j - 1]
        m = re.match(r"\s*(\d+)", s[j:])
        if not m:
            raise ValueError(
                f"mol {mol_name}: group '({inner})' needs a repeat count")
        for _ in range(int(m.group(1))):
            sub_first, sub_tail, endp = _parse_seq(inner, 0, segments,
                                                   mol_name)
            if endp != len(inner) or sub_first is None:
                raise ValueError(
                    f"mol {mol_name}: cannot parse group '({inner})'")
            attach(sub_first)
            tail = sub_tail
        pos = j + m.end()
    return first, tail, pos


def _chain(mons, segments, mol_name):
    """A plain linear chain of TreeSegs from a composition substring."""
    first, tail, endp = _parse_seq(mons, 0, segments, mol_name)
    if first is None or endp != len(mons):
        raise ValueError(f"mol {mol_name}: cannot parse '{mons}'")
    return first, tail


def _expand_dend(body, segments, mol_name):
    """@dend(X,(A)24,2;A,(B)24,2;...) -> tree. Each ';'-separated generation
    is (junction mon, arm composition, functionality[, arm2, f2, ...]); the
    junctions of generation g+1 are appended to the END of every generation-g
    arm (grammar confirmed against the compiled Namics via total chain
    lengths and per-type fractions: N = 391 for the dendrimers-on-a-line
    example, N = 34/1006 for the solvation stars, N = 4 for @dend water)."""
    gens = []
    for gtxt in body.split(";"):
        parts = [p.strip() for p in gtxt.split(",")]
        if len(parts) < 3 or len(parts) % 2 == 0:
            raise ValueError(
                f"mol {mol_name}: @dend generation '{gtxt}' must be "
                "junction,arm,f[,arm2,f2,...]")
        junction = parts[0]
        if junction not in segments:
            raise ValueError(f"mol {mol_name}: unknown mon '{junction}'")
        arms = [(parts[i], int(parts[i + 1]))
                for i in range(1, len(parts), 2)]
        if len(arms) > 1:
            raise NotImplementedError(
                f"mol {mol_name}: asymmetric dendrimers (several arm types "
                "per generation) are not supported yet -- needs the full "
                "Namics")
        gens.append((junction, arms))

    def build(g):
        node = TreeSeg(gens[g][0])
        for arm_txt, f in gens[g][1]:
            for _ in range(f):
                first, tailseg = _chain(arm_txt, segments, mol_name)
                if g + 1 < len(gens):
                    tailseg.children.append(build(g + 1))
                node.children.append(first)
        return node

    return build(0)


def _expand_comb(body, segments, mol_name):
    """@comb((B)10;B,(A)25,(B)9,100;(B)1) -> tree: lead-in; n_rep repeats of
    [junction + tooth side chain + spacer]; lead-out (grammar confirmed
    against the compiled Namics: N = 3511, per-type fractions exact)."""
    parts = [p.strip() for p in body.split(";")]
    if len(parts) != 3:
        raise ValueError(
            f"mol {mol_name}: @comb needs lead-in;junction,tooth,spacer,n;"
            "lead-out")
    rep = [p.strip() for p in parts[1].split(",")]
    if len(rep) != 4:
        raise ValueError(
            f"mol {mol_name}: @comb repeat part '{parts[1]}' must be "
            "junction,tooth,spacer,n")
    junction, tooth_txt, spacer_txt, n_rep = rep[0], rep[1], rep[2], int(rep[3])
    if junction not in segments:
        raise ValueError(f"mol {mol_name}: unknown mon '{junction}'")
    root, tail = _chain(parts[0], segments, mol_name)
    for _ in range(n_rep):
        j = TreeSeg(junction)
        tail.children.append(j)
        tooth_first, _ = _chain(tooth_txt, segments, mol_name)
        j.children.append(tooth_first)
        sp_first, sp_tail = _chain(spacer_txt, segments, mol_name)
        j.children.append(sp_first)
        tail = sp_tail
    out_first, out_tail = _chain(parts[2], segments, mol_name)
    tail.children.append(out_first)
    return root


def _expand_group_sugar(s):
    """Expand parenthesised group repeats textually: ((O)1(C)2)5 ->
    (O)1(C)2(O)1(C)2... (linear sugar, cf. the Namics C12E5 example).
    Innermost groups first; the caller strips whitespace."""
    while True:
        i = s.find("((")
        if i < 0:
            return s
        depth, j = 1, i + 1
        while j < len(s) and depth:
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            j += 1
        if depth:
            raise ValueError(f"unbalanced '(' in composition '{s}'")
        m = re.match(r"\d+", s[j:])
        if not m:
            raise ValueError(
                f"group '({s[i + 1:j - 1]})' needs a repeat count in '{s}'")
        s = s[:i] + s[i + 1:j - 1] * int(m.group(0)) + s[j + m.end():]


def parse_architecture(comp, segments, mol_name):
    """Branched composition -> rooted TreeSeg tree (or None for linear)."""
    comp = comp.strip()
    if comp.startswith("@"):
        m = re.match(r"@(dend|comb)\s*\((.*)\)\s*$", comp)
        if not m:
            raise NotImplementedError(
                f"mol {mol_name}: composition '{comp}' not supported "
                "(supported generators: @dend, @comb)")
        if m.group(1) == "dend":
            return _expand_dend(m.group(2), segments, mol_name)
        return _expand_comb(m.group(2), segments, mol_name)
    if "[" in comp:
        root, _, endp = _parse_seq(comp, 0, segments, mol_name)
        if root is None or endp != len(comp):
            raise ValueError(f"mol {mol_name}: cannot parse '{comp}'")
        return root
    return None                                   # linear (incl. group sugar)


# ------------------------------------------------ polydispersity (one-pass)
def schulz_zimm(Nn, pdi, nmax, nmin=1):
    """Schulz-Zimm NUMBER-fraction distribution f[N], N = 0..nmax.
    pdi = Mw/Mn (>1); pdi = 1 is a delta at round(Nn)."""
    f = np.zeros(nmax + 1)
    if pdi <= 1.0 + 1e-9:
        f[int(round(Nn))] = 1.0
        return f
    k = 1.0 / (pdi - 1.0)
    n = np.arange(nmin, nmax + 1, dtype=float)
    lnf = k * np.log(k / Nn) - math.lgamma(k) + (k - 1) * np.log(n) - k * n / Nn
    f[nmin:] = np.exp(lnf)
    f /= f.sum()
    return f


def lognormal_dist(Nn, pdi, nmax, nmin=1):
    """Log-normal NUMBER-fraction distribution f[N], N = 0..nmax
    (radical/industrial synthesis): ln n ~ Normal(mu, s2) with s2 = ln(pdi),
    mu = ln(Nn) - s2/2, so E[n] = Nn and Mw/Mn = e^{s2} = pdi exactly (before
    integer truncation). Heavier tail than Schulz-Zimm at equal PDI -- the
    support-window clip warning matters sooner."""
    f = np.zeros(nmax + 1)
    if pdi <= 1.0 + 1e-9:
        f[int(round(Nn))] = 1.0
        return f
    s2 = math.log(pdi)
    mu = math.log(Nn) - 0.5 * s2
    n = np.arange(nmin, nmax + 1, dtype=float)
    lnf = -np.log(n) - (np.log(n) - mu) ** 2 / (2.0 * s2)
    f[nmin:] = np.exp(lnf - lnf.max())
    f /= f.sum()
    return f


def normal_dist(Nn, pdi, nmax, nmin=1):
    """Truncated-Gaussian NUMBER-fraction distribution f[N]: n ~
    Normal(Nn, sig2) with sig = Nn*sqrt(pdi-1) (so Mw/Mn = 1 + sig2/Nn2 =
    pdi before truncation), CUT to n >= nmin and renormalised -- a Gaussian
    on positive integers is necessarily clipped ('bit awkward, but alas');
    the cut shifts the REALIZED moments up slightly, which the kal
    Mn/Mw/PDI columns and the .dist output report honestly."""
    f = np.zeros(nmax + 1)
    if pdi <= 1.0 + 1e-9:
        f[int(round(Nn))] = 1.0
        return f
    sig = Nn * math.sqrt(pdi - 1.0)
    n = np.arange(nmin, nmax + 1, dtype=float)
    f[nmin:] = np.exp(-((n - Nn) ** 2) / (2.0 * sig * sig))
    f /= f.sum()
    return f


def poisson_dist(Nn, nmax, nmin=1):
    """Poisson NUMBER-fraction distribution f[N] (living/anionic
    polymerization): n - 1 ~ Poisson(lam) with lam = Nn - 1, so E[n] = Nn
    and the PDI is DETERMINED, Mw/Mn = 1 + lam/Nn^2 ~ 1 + 1/Nn -- narrow
    but honestly not a delta. Takes no dispersity parameter."""
    f = np.zeros(nmax + 1)
    lam = float(Nn) - 1.0
    if lam <= 1e-12:
        f[max(int(round(Nn)), 1)] = 1.0
        return f
    n = np.arange(max(nmin, 1), nmax + 1, dtype=float)
    lnf = -lam + (n - 1.0) * math.log(lam) - np.array(
        [math.lgamma(v) for v in n])
    f[max(nmin, 1):] = np.exp(lnf - lnf.max())
    f /= f.sum()
    return f


def flory_dist(Nn, nmax, nmin=1):
    """Flory most-probable NUMBER-fraction distribution f[N] (step-growth
    at conversion p): f(n) = (1-p) p^(n-1) with p = 1 - 1/Nn, so E[n] = Nn
    and Mw/Mn = 1 + p -> 2. Mathematically the Schulz-Zimm k = 1 member;
    the named keyword documents intent and takes no dispersity parameter."""
    f = np.zeros(nmax + 1)
    if Nn <= 1.0 + 1e-12:
        f[1] = 1.0
        return f
    p = 1.0 - 1.0 / float(Nn)
    n = np.arange(max(nmin, 1), nmax + 1, dtype=float)
    f[max(nmin, 1):] = np.exp((n - 1.0) * math.log(p))
    f /= f.sum()
    return f


# distribution registry: kind -> (generator, needs_dispersity)
_DISTRIBUTIONS = {
    "schulz_zimm": (schulz_zimm, True),
    "schulz-zimm": (schulz_zimm, True),
    "sz": (schulz_zimm, True),
    "lognormal": (lognormal_dist, True),
    "log-normal": (lognormal_dist, True),
    "normal": (normal_dist, True),
    "gaussian": (normal_dist, True),
    "poisson": (poisson_dist, False),
    "flory": (flory_dist, False),
}


def make_distribution(kind, Nn, pdi, nmax, nmin=1):
    """Dispatch a NUMBER-fraction distribution by keyword (`mol : X :
    distribution : <kind>`). Kinds without a dispersity parameter (poisson,
    flory) ignore pdi; the caller warns if one was declared.

    SHORTEST LENGTH nmin > 1 (9 Dec 2026):
    a kind WITHOUT a dispersity parameter is defined by its mean alone, so
    its parameter is chosen such that the CONDITIONAL mean on n >= nmin is
    the declared Nn: the distribution is generated on n' = n - (nmin - 1)
    >= 1 with mean Nn - (nmin - 1) and shifted up (flory p = 1 - 1/(Nn -
    nmin + 1); poisson n - nmin ~ Poisson(Nn - nmin)). Cutting the nmin = 1
    generator instead moved a memoryless flory up by a whole segment. The
    kinds WITH a dispersity parameter keep the cut + renormalisation (their
    declared pair (Mn, PDI) cannot be met by a shift alone; the caller's
    moment note reports the realised pair)."""
    gen, needs_pdi = _DISTRIBUTIONS[kind]
    if needs_pdi:
        return gen(Nn, pdi, nmax, nmin)
    shift = max(int(nmin), 1) - 1
    if shift == 0:
        return gen(Nn, nmax, nmin)
    f = np.zeros(nmax + 1)
    f[shift:] = gen(float(Nn) - shift, nmax - shift, 1)
    return f


def _dist_moments(f):
    """(Mn, PDI = Mw/Mn) of a number-fraction array f[n], n = the index."""
    n = np.arange(len(f), dtype=float)
    m0 = float(f.sum())
    m1 = float((n * f).sum())
    return m1 / m0, float((n * n * f).sum()) * m0 / m1 ** 2


def _untruncated_moments(kind, Nn, pdi, nmax, nmin, cap=4_000_000):
    """(Mn, PDI, converged) of the distribution `kind` without the support
    window: the generator is evaluated on ever wider windows (from
    max(40*Nn+60, 2*nmax), doubling) until the PDI moves by less than 1e-7
    relative. A vector evaluation, no propagation. `converged` is False
    when `cap` lengths did not suffice (a very fat log-normal tail); the
    PDI is then a lower bound."""
    nmax = max(int(40 * Nn + 60), 2 * nmax)
    prev = None
    while True:
        mn, p = _dist_moments(make_distribution(kind, Nn, pdi, nmax, nmin))
        if prev is not None and abs(p - prev) <= 1e-7 * p:
            return mn, p, True
        if nmax >= cap:
            return mn, p, False
        prev, nmax = p, 2 * nmax


def _tail_window(kind, Nn, pdi, nmax0, nmin, tol, name, cap=4_000_000):
    """Smallest length window nmax such that the distribution `kind`
    (evaluated without a window) carries at most a fraction `tol` of its
    WEIGHT, sum m f(m), at lengths m > nmax. The reference distribution is
    evaluated on windows doubling from max(40*Nn+60, 2*nmax0) until the
    tail of that reference itself is below tol/100 of the weight; a vector
    evaluation, no propagation."""
    nref = max(int(40 * Nn + 60), 2 * nmax0)
    while True:
        f = make_distribution(kind, Nn, pdi, nref, nmin)
        w = np.arange(len(f), dtype=float) * f
        tail = np.cumsum(w[::-1])[::-1] / w.sum()   # tail[m] = W(>= m)/W
        # the reference window must itself be converged at tol: its last
        # lengths carry (much) less than tol of the weight
        if tail[int(0.9 * nref)] <= 1e-2 * tol:
            break
        if nref >= cap:
            raise ValueError(
                f"mol {name}: tail_tolerance {tol:g} needs a length window "
                f"beyond {cap} for this {kind} distribution -- loosen the "
                "tolerance")
        nref *= 2
    # tail[m + 1] = weight beyond m; first m where it drops to tol
    beyond = np.append(tail[1:], 0.0)
    nmax = int(np.argmax(beyond <= tol))
    return max(nmax, nmin + 1)


def onepass_brush(lat, GF_pre, GB, Gterm, f, theta, pre_mons, bmon, term_mon):
    """Density of a POLYDISPERSE grafted (restricted) chain in ONE forward +
    ONE backward pass -- cost independent of how many chain lengths f spans.

    Chain = fixed prefix (segments `pre_mons`, e.g. the grafting block) + a
    distributed homopolymer block of monomer `bmon` (the backbone, length
    distributed by f over total length N) + an optional single terminal segment
    `term_mon` (e.g. a repulsive end). The forward stem is shared; the backward
    is seeded at every length's free end by f[N]/G_N with the per-length
    partition function G_N taken from the same forward pass, and renormalised by
    the forward step factors so 1/G_N stays O(1) (no overflow for long chains).
    Returns (phi_per_seg dict, sigma=chains/area, lnGN) with lnGN the
    per-length TRUE-frame log partition functions on the support (NaN
    elsewhere or where the field killed the chain) -- free of charge from
    the ws the seeds already need, and what the FLOATING restricted
    molecule's implied bulk consumes."""
    M = lat.M
    nmax = len(f) - 1
    P = len(GF_pre)
    Nn = float(np.dot(np.arange(len(f)), f))
    sigma = theta / Nn
    # NB every set_bounds call below uses the DEFAULT fill (surface faces
    # -> 0, mirror -> copy): exactly what a propagator wants.

    # by construction (_setup_poly) every supported length exceeds the prefix:
    # the distributed block follows the P prefix segments (+ optional tail)
    assert not np.any(f[:P + 1] > 0), "polydisperse support overlaps prefix"

    GF = np.zeros((nmax + 1, M)); mfwd = np.ones(nmax + 2)
    GF[1] = GF_pre[0]
    for s in range(2, nmax + 1):
        g = lat.propagate(GF[s - 1], GF_pre[s - 1] if s <= P else GB)
        m = g.max(); m = m if (m > 0 and np.isfinite(m)) else 1.0
        GF[s] = g / m; mfwd[s] = m
    # per-length partition functions ws[s], needed where f[s] > 0 (backward
    # seeds and the terminal-segment weights). Without a distinct terminal
    # segment (Gterm is GB) the propagation ws would repeat is EXACTLY the
    # forward step already taken (every supported s exceeds P, see the assert
    # above, so that step used GB): propagate(GF[s-1], GB) = mfwd[s]*GF[s],
    # hence ws[s] = mfwd[s] * weighted_sum(GF[s]) -- a scalar dot instead of
    # a full propagation sweep.
    ws = np.ones(nmax + 1)
    lnGN = np.full(nmax + 1, np.nan)
    # lnprod[s-1] = sum_{k<=s-1} ln mfwd[k]: re-inflates ws[s] (stored frame)
    # to the true-frame ln GN_s (mfwd[0] = mfwd[1] = 1 contribute 0)
    lnprod = np.cumsum(np.log(mfwd))
    if not (Gterm is GB) and lat.fjc == 1:
        # adjoint form of the terminal step: lattice reciprocity
        # L_z lambda(z->y) = L_y lambda(y->z) (exact for the planar/curved
        # step weights, incl. the mirror ghost fold, which is
        # L-self-adjoint) gives weighted_sum(propagate(x, Gterm)) = dot(L * <Gterm>, x)
        # with the same ghost convention -- one stencil once, then a
        # scalar dot per length instead of a propagation sweep.
        wvec = lat.L * lat.site_average(lat.set_bounds(Gterm))
    else:
        wvec = None
    for s in range(2, nmax + 1):
        if f[s] > 0:
            if Gterm is GB:
                v = mfwd[s] * lat.weighted_sum(GF[s])
            elif wvec is not None:
                v = float(np.dot(wvec, GF[s - 1]))
            else:                       # fjc > 1: honest terminal propagation
                v = lat.weighted_sum(lat.propagate(GF[s - 1], Gterm))
            ws[s] = v if v > 0 else 1.0
            if v > 0:
                lnGN[s] = math.log(v) + lnprod[s - 1]
    Ab = np.zeros((nmax + 2, M))
    for s in range(nmax, 1, -1):
        seed = (f[s] / ws[s]) * mfwd[s] * Gterm if f[s] > 0 else 0.0
        # the backward step carries the single-segment weight of the monomer
        # AT position s (Gb(.,s) = G_s * <Gb(.,s+1)>): prefix positions
        # 2..P use their prefix monomer GF_pre[s-1], only the distributed
        # backbone uses GB. Using GB through a multi-segment prefix corrupts
        # the prefix-segment densities (found in the 5 Jul 2026 review;
        # latent because every shipped input has a single-segment prefix).
        seg = GB if s > P else GF_pre[s - 1]
        Ab[s] = seed + lat.propagate(Ab[s + 1], seg) / mfwd[s + 1]

    per = {}
    def add(mon, arr):
        per[mon] = per.get(mon, 0.0) + arr
    # density accumulation over all lengths in one stacked stencil:
    #   phi_s = sigma * GF[s] * <Ab[s+1]> / mfwd[s+1],   s = 1..nmax,
    # prefix rows go to their own segment types, backbone rows sum into one
    # weighted matrix product.
    SB = lat.site_average_many(lat.set_bounds_many(Ab[2:nmax + 2]))
    w = sigma / mfwd[2:nmax + 2]                    # weight of row s at s-1
    C = GF[1:nmax + 1] * SB                         # (nmax, M)
    for s in range(1, P + 1):
        add(pre_mons[s - 1], w[s - 1] * C[s - 1])
    add(bmon, w[P:] @ C[P:])
    Fterm = np.zeros(M)
    for s in range(1, nmax):
        if f[s + 1] > 0:
            Fterm += (f[s + 1] / ws[s + 1]) * GF[s]
    ft = lat.site_average(lat.set_bounds(Fterm))
    add(term_mon, sigma * Gterm * ft)
    return per, sigma, lnGN


def onepass_free(lat, GF_pre, GB, Gterm, f, phibulk, pre_mons, bmon,
                 term_mon):
    """Density of a POLYDISPERSE FREE (non-grafted) chain in ONE forward +
    ONE backward pass. The bulk is
    an equilibrium mixture: chain number density c = phibulk/N_n, the
    length-n component seeds the shared backward accumulator with absolute
    weight c*f(n) -- NO per-length partition function (that is the
    restricted case's theta bookkeeping). In the code's renormalised
    frames the seed at length s carries exp(-Lsuf[s]) with
    Lsuf[s] = sum_{k>s} ln mfwd[k] (suffix log-products), and the density
    rows are re-inflated by exp(LTOT + ledger) -- all exponents combined
    IN LOG before a single exp per row, with lazy per-row rescaling of the
    accumulator (Invariant 4: any new propagator keeps the log-domain
    bookkeeping). At a SOLVED state the exponents are bounded by
    ln(1/phibulk)+O(1) (phi <= 1); wildly unphysical transients can still
    overflow, the same documented caveat as the restricted one-pass.
    Far-field identity (algebraic, machine-precision): phi -> phibulk.
    Returns (phi_per_seg dict, c = chains per site in the bulk)."""
    M = lat.M
    nmax = len(f) - 1
    P = len(GF_pre)
    Nn = float(np.dot(np.arange(len(f)), f))
    c = phibulk / Nn
    # default ghost fills throughout (surface -> 0), like onepass_brush
    assert not np.any(f[:P + 1] > 0), "polydisperse support overlaps prefix"
    if c <= 0.0:
        z = np.zeros(M)
        per = {mon: z.copy() for mon in set(pre_mons + [bmon, term_mon])}
        return per, 0.0

    # forward stem, identical to onepass_brush
    GF = np.zeros((nmax + 1, M)); mfwd = np.ones(nmax + 2)
    GF[1] = GF_pre[0]
    for s in range(2, nmax + 1):
        g = lat.propagate(GF[s - 1], GF_pre[s - 1] if s <= P else GB)
        m = g.max(); m = m if (m > 0 and np.isfinite(m)) else 1.0
        GF[s] = g / m; mfwd[s] = m
    lnm = np.log(mfwd)                          # ln mfwd[k]; ln 1 = 0 pads
    # Lsuf[s] = sum_{k=s+1..nmax+1} ln mfwd[k]; LTOT = sum over all k
    Lsuf = np.zeros(nmax + 3)
    for s in range(nmax, 0, -1):
        Lsuf[s] = Lsuf[s + 1] + lnm[s + 1]
    LTOT = Lsuf[1]                              # mfwd[1] = 1
    lnc = math.log(c)

    # backward accumulator with a per-row lazy log ledger: stored row
    # Ab[s] = true row * exp(-Lb[s])
    BIGL = math.log(BIG)
    Ab = np.zeros((nmax + 2, M)); Lb = np.zeros(nmax + 2)
    for s in range(nmax, 1, -1):
        seg = GB if s > P else GF_pre[s - 1]
        row = lat.propagate(Ab[s + 1], seg) / mfwd[s + 1]
        L = Lb[s + 1]
        if f[s] > 0:
            # seed_true = c f[s] exp(-Lsuf[s]) * Gterm; stored frame e^{-L}
            a = lnc + math.log(f[s]) - Lsuf[s] - L
            if a > 700.0:
                # the seed dwarfs the carried rows: move the frame to the
                # seed instead of clipping its weight (a clip here booked
                # e^(a - 700) too little in the ledger -- silent mass loss
                # for every shorter length, 26 Oct 2026 review)
                row = row * math.exp(-a) + Gterm
                L = L + a
            elif a > -700.0:                    # else negligible vs register
                row = row + math.exp(a) * Gterm
        mx = row.max()
        if mx > BIG or (0.0 < mx < 1.0 / BIG):
            row = row / mx
            L = L + math.log(mx)
        Ab[s] = row; Lb[s] = L

    per = {}
    def add(mon, arr):
        per[mon] = per.get(mon, 0.0) + arr
    # density: phi_s = exp(LTOT + Lb[s+1]) * GF[s]*<Ab[s+1]>/mfwd[s+1] --
    # c enters ONCE, through the backward seeds (the restricted code's
    # sigma enters once through the row weights instead; putting c in both
    # was the first bug the far-field anchor caught)
    SB = lat.site_average_many(lat.set_bounds_many(Ab[2:nmax + 2]))
    lnw = (LTOT + Lb[2:nmax + 2]) - lnm[2:nmax + 2]
    w = np.exp(np.minimum(lnw, 700.0))          # row weights, s = 1..nmax
    C = GF[1:nmax + 1] * SB                     # (nmax, M)
    # a row weight beyond e^700 is physical when the stored stem and
    # backward rows peak apart (their product max is < e^-700): those rows
    # get the composition law's exact treatment (_beyond_rows; direct
    # densities, no 1/G1, at most nmax terms) instead of a silent clip
    hi = np.flatnonzero(lnw > 700.0)
    if hi.size:
        w[hi] = 0.0
        rows = _beyond_rows(lnw[hi], GF[1:nmax + 1][hi], SB[hi],
                            _composition_caps(nmax, 0.0)[1])
        for r, k in zip(rows, hi):              # row k is length s = k + 1
            add(pre_mons[k] if k < P else bmon, r)
    for s in range(1, P + 1):
        add(pre_mons[s - 1], w[s - 1] * C[s - 1])
    add(bmon, w[P:] @ C[P:])
    # terminal-segment density: chain ends at total length n = s+1 pair
    # Gterm with the forward stem at s; per-row scalar exp as above
    Fterm = np.zeros(M)
    for s in range(1, nmax):
        if f[s + 1] > 0:
            # true weight c f[s+1] * P_s = c f[s+1] exp(LTOT - Lsuf[s] - lnm[s+1]... )
            lw = lnc + math.log(f[s + 1]) + (LTOT - Lsuf[s + 1] - lnm[s + 1])
            # (an overflow guard only: GF[s] has max 1, so lw > 700 would
            # mean a terminal density >> 1 -- never a physical state)
            Fterm += math.exp(min(lw, 700.0)) * GF[s]
    ft = lat.site_average(lat.set_bounds(Fterm))
    add(term_mon, Gterm * ft)
    return per, c


def _parse_graft_sites(lat, txt, mol_name):
    """Parse `mol : X : graft_sites : <box>[+<box>+...]` into a float site
    mask, the union of interior boxes (quenched grafting, theory note
    section 7). Each '+'-separated box uses
    the lattice's existing range grammar: 1-gradient 'z' or 'zlo;zhi' in
    physical layers (fjc-scaled exactly like pinned_range); N-D the
    LatticeND box grammar 'xlo,ylo[,zlo];xhi,yhi[,zhi]' via parse_range
    (interior masks only -- the wall-face detection is a frozen-wall
    concern, ignored here). Wall keywords (lowerbound/upperbound) are
    rejected: graft sites are interior sites."""
    mask = np.zeros(lat.M)
    for box in str(txt).split("+"):
        box = box.strip()
        if not box:
            raise ValueError(
                f"mol {mol_name}: empty box in graft_sites '{txt}' "
                "(grammar: <box>[+<box>+...])")
        if getattr(lat, "gradients", 1) > 1:
            bmask, _face = lat.parse_range(box)
            bmask = np.asarray(bmask, dtype=float).ravel()
            if not np.any(bmask > 0):
                raise ValueError(
                    f"mol {mol_name}: graft_sites box '{box}' selects no "
                    "interior sites ('lowerbound'/'upperbound' are wall "
                    "faces, not graft sites; use the box grammar "
                    "'xlo,ylo[,zlo];xhi,yhi[,zhi]')")
            mask = np.maximum(mask, bmask)
            continue
        r = box.lower().rstrip(";")   # tolerate a trailing ';' like Namics
        try:
            if ";" in r:
                lo, hi = (int(v) for v in r.split(";"))
            else:
                lo = hi = int(r)
        except ValueError:
            raise ValueError(
                f"mol {mol_name}: cannot parse graft_sites box '{box}' "
                "(1-gradient grammar: 'z' or 'zlo;zhi', physical layers)")
        fjc = lat.fjc
        if not 1 <= lo <= hi <= lat.MX // fjc:
            raise ValueError(
                f"mol {mol_name}: graft_sites box '{box}' out of bounds "
                f"(layers 1..{lat.MX // fjc})")
        mask[lo * fjc:(hi + 1) * fjc] = 1.0
    return mask


class Molecule:
    def __init__(self, name, params, segments, lat, composition):
        self.name = name
        self.lat = lat
        self._segments = segments      # the segment table (quenched sites)
        # a molecule without its freedom, or a free/restricted one without
        # its amount, used to default to an EMPTY molecule -- every output
        # then described the system without it, silently (review 6 Oct
        # 2026, #59; Namics refuses all three, molecule.cpp:460-566). An
        # explicit 'theta : 0' / 'phibulk : 0' stays the way to switch a
        # molecule off.
        freedom = last(params, "freedom")
        if freedom is None:
            raise ValueError(
                f"mol {name}: no 'freedom' given (free, restricted, solvent "
                "or neutralizer)")
        self.freedom = str(freedom).strip()
        if self.freedom in ("range_restricted", "fill_range", "clamped",
                            "tagged", "gradient"):
            raise NotImplementedError(
                f"mol {name}: freedom : {self.freedom} is not yet ported to "
                "PySFBox; use the C++ Namics")
        if self.freedom not in ("free", "restricted", "solvent",
                                "neutralizer"):
            raise ValueError(
                f"mol {name}: freedom '{self.freedom}' not recognized (free, "
                "restricted, solvent or neutralizer)"
                + _suggest(self.freedom.lower(), ("free", "restricted",
                                                  "solvent", "neutralizer")))
        if self.freedom == "free" and last(params, "phibulk") is None:
            raise ValueError(
                f"mol {name}: freedom : free needs a 'phibulk' (the bulk "
                "volume fraction)")
        if self.freedom == "restricted" and last(params, "theta") is None \
                and last(params, "n") is None:
            raise ValueError(
                f"mol {name}: freedom : restricted needs 'theta' (the amount "
                "in the box) or 'n' (the number of molecules)")
        comp = re.sub(r"\s+", "", composition)
        if not comp.startswith("@"):
            # group-repeat sugar ((O)1(C)2)5 is linear-syntax only; @dend/
            # @comb bodies contain '((' patterns of their own grammar
            comp = _expand_group_sugar(comp)
        self.tree = parse_architecture(comp, segments, name)
        if self.tree is not None:
            self._index_tree()          # pre-order arrays, classes, seq
        else:
            self.blocks = parse_composition(comp)
            self.seq = []  # segment object per chain position s = 0..N-1
            for mon, n in self.blocks:
                if mon not in segments:
                    raise ValueError(f"mol {name}: unknown mon '{mon}'")
                self.seq.extend([segments[mon]] * n)
        self.N = len(self.seq)
        # an empty chain ('(A)0') died in a ZeroDivisionError, a frozen mon
        # in a chain in a bare KeyError at the first residual (9 Dec 2026);
        # Namics refuses the latter explicitly (molecule.cpp)
        if self.N == 0:
            raise ValueError(
                f"mol {name}: composition '{composition}' holds no segment "
                "(every run count is 0)")
        frozen = sorted({sg.name for sg in self.seq
                         if sg.freedom == "frozen"})
        if frozen:
            raise ValueError(
                f"mol {name}: composition contains frozen segment(s) "
                f"{', '.join(frozen)}: a frozen mon is a wall, not part of a "
                "chain -- declare it only through its frozen_range (as in "
                "Namics); a chain anchored to a site uses a pinned mon")
        self.phibulk = float(last(params, "phibulk", 0.0))
        self.n = float(last(params, "n", 0.0))
        self.theta = float(last(params, "theta", self.n * self.N))
        # amounts outside their domain have no physical state: a negative
        # free phibulk ran the empty molecule while the bulk closure, the
        # excess and Omega used the negative number (theta_exc = L|phibulk|),
        # a negative theta/n ran theta = 0 under the declared label (review
        # 27 Oct 2026, #32; Namics molecule.cpp:421/506 refuses both).
        # Written as 'not (..)' so NaN is refused too; the solvent's and
        # the neutralizer's phibulk are set by the bulk closure, not declared
        if self.freedom == "free" and not (0.0 <= self.phibulk <= 1.0):
            raise AmountDomainError(
                f"mol {name}: phibulk {self.phibulk:g} is out of range "
                "0 .. 1 (a bulk volume fraction; 'phibulk : 0' switches "
                "the molecule off)")
        if self.freedom == "restricted":
            for key in ("theta", "n"):
                if last(params, key) is not None \
                        and not (getattr(self, key) >= 0.0):
                    raise AmountDomainError(
                        f"mol {name}: {key} {getattr(self, key):g} is out "
                        f"of range (an amount, >= 0; '{key} : 0' switches "
                        "the molecule off)")
        self.phi_per_seg = {}   # segment name -> profile
        self.phi = np.zeros(lat.M)
        self.GN = 0.0
        self.lnGN = np.inf      # unknown until the first propagation ->
        #                         implied bulk theta/GN starts at 0
        # consecutive same-type runs of the chain -- the composition law sums
        # each run with one vectorised operation instead of per-segment steps
        self._type_runs = []
        pos = 0
        for mon, cnt in self.blocks:
            self._type_runs.append((mon, slice(pos, pos + cnt)))
            pos += cnt
        # a palindromic sequence (every homopolymer, symmetric multiblocks)
        # makes the backward propagator the exact mirror of the forward one:
        # Gb[s] = Gf[N-1-s] bit-for-bit, so the backward pass can be skipped
        names = [s.name for s in self.seq]
        self._palindrome = names == names[::-1]
        # a molecule with a pinned segment is grafted: its implied bulk
        # density is zero (cf. Namics IsPinned in System::ComputePhis)
        self.has_pinned = any(s.freedom == "pinned" for s in self.seq)
        if self.has_pinned and self.freedom != "restricted":
            raise ValueError(
                f"mol {name}: contains pinned segment(s), which requires "
                "freedom : restricted (as in Namics)")
        self._Gf = None         # propagator buffers, reused between calls
        self._Gb = None
        # polydispersity: dispersity > 1 distributes the backbone block
        # length (one-pass propagation, see onepass_brush/onepass_free).
        # dispersity : 1.0 (the default) leaves every path bit-identical.
        self.dispersity = float(last(params, "dispersity", 1.0))
        if not self.dispersity >= 1.0:
            raise ValueError(f"mol {name}: dispersity : {self.dispersity:g} "
                             "must be >= 1 (Mw/Mn; 1 = monodisperse)")
        # `mol : X : distribution : <kind>` (default schulz_zimm).
        # poisson/flory have a DETERMINED dispersity and make the chain
        # polydisperse by the keyword alone; a contradicting `dispersity`
        # is warned about and ignored (never silently wrong).
        self.dist_kind = str(last(params, "distribution",
                                  "schulz_zimm")).strip().lower()
        if self.dist_kind not in _DISTRIBUTIONS:
            raise ValueError(
                f"mol {name}: distribution '{self.dist_kind}' not known "
                f"(available: schulz_zimm, lognormal, normal/gaussian, "
                "poisson, flory)")
        _, _needs_pdi = _DISTRIBUTIONS[self.dist_kind]
        if not _needs_pdi and self.dispersity > 1.0 + 1e-9:
            print(f"  warning: mol {name}: distribution "
                  f"'{self.dist_kind}' has a DETERMINED dispersity; the "
                  f"declared 'dispersity : {self.dispersity:g}' is ignored "
                  "(the realized PDI is in the kal Mn/Mw/PDI columns)")
        # `mol : X : tail_tolerance : eps`: size the length window so that
        # at most a fraction eps of the distributed block's WEIGHT (sum m
        # f(m)) lies beyond it, instead of the default 6*Mn+60. Absent =
        # the default window.
        tt = last(params, "tail_tolerance")
        self.tail_tolerance = None if tt is None else float(tt)
        if self.tail_tolerance is not None and not (
                0.0 < self.tail_tolerance < 1.0):
            raise ValueError(
                f"mol {name}: tail_tolerance : {tt} must lie strictly "
                "between 0 and 1 (the weight fraction of the distributed "
                "block allowed beyond the length window, e.g. 1e-8)")
        self.poly = (self.dispersity > 1.0 + 1e-9) or not _needs_pdi
        if self.tail_tolerance is not None and not self.poly:
            print(f"  warning: mol {name}: tail_tolerance is ignored -- the "
                  "chain length is not distributed (dispersity 1)")
        if self.poly and self.tree is not None:
            raise NotImplementedError(
                f"mol {name}: dispersity on a branched molecule is not "
                "supported (one distributed block per molecule, linear "
                "chains only)")
        if self.poly and getattr(lat, "gradients", 1) > 1:
            raise NotImplementedError(
                f"mol {name}: dispersity on a {lat.gradients}-gradient "
                "lattice is not supported in this release (polydisperse "
                "chains run on 1-gradient lattices); use gradients : 1")
        if self.poly:
            self._setup_poly()
        # molecular VOLUME Q in b^3 units: every expression that counts
        # molecules (n = theta/Q, mu, F, the ideal term of Omega) uses Q,
        # never the segment count N. Q = N when no segment is sized (and
        # the realized Nn for a polydisperse molecule).
        self._bond_w = None
        if len(self.seq) == 1:
            self.Q = self.seq[0].size
        else:
            szd = sorted({s.name for s in self.seq if s.size != 1.0})
            if szd and (self.tree is not None or self.poly):
                raise NotImplementedError(
                    f"mol {name}: seg_size != 'b' on mon(s) {szd} in a "
                    "BRANCHED or POLYDISPERSE molecule is not supported "
                    "(the per-bond stencils of mixed-size chains are wired "
                    "for linear monodisperse chains only)")
            if szd:
                self._bond_w = self._mixed_bond_stencils(lat)
            self.Q = (float(self.N) if not szd
                      else float(sum(s.size for s in self.seq)))
        if last(params, "theta") is None and self.n:
            # `mol : X : n` counts MOLECULES: the amount is n*Q with the
            # FINAL Q -- the summed segment volumes of a sized molecule,
            # the realized Nn of a polydisperse one (theta = n*N above used
            # the declared segment count; the same for every unsized
            # monodisperse molecule)
            self.theta = self.n * self.Q
        # chain stiffness: only Markov : 1 (fully flexible chains) is
        # supported, at both lat and mol level
        markov = int(float(last(params, "Markov", getattr(lat, "markov", 1))))
        if markov != 1:
            raise NotImplementedError(
                f"mol {name}: Markov : {markov} semiflexibility is not "
                "supported; the compiled Namics binary also forces Markov 1")
        if last(params, "k_stiff") is not None:
            raise NotImplementedError(
                f"mol {name}: k_stiff (Markov : 2 semiflexibility) is not "
                "supported; the compiled Namics binary also forces Markov 1")
        # ring molecules change the propagator topology; refuse loudly rather
        # than silently treating the chain as linear
        if str(last(params, "ring", "false")).lower() in ("true", "1"):
            raise NotImplementedError(
                f"mol {name}: ring molecules (mol : {name} : ring : true) "
                "are not supported in PySFBox; use the C++ Namics")

        # ---- quenched grafting (PySFBox extension, 2 Sep 2026; theory:
        # the quenched-grafting theory note) ---------------------
        # `mol : X : grafting : quenched` fixes the amount at EACH graft
        # site with a per-site normalisation theta_s/GN(s) instead of one
        # shared theta/GN over the pinned range -- graft points cannot
        # migrate laterally (the annealed 2D poor-solvent "sliding" fix).
        # Default 'annealed' keeps every existing input bit-for-bit.
        graft = str(last(params, "grafting", "annealed")).strip().lower()
        if graft not in ("annealed", "quenched"):
            raise ValueError(
                f"mol {name}: grafting '{graft}' not recognized "
                "(use 'quenched' or 'annealed')")
        self.quenched = graft == "quenched"
        sites_txt = last(params, "graft_sites")
        if sites_txt is not None and not self.quenched:
            raise ValueError(
                f"mol {name}: graft_sites requires grafting : quenched "
                "(annealed pinning uses the mon's pinned_range; silently "
                "ignoring a declared site list would be wrong numbers)")
        if self.quenched:
            self._setup_quenched(sites_txt)

    def _index_tree(self):
        """Flatten the architecture tree rooted at self.tree into the
        pre-order arrays the propagators walk (parents before children),
        plus the up-sweep equivalence classes, subtree sizes and class
        multiplicities; also sets seq/blocks from the node list. Called at
        construction and again after a quenched re-rooting."""
        segments = self._segments
        nodes, kids = [], []
        stack = [self.tree]
        while stack:
            nd = stack.pop()
            nodes.append(nd)
            kids.append([])
            stack.extend(reversed(nd.children))
        # rebuild child index lists from object identity, in one pass
        pos_of = {id(nd): i for i, nd in enumerate(nodes)}
        for i, nd in enumerate(nodes):
            kids[i] = [pos_of[id(c)] for c in nd.children]
        self._tree_nodes = nodes
        self._tree_kids = kids
        # subtree equivalence classes for the up-sweep: two nodes with the
        # same (mon, child-class...) signature have identical up messages
        # for ANY field, so each class is computed once and shared (the
        # degeneracy memoisation Namics gets from raising <arm> to the
        # functionality -- here for arbitrary repeated subtrees, e.g. the
        # identical teeth of a comb). Children before parents, so child
        # classes exist when a parent's signature is formed.
        sig_class, self._up_class = {}, [0] * len(nodes)
        for i in range(len(nodes) - 1, -1, -1):
            sig = (nodes[i].mon,
                   tuple(self._up_class[c] for c in kids[i]))
            self._up_class[i] = sig_class.setdefault(sig, i)
        # subtree sizes (pre-order => each subtree is the contiguous
        # index range [i, i+size[i])) and class multiplicities, for the
        # down-sweep aggregation of repeated subtrees
        size = [1] * len(nodes)
        for i in range(len(nodes) - 1, -1, -1):
            for c in kids[i]:
                size[i] += size[c]
        self._subtree_size = size
        cnt = {}
        for r in self._up_class:
            cnt[r] = cnt.get(r, 0) + 1
        self._up_class_count = cnt
        self.seq = [segments[nd.mon] for nd in nodes]
        counts = {}
        for nd in nodes:
            counts[nd.mon] = counts.get(nd.mon, 0) + 1
        self.blocks = list(counts.items())

    def _reroot_tree(self, new_root):
        """Re-root the architecture tree at pre-order node `new_root`
        (quenched grafting on a branched molecule, theory section 9: the
        graft segment must be the root; a tree's partition function and
        densities do not depend on the choice of root). Parent pointers are
        flipped along the path from the old root; each node keeps its
        original children order, with the former parent appended last."""
        nodes, kids = self._tree_nodes, self._tree_kids
        parent = [-1] * len(nodes)
        for i, ks in enumerate(kids):
            for c in ks:
                parent[c] = i
        new = [TreeSeg(nd.mon) for nd in nodes]
        stack = [(new_root, -1)]
        while stack:
            i, came_from = stack.pop()
            nbrs = list(kids[i]) + ([parent[i]] if parent[i] >= 0 else [])
            for j in nbrs:
                if j != came_from:
                    new[i].children.append(new[j])
                    stack.append((j, i))
        self.tree = new[new_root]
        self._index_tree()

    def _setup_quenched(self, sites_txt):
        """Validate and prepare quenched grafting (theory doc sections 4-7):
        exactly one pinned segment, terminal (first or last -- last is
        handled by reversing the sequence); the graft-site mask defaults to
        the pinned mon's full range and must lie inside it; site indices,
        L-weights and the effective (possibly reversed) type runs are
        precomputed here."""
        lat, name = self.lat, self.name
        if self.freedom != "restricted":
            raise NotImplementedError(
                f"mol {name}: grafting : quenched needs freedom : "
                f"restricted (got '{self.freedom}'); a quenched brush "
                "declares its amount")
        if self.poly:
            raise NotImplementedError(
                f"mol {name}: grafting : quenched with a polydisperse chain "
                "(dispersity > 1 or a distribution) is not supported in "
                "this release; quenched grafting takes monodisperse "
                "molecules (several molecules of different lengths may "
                "share one pinned mon, each with its own graft_sites)")
        if self.tree is not None:
            # BRANCHED (25 Sep 2026, theory section 9): the graft node
            # becomes the ROOT of the architecture tree -- the per-site
            # GN(s) is then read off the root's up message and the weighted
            # seed enters as the root's down message. A single pinned node
            # anywhere in the tree is re-rooted here; the count/terminal
            # checks below then see it at position 0.
            pin_nodes = [i for i, s in enumerate(self.seq)
                         if s.freedom == "pinned"]
            if len(pin_nodes) == 1 and pin_nodes[0] != 0:
                self._reroot_tree(pin_nodes[0])
        pinned_pos = [i for i, s in enumerate(self.seq)
                      if s.freedom == "pinned"]
        Nseq = len(self.seq)
        if len(pinned_pos) != 1:
            raise NotImplementedError(
                f"mol {name}: grafting : quenched needs exactly ONE pinned "
                f"segment in the chain (found {len(pinned_pos)}); the "
                "per-site normalisation is derived for a single graft "
                "point")
        pos = pinned_pos[0]
        if pos not in (0, Nseq - 1):
            raise NotImplementedError(
                f"mol {name}: grafting : quenched needs the pinned segment "
                f"TERMINAL (first or last; it sits at position {pos + 1} "
                f"of {Nseq})")
        if self._bond_w is not None:
            raise NotImplementedError(
                f"mol {name}: grafting : quenched with mixed segment sizes "
                "is not supported yet (the per-bond stencil bank indexes "
                "the declared bond order; the reversed quenched sweep is "
                "not wired for it)")
        pin = self.seq[pos]
        self._graft_rev = (pos == Nseq - 1) and Nseq > 1
        # a graft site must be a FREE site: a pinned range drawn around a
        # frozen particle (the shell of a voxel rod/sphere, 18 Sep 2026)
        # overlaps the frozen core, whose sites carry zero weight -- they
        # are dropped from the default site set (the annealed path drops
        # them through gmask already), and an explicit graft_sites box
        # that names one raises
        frozen = np.zeros(lat.M)
        for s in self._segments.values():
            if s.freedom == "frozen":
                frozen = np.maximum(frozen, np.asarray(s.range_mask,
                                                       dtype=float).ravel())
        pinned_free = (np.asarray(pin.range_mask, dtype=float).ravel() > 0) \
            & ~(frozen > 0)
        if sites_txt is None:
            mask = pinned_free.astype(float)
        else:
            mask = _parse_graft_sites(lat, sites_txt, name)
            outside = (mask > 0) & ~pinned_free
            if np.any(outside):
                bad = int(np.where(outside)[0][0])
                raise ValueError(
                    f"mol {name}: graft_sites includes site(s) outside mon "
                    f"{pin.name}'s pinned_range or inside a frozen segment "
                    f"(first offending flat site index {bad}); a graft "
                    "point needs nonzero pinned weight -- widen the "
                    "pinned_range or move the site")
        idx = np.where(mask > 0)[0]
        if idx.size == 0:
            raise ValueError(
                f"mol {name}: quenched grafting has no graft sites (mon "
                f"{pin.name}'s range is empty here -- wall keywords like "
                "'lowerbound' have no interior sites)")
        self.graft_mask = mask > 0
        self._graft_idx = idx
        # effective (possibly reversed) type runs for the density step
        blocks_eff = (list(reversed(self.blocks)) if self._graft_rev
                      else self.blocks)
        self._q_runs = []
        p0 = 0
        for mon, cnt in blocks_eff:
            self._q_runs.append((mon, slice(p0, p0 + cnt)))
            p0 += cnt
        self._Gf_q = None
        self._Gb_q = None

    def _mixed_bond_stencils(self, lat):
        """Per-bond propagation stencils of a MIXED-SIZE linear chain.

        A bond between segments of linear sizes s_a, s_b (tangent spheres)
        has length (s_a + s_b)/2 in units of b, i.e. a span of
        m = (s_a + s_b)/2 * fjc refined layers. An isotropic bond of that
        length projects uniformly onto [-m, m] along z, so each step uses
        the uniform-projection stencil at its own span
        (Lattice1D.bond_weights). The planar refined-FJC weights are the
        m = fjc member of this family and the hexagonal (1/4, 1/2, 1/4)
        stencil is the m = 1 member, so every bond of the chain -- the
        classic b-b bonds included -- is consistent only on a planar
        hexagonal 1-gradient lattice. Every span must lie in [1, fjc]:
        below 1 the lattice cannot resolve the bond (refine), above fjc
        the stencil would read deeper than the fjc ghost layers.
        Returns one stencil per bond (bond s joins positions s and s+1)."""
        name = self.name
        if getattr(lat, "gradients", 1) > 1:
            raise NotImplementedError(
                f"mol {name}: mixed-size chains need gradients : 1 (the "
                "per-bond stencils exist on the 1-gradient planar lattice "
                "only)")
        if lat.geometry != "planar":
            raise NotImplementedError(
                f"mol {name}: mixed-size chains are planar-only (curved "
                "per-bond stencils need the shell-overlap generalisation)")
        if lat.lattice_type != "hexagonal":
            raise NotImplementedError(
                f"mol {name}: mixed-size chains need lattice_type : "
                "hexagonal (the uniform bond-projection family; its "
                "fjc = 1 member is the hexagonal stencil)")
        spans = [(self.seq[s].size ** (1 / 3)
                  + self.seq[s + 1].size ** (1 / 3)) / 2.0 * lat.fjc
                 for s in range(self.N - 1)]
        bad = [(s, m) for s, m in enumerate(spans)
               if not (1.0 - 1e-9 <= m <= lat.fjc + 1e-9)]
        if bad:
            s0, m0 = bad[0]
            need = int(np.ceil(1.0 / (m0 / lat.fjc))) if m0 < 1.0 else None
            raise NotImplementedError(
                f"mol {name}: bond {s0} has span {m0:.3f} grit layers, "
                f"outside [1, fjc={lat.fjc}]. "
                + (f"Refine the lattice (FJC_choices >= {2 * need + 1}) "
                   "to resolve this bond."
                   if need else
                   "Chain segments larger than 'b' need a deeper ghost "
                   "layer, which is not implemented."))
        cache = {}
        return [cache.setdefault(round(m, 12), lat.bond_weights(m))
                for m in spans]

    def _setup_poly(self):
        """Set up a polydisperse grafted brush: distribute the backbone (the
        block with the most segments); fixed prefix before it (the grafting
        block) and an optional single terminal segment after it."""
        if self.freedom not in ("restricted", "free"):
            raise NotImplementedError(
                f"mol {self.name}: polydispersity is supported for "
                "freedom:restricted (grafted/pinned, theta bookkeeping) and "
                "freedom:free (phibulk bookkeeping) chains -- not "
                f"'{self.freedom}'")
        di = int(np.argmax([n for _, n in self.blocks]))
        self.dist_mon, Nn_block = self.blocks[di]
        pre = [m for mon, n in self.blocks[:di] for m in [mon] * n]
        suf = [m for mon, n in self.blocks[di + 1:] for m in [mon] * n]
        if len(suf) > 1:
            raise NotImplementedError(
                f"mol {self.name}: polydisperse with a multi-segment tail "
                f"({suf}) is not supported yet; use a single terminal "
                "segment, or enumerate the lengths as separate mol blocks")
        total_dist = False
        if not pre:
            # polydisperse HOMOPOLYMER (e.g. (A)100 + distribution), free OR
            # floating restricted (theta-specified; 30 Jul 2026): no graft
            # block exists
            # or is needed -- the first backbone segment seeds the
            # propagation stem (P = 1) and the DECLARED distribution applies
            # to the WHOLE distributed block directly (block lengths <= P
            # mass clipped + renormalised; realized moments in the kal/.dist
            # as always). A block + single tail, (A)50(X)1, is the same: the
            # distribution is the A block's, shifted up by the tail S below
            # -- the declared block length stays the block's Mn, exactly
            # like the prefix-first spelling (X)1(A)50 (review 6 Oct 2026:
            # the total-length reading moved Mn by one segment).
            # A GRAFTED restricted brush still needs its pinned graft block
            # -- without one the chain simply floats, carrying the implied
            # per-length bulk sum theta_n/GN_n.
            if Nn_block < 2:
                raise NotImplementedError(
                    f"mol {self.name}: dispersity on a block of length "
                    f"{Nn_block} that starts the chain: a distributed block "
                    "needs at least 2 segments (one seeds the propagation "
                    "stem); declare the mean block length instead")
            pre = [self.dist_mon]
            total_dist = True
        self._pre_mons = pre
        self._term_mon = suf[0] if suf else self.dist_mon
        P, S = len(pre), (1 if suf else 0)
        # distribute the backbone block length m (mean = Nn_block, given PDI),
        # then chain length N = P + m + S.
        # SUPPORT WINDOW / CLIPPING (documented 21 Jul 2026): the SZ number
        # distribution is evaluated on m = 1 .. 6*Mn+60 only -- the one-pass
        # propagator cost SCALES WITH nmax, so the window is an
        # accuracy-vs-cost dial. For PDI <= ~1.5 (gamma shape k >= 2) the
        # clipped tail is ~e-12 of the mass (negligible); for PDI -> 2
        # (k -> 1, exponential-like) the tail beyond 6*Mn still holds ~0.25%
        # of the NUMBER but disproportionate WEIGHT (long chains dominate
        # Mw), so declared PDI 2.0 realizes ~1.95 (block Mn 50; the
        # shortfall grows with Mn towards its 6*Mn limit). The realized
        # moments are exposed as kal Mn/Mw/Mz/PDI and the .dist file; the
        # warning below fires, for every kind, when the shortfall against
        # the kind's own unclipped PDI exceeds 0.1%. Capturing a PDI-2 tail to
        # weight-mass 1e-8 would need a ~20*Mn window (~3x propagation
        # cost) -- that fidelity is opt-in per molecule, `tail_tolerance`
        # (below), rather than a wider default for everyone.
        trial = int(Nn_block * 6 + 60)
        nmin_b = (P + 1) if total_dist else 1
        tol = self.tail_tolerance
        if tol is not None:
            trial = _tail_window(self.dist_kind, Nn_block, self.dispersity,
                                 trial, nmin_b, tol, self.name)
        # total_dist (no prefix): the declared distribution is that of the
        # WHOLE block incl. its stem seed, clipped to lengths > P and
        # renormalised by the generator's nmin, then shifted up by the tail
        # S; otherwise it distributes the backbone after the prefix and is
        # shifted up by P+S below.
        fb = make_distribution(self.dist_kind, Nn_block, self.dispersity,
                               trial, nmin=nmin_b)
        mn_real, pdi_real = _dist_moments(fb)
        # the same generator WITHOUT the window (review 27 Oct 2026, #46):
        # the window warning compares against the untruncated PDI of the
        # kind itself, so flory/poisson (no declared dispersity) and the
        # total_dist renormalisation are covered, and a shift that is NOT
        # the window's (the n >= nmin cut of a broad normal, the integer
        # discretisation of a Schulz-Zimm near k = 1) gets its own note
        # instead of being blamed on the window
        mn_full, pdi_full, full_ok = _untruncated_moments(
            self.dist_kind, Nn_block, self.dispersity, trial, nmin_b)
        if pdi_full - pdi_real > 1e-3 * pdi_full:
            win = (f"tail_tolerance {tol:g}: {trial}" if tol is not None
                   else f"6*Mn+60 = {trial}")
            print(f"  warning: mol {self.name}: the length-distribution "
                  f"window ({win}) clips the tail of the "
                  f"{self.dist_kind} distribution: the REALIZED block PDI "
                  f"is {pdi_real:.4f} and Mn {mn_real:.4g}, where the "
                  "unclipped distribution has PDI "
                  f"{'' if full_ok else '>= '}{pdi_full:.4f} and Mn "
                  f"{mn_full:.4g} (see the kal Mn/Mw/PDI columns and the "
                  ".dist output for the distribution actually used). For "
                  f"the full tail set 'mol : {self.name} : tail_tolerance "
                  ": 1e-8' (the weight fraction allowed beyond the window; "
                  "the propagation cost grows with the window)")
        # MOMENT NOTE, every kind (audit 9 Dec 2026, MOD-1): the unclipped
        # generator on lengths >= nmin_b against the declared block Mn and
        # the declared PDI (dispersity kinds) or the kind's own documented
        # PDI on lengths >= 1 (flory 2 - 1/Mn, poisson 1 + (Mn-1)/Mn^2):
        # flory/poisson keep their Mn on a cut support (make_distribution
        # shifts them), but a mean-only distribution on lengths >= 2 is
        # narrower than the documented one
        if _DISTRIBUTIONS[self.dist_kind][1]:
            pdi_ref, ref_ok = self.dispersity, True
        else:
            _, pdi_ref, ref_ok = _untruncated_moments(
                self.dist_kind, Nn_block, self.dispersity, trial, 1)
        mn_off = abs(mn_full - Nn_block) > 1e-3 * Nn_block
        pdi_off = ref_ok and abs(pdi_full - pdi_ref) > 1e-3 * pdi_ref
        if full_ok and (mn_off or pdi_off):
            what = ("declared" if _DISTRIBUTIONS[self.dist_kind][1]
                    else f"{self.dist_kind} on lengths >= 1")
            print(f"  note: mol {self.name}: the {self.dist_kind} "
                  f"distribution on whole block lengths >= {nmin_b} has "
                  f"PDI {pdi_full:.4f} and Mn {mn_full:.4g} before any "
                  f"window clip, not the {what} PDI {pdi_ref:.4f} and the "
                  f"declared Mn {Nn_block:g}: the cut at the shortest "
                  "length and the integer lengths shift the moments (the "
                  "kal Mn/Mw/PDI columns and the .dist output report the "
                  "distribution actually used)")
        if total_dist:
            fN = np.zeros(len(fb) + S)      # block length + optional tail
            fN[S:] = fb
        else:
            fN = np.zeros(P + (len(fb) - 1) + S + 1)
            idx = np.where(fb > 0)[0]
            fN[idx + P + S] = fb[idx]
        # the support prune (lengths below 1e-7 x max f) would cut a fat
        # tail again at ~16 Mn for a PDI-2 Schulz-Zimm; under a
        # tail_tolerance the window alone decides the support
        sup = np.where(fN > (0.0 if tol is not None else 1e-7)
                       * fN.max())[0]
        nmax = int(sup.max()) + 2
        # renormalised after the support cut, so sum f = 1 and theta/Nn is
        # the chain count of the lengths actually propagated
        self.f = fN[:nmax + 1] / fN[:nmax + 1].sum()
        self.nmax = nmax
        self.Nn = float(np.dot(np.arange(len(self.f)), self.f))
        self.N = self.Nn                            # report number-average
        # FLOATING restricted implied bulk (phib, chain density), stashed by
        # _compute_phi_poly each iteration for _update_bulk (lag-free)
        self._poly_pb = 0.0
        self._poly_cb = 0.0

    def _compute_phi_poly(self, G1):
        if self.freedom == "free":
            per, _ = onepass_free(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon], G1[self._term_mon], self.f, self.phibulk,
                self._pre_mons, self.dist_mon, self._term_mon)
        else:
            per, _, lnGN_n = onepass_brush(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon], G1[self._term_mon], self.f, self.theta,
                self._pre_mons, self.dist_mon, self._term_mon)
            # FLOATING restricted (no pin): stash the per-length implied
            # bulk sum_n theta_n/GN_n and the bulk chain density
            # sum_n theta_n/(n GN_n) for _update_bulk -- evaluated from the
            # SAME stem as the density, so the bulk references are
            # lag-free.
            # Per-length exponents capped like the monodisperse implied-bulk
            # cap; field-killed lengths (lnGN NaN) masked like the
            # monodisperse isfinite(lnGN) guard.
            if not self.has_pinned and self.theta > 0:
                sup = np.where(self.f > 0)[0]
                sup = sup[np.isfinite(lnGN_n[sup])]
                n = sup.astype(float)
                ln_pb = (np.log(self.theta * self.f[sup] * n / self.Nn)
                         - lnGN_n[sup])
                pb_n = np.exp(np.minimum(ln_pb, 300.0))
                self._poly_pb = float(pb_n.sum())
                self._poly_cb = float((pb_n / n).sum())
            else:
                self._poly_pb = self._poly_cb = 0.0
        self.phi_per_seg = per
        self.phi = sum(per.values(), np.zeros(self.lat.M))
        self.GN, self.lnGN = 1.0, 0.0   # free poly: mixture convention
        if self.freedom != "free" and self.theta > 0:
            # RESTRICTED poly (grafted or floating): the exact effective
            # partition function for the thermodynamics (4 Oct 2026). Each
            # length is its own restricted species, so the translational
            # term of F is sum_n n_n ln(theta_n/GN_n) and the molecule's mu
            # is the number average of the per-length mu_n; both are what
            # free_energy/chemical_potential produce from ONE
            #   lnGN_eff = ln theta - sum_n f_n ln(theta_n / GN_n)
            # (f_n number fractions, theta_n = theta f_n n / Nn). The earlier
            # placeholder lnGN = 0 broke dF/dn = mu and F = Omega + sum n mu
            # by an O(1) constant per chain (measured 4.6 kT on a grafted
            # Schulz-Zimm brush), and shifted the free energy of every
            # OTHER molecule's exchange in the same system.
            sup = np.where(self.f > 0)[0]
            sup = sup[np.isfinite(lnGN_n[sup])]
            if sup.size:
                fs = self.f[sup] / self.f[sup].sum()
                n = sup.astype(float)
                ln_theta_n = np.log(self.theta * fs * n / np.dot(fs, n))
                self.lnGN = float(np.log(self.theta)
                                  - np.dot(fs, ln_theta_n - lnGN_n[sup]))
                self.GN = float(np.exp(min(self.lnGN, 700.0)))
        self._G1_poly = G1              # kept for phi_of_length (resolve)
        return self.phi

    def dual_distributions(self):
        """SYSTEM vs BULK length distributions of a polydisperse molecule
        (PySFBox extension, 30 Jul 2026). A polydisperse molecule has TWO
        distinct distributions: what is IN THE SYSTEM (theta_n = integral
        of the length-n density) and what is IN THE BULK/reservoir
        (phib_n at the far field). The input declares ONE of them --
        freedom:restricted declares the SYSTEM side (theta_n = theta*w(n)
        fixed), freedom:free declares the BULK side (phib_n =
        phibulk*w(n)) -- and fractionation makes the other differ (an
        adsorbing system enriches in long chains; the bulk of a
        restricted solution enriches in short ones). The OTHER side
        follows from the per-length partition functions GN_n that the
        forward stem already produces:

            free:        theta_n = c * f(n) * GN_n     (c = phibulk/Nn)
            restricted:  phib_n  = theta_n / GN_n      (theta_n = theta*w(n))

        Output-time only (one forward stem in the stashed converged field
        `_G1_poly`; no residual-path involvement). Returns a dict with the
        support `n`, the declared number fractions `f`, and both realized
        sides as number fractions (f_sys, f_bulk) and weight fractions
        (w_sys, w_bulk), plus `theta_n` and `phib_n`. Log-domain
        throughout (lnGN_n can be huge/tiny in strong fields).

        PINNED/GRAFTED restricted molecules (kal phibulk 0, no far field):
        every chain carries exactly one anchoring segment, whose weight in
        the pinned layer is a length-independent factor of GN_n, so f_bulk
        / w_bulk are the length distribution of the reservoir in exchange
        equilibrium with the brush through a length-independent anchoring
        (grafting-to fractionation) -- the limit of a floating molecule
        adsorbed by its end as its real phibulk vanishes (review 27 Oct
        2026, #72). The ABSOLUTE
        phib_n then carries an arbitrary length-independent factor; only
        the normalised distribution is defined."""
        if not self.poly:
            raise ValueError(f"mol {self.name}: dual_distributions needs a "
                             "polydisperse molecule")
        cached = getattr(self, "_dual_cache", None)
        if cached is not None and cached[0] is self._G1_poly:
            return cached[1]
        G1 = self._G1_poly
        lat = self.lat
        f = self.f
        nmax = len(f) - 1
        P = len(self._pre_mons)
        GF_pre = [G1[m] for m in self._pre_mons]
        GB = G1[self.dist_mon]
        Gterm = G1[self._term_mon]
        # forward stem (as in the passes) + per-length lnGN at the support;
        # default ghost fills, lattice-agnostic (see onepass_brush)
        GF_prev = GF_pre[0]
        lnprod = 0.0                      # sum_{k<=s-1} ln m_k
        lnGN = np.full(nmax + 1, np.nan)
        if lat.fjc == 1 and not (Gterm is GB):
            wvec = lat.L * lat.site_average(lat.set_bounds(Gterm))
        else:
            wvec = None
        for s in range(2, nmax + 1):
            g = lat.propagate(GF_prev, GF_pre[s - 1] if s <= P else GB)
            mm = g.max(); mm = mm if (mm > 0 and np.isfinite(mm)) else 1.0
            if f[s] > 0:
                if Gterm is GB:
                    v = mm * lat.weighted_sum(g / mm)
                elif wvec is not None:
                    v = float(np.dot(wvec, GF_prev))
                else:
                    v = lat.weighted_sum(lat.propagate(GF_prev, Gterm))
                lnGN[s] = math.log(max(v, 1e-300)) + lnprod
            GF_prev = g / mm
            lnprod += math.log(mm)
        sup = np.where(f > 0)[0]
        sup = sup[np.isfinite(lnGN[sup])]
        n = sup.astype(float)
        lnf = np.log(f[sup])
        Nn = self.Nn
        out = {"n": sup, "f": f[sup] / f[sup].sum(), "lnGN_n": lnGN[sup]}
        if self.freedom == "free":
            # theta_n = c f(n) * n * GN_n: each of the n position terms of
            # phi_n integrates to the SAME chain partition function GN_n
            # (the missing factor n was caught by the theta_n == integral
            # phi_of_length identity at first run: rel dev exactly 1-1/n)
            c = self.phibulk / Nn
            ln_th = (math.log(max(c, 1e-300)) + lnf + np.log(n)
                     + lnGN[sup])
            th = np.exp(ln_th - ln_th.max())          # relative theta_n
            theta_n = th * math.exp(min(ln_th.max(), 700.0))
            phib_n = self.phibulk * f[sup] * n / Nn   # declared side
        else:
            # theta_n = sigma * f(n) * n, sigma = theta/Nn -- exactly the
            # one-pass normalization
            theta_n = self.theta * (f[sup] * n) / Nn
            with np.errstate(divide="ignore"):    # theta 0: absent, -inf
                ln_pb = np.log(theta_n) - lnGN[sup]
            mx = ln_pb.max()
            phib_n = np.exp(np.clip(ln_pb, mx - 1400.0, 700.0))
        with np.errstate(invalid="ignore"):       # absent molecule: NaN
            w_sys = theta_n / theta_n.sum()
            ns = w_sys / n
            f_sys = ns / ns.sum()
        wb = phib_n / phib_n.sum() if phib_n.sum() > 0 else phib_n
        nb = wb / n
        f_bulk = nb / nb.sum() if nb.sum() > 0 else nb
        out.update(theta_n=theta_n, phib_n=phib_n,
                   f_sys=f_sys, w_sys=w_sys, f_bulk=f_bulk, w_bulk=wb)
        self._dual_cache = (self._G1_poly, out)
        return out

    def phi_of_length(self, n):
        """Per-length density phi_n(z) of the length-n member of a
        polydisperse brush, in the field of the LAST compute_phi call --
        the resolve-lengths post-processing (pro : mol : X : phi-<n>,
        n = TOTAL chain length incl. prefix/terminal, as in the .dist file).
        Reuses onepass_brush with a delta distribution at n and
        theta_n = sigma*f[n]*n, so normalisation (sigma*f[n] chains/area)
        and propagation conventions are inherited from the validated
        one-pass machinery; by superposition the phi_n over the full
        support sum back to self.phi. Cost: one length-n chain propagation
        per call -- cheap for a handful of requested lengths."""
        if not self.poly:
            raise ValueError(
                f"mol {self.name}: phi-<n> per-length profiles need "
                "'dispersity' > 1 (the chain length is not distributed)")
        if not 0 <= n < len(self.f) or self.f[n] <= 0:
            print(f"  warning: mol {self.name}: phi-{n} requested but the "
                  f"realized length distribution has no chains of total "
                  f"length {n} (see the .dist output); writing zeros")
            return np.zeros(self.lat.M)
        G1 = self._G1_poly
        fd = np.zeros(n + 1)
        fd[n] = 1.0
        if self.freedom == "free":
            # free normalization: the n-component's bulk fraction is
            # phibulk*w(n) = phibulk*f[n]*n/Nn (mind the /Nn -- the free
            # sibling of the restricted theta_n/(n*G_N) trap)
            pb_n = self.phibulk * self.f[n] * n / self.Nn
            per, _ = onepass_free(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon], G1[self._term_mon], fd, pb_n,
                self._pre_mons, self.dist_mon, self._term_mon)
        else:
            theta_n = (self.theta / self.Nn) * self.f[n] * n
            per, _, _ = onepass_brush(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon],
                G1[self._term_mon], fd, theta_n,
                self._pre_mons, self.dist_mon, self._term_mon)
        return sum(per.values(), np.zeros(self.lat.M))

    def chain_density(self):
        """Chain number density profile sum_n phi_n(z)/n (chains per site),
        the profile side of the translational term of the grand-potential
        density. Monodisperse: phi/Q. Polydisperse: every length is its own
        species, so the sum runs per length -- phi/Nn is wrong wherever the
        local length distribution differs from the sample's (two-phase
        boxes fractionate; brushes stratify by length). Same one-pass with
        the number fractions reweighted f_n -> f_n/n: the pass sets its
        chain normalisation from the reweighted Nn' = sum_n n (f_n/n), so
        the result is rescaled by Nn'/Nn. Cached per field (like
        dual_distributions); post-processing only, never on the residual
        path (found by a collaborator, 6 Oct 2026)."""
        if not getattr(self, "poly", False):
            return self.phi / self.Q
        cached = getattr(self, "_nu_cache", None)
        if cached is not None and cached[0] is self._G1_poly:
            return cached[1]
        G1 = self._G1_poly
        n = np.arange(len(self.f), dtype=float)
        fw = np.zeros_like(self.f)
        fw[1:] = self.f[1:] / n[1:]
        scale = float(np.dot(n, fw)) / self.Nn     # = Nn' / Nn
        if self.freedom == "free":
            per, _ = onepass_free(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon], G1[self._term_mon], fw, self.phibulk,
                self._pre_mons, self.dist_mon, self._term_mon)
        else:
            per, _, _ = onepass_brush(
                self.lat, [G1[m] for m in self._pre_mons],
                G1[self.dist_mon], G1[self._term_mon], fw, self.theta,
                self._pre_mons, self.dist_mon, self._term_mon)
        nu = scale * sum(per.values(), np.zeros(self.lat.M))
        self._nu_cache = (G1, nu)
        return nu

    def bulk_chain_density(self):
        """Bulk chain number density sum_n phib_n/n, the reference of
        chain_density. Equals phibulk/Q except for a FLOATING restricted
        polydisperse molecule, whose implied bulk is fractionated (short
        chains enrich in the reservoir): there it is the per-length sum
        _poly_cb that the bulk segment split already uses."""
        if (getattr(self, "poly", False) and self.freedom == "restricted"
                and self.phibulk > 0):
            return self._poly_cb
        return self.phibulk / self.Q

    def poly_composition(self):
        """REALIZED composition of a polydisperse molecule (review 6 Oct
        2026). A chain
        of length n holds c_j(n) = a_j + b_j n segments of type j: the
        prefix and the optional terminal one each, the distributed block
        n - P - S. Returns (frac, cov):
          frac[j]     = <c_j>/Nn, the number-averaged fraction;
          cov[(j,k)]  = <c_j c_k / n>/Nn - frac[j] frac[k], what the
                        per-length intramolecular chi reference adds over
                        frac[j] frac[k] (0 for a homopolymer's own pair).
        <.> is the number average over f. The declared block counts are
        NOT the composition: the realized Nn moves with clipping and cuts
        (e.g. SZ PDI 2), and mu/F built on them broke Legendre by up to
        0.66 kT per chain."""
        S = 0 if self._term_mon == self.dist_mon else 1
        a = {}
        for mon in self._pre_mons + ([self._term_mon] if S else []):
            a[mon] = a.get(mon, 0.0) + 1.0
        a[self.dist_mon] = a.get(self.dist_mon, 0.0) \
            - (len(self._pre_mons) + S)
        b = {mon: (1.0 if mon == self.dist_mon else 0.0) for mon in a}
        n = np.arange(len(self.f), dtype=float)
        sup = self.f > 0
        inv_n = float(np.dot(self.f[sup], 1.0 / n[sup]))      # <1/n>
        Nn = self.Nn
        frac = {j: (a[j] + b[j] * Nn) / self.N for j in a}
        cov = {}
        for j in a:
            for k in a:
                pair = (a[j] * a[k] * inv_n + a[j] * b[k] + b[j] * a[k]
                        + b[j] * b[k] * Nn)                   # <c_j c_k/n>
                cov[(j, k)] = pair / self.N - frac[j] * frac[k]
        return frac, cov

    def _propagate_chain(self, Gseq, out, forward, seed=None, seed_log=0.0):
        """One propagation sweep (forward or backward) with LAZY log-domain
        renormalisation: the row maximum is checked every step (this is also
        the propagator-death check), but the row is only rescaled -- and its
        log booked -- when the magnitude drifts outside [1/BIG, BIG]. That
        keeps the invariant-4 guarantee (nothing can overflow: stored rows
        stay within the budget by construction) at a fraction of the
        every-step divide+log cost. Returns L, the per-row applied log
        prefactor: true row s = exp(L[s]) * stored row s.

        `seed`/`seed_log` (quenched grafting, theory note section 4; the
        note is part of the development tree) override the default
        end-segment seed Gseq[first] with an arbitrary stored row whose true value is exp(seed_log)*seed; the
        defaults (None, 0.0) keep the classic path bit-for-bit (0.0 + x is
        exact)."""
        lat, N = self.lat, self.N
        L = np.zeros(N)
        order = range(1, N) if forward else range(N - 2, -1, -1)
        first, step = (0, -1) if forward else (N - 1, +1)
        # the seed row gets the same budget check as every other row, so the
        # [1/BIG, BIG] bound below holds for ALL stored rows by construction
        # (bit-identical whenever max(G1) <= BIG, i.e. any remotely sane state)
        g = Gseq[first] if seed is None else seed
        m = g.max()
        ln_applied = seed_log
        if m > 0 and np.isfinite(m) and (m > BIG or m < 1.0 / BIG):
            ln_applied += np.log(m)
            g = g / m
        out[first] = g
        L[first] = ln_applied
        bw = self._bond_w
        for s in order:
            # the new row is written straight into out[s] (no temporary)
            if bw is None:                # one lattice stencil for all bonds
                g = lat.propagate(out[s + step], Gseq[s], out=out[s])
            else:
                # mixed-size chain: the step into position s crosses bond
                # min(s, s + step); the stencils are symmetric, so the
                # forward and backward sweeps use the same weights
                g = lat.propagate(out[s + step], Gseq[s],
                                  bond_w=bw[min(s, s + step)], out=out[s])
            m = g.max()
            if not 0.0 < m < np.inf:      # also NaN: propagator death
                raise FloatingPointError(_propagator_death(self.name, s, m))
            if m > BIG or m < 1.0 / BIG:
                g /= m                    # rescales the stored row
                ln_applied += np.log(m)
            L[s] = ln_applied
        return L

    def compute_phi(self, G1):
        """Forward + backward propagators -> phi. G1: dict segment name ->
        single-segment weight (Boltzmann factor with site masks applied).

        Log-domain bookkeeping (invariant 4): stored propagator rows are kept
        within [1/BIG, BIG] by lazy renormalisation (_propagate_chain), with
        the applied log prefactors in Lf/Lb, so strongly adsorbing or long
        chains cannot overflow -- not even transiently. The composition law
        restores the prefactors per segment as a SCALAR,
        phi(z) = sum_s exp(lnC + Lf[s] + Lb[s]) * Gf~[s] Gb~[s] / G1,
        evaluated with one weighted matrix product per same-type run of the
        chain. A palindromic sequence skips the backward sweep entirely
        (Gb[s] = Gf[N-1-s] bit-for-bit)."""
        if self.poly:
            return self._compute_phi_poly(G1)
        if self.tree is not None:
            return self._compute_phi_tree(G1)
        if self.quenched:
            return self._compute_phi_quenched(G1)
        lat, N = self.lat, self.N
        Gseq = [G1[s.name] for s in self.seq]
        if self._Gf is None or self._Gf.shape != (N, lat.M):
            self._Gf = np.empty((N, lat.M))
            self._Gb = None if self._palindrome else np.empty((N, lat.M))
        Gf = self._Gf
        Lf = self._propagate_chain(Gseq, Gf, forward=True)
        if self._palindrome:
            Gb, Lb = Gf[::-1], Lf[::-1]        # exact mirror, zero cost
        else:
            Gb = self._Gb
            Lb = self._propagate_chain(Gseq, Gb, forward=False)

        ws = lat.weighted_sum(Gf[N - 1])           # GN = ws * exp(Lf[N-1])
        self.lnGN = np.log(ws) + Lf[N - 1] if ws > 0 else -np.inf
        self.GN = np.exp(min(self.lnGN, 700.0))
        if self.freedom in ("free", "solvent", "neutralizer"):
            # neutralizer: like free, but its phibulk is set each iteration
            # by System._update_bulk to keep the bulk electroneutral.
            # Molecules are COUNTED by volume Q (== N unless sized): C is
            # the per-position NUMBER density constant; phi accumulates
            # x v per segment type below.
            lnC = (np.log(self.phibulk / self.Q) if self.phibulk > 0
                   else -np.inf)
        elif self.freedom == "restricted":
            if not np.isfinite(self.lnGN):
                raise FloatingPointError(f"mol {self.name}: GN <= 0")
            # theta 0 (an absent restricted molecule): lnC = -inf without
            # a log(0) RuntimeWarning; handled as zero density below
            lnC = (np.log(self.theta / self.Q) - self.lnGN
                   if self.theta > 0 else -np.inf)
            # phibulk (the implied bulk density theta/GN, or 0 when grafted)
            # is owned and updated per iteration by System.compute_phis
        else:
            raise NotImplementedError(
                f"mol {self.name}: freedom '{self.freedom}' not supported")
        if not np.isfinite(lnC):
            # phibulk = 0 (or theta = 0): exactly zero density, not the
            # subnormal exp(-745) the clipped prefactor would produce
            self.phi_per_seg = {mon: np.zeros(lat.M)
                                for mon, _ in self._type_runs}
            self.phi = np.zeros(lat.M)
            return self.phi

        # ---- composition law, one weighted matrix product per run ----------
        # (overflow safety and the rows beyond the global cap: see
        # _composition_law -- a converged state CAN need a scalar weight far
        # above that cap, so those rows run at their exact per-row bound)
        per_seg = _composition_law(
            self._type_runs, lnC + Lf + Lb, Gf, Gb, N,
            _u_clip_of(G1, [mon for mon, _ in self._type_runs]))
        with np.errstate(divide="ignore", invalid="ignore"):
            v_of = {s.name: s.size for s in self.seq}
            for mon in per_seg:
                g1 = G1[mon]
                # number density -> volume fraction: x the segment volume
                # v (x 1.0, exact, for an unsized segment)
                per_seg[mon] = v_of[mon] * np.where(
                    g1 > 0, per_seg[mon] / g1, 0.0)
        self.phi = sum(per_seg.values())
        self.phi_per_seg = per_seg
        return self.phi

    def _compute_phi_quenched(self, G1):
        """Quenched-grafting density (the quenched-grafting theory note,
        sections 3-5): ONE real backward sweep (free-end seed) gives the
        per-site single-chain partition functions GN(s) = L(s)*Gb(s,1) at
        every graft site simultaneously (the duality identity read at the
        pinned end); ONE forward sweep from the weighted seed
        sum_s (theta_s/Q)/GN(s) * delta_{z,s} * G1 then yields
        phi = sum_t Gf*Gb/G1 with NO global normalisation --
        theta_s = theta * L(s)/sum L is fixed per site (uniform areal
        grafting), so graft points cannot migrate by construction. The
        weighted seed BREAKS the palindrome symmetry, so the backward
        sweep is always real (no Gb = Gf[::-1] shortcut). A pinned LAST
        segment runs on the reversed sequence (a linear chain's density
        is invariant under relabelling s -> N+1-s). Site weights live in
        log domain end to end (Invariant 4)."""
        lat, N = self.lat, self.N
        seq = self.seq[::-1] if self._graft_rev else self.seq
        Gseq = [G1[s.name] for s in seq]
        idx = self._graft_idx
        if self.theta <= 0:
            self.phi_per_seg = {mon: np.zeros(lat.M)
                                for mon, _ in self._type_runs}
            self.phi = np.zeros(lat.M)
            self.GN, self.lnGN = 1.0, 0.0
            return self.phi
        if self._Gf_q is None or self._Gf_q.shape != (N, lat.M):
            self._Gf_q = np.empty((N, lat.M))
            self._Gb_q = np.empty((N, lat.M))
        Gb = self._Gb_q
        Lb = self._propagate_chain(Gseq, Gb, forward=False)
        # per-site partition functions GN(s) = L(s)*Gb(s,1) (theory eq 3.3);
        # Gb(.,1) already contains the pinned segment's G1, so a graft site
        # killed by the field or a mask shows up as GN(s) = 0 -- a fixed
        # amount at a dead site has no finite free energy: die like a
        # propagator (the solver cascade handles FloatingPointError)
        g0 = Gb[0][idx]
        alive = (g0 > 0) & np.isfinite(g0)
        if not np.all(alive):
            bad = int(idx[np.where(~alive)[0][0]])
            raise FloatingPointError(
                f"mol {self.name}: quenched graft site (flat index {bad}) "
                "has zero single-chain partition function")
        lnGN_s = np.log(lat.L[idx] * g0) + Lb[0]
        w_s = lat.L[idx] / lat.L[idx].sum()   # theta_s = theta*w_s (eq 4.1)
        # seed weights c_s = (theta_s/Q)/GN(s), log domain, common reference
        ln_c = np.log(self.theta * w_s / self.Q) - lnGN_s
        ref = float(ln_c.max())
        seed = np.zeros(lat.M)
        seed[idx] = np.exp(ln_c - ref)
        seed = seed * Gseq[0]
        Gf = self._Gf_q
        Lf = self._propagate_chain(Gseq, Gf, forward=True,
                                   seed=seed, seed_log=ref)
        # effective per-chain partition function (theory eq 5.2): feeds the
        # UNCHANGED free_energy()/chemical_potential() expressions (the
        # whole quenched ideal-term correction is ln GN -> ln GN_eff, and
        # the Legendre identity closes); reduces to the annealed GN for a
        # single graft site (w = 1)
        self.lnGN = float(np.dot(w_s, lnGN_s - np.log(w_s)))
        self.GN = np.exp(min(self.lnGN, 700.0))
        # density: NO global C (the seed carries the normalisation); the
        # same composition law (and overflow handling) as the annealed chain
        per_seg = _composition_law(
            self._q_runs, Lf + Lb, Gf, Gb, N,
            _u_clip_of(G1, [mon for mon, _ in self._q_runs]))
        with np.errstate(divide="ignore", invalid="ignore"):
            q_of = {s.name: s.size for s in self.seq}
            for mon in per_seg:
                g1 = G1[mon]
                per_seg[mon] = q_of[mon] * np.where(
                    g1 > 0, per_seg[mon] / g1, 0.0)
        self.phi = sum(per_seg.values())
        self.phi_per_seg = per_seg
        return self.phi

    def _compute_phi_tree(self, G1):
        """Branched molecules: message passing on the architecture tree.
        Two sweeps over the pre-order node list: up (children before
        parents) builds
            up[i] = G1(i) * prod_c <up[c]>,
        down (parents before children) builds the parent-side message
            down[c] = G1(i) * <down[i]> * prod_{c' != c} <up[c']>
        with leave-one-out products (NO division by G1 or by child messages
        -- masked-zero weights stay exact). Then
            phi(i) = C * up[i] * <down[i]>,   GN = sum_z L * up[root].
        Every stored message is lazily renormalised into [1/BIG, BIG] with
        its log booked (invariant 4), exactly like the linear propagators."""
        lat, N = self.lat, self.N
        nodes, kids = self._tree_nodes, self._tree_kids
        n = len(nodes)
        if getattr(lat, "gradients", 1) > 1:
            # LatticeND (8 Sep 2026): the tree sweeps are pure stencil
            # algebra, and LatticeND.set_bounds already zeroes every
            # surface face (what propagate does) -- same message passing,
            # N-D finite-volume average
            def avg(x):
                return lat.site_average(lat.set_bounds(x))
        else:
            lv = 0.0 if lat.lowerbound == "surface" else None

            def avg(x):
                return lat.site_average(lat.set_bounds(x, lower_value=lv))

        def renorm(x, lg):
            m = x.max()
            if not np.isfinite(m):
                raise FloatingPointError(
                    f"mol {self.name}: propagator overflow (tree)")
            if m > BIG or (0.0 < m < 1.0 / BIG):
                return x / m, lg + np.log(m)
            return x, lg

        up = [None] * n
        aup = [None] * n            # <up[i]>, cached for the down pass
        up_log = np.zeros(n)
        klass = self._up_class
        for i in range(n - 1, -1, -1):          # children before parents
            rep = klass[i]
            if rep != i:                        # identical subtree already
                up[i], up_log[i] = up[rep], up_log[rep]     # computed: share
                aup[i] = aup[rep]               # (bit-identical, read-only)
                continue
            x, lg = G1[nodes[i].mon], 0.0
            for c in kids[i]:                   # progressive renorm: a
                x, lg = renorm(x * aup[c], lg + up_log[c])  # many-arm node
            up[i], up_log[i] = x, lg            # cannot overflow doubles
            aup[i] = avg(x)

        ws = lat.weighted_sum(up[0])            # GN = ws * exp(up_log[0])
        self.lnGN = np.log(ws) + up_log[0] if ws > 0 else -np.inf
        self.GN = np.exp(min(self.lnGN, 700.0))
        quenched = getattr(self, "quenched", False)
        root_msg, root_log = None, 0.0
        if quenched:
            # QUENCHED grafting on a tree (the quenched-grafting theory note,
            # section 9): the root IS the graft segment (_setup_quenched
            # re-rooted the tree if needed), so GN(s) = L(s)*up[root](s) is
            # the per-site single-chain partition function (eq 9.1), and
            # the root's DOWN message carries the log-domain site weights
            # (theta_s/N)/GN(s) (eq 9.2) with NO global normalisation --
            # every message below the root is linear in it, exactly as the
            # linear chain's weighted forward seed. Q == N (sized branched
            # segments are gated).
            if self.theta <= 0:
                self.phi_per_seg = {mon: np.zeros(lat.M)
                                    for mon, _ in self.blocks}
                self.phi = np.zeros(lat.M)
                self.GN, self.lnGN = 1.0, 0.0
                return self.phi
            idx = self._graft_idx
            g0 = up[0][idx]
            alive = (g0 > 0) & np.isfinite(g0)
            if not np.all(alive):
                bad = int(idx[np.where(~alive)[0][0]])
                raise FloatingPointError(
                    f"mol {self.name}: quenched graft site (flat index "
                    f"{bad}) has zero single-chain partition function")
            lnGN_s = np.log(lat.L[idx] * g0) + up_log[0]
            w_s = lat.L[idx] / lat.L[idx].sum()      # theta_s = theta*w_s
            ln_c = np.log(self.theta * w_s / N) - lnGN_s
            root_log = float(ln_c.max())
            root_msg = np.zeros(lat.M)
            root_msg[idx] = np.exp(ln_c - root_log)
            # effective per-chain partition function (eq 5.2), feeding the
            # unchanged free_energy()/chemical_potential() expressions
            self.lnGN = float(np.dot(w_s, lnGN_s - np.log(w_s)))
            self.GN = np.exp(min(self.lnGN, 700.0))
            lnC = 0.0
        elif self.freedom in ("free", "solvent", "neutralizer"):
            lnC = np.log(self.phibulk / N) if self.phibulk > 0 else -np.inf
        elif self.freedom == "restricted":
            if not np.isfinite(self.lnGN):
                raise FloatingPointError(f"mol {self.name}: GN <= 0")
            lnC = (np.log(self.theta / N) - self.lnGN if self.theta > 0
                   else -np.inf)
        else:
            raise NotImplementedError(
                f"mol {self.name}: freedom '{self.freedom}' not supported")
        if not np.isfinite(lnC):
            self.phi_per_seg = {mon: np.zeros(lat.M) for mon, _ in self.blocks}
            self.phi = np.zeros(lat.M)
            return self.phi

        # down sweep + density accumulation (the linear composition law's
        # overflow handling, _composition_law, per node: up*<down> <= BIG^2
        # and no 1/G1 factor here; a node beyond the global cap runs at its
        # exact bound, _beyond_rows). Repeated identical subtrees (comb
        # teeth, star/dendrimer arms) are AGGREGATED: the internal down
        # operators are linear in the incoming
        # message and shared across instances, so the instances' weighted
        # messages are summed and each distinct subtree is walked ONCE (same
        # fixed point; summation order differs from the naive walk at the
        # 1e-16 level). Trees without repeats take the exact original path.
        cap, slack = _composition_caps(N, 0.0)
        adn = [None] * n                        # <down[i]>; ones at the root
        adn[0] = np.ones(lat.M) if root_msg is None else root_msg   # (9.2)
        down_log = np.zeros(n)
        down_log[0] = root_log
        per_seg = {mon: 0.0 for mon, _ in self.blocks}
        size, ccount = self._subtree_size, self._up_class_count
        skip = np.zeros(n, dtype=bool)
        agg = {}                # class rep -> [sum of e^(lg-ref)*<down>, ref]

        def add_agg(c, d_avg, dlg):
            a = agg.get(klass[c])
            if a is None:
                agg[klass[c]] = [d_avg, dlg]
            elif dlg > a[1]:                    # running max as the log ref
                a[0] = a[0] * np.exp(a[1] - dlg) + d_avg
                a[1] = dlg
            else:
                a[0] = a[0] + d_avg * np.exp(dlg - a[1])

        def visit(i):
            e = lnC + up_log[i] + down_log[i]
            if e > cap:                         # beyond the global cap
                rho = _beyond_rows(np.array([e]), up[i][None],
                                   adn[i][None], slack)[0]
            else:
                W = np.exp(min(e, cap))
                rho = W * (up[i] * adn[i])
            per_seg[nodes[i].mon] = per_seg[nodes[i].mon] + rho
            ks = kids[i]
            if not ks:
                return
            # leave-one-out products of <up[c]> via prefix/suffix arrays,
            # renormalised progressively (logs carried alongside)
            k = len(ks)
            pre, prelog = [None] * (k + 1), [0.0] * (k + 1)
            pre[0], prelog[0] = renorm(G1[nodes[i].mon] * adn[i],
                                       down_log[i])
            for j in range(k):
                pre[j + 1], prelog[j + 1] = renorm(
                    pre[j] * aup[ks[j]], prelog[j] + up_log[ks[j]])
            suf, suflog = np.ones(lat.M), 0.0
            for j in range(k - 1, -1, -1):
                c = ks[j]
                d, dlg = renorm(pre[j] * suf, prelog[j] + suflog)
                if ccount[klass[c]] > 1:        # repeated subtree: defer to
                    add_agg(c, avg(d), dlg)     # the aggregated single walk
                    skip[c:c + size[c]] = True
                else:
                    adn[c] = avg(d)
                    down_log[c] = dlg
                suf, suflog = renorm(suf * aup[c], suflog + up_log[c])

        for i in range(n):                      # parents before children
            if not skip[i]:
                visit(i)
        # deferred repeated subtrees, largest first: nested repeats inside a
        # class walk keep accumulating and are processed afterwards (strict
        # containment => strictly smaller, so every class is complete when
        # its walk runs)
        while agg:
            rep = max(agg, key=lambda r: size[r])
            adn[rep], down_log[rep] = agg.pop(rep)
            skip[rep:rep + size[rep]] = False
            for i in range(rep, rep + size[rep]):
                if not skip[i]:
                    visit(i)
        self.phi_per_seg = {mon: (v if isinstance(v, np.ndarray)
                                  else np.zeros(lat.M))
                            for mon, v in per_seg.items()}
        self.phi = sum(self.phi_per_seg.values())
        return self.phi

    def charge_per_seg(self):
        """Average charge per segment (Namics Molecule::Charge): the
        molecule's total valence divided by its molecular volume Q (the
        chain length N unless a segment is sized), i.e. the charge per b^3
        -- every consumer multiplies it by a VOLUME fraction. Segments with
        internal states contribute their bulk-average valence
        sum_s alphabulk_s * v_s (Namics molecule.cpp:1898-1911).
        POLYDISPERSE molecules use the realized expected composition
        (prefix + mean backbone + optional terminal, over the realized Nn):
        the declared sequence does not hold Nn segments."""
        if self.poly:
            segs = {s.name: s for s in self.seq}
            P = len(self._pre_mons)
            S = 0 if self._term_mon == self.dist_mon else 1
            v = sum(segs[nm].mean_valence() for nm in self._pre_mons)
            v += (self.N - P - S) * segs[self.dist_mon].mean_valence()
            if S:
                v += segs[self._term_mon].mean_valence()
            return v / self.Q
        return sum(s.mean_valence() for s in self.seq) / self.Q

    # observables (Namics names)
    def get_theta(self):
        return self.lat.weighted_sum(self.phi)

    def get_theta_exc(self):
        # phibulk is subtracted in the lattice's OWN measure (sum L), so a
        # uniform bulk has exactly zero excess; on curved fjc>1 lattices
        # L_sum != volume (smeared refined shells) and Namics' geometric-
        # volume subtraction pollutes the excess by phibulk*(L_sum-volume)
        # — intentional deviation, reported upstream.
        return self.get_theta() - self.lat.L_sum * self.phibulk
