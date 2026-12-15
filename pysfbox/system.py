"""The SCF system: assembles lattice, segments, and molecules from parsed
input; provides the Namics-style residual and the observables used by the
kal/pro output machinery.

Residual (cf. Namics System::Classical_residual): the iteration variable is
the stack of segment potentials u_i(z) for all non-frozen segment types;

    g_i = u_i - u_int_i ;  g_i -= mean_i(g_i) ;  g_i += 1/phi_T - 1

masked to free lattice sites. The incompressibility field alpha is the mean
over components, eliminated analytically inside the residual.
"""

import os
import re
from collections import OrderedDict

import numpy as np

from . import progress
from .densenewton import DENSE_MAX_VARS as _DENSE_NEWTON_MAX_VARS
from .densenewton import fd_jacobian
from .inputreader import get_blocks, last, substitute_aliases
from .lattice import Lattice1D, curved_face_radii
from .latticend import LatticeND
from .model import Molecule, Segment, U_CLIP
from .output import read_pro
from .reactions import Reaction, State, solve_bulk_alphas
from .sfnewton import SFNewton

# the last cascade stage (System._newton_polish) only starts from a stall
# this close to a solution: a root finder started there stays on its branch
POLISH_MAX_ERR = 1e-3
# A site next to a frozen block is a bulk plateau when omega varies over the
# 2 layers on either side of it by at most this fraction of the interfacial
# omega excess (System._core_plateau_probe)
PLATEAU_FLAT = 5e-3

# System._audit_solution (the post-solve input audit): a restricted
# molecule's converged profile must integrate to its theta -- and each of its
# segment types to its share, each quenched graft site to its own -- to this
# relative accuracy (the composition law makes it exact up to rounding,
# ~1e-13 in practice)
THETA_ACCOUNTING_RTOL = 1e-8
# bulk closure / bulk electroneutrality / bulk reaction equilibria: closed
# forms evaluated at machine precision, so a deviation above this is a
# bookkeeping disagreement, never rounding
BULK_AUDIT_TOL = 1e-10


class InputAuditError(RuntimeError):
    """A converged state refused by the post-solve input audit
    (System._audit_solution): the residual converged, but a requirement the
    input states -- a restricted amount, incompressibility, an
    electroneutral bulk or box, the declared bulk reaction equilibria --
    does not hold in the state that would be written out (Invariant 2). NOT
    a convergence failure: the same field gives the same violation on every
    retry, so the runner's retry handlers (seeded retry, search probes)
    re-raise it instead of treating it as a failed solve."""


class MassAccountingError(InputAuditError):
    """The audit's amount checks: a restricted molecule's profile does not
    integrate to its amount (theta, a segment type's share of it, or a
    quenched graft site's share)."""


class NegativeDensityError(InputAuditError):
    """The audit's positivity check: a molecule's converged density is
    negative on a free site -- the site average was not a probability
    average there (the refined cylinder's axis row at offset 0, the one
    non-stochastic stencil Lattice1D accepts)."""


# a molecule's phi below -PHI_NEGATIVE_RTOL times its own maximum on the
# free sites is refused (System._audit_positivity); propagators of
# non-negative weights through a non-negative stencil are >= 0 exactly, so
# anything beyond rounding means a negative transition weight
PHI_NEGATIVE_RTOL = 1e-12


# warnings and notes already printed for this INPUT FILE (avoid per-scan-
# step spam -- a var scan builds a System and writes a kal row per step).
# runner._reset_file_notes clears it at the start of every file, so a
# note that qualifies a printed number reaches every file of a multi-file
# run (`pysfbox a.in b.in`, notebook loops)
_WARN_NOTES = set()

# once-per-START notes (tags), cleared by runner._reset_start_notes
_START_NOTES = set()


def _layer_count(text, key):
    """A layer count from the input: an integer (a whole float such as
    '28.0' is fine), never silently truncated -- int(float('28.9999'))
    used to give 28, and a sub-layer scan step (`step : -0.5`) solved the
    9.5-layer rung as the 9-layer box and labelled it 9."""
    if text is None:
        raise ValueError(
            f"lat : {key} is required"
            + (" (a 1-gradient lattice; gradients : 2/3 read n_layers_x/y/z)"
               if key == "n_layers" else ""))
    v = float(text)
    if v != int(v) or v < 1:
        raise ValueError(
            f"lat : {key} : {text} must be a positive integer"
            + (" (sub-layer box sizes on refined lattices are a pysfbox-dev "
               "extension; this release steps whole layers)"
               if key == "n_layers" else
               " (an N-D box size is a whole number of layers)"))
    return int(v)


def _sys_last(settings, param, default=None):
    """The last value of a `sys` parameter over every sys block, with `#X#`
    aliases substituted (review 27 Oct 2026, #57: sys values were a block
    the aliases did not reach)."""
    v = default
    for _, params in get_blocks(settings, "sys"):
        v = last(params, param, v)
    return substitute_aliases(v, settings) if isinstance(v, str) else v


# physical constants for electrostatics, copied VERBATIM from Namics
# (namics.cpp:45-49) so converged charged states agree with the oracle
E_CHARGE = 1.60217e-19          # elementary charge (C)
K_BOLTZMANN = 1.38065e-23       # J/K
T_ABS = 298.15                  # K
EPS0 = 8.85418e-12              # F/m
K_BT = K_BOLTZMANN * T_ABS


# the characteristic function X (Namics `sys : NN : X`, system.cpp:1104-1206
# parse, :1588-1627 evaluation): the help text Namics prints on a malformed
# definition or on `X : ?`, in its own words
_X_HELP = (
    "X is the characteristic function specified by the user. Examples of "
    "how a characteristic function is defined:\n"
    "  Case 1, no internal states: 'F-molname_1-molname_2-...'\n"
    "  Case 2, internal states: 'F-molname_1-(statename_i,statename_j,n)-...'"
    "\n"
    "F is the Helmholtz energy (sys : free_energy); '-molname' subtracts "
    "n*mu of that molecule; '(statename_i,statename_j,n)' subtracts "
    "n * theta_i * mu_j, with theta_i the number of units in state i (sum "
    "over sites; the amount divided by seg_size on a sized segment) "
    "and mu_j the chemical potential of state j, which must belong to a "
    "monomeric molecule (mol : X : mu-statename_j). Add as many entries as "
    "you wish. Example: X : F-water-Na-Cl is canonical in every molecule "
    "not listed and grand in the listed ones.")


def parse_characteristic_X(spec, mol_names, states, monomer_of_state):
    """Parse a Namics characteristic-function definition (`sys : NN : X`).

    spec              the value string, e.g. 'F-water-Na-(PH,H3O,1)'
                      (whitespace is free, as Namics strips it)
    mol_names         the declared molecule names
    states            {state name: State}, every declared state
    monomer_of_state  {state name: [molecule names]}: the MONOMERIC
                      molecules whose segment carries that state

    Returns (mols, state_terms): mols = list of molecule names to subtract
    n*mu for (repeats allowed, as in Namics), state_terms = list of
    (state_i, state_j, molecule of state_j, n). Raises ValueError with the
    Namics help text on every malformed entry (Namics sets success = false
    and stops); `X : ?` prints the help the same way."""
    s = re.sub(r"\s+", "", str(spec))
    sub = s.split("-")
    if sub[0] != "F":
        raise ValueError(
            "sys : X : " + _X_HELP + "\n"
            + ("(help requested with X : ?)" if s == "?" else
               f"Error found: the first item of '{spec}' is not the "
               "expected 'F'"))
    mols, terms = [], []
    for item in sub[1:]:
        if item == "":
            raise ValueError(
                f"In characteristic function X, '{spec}' has an empty entry "
                "(a doubled or trailing '-'?)\n" + _X_HELP)
        parts = item.split(",")
        if len(parts) == 1:
            if item not in mol_names:
                from .inputreader import _suggest
                raise ValueError(
                    f"In characteristic function X, the entry '{item}' is "
                    f"not a molecule name{_suggest(item, mol_names)}\n"
                    + _X_HELP)
            mols.append(item)
            continue
        if (len(parts) != 3 or not parts[0].startswith("(")
                or not parts[2].endswith(")")):
            raise ValueError(
                f"In characteristic function X, the entry '{item}' is not "
                "recognised as '(statename_1,statename_2,n_1)'\n" + _X_HELP)
        si, sj, ns = parts[0][1:], parts[1], parts[2][:-1]
        try:
            n = int(ns)
        except ValueError:
            n = -1
        if n < 0:
            raise ValueError(
                f"In characteristic function X, the entry '{item}' does not "
                "include a non-negative integer at the third argument")
        missing = [nm for nm in (si, sj) if nm not in states]
        if missing:
            raise ValueError(
                f"In characteristic function X, the entry '{item}' is not "
                "coding for '(statename_1,statename_2,n_1)': state name(s) "
                f"{', '.join(missing)} do not exist")
        hosts = monomer_of_state.get(sj, [])
        if len(hosts) != 1:
            # Namics prints "Failed to find chemical potential for state
            # ...: (not a monomer?) ... mu is set to zero" and goes on (and
            # from the second state entry on silently reuses the previous
            # entry's mu: its -999 sentinel is set once, before the loop,
            # system.cpp:1598). A number built on mu = 0 is not X, so
            # PySFBox refuses instead (Invariant 2).
            why = ("no monomeric molecule carries it" if not hosts else
                   "several monomeric molecules carry it ("
                   + ", ".join(hosts) + ")")
            raise ValueError(
                f"In characteristic function X, the entry '{item}': the "
                f"chemical potential of state {sj} is not defined -- {why} "
                "(a state chemical potential mu-<state> exists only for a "
                "state of a single monomeric molecule; Namics would set "
                "mu = 0 here)")
        terms.append((si, sj, hosts[0], n))
    return mols, terms


# Newton-step budget of the dense FD-Jacobian Newton (`method : newton` and
# the sized-system rescue): each step costs n_var + 1 residual evaluations,
# so it is separate from (and much smaller than) the iteration limit
DENSE_NEWTON_MAXIT = 300

# once-per-START notes (tags); runner._reset_start_notes clears it at every
# start, so a var scan prints them once, not once per scan step
_START_NOTES = set()


def _sized_solver_fix(explicit_jfnk, offer_newton=True):
    """The keyword advice of the sized-system solver hint. offer_newton
    False: the solve already ran the dense Newton of `method : newton`
    (explicitly, or as the cascade's sized rescue) from the same guess, or
    the system is beyond its FD-Jacobian cap -- recommending `method :
    newton` would only repeat the failure."""
    if not offer_newton:
        return ("on a ramp/scan `method : jfnk-warm` with `newton : <name> "
                ": jfnk_precond : local`, or a continuation in chi or "
                "seg_size from a state that converges (`method : newton` "
                "would not help: its dense Newton already ran from this "
                "guess, or the system is beyond its size cap)")
    if explicit_jfnk:
        return ("`newton : <name> : jfnk_precond : local` (or `method : "
                "newton`)")
    return ("`method : newton`, or on a ramp/scan `method : jfnk-warm` "
            "with `jfnk_precond : local`")


def _sized_solver_hint(err, explicit_jfnk):
    """Once per start: the explicit JFNK stage (`method : jfnk` /
    `jfnk-warm`) stalled on a SIZED (seg_size) system that runs without
    the local JFNK preconditioner. Advice only -- the cascade continues
    unchanged. (Not printed when the default cascade's pseudohessian
    stalls: its sized dense-Newton rescue usually converges those quickly,
    e.g. tests/varsize_collapsed_brush.in in ~3 s; an unconverged solve
    carries the same advice in its error.) Small solvents carry per-site
    chi'/v couplings of order 10-50, and a swollen brush then has dozens
    of Jacobian eigenvalues with negative real part: the pseudohessian
    cannot hold even a converged state and bare GMRES stagnates above
    tolerance (a toluene/methanol brush: ~7 min per step in the fallbacks,
    which looked like a hang; with `jfnk_precond : local` the whole
    909-state file ran in ~2 min). What works for one system need not
    work for another, so this is a printed hint, not a default."""
    if "sized_solver_hint" in _START_NOTES:
        return
    _START_NOTES.add("sized_solver_hint")
    progress.clear()
    print(f"  note: JFNK stalled at max|g| = {err:.2e} on a sized "
          f"(seg_size) system; the fallback cascade continues, but this "
          f"class (small solvent q, large per-site chi) usually converges "
          f"much faster with {_sized_solver_fix(explicit_jfnk)}")


class _Species:
    """One iteration/interaction species: an ordinary segment type, or one
    internal state of a multistate segment (weak charges). Namics iterates
    states exactly like mons ((itmon+itstate)*M layout); PySFBox promotes
    each state of every non-frozen multistate mon to a full species. NOTE:
    Namics additionally merges species with identical chi rows into shared
    iteration blocks (IsUnique, system.cpp:1246); PySFBox deliberately
    iterates every species separately -- the fixed point is identical, only
    transient trajectories (and iteration counts vs the oracle) differ, and
    the charge-regulation identity alpha_s/alpha_t = (b-ratio)*exp(-dv*psi)
    becomes a genuine convergence test instead of a structural one."""

    def __init__(self, seg, state=None):
        self.seg = seg
        self.state = state
        self.name = state.name if state is not None else seg.name

    @property
    def valence(self):
        return self.state.valence if self.state is not None \
            else self.seg.valence

    @property
    def alphabulk(self):
        return self.state.alphabulk if self.state is not None else 1.0

    @property
    def phi(self):
        # state-resolved density phi_s = alpha_s * phi_X (set by the state
        # split in compute_phis), or the plain segment density
        if self.state is not None:
            return self.state.phi
        return self.seg.phi


def _species_chi(a, b):
    """chi between two species, with the Namics inheritance rules
    (system.cpp:1854-1950, oracle-verified): explicit state-level chi
    overrides; states of one mon default to 0 among themselves; otherwise
    states inherit the parent mons' chi."""
    if a.state is not None and b.name in a.state.chi:
        return a.state.chi[b.name]
    if b.state is not None and a.name in b.state.chi:
        return b.state.chi[a.name]
    # a mon-side chi may name a state explicitly (mon : S : chi_AM : ...)
    if a.state is None and b.state is not None and b.name in a.seg.chi:
        return a.seg.chi[b.name]
    if b.state is None and a.state is not None and a.name in b.seg.chi:
        return b.seg.chi[a.name]
    if a.state is not None and b.state is not None and a.seg is b.seg:
        return 0.0
    return a.seg.chi_with(b.seg)


def _alias_block(params, settings):
    """A COPY of a mon/mol parameter block with `#X#` aliases substituted in
    every value that carries one (`substitute_aliases`, incl. the `#X+k#`
    arithmetic); the block itself is returned untouched when no value has
    a '#'. Never substitutes in place: the runner rebuilds the System from
    the same settings at every scan step."""
    if not any("#" in str(v[-1]) for v in params.values() if v):
        return params
    out = OrderedDict(params)
    for k, v in params.items():
        if v and "#" in str(v[-1]):
            out[k] = list(v[:-1]) + [substitute_aliases(str(v[-1]), settings)]
    return out

class System:
    def __init__(self, settings, base_dir=None):
        self.settings = settings
        self.warnings = []
        # directory the input file lives in, so file-path keywords (e.g.
        # 'guess_inputfile') resolve relative to the .in file rather than
        # the process's CWD -- matching how output paths are already
        # anchored to the input file, not wherever pysfbox happens to run
        # from. None when a System is built directly from settings (tests,
        # scripts): such paths then resolve against the CWD.
        self.base_dir = base_dir

        # Namics calculation types beyond equilibrium SCF: refuse loudly.
        # Silently ignoring a `mesodyn` block would run the input as a plain
        # SCF calculation and produce equilibrium numbers where dynamics were
        # asked for -- never silently wrong. (micro = microemulsion, bate =
        # balanced tensionless: both run an outer Doit() loop toward a
        # tensionless state -- review 6 Oct 2026, #46)
        for block in ("mesodyn", "cleng", "teng", "micro", "bate"):
            if get_blocks(settings, block):
                raise NotImplementedError(
                    f"'{block}' calculations are not supported in PySFBox "
                    "(equilibrium SCF only); use the C++ Namics for those")

        # ---- lattice -----------------------------------------------------
        lats = get_blocks(settings, "lat")
        if len(lats) != 1:
            raise ValueError("exactly one 'lat' block is required")
        lname, lp = lats[0]
        gradients = int(last(lp, "gradients", 1))
        markov = int(float(last(lp, "Markov", 1)))
        if markov != 1:
            raise NotImplementedError(
                f"lat : Markov : {markov} (semiflexible chains) is not "
                "supported in PySFBox; only Markov : 1 (flexible chains) "
                "is available (the compiled Namics binary also disables "
                "Markov, forcing Markov : 1)")
        if last(lp, "k_stiff") is not None:
            raise NotImplementedError(
                "lat : k_stiff (chain stiffness, part of Markov : 2 "
                "semiflexibility) is not supported in PySFBox")
        # bound keys of the other dimensionality used to be ignored
        # silently (Namics refuses them; review 6 Oct 2026, #30)
        wrong = ([k for k in lp if re.fullmatch(r"(lower|upper)bound_[xyz]",
                                                k)]
                 if gradients == 1 else
                 [k for k in lp if k in ("lowerbound", "upperbound")]
                 + [k for k in lp if gradients == 2
                    and k in ("lowerbound_z", "upperbound_z")])
        if wrong:
            raise ValueError(
                f"lat : {wrong[0]} does not apply with gradients : "
                f"{gradients} (1 gradient: lowerbound/upperbound; 2 or 3: "
                "lowerbound_x, upperbound_y, ...)")
        # the same for the layer counts: a stray key was dropped silently,
        # and a var scan of it wrote a table of identical rows under
        # changing labels (review 27 Oct 2026, #7). Stricter than Namics,
        # which accepts a static stray key (it does refuse the scan,
        # lattice.cpp:608-622)
        counts = (["n_layers"] if gradients == 1 else
                  ["n_layers_x", "n_layers_y"]
                  + (["n_layers_z"] if gradients == 3 else []))
        wrong = [k for k in lp if re.fullmatch(r"n_layers(_[xyz])?", k)
                 and k not in counts]
        if wrong:
            raise ValueError(
                f"lat : {wrong[0]} does not apply with gradients : "
                f"{gradients}: the box size is read from "
                f"{' / '.join(counts)} only; drop the line (it would be "
                "ignored, and a var scan of it would vary nothing)")
        if gradients == 1:
            wrong = [k for k in lp if k in ("theta_range", "phi_range")]
            if wrong:
                raise ValueError(
                    f"lat : {wrong[0]} does not apply with gradients : 1 "
                    "(angular ranges belong to polar/spherical N-D "
                    "lattices, which PySFBox does not support); drop the "
                    "line")
        if last(lp, "lambda") is not None and (
                gradients > 1 or int(float(last(lp, "FJC_choices", 3))) > 3):
            # only the fjc = 1 three-point stencil has a lambda to override;
            # the refined FJC weights and the N-D finite-volume stencil
            # ignored it silently (review 6 Oct 2026, #31)
            raise NotImplementedError(
                "lat : lambda (a custom step weight) is supported on the "
                "1-gradient lattice with FJC_choices 3 only (the refined "
                "and N-D stencils have no lambda to replace); drop the line")
        if gradients == 1:
            # FJC_choices = 3 + 2*i -> fjc = (FJC-1)/2 sub-layers/bond (Namics)
            FJC = int(float(last(lp, "FJC_choices", 3)))
            if FJC < 3 or (FJC - 3) % 2 != 0:
                raise ValueError(
                    "FJC_choices must be 3 + 2*i (i.e. 3, 5, 7, ...); "
                    f"got {FJC}")
            if FJC > 3 and last(lp, "lattice_type") not in (None,
                                                           "hexagonal"):
                # the refined weights are fixed by fjc alone (the uniform
                # bond projection, whose fjc = 1 member is the hexagonal
                # stencil): omitting lattice_type is the natural input and
                # stays silent; an explicit other type promises something
                # that does not happen (Namics refuses it outright)
                note = ("FJC_choices > 3 ignores lattice_type : "
                        f"{last(lp, 'lattice_type')}: the refined stencil is "
                        "the hexagonal FJC family (step variance 1/3 + "
                        "1/(6 fjc^2) b^2); omit the line, or write hexagonal "
                        "for inputs that must also run on Namics")
                self.warnings.append(note)
                if note not in _WARN_NOTES:     # once per input file
                    _WARN_NOTES.add(note)
                    print(f"  warning: {note}")
            self.lat = Lattice1D(
                n_layers=_layer_count(substitute_aliases(
                    last(lp, "n_layers"), settings), "n_layers"),
                geometry=last(lp, "geometry", "planar"),
                lattice_type=last(lp, "lattice_type", "simple_cubic"),
                lowerbound=last(lp, "lowerbound", "mirror"),
                upperbound=last(lp, "upperbound", "mirror"),
                offset_first_layer=float(last(lp, "offset_first_layer", 0.0)),
                fjc=(FJC - 1) // 2,
                lam=(float(last(lp, "lambda")) if last(lp, "lambda") is not None
                     else None))
        elif gradients in (2, 3):
            self.lat = self._build_latticeND(lp, gradients, settings)
        else:
            raise NotImplementedError(
                "gradients must be 1, 2, or 3")
        lat = self.lat

        # ---- segments ----------------------------------------------------
        self.segments = {}
        for name, params in get_blocks(settings, "mon"):
            # `#X#` aliases and alias expressions in ANY mon value
            # (`chi_S : #1.9/S^3#`, `seg_size : #S#`). Substituted on a
            # COPY of the block: the runner rebuilds the System from the
            # same settings at every scan step, so an in-place substitution
            # would freeze the first alias value into the block for the
            # rest of the scan.
            self.segments[name] = Segment(name, _alias_block(params, settings),
                                          lat)
        if not self.segments:
            raise ValueError("no 'mon' blocks found")

        # ---- internal states + reactions (weak charges) --------------------
        # `state : NAME : mon : X` attaches annealed internal states to a
        # segment type; `reaction : R : equation/pK` fixes their bulk
        # fractions (see pysfbox/reactions.py)
        self.reactions = [Reaction(name, params)
                          for name, params in get_blocks(settings, "reaction")]
        states = [State(name, params)
                  for name, params in get_blocks(settings, "state")]
        for st in states:
            if st.mon is None:
                raise ValueError(f"state {st.name}: no 'mon' given")
            if st.mon not in self.segments:
                raise ValueError(f"state {st.name}: unknown mon '{st.mon}'")
            if st.name in self.segments:
                raise ValueError(
                    f"state {st.name}: name collides with a mon (as in "
                    "Namics, state and mon names must differ)")
            seg = self.segments[st.mon]
            if seg.freedom == "frozen":
                raise ValueError(
                    f"state {st.name}: states on frozen mons are not "
                    "allowed (as in Namics); use a pinned mon instead")
            if st.name in seg.chi or st.mon in st.chi:
                raise ValueError(
                    f"chi between mon {st.mon} and its own state "
                    f"{st.name} is not allowed (as in Namics)")
            st.phi = np.zeros(lat.M)        # state-resolved density
            st.alpha_prof = np.zeros(lat.M)  # local state fraction alpha_s(z)
            seg.states.append(st)
        self.has_states = bool(states)
        if self.has_states:
            for seg in self.segments.values():
                if len(seg.states) == 1:
                    raise NotImplementedError(
                        f"mon {seg.name} has exactly one state; the "
                        "single-state corner is internally inconsistent in "
                        "Namics and not supported -- give two or more "
                        "states, or drop the state block")
                if seg.states and seg.valence != 0.0:
                    note = (f"mon {seg.name}: mon-level valence is ignored "
                            "once states exist (states carry the charge, "
                            "as in Namics)")
                    self.warnings.append(note)
                    if note not in _WARN_NOTES:     # once per input file
                        _WARN_NOTES.add(note)
                        print(f"  warning: {note}")
                    seg.valence = 0.0
            # bulk ionisation: solve every alphabulk to machine precision
            # (Namics pre-solves iteratively to ~1e-6 relative; theory note
            # section 8.2) -- once per System build, i.e. per calculation /
            # var step, exactly the Namics cadence
            solved = solve_bulk_alphas(
                {seg.name: seg.states for seg in self.segments.values()
                 if seg.states},
                self.reactions)
            for seg in self.segments.values():
                for st in seg.states:
                    st.alphabulk = solved[st.name]
        elif self.reactions:
            raise ValueError("reaction blocks given but no state blocks")

        # ---- molecules ---------------------------------------------------
        self.molecules = {}
        for name, params in get_blocks(settings, "mol"):
            params = _alias_block(params, settings)   # theta, phibulk, ...
            raw = last(params, "composition")
            if raw is None:
                # used to be a bare TypeError from substitute_aliases
                # (review 27 Oct 2026, #56)
                raise ValueError(
                    f"mol {name}: composition is required, e.g. 'mol : "
                    f"{name} : composition : (A)100'")
            comp = substitute_aliases(raw, settings)
            self.molecules[name] = Molecule(name, params, self.segments,
                                            lat, comp)
        if not self.molecules:
            raise ValueError("no 'mol' blocks found")

        # ---- 2D/3D scope guards ------------------------------------------
        # the N-D lattice path (LatticeND) covers NEUTRAL, FLEXIBLE chains,
        # linear and BRANCHED (the tree sweeps are stencil algebra; validated
        # by exact reduction to 1-D, tests/nd_tree_anchors.py), with
        # annealed or quenched grafting. Polydisperse chains are refused where
        # the Molecule is built; the charged-Poisson machinery is 1-gradient
        # only (refused below).

        # solvent fills the bulk
        solvents = [m for m in self.molecules.values()
                    if m.freedom == "solvent"]
        if len(solvents) != 1:
            raise ValueError("exactly one mol with freedom : solvent "
                             "is required")
        self.solvent = solvents[0]
        self.solvent.phibulk = 1.0 - sum(
            m.phibulk for m in self.molecules.values()
            if m is not self.solvent)

        # ---- masks ---------------------------------------------------------
        self.frozen = [s for s in self.segments.values()
                       if s.freedom == "frozen"]
        # one ghost wall per face: two would fill the same ghost layer
        # twice (contact density 2; Namics: "Overpopulated 'surface'",
        # system.cpp:1227-1232)
        faces = {}
        for s in self.frozen:
            if s.in_ghost:
                for face in ((s.surface_face,) if lat.gradients > 1 else
                             [f for f, on in (("lower", s.on_lower_surface),
                                              ("upper", s.on_upper_surface))
                              if on]):
                    faces.setdefault(face, []).append(s.name)
        for face, names in faces.items():
            if len(names) > 1:
                raise ValueError(
                    f"frozen walls {names} all sit in the same boundary "
                    f"(ghost) layer {face}; only one segment may occupy a "
                    "surface (Namics: 'Overpopulated surface')")
        interior = lat.interior.astype(float)
        solid = sum((s.range_mask for s in self.frozen), np.zeros(lat.M))
        # the same for interior frozen ranges: two frozen segments on one
        # site would give it frozen density 2
        over = np.nonzero(lat.interior & (solid > 1))[0]
        if over.size:
            i = int(over[0])
            names = [s.name for s in self.frozen if s.range_mask[i]]
            cell = [(int(c) - lat.fjc) // lat.fjc + 1 for c in
                    (np.unravel_index(i, lat.pdims) if lat.gradients > 1
                     else (i,))]
            where = (f"layer {cell[0]}" if len(cell) == 1 else
                     "cell (" + ", ".join(map(str, cell)) + ")")
            raise ValueError(
                f"frozen segments {names} overlap: their frozen_range "
                f"values both cover {where} ({over.size} "
                "overlapping site(s)); every site holds at most one frozen "
                "segment (Namics: 'Overpopulated')")
        self.ksam = interior * (1.0 - np.minimum(solid, 1.0))  # free sites
        for s in self.frozen:
            s.phi = s.range_mask.astype(float).copy()
            if lat.gradients > 1:
                # a frozen wall flush to a boundary face fills that ghost face
                if s.surface_face is not None:
                    g = s.phi.reshape(lat.pdims)
                    axis, end = s.surface_face
                    sl = [slice(None)] * lat.gradients
                    sl[axis] = 0 if end == "lo" else lat.dims[axis] + 1
                    g[tuple(sl)] = 1.0
                    s.phi = g.ravel()
            else:
                if s.on_lower_surface:
                    s.phi[:lat.fjc] = 1.0        # all lower ghost layers
                if s.on_upper_surface:
                    s.phi[-lat.fjc:] = 1.0        # all upper ghost layers

        # iterated segment types: everything not frozen
        self.it_segs = [s for s in self.segments.values()
                        if s.freedom != "frozen"]
        # iteration species: one per stateless non-frozen segment type, one
        # per STATE of a multistate segment (cf. Namics (itmon+itstate)*M;
        # see _Species for the deliberate no-dedup deviation). Identical to
        # it_segs when no states exist.
        self.it_species = []
        for s in self.it_segs:
            if s.states:
                self.it_species.extend(_Species(s, st) for st in s.states)
            else:
                self.it_species.append(_Species(s))
        # ITERATION VARIABLE CONVENTION: the solver iterates the
        # PER-MOLECULE field x = v * w, where w is the per-site field
        # (potential per unit volume) and v the segment's volume
        # (seg.size, held per row in _it_q). The residual rows are scaled
        # by v as well, so every row and column of the Jacobian is O(1)
        # whatever the sizes: a small solvent has a large per-site chi
        # (chi' / v), and the per-site convention mixed rows of O(1) and
        # O(50) with columns of O(v). The fixed point is unchanged; v = 1
        # everywhere is bit-identical (x / 1.0).
        self._it_q = np.array([sp.seg.size for sp in self.it_species],
                              dtype=float)
        # interaction partners for the chi terms: stateless segment types
        # (INCLUDING frozen walls) plus every state -- multistate mons never
        # appear as mon-level partners (Namics system.cpp:2146 ns<2 gates)
        self.partners = []
        for s in self.segments.values():
            if s.states:
                self.partners.extend(_Species(s, st) for st in s.states)
            else:
                self.partners.append(_Species(s))
        self._check_chi_table()
        # per-segment site mask for the single-segment weights
        self.gmask = {}
        for s in self.it_segs:
            mask = self.ksam.copy()
            if s.freedom == "pinned":
                mask = mask * s.range_mask
            self.gmask[s.name] = mask
        self._check_pinned_room()

        # ---- electrostatics (cf. Namics system.cpp/LG1Planar.cpp) ---------
        # charged mode: any nonzero valence or a fixed surface potential.
        # psi (dimensionless e*psi/kT) joins the iteration stack as one
        # extra block of M unknowns; its residual is a Jacobi sweep of the
        # discrete variable-coefficient Poisson equation.
        self.charged = (any(s.valence != 0.0 for s in self.segments.values())
                        or any(st.valence != 0.0
                               for s in self.segments.values()
                               for st in s.states)
                        or any(s.fixed_psi0 for s in self.segments.values()))
        if self.charged and lat.gradients > 1:
            raise NotImplementedError(
                "charged systems (valence / e.psi0/kT) need gradients : 1 "
                "(the N-D Poisson solver is not implemented yet)")
        if self.charged:
            self.geom = lat.geometry
            if self.geom not in ("planar", "cylindrical", "spherical"):
                raise NotImplementedError(
                    f"charged systems on geometry '{self.geom}' need the "
                    "full Namics")
            self.bondlength = float(last(lp, "bondlength", 5e-10))
            if not (1e-12 <= self.bondlength <= 1e-8):
                raise ValueError("lat : bondlength out of range 1e-12..1e-8 m")
            # C = e^2/(eps0 kT b): the dimensionless Poisson prefactor
            self.C_psi = E_CHARGE**2 / (EPS0 * K_BT * self.bondlength)
            # field-energy prefactor: base = 0.5*eps0*b/kT*(kT/e)^2
            # (LG1Planar/LGrad1::UpdateEE); planar carries an extra /2*fjc^2,
            # curved carries the geometry pi-factor instead (see _field_energy)
            pf_base = (0.5 * EPS0 * self.bondlength / K_BT
                       * (K_BT / E_CHARGE)**2)
            self.pf_ee = pf_base / 2.0 * lat.fjc**2
            self.pf_base = pf_base
            self.grad_epsilon = len({s.epsilon
                                     for s in self.segments.values()}) > 1
            self.fixedPsi0 = any(s.fixed_psi0
                                 for s in self.segments.values())
            # face radii for the curved Poisson/field-energy (refined units;
            # fjc = 1: the Namics shells; fjc > 1: centred on the site, the
            # propagator's channel surfaces -- see curved_face_radii)
            if self.geom != "planar":
                self.r_plus, self.r_minus = curved_face_radii(
                    lat.offset, lat.fjc, lat.M)
                if self.fixedPsi0:
                    raise NotImplementedError(
                        "fixed surface potential (e.psi0/kT) on a curved "
                        "lattice is not supported yet (the curved electrode "
                        "condition is not yet ported to PySFBox)")
            # a planar electrode on a refined lattice: the closed-form
            # anchor in _psi_residual assumes ONE site per layer, so a
            # refined `1;1` electrode (sites fjc..2fjc-1) was refused at the
            # first residual as an 'interior' electrode. The physics is
            # well posed; the anchor is not ported yet -- refuse at setup
            # with the way out.
            if self.fixedPsi0 and lat.fjc > 1:
                raise NotImplementedError(
                    "fixed surface potential (e.psi0/kT) on a refined "
                    f"lattice (FJC_choices {lat.FJC} > 3) is not ported yet: "
                    "the electrode anchor assumes one site per layer. Use "
                    "FJC_choices : 3, or a fixed-charge wall (valence) on "
                    "the refined lattice")
            # diagnostic hazard (oracle-tested 21 Jul 2026): for epsilon
            # outside 1..250 the compiled Namics PRINTS "Default value 80
            # used instead" but does NOT substitute -- it runs with the
            # declared value (segment.cpp:1096 only prints; verified: eps=0
            # output differs from eps=80). Both engines therefore use the
            # declared value; warn so the false Namics message does not
            # mislead a cross-engine comparison, and because eps<1 is
            # physically dubious (vacuum is 1).
            for seg in self.segments.values():
                if not (1.0 <= seg.epsilon <= 250.0):
                    note = (f"mon {seg.name}: epsilon {seg.epsilon:g} is "
                            "outside 1..250; PySFBox uses it as declared -- "
                            "and so does the compiled Namics, DESPITE its "
                            "misleading 'Default value 80 used instead' "
                            "message (it only prints, never substitutes; "
                            "oracle-verified)")
                    self.warnings.append(note)
                    if note not in _WARN_NOTES:     # once per input file
                        _WARN_NOTES.add(note)
                        print(f"  warning: {note}")
            self.psiMask = np.zeros(lat.M, dtype=bool)
            self.psi0_profile = np.zeros(lat.M)
            for seg in self.frozen:
                if seg.fixed_psi0:
                    m = seg.phi > 0.5
                    self.psiMask |= m
                    self.psi0_profile[m] = seg.psi0
            neut = [m for m in self.molecules.values()
                    if m.freedom == "neutralizer"]
            if len(neut) > 1:
                raise ValueError("at most one mol with freedom : neutralizer")
            self.neutralizer = neut[0] if neut else None
            if self.neutralizer is None:
                # psi = 0 is the bulk reference only for an electroneutral
                # bulk. Without a neutralizer nothing enforces that: a
                # non-neutral declared bulk relaxes to a different (Donnan)
                # reservoir while theta_exc/Omega/mu still refer to the
                # declared one, and a floating charged restricted molecule
                # has a field-dependent implied bulk charge (review 6 Oct
                # 2026, #6; Namics' rule, system.cpp:705-730)
                floating = [m.name for m in self.molecules.values()
                            if m.freedom == "restricted" and not m.has_pinned
                            and any(sg.valence != 0.0
                                    or any(st.valence != 0.0
                                           for st in sg.states)
                                    for sg in m.seq)]
                net = sum(m.phibulk * m.charge_per_seg()
                          for m in self.molecules.values()
                          if m.freedom in ("free", "solvent"))
                if floating or abs(net) > 1e-4:
                    why = (f"the restricted molecule(s) {floating} are "
                           "charged and not pinned" if floating else
                           f"the declared bulk carries net charge {net:.3g} "
                           "per site")
                    raise ValueError(
                        f"a neutralizer is needed: {why}. Declare one charged "
                        "molecule (e.g. a counter-ion) with freedom : "
                        "neutralizer -- its bulk fraction is then set by "
                        "electroneutrality (as in Namics)")
            self.psi = np.zeros(lat.M)
            self.q = np.zeros(lat.M)
            self.q_electrode = np.zeros(lat.M)   # set by _psi_residual
            self.EE = np.zeros(lat.M)
            self.eps_prof = np.full(lat.M, 80.0)
        else:
            if any(m.freedom == "neutralizer"
                   for m in self.molecules.values()):
                raise ValueError(
                    "freedom : neutralizer requires a charged system")
            self.neutralizer = None

        # ---- delta constraint (sys : constraint : delta) -----------------
        # Pins an interface: at the delta_range sites the two
        # delta_molecules' total densities are held at
        # phitot_A - phitot_B = (r-1)/(r+1) with r = phi_ratio. NOTE the
        # keyword name promises more than the residual delivers: the
        # DIFFERENCE is what is pinned, and it equals the local ratio
        # phi_A/phi_B = r only where the two delta molecules fill the site
        # (phi_A + phi_B = 1; a third component at the mask breaks the
        # ratio reading without limit -- tests/delta_three_component.in,
        # delta_ratio_note below). Upstream Namics is identical: its
        # true-ratio residual was abandoned ("no success yet",
        # system.cpp:2222-2231). Mechanics (Namics system.cpp:735-908 parsing,
        # solve_scf.cpp:86 extra block, system.cpp:2113 PutU,
        # system.cpp:2240-2247 residual, molecule.cpp:2654 ComputePhi):
        # a Lagrange-multiplier field beta(z) joins the iteration stack as
        # one extra M-block after psi; every segment of molecule A feels
        # +beta (G1 *= exp(-beta)), of molecule B -beta; the constraint
        # residual (phitot_B - phitot_A + R)*mask lives on the masked sites
        # only. Off-mask beta entries are excluded from the solver AND
        # masked out of the physics (self.beta is stored pre-masked), so a
        # stale warm-start value at a moved mask site is inert -- Namics
        # instead carries them as dead unknowns. The classic use (Namics
        # example nucleation_barrier.in) fixes a free molecule's phibulk
        # and walks delta_range to map Omega(R) away from equilibrium.
        def sys_last(param, default=None):
            return _sys_last(settings, param, default)

        constraint = sys_last("constraint")
        if constraint is not None and str(constraint).strip().lower() in (
                "none", "off", "false"):
            # `constraint : none` RELEASES a constraint set in an earlier
            # start (settings accumulate across starts); the runner keeps
            # the potential blocks warm and drops the beta block
            constraint = None
        self.constraintfields = constraint is not None
        if self.constraintfields:
            if constraint != "delta":
                raise NotImplementedError(
                    f"sys : constraint : {constraint} is not supported "
                    "(only 'delta')")
            if lat.gradients > 1:
                raise NotImplementedError(
                    "the delta constraint is 1-gradient only in PySFBox for "
                    "now (Namics supports 2/3 gradients; use the C++ Namics)")
            rng = sys_last("delta_range")
            if rng is None:
                raise ValueError(
                    "sys : constraint : delta needs a 'delta_range'")
            if rng.strip() == "file":
                raise NotImplementedError(
                    "delta_range : file (delta_inputfile) is not ported to "
                    "PySFBox; list the sites as (z);(z2);... instead")
            # fjc>1: coordinates are given in bondlength units (z scaled by
            # fjc) or gritsize units (raw refined index), Namics
            # system.cpp:756-780; mask index fjc-1+z*units (LGrad1::FillMask)
            units = 1
            if lat.fjc > 1:
                runits = sys_last("delta_range_units")
                if runits is None:
                    raise ValueError(
                        "FJC_choices > 3 with a delta constraint needs "
                        "'sys : ... : delta_range_units : bondlength' (z in "
                        "layers) or 'gritsize' (z in refined sub-layers)")
                if runits == "bondlength":
                    units = lat.fjc
                elif runits != "gritsize":
                    raise ValueError(
                        f"delta_range_units : {runits} not recognized "
                        "(use 'bondlength' or 'gritsize')")
            self.delta_mask = np.zeros(lat.M)
            for part in rng.split(";"):
                part = part.strip()
                if not (part.startswith("(") and part.endswith(")")):
                    raise ValueError(
                        f"delta_range entry '{part}': expected '(z)' "
                        "(1-gradient)")
                z = int(part[1:-1]) * units
                if not 1 <= z <= lat.MX:   # MX is refined (= Namics FillMask)
                    raise ValueError(
                        f"delta_range site {part} out of bounds")
                self.delta_mask[lat.fjc - 1 + z] = 1.0
            dmols = sys_last("delta_molecules")
            if dmols is None:
                raise ValueError(
                    "sys : constraint : delta needs 'delta_molecules : A;B' "
                    "(two molecule names)")
            names = [p.strip() for p in dmols.split(";")]
            if len(names) != 2 or names[0] == names[1]:
                raise ValueError(
                    "delta_molecules must name two DIFFERENT molecules "
                    "separated by ';'")
            for nm in names:
                if nm not in self.molecules:
                    raise ValueError(
                        f"delta_molecules: molecule '{nm}' not found")
            self.delta_molecules = tuple(self.molecules[nm] for nm in names)
            for dm in self.delta_molecules:
                if dm.quenched:
                    raise NotImplementedError(
                        f"mol {dm.name}: a QUENCHED molecule cannot be a "
                        "delta_molecules member (the constraint-field "
                        "booking assumes the annealed normalisation; not "
                        "yet derived for per-site quenched amounts) -- use "
                        "grafting : annealed for the delta pair")
            ratio = sys_last("phi_ratio")
            if ratio is None:
                raise ValueError(
                    "sys : constraint : delta needs 'phi_ratio' (typically "
                    "1, or the keyword 'critical_ratio')")
            if ratio == "critical_ratio":
                # the FH critical composition of an A/B pair: phi_A/phi_B =
                # sqrt(Q_B/Q_A) (f''' = 0; Q the molecular volume, = N for
                # unsized chains). Namics (system.cpp:899-901) uses
                # sqrt(N_A/N_B) -- the inverse; deliberate deviation (review
                # 6 Oct 2026, #74). Do NOT revert in a Namics re-sync:
                # tests/delta_critical_ratio.in guards it (the inverse flips
                # the sign of the pinned phi_A - phi_B)
                molA, molB = self.delta_molecules
                for dm in (molA, molB):
                    if dm.poly:
                        raise NotImplementedError(
                            f"mol {dm.name}: phi_ratio : critical_ratio "
                            "for a POLYDISPERSE delta molecule (the "
                            "critical point needs the Mw/Mz moments, not "
                            "one length) is not supported; declare the "
                            "ratio as a number")
                self.phi_ratio = float(np.sqrt(molB.Q / molA.Q))
            else:
                self.phi_ratio = float(ratio)
                if self.phi_ratio <= 0:
                    raise ValueError("phi_ratio must be positive")
            self.delta_R = (self.phi_ratio - 1.0) / (self.phi_ratio + 1.0)
        self.beta = np.zeros(lat.M)

        # per-segment-type bulk fractions (for u_int reference and moments);
        # refreshed every iteration by _update_bulk (restricted molecules
        # contribute their implied bulk density, which depends on GN)
        self.phibulk_seg = {name: 0.0 for name in self.segments}
        self._update_bulk()
        if self.neutralizer is not None and not any(
                m.freedom == "restricted" and not m.has_pinned
                for m in self.molecules.values()):
            # every bulk fraction is declared: the neutralizer's sign is
            # known now -- refuse before solving rather than after
            try:
                self._check_bulk_signs()
            except RuntimeError as e:
                raise ValueError(str(e)) from None

        # ---- the characteristic function X (Namics sys : X) --------------
        # parsed here so a malformed definition stops the run before the
        # solve, like Namics' CheckInput (evaluated at output time,
        # characteristic_X)
        self.X_mols, self.X_states = None, None
        xspec = sys_last("X")
        if xspec is not None:
            all_states = {st.name: st for sg in self.segments.values()
                          for st in sg.states}
            mono = {}
            for m in self.molecules.values():
                if m.N == 1 and len(m.seq) == 1:
                    for st in m.seq[0].states:
                        mono.setdefault(st.name, []).append(m.name)
            self.X_mols, self.X_states = parse_characteristic_X(
                xspec, list(self.molecules), all_states, mono)
        if sys_last("compute_kJ0") is not None:
            # Namics' compute_kJ0 pushes kal kJ0 = -(first moment) and
            # kbar = second moment of the planar grand-potential density
            # about a midpoint (system.cpp:1561-1586, GetSpontaneousCurvature
            # / GetKBar :3229-3241). Those bare moments are not the Helfrich
            # constants of an SF film, so the column is not ported.
            raise NotImplementedError(
                "sys : compute_kJ0 is not supported in PySFBox. Namics' "
                "kJ0 and kbar are the bare first and second moments of the "
                "planar grand-potential density (taken about z = 0 because "
                "of a Namics bug), not the Helfrich constants kappa*J0 and "
                "kbar of a self-consistent film: they miss the chain-end, "
                "bulk-jump and chi site-average contributions. Remove the "
                "line. The Helfrich constants follow from curved ladders "
                "(fit the grand potential of cylinders and spheres against "
                "1/R); the PySFBox development version also computes them "
                "from one flat film.")
        self.alpha = np.zeros(lat.M)
        self.iterations = 0
        self.residual_norm = np.inf

    @staticmethod
    def _build_latticeND(lp, gradients, settings):
        """Construct a 2- or 3-gradient LatticeND from the lat block (Namics
        keys: n_layers_x/y/z, geometry, lattice_type, lowerbound_x/upperbound_x
        ...). FJC_choices > 3 is rejected (LatticeND is fjc = 1)."""
        FJC = int(float(last(lp, "FJC_choices", 3)))
        if FJC != 3:
            raise NotImplementedError(
                "FJC_choices > 3 (refined lattice) is not supported with "
                "gradients > 1 yet (needs the refined N-D stencil)")

        def nl(axis):
            v = last(lp, f"n_layers_{axis}")
            if v is None:
                raise ValueError(
                    f"gradients : {gradients} needs 'lat : ... : n_layers_"
                    f"{axis}'")
            return _layer_count(substitute_aliases(v, settings),
                                f"n_layers_{axis}")

        axes = ["x", "y"] + (["z"] if gradients == 3 else [])
        dims = tuple(nl(a) for a in axes)
        # Namics' 2-D lattices default to `stencil_full : true`, a 9-point
        # product stencil; PySFBox's 2-D stencil is the 5-point reduction of
        # the 3-D 7-point lattice (= Namics' stencil_full : false). Accept
        # `false` (or no line), refuse an explicit `true` rather than run a
        # different stencil silently (review 7 Oct 2026, #49). LGrad3 has
        # no stencil_full branch, so 3-D ignores the keyword like Namics.
        sf = last(lp, "stencil_full")
        if (gradients == 2 and sf is not None
                and str(sf).strip().lower() not in ("false", "0", "no")):
            raise NotImplementedError(
                "lat : stencil_full : true (Namics' 9-point 2-D product "
                "stencil) is not ported to PySFBox; PySFBox's 2-D lattice is "
                "the 5-point stencil (Namics' stencil_full : false), the "
                "exact reduction of the 3-D lattice. Remove the line or set "
                "it to false.")
        # only override the lattice's own default for axes the user actually
        # set (else pass None -> LatticeND keeps its role-aware default, which
        # is PERIODIC for a full-2pi azimuthal axis; blanket 'mirror' here
        # silently put a reflecting wall at the phi=0/2pi seam -- HIGH bug,
        # physics review 7 Jul 2026)
        bounds = []
        for a in axes:
            lo = last(lp, f"lowerbound_{a}")
            hi = last(lp, f"upperbound_{a}")
            if lo is None and hi is None:
                bounds.append(None)
            else:
                bounds.append((lo or "mirror", hi or "mirror"))
        if (last(lp, "theta_range") is not None
                or last(lp, "phi_range") is not None):
            raise NotImplementedError(
                "lat : theta_range / phi_range (angular polar/spherical "
                "lattices) are not supported in PySFBox; the supported "
                "multi-gradient geometries are 2D flat, 2D cylindrical "
                "(r,z), and 3D flat, as in Namics")
        return LatticeND(
            dims, geometry=last(lp, "geometry", "flat"),
            lattice_type=last(lp, "lattice_type", "simple_cubic"),
            bounds=bounds,
            offset_first_layer=float(last(lp, "offset_first_layer", 0.0)))

    # ---- core SCF ----------------------------------------------------------
    def n_var(self):
        n = len(self.it_species) * self.lat.M
        if self.charged:
            n += self.lat.M                 # the psi block
        if self.constraintfields:
            n += self.lat.M                 # the beta block (last)
        return n

    def unpack(self, x):
        S = len(self.it_species)
        return x[:S * self.lat.M].reshape(S, self.lat.M)

    def _check_pinned_room(self):
        """Refuse an INFEASIBLE pinned start (Invariant 2): when every
        molecule carrying a pinned segment type is restricted, the amount
        of that segment is fixed (theta x its volume share of the chain) and
        must fit in the pinned range at phi <= 1. If it does not, no
        solution exists, and the solver used to grind through its whole
        cascade before blaming the step size (9 Oct 2026: teaching
        exercise 10, ABC-40/50 -- a 5-layer cylindrical core range for 207
        and 302 PPO segments where it holds 86.4 sites; the compiled
        Namics fails that start too and carries the unconverged state
        into the next one)."""
        for seg in self.it_segs:
            if seg.freedom != "pinned" or getattr(seg, "size", 1.0) != 1.0:
                continue
            hosts = [m for m in self.molecules.values()
                     if any(q is seg for q in m.seq)]
            if not hosts or any(m.freedom != "restricted"
                                or getattr(m, "poly", False)
                                for m in hosts):
                continue
            # the volume share of this (unsized) segment type: theta x
            # count x v / Q (= count / N when no segment is sized)
            amount = sum(m.theta * sum(q is seg for q in m.seq) * seg.size
                         / m.Q for m in hosts)
            room = float(self.lat.weighted_sum(self.gmask[seg.name]))
            if amount > room * (1.0 + 1e-9):
                names = ", ".join(m.name for m in hosts)
                raise ValueError(
                    f"mon : {seg.name} is pinned to a range that holds "
                    f"{room:.6g} sites, but the restricted molecule(s) "
                    f"{names} carry {amount:.6g} {seg.name} segments "
                    f"(theta x the {seg.name} volume share of the chain): no "
                    f"state with phi <= 1 exists. Widen "
                    f"'mon : {seg.name} : pinned_range' or lower theta")

    def delta_ratio_note(self):
        """Advisory for the delta constraint's naming trap: `phi_ratio` r
        pins the DIFFERENCE phi_A - phi_B = (r-1)/(r+1), which equals the
        local ratio phi_A/phi_B = r only where the two delta_molecules fill
        the site (phi_A + phi_B = 1), or trivially at r = 1. Evaluated on
        the CONVERGED profiles: returns a one-line note naming the actual
        local ratio at the worst mask site plus the inversion formula
        r = (1+d)/(1-d), or None when the ratio reading is fine (no
        constraint, r = 1, or a binary mask). The runner prints it once
        per start."""
        if not self.constraintfields or abs(self.phi_ratio - 1.0) < 1e-9:
            return None
        sites = np.where(self.delta_mask > 0)[0]
        if sites.size == 0:
            return None
        molA, molB = self.delta_molecules
        a, b = molA.phi[sites], molB.phi[sites]
        i = int(np.argmax(np.abs(a + b - 1.0)))
        S = float(a[i] + b[i])
        if abs(S - 1.0) <= 0.01:
            return None
        x = self.lat.z_phys[sites[i] - self.lat.fjc]
        ratio = float(a[i] / b[i]) if b[i] > 0 else float("inf")
        return (f"  note: phi_ratio {self.phi_ratio:g} pins the difference "
                f"phi_{molA.name} - phi_{molB.name} = {self.delta_R:.6g}, "
                f"not the local ratio: at mask x = {x:g} the two "
                f"delta_molecules fill {S:.0%} of the site, so the local "
                f"ratio there is {ratio:.4g}. The ratio reading needs "
                "phi_A + phi_B = 1 at the mask; to pin an existing state's "
                "composition, declare phi_ratio = (1+d)/(1-d) with d = "
                "phi_A - phi_B read from the unconstrained profiles.")

    def var_mask(self):
        """Boolean mask over the full variable vector selecting what the
        solver actually iterates: free interior sites for the potentials,
        and interior non-fixed sites for psi (fixed-surface-potential sites
        are constants, cf. Namics' g==0 filter)."""
        m = np.tile(self.ksam > 0, len(self.it_species))
        if self.charged:
            pm = np.zeros(self.lat.M, dtype=bool)
            pm[self.lat.iv] = True
            m = np.concatenate([m, pm])
        if self.constraintfields:
            # only the delta_range sites are real beta unknowns (Namics
            # carries the full M block with g=0 dead entries instead)
            m = np.concatenate([m, self.delta_mask > 0])
        return m

    def _check_chi_table(self):
        """Validate the chi table once per build (review 6 Oct 2026, #7/#61).
        chi is a SYMMETRIC exchange parameter; a pair given on both
        partners with different values used to run with the caller's own
        entry on each side -- an asymmetric table whose F, Omega and mu no
        longer belong to one functional (Namics refuses it,
        system.cpp:1778-1792). A value given on one side only, or equally
        on both, is fine. A chi that names a MULTISTATE mon from a state
        (or a state from a multistate mon's own block) is never used --
        multistate mons couple through their states only, in Namics as
        here -- so it gets a warning naming the per-state alternative."""
        segs = list(self.segments.values())
        for i, X in enumerate(segs):
            for Y in segs[i + 1:]:
                a, b = X.chi.get(Y.name), Y.chi.get(X.name)
                if a is not None and b is not None and a != b:
                    raise ValueError(
                        f"mon {X.name} : chi_{Y.name} : {a:g} and mon "
                        f"{Y.name} : chi_{X.name} : {b:g} disagree -- chi "
                        "is symmetric; give it once (or equally on both)")
        sp = self.partners
        for i, a in enumerate(sp):
            for b in sp[i + 1:]:
                if a.state is None and b.state is None:
                    continue                   # the mon-level check above
                given = []
                if a.state is not None and b.name in a.state.chi:
                    given.append((f"state {a.name}", b.name,
                                  a.state.chi[b.name]))
                if b.state is not None and a.name in b.state.chi:
                    given.append((f"state {b.name}", a.name,
                                  b.state.chi[a.name]))
                if a.state is None and b.name in a.seg.chi:
                    given.append((f"mon {a.name}", b.name, a.seg.chi[b.name]))
                if b.state is None and a.name in b.seg.chi:
                    given.append((f"mon {b.name}", a.name, b.seg.chi[a.name]))
                if len({v for _, _, v in given}) > 1:
                    raise ValueError(
                        "conflicting chi values for one pair: "
                        + "; ".join(f"{who} : chi_{p} : {v:g}"
                                    for who, p, v in given)
                        + " -- chi is symmetric; give it once")
        multistate = {s.name for s in segs if s.states}
        state_names = {st.name for s in segs for st in s.states}
        unused = []
        for s in segs:
            for st in s.states:
                unused += [f"state {st.name} : chi_{k}" for k in st.chi
                           if k in multistate]
            if s.states:
                unused += [f"mon {s.name} : chi_{k}" for k in s.chi
                           if k in state_names]
        for u in unused:
            note = (f"{u} is never used: a multistate mon couples only "
                    "through its states (as in Namics) -- give the chi per "
                    "state instead")
            self.warnings.append(note)
            if note not in _WARN_NOTES:            # once per input file
                _WARN_NOTES.add(note)
                print(f"  warning: {note}")

    def _update_bulk(self):
        """Bulk composition, refreshed every iteration exactly like Namics
        (System::ComputePhis, system.cpp:2463-2602): a free-floating
        `restricted` molecule carries an IMPLIED bulk density
        phibulk = theta/GN (what a reservoir in equilibrium with the
        constrained amount would hold; ~0 for grafted chains, whose GN is
        huge) -- pinned/grafted molecules get 0; the solvent fills up the
        remainder, phibulk_solvent = 1 - sum(others). The per-segment-type
        references used by the residual's chi terms and by the thermodynamic
        outputs follow from these."""
        B = 0.0
        A = 0.0                       # net bulk charge of the others
        for m in self.molecules.values():
            if m is self.solvent or m is self.neutralizer:
                continue
            if m.freedom == "restricted":
                if m.poly:
                    # FLOATING restricted poly: per-length implied bulk
                    # sum_n theta_n/GN_n, stashed by _compute_phi_poly from
                    # the SAME one-pass stem as the density this iteration
                    # (lag-free: compute_phis propagates the non-solvent
                    # molecules first). Grafted/pinned poly brushes get 0.
                    m.phibulk = (0.0 if m.has_pinned
                                 else getattr(m, "_poly_pb", 0.0))
                elif m.has_pinned \
                        or not np.isfinite(m.lnGN) or m.theta <= 0:
                    m.phibulk = 0.0
                else:
                    # cap: any implied bulk >> 1 is equally unphysical, and a
                    # tighter cap keeps the downstream sums overflow-free
                    m.phibulk = float(np.exp(
                        min(np.log(m.theta) - m.lnGN, 300.0)))
            B += m.phibulk
            if self.charged:
                if (m.poly and m.freedom == "restricted"
                        and m.phibulk > 0):
                    # the floating poly's BULK composition is
                    # field-dependent, so the bulk charge is the species
                    # split times the mean valences -- not
                    # phibulk * charge_per_seg (exact only when the bulk
                    # holds the declared composition)
                    segs = {s.name: s for s in m.seq}
                    Pn = len(m._pre_mons)
                    Sn = 0 if m._term_mon == m.dist_mon else 1
                    vpre = sum(segs[nm].mean_valence()
                               for nm in m._pre_mons)
                    vterm = segs[m._term_mon].mean_valence() if Sn else 0.0
                    A += (m._poly_cb * (vpre + vterm)
                          + (m.phibulk - (Pn + Sn) * m._poly_cb)
                          * segs[m.dist_mon].mean_valence())
                else:
                    A += m.phibulk * m.charge_per_seg()
        if self.neutralizer is not None:
            # electroneutral bulk (Namics system.cpp:2560-2592): solvent and
            # neutralizer jointly fill the remaining volume AND cancel the
            # net charge A of everything else
            zn = self.neutralizer.charge_per_seg()
            zs = self.solvent.charge_per_seg()
            if zn == zs:
                raise ValueError(
                    "neutralizer charge equals solvent charge; cannot "
                    "neutralize the bulk")
            self.neutralizer.phibulk = ((B - 1.0) * zs - A) / (zn - zs)
            B += self.neutralizer.phibulk
        self.solvent.phibulk = 1.0 - B     # may go negative on a wild
        # transient (Namics aborts there; we refuse only converged states)
        for name in self.phibulk_seg:
            self.phibulk_seg[name] = 0.0
        for m in self.molecules.values():
            if m.poly:
                P = len(m._pre_mons)
                S = 0 if m._term_mon == m.dist_mon else 1
                if m.freedom == "restricted" and m.phibulk > 0:
                    # FLOATING restricted poly: the bulk composition is
                    # FIELD-DEPENDENT (short chains enrich in the implied
                    # reservoir), so the split runs over the per-length
                    # implied bulk -- prefix/terminal one per chain
                    # (bulk chain density cb), backbone the rest.
                    cb = m._poly_cb
                    for mon in m._pre_mons:
                        self.phibulk_seg[mon] += cb
                    self.phibulk_seg[m.dist_mon] += \
                        m.phibulk - (P + S) * cb
                    if S:
                        self.phibulk_seg[m._term_mon] += cb
                    continue
                # FREE poly (the declared side IS the bulk side): the
                # REALIZED expected composition (prefix + mean backbone +
                # optional terminal, over the realized Nn); the declared
                # block counts over the realized N would not sum to 1
                for mon in m._pre_mons:
                    self.phibulk_seg[mon] += m.phibulk / m.N
                self.phibulk_seg[m.dist_mon] += \
                    m.phibulk * (m.N - P - S) / m.N
                if S:
                    self.phibulk_seg[m._term_mon] += m.phibulk / m.N
                continue
            # VOLUME fractions: a chain's bulk phi splits as cnt*v/Q per
            # segment type -- a count split cnt/N would move a mixed-size
            # chain's uniform state off phi_b (dev review 6 Oct 2026,
            # finding 1); identical to cnt/N when every v is 1
            for mon, cnt in m.blocks:
                self.phibulk_seg[mon] += m.phibulk * (
                    cnt * self.segments[mon].size / m.Q)

    def compute_phis(self, u, psi=None, EE=None):
        """u: (n_it_species, M). Computes all molecule and segment densities.
        In charged systems the full species potential adds the
        electrostatic energy and the dielectric (Born-like) self-energy
        (cf. Namics PutU): u_i + valence_i*psi - epsilon_i*EE.

        A multistate segment's propagator weight is the ANNEALED sum over
        its states, G_X = sum_s alphabulk_s * exp(-u_s) (Namics
        segment.cpp:862-874) -- the chain machinery
        downstream is completely state-blind. The local state fractions
        alpha_s(z) = alphabulk_s exp(-u_s)/G_X (eq 2.2) are stored per
        state and split the segment density after propagation."""
        self._u_current = u
        G1 = {}
        i = 0
        for s in self.it_segs:
            if not s.states:
                # clip: transiently wild potentials must not overflow exp;
                # the converged fields are far inside this range. U_CLIP is
                # shared with the composition-law cap in model.compute_phi.
                # Sized segments: the packing field and the Born/dielectric
                # self-energy scale with the particle VOLUME v = s.size;
                # the Coulomb energy is per CHARGE and does not. v = 1
                # leaves this bit-identical.
                u_tot = s.size * u[i]
                if psi is not None:
                    if s.valence != 0.0:
                        u_tot = u_tot + s.valence * psi
                    u_tot = u_tot - s.size * s.epsilon * EE
                G1[s.name] = np.exp(-np.clip(u_tot, -U_CLIP, U_CLIP)) \
                    * self.gmask[s.name]
                i += 1
                continue
            W = np.zeros(self.lat.M)
            weights = []
            for st in s.states:
                u_tot = s.size * u[i]
                if psi is not None:
                    if st.valence != 0.0:
                        u_tot = u_tot + st.valence * psi
                    # eps is mon-level; Born scales with the volume v
                    u_tot = u_tot - s.size * s.epsilon * EE
                w = st.alphabulk * np.exp(-np.clip(u_tot, -U_CLIP, U_CLIP))
                weights.append(w)
                W += w
                i += 1
            W_safe = np.where(W > 0, W, 1.0)
            for st, w in zip(s.states, weights):
                st.alpha_prof = np.where(W > 0, w / W_safe, st.alphabulk)
            G1[s.name] = W * self.gmask[s.name]
        # delta constraint: molecule A's segments all feel +beta, molecule
        # B's -beta (Namics Molecule::ComputePhi(BETA,+-1), molecule.cpp:
        # 2654-2692 -- there G1 is multiplied in place and divided back out;
        # here each delta molecule simply propagates a modified G1 dict,
        # which the composition law divides by consistently). self.beta is
        # pre-masked (zero off the delta_range sites) and clipped like u.
        if self.constraintfields:
            b = np.clip(self.beta, -U_CLIP, U_CLIP)
            molA, molB = self.delta_molecules
            _dsign = {molA.name: -1.0, molB.name: 1.0}

            def G1_for(m):
                sgn = _dsign.get(m.name)
                if sgn is None:
                    return G1
                # beta enforces a VOLUME-fraction constraint, so a sized
                # segment feels sgn * v * beta; v = 1 is exp(-+beta)
                return {k: v * np.exp(sgn * self.segments[k].size * b)
                        for k, v in G1.items()}
        else:
            def G1_for(m):
                return G1
        # non-solvent, non-constrained molecules first: their normalisation
        # (phibulk- or theta-based) does not depend on the solvent's bulk
        # fraction ...
        for m in self.molecules.values():
            if m is not self.solvent and m is not self.neutralizer:
                m.compute_phi(G1_for(m))
        # ... which is refreshed from their current GN before the solvent
        # AND the neutralizer are evaluated -- both have their bulk fraction
        # SET by _update_bulk (the neutralizer by electroneutrality), so like
        # the solvent they must be computed AFTER it, with the current value.
        # This MATCHES Namics, which normalises the neutralizer density with
        # the freshly-computed norm in the same ComputePhis call
        # (system.cpp:2633-2650) -- there is NO lag there.
        self._update_bulk()
        if self.neutralizer is not None:
            self.neutralizer.compute_phi(G1_for(self.neutralizer))
        self.solvent.compute_phi(G1_for(self.solvent))
        # total per segment type (solution species)
        for s in self.it_segs:
            s.phi = sum((m.phi_per_seg.get(s.name, 0.0)
                         for m in self.molecules.values()),
                        np.zeros(self.lat.M))
            s.phibulk = self.phibulk_seg[s.name]
            # state split (Namics SetPhiSide, segment.cpp:1353-1375)
            for st in s.states:
                st.phi = st.alpha_prof * s.phi
                st.phibulk = s.phibulk * st.alphabulk
        return G1

    def side_phi(self, seg, phi=None):
        """Site average of a segment density with correct ghost values.
        `phi` overrides the profile (used for state-resolved densities,
        which inherit the parent segment's boundary handling)."""
        lat = self.lat
        prof = seg.phi if phi is None else phi
        if lat.gradients > 1:
            values = None
            if (seg.freedom == "frozen"
                    and getattr(seg, "surface_face", None) is not None):
                values = {seg.surface_face: 1.0}
            return lat.site_average(lat.set_bounds(prof, values=values))
        lower = 1.0 if seg.on_lower_surface else None
        upper = 1.0 if getattr(seg, "on_upper_surface", False) else None
        f = lat.set_bounds(prof, lower_value=lower, upper_value=upper)
        return lat.site_average(f)

    def _local_precond(self, x):
        """Local species-block preconditioner for JFNK (`newton :
        jfnk_precond : local`, 5 Oct 2026). Approximates the residual
        Jacobian by its SAME-SITE part: every species' density responds
        locally, dphi_k/du_k = -v_k phi_k (exact for single-segment
        molecules, the ideal-segment estimate for chains), and site averages
        are taken as identity. With S_p = phi_p/phitot the u-space block is

            B_ik = delta_ik - (D_k/phitot) (chi_ik - sum_p chi_ip S_p),
            J_ik = B_ik - mean_i B_ik - D_k/phitot^2,

        (the mean is the alpha elimination, the last term the
        incompressibility row), rescaled to the iterated x = v*u and the
        v-weighted rows (v = self._it_q, the local `q` below). One S x S
        solve per site, built at the current iterate. Born for sized
        solvents: their per-site chi'/v couplings are large AND local,
        which is what made the unpreconditioned GMRES take 200-550 matvecs
        per Newton step. Right preconditioning: the root is unchanged,
        only the Krylov path. Returns v -> M^-1 v."""
        S = len(self.it_species)
        M = self.lat.M
        self.residual(x)                  # refresh phi at x
        phit = np.where(self.phitot > 1e-12, self.phitot, 1.0)
        q = self._it_q
        phi = np.array([sp.phi for sp in self.it_species])        # (S, M)
        D = -q[:, None] * phi                                      # (S, M)
        names = [sp.name for sp in self.it_species]
        chi = np.zeros((S, len(self.partners)))
        kidx = {}
        for i, si in enumerate(self.it_species):
            for j, p in enumerate(self.partners):
                chi[i, j] = _species_chi(si, p)
        for j, p in enumerate(self.partners):
            if p.name in names:
                kidx[names.index(p.name)] = j
        Sp = np.array([p.phi for p in self.partners]) / phit       # (P, M)
        chiS = chi @ Sp                                            # (S, M)
        chi_ik = np.zeros((S, S))
        for k, j in kidx.items():
            chi_ik[:, k] = chi[:, j]
        # B[m, i, k]
        B = (np.eye(S)[None, :, :]
             - (D.T / phit[:, None])[:, None, :]
             * (chi_ik[None, :, :] - chiS.T[:, :, None]))
        J = B - B.mean(axis=1, keepdims=True) \
            - (D.T / phit[:, None] ** 2)[:, None, :]
        J = J * (q[None, :, None] / q[None, None, :])
        live = self.ksam > 0
        J[~live] = np.eye(S)
        try:
            Jinv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            Jinv = np.linalg.pinv(J)
        nf = S * M

        def m_inv(v):
            out = v.copy()
            vb = v[:nf].reshape(S, M).T                             # (M, S)
            out[:nf] = np.einsum("mik,mk->mi", Jinv, vb).T.ravel()
            return out
        return m_inv

    def _chi_u_int(self, phitot, pbulk=None):
        """u_int_i(z) for every it_species i: the local chi/mean-field
        coupling (Namics H_PutAlpha's chi term) -- a pure function of every
        partner species' CURRENT .phi, no propagators involved. chi couples
        to the side-averaged *volume fraction* phi_side/phitot, not the raw
        side density (the two agree at incompressibility (phitot=1) but
        differ on the way there -- getting this right is what lets the
        pseudohessian follow Namics on stiff, transiently-compressible
        states). Interaction partners: stateless mons at mon level,
        multistate mons through their states (state-resolved phi_side and
        phibulk; cf. Namics system.cpp:2144-2181 + SetPhiSide). Shared by
        residual() and the file-based initial guess (sys : initial_guess :
        file), which supplies phi from an external profile instead of the
        propagator-computed one. `pbulk` ({partner name: reference bulk})
        overrides the self.phibulk_seg reference -- the file seed passes
        the far-field composition of a floating restricted system, so the
        chi part and _guess_alpha share ONE reference bulk."""
        lat = self.lat
        phitot_safe = np.where(phitot > 0, phitot, 1.0)
        sides = {p.name: self.side_phi(p.seg, p.phi) / phitot_safe
                 for p in self.partners}
        if pbulk is None:
            pbulk = {p.name: (self.phibulk_seg.get(p.seg.name, 0.0)
                              * p.alphabulk)
                     for p in self.partners}
        U = np.zeros((len(self.it_species), lat.M))
        for i, si in enumerate(self.it_species):
            for p in self.partners:
                chi = _species_chi(si, p)
                if chi:
                    U[i] += chi * (sides[p.name] - pbulk[p.name])
        return U

    def residual(self, x):
        lat = self.lat
        u = self.unpack(x) / self._it_q[:, None]     # per-site field w
        S = len(self.it_species)
        if self.constraintfields:
            # beta is the LAST M-block; store it pre-masked so off-mask
            # entries (dead unknowns) can never leak into the physics
            nb = (S + (1 if self.charged else 0)) * lat.M
            self.beta = x[nb:nb + lat.M] * self.delta_mask
        if self.charged:
            psi_raw = x[S * lat.M:(S + 1) * lat.M]
            # At an electrode site the raw unknown is the auxiliary
            # behind-electrode value (see _psi_residual); the physical
            # potential there is psi0. The Poisson rows, the segment
            # weights AND the field energy EE all use this EFFECTIVE psi:
            # the Born term -eps*EE and the Poisson equation are both
            # derivatives of the same bond energy -eps(dpsi)^2/2, so they
            # must see the same potential. (Namics PutU builds EE from the
            # raw psi instead -- with free species of different epsilon
            # the contact layer then feels (psi_bw - psi_2)^2 rather than
            # (psi0 - psi_2)^2, -15% Na at contact on edl_fixed_psi;
            # review finding 2, 7 Oct 2026. Away from electrodes raw and
            # effective psi coincide.)
            psi = psi_raw.copy()
            if self.fixedPsi0:
                psi[self.psiMask] = self.psi0_profile[self.psiMask]
            psib = lat.set_mirror_bounds(psi)   # psi ghosts ALWAYS mirror
            EE = self._field_energy(psib)
            self.psi, self.EE = psi, EE
            self.compute_phis(u, psi=psi, EE=EE)
        else:
            self.compute_phis(u)
        phitot = sum((s.phi for s in self.segments.values()),
                     np.zeros(lat.M))
        # the local chi coupling u_int (cf. Namics H_PutAlpha), shared with
        # the file-based initial guess
        g = u - self._chi_u_int(phitot)
        self.alpha = g.mean(axis=0)
        g -= self.alpha
        with np.errstate(divide="ignore"):
            incompr = np.where(phitot > 0, 1.0 / phitot - 1.0, 0.0)
        g += incompr
        g *= self._it_q[:, None]            # per-molecule residual rows
        g *= self.ksam
        self.phitot = phitot
        parts = [g.ravel()]
        if self.charged:
            parts.append(self._psi_residual(psi_raw, psib, phitot))
        if self.constraintfields:
            # constraint residual (Namics system.cpp:2240-2246): at the
            # masked sites drive phitot_A - phitot_B to R = (r-1)/(r+1)
            molA, molB = self.delta_molecules
            parts.append((molB.phi - molA.phi + self.delta_R)
                         * self.delta_mask)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    # ---- electrostatics (planar, fjc = 1; cf. LG1Planar.cpp) ---------------
    def _field_energy(self, psib):
        """Electric-field energy density EE(z) (Namics UpdateEE). Planar
        (LG1Planar): EE = pf_ee*[(dpsi_left)^2 + (dpsi_right)^2]. Curved
        (LGrad1): each squared field difference is weighted by its FACE
        radius (cyl: r; sph: r^2; the radii of `curved_face_radii`, the
        same faces as `_psi_residual`, centred on the site at fjc > 1) and
        divided by the shell volume L, with
        pf = pf_base*pi (cyl) or pf_base*2pi/fjc (sph) -- so EE is an
        energy DENSITY per unit volume and L*eps*EE sums to the bond
        energies under the L-weighted weighted_sum."""
        lat = self.lat
        iv = slice(lat.fjc, lat.M - lat.fjc)
        EE = np.zeros(lat.M)
        if self.geom == "planar":
            # interior rows only (the refined lattice has fjc ghost layers;
            # a [1:-1] form would write garbage equations into the ghost
            # region at fjc > 1)
            d = np.diff(psib)                # d[x] = psi[x+1]-psi[x]
            EE[iv] = self.pf_ee * (d[lat.fjc - 1:lat.M - lat.fjc - 1] ** 2
                                   + d[lat.fjc:lat.M - lat.fjc] ** 2)
            return EE
        dl = (psib[iv] - psib[lat.fjc - 1:lat.M - lat.fjc - 1]) ** 2  # left^2
        dr = (psib[iv] - psib[lat.fjc + 1:lat.M - lat.fjc + 1]) ** 2  # right^2
        rp, rm, L = self.r_plus[iv], self.r_minus[iv], lat.L[iv]
        if self.geom == "cylindrical":
            pf = self.pf_base * np.pi
            EE[iv] = pf * (rm * dl + rp * dr) / L
        else:                                # spherical
            pf = self.pf_base * 2.0 * np.pi / lat.fjc
            EE[iv] = pf * (rm ** 2 * dl + rp ** 2 * dr) / L
        return EE

    def _electrostatics(self, phitot):
        """Charge density q(z) and permittivity profile eps(z), both
        phi-weighted and divided by phi_T (Namics DoElectrostatics):
        q = sum_i valence_i phi_i / phi_T; eps = sum_i eps_i phi_i / phi_T.
        eps is assembled with segment-profile ghost fills (wall segments
        keep their boundary values), because eps at the ghost enters the
        first interior Poisson coefficient."""
        lat = self.lat
        M = lat.M
        q = np.zeros(M)
        eps = np.zeros(M)
        phitot_b = np.zeros(M)
        for seg in self.segments.values():
            lower = 1.0 if seg.on_lower_surface else None
            upper = 1.0 if getattr(seg, "on_upper_surface", False) else None
            phib = lat.set_bounds(seg.phi, lower_value=lower,
                                  upper_value=upper)
            if seg.states:
                # multistate mons: charge from the LOCAL annealed state
                # fractions (Namics DoElectrostatics state loop); the
                # mon-level valence is dead. eps stays mon-level (no
                # per-state epsilon exists in Namics either).
                for st in seg.states:
                    if st.valence != 0.0:
                        q += st.valence * st.phi / seg.size
            elif seg.valence != 0.0:
                # valence is per PARTICLE; the source is charge per
                # VOLUME: valence x (number density) = valence * phi / v
                q += seg.valence * seg.phi / seg.size
            eps += seg.epsilon * phib
            phitot_b += phib
        pt_safe = np.where(phitot > 0, phitot, 1.0)
        q = np.where(phitot > 0, q / pt_safe, 0.0)
        ptb_safe = np.where(phitot_b > 0, phitot_b, 1.0)
        eps = np.where(phitot_b > 0, eps / ptb_safe, 80.0)
        return q, eps

    def _psi_residual(self, psi_raw, psib, phitot):
        """The psi block of the residual: one JACOBI sweep of the
        flux-conservative discrete Poisson equation,

            X = (epsm*psi[x-1] + (2C/fjc^2) q + epsp*psi[x+1])/(epsm+epsp),
            epsm = eps[x-1]+eps[x],  epsp = eps[x]+eps[x+1]

        (Namics' free branch, LG1Planar::UpdatePsi; Gauss-Seidel there,
        same fixed point). This form is used for ALL free sites, also when
        a fixed surface potential is present: Namics' dedicated fixedPsi0
        branch solves a Poisson equation with a DOUBLED source (plus
        inconsistent grad-eps/fjc factors), giving Debye lengths a factor
        sqrt(2) too short — a real upstream bug, reported in
        a bug report shared with the Namics authors. Per project policy PySFBox
        implements the CORRECT equation; fixed-potential results therefore
        intentionally deviate from unpatched Namics (validated against
        Debye theory instead; the port mechanics themselves were verified
        bug-compatibly against the oracle at machine precision first).

        Electrode sites (fixed psi0): as in Namics, the raw psi unknown
        there is the behind-electrode value; it is anchored to the
        zero-net-charge condition of the electrode site — in closed form
        (unit diagonal) and with the flux-conservative coefficients.

        Curved geometries (cylindrical/spherical, Namics LGrad1::UpdatePsi
        free branch, all fjc) use the SAME 3-point flux balance with the
        coefficients weighted by the face radius (cyl: r; sph: r^2) and the
        source by the shell volume L: cm*psi[x-1] + cp*psi[x+1]
        + C_geo*q[x]*L[x] - (cm+cp)*psi[x] = 0. The face radii are
        `curved_face_radii`: at fjc = 1 the Namics shells (r_minus = 0 at
        the origin); at fjc > 1 the faces r_site -+ 1/2 centred on the site
        (the propagator's channel surfaces, geometric areas; Namics puts
        them half a refined cell inward). psi ghosts always mirror, so the
        innermost/outermost faces carry no flux in either frame. This is the
        correct flux-conservative equation (the factor-2 bug lives only in
        the fixedPsi0 branch, which curved charged systems do not use)."""
        lat = self.lat
        M = lat.M
        fjc = lat.fjc
        q, eps = self._electrostatics(phitot)
        g_psi = np.zeros(M)
        if self.geom != "planar":
            iv = slice(fjc, M - fjc)
            e0 = eps[iv]
            em = eps[fjc - 1:M - fjc - 1]        # eps[x-1]
            ep = eps[fjc + 1:M - fjc + 1]        # eps[x+1]
            rm, rp = self.r_minus[iv], self.r_plus[iv]
            # The face coefficients use the refined radius r = fjc x the
            # lattice radius r_lat (Namics r++ per site; at fjc > 1 the faces
            # sit at r_site -+ 1/2, centred on the site). The correct
            # flux-conservative source C_geo*q*L is fixed by refinement
            # consistency: the physical gradient across a refined bond carries
            # one fjc, so the flux term scales as the coefficient radius (r^1
            # for cyl -> fjc; r^2 for sph -> fjc^2) divided by that one fjc.
            # With L ~ 1/fjc, this leaves cyl needing NO extra fjc in C_geo and
            # sph needing exactly ONE -- matching the Namics UpdatePsi
            # coefficients themselves (LGrad1.cpp:675 C/PIE; :690 C/(2PIE)*fjc).
            # BUT the compiled Namics is still fjc-too-strong at fjc>1 because
            # lattice.cpp:337 does `bond_length/=fjc`, and bond_length feeds
            # only C0 = e^2/(eps0 kT bond_length) -- so the oracle's C0 is fjc
            # too large, its Debye length scales as kappa ~ sqrt(fjc) (measured
            # 1.04/1.60/2.35 at fjc=1/2/4) and refining a charged run changes
            # the physics. PySFBox uses the base bondlength (self.C_psi, no
            # /fjc), which is refinement-convergent to the continuum Debye value
            # (method-of-manufactured-solutions residual -> 0 as O(h^2); see
            # a manufactured-solution convergence study). Per project
            # policy this is the correct physics, INTENTIONALLY deviating from
            # unpatched Namics at fjc>1 (bug reported to the Namics authors).
            if self.geom == "cylindrical":
                cm, cp = rm * (em + e0), rp * (e0 + ep)
                C_geo = self.C_psi / np.pi
            else:                                # spherical
                cm, cp = rm ** 2 * (em + e0), rp ** 2 * (e0 + ep)
                C_geo = self.C_psi / (2.0 * np.pi) * fjc
            denom = cm + cp
            X = ((cm * psib[fjc - 1:M - fjc - 1]
                  + cp * psib[fjc + 1:M - fjc + 1]
                  + C_geo * q[iv] * lat.L[iv]) / denom)
            g_psi[iv] = psi_raw[iv] - X
            self.q, self.eps_prof = q, eps
            return g_psi
        # interior rows only (LG1Planar loops x = fjc .. MX+fjc-1): [1:-1]
        # slices would assume fjc = 1 and write garbage equations into the
        # ghost region at planar FJC_choices > 3 (unmasked rows: the solve
        # is unaffected, but the reported max|g| would be polluted)
        C2 = self.C_psi * 2.0 / fjc**2
        piv = slice(fjc, M - fjc)
        pm1 = slice(fjc - 1, M - fjc - 1)
        pp1 = slice(fjc + 1, M - fjc + 1)
        epsm = eps[pm1] + eps[piv]
        epsp = eps[piv] + eps[pp1]
        X = ((epsm * psib[pm1] + C2 * q[piv] + epsp * psib[pp1])
             / (epsm + epsp))
        if self.fixedPsi0:
            el = np.where(self.psiMask)[0]
            if not (len(el) and
                    all(i in (1, lat.M - 2) for i in el)):
                raise NotImplementedError(
                    "fixed surface potentials are supported on single "
                    "boundary-adjacent layers only (frozen_range 1;1 or "
                    "n;n, as in the Namics examples); multi-layer or "
                    "interior electrode blocks are not yet ported to "
                    "PySFBox")
            x_target = np.zeros(lat.M)
            # the charge the electrode takes up from its reservoir (the
            # battery), per site in the units of q: Gauss's law at the
            # electrode site with the free-side flux, minus any charge
            # the electrode segment carries itself. Booked by the
            # electrode work term in grand_potential_density.
            self.q_electrode = np.zeros(lat.M)
            for i in el:
                nb = i + 1 if i == 1 else i - 1     # the free-side neighbour
                gh = i - 1 if i == 1 else i + 1     # the ghost-side cell
                psi0 = self.psi0_profile[i]
                # zero net charge on the electrode site, flux form:
                # (eps_gh+eps_el)(psi_bw - psi0)
                #   + (eps_el+eps_nb)(psi_nb - psi0) + C2*q_el = 0
                a_gh = eps[gh] + eps[i]
                a_nb = eps[i] + eps[nb]
                x_target[i] = psi0 - (a_nb * (psi_raw[nb] - psi0)
                                      + C2 * q[i]) / a_gh
                self.q_electrode[i] = (-a_nb * (psi_raw[nb] - psi0) / C2
                                       - q[i])
            free = ~self.psiMask[piv]
            g_psi[piv] = np.where(free, psi_raw[piv] - X,
                                  (psi_raw - x_target)[piv])
        else:
            g_psi[piv] = psi_raw[piv] - X
        self.q, self.eps_prof = q, eps
        return g_psi

    # ---- thermodynamics ------------------------------------------------------
    def grand_potential(self):
        """Grand potential Omega (per kT), cf. Namics GetGrandPotential, incl.
        the electrostatic tail for charged systems. Frozen chi partners are
        excluded from Omega (unlike free_energy). Validated against the compiled
        Namics at the shared convergence floor (~5e-8 relative,
        tests/two_brushes_quick.in); spot-check a new geometry the same way."""
        return self.lat.weighted_sum(self.grand_potential_density())

    def laplace_pressure(self):
        """Two-sided Laplace pressure Delta p = p_in - p_out =
        -omega(first interior) + omega(last interior) of a 1-gradient
        state (omega = the grand-potential density, a local -pressure;
        first = site fjc, last = site M - 2 fjc, the first refined site
        of the last physical layer, mirroring the first side). Returns
        (dp, omega_last). The kal `sys : Laplace_pressure` column AND the
        `Laplace_pressure` search target both read this (review finding
        58, 7 Oct 2026): Namics prints the one-sided -omega(first), which
        is the pressure difference only when the far side sits at
        omega = 0 (a reservoir-terminated box). With restricted phase
        formers the implied bulk can land on a phase or an absent state,
        omega(last) != 0, and the one-sided column is no pressure
        difference at all. At a droplet's surface of tension R_s,
        Delta p = 2 gamma/R_s (sphere), gamma/R_s (cylinder), 0 (flat).

        A FROZEN end layer (a core the droplet sits on, a frozen wall
        block) has omega = 0 by construction, which made a cored droplet
        print dp ~ 1e-16 and a Laplace_pressure : 0 search accept its
        first probe (28 Oct 2026): that end is read at the bulk plateau
        past the frozen block instead (`_laplace_sites`), and dp is NaN
        when there is none. Free end layers are read exactly as before
        (bit-identical)."""
        gpd = self.grand_potential_density()
        i_in, i_out = self._laplace_sites(gpd)
        if i_out is None:
            return float("nan"), float("nan")
        w_last = float(gpd[i_out])
        if i_in is None:
            return float("nan"), w_last
        return float(-gpd[i_in]) + w_last, w_last

    def _laplace_sites(self, gpd):
        """(i_in, i_out): the sites laplace_pressure reads omega at. A
        free end layer is read itself (site fjc, site M - 2 fjc); a
        frozen one at the plateau past the frozen block
        (`_core_plateau_site`), None when there is no plateau."""
        lat = self.lat
        free = np.where(lat.interior & (self.ksam > 0))[0]
        sites = []
        for upper, i_end, order in ((False, lat.fjc, free),
                                    (True, lat.M - 2 * lat.fjc, free[::-1])):
            sites.append(self._core_plateau_site(gpd, order)
                         if self._wall_end(upper) else i_end)
        return sites[0], sites[1]

    def _wall_end(self, upper):
        """True when that end of a 1-gradient box is a WALL, so its first
        interior layer is no bulk to read a pressure at: the end layer is
        frozen (a core or wall block), or the bound is `surface` (a ghost
        wall; then the first interior layer is the wall's CONTACT layer).
        The second case used to be read as it stands: a droplet on a core
        built as `lowerbound : surface` + offset_first_layer printed
        -4.4e-2 where its frozen-block twin (the same state to 12 digits)
        prints +1.17e-2, and a Laplace_pressure search converged to
        another droplet. The lower `surface` of a curved lattice at offset
        0 is the centre, not a wall."""
        lat = self.lat
        i_end = lat.M - 2 * lat.fjc if upper else lat.fjc
        if self.ksam[i_end] <= 0:
            return True
        bound = getattr(lat, "upperbound" if upper else "lowerbound", None)
        if bound != "surface":
            return False
        return (upper or lat.geometry == "planar"
                or getattr(lat, "offset", 0.0) > 0)

    def _core_plateau_site(self, gpd, sites):
        """Bulk-plateau site next to a frozen block, for the Laplace
        pressure; None when there is no
        plateau (`_core_plateau_probe`, which also returns the margin)."""
        return self._core_plateau_probe(gpd, sites)[0]

    def _core_plateau_probe(self, gpd, sites):
        """(site, ratio): the bulk-plateau site next to a frozen block and
        its flatness measure over the acceptance threshold (ratio <= 1:
        accepted; None where no test applies). `sites` are the free sites
        ordered from the frozen block outward. The first fjc + 1 of them
        carry the contact chi term (the site average reaches fjc sites,
        plus one for margin) and are skipped. Then:
        - every density within 1e-2 of its far-end value past them: ONE
          phase from the core to the far end (a contact tail at most, no
          droplet): the most stationary omega site of the whole window,
          unconditionally, so dp = 0 up to solver noise -- the reading
          of the same state without a core (and the mid-slab plateau
          between two frozen walls);
        - else the window ends at the first interface, the half-height
          crossing of the molecule whose density changes most between
          the window start and the far end, and the site with the most
          stationary omega, min |omega(i+1) - omega(i-1)|, is the
          candidate. It is a plateau when omega is FLAT around it on the
          pressure scale of the interface itself: the largest
          |omega(k) - omega(i)| over the window sites k within 2 layers
          (2 fjc sites) of i is at most PLATEAU_FLAT = 5e-3 of the
          interfacial omega excess, the largest |omega(k) - omega(i)|
          over the window (without its last fjc + 1 sites, the contact
          sites of a frozen far end).
        WHY this measure (11 Nov 2026, 50 states against the homogeneous
        Flory-Huggins pressure of the plateau phase): the spread of omega
        over the neighbouring plateau sites is the uncertainty of the
        reading, and the interfacial excess (~ gamma / width) is the one
        pressure scale the state defines whether dp is finite or zero.
        Every state it serves reads its plateau pressure within 0.7 % of
        the Laplace pressure (droplets) or 0.4 % of the interfacial
        excess (flat films, true dp = 0), and the spread never
        underestimated the error by more than a factor 2. Two earlier
        tests are gone: the variation relative to |omega(i)| itself
        (omega(i) is ~0 wherever the implied bulk lands on the plateau
        phase, so a clean cored droplet was refused, while a stationary
        point of an oscillating tail passed), and an absolute 1e-3
        density flatness over the same sites (it reached into the contact
        sites and refused droplets read to 0.5 %).
        None: no plateau (a thin shell or film around the core)."""
        skip = self.lat.fjc + 1
        if len(sites) < skip + 3:
            return None, None
        win = sites[skip:]
        dev, best = 0.0, None
        for m in self.molecules.values():
            d = float(np.abs(m.phi[win] - m.phi[win[-1]]).max())
            if d > dev:
                dev, best = d, m
        one_phase = dev <= 1e-2
        cand = win[:-1]               # both neighbours of a candidate exist
        if not one_phase:
            k = self._half_height_crossing(best.phi, win)
            if k is not None:
                cand = cand[:k]
        if len(cand) == 0:
            return None, None
        var = np.abs(gpd[cand + 1] - gpd[cand - 1])
        j = int(np.argmin(var))
        i = int(cand[j])
        if one_phase:
            return i, None
        body = win[:-skip]            # cand[j] == win[j]
        if len(body) == 0:
            return None, None
        h = 2 * self.lat.fjc
        spread = float(np.abs(gpd[win[max(0, j - h):j + h + 1]]
                              - gpd[i]).max())
        excess = float(np.abs(gpd[body] - gpd[i]).max())
        ratio = (spread / (PLATEAU_FLAT * excess) if excess > 0
                 else (0.0 if spread == 0 else float("inf")))
        # ratio > 1: layered, a tail, or a shell -- not a bulk plateau
        return (i if ratio <= 1 else None), ratio

    @staticmethod
    def _half_height_crossing(phi, sites):
        """Position (into `sites`, ordered outward) of the first site
        where phi has crossed half-way from phi[sites[0]] to
        phi[sites[-1]]; None when it never does."""
        half = 0.5 * (phi[sites[0]] + phi[sites[-1]])
        side = np.sign(phi[sites[0]] - half)
        beyond = np.where(np.sign(phi[sites] - half) != side)[0]
        return int(beyond[0]) if beyond.size else None

    def grand_potential_density(self):
        """Per-layer grand-potential density: the integrand whose lattice
        weighted_sum is grand_potential(). Exposed as the
        `sys : <name> : grand_potential_density` profile (the scalar split by
        site; the total is oracle-validated, the per-site split is not
        separately validated column-by-column)."""
        lat = self.lat
        omega = np.zeros(lat.M)
        for m in self.molecules.values():
            # translational term -(phi/N - phibulk/N): the chain number
            # density minus its bulk value (Molecule.chain_density /
            # bulk_chain_density, in the same floating-point order as the
            # development tree, so the two trees' outputs stay
            # byte-identical). A POLYDISPERSE molecule books it per chain
            # length (each length is its own species): -sum_n (phi_n -
            # phib_n)/n. The single-Nn form has the right total in a closed
            # box but books it on the wrong sites and, for a floating
            # restricted one, against the wrong bulk reference.
            omega -= m.chain_density() - m.bulk_chain_density()
        omega -= self.alpha
        # chi pairs at species level: stateless mons + states (state chi
        # inheritance/overrides via _species_chi; state-resolved phi/side/
        # phibulk). FROZEN walls are EXCLUDED from BOTH indices (Namics
        # GetGrandPotential, system.cpp:3293/3301): the free-frozen chi is
        # carried implicitly by the shaped profile (the field term and the
        # explicit full-chi frozen term cancel in F), so adding it here
        # double-counts AND makes Omega depend on monomer declaration order
        # (the wall survives ksam only as the later partner). Found in the
        # 5 Jul 2026 physics review; free_energy's frozen handling is correct
        # and stays. NOTE: this differs from free_energy on purpose.
        sp = [p for p in self.partners if p.seg.freedom != "frozen"]
        for a in range(len(sp)):
            pb_a = (self.phibulk_seg.get(sp[a].seg.name, 0.0)
                    * sp[a].alphabulk)
            for b in range(a + 1, len(sp)):
                chi = _species_chi(sp[a], sp[b])
                if chi:
                    # SYMMETRIC per-site booking, (phi_a<phi_b> +
                    # phi_b<phi_a>)/2, matching Namics' full double loop
                    # with chi/2 (GetGrandPotential): the L-weighted TOTAL
                    # is identical either way (the site average is
                    # self-adjoint under the volume weights -- detailed
                    # balance), but the one-sided phi_a<phi_b> booking put
                    # the contact energy of a steep interface on the wrong
                    # layers wherever l_-1 != l_+1, deviating ~3-5% from
                    # the oracle's grand_potential_density at a spherical
                    # center (oracle-checked 21 Jul 2026; the fjc=1 micelle
                    # matches the oracle's per-site value to 3e-9 after
                    # symmetrising).
                    sa = self.side_phi(sp[b].seg, sp[b].phi)
                    sb = self.side_phi(sp[a].seg, sp[a].phi)
                    pb_b = (self.phibulk_seg.get(sp[b].seg.name, 0.0)
                            * sp[b].alphabulk)
                    omega -= chi * (0.5 * (sp[a].phi * sa + sp[b].phi * sb)
                                    - pb_a * pb_b)
        if self.constraintfields:
            # constraint-field work term (Namics GetGrandPotential,
            # system.cpp:3288-3292: GP_accum -= log(BETA)*(phiA-phiB) with
            # the accumulated sign flipped at the end, Norm(GP,-1) -- so the
            # final Omega density gets -beta*(phitot_A - phitot_B))
            molA, molB = self.delta_molecules
            omega -= self.beta * (molA.phi - molB.phi)
        if self.charged:
            # Namics GetGrandPotential charged tail: add EE*eps - q*psi/2
            # inside the KSAM mask, plus q*psi/2 at the masked (surface)
            # sites — the surface-charge work term
            omega += self.EE * self.eps_prof - 0.5 * self.q * self.psi
            omega *= self.ksam
            omega += (1.0 - self.ksam) * 0.5 * self.q * self.psi
            # electrode work term: at a fixed potential the electrode
            # exchanges charge q_el with its reservoir. Integrated by
            # parts, the field-energy tail above already holds the
            # boundary term +q_el*psi0/2 (the fixed-charge booking of that
            # charge); the constant-potential grand potential subtracts
            # the reservoir work q_el*psi0: net -q_el*psi0/2 at the
            # electrode site. Then dOmega/dpsi0 = -sigma (Lippmann) when
            # every molecule is free; in general dOmega/dpsi0 = -sigma -
            # sum_i n_i dmu_i/dpsi0 (restricted molecules' mu move with
            # psi0; REFERENCE.md e.psi0/kT, review #43). sigma itself is
            # kal sys : electrode_charge. Absent in Namics
            # GetGrandPotential (review finding 3, 7 Oct 2026).
            omega -= 0.5 * self.q_electrode * self.psi
            return omega
        omega *= self.ksam
        return omega

    def free_energy(self):
        """SF Helmholtz free energy (per kT), cf. System::GetFreeEnergy, incl.
        the electrostatic field terms and the multistate (weak-charge)
        contributions. Validated against the compiled Namics (~6e-9 relative,
        tests/two_brushes_quick.in) and by dF/dtheta = mu (finite difference);
        spot-check a new geometry the same way."""
        return self.lat.weighted_sum(self.free_energy_density())

    def free_energy_density(self):
        """Per-layer Helmholtz free-energy density: the integrand whose lattice
        weighted_sum is free_energy(). Exposed as the
        `sys : <name> : free_energy_density` profile (the scalar split by site;
        the total is oracle-validated, the per-site split is not separately
        validated column-by-column)."""
        lat = self.lat
        F = np.zeros(lat.M)
        # translational entropy: sum_mol phi_mol * log(Q n / GN) / Q
        # (Q the molecular volume, = N for unsized segments)
        for m in self.molecules.values():
            theta = lat.weighted_sum(m.phi)            # = Q * n
            if theta <= 0:
                continue
            constant = (np.log(theta) - m.lnGN) / m.Q  # log(theta/GN)/Q
            F += m.phi * constant
        # field term: -sum_{free species} phi_i * u_i. For multistate mons
        # this is -sum_s phi_s u_s, which carries the state-mixing entropy
        # implicitly: -sum_s phi_s u_s = phi_X ln G_X
        # + sum_s phi_s ln(alpha_s/alphabulk_s) (there
        # is NO additional explicit state term -- in the semi-grand
        # ensemble the bath exchange compensates it, verified against the
        # oracle via dF/dtheta = mu on a bulk weak acid, 4 Jul 2026)
        u = self._u_current
        for i, sp in enumerate(self.it_species):
            F -= sp.phi * u[i]
        # state-redistribution term (review finding 5, 7 Oct 2026). u_s is
        # bulk-referenced: u_s = sum_t chi_st (<phi_t> - phi_t^b) + alpha,
        # so the annealed weight alphabulk_s exp(-u_s) carries
        # c_s = sum_t chi_st phi_t^b as if it were an intrinsic state
        # energy, and the field term above books +sum_s c_s phi_s too
        # much. The part c_s alphabulk_s phi_X is linear in the molecule
        # amounts and is matched in mu; the rest, c_s (phi_s - alphabulk_s
        # phi_X), depends on the local state fractions and is removed
        # here. Zero for stateless species, when all states of a mon share
        # c_s, and in a uniform bulk -- which is why the state-independent-
        # chi validations never saw it. Restores dF/dn = mu and
        # F = Omega + sum n mu with state-dependent chi.
        if self.has_states:
            pbulk = {p.name: (self.phibulk_seg.get(p.seg.name, 0.0)
                              * p.alphabulk) for p in self.partners}
            for sp in self.it_species:
                if sp.state is None:
                    continue
                c_s = sum(_species_chi(sp, p) * pbulk[p.name]
                          for p in self.partners)
                if c_s:
                    F -= c_s * (sp.phi - sp.alphabulk * sp.seg.phi)
        if self.constraintfields:
            # the -phi*u accounting for the constraint field: molecule A's
            # segments felt u+beta, B's u-beta, and beta is not in the
            # per-species u above (Namics GetFreeEnergy, system.cpp:3057-3061:
            # F += log(BETA)*(phitot_A - phitot_B) with log(BETA) = -beta)
            molA, molB = self.delta_molecules
            F -= self.beta * (molA.phi - molB.phi)
        if self.charged:
            # the field term uses the FULL potential, like Namics' phi*ln(G1)
            # with G1 = exp(-(u + v*psi - eps*EE)): add the electrostatic
            # parts (on free sites raw and effective psi coincide, and the
            # KSAM mask below removes the electrode/surface sites). This was
            # missing from the fixed-charge port (GP was oracle-exact, F was
            # off by the field terms; found in the weak-charge validation).
            # (a sized segment: the Coulomb part counts particles,
            # phi/v; the Born part is per volume, like the packing field)
            for sp in self.it_species:
                if sp.valence != 0.0:
                    F -= sp.phi * sp.valence / sp.seg.size * self.psi
                F += sp.phi * sp.seg.epsilon * self.EE
        # chi term: sum_{j free} sum_k chi'_jk phi_j <phi_k>,
        # chi halved unless k is frozen (double-counting convention);
        # species-resolved (states as partners, mons never when multistate)
        sides = {p.name: self.side_phi(p.seg, p.phi) for p in self.partners}
        for sj in self.it_species:                     # j must be non-frozen
            for p in self.partners:
                chi = _species_chi(sj, p)
                if not chi:
                    continue
                chi_eff = chi if p.seg.freedom == "frozen" else 0.5 * chi
                F += chi_eff * sj.phi * sides[p.name]
        # per-molecule INTRAMOLECULAR chi self-energy reference (Namics
        # GetFreeEnergy, system.cpp:3166-3196): the SF free energy uses a
        # pure-component reference, so each molecule subtracts its own
        # intramolecular contacts -1/2 sum_jk chi_jk f_j f_k with f_j the
        # fraction of the molecule that is species j (block fraction *
        # alphabulk for states). Identically 0 for homopolymers and chi-free
        # systems (why chi-free F-validations pass); required so that
        # F = Omega + sum n*mu (the mu double-sum carries the matching f_j
        # f_k piece). Found in the 5 Jul 2026 physics review.
        # POLYDISPERSE molecules use the REALIZED composition and the
        # per-length pair moment (Molecule.poly_composition): the reference
        # is sum_n n_n c_j(n) c_k(n)/n, not the declared blocks.
        for m in self.molecules.values():
            frac, cov = self._mol_fractions(m)
            const = 0.0
            for sj in self.partners:
                fj = frac.get(sj.seg.name, 0.0) * sj.alphabulk
                if fj == 0.0:
                    continue
                for sk in self.partners:
                    chi = _species_chi(sj, sk)
                    if chi:
                        fk = frac.get(sk.seg.name, 0.0) * sk.alphabulk
                        const -= 0.5 * chi * fj * fk
                        if cov:
                            const -= (0.5 * chi * sj.alphabulk * sk.alphabulk
                                      * cov.get((sj.seg.name, sk.seg.name),
                                                0.0))
            if const:
                F += m.phi * const
        F *= self.ksam
        if self.charged:
            # Namics GetFreeEnergy charged term: + q*psi/2 (added after the
            # KSAM cleanup, so it includes the surface sites)
            F = F + 0.5 * self.q * self.psi
            # the electrode work term, same booking as in
            # grand_potential_density (F = Omega + sum n mu keeps closing)
            F = F - 0.5 * self.q_electrode * self.psi
        return F

    def chemical_potential(self, mol):
        """SF molecule chemical potential (per kT), bulk reference; cf. Namics
        System::ComputeMu (pos==M case). The base formula:

            mu_i = ln(theta_i / GN_i) + 1
                   - Q_i * sum_k  c_k                              (over molecules k)
                   - Q_i * sum_{j,k} (chi_jk/2)
                                    * (phibulk_j - f_ij) (phibulk_k - f_ik)

        Q_i is the molecular VOLUME (the summed seg_size; = N_i when every
        segment has size 1, Namics' case), c_k the bulk CHAIN number density
        of molecule k (`Molecule.bulk_chain_density`: phibulk_k / Q_k, per
        length for a floating polydisperse molecule), f_ij the volume
        fraction of molecule i made of segment type j (`_mol_fractions`),
        phibulk_j the bulk fraction of segment j; the segment double sum runs
        over the iteration species (frozen surfaces drop out: their bulk
        fraction and molecule fraction are both zero). Added below: internal
        states (each state its bulk-fraction share of phibulk_j and f_ij)
        and the polydisperse pair moment (9 Dec 2026: this text gave N_i).

        An ABSENT molecule (free with phibulk 0, restricted with theta 0)
        has mu = -inf (ln 0), printed '-inf' like Namics (oracle-verified;
        the old 0.0 was indistinguishable from a genuine pure-component
        mu = 0). A present molecule whose ln GN is not finite (a died or
        unpropagated propagator) has no number: returns None, which the
        kal lookup prints as NiN after a note (review 27 Oct 2026, #66)."""
        Q = mol.Q
        theta = mol.get_theta()
        if theta <= 0:
            return -np.inf
        if not np.isfinite(mol.lnGN):
            key = ("mu_lnGN", mol.name)
            if key not in _WARN_NOTES:          # once per process
                _WARN_NOTES.add(key)
                print(f"  note: mol : {mol.name} : mu: ln GN is not finite "
                      f"(theta {theta:.6g} > 0, so the molecule is present "
                      "but its propagator did not give a finite weight) -> "
                      "NiN")
            return None
        mu = np.log(theta) - mol.lnGN + 1.0
        # bulk chain number density, per length for a floating restricted
        # polydisperse molecule (lockstep with grand_potential_density)
        mu -= Q * sum(m.bulk_chain_density()
                      for m in self.molecules.values())
        frac, cov = self._mol_fractions(mol)
        # species-level double sum: a state contributes its bulk-fraction
        # share of both the segment bulk density and the molecule fraction
        # (phibulk_s = phibulk_X*alphabulk_s, f_s = f_X*alphabulk_s; cf.
        # Namics CreateMu state blocks, with the partner-index bug at
        # system.cpp:3577 fixed)
        chi_sum = 0.0
        sp = self.partners
        for sj in sp:
            pbj = (self.phibulk_seg.get(sj.seg.name, 0.0) * sj.alphabulk)
            fj = frac.get(sj.seg.name, 0.0) * sj.alphabulk
            for sk in sp:
                chi = _species_chi(sj, sk)
                if chi:
                    pbk = (self.phibulk_seg.get(sk.seg.name, 0.0)
                           * sk.alphabulk)
                    fk = frac.get(sk.seg.name, 0.0) * sk.alphabulk
                    chi_sum += 0.5 * chi * (pbj - fj) * (pbk - fk)
                    if cov:
                        # polydisperse: mu is the NUMBER AVERAGE of the
                        # per-length mu_n, whose quadratic term averages
                        # c_j c_k/n (Molecule.poly_composition)
                        chi_sum += (0.5 * chi * sj.alphabulk * sk.alphabulk
                                    * cov.get((sj.seg.name, sk.seg.name),
                                              0.0))
        mu -= Q * chi_sum
        return mu

    def _mol_fractions(self, mol):
        """VOLUME fraction f_j of each segment type in molecule `mol`
        (cnt*v/Q from the declared blocks; cnt/N when no segment is sized)
        and, for a POLYDISPERSE molecule, the realized
        composition plus the pair-moment excess cov
        (Molecule.poly_composition); cov is None otherwise, so the
        monodisperse path is untouched."""
        if mol.poly:
            return mol.poly_composition()
        frac = {}
        for mon, cnt in mol.blocks:
            frac[mon] = frac.get(mon, 0.0) \
                + cnt * self.segments[mon].size / mol.Q
        return frac, None

    # ---- free polydisperse placeholder gate (review 6 Oct 2026) ----------
    # A FREE polydisperse molecule keeps the mixture placeholder GN = 1
    # (lnGN = 0): each length is its own species at its own bulk density,
    # and no single effective GN makes both F and the molecule's mu exact
    # (its mu would depend on the box size; n = theta/N counts with the
    # BULK mean length). The columns built on it -- mol mu/n/GN of that
    # molecule, sys free_energy and the free_energy_density profile --
    # print NiN with a one-time note, and searches on them raise. Omega
    # (chain_density per length), theta, profiles and the other molecules'
    # mu are exact and not gated; restricted (grafted or floating) poly
    # molecules have the exact GN.
    _FREE_POLY_MOL = ("mu", "Mu", "MU", "n", "GN")
    _FREE_POLY_SYS = ("free_energy", "free_energy(po)",
                      "free_energy_density")

    def free_poly_molecules(self):
        """Names of the FREE polydisperse molecules (GN = 1 placeholder)."""
        return [m.name for m in self.molecules.values()
                if m.poly and m.freedom == "free"]

    def free_poly_gated(self, key, name, prop):
        """True when (key, name, prop) is a column built on the free
        polydisperse GN = 1 placeholder (see the block comment above)."""
        prop = prop.replace(" ", "")
        if key == "mol":
            return ((prop in self._FREE_POLY_MOL or prop.startswith("mu-"))
                    and name in self.free_poly_molecules())
        if key == "sys":
            return (prop in self._FREE_POLY_SYS
                    and bool(self.free_poly_molecules()))
        return False

    def _free_poly_nin(self, label):
        if label in _WARN_NOTES:                # once per process
            return
        _WARN_NOTES.add(label)
        names = ", ".join(self.free_poly_molecules())
        print(f"  note: {label}: not defined with a FREE polydisperse "
              f"molecule ({names}): its translational term uses the "
              "GN = 1 mixture placeholder (each length is its own species; "
              "no single GN makes F and mu exact, mu would depend on the "
              "box size) -> NiN. grand_potential, theta and profiles are "
              "exact; declare the molecule restricted for exact F/mu")

    # ---- the characteristic function X (Namics sys : X) ---------------------
    def characteristic_X(self):
        """kal `sys : NN : X`: the user-composed potential (Namics
        system.cpp:1588-1627)

            X = F - sum_listed n_i mu_i - sum_(s_i,s_j,n) n theta_si mu_sj

        F = free_energy, n_i = kal mol n, mu_i = kal mol mu, theta_si = the
        amount of state s_i (sum over sites, all molecules carrying its
        segment; Namics state_theta), mu_sj = mu-<s_j> of the monomeric
        molecule carrying s_j. Every term is read through get_value, so a
        column that prints NiN makes X NiN.
        Deliberate deviation: Namics' mu-<state> accumulates ln(alphabulk)
        across output events (bug #3), so its X is wrong from the second
        kal row on whenever a state term is used; PySFBox computes mu-<s>
        fresh. 'X : F' (no entries) prints F, where Namics prints nothing.
        Returns ('real', X), or (None, None) -> NiN."""
        if self.X_mols is None:
            if "X_undeclared" not in _WARN_NOTES:
                _WARN_NOTES.add("X_undeclared")
                print("  note: kal sys : X needs its definition, e.g. "
                      "sys : NN : X : F-water-Na-Cl (X : ? prints the "
                      "help) -> NiN")
            return None, None
        _t, X = self.get_value("sys", "", "free_energy")
        if X is None:
            return None, None
        for nm in self.X_mols:
            _t, n = self.get_value("mol", nm, "n")
            if n == 0:
                # an absent molecule: n mu = 0 (its mu is -inf, and
                # 0 * -inf would be nan; review 27 Oct 2026, #66)
                continue
            _t, mu = self.get_value("mol", nm, "mu")
            if n is None or mu is None:
                return None, None
            X -= n * mu
        for si, sj, host, n in self.X_states:
            # mu-<s_j> is per molecule of its monomeric host, so it pairs
            # with the NUMBER of s_i units, theta_si / v_i (v_i the volume
            # of the segment carrying s_i; = theta_si for unit segments)
            sg, st = next((sg, st) for sg in self.segments.values()
                          for st in sg.states if st.name == si)
            count = n * self.lat.weighted_sum(st.phi) / sg.size
            if count == 0:
                # no s_i units: the term is 0 whatever mu-<s_j> is (an
                # absent host gives -inf; 0 * -inf = nan, review #66)
                continue
            _t, mu = self.get_value("mol", host, "mu-" + sj)
            if mu is None:
                return None, None
            X -= count * mu
        return "real", float(X)

    # ---- output property lookup (kal) -----------------------------------------
    def get_value(self, key, name, prop):
        """Returns ('int'|'real'|'string', value), or a NiN pair:
        ('unknown', None) when key:name:prop matches nothing (the final
        fall-through: write_kal prints the Namics 'unknown -> NiN'
        warning), (None, None) when the property is RECOGNISED but has no
        value for this state (a gate, usually after its own note; write_kal
        prints a neutral line, never 'unknown')."""
        lat = self.lat
        if prop.endswith("-value"):
            alias = prop[:-6]
            v = last(self.settings.get(("alias", alias), {}), "value")
            if v is not None:
                try:
                    fv = float(v)
                except ValueError:
                    # a composition alias (e.g. '(A)10(B)5'): no number to
                    # echo. NiN instead of a ValueError AFTER the solve,
                    # which lost the row and every later start (review
                    # 6 Oct 2026, #78)
                    print(f"  note: alias '{alias}' has the non-numeric "
                          f"value '{v}'; kal {key}:{name}:{prop} -> NiN")
                    return None, None
                return ("int", int(fv)) if fv == int(fv) else ("real", fv)
        if key == "lat":
            # the INPUT layer counts, like Namics (MX/fjc, MY/fjc, ...):
            # refined cells are an internal detail (review 7 Oct 2026, #63)
            layers = (lat.dims if lat.gradients > 1
                      else (lat.MX // lat.fjc,))
            axis = {"n_layers": 0, "n_layers_x": 0, "n_layers_y": 1,
                    "n_layers_z": 2}.get(prop)
            if axis is not None and axis < len(layers):
                return "int", int(layers[axis])
            # the STRING lattice properties, printed bare like Namics
            # (Lattice::PushOutput: geometry with flat -> planar, and
            # lattice_type, hexagonal for anything not simple_cubic) --
            # they used to print NiN plus an unknown-property warning
            if prop == "geometry":
                g = str(lat.geometry)
                return "string", ("planar" if g in ("flat", "planar") else g)
            if prop == "lattice_type":
                return "string", ("simple_cubic"
                                  if (lat.lattice_type == "simple_cubic"
                                      and lat.fjc == 1) else "hexagonal")
            if prop == "gradients":
                return "int", int(getattr(lat, "gradients", 1))
            if prop == "FJC_choices":
                return "int", 2 * int(lat.fjc) + 1
            if prop == "volume":
                return "real", self.lat.volume
        if key == "sys":
            if self.free_poly_gated("sys", name, prop):
                self._free_poly_nin(f"sys : {prop}")
                return None, None
            if prop == "grand_potential":
                return "real", self.grand_potential()
            if prop == "electrode_charge":
                # PySFBox extension (review #43, Oct 2026): sigma, the
                # charge the fixed-potential electrode(s) took up from
                # their battery, summed like grand_potential (planar: per
                # unit area, in elementary charges per site area) -- the
                # q_electrode the work term -q_el*psi0/2 and the Gauss
                # audit book. dOmega/dpsi0 = -sigma only when every
                # molecule is free; read sigma here, not from a derivative
                if not (self.charged and getattr(self, "fixedPsi0", False)):
                    print("  note: sys : electrode_charge: no fixed-"
                          "potential electrode (mon : X : e.psi0/kT) in this "
                          "system -> NiN")
                    return None, None
                return "real", self.lat.weighted_sum(self.q_electrode)
            # Laplace pressure, TWO-SIDED: -omega(first) + omega(last)
            # (laplace_pressure(); the same quantity the Laplace_pressure
            # search drives). DELIBERATE deviation from Namics PushOutput,
            # which prints -GrandPotentialDensity[fjc] only (review
            # finding 58, 7 Oct 2026): identical whenever the far side sits
            # at omega = 0, a note otherwise. The first-site omega matches
            # the oracle at the solver floor (3e-9, fjc=1 spherical
            # micelle) SINCE the symmetric chi booking in
            # grand_potential_density (21 Jul 2026).
            if prop == "Laplace_pressure" and self.lat.gradients == 1:
                dp, w_last = self.laplace_pressure()
                lat = self.lat
                if self._wall_end(False) or self._wall_end(True):
                    # a frozen end layer or a `surface` ghost wall: read
                    # at the bulk plateau past it, NiN when there is none
                    gpd = self.grand_potential_density()
                    sites = self._laplace_sites(gpd)
                    if not np.isfinite(dp):
                        print("  note: sys : Laplace_pressure: an end is a "
                              "wall (a frozen core or wall block, or a "
                              "`surface` bound) and there "
                              "is no bulk plateau past it (a thin shell or "
                              "film around the core?): the pressure "
                              "difference is undefined -> NiN")
                        return None, None
                    if "laplace_frozen_end" not in _START_NOTES:
                        _START_NOTES.add("laplace_frozen_end")
                        xs = ", ".join(
                            f"x = {lat.offset + lat.z_phys[i - lat.fjc]:g}"
                            f" (omega {gpd[i]:.6e}, local variation "
                            f"{abs(gpd[i + 1] - gpd[i - 1]):.1e})"
                            for i, e in zip(sites, (lat.fjc,
                                                    lat.M - 2 * lat.fjc))
                            if i != e)
                        print(f"  note: sys : Laplace_pressure: an end "
                              f"layer is frozen (a core or wall block), so "
                              f"omega is read at the bulk plateau past it: "
                              f"{xs}. Namics reads the frozen layer itself "
                              f"(omega = 0 there). Note printed once per "
                              f"start")
                if (abs(w_last) > max(1e-7, 1e-4 * abs(dp))
                        and "laplace_two_sided" not in _WARN_NOTES):
                    _WARN_NOTES.add("laplace_two_sided")
                    print(f"  note: sys : Laplace_pressure: the far side "
                          f"is not at omega = 0 (omega(last layer) = "
                          f"{w_last:.3e}); PySFBox prints the two-sided "
                          f"-omega(first) + omega(last) = {dp:.6e}, while "
                          f"Namics prints -omega(first) only "
                          f"(= {dp - w_last:.6e} here). Note printed once "
                          f"per input file")
                return "real", dp
            if prop == "phi_ratio" and self.constraintfields:
                return "real", self.phi_ratio
            # free_energy (po) is Namics' "GP + n*mu" route to the same F
            if prop == "free_energy" or prop.replace(" ", "") == "free_energy(po)":
                return "real", self.free_energy()
            if prop == "iterations":
                return "int", self.iterations
            if prop == "residual":
                return "real", self.residual_norm
            if prop == "X":
                return self.characteristic_X()
            if prop == "kJ0":
                # Namics' compute_kJ0 column (a bare moment of the
                # grand-potential density): NiN, as in Namics without
                # compute_kJ0, plus a one-time note
                if "kJ0" not in _WARN_NOTES:
                    _WARN_NOTES.add("kJ0")
                    print("  note: sys : kJ0 is Namics' compute_kJ0 column "
                          "(the bare first moment of the grand-potential "
                          "density about z = 0, not the Helfrich kappa*J0 "
                          "of a self-consistent film; not supported) -> "
                          "NiN. The Helfrich constants follow from curved "
                          "ladders (grand potential of cylinders and "
                          "spheres against 1/R)")
                return None, None
        if key == "state":
            for seg in self.segments.values():
                for st in seg.states:
                    if st.name == name:
                        if prop == "alphabulk":
                            return "real", st.alphabulk
                        if prop == "valence":
                            return "real", st.valence
                        if prop == "phibulk":
                            return "real", st.phibulk
                        if prop == "theta":
                            return "real", lat.weighted_sum(st.phi)
                        if prop == "theta_exc":
                            return "real", (lat.weighted_sum(st.phi)
                                            - lat.L_sum * st.phibulk)
        if key == "mol" and name in self.molecules:
            m = self.molecules[name]
            if self.free_poly_gated("mol", name, prop):
                self._free_poly_nin(f"mol : {name} : {prop}")
                return None, None
            # per-state chemical potential mu-STATE = Mu + ln(alphabulk_s)
            # (Namics molecule.cpp:2079-2088, chainlength-1 molecules only;
            # computed FRESH here -- Namics accumulates across output
            # events, a live bug reported to the Namics authors)
            if prop.startswith("mu-") and m.N == 1:
                seg0 = m.seq[0]
                for st in seg0.states:
                    if prop == f"mu-{st.name}":
                        mu = self.chemical_potential(m)
                        if mu is None:
                            return None, None
                        return "real", mu + np.log(st.alphabulk)
            theta = m.get_theta()
            free_sites = self.lat.interior & (self.ksam > 0.5)

            def _gn():
                # the propagators keep GN = exp(min(lnGN, 700)) (a display
                # value; mu/theta use lnGN). Report the TRUE GN: exact up to
                # the double range, inf beyond it (with a note) rather than
                # a silently clamped exp(700) (review 7 Oct 2026, #77).
                if m.lnGN < 700.0:
                    return m.GN
                if m.lnGN < 709.78:
                    return float(np.exp(m.lnGN))
                print(f"  warning: kal mol:{name}:GN overflows a double "
                      f"(ln GN = {m.lnGN:.6g}); printing inf (mu and theta "
                      "use ln GN and are exact)")
                return float("inf")

            def _dual_moments(side):
                """(Mn, Mw) of the realized SYSTEM or BULK weight-fraction
                distribution (side = 'w_sys'/'w_bulk'); monodisperse ->
                (N, N)."""
                if not m.poly:
                    return float(m.N), float(m.N)
                d = m.dual_distributions()
                w, nn = d[side], d["n"].astype(float)
                if w.sum() <= 0:
                    return float("nan"), float("nan")
                mn = 1.0 / (w / nn).sum() * w.sum()
                mw = (w * nn).sum() / w.sum()
                return mn, mw

            def _length_moments():
                """Realized WHOLE-CHAIN length moments (Mn, Mw, Mz). For a
                polydisperse molecule computed from the ACTUAL discrete
                distribution f (support truncation shows up honestly --
                declared block-PDI 2.0 realizes ~1.95 -- and the fixed
                prefix narrows the whole-chain PDI below the declared block
                value); monodisperse: all equal N."""
                if m.poly:
                    nn = np.arange(len(m.f), dtype=float)
                    w0 = float(m.f.sum())
                    m1 = float((nn * m.f).sum())
                    m2 = float((nn ** 2 * m.f).sum())
                    m3 = float((nn ** 3 * m.f).sum())
                    return m1 / w0, m2 / m1, m3 / m2
                return float(m.N), float(m.N), float(m.N)

            table = {"theta": m.get_theta, "theta_exc": m.get_theta_exc,
                     # Namics accepts both spellings (oracle-checked 21 Jul
                     # 2026: identical columns)
                     "thetaexc": m.get_theta_exc,
                     # realized length-distribution moments (PySFBox
                     # extension; see _length_moments)
                     "Mn": lambda: _length_moments()[0],
                     "Mw": lambda: _length_moments()[1],
                     "Mz": lambda: _length_moments()[2],
                     "PDI": lambda: (_length_moments()[1]
                                     / _length_moments()[0]),
                     # SYSTEM vs BULK realized moments (PySFBox extension,
                     # Molecule.dual_distributions: restricted DECLARES the
                     # system side, free the bulk side; the other follows
                     # from the per-length GN_n -- fractionation made
                     # quantitative). Plain Mn/Mw/Mz/PDI above stay the
                     # DECLARED-side realized moments.
                     "Mn_sys": lambda: _dual_moments("w_sys")[0],
                     "Mw_sys": lambda: _dual_moments("w_sys")[1],
                     "PDI_sys": lambda: (_dual_moments("w_sys")[1]
                                         / _dual_moments("w_sys")[0]),
                     "Mn_bulk": lambda: _dual_moments("w_bulk")[0],
                     "Mw_bulk": lambda: _dual_moments("w_bulk")[1],
                     "PDI_bulk": lambda: (_dual_moments("w_bulk")[1]
                                          / _dual_moments("w_bulk")[0]),
                     "phibulk": lambda: m.phibulk,
                     "Mu": lambda: self.chemical_potential(m),
                     "MU": lambda: self.chemical_potential(m),
                     "mu": lambda: self.chemical_potential(m),
                     "n": lambda: theta / m.Q,
                     "N": lambda: m.N, "GN": _gn,
                     "chainlength": lambda: m.N,
                     # extremes over the FREE sites: a frozen interior
                     # site (phi = 0) is not part of the profile (review
                     # 27 Oct 2026, #39; Namics takes every site)
                     "phiMax": lambda: float(m.phi[free_sites].max()),
                     # Namics phiM = phitot[M-2*fjc]: phi at the last interior
                     # layer (the bulk/reservoir side), NOT the maximum.
                     "phiM": lambda: float(m.phi[self.lat.M - 2 * self.lat.fjc]
                                           if self.lat.gradients == 1
                                           else m.phi[self.lat.interior][-1]),
                     "phiMin": lambda: float(m.phi[free_sites].min())}
            if prop in table:
                v = table[prop]()
                if v is None:
                    # a recognised column without a value (mu of a present
                    # molecule with a non-finite ln GN): NiN, its note
                    # printed where it was decided
                    return None, None
                return ("int", v) if isinstance(v, int) else ("real", v)
        if key == "mon" and name in self.segments:
            s = self.segments[name]
            # per-state scalars, pushed on the parent mon exactly like
            # Namics (segment.cpp:1844-1885): alphabulk_S, valence_S,
            # phibulk_S, theta_S, theta_exc_S
            for st in s.states:
                if prop == f"alphabulk_{st.name}":
                    return "real", st.alphabulk
                if prop == f"valence_{st.name}":
                    return "real", st.valence
                if prop == f"phibulk_{st.name}":
                    return "real", st.phibulk
                if prop == f"theta_{st.name}":
                    return "real", lat.weighted_sum(st.phi)
                if prop == f"theta_exc_{st.name}":
                    return "real", (lat.weighted_sum(st.phi)
                                    - lat.L_sum * st.phibulk)
                # system-average state fraction alpha-STATE = theta_state/theta_mon
                # (Namics 'mon : X : alpha-S': the mean degree of that state
                # over the segment, e.g. the average degree of dissociation)
                if prop in (f"alpha-{st.name}", f"alpha_{st.name}"):
                    tot = lat.weighted_sum(s.phi)
                    return "real", (lat.weighted_sum(st.phi) / tot
                                    if tot > 0 else 0.0)
            # Namics Segment::PushOutput (segment.cpp): `valence` for every
            # segment (the DECLARED mon valence; a multistate mon's charge
            # is in valence_<state>) and `Psi0` on a fixed-potential
            # segment; `e.psi0/kT` (its input key, the scan variable) is the
            # same number. Until 9 Dec 2026 these printed NiN 'unknown',
            # also as the echo of their own scans.
            if prop == "valence":
                return "real", float(s.valence)
            if prop in ("Psi0", "e.psi0/kT"):
                if s.fixed_psi0:
                    return "real", float(s.psi0)
                tag = ("psi0_context", name, prop)
                if tag not in _WARN_NOTES:      # once per input file
                    _WARN_NOTES.add(tag)
                    print(f"  note: mon : {name} : {prop} is defined only "
                          "on a fixed-potential (electrode) segment, "
                          "mon : X : e.psi0/kT -> NiN")
                return None, None
            pk = prop.replace(" ", "")           # chi_X / chi-X, like Segment
            if (pk.startswith("chi_") or pk.startswith("chi-")) \
                    and pk[4:] in self.segments:
                return "real", s.chi_with(self.segments[pk[4:]])
            phib = self.phibulk_seg.get(name, 0.0)
            theta = lat.weighted_sum(s.phi)
            # excess in the lattice's own measure (L_sum == volume except
            # curved fjc>1; see lattice.py) so uniform bulk => exactly 0
            theta_exc = theta - lat.L_sum * phib
            if prop == "theta":
                return "real", theta
            if prop == "theta_exc":
                return "real", theta_exc
            if prop == "phibulk":
                return "real", phib
            if prop in ("1st_M_phi_z", "2nd_M_phi_z", "fluctuations", "RMS"):
                # moments of the EXCESS profile over the FREE sites (ksam),
                # normalised by that free-site excess Gamma. A frozen
                # interior site (a frozen_range 1;1 wall, a frozen core)
                # holds no mobile density; counting it as -phib of
                # depleted volume, as Namics does (3e9eafd/7dfcb3c
                # segment.cpp, unmasked Moment / theta - volume*phibulk),
                # shifted <z> by the wall and could make the variance
                # negative -- a deliberate deviation (review 27 Oct 2026,
                # #39). The origin stays the box edge (the .pro x column);
                # theta_exc keeps the box convention. Gamma = theta_exc
                # minus the frozen sites' share, which is exactly 0.0 when
                # no interior site is frozen (ghost walls: bit-identical).
                gamma = theta_exc - lat.weighted_sum(
                    (s.phi - phib) * (1.0 - self.ksam))
                L_free = lat.L_sum - lat.weighted_sum(1.0 - self.ksam)
                # A uniform state has Gamma = round-off and the ratio an
                # O(box) number (Namics prints that garbage, dividing
                # whenever theta_exc != 0 exactly); report nan instead
                # when |Gamma| is round-off relative to the amount.
                # (review 7 Oct 2026, #62)
                if abs(gamma) <= 1e-10 * max(theta, L_free * phib):
                    return "real", float("nan")
                m1 = lat.moment(s.phi, phib, 1, weight=self.ksam) / gamma
                m2 = lat.moment(s.phi, phib, 2, weight=self.ksam) / gamma
                if prop == "1st_M_phi_z":
                    return "real", m1
                if prop == "2nd_M_phi_z":
                    return "real", m2
                if prop == "RMS":
                    # M2 < 0 (an excess that changes sign): no real RMS;
                    # Namics' pow(M2, 0.5) prints nan here too
                    return "real", np.sqrt(m2) if m2 >= 0 else float("nan")
                # a variance negative beyond round-off (a sign-changing
                # excess) has no real width: nan, like RMS. Namics clamps
                # it to 0, a plausible-looking width (review 27 Oct 2026,
                # #74); round-off below zero still prints 0
                fl = m2 - m1 * m1
                if fl < -1e-12 * max(abs(m2), m1 * m1, 1.0):
                    return "real", float("nan")
                return "real", float(np.sqrt(max(fl, 0.0)))
        # no match: the ONLY 'unknown' return (a gated, recognised column
        # returns (None, None) above)
        return "unknown", None

    def _full_potential(self, i):
        """The potential iteration species i actually feels, in kT: the
        exponent of its Boltzmann weight in compute_phis,
        v*w + valence*psi - v*eps*EE (w the per-site field, v the segment
        volume seg_size^3). This is what Namics' Seg->u holds after PutU
        and what `pro mon : X : u` / `u-<state>` print; the bare per-site
        field omits the electrostatic and Born parts (review finding 50,
        7 Oct 2026: counter-ions at a charged wall printed a repulsive u
        where they accumulate). Uncharged unit-size species: unchanged."""
        sp = self.it_species[i]
        s = sp.seg
        u_tot = s.size * self._last_u[i]
        if self.charged:
            if sp.valence != 0.0:
                u_tot = u_tot + sp.valence * self.psi
            u_tot = u_tot - s.size * s.epsilon * self.EE
        return u_tot

    def get_profile(self, key, name, prop):
        """Profile arrays for .pro output (interior incl. ghosts)."""
        if key == "mol" and name in self.molecules and prop == "phi":
            return self.molecules[name].phi
        if (key == "mol" and name in self.molecules
                and self.molecules[name].poly
                and re.fullmatch(r"phi-\d+", prop)):
            # per-length density of a polydisperse molecule (PySFBox
            # extension): phi-<n> = the profile of the total-length-n chains
            # only, one propagation in the converged field (see
            # Molecule.phi_of_length). n as in the .dist output; on a
            # monodisperse molecule the request falls through to NiN.
            return self.molecules[name].phi_of_length(int(prop[4:]))
        if key == "mol" and name in self.molecules and prop.startswith("phi_"):
            # per-monomer contribution to a molecule's density
            # (Namics underscore notation, e.g. mol : poly : phi_A). Zero
            # when the molecule contains no such segment; NiN if the mon
            # name is unknown.
            mon = prop[len("phi_"):]
            per = self.molecules[name].phi_per_seg
            if mon in per:
                return per[mon]
            if mon in self.segments:
                return np.zeros(self.lat.M)
            return None
        if key == "mon" and name in self.segments and prop == "phi":
            return self.segments[name].phi
        if key == "mon" and name in self.segments:
            # per-state profiles on the parent mon: phi-S / alpha-S / u-S
            # (hyphenated, like Namics segment.cpp:1869-1885; Namics' own
            # phi-<first state> output is broken by a profile-number
            # collision -- PySFBox emits the correct profile)
            s = self.segments[name]
            for st in s.states:
                if prop == f"phi-{st.name}":
                    return st.phi
                if prop == f"alpha-{st.name}":
                    return st.alpha_prof
                if prop == f"u-{st.name}":
                    for i, sp in enumerate(self.it_species):
                        if sp.state is st:
                            return self._full_potential(i)
        if key == "mon" and name in self.segments and prop == "u":
            for i, sp in enumerate(self.it_species):
                if sp.state is None and sp.name == name:
                    return self._full_potential(i)
            return None
        if key == "sys" and prop == "alpha":
            return self.alpha
        if key == "sys" and prop == "beta" and self.constraintfields:
            # the delta-constraint Lagrange field (PySFBox extension --
            # Namics does not expose it; nonzero only on delta_range sites)
            return self.beta
        if key == "sys" and self.free_poly_gated("sys", name, prop):
            self._free_poly_nin(f"sys : {prop}")
            return None
        if key == "sys" and prop == "free_energy_density":
            return self.free_energy_density()
        if key == "sys" and prop == "grand_potential_density":
            return self.grand_potential_density()
        if key == "sys" and self.charged and prop == "psi":
            return self.psi
        if key == "sys" and self.charged and prop == "q":
            return self.q
        if key == "sys" and self.charged and prop == "eps":
            return self.eps_prof            # local relative permittivity
        return None

    def fill_profile_bounds(self, key, name, prop, arr):
        """Return a copy of a .pro profile with its ghost layers filled the
        Namics way, for `output : pro : write_bounds : true`. POTENTIALS /
        intensive fields (psi, u, alpha, and per-state u-/alpha-) MIRROR
        regardless of the wall (Namics set_M_bounds: the wall condition is
        zero-field, not zero-value). DENSITIES (phi, q) use set_bounds:
        surface-zero at a solid wall, mirror at a mirror bound -- and a frozen
        segment sitting on that surface overrides its ghost to the wall
        density (1.0), reproducing e.g. the frozen S wall in silica.in."""
        lat = self.lat
        if key == "sys" and prop in ("free_energy_density",
                                     "grand_potential_density"):
            # INTEGRAND densities keep ZERO ghosts, as Namics writes them:
            # they are summed over the interior only, and a mirror-filled
            # ghost row made the written column no longer sum to Omega/F
            # (review 7 Oct 2026, #76)
            out = np.array(arr, dtype=float)
            out[~lat.interior] = 0.0
            return out
        if (prop in ("psi", "u", "alpha")
                or prop.startswith("u-") or prop.startswith("alpha-")):
            return lat.set_mirror_bounds(arr)
        lower = upper = None
        if key == "mon" and name in self.segments:
            seg = self.segments[name]
            if getattr(seg, "on_lower_surface", False):
                lower = 1.0
            if getattr(seg, "on_upper_surface", False):
                upper = 1.0
        return lat.set_bounds(arr, lower_value=lower, upper_value=upper)

    # ---- analytic initial guesses (cf. Namics system.cpp:399-427) ------------
    def initial_guess(self):
        """Analytic starting potentials from `sys : ... : initial_guess`
        (Namics System::PrepareForCalculations + Segment::PutAdsorptionGuess
        / PutMembranePotential). Returns a full potential vector x0, or None
        for previous_result/none. The runner applies this to the FIRST
        calculation only, exactly like Namics (start == 1, then the type
        resets to previous_result)."""
        kind = _sys_last(self.settings, "initial_guess")
        if kind in (None, "previous_result", "none"):
            return None
        if kind not in ("polymer_adsorption", "membrane", "micelle", "file"):
            raise NotImplementedError(
                f"sys : initial_guess : {kind} is not supported in PySFBox "
                "(supported: polymer_adsorption, membrane, micelle, file, "
                "previous_result, none); membrane_torus needs the C++ "
                "Namics")
        if kind == "file":
            return self._file_guess()
        if self.lat.gradients > 1:
            # the analytic adsorption/membrane guesses are 1-gradient; N-D
            # calculations cold-start (the runner still warm-starts scans).
            # Say so: a declared guess must never vanish silently (review
            # 6 Oct 2026, #34 -- an unknown kind used to be dropped here too)
            print(f"  note: initial_guess : {kind} is 1-gradient only; this "
                  "N-D calculation cold-starts")
            return None
        lat = self.lat
        U = np.zeros((len(self.it_species), lat.M))
        interior = np.zeros(lat.M, dtype=bool)
        interior[lat.iv] = True
        if kind == "polymer_adsorption":
            # u = -lambda*chi at sites adjacent to each solid's mask
            # (segment.cpp:1259-1291; lambda = 0.25 hexagonal, 1/6 else --
            # which is exactly the lattice lambda_1). NOTE: Namics
            # system.cpp:400-404 indexes Seg[i] with the FrozenList
            # POSITION (a latent bug: correct only when all frozen mons
            # are declared first); PySFBox deliberately uses the actual
            # frozen segments, so multi-wall guesses can differ from the
            # C++ when frozen mons are declared late -- ours is the intent.
            for fs in self.frozen:
                m = fs.phi                      # range mask incl. wall ghosts
                adj = np.zeros(lat.M, dtype=bool)
                adj[1:-1] = (m[:-2] > 0.5) | (m[2:] > 0.5)
                adj &= interior
                wall = _Species(fs)
                for j, sp in enumerate(self.it_species):
                    chi = _species_chi(sp, wall)
                    if chi != 0.0:
                        U[j][adj] = -lat.lam * chi
        elif kind in ("membrane", "micelle"):
            # u = -log(1.8) on the first 4*fjc interior layers for segments
            # that repel the solvent (chi > 0.8), cf. segment.cpp:1344
            solv = self.solvent.seq[0]
            found = False
            for j, sp in enumerate(self.it_species):
                if sp.seg.chi_with(solv) > 0.8:
                    found = True
                    U[j][lat.fjc: lat.fjc + 4 * lat.fjc] = -np.log(1.8)
            if not found:
                print("  note: no 'solvo'phobic segment found; the "
                      f"{kind} initial guess may not help (as in Namics)")
        # pad with zeros for the trailing psi block (charged systems), else
        # solve() silently rejects the guess by size (latent bug, fixed
        # 21 Jul 2026 in lockstep with the dev tree)
        x0 = (U * self._it_q[:, None]).ravel()      # x = v * w
        return np.concatenate([x0, np.zeros(self.n_var() - x0.size)])

    # ---- file-based initial guess (sys : initial_guess : file) --------------
    # Reconstructs a seed from an external phi(z) profile instead of copying
    # raw potentials: since the SCF theory is self-consistent, u_int follows
    # from phi via _chi_u_int (pure local chi algebra, no propagators),
    # alpha from one monomeric reference column in closed form
    # (_guess_alpha) and psi from phi via a one-time linear Poisson
    # pre-solve (the charge density q(z) is itself a local function of phi;
    # _psi_residual is affine in psi once q/eps are fixed). All of it uses
    # the TARGET system's own chi/valence/bulk parameters -- only the phi
    # SHAPE is borrowed from the source, so a source run with different
    # chi/reservoir parameters cannot leave a stale potential behind
    # (unlike copying u directly would).
    def _file_guess(self):
        """`sys : initial_guess : file` + `guess_inputfile : <path>`: read
        the .pro, check that it is THIS grid, and reconstruct the full
        iteration state from its phi columns (and its sys beta column under
        a delta constraint). LIMITATION: same grid only -- n_layers /
        FJC_choices / offset_first_layer must match exactly (all three
        round-trip through the physical coordinate column, which includes
        the offset); GEOMETRY is NOT checked (a flat and a spherical
        profile at the same layer count are indistinguishable in the
        file)."""
        lat = self.lat
        path = None
        for _, params in get_blocks(self.settings, "sys"):
            path = last(params, "guess_inputfile", path)
        if path is None:
            raise ValueError(
                "sys : initial_guess : file needs 'guess_inputfile : "
                "<path>'")
        if not os.path.isabs(path) and self.base_dir:
            path = os.path.join(self.base_dir, path)
        coord, cols = read_pro(path)
        if lat.gradients > 1:
            # the file's coordinate columns must be this lattice's interior
            # cell centres in C order (what the N-D writer writes); same
            # dims/geometry required
            want = np.stack([np.broadcast_to(lat._axis_geom(a)[2],
                                             lat.pdims)[lat.iv].ravel()
                             for a in range(lat.gradients)], axis=1)
            if (coord.ndim != 2 or coord.shape != want.shape
                    or not np.allclose(coord, want)):
                raise ValueError(
                    f"guess_inputfile '{path}': grid does not match "
                    f"this {lat.gradients}-gradient calculation "
                    f"({coord.shape[0]} rows x "
                    f"{coord.shape[1] if coord.ndim == 2 else 1} "
                    f"coordinates vs {want.shape[0]} interior cells x "
                    f"{want.shape[1]}; same n_layers_* and geometry "
                    "required)")
        elif (coord.ndim != 1 or coord.size != lat.MX
                or not np.allclose(coord, lat.z_phys + lat.offset)):
            extra = ""
            if coord.ndim == 1 and coord.size == lat.MX + 2 * lat.fjc:
                # exactly the ghost rows on each side: the source was
                # written with `output : pro : write_bounds : true`, which
                # is a FORMAT difference, not a grid difference
                extra = (" -- the row count matches this grid plus its "
                         "ghost layers, so the source was almost certainly "
                         "written with 'output : pro : write_bounds : "
                         "true'; rewrite it with write_bounds false (the "
                         "guess wants interior sites only)")
            elif (coord.ndim == 1 and coord.size == lat.MX
                    and np.allclose(np.diff(coord), np.diff(lat.z_phys))):
                # same spacing/row count but shifted: an offset_first_layer
                # mismatch
                extra = (" -- the coordinate spacing matches but the "
                         "origin is shifted by "
                         f"{coord[0] - lat.z_phys[0] - lat.offset:g}: the "
                         "source's offset_first_layer differs from this "
                         "calculation's; re-run the source with a matching "
                         "offset")
            raise ValueError(
                f"guess_inputfile '{path}': grid does not match this "
                f"calculation ({coord.shape[0]} profile rows vs {lat.MX} "
                "interior sites; the same refined grid -- n_layers * fjc "
                "rows, same FJC_choices/offset_first_layer required for "
                "now; geometry is not checked here -- make sure it matches "
                f"too){extra}")
        phi_by_name = {}
        beta_col = None
        for label, arr in cols.items():
            parts = label.split(":", 2)
            if len(parts) != 3:
                continue
            k, name, prop = parts
            if k == "sys" and prop == "beta":
                beta_col = arr          # converged delta-constraint field
                continue
            if k != "mon":
                continue
            if prop == "phi":
                phi_by_name[name] = arr
            elif prop.startswith("phi-"):
                phi_by_name[prop[4:]] = arr
        return self._seed_from_phi(phi_by_name, beta_col=beta_col,
                                   source=path)

    def _seed_from_phi(self, phi_by_name, beta_col=None, source=None):
        """The full iteration state x0 reconstructed from per-species phi
        profiles {name: interior array}: u by chi inversion against ONE
        reference bulk, alpha from a monomeric column, psi by the linear
        Poisson pre-solve, beta from the file's column. Returns None (a
        real cold start) when no column matches."""
        lat = self.lat
        matched = self._apply_phi_seed(phi_by_name)
        if not matched:
            # Actually cold-start (return None), rather than build a seed
            # from all-zero densities: with every it_seg phi at 0 the
            # reconstruction is NOT the u = 0 cold field it looks like --
            # FROZEN walls keep their mask-derived phi, so _chi_u_int still
            # emits the wall's chi coupling (max|x0| = 5 on the chi_Si = -6
            # wall of guess_from_pro.in) and, on a charged system,
            # _presolve_psi would solve Poisson on the wall charge alone.
            # That is a fabricated field, not a warm start.
            print(f"  warning: no matching mon-level phi columns found "
                  f"in {source}; need 'mon : * : phi' (+ 'mon : <name> : "
                  "phi-<state>' per state); cold-starting instead")
            return None
        missing = [sp.name for sp in self.it_species
                   if sp.name not in matched]
        phitot = sum((s.phi for s in self.segments.values()),
                     np.zeros(lat.M))
        # ONE reference bulk for the chi part and alpha. With a FLOATING
        # restricted molecule (implied bulk unknown before a propagation),
        # self.phibulk_seg is stale here (0 for the restricted molecule's
        # segments, the solvent's fill-up ~1), while _guess_alpha takes the
        # bulk from the file's far-field site. The mismatch put a
        # species-dependent constant c_i = sum_p chi_ip (phi_p^far -
        # phi_p^stale) on every row, amplified N-fold by long chains
        # (two-phase box, chi_AW = chi_BW = 0.5, N 1000/2000: seed max|g|
        # 1.6 -> 8e-8 with the converged .pro of the same system).
        # Reference every partner to the same far-field site instead (x = 0
        # there on every row), except frozen walls and segments of
        # pinned/grafted molecules, whose stale bulk (0 for the grafted
        # part) is exact. Without a floating restricted molecule the
        # declared bulks are exact: unchanged.
        pbulk = None
        if any(m.freedom == "restricted" and not m.has_pinned
               for m in self.molecules.values()):
            z_far = int(np.flatnonzero(
                np.asarray(lat.interior, dtype=bool).ravel())[-1])
            grafted = {s.name for m in self.molecules.values()
                       if m.has_pinned for s in m.seq}
            pbulk = {}
            for p in self.partners:
                pb = self.phibulk_seg.get(p.seg.name, 0.0) * p.alphabulk
                if (p.seg.freedom != "frozen"
                        and p.seg.name not in grafted
                        and p.phi[z_far] > 0):
                    pb = float(p.phi[z_far])
                pbulk[p.name] = pb
        U = self._chi_u_int(phitot, pbulk=pbulk)
        psi = self._presolve_psi(phitot) if self.charged else None
        beta_full = None
        beta_note = None
        if self.constraintfields:
            if beta_col is not None:
                # the delta constraint's Lagrange field beta(z): the source
                # .pro carries it (pro : sys : <name> : beta); without it
                # the beta block cold-starts at 0 against an active pin
                beta_full = self._full_from_interior(beta_col)
                beta_note = "beta (the file's sys:beta column)"
            else:
                beta_note = ("beta NOT seeded (no sys:beta column against "
                             "an active delta constraint -- cold-starts "
                             "at 0)")
        elif beta_col is not None:
            beta_note = ("the file's sys:beta column ignored (this system "
                         "has no delta constraint)")
        alpha, alpha_ref = self._guess_alpha(U, matched, psi=psi,
                                             beta=beta_full)
        if alpha is not None:
            U = U + alpha
        # report WHICH iteration fields the seed reconstructs, not only
        # which phi columns matched
        fields = [f"u ({len(matched)} species, chi inversion)"]
        fields.append(f"alpha (closed form via {alpha_ref})"
                      if alpha is not None else
                      "alpha NOT reconstructed (no monomeric reference "
                      "column; kept at 0)")
        if self.charged:
            fields.append("psi (direct linear Poisson pre-solve)"
                          if lat.M <= 4096 else
                          "psi (Jacobi best-effort pre-solve)")
        if beta_note:
            fields.append(beta_note)
        note = f"  note: initial_guess : file matched phi for {matched}"
        if missing:
            note += f"; zero-seeded {missing}"
        note += "; seeded fields: " + ", ".join(fields)
        print(note)
        blocks = [(U * self._it_q[:, None]).ravel()]   # x = v * w
        if self.charged:
            blocks.append(psi)
        if beta_full is not None:
            blocks.append(beta_full)
        x0 = np.concatenate(blocks)
        return np.concatenate([x0, np.zeros(self.n_var() - x0.size)])

    def _apply_phi_seed(self, phi_by_name):
        """Set every it_seg's (and its states') .phi from an external
        profile dict {species_name: interior array} (interior sites only,
        as read from a .pro -- the same convention every other stored .phi
        follows: ghost entries are left at 0, since the RAW .phi is only
        ever consumed either summed into phitot or through side_phi, which
        overwrites the ghosts with the real boundary condition via
        set_bounds). Species not present seed at zero (cold) -- frozen
        segments already carry their own deterministic .phi from the range
        mask and are untouched. Returns the list of species names actually
        found in phi_by_name; when NOTHING matches it returns [] WITHOUT
        touching a single stored profile, so the caller's cold-start
        fallback really is cold (the System is left exactly as built)."""
        lat = self.lat

        def species_names(s):
            return [st.name for st in s.states] if s.states else [s.name]

        matched = [n for s in self.it_segs for n in species_names(s)
                   if n in phi_by_name]
        if not matched:
            return matched
        full = self._full_from_interior
        for s in self.it_segs:
            if s.states:
                for st in s.states:
                    st.phi = (full(phi_by_name[st.name])
                              if st.name in phi_by_name
                              else np.zeros(lat.M))
                s.phi = sum((st.phi for st in s.states), np.zeros(lat.M))
            else:
                s.phi = (full(phi_by_name[s.name])
                         if s.name in phi_by_name else np.zeros(lat.M))
        return matched

    def _full_from_interior(self, arr):
        """Scatter an interior-cells array (a .pro column) into a padded
        flat array of the lattice (ghosts at 0): 1-gradient via lat.iv,
        N-D via the padded/interior shapes (C order, as the N-D writer)."""
        lat = self.lat
        f = np.zeros(lat.M)
        if getattr(lat, "gradients", 1) > 1:
            f.reshape(lat.pdims)[lat.iv] = np.asarray(arr).reshape(lat.dims)
        else:
            f[lat.iv] = arr
        return f

    def _guess_alpha(self, U, matched, psi=None, beta=None):
        """Reconstruct the incompressibility field alpha(z) for the
        file-based initial guess. At any converged state the residual gives
        x_i = u_int_i + alpha for EVERY iteration species (alpha is the
        species-mean residual() eliminates analytically), and for a
        MONOMERIC molecule the propagator inverts in closed form:

            phi_s = phibulk * alphabulk_s
                    * exp(-(size*x_i + v_s*psi - size*eps*EE)) [* delta fac]

        so one monomeric reference column yields alpha = x_ref - u_int_ref
        pointwise -- no propagators, same spirit as _chi_u_int and
        _presolve_psi. Without this the seed carries alpha := 0, the
        dominant seed error on a sharp interface (long chains amplify the
        missing pressure field into interface displacement). Preference:
        the solvent first (present in every system, phi > 0 everywhere),
        then any other single-segment molecule with nonzero bulk fraction;
        within a multistate segment, neutral states first (no psi term).
        A z-CONSTANT error (e.g. a stale phibulk) cancels in u - u_int
        (the species-mean elimination) but NOT in the seed's densities:
        free and solvent molecules scale with exp(-c) while a restricted
        molecule (normalised by theta/GN) does not, so 1/phi_T - 1 carries
        it. The stale case is exactly a FLOATING restricted molecule (its
        implied bulk is unknown before a propagation, so the solvent's
        fill-up bulk is stale too): there the reference bulk is taken from
        the file's FAR-FIELD site -- the source run's own bulk, the site
        _presolve_psi gauge-pins. With declared bulks only, the declared
        value is exact and is kept. Returns (alpha, reference_note), or
        (None, None) when no monomeric reference matched a column (the
        seed then keeps alpha := 0)."""
        lat = self.lat
        interior = np.asarray(lat.interior, dtype=bool).ravel().copy()
        floating = any(m.freedom == "restricted" and not m.has_pinned
                       for m in self.molecules.values())
        z_far = int(np.flatnonzero(interior)[-1])
        if psi is not None and self.fixedPsi0:
            # effective psi (psi0 at the electrode), as in residual()
            psi = np.where(self.psiMask, self.psi0_profile, psi)
        EE = (self._field_energy(lat.set_mirror_bounds(psi))
              if psi is not None else None)
        idx = {sp.name: i for i, sp in enumerate(self.it_species)}
        mols = [self.solvent] + [m for m in self.molecules.values()
                                 if m is not self.solvent]
        for m in mols:
            if m is None or m.N != 1 or not (m.phibulk > 0):
                continue
            s = m.seq[0]
            # no gmask screen: at gmask = 0 sites (frozen walls, ranges)
            # phi = 0, and the phi > 0 guard below excludes them -- the
            # closed form is exact wherever the reference has density
            specs = (sorted(s.states, key=lambda st: abs(st.valence))
                     if s.states else [s])
            for sp in specs:
                if sp.name not in matched or sp.name not in idx:
                    continue
                phi = sp.phi
                ok = interior & (phi > 0)
                if not ok.any():
                    continue
                ab = getattr(sp, "alphabulk", 1.0)
                phib = m.phibulk * ab
                ref = sp.name
                if floating and phi[z_far] > 0:
                    phib = float(phi[z_far])
                    ref = f"{sp.name}, bulk from the far-field site"
                u_tot = np.zeros(lat.M)
                u_tot[ok] = -np.log(phi[ok] / phib)
                if beta is not None and self.constraintfields:
                    # a delta molecule's G1 carries exp(sgn*size*beta)
                    # (compute_phis); invert it at the mask sites
                    molA, molB = self.delta_molecules
                    sgn = (-1.0 if m is molA
                           else 1.0 if m is molB else 0.0)
                    if sgn:
                        u_tot[ok] += sgn * s.size * beta[ok]
                x_ref = u_tot
                if psi is not None:
                    v = float(getattr(sp, "valence", 0.0) or 0.0)
                    if v:
                        x_ref[ok] -= v * psi[ok]
                    x_ref[ok] += s.size * s.epsilon * EE[ok]
                x_ref = x_ref / s.size
                return np.where(ok, x_ref - U[idx[sp.name]], 0.0), ref
        return None, None

    def _presolve_psi(self, phitot, sweeps=500, tol=1e-10):
        """One-time linear pre-solve of psi(z) at a FIXED charge density
        (from segments'/states' already-set .phi, via self._electrostatics
        inside _psi_residual). Poisson at fixed q/eps is LINEAR, so
        _psi_residual is affine in psi and the seed solves it DIRECTLY: one
        residual evaluation per site builds the Jacobian columns exactly
        (the operator is local), one np.linalg.solve finishes. (A Jacobi
        form psi <- psi - g needs O(M^2) sweeps to move information across
        the grid; a 500-sweep cap left a 1000-site grid's psi essentially
        unsolved.) Rows with no psi coupling (ghosts) are excluded; the
        residual never reads their x entries (mirror bounds), so the
        subset solve is exact. Beyond the dense guard (M > 4096) a Jacobi
        fallback keeps a budget that scales with M -- best-effort: the SCF
        residual re-solves psi self-consistently regardless."""
        lat = self.lat
        M = lat.M

        def g_of(p):
            return self._psi_residual(p, lat.set_mirror_bounds(p), phitot)

        g0 = g_of(np.zeros(M))
        if M <= 4096:
            A = np.empty((M, M))
            e = np.zeros(M)
            for j in range(M):
                e[j] = 1.0
                A[:, j] = g_of(e) - g0
                e[j] = 0.0
            live = np.nonzero(np.abs(A).sum(axis=1) > 0)[0]
            psi = np.zeros(M)
            if live.size:
                Al = A[np.ix_(live, live)]
                bl = -g0[live].copy()
                # psi ghosts are ALWAYS mirror (zero flux), so without an
                # electrode the operator is pure-Neumann and has a CONSTANT
                # null space -- np.linalg.solve on the singular matrix
                # returns the right shape polluted by an arbitrary (huge)
                # offset, which the charged weights exp(-v*psi) turn into
                # garbage. Gauge-fix by pinning the far-field site to 0,
                # the SCF's own bulk-reference gauge. Electrode systems
                # (fixedPsi0) have anchored unit-diagonal rows, no null
                # space, and skip this.
                if np.abs(Al @ np.ones(live.size)).max() < 1e-10:
                    Al[-1, :] = 0.0
                    Al[-1, -1] = 1.0
                    bl[-1] = 0.0
                psi[live] = np.linalg.solve(Al, bl)
            return psi
        psi = np.zeros(M)
        for _ in range(max(sweeps, 50 * M)):
            g = g_of(psi)
            psi_new = psi - g
            if np.abs(psi_new - psi).max() < tol:
                return psi_new
            psi = psi_new
        return psi

    # ---- solver --------------------------------------------------------------
    # the dense pseudohessian stores n^2 Hessian factors and pays O(n^2) work
    # per secant update, so it is the primary only below this many variables
    # (n_it_species * M); above it Anderson is the primary of the default
    # cascade (`method : jfnk` runs the matrix-free Newton-Krylov at any n).
    NEWTON_MAX_VARS = 4000

    # the solver names System.solve accepts (runner._newton_options maps
    # the .in spellings onto them)
    NEWTON_METHODS = (None, "pseudohessian", "hessian", "anderson", "newton",
                      "jfnk", "jfnk-warm")

    def solve(self, x0=None, tolerance=1e-7, iterationlimit=1000,
              deltamax=0.1, m_anderson=8, warmup=200, verbose=False,
              method="pseudohessian", engine=None, warm_start=False,
              jfnk_maxit=None, jfnk_precond=None, krylov_tol=None,
              krylov_restart=None):
        """Namics-style solver cascade. With the default method (pseudohessian,
        the Namics default) and a problem small enough for its dense Hessian
        (n_var <= NEWTON_MAX_VARS), the translated Namics pseudohessian
        quasi-Newton (sfnewton.py) runs as the PRIMARY solver, from the
        warm-start guess or from zeros -- exactly like Namics, and typically in
        Namics-like iteration counts. Anderson-accelerated Picard (with a
        damped-Picard warmup on cold starts) is the fallback, and remains the
        primary for large problems and for `method : anderson`.
        Final rescue stages handle the stiffest cases: an extended-budget
        pseudohessian from the original guess, a one-shot full-Hessian
        anchor, and a Newton polish of a near-converged stall.

        SIZED systems (any `seg_size` != 1) get one more stage after the
        pseudohessian: a dense finite-difference Newton (densenewton.py).
        The per-site chi of a small solvent is chi'/v, the polymer ->
        solvent Jacobian block then carries entries of order 10-50, and
        the identity-started pseudohessian stalls in collapsed states.

        Opt-in methods (PySFBox extensions, not in Namics), all ROOT
        FINDERS -- they do not branch-follow like the pseudohessian -- and
        all backed by the cascade above, so a stall is never worse than the
        default:
        - `method : newton`: the dense FD-Jacobian Levenberg-Marquardt
          Newton as the primary (n_var <= densenewton.DENSE_MAX_VARS; above
          that a note and the default cascade).
        - `method : jfnk`: the matrix-free Jacobian-free Newton-Krylov
          (newtonkrylov.py) as the primary of EVERY solve.
        - `method : jfnk-warm`: JFNK only when `warm_start=True` (the runner
          sets it for continuation steps: later starts, var-scan steps,
          search probes); cold/first solves keep the branch-following
          pseudohessian. Warm continuation starts inside the target basin,
          which defuses most of the branch-hop risk; a LARGE jolt between
          starts in a multi-solution landscape can still hop.

        `jfnk_maxit` (`newton : jfnk_maxit`) is the JFNK Newton-step budget
        (default max(60, iterationlimit // 20)); `jfnk_precond : local`
        right-preconditions the Krylov solves (System._local_precond);
        `krylov_tol` / `krylov_restart` set the GMRES forcing term and
        restart length (defaults 0.1, or 0.01 with the preconditioner, and
        min(150, max(30, n // 100))). A looser forcing term changes the
        Newton path, never the acceptance test (max|g| <= tolerance on the
        same residual). A krylov value that no JFNK stage used prints a note
        once per input file (not on the cold first solve of
        `method : jfnk-warm`, which runs the pseudohessian by design).

        `engine` is accepted but ignored: PySFBox runs on pure NumPy (the
        runner notes a non-NumPy engine)."""
        n = self.n_var()
        x0 = None if (x0 is None or x0.size != n) else x0
        if method not in self.NEWTON_METHODS:
            # the runner normalises the .in names; a direct call with a
            # typo would otherwise run a different stage without a word
            raise ValueError(
                f"System.solve: unknown method {method!r}; the names are "
                + ", ".join(repr(k) for k in self.NEWTON_METHODS[1:]))
        # method:hessian = Namics' full-Hessian mode (recomputed every
        # iteration; solve_scf.cpp:195), using the finite-difference
        # numhessian -- expensive beyond a few hundred variables.
        full_h = (method == "hessian")
        # JFNK as the primary: always under `method : jfnk`, on warm
        # continuation solves only under `jfnk-warm`. NOTE: an automatic
        # cold-start JFNK path was tried in the development tree and
        # reverted -- a cold first solve of a MULTI-solution problem can
        # land JFNK on a different valid fixed point than the
        # pseudohessian/Namics, and there is no cheap a-priori test for
        # multi-solution. Once a ladder switches to JFNK it should STAY on
        # it: handing a JFNK-converged state back to the pseudohessian cost
        # 27k iterations (vs 11k along the all-pseudohessian path) on a
        # stiff charged ladder.
        explicit_jfnk = (method == "jfnk"
                         or (method == "jfnk-warm" and warm_start))
        ph_primary = (method in (None, "pseudohessian", "hessian", "jfnk",
                                 "jfnk-warm")
                      and n <= self.NEWTON_MAX_VARS)
        it = 0
        x, err, ok = np.zeros(n), np.inf, False
        # sized (seg_size != b) systems: see the docstring; they get the
        # dense-Newton rescue stage (0a) below
        sized = any(s.size != 1.0 for s in self.segments.values())
        # True once the dense Newton has run in this solve: the sized
        # rescue (0a) is then not repeated, and the sized error advice does
        # not send the user to `method : newton`
        dense_ran = False
        if method == "newton" and n > _DENSE_NEWTON_MAX_VARS:
            # no dense stage above the FD-Jacobian cap: the default cascade
            ph_primary = n <= self.NEWTON_MAX_VARS
            if "dense_newton_skipped" not in _WARN_NOTES:
                _WARN_NOTES.add("dense_newton_skipped")
                progress.clear()
                print(f"  note: method : newton skipped: {n} variables "
                      f"exceed the dense Newton's FD-Jacobian cap "
                      f"{_DENSE_NEWTON_MAX_VARS}; using the default solver "
                      f"cascade. Note printed once per input file")
        elif method == "newton":
            # opt-in dense FD-Jacobian Levenberg-Marquardt Newton. A root
            # finder; a stall (or a propagator death) falls through to the
            # cascade below.
            dense_ran = True
            try:
                x, it, err, ok = self._solve_dense_newton(
                    x0, tolerance, iterationlimit, deltamax, verbose)
            except (FloatingPointError, np.linalg.LinAlgError):
                pass                          # fall through to the cascade
            ph_primary = n <= self.NEWTON_MAX_VARS
            if not ok and verbose:
                print(f"    dense Newton stalled at max|g| = {err:.2e}; "
                      f"standard cascade fallback")
        # GMRES restart length, scaled with n (an ill-conditioned 11k-var
        # composition jolt wasted ~400 matvecs per Newton step across
        # restart cycles at restart 30: 147 s, vs 23 s at restart 100).
        # Well-conditioned solves exit GMRES long before the restart cap,
        # so a longer restart only costs memory.
        kry_restart = min(150, max(30, n // 100))
        if krylov_restart is not None:
            kry_restart = int(krylov_restart)
        # JFNK Newton-step budget: `newton : jfnk_maxit` when given, else
        # iterationlimit // 20 (at least 60). A hard default cap is not
        # used: on stiff nucleation starts the JFNK stage is the stage that
        # converges the problem and may need a few hundred Newton steps.
        jmaxit = (int(jfnk_maxit) if jfnk_maxit
                  else max(60, int(iterationlimit) // 20))
        # optional physics preconditioner for the JFNK Krylov solves
        jfnk_pc, jfnk_ktol = None, 0.1
        if jfnk_precond == "local":
            # a preconditioned Krylov solve is cheap (~18 matvecs per Newton
            # step on a sized brush vs 45-550 bare), so a 10x tighter
            # forcing term pays: better Newton directions, fewer damped steps
            jfnk_pc, jfnk_ktol = self._local_precond, 0.01
        elif jfnk_precond not in (None, "none", "off", "false"):
            raise ValueError(f"newton : jfnk_precond : {jfnk_precond} -- "
                             "use 'local' (or leave it out)")
        if krylov_tol is not None:
            # an explicit forcing term wins over both defaults
            jfnk_ktol = float(krylov_tol)
        if explicit_jfnk and not ok:
            # opt-in matrix-free Newton-Krylov primary. A stall or a
            # propagator death falls through to the pseudohessian + Anderson
            # cascade below, so it is never worse than the default.
            from . import newtonkrylov
            try:
                xk, itk, errk, okk = newtonkrylov.solve_jfnk(
                    self.residual, x0 if x0 is not None else np.zeros(n),
                    tolerance, maxit=jmaxit, restart=kry_restart,
                    verbose=verbose, precond=jfnk_pc, krylov_tol=jfnk_ktol)
                it += itk
                if okk or errk < err:
                    x, err, ok = xk, errk, okk
            except FloatingPointError:
                pass                          # fall through to the pseudohessian
            if not ok and sized and jfnk_pc is None:
                _sized_solver_hint(err, explicit_jfnk)
        elif (krylov_tol is not None or krylov_restart is not None) \
                and not (method == "jfnk-warm" and not warm_start):
            # a cold jfnk-warm solve runs the pseudohessian by design; the
            # krylov options are for the warm steps that follow (no note)
            if "krylov_unused" not in _WARN_NOTES:
                _WARN_NOTES.add("krylov_unused")
                print("  note: newton : krylov_tol / krylov_restart was NOT "
                      "used: no JFNK stage ran in this solve; the result is "
                      "the one without it. The options apply only to "
                      "method : jfnk and to the warm steps of "
                      "method : jfnk-warm")
        if ph_primary and not ok:
            # (0) pseudohessian primary, Namics budget semantics. A wild first
            # step can kill the propagator (full underflow raises
            # FloatingPointError in compute_phi); treat that as a failed stage
            # and fall through to Anderson instead of aborting.
            try:
                xp, itp, errp, okp = self._solve_pseudohessian(
                    x0, tolerance, iterationlimit, deltamax, verbose=verbose,
                    full_hessian=full_h)
                it += itp
                if okp or errp < err:
                    x, err, ok = xp, errp, okp
            except FloatingPointError:
                pass
        if (not ok and sized and not dense_ran
                and n <= _DENSE_NEWTON_MAX_VARS):
            # (0a) sized-system rescue: dense FD-Jacobian Newton from the
            # ORIGINAL guess (the same lesson as stage (2) below: a stalled
            # stage drifts out of the basin), with the stall iterate as an
            # alternative start that is taken only when it is much better.
            if verbose:
                print(f"    pseudohessian stalled at max|g| = {err:.2e} on "
                      f"a sized (seg_size) system; dense Newton rescue")
            dense_ran = True
            try:
                xd, itd, errd, okd = self._solve_dense_newton(
                    x0, tolerance, iterationlimit, deltamax, verbose,
                    x_alt=x if np.isfinite(err) else None)
                it += itd
                if okd or errd < err:
                    x, err, ok = xd, errd, okd
            except (FloatingPointError, np.linalg.LinAlgError):
                pass                          # keep the best iterate so far
        if not ok:
            # (1) Anderson(+warmup on cold starts): the fallback -- and the
            # primary for large n_var or `method : anderson`.
            if ph_primary and verbose:
                print(f"    pseudohessian stalled at max|g| = {err:.2e}; "
                      f"Anderson fallback")
            # a propagator death (FloatingPointError) falls through to the
            # stages below like everywhere else in the cascade
            try:
                xa, ita, erra, oka = self._solve_anderson(
                    x0, tolerance, iterationlimit, deltamax, m_anderson,
                    warmup, verbose)
                it += ita
                if oka or erra < err:
                    x, err, ok = xa, erra, oka
            except FloatingPointError:
                pass                          # keep the best iterate so far
        if not ok and n <= self.NEWTON_MAX_VARS:
            # (2) extended-budget pseudohessian from the ORIGINAL guess (the
            # warm-start solution, or cold) -- it is a better basin than the
            # iterate a stalled stage drifted to. Skipped when stage (0) already
            # ran from the same guess with at least this budget.
            budget = max(int(iterationlimit), 3000)
            if not ph_primary or budget > int(iterationlimit):
                if verbose:
                    print(f"    stalled at max|g| = {err:.2e}; extended "
                          f"pseudohessian rescue")
                try:
                    xn, itn, errn, okn = self._solve_pseudohessian(
                        x0, tolerance, budget, deltamax, anchor_full=False,
                        verbose=verbose)
                    it += itn
                    if okn or errn < err:
                        x, err, ok = xn, errn, okn
                except FloatingPointError:
                    pass                      # keep the best iterate so far
            # (3) if the residual is small but not converged, anchor with the
            # full numerical Hessian (once) from there and continue with secant
            # updates. Gated on a small residual (cf. Namics'
            # minAccuracyForHessian: the full Newton step blows up when the
            # Jacobian is near-singular far from the solution) and on n_var
            # (numhessian costs n_var+1 residual evaluations).
            if not ok and err < 0.5 and n <= 1000:
                try:
                    xf, itf, errf, okf = self._solve_pseudohessian(
                        x, tolerance, budget, deltamax, anchor_full=True,
                        verbose=verbose)
                    it += itf
                    if okf or errf < err:
                        x, err, ok = xf, errf, okf
                except FloatingPointError:
                    pass                      # keep the best iterate so far
            # (3) plain-Newton polish of a near-converged stall: a soft mode
            # (a free-floating lamella's lattice-pinned translation) defeats
            # the merit-function line searches above; see _newton_polish
            if not ok and err < POLISH_MAX_ERR and n <= 1000:
                try:
                    xq, itq, errq, okq = self._newton_polish(
                        x, tolerance, verbose=verbose)
                    it += itq
                    if okq or errq < err:
                        x, err, ok = xq, errq, okq
                except (FloatingPointError, np.linalg.LinAlgError):
                    pass                      # keep the best iterate so far
        # sync all observables (phi, alpha, GN, ...) to the returned x
        g = self.residual(x)
        self.iterations, self.residual_norm = it, err
        self._last_u = self.unpack(x) / self._it_q[:, None]   # per-site w
        progress.clear()
        if ok:
            self._check_bulk_signs()
            self._audit_solution(g)
        if not ok:
            advice = "try a smaller deltamax"
            if sized and jfnk_pc is None:
                advice += ("; on this sized (seg_size) system first try "
                           + _sized_solver_fix(
                               explicit_jfnk, offer_newton=not dense_ran
                               and n <= _DENSE_NEWTON_MAX_VARS))
            raise RuntimeError(
                f"no convergence in {it} iterations (max|g| = {err:.2e}); "
                f"{advice}")
        return x, it, err

    def _check_bulk_signs(self):
        """Refuse a converged state whose bulk needs a NEGATIVE amount of
        the solvent or the neutralizer -- the two fractions _update_bulk
        sets by closure. A negative neutralizer gets zero density
        (lnC = -inf) while the electroneutrality bookkeeping still counts
        it, so the far field silently drifts to a different reservoir
        (review 6 Oct 2026, #29; Namics warns, system.cpp:2582)."""
        if self.solvent.phibulk < 0:
            # cf. Namics' refusal (system.cpp:2604): the constrained amounts
            # imply more material than an equilibrium bulk can hold
            raise RuntimeError(
                f"converged to a state with negative solvent bulk fraction "
                f"({self.solvent.phibulk:.3e}); the restricted theta values "
                f"exceed what the box can hold in equilibrium")
        nm = self.neutralizer
        if nm is not None and nm.phibulk < -1e-12:
            raise RuntimeError(
                f"the bulk needs a NEGATIVE amount of the neutralizer "
                f"{nm.name} (phibulk {nm.phibulk:.3e}): the other bulk "
                "charges already carry its sign. Choose a neutralizer of "
                "the opposite charge, or add salt")

    def _audit_solution(self, g=None):
        """The POST-SOLVE INPUT AUDIT (Invariant 2): a converged residual
        proves the field equations hold; this checks that the state that
        is about to be written out also carries out what the input asked
        for. Called on every accepted state (the cascade's converged exit)
        and raises an InputAuditError (MassAccountingError for the amount
        checks) that the runner's retry handlers re-raise.

        `g` is the residual vector AT THE STORED STATE (the call that synced
        the densities); with it the two residual-bounded checks run, against
        RIGOROUS bounds derived from g itself (no tolerance fudge: a
        violation is an accounting disagreement, not a loose solve). Without
        it (unit use) only the amount and bulk checks run. Every check is a
        sum over profiles that already exist: no propagation, no residual
        evaluation.

        What is checked, and why each is NOT implied by the residual
        (requirements the residual DOES imply are not re-checked):
          amounts       restricted theta; each segment type's share
                        theta*n_t/N; each quenched graft site's share
                        theta*L_s/sum L -- the composition law makes these
                        exact for ANY field, the residual never sees them
                        (alpha absorbs a lost density)
          bulk          sum of the per-segment bulk split = 1; bulk
                        electroneutrality when a neutralizer is declared;
                        the declared bulk reaction equilibria -- three
                        closed forms the residual consumes but never tests
          incompress.   sum over MOLECULES (+ frozen) phi = 1 on every free
                        site, |1/phi_T - 1| <= max|g|/k -- the residual
                        implies it for ITS phi_T (the segment sums); this
                        tests the molecule-level densities the output layer
                        prints against it
          Gauss         the box incl. electrode charge is neutral to the
                        bound the free Poisson rows imply -- holds only if
                        the discrete Poisson stencil is flux-conservative
                        (telescoping faces), which the residual cannot see
          positivity    every molecule's phi >= 0 on the free sites --
                        automatic for a non-negative stencil; the refined
                        cylinder's axis row at offset 0 (FJC_choices >= 11)
                        is the one negative weight Lattice1D accepts
        """
        self._audit_amounts()
        self._audit_bulk()
        self._audit_positivity()
        if g is not None:
            S, M = len(self.it_species), self.lat.M
            g = np.asarray(g, dtype=float)
            self._audit_incompressibility(g[:S * M])
            if self.charged:
                self._audit_gauss(g[S * M:(S + 1) * M])

    def _audit_fail(self, check, text, cls=None):
        progress.clear()
        raise (cls or InputAuditError)(f"input audit [{check}]: {text}")

    def _audit_amounts(self):
        """Restricted amounts (part of _audit_solution). The composition
        law normalises a restricted molecule to theta EXACTLY for any
        field -- the identity sum_z L Gf(s) Gb(s)/G1 = GN holds per
        segment -- so a deviation is never physics: it means density was
        lost (or invented) inside compute_phi while the solver's alpha
        quietly absorbed it. The composition-law overflow cap used to do
        exactly that (see model._composition_law); the remaining ways are a
        propagator row whose dynamic range exceeds double precision (its far
        tail underflows) and the overflow guard at the exact per-row bound,
        which only a wild transient reaches. The same identity fixes each
        segment type's share (theta n_t / N: a density moved between types
        leaves theta intact) and, under quenched grafting, each graft site's
        share (the weighted seed). m.theta is the value the composition law
        was given -- the input theta, or a var/search step's value -- so solver
        roles need no exemption."""
        lat = self.lat
        cause = ("The likely cause is a chain whose statistical weight "
                 "spans more than double precision's ~1e308 range inside "
                 "ONE propagator row (a long, strongly charged chain in a "
                 "large low-salt cell; extreme adsorption): its far tail "
                 "underflows. Try a smaller cell, more salt or a shorter "
                 "chain. A lattice stencil that breaks detailed balance "
                 "loses mass the same way (a PySFBox defect: until 28 Oct "
                 "2026 the refined curved lattice at offset 0 with "
                 "FJC_choices 11, 19, 23, ...); please report the input "
                 "either way")
        for m in self.molecules.values():
            if m.freedom != "restricted" or not m.theta > 0:
                continue
            tol = THETA_ACCOUNTING_RTOL * m.theta
            th = float(m.get_theta())
            if not abs(th - m.theta) <= tol:
                self._audit_fail(
                    "restricted amount",
                    f"mol {m.name}: the converged profile integrates to "
                    f"theta = {th:.10g}, not the restricted amount "
                    f"{m.theta:.10g} (relative deviation "
                    f"{(th - m.theta) / m.theta:+.2e}). The residual "
                    "converged, but density was lost inside the "
                    "composition law, so every observable of this state "
                    "is wrong. " + cause, MassAccountingError)
            if m.poly:
                # polydisperse molecules are checked on theta only: their
                # per-type split is field-dependent when floating
                continue
            counts = {}
            for s in m.seq:
                counts[s.name] = counts.get(s.name, 0) + 1
            for mon, cnt in counts.items():
                # the type's VOLUME share (count x v / Q; count / N when
                # no segment is sized)
                want = m.theta * cnt * self.segments[mon].size / m.Q
                prof = m.phi_per_seg.get(mon)
                got = 0.0 if prof is None else float(lat.weighted_sum(prof))
                if not abs(got - want) <= tol:
                    self._audit_fail(
                        "segment amount",
                        f"mol {m.name}, mon {mon}: its {cnt} segment(s) "
                        f"per chain integrate to {got:.10g}, not the share "
                        f"{want:.10g} of theta = {m.theta:.10g} that "
                        f"{cnt} of the chain's {m.N} segments must carry "
                        f"(relative deviation {(got - want) / m.theta:+.2e} "
                        "of theta). Density moved between segment types "
                        "inside the composition law. " + cause,
                        MassAccountingError)
            if m.quenched:
                pin = (m.seq[-1] if m._graft_rev else m.seq[0]).name
                idx = m._graft_idx
                rho = np.asarray(m.phi_per_seg[pin], dtype=float).ravel()
                Ls = np.asarray(lat.L, dtype=float).ravel()
                got = Ls[idx] * rho[idx]
                want = (m.theta * self.segments[pin].size / m.Q
                        * Ls[idx] / Ls[idx].sum())
                elsewhere = float(np.sum(Ls * rho)) - float(got.sum())
                bad = np.abs(got - want) > tol
                if np.any(bad) or not abs(elsewhere) <= tol:
                    k = int(np.argmax(np.abs(got - want)))
                    self._audit_fail(
                        "quenched graft amount",
                        f"mol {m.name}: quenched grafting fixes the amount "
                        f"at EACH graft site, but graft site (flat index "
                        f"{int(idx[k])}) holds {got[k]:.10g} of the graft "
                        f"segment {pin} instead of {want[k]:.10g}, and "
                        f"{elsewhere:.3g} sits off the graft sites. The "
                        "weighted seed of the quenched sweep lost its "
                        "normalisation. " + cause, MassAccountingError)

    def _audit_bulk(self):
        """Bulk closure, bulk electroneutrality (neutralizer declared) and
        the bulk reaction equilibria (part of _audit_solution). Each is a
        closed form the residual consumes but never tests: _update_bulk
        sets the solvent (and neutralizer) by closure from the MOLECULE
        totals and their charge_per_seg, while the residual's chi
        references and every thermodynamic output read the PER-SEGMENT
        split phibulk_seg -- a disagreement only this cross-check sees."""
        tot = float(sum(self.phibulk_seg.values()))
        if not abs(tot - 1.0) <= BULK_AUDIT_TOL:
            split = ", ".join(f"{k} {v:.6g}" for k, v in
                              self.phibulk_seg.items() if v != 0.0)
            self._audit_fail(
                "bulk closure",
                f"the per-segment bulk volume fractions sum to {tot:.12g}, "
                f"not 1 ({split}); the molecule-level bulk "
                f"(solvent {self.solvent.phibulk:.6g} by closure) and its "
                "per-segment split disagree, so the chi references, mu and "
                "Omega describe a different reservoir than the input. "
                "Please report the input")
        if self.charged and self.neutralizer is not None:
            terms = [self.phibulk_seg.get(s.name, 0.0) * s.mean_valence()
                     / s.size for s in self.it_segs]
            qb = float(sum(terms))
            scale = float(sum(abs(t) for t in terms))
            if not abs(qb) <= BULK_AUDIT_TOL * scale + 1e-15:
                self._audit_fail(
                    "bulk electroneutrality",
                    f"the bulk carries a net charge {qb:+.3e} (per site; "
                    f"sum of |charges| {scale:.3e}) although the "
                    f"neutralizer {self.neutralizer.name} is declared to "
                    "cancel it: the neutralizer's closure (molecule "
                    "charge_per_seg) and the per-segment bulk split "
                    "disagree. Please report the input")
        if not self.reactions:
            return
        alpha = {}
        for seg in self.segments.values():
            if not seg.states:
                continue
            ssum = float(sum(st.alphabulk for st in seg.states))
            if not abs(ssum - 1.0) <= BULK_AUDIT_TOL:
                self._audit_fail(
                    "bulk state fractions",
                    f"mon {seg.name}: the bulk state fractions sum to "
                    f"{ssum:.12g}, not 1. Please report the input")
            alpha.update({st.name: st.alphabulk for st in seg.states})
        ln10 = np.log(10.0)
        for r in self.reactions:
            with np.errstate(divide="ignore"):
                res = r.pK * ln10 + sum(
                    sgn * nu * np.log(alpha[nm])
                    for sgn, side in ((1, r.products), (-1, r.reactants))
                    for nu, nm in side)
            if not abs(res) <= 1e-8:
                self._audit_fail(
                    "bulk reaction equilibrium",
                    f"reaction {r.name}: the bulk state fractions miss the "
                    f"declared pK = {r.pK:g} by {res / ln10:+.3e} pK units "
                    f"({', '.join(f'{k} {v:.6g}' for k, v in alpha.items())}"
                    "). The bulk ionisation was solved for different "
                    "parameters than the ones this state used (a scan "
                    "step that changed a pK or alphabulk without "
                    "re-solving?). Please report the input")

    def _audit_positivity(self):
        """Every molecule's density is non-negative on the free sites (part
        of _audit_solution). phi = sum Gf Gb / G1 over propagators of
        non-negative Boltzmann weights, so a non-negative site average makes
        it >= 0 exactly; Lattice1D._check_stencil guarantees that for every
        lattice but one it accepts on purpose (decided 28 Oct 2026): the
        refined CYLINDER at offset_first_layer 0 and FJC_choices >= 11,
        whose axis row has a negative stay weight (lat.axis_stay; Namics
        has the same rows). There a field that changes sharply next to the
        axis can drive a propagator, and so phi, negative while the
        residual converges -- this check makes that loud. NaN is left to
        the incompressibility check."""
        lat = self.lat
        free = (np.asarray(self.ksam) > 0) & lat.interior
        if not np.any(free):
            return
        for m in self.molecules.values():
            ph = np.asarray(m.phi, dtype=float)[free]
            top = float(np.max(np.abs(np.nan_to_num(ph))))
            bad = ph < -PHI_NEGATIVE_RTOL * top
            if not np.any(bad):
                continue
            j = int(np.argmin(np.where(bad, ph, np.inf)))
            site = int(np.where(free)[0][j])
            if getattr(lat, "axis_stay", None) is not None:
                cause = (
                    f"The lattice is the refined cylinder at "
                    f"offset_first_layer 0 with FJC_choices {lat.FJC}: its "
                    "axis row is not a probability average (stay weight "
                    f"T00 = {lat.axis_stay:.4g}, the same rows as Namics), "
                    "so a field that changes sharply next to the axis "
                    "drives the propagators negative. Lower FJC_choices "
                    "(9 or less keeps every weight >= 0) or set "
                    "offset_first_layer > 0 (the inner mirror fold is "
                    "non-negative)")
            else:
                cause = ("Every stencil PySFBox accepts has non-negative "
                         "weights, so this is a PySFBox defect; please "
                         "report the input")
            self._audit_fail(
                "non-negative density",
                f"mol {m.name}: the converged density is {ph[j]:.6g} at "
                f"free site {site} (flat index; its largest value is "
                f"{top:.6g}). A negative density is no physical state, and "
                "every observable of this state is meaningless. " + cause,
                NegativeDensityError)

    def _audit_incompressibility(self, g_sp):
        """sum over molecules (+ frozen) of phi = 1 on every free site
        (part of _audit_solution). The species rows of the residual are
        g_i = k (d_i - mean d + 1/phi_T - 1) (k = ksam, d the field
        mismatch), so sum_i g_i = S k (1/phi_T - 1) EXACTLY: the
        residual bounds k |1/phi_T - 1| by max|g| for ITS phi_T, the
        segment-type sums. The same must hold for the molecule-level
        densities the .pro/.kal print (and every thermodynamic sum reads);
        a molecule whose m.phi disagrees with its phi_per_seg, a density
        missing from the segment sums, or a free site no material reaches
        breaks it here and nowhere else."""
        lat = self.lat
        free = (self.ksam > 0) & lat.interior
        if not np.any(free):
            return
        pt = sum((np.asarray(m.phi, dtype=float)
                  for m in self.molecules.values()), np.zeros(lat.M))
        for s in self.frozen:
            pt = pt + s.phi
        pt, k = pt[free], self.ksam[free]
        with np.errstate(divide="ignore", invalid="ignore"):
            # (the species rows carry the segment volume v, so the bound
            # holds for the smallest v)
            dev = np.where(pt > 0, k * float(self._it_q.min())
                           * np.abs(1.0 / pt - 1.0), np.inf)
        bound = 2.0 * float(np.max(np.abs(g_sp))) + 1e-12
        if np.all(dev <= bound):         # (a NaN density fails here too)
            return
        j = int(np.argmax(np.where(np.isfinite(dev), dev, np.inf)))
        site = int(np.where(free)[0][j])
        self._audit_fail(
            "incompressibility",
            f"the molecule densities (+ frozen) sum to {pt[j]:.12g} at free "
            f"site {site} (flat index), not 1; the converged residual "
            f"(max|g| = {float(np.max(np.abs(g_sp))):.2e}) allows at most "
            f"|1/phi_T - 1| = {bound / (k[j] * self._it_q.min()):.2e} there. "
            "The molecule-level densities (what the .pro and every "
            "thermodynamic sum read) disagree with the segment densities "
            "the residual iterated on. Please report the input")

    def _audit_gauss(self, g_psi):
        """Electroneutrality of the whole box (part of _audit_solution):
        sum over the interior of the solver's charge q (fixed/frozen
        charges included), plus the charge the electrodes took up from
        their battery (q_electrode), must vanish to the bound the FREE
        Poisson rows imply. With psi ghosts always mirror (no flux through
        the outer faces), summing the free rows D_x g_x = (flux in - flux
        out) - C q_x telescopes to -C * (net charge) -- the electrode rows'
        flux is exactly what q_electrode books -- PROVIDED each interior
        face carries the same coefficient seen from both sides (a
        flux-conservative stencil). A face-frame slip (curved faces placed
        off the propagator's shells) or a charge the Poisson source does not
        see breaks it; the residual cannot."""
        lat = self.lat
        M, fjc = lat.M, lat.fjc
        q, eps, psi = self.q, self.eps_prof, self.psi
        psib = lat.set_mirror_bounds(psi)
        iv = slice(fjc, M - fjc)
        em, e0, ep = (eps[fjc - 1:M - fjc - 1], eps[iv],
                      eps[fjc + 1:M - fjc + 1])
        if self.geom == "planar":
            D = (em + e0) + (e0 + ep)
            C = self.C_psi * 2.0 / fjc ** 2
            w = np.ones(M - 2 * fjc)
        else:
            rm, rp = self.r_minus[iv], self.r_plus[iv]
            if self.geom == "cylindrical":
                D = rm * (em + e0) + rp * (e0 + ep)
                C = self.C_psi / np.pi
            else:
                D = rm ** 2 * (em + e0) + rp ** 2 * (e0 + ep)
                C = self.C_psi / (2.0 * np.pi) * fjc
            w = np.asarray(lat.L, dtype=float)[iv]
        free = np.ones(M - 2 * fjc, dtype=bool)
        q_el = 0.0
        if getattr(self, "fixedPsi0", False):
            free = ~self.psiMask[iv]
            q_el = float(np.sum(self.q_electrode))
        qw = q[iv] * w
        net = float(qw.sum()) + q_el
        bound = float(np.sum((D * np.abs(g_psi[iv]))[free])) / C
        scale = (float(np.sum(np.abs(qw))) + abs(q_el)
                 + float(np.sum(D * np.abs(psib[iv]))) / C)
        if abs(net) <= bound + 1e-11 * scale + 1e-14:
            return
        self._audit_fail(
            "electroneutrality",
            f"the box carries a net charge {net:+.3e} (charge per site, "
            f"summed{'' if self.geom == 'planar' else ' with shell volumes L'}"
            f"; electrode charge {q_el:+.3e} included), but the converged "
            f"Poisson rows allow at most {bound:.3e}: with mirror psi "
            "boundaries a converged box is neutral exactly when the "
            "discrete Poisson stencil conserves flux, so the stencil (face "
            "coefficients / face radii) or the charge bookkeeping is "
            "inconsistent. Please report the input")

    def _solve_anderson(self, x0, tolerance, iterationlimit, deltamax,
                        m_anderson, warmup, verbose):
        """Anderson mixing (type II) on a damped-Picard baseline. Returns
        (x_best, iterations, best_err, converged)."""
        residual = self.residual
        n = self.n_var()
        x = np.zeros(n) if x0 is None else x0.copy()
        warm = 0 if x0 is not None else int(warmup)
        X_hist, G_hist = [], []
        delta = float(deltamax)
        best_err = np.inf
        x_best = x.copy()
        since_improve = 0
        it = 0
        for it in range(1, int(iterationlimit) + 1):
            g = residual(x)
            err = np.abs(g).max()
            progress.update("anderson", it, float(err), float(delta))
            if verbose and it % 100 == 0:
                print(f"    it {it:5d}  max|g| = {err:.3e}  delta = {delta:.1e}")
            if err < tolerance:
                progress.clear()
                return x, it, err, True
            if not np.isfinite(err) or err > 1e4 * max(best_err, 1.0):
                # blow-up: roll back to best, shrink step, reset history
                # (cf. the Hessian-reset / deltamax-decay rescue in Namics)
                x = x_best.copy()
                delta = max(delta * 0.5, 1e-4)
                X_hist, G_hist = [], []
                since_improve = 0
                continue
            if err < best_err - 1e-15:
                best_err, x_best, since_improve = err, x.copy(), 0
            else:
                since_improve += 1
                if since_improve > 400:  # stagnation: gentle step decay
                    delta = max(delta * 0.7, 1e-4)
                    X_hist, G_hist = [], []
                    since_improve = 0
            gc = np.clip(g, -1.0, 1.0)
            if it <= warm:                          # damped-Picard warmup
                x = x - min(delta, 0.02) * gc
                continue
            X_hist.append(x.copy())
            G_hist.append(gc.copy())
            if len(X_hist) > m_anderson + 1:
                X_hist.pop(0)
                G_hist.pop(0)
            k = len(X_hist) - 1
            if k:
                dX = np.stack([X_hist[i + 1] - X_hist[i]
                               for i in range(k)], 1)
                dG = np.stack([G_hist[i + 1] - G_hist[i]
                               for i in range(k)], 1)
                A = dG.T @ dG
                # ADAPTIVE TIKHONOV regularisation (regularised Anderson, cf.
                # Saad): the normal-equations matrix dG^T dG goes singular near
                # the fixed point, and a fixed absolute floor (the old
                # 1e-12*I) is either too weak on stiff transients (noisy,
                # over-large steps) or wrong-scaled. Regularise RELATIVE to the
                # LS scale, STRONG on stiff transients (large residual ->
                # damped, stable) and VANISHING near convergence (small residual
                # -> weak, so local convergence is not slowed). Measured 2-5x
                # fewer Anderson iterations on stiff scans; identical fixed
                # point (regularisation only reshapes the step, not the root).
                scale = np.trace(A) / k + 1e-300
                lam = min(1e-2, max(1e-10, float(err)))
                try:
                    gam = np.linalg.solve(A + lam * scale * np.eye(k),
                                          dG.T @ gc)
                    dx = -delta * gc - (dX - delta * dG) @ gam
                    # trust region: cap the Anderson step (cf. Namics'
                    # trust-region safeguards in sfnewton)
                    step = np.abs(dx).max()
                    if step > 1.0:
                        dx *= 1.0 / step
                    x = x + dx
                except np.linalg.LinAlgError:
                    X_hist, G_hist = [], []      # singular LS -> restart history
                    x = x - delta * gc
            else:
                x = x - delta * gc
        progress.clear()
        return x_best, it, best_err, False

    def _solve_dense_newton(self, x0, tolerance, iterationlimit, deltamax,
                            verbose, x_alt=None):
        """Dense finite-difference-Jacobian Levenberg-Marquardt Newton
        (densenewton.py): `method : newton` and the sized-system rescue.
        Newton steps cost n_var + 1 residual evaluations each, warmup steps
        one: separate budgets (DENSE_NEWTON_MAXIT Newton steps after up to
        max(3000, iterationlimit) damped-Picard warmup steps). Above the
        FD-Jacobian cap (densenewton.DENSE_MAX_VARS) nothing runs. Returns
        (x, iterations, max|g|, converged)."""
        from . import densenewton
        n = self.n_var()
        if n > _DENSE_NEWTON_MAX_VARS:
            if verbose:
                print(f"    dense Newton skipped: {n} variables exceed the "
                      f"FD-Jacobian cap {_DENSE_NEWTON_MAX_VARS} (use "
                      f"method : jfnk)")
            return (np.zeros(n) if x0 is None else np.array(x0, float),
                    0, np.inf, False)
        return densenewton.solve_dense_newton(
            self.residual, np.zeros(n) if x0 is None else x0, tolerance,
            maxit=DENSE_NEWTON_MAXIT, deltamax=deltamax, verbose=verbose,
            warm_maxit=max(3000, int(iterationlimit)), x_alt=x_alt)

    def _newton_polish(self, x, tolerance, maxit=30, verbose=False):
        """Last cascade stage: plain Newton steps from a NEAR-converged
        stalled iterate, on the forward-difference Jacobian of the iterated
        variables (`var_mask`), accepted WITHOUT a line search.

        Why (9 Oct 2026, teaching exercise 10, planar refined lamella):
        a free-floating object -- there a bilayer released from its pinned
        core -- has a translation mode whose only restoring force is the
        exponentially weak lattice-registry (pinning) potential, so the
        Jacobian carries ONE singular value ~1e-6 among O(0.1-10) others.
        The pseudohessian and its rescues then wander at max|g| ~ 1e-6 to
        1e-5 for thousands of iterations (the compiled Namics needs ~4300,
        so it fails at its default limit of 1000 too), and a monotone merit
        function -- the line searches on ||g|| -- rejects exactly the steps
        that carry the object into its pinning minimum, because the first
        such step raises ||g|| before the next one collapses it. Undamped
        Newton converges quadratically there (8 steps, 2e-5 -> 1e-10).

        Guards: reached only after every other stage failed, from max|g| <
        POLISH_MAX_ERR (a root finder started that close to a solution
        stays on its branch); a non-finite or exploding (max|g| > 1) step
        ends the stage, and so do 8 steps without a new best; the BEST
        iterate is returned, so the stage never makes the state worse.
        Returns (x, newton_steps, max|g|, converged)."""
        res = self.residual
        idx = np.where(self.var_mask())[0]
        x = np.array(x, dtype=float)

        def g_red(xr):
            xf = x.copy()
            xf[idx] = xr
            return np.asarray(res(xf), dtype=float).ravel()[idx]

        xr = x[idx].copy()
        g = g_red(xr)
        best_err, best_xr = float(np.max(np.abs(g))), xr.copy()
        stale = k = 0
        while k < maxit and best_err >= tolerance:
            J = fd_jacobian(g_red, xr, g)
            xr = xr + np.linalg.solve(J, -g)
            k += 1
            g = g_red(xr)
            err = float(np.max(np.abs(g)))
            if verbose:
                print(f"    Newton polish step {k}: max|g| = {err:.2e}")
            if not np.isfinite(err) or err > 1.0:
                break
            if err < best_err:
                best_err, best_xr, stale = err, xr.copy(), 0
            else:
                stale += 1
                if stale >= 8:
                    break
        x[idx] = best_xr
        if verbose:
            print(f"    Newton polish: {k} steps, max|g| = {best_err:.2e}, "
                  f"converged={best_err < tolerance}")
        return x, k, best_err, best_err < tolerance

    def _solve_pseudohessian(self, x0, tolerance, iterationlimit, deltamax,
                             anchor_full=False, verbose=False,
                             full_hessian=False):
        """Rescue with the translated Namics quasi-Newton (sfnewton.py).
        anchor_full=False starts from the diagonal Hessian (fast, most cases);
        anchor_full=True computes the full numerical Hessian once as the anchor,
        then continues with secant updates (Namics' option for the stiffest
        problems). Iterates only the non-frozen, non-ghost variables (the `ksam`
        mask, Namics' variable filter). Returns (x_full, iterations, max|g|,
        converged)."""
        mask = self.var_mask()
        idx = np.where(mask)[0]
        xred = (x0[idx].copy() if x0 is not None and x0.size == self.n_var()
                else np.zeros(idx.size))
        stage = "full-hessian anchor" if anchor_full else "pseudohessian"
        cb = ((lambda it, gmax, alpha: progress.update(stage, it, gmax, alpha))
              if progress.enabled() else None)   # skip the per-it max|g| when off
        sn = SFNewton(self.residual, mask, progress=cb)
        converged, it, _ = sn.iterate(
            xred, tolerance, int(iterationlimit), float(deltamax),
            min(float(deltamax) * 1e-3, 1e-6), anchor_full=anchor_full,
            full_hessian=full_hessian)
        progress.clear()
        x = np.zeros(self.n_var())
        x[idx] = xred
        err = float(np.abs(self.residual(x)).max())
        if verbose:
            print(f"    {'full-hessian anchor' if anchor_full else 'pseudohessian'}"
                  f": {it} it, max|g| = {err:.2e}, converged={converged}")
        return x, it, err, converged
