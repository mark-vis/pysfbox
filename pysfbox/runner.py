"""Run a Namics input file: start blocks, var scans, output writing."""

import os
import re

import numpy as np

from .inputreader import (_copy, _suggest, get_blocks, last, parse_bool,
                          read_input, set_value, substitute_aliases,
                          validate_settings)
from .output import (collect_kal, collect_pro, dist_path, kal_path, pro_path,
                     open_kal, write_dist, write_kal_row, write_pro)
from .model import AmountDomainError
from .system import InputAuditError, System, _layer_count, _sys_last


def _reset_file_notes():
    """Forget the once-per-FILE notes before the next input file. The note
    set deduplicates per scan step, but a process can run several files
    (`pysfbox a.in b.in`, notebook loops): a note that qualifies a printed
    number (two-sided Laplace_pressure, kJ0, an undeclared X) must reach
    every file whose numbers it qualifies."""
    from . import system
    system._WARN_NOTES.clear()
    _reset_start_notes()


def _reset_start_notes():
    """Forget the once-per-START notes (system._START_NOTES): the
    sized-system JFNK hint, or a note that names a site of this start's
    state (the Laplace_pressure plateau past a frozen block), is printed
    once per start, not once per scan step or search probe."""
    from . import system
    system._START_NOTES.clear()


def _num(s):
    """Parse a Namics numeric field the way Namics' Input::Get_Real does:
    a value is numeric only if it starts with a digit (or '-' then a digit).
    Anything else (e.g. the typo 'e-10') is unparseable -> returns None so the
    caller falls back to its default, exactly like Namics."""
    if s is None:
        return None
    t = s.strip()
    head = t[1:2] if t[:1] == "-" else t[:1]
    if not head.isdigit():
        return None
    try:
        return float(t)
    except ValueError:
        return None


_NEWTON_NOTES = set()       # once-per-process unparseable newton values


def _newton_num(settings, block, params, key):
    """A numeric newton/super value: `#X#` aliases substituted (review 27
    Oct 2026, #57: newton values were a numeric block the aliases did not
    reach), then parsed like Namics' Get_Real (`_num`). An unparseable
    value still falls back to the solver default as in Namics, but LOUDLY
    (once per process) -- `tolerance : .5` or an undefined `#TOL#` used to
    run at the default 1e-7 without a word."""
    raw = last(params, key)
    if raw is None:
        return None
    text = substitute_aliases(raw, settings)
    v = _num(text)
    if v is None:
        note = (f"newton : {block} : {key} : {raw} is not a number (Namics "
                "would silently use the default) -- using the default"
                + (f"; no alias defines {text.strip()}"
                   if "#" in str(text) else
                   "; write a leading digit (0.5, 1e-10)"))
        if note not in _NEWTON_NOTES:
            _NEWTON_NOTES.add(note)
            print(f"  warning: {note}")
    return v


_OUTPUT_KINDS = ("kal", "pro", "dist")


def _output_write(settings, kind):
    """`output : <kind> : write : false` switches that output type off, as
    in Namics (output.cpp, `if (!write) return;`): no file at all. Default
    true. The value must be a boolean: a typo raises. (The key used to be
    read only for `output : sfbz` and was silently ignored for kal/pro/dist,
    which were written anyway.)"""
    params = settings.get(("output", kind))
    if params is None:
        return True
    return parse_bool(last(params, "write"), f"output : {kind} : write",
                      default=True)


def _output_specs(settings, kind):
    """Lines like `pro : mol : pol : phi` -> [('mol','pol','phi'), ...].
    A '*' object name is expanded to every mol / mon in definition order,
    exactly as Namics does. Empty when `output : <kind> : write : false`
    (_output_write)."""
    if not _output_write(settings, kind):
        return []
    mol_names = [name for name, _ in get_blocks(settings, "mol")]
    mon_names = [name for name, _ in get_blocks(settings, "mon")]
    specs = []
    for (key, name), params in settings.items():
        if key != kind:
            continue
        for param, values in params.items():
            for v in values:
                if param == "*" and name == "mol":
                    specs.extend((name, nm, v) for nm in mol_names)
                elif param == "*" and name == "mon":
                    specs.extend((name, nm, v) for nm in mon_names)
                else:
                    specs.append((name, param, v))
    return specs


class _Outputs:
    """The kal/pro output of one input file: the Namics text files and/or
    the experimental `.sfbz` container (`output : sfbz : write : true`,
    sfbz.py). Each property is evaluated once and handed to both."""

    def __init__(self, base, input_path, kal_labels):
        self.base, self.input_path = base, input_path
        self.kal_labels = kal_labels
        self.kal_file = None      # the .kal, open from the first row on
        self.container = None

    def write(self, settings, system, start, step, kal_specs, pro_specs,
              pro_file, pro_bounds, scan=None, kal_only=False):
        from . import sfbz        # lazy: `python -m pysfbox.sfbz`
        on, text, compress = sfbz.options(settings)
        text = text or not on
        row = collect_kal(kal_specs, system) if kal_specs else None
        data = (collect_pro(pro_specs, system, pro_bounds)
                if pro_specs and not kal_only else None)
        if row is not None and text:
            # one handle for the whole input: reopening the file per row
            # cost ~1-3 ms a row (more on synced folders)
            if self.kal_file is None:
                self.kal_file = open_kal(kal_path(self.base), kal_specs,
                                         new_file=True)
            write_kal_row(self.kal_file, row)
        if data is not None and text:
            write_pro(pro_file, pro_specs, system, data=data)
        if on and (row is not None or data is not None):
            if self.container is None:
                self.container = sfbz.Writer(
                    self.base, self.input_path, self.kal_labels,
                    compress=compress)
            self.container.add(start, step, system, kal_row=row, pro=data,
                               pro_name=os.path.basename(pro_file),
                               scan=scan)

    def close(self):
        try:
            if self.kal_file is not None:
                self.kal_file.close()
                self.kal_file = None
        finally:
            if self.container is not None:
                self.container.close()


def _pro_write_bounds(settings):
    """`output : pro : write_bounds : true` -> also emit the fjc ghost layers
    in the .pro (Namics default is false = interior only)."""
    for name, params in get_blocks(settings, "output"):
        if name == "pro":
            v = last(params, "write_bounds")
            if v is not None:
                return str(v).strip().lower() in ("true", "1", "yes")
    return False


def _newton_range_error(name, key, value, need):
    """The range check of a numeric newton key: out-of-range values used to
    crash inside a solver stage (ZeroDivisionError, an empty np.stack) or
    ran the whole cascade and advised a smaller deltamax for a state
    converged to round-off."""
    return ValueError(f"newton : {name} : {key} : {value:g} -- {need}")


def _newton_options(settings):
    opts = {}
    for name, params in get_blocks(settings, "newton"):
        tol = _newton_num(settings, name, params, "tolerance")
        if tol is not None:
            if not tol > 0.0:
                raise _newton_range_error(
                    name, "tolerance", tol, "must be positive (max|g| at "
                    "which a solve counts as converged; default 1e-7)")
            opts["tolerance"] = tol
        ilim = _newton_num(settings, name, params, "iterationlimit")
        if ilim is not None:
            if ilim != int(ilim) or ilim < 0:
                raise _newton_range_error(
                    name, "iterationlimit", ilim, "needs a whole number "
                    ">= 0 (default 1000)")
            opts["iterationlimit"] = int(ilim)
        dmax = _newton_num(settings, name, params, "deltamax")
        if dmax is not None:
            if not dmax > 0.0:
                raise _newton_range_error(
                    name, "deltamax", dmax, "must be positive (the "
                    "solver's step cap; default 0.1)")
            opts["deltamax"] = dmax
        m = _newton_num(settings, name, params, "m")
        if m is not None:
            if m != int(m) or m < 0:
                raise _newton_range_error(
                    name, "m", m, "needs a whole number >= 0 (Anderson "
                    "history length; default 8)")
            opts["m_anderson"] = int(m)
        jmx = _newton_num(settings, name, params, "jfnk_maxit")
        if jmx is not None:
            # explicit Newton-step budget for the JFNK stage, decoupled
            # from iterationlimit (default max(60, iterationlimit // 20)):
            # caps a stage you know is doomed
            if jmx != int(jmx) or jmx < 1:
                raise _newton_range_error(
                    name, "jfnk_maxit", jmx, "needs a whole number >= 1 "
                    "(JFNK Newton steps per stage; default max(60, "
                    "iterationlimit / 20))")
            opts["jfnk_maxit"] = int(jmx)
        ktol = _newton_num(settings, name, params, "krylov_tol")
        if ktol is not None:
            # GMRES forcing term of the JFNK stage (default 0.1, 0.01 with
            # jfnk_precond : local)
            if not 0.0 < ktol < 1.0:
                raise ValueError(f"newton : {name} : krylov_tol : {ktol} -- "
                                 "must lie strictly between 0 and 1 (the "
                                 "relative GMRES residual; default 0.1)")
            opts["krylov_tol"] = float(ktol)
        krst = _newton_num(settings, name, params, "krylov_restart")
        if krst is not None:
            # GMRES restart length of the JFNK stage (default
            # min(150, max(30, n_var // 100)))
            if krst != int(krst) or krst < 10:
                raise ValueError(f"newton : {name} : krylov_restart : {krst}"
                                 " -- needs a whole number >= 10 (default "
                                 "min(150, max(30, n_var / 100)))")
            opts["krylov_restart"] = int(krst)
        jpc = substitute_aliases(last(params, "jfnk_precond"), settings)
        if jpc is not None:
            # right preconditioner of the JFNK Krylov solves: `local` = the
            # per-site species-block Jacobian (System._local_precond)
            opts["jfnk_precond"] = str(jpc).strip().lower()
        method = substitute_aliases(last(params, "method"), settings)
        if method:
            key = method.replace("_", "-").lower()
            if method == "pseudohessian":
                # the Namics default: pseudohessian quasi-Newton as primary
                opts["method"] = "pseudohessian"
            elif method == "hessian":
                # Namics full-Hessian mode: recomputed every iteration
                opts["method"] = "hessian"
            elif method in ("DIIS", "diis", "Picard", "picard", "LBFGS"):
                # Anderson-family / alternative methods in Namics; PySFBox
                # maps them onto its Anderson-accelerated Picard solver
                opts["method"] = "anderson"
            elif key in ("newton", "dense-newton", "fd-newton"):
                # PySFBox extension (not in Namics): dense finite-difference
                # Jacobian Newton with Levenberg-Marquardt damping (pure
                # NumPy, densenewton.py). A root finder (no
                # branch-following); it is also the automatic rescue stage
                # for sized (seg_size) systems.
                opts["method"] = "newton"
            elif key in ("jfnk", "newton-krylov", "newtonkrylov"):
                # PySFBox extension (not in Namics): matrix-free Jacobian-free
                # Newton-Krylov as the PRIMARY solver (pure NumPy, superlinear).
                # A root finder -> does NOT branch-follow; use the default
                # cascade for multi-solution continuation scans.
                opts["method"] = "jfnk"
            elif key == "jfnk-warm":
                # PySFBox extension: JFNK primary on WARM CONTINUATION solves
                # only (later starts / scan steps / search probes); cold and
                # first solves keep the branch-following pseudohessian.
                # Measured 21-70 Newton steps where the pseudohessian ground
                # 24-27k iterations on a stiff charged ladder, states
                # verified identical.
                opts["method"] = "jfnk-warm"
            else:
                print(f"  note: newton method '{method}' unknown; using the "
                      "default solver cascade")
        eng = substitute_aliases(last(params, "engine"), settings)
        if eng and eng.strip().lower() not in ("numpy", "np"):
            # `engine` is a PySFBox key (Namics has none in `newton`); this
            # release has one engine, and a requested engine never falls
            # back silently
            raise NotImplementedError(
                f"newton : {name} : engine : {eng.strip()} is not available: "
                "this release of PySFBox has only the numpy engine. Remove "
                "the engine line (or write 'engine : numpy').")
    return opts


# target observables a `var : ITEM-NAME : PROP : value` line can request
# (Namics variate.cpp KEYS): sys-level scalars and per-molecule scalars.
_SYS_TARGETS = ("grand_potential", "free_energy", "Laplace_pressure")
_MOL_TARGETS = ("mu", "theta", "n", "phibulk")


def _var_roles(settings):
    """Classify the `var` blocks into (scan, search, target) roles, exactly
    as Namics' Variate::CheckInput does. A block carrying `scan` is a scan; a
    block carrying `search` is the search variable (mol only); a block naming
    a target observable with a value is the target. Namics allows at most one
    of each (namics.cpp n_search/n_target limits). Returns
    (scan_block_or_None, search_or_None, target_or_None) where
    search = (item, name, prop) and target = (item, name, prop, value)."""
    scan = search = target = None
    for name, params in get_blocks(settings, "var"):
        item, _, obj = name.partition("-")
        item, obj = item.strip(), obj.strip()
        # a single block may carry more than one role: Namics puts the search
        # and its target on different objects (distinct blocks), but a mol
        # self-target (search theta, target that same mol's phibulk) merges
        # into one block by name -- so the roles are detected independently.
        if "scan" in params:
            scan = (name, params)
        if "search" in params:
            if search is not None:
                raise ValueError("more than one 'var : ... : search' block "
                                 "(Namics allows one)")
            search = (item, obj, last(params, "search").strip())
        cands = _SYS_TARGETS if item == "sys" else _MOL_TARGETS
        live = [prop for prop in cands if prop in params]
        if len(live) > 1:
            # settings accumulate across starts: a later start that names
            # a second target in the same block used to keep the FIRST in
            # this tuple order, silently (review 6 Oct 2026, #53; Namics
            # allows one target)
            raise ValueError(
                f"var : {name} carries {len(live)} targets ("
                + ", ".join(f"{p} : {last(params, p)}" for p in live)
                + "); a block can drive only one (settings accumulate, so "
                "a target set in an earlier start stays active)")
        for prop in cands:
            if prop in params:
                if target is not None:
                    raise ValueError("more than one 'var' target block "
                                     "(Namics allows one)")
                tv = last(params, prop)
                # `#X#` aliases reach the target value like every other
                # numeric value ('#P#' used to end in a bare float() error)
                tvs = substitute_aliases(str(tv), settings)
                try:
                    tval = float(tvs)
                except ValueError:
                    tval = None
                if tval is None and prop == "mu":
                    # a mu target naming another molecule (mol-Y) is
                    # Namics' 'eq_to_mu' equilibration -- not supported;
                    # name it clearly. Decided by whether the value is a
                    # number at all, not by Namics' leading-digit rule:
                    # '-.5' is a number (it was misread as eq_to_mu)
                    raise NotImplementedError(
                        f"var target '{prop} : {tv}': equating a molecule's "
                        "mu to another molecule (eq_to_mu), and the "
                        "equate-to-solvent / balance-membrane searches, are "
                        "not supported (use the C++ Namics)")
                if tval is None:
                    raise ValueError(
                        f"var : {name} : {prop} : {tv} -- the target value "
                        "is not a number"
                        + (f" (after alias substitution: '{tvs}')"
                           if tvs != str(tv) else ""))
                target = (item, obj, prop, tval)
                break
    if search is not None and target is None:
        raise ValueError("lonely search: a 'var : ... : search' needs a "
                         "target block, e.g. 'var : sys-NN : "
                         "grand_potential : 0' (as in Namics)")
    if target is not None and search is None:
        raise ValueError("lonely target: a 'var' target needs a "
                         "'var : mol-X : search : theta' (as in Namics)")
    return scan, search, target


def _super_options(settings):
    """Super-iteration (search) controls, read from the newton block like
    Namics solve_scf.cpp:156-180. Defaults track Namics:
    super_tolerance = 10*tolerance, super_deltamax = 0.5,
    super_iterationlimit = max(iterationlimit/10, 30)."""
    tol, ilim = 1e-7, 1000
    stol = sdmax = silim = None
    for name, params in get_blocks(settings, "newton"):
        v = _newton_num(settings, name, params, "tolerance")
        if v is not None:
            tol = v
        v = _newton_num(settings, name, params, "iterationlimit")
        if v is not None:
            ilim = int(v)
        v = _newton_num(settings, name, params, "super_tolerance")
        if v is not None:
            stol = v
        v = _newton_num(settings, name, params, "super_deltamax")
        if v is not None:
            sdmax = v
        v = _newton_num(settings, name, params, "super_iterationlimit")
        if v is not None:
            silim = int(v)
    return {"tolerance": stol if stol is not None else 10.0 * tol,
            "deltamax": sdmax if sdmax is not None else 0.5,
            "iterationlimit": silim if silim is not None else max(ilim // 10,
                                                                  30)}


def _check_first_start(settings):
    """Checks Namics makes on the FIRST start only (settings accumulate, so
    a later start may legitimately turn a frozen/pinned mon free while its
    old range line stays in the settings): a mon declared free together
    with a range is a contradiction -- the range was silently dropped
    (review 6 Oct 2026, #25; Namics segment.cpp:1077-1083), and so is a
    pinned mon carrying a frozen_range or a frozen one carrying a
    pinned_range (review 27 Oct 2026, #25; Namics segment.cpp:306/388) --
    in later starts the other freedom's line is a stale accumulated one,
    which Segment ignores."""
    for name, params in get_blocks(settings, "mon"):
        freedom = str(last(params, "freedom", "free")).strip()
        if freedom in ("pinned", "frozen"):
            other = "frozen" if freedom == "pinned" else "pinned"
            # (only the other keyword: Segment raises 'requires a ..._range')
            if f"{other}_range" in params and f"{freedom}_range" in params:
                raise ValueError(
                    f"mon {name}: freedom : {freedom} cannot be combined "
                    f"with '{other}_range' (as in Namics: a {freedom} "
                    f"segment takes its {freedom}_range only) -- drop the "
                    f"{other}_range line")
            continue
        if freedom != "free":
            continue
        rng = [k for k in ("frozen_range", "pinned_range") if k in params]
        if rng:
            raise ValueError(
                f"mon {name}: freedom : free cannot be combined with "
                f"'{rng[0]}' (a free segment has no range) -- set freedom "
                f"to {rng[0].split('_')[0]}, or drop the range line")


def _chi_partner_params(settings, key, name, prop):
    """For a scanned chi (`var : mon-A : scan : chi_W`, also on a state
    block): the (param, block) entries on the PARTNER's mon/state block that
    name this one back (chi_A / chi-A / 'chi - A'). Empty for any other
    property."""
    pk = prop.replace(" ", "")
    if key not in ("mon", "state") or not pk.startswith(("chi_", "chi-")):
        return []
    partner = pk[4:]
    out = []
    for pkey in ("mon", "state"):
        pp = settings.get((pkey, partner))
        if pp is None:
            continue
        out += [(p, pp) for p in pp
                if p.replace(" ", "") in (f"chi_{name}", f"chi-{name}")]
    return out


def _mol_volume(settings, name):
    """Molecular volume Q of molecule `name` -- the factor Molecule uses to
    link n and theta (theta = n*Q, model.py): the segment count for an
    unsized monodisperse chain (also branched), the summed seg_size volume
    for a sized one, the realized Nn for a polydisperse one. Read off a
    throw-away System built from a copy of the settings, so it is exactly
    the Molecule's own value. None when the molecule cannot be built
    here."""
    try:
        return float(System(_copy(settings)).molecules[name].Q)
    except Exception:
        return None


def _set_scan_value(settings, key, name, prop, v):
    """Write one scan value into the settings. A molecule's theta and n are
    LINKED (theta = n*Q, cf. Namics Molecule::UpdateVarInfo), and Molecule
    takes theta over n when both are present -- so a scan of n on a
    molecule that declares theta (or inherited it from an earlier start)
    used to rewrite n while the declared theta held every row at the same
    state (review 6 Oct 2026, #24). Setting one now clears the other, like
    _set_search. A chi is SYMMETRIC: when the partner block also carries
    the pair (`mon : W : chi_A` while scanning `mon-A : chi_W`), its entry
    is written too, so every step builds a symmetric table (#7; System
    refuses a conflicting pair)."""
    if key == "mol" and prop in ("theta", "n"):
        molp = settings.get(("mol", name), {})
        molp.pop("theta", None)
        molp.pop("n", None)
    for p, pp in _chi_partner_params(settings, key, name, prop):
        pp[p] = [str(v)]
    set_value(settings, key, name, prop, v)


# the parameters this package reads per keyword -- a var scan of anything
# else would change nothing (review 6 Oct 2026, #45). chi_X is checked
# separately (its partner must be a declared mon or state).
_SCAN_PARAMS = {
    "lat": {"gradients", "FJC_choices", "n_layers", "geometry",
            "lattice_type", "lowerbound", "upperbound",
            "offset_first_layer", "lambda", "bondlength",
            "n_layers_x", "n_layers_y", "n_layers_z",
            "lowerbound_x", "lowerbound_y", "lowerbound_z",
            "upperbound_x", "upperbound_y", "upperbound_z"},
    "mon": {"freedom", "valence", "epsilon", "e.psi0/kT", "frozen_range",
            "pinned_range"},
    "mol": {"composition", "freedom", "phibulk", "n", "theta"},
    "sys": {"constraint", "delta_range", "delta_range_units",
            "delta_molecules", "phi_ratio", "initial_guess"},
    "state": {"mon", "valence", "alphabulk"},
    "reaction": {"equation", "pK"},
}


def _resolve_scan_param(settings, key, name, prop):
    """Validate a var scan's target before anything runs and return the
    parameter spelling to write. `set_value` creates whatever it is given,
    so a typo used to scan a phantom object or a parameter nobody reads:
    a plausible table with constant physics (review 6 Oct 2026, #45).
    Checks: the object is declared, the parameter is one the package
    consumes, and a chi partner is a declared mon/state. A chi spelled
    differently from its declaration (`chi_W` vs `chi - W`, documented as
    equivalent) resolves to the DECLARED spelling, so the scan starts from
    the declared value and overwrites that entry."""
    declared = [n for (k, n) in settings if k == key]
    if (key, name) not in settings:
        if key in ("lat", "sys") and not declared:
            pass                     # no block yet: the scan creates it
        else:
            raise ValueError(
                f"var : {key}-{name} : scan : {prop}: there is no "
                f"'{key} : {name}' in the input{_suggest(name, declared)} "
                f"-- the scan would vary a phantom object and print "
                f"constant physics")
    pk = prop.replace(" ", "")
    if key in ("mon", "state") and pk.startswith(("chi_", "chi-")):
        partner = pk[4:]
        species = {n for (k, n) in settings if k in ("mon", "state")}
        if partner not in species:
            raise ValueError(
                f"var : {key}-{name} : scan : {prop}: '{partner}' is not a "
                f"declared mon or state{_suggest(partner, species)} -- the "
                f"scanned interaction would never be read")
        for p in settings.get((key, name), {}):
            if p.replace(" ", "") in (f"chi_{partner}", f"chi-{partner}"):
                return p             # the declared spelling
        return prop
    known = _SCAN_PARAMS.get(key)
    if known is not None and prop not in known:
        raise ValueError(
            f"var : {key}-{name} : scan : {prop}: '{prop}' is not a "
            f"parameter PySFBox reads under '{key}'"
            f"{_suggest(prop, known)} -- the scan would change nothing")
    if key == "lat" and prop.startswith("n_layers"):
        # only the layer counts of the block's own dimensionality are read:
        # a scan of the other spelling wrote identical rows under changing
        # labels (review 27 Oct 2026, #7; Namics refuses an n_layers var
        # target on gradients > 1 too, lattice.cpp:608-622)
        lp = settings.get(("lat", name), {})
        counts = _layer_keys(lp)
        if prop not in counts:
            g = int(float(last(lp, "gradients", 1)))
            raise ValueError(
                f"var : {key}-{name} : scan : {prop}: the box size of a "
                f"gradients : {g} lattice is {' / '.join(counts)} -- "
                f"{prop} is not read there")
    return prop


def _layer_keys(lp):
    """The layer-count keys a lat block's gradient count reads."""
    g = int(float(last(lp, "gradients", 1)))
    return (["n_layers"] if g == 1 else ["n_layers_x", "n_layers_y"]
            + (["n_layers_z"] if g == 3 else []))


def _check_layer_grid(settings, plan):
    """Pre-flight of a scan that drives a box size through an ALIAS
    (`n_layers : #H#`, `n_layers_x : #H#`, ...) or an exponential
    schedule: substitute every planned value and read the resulting layer
    count the way the System will, so a non-whole rung raises BEFORE step
    0 -- not at that rung, after rows were written (review 27 Oct 2026,
    #42). Every lat block is checked with the layer keys its gradient
    count reads."""
    key, name, prop, values = plan
    if key == "lat" and prop.startswith("n_layers"):
        if all(float(v).is_integer() for v in values):
            return                        # whole layers: the System checks
        checks = [(i, v, name, prop, str(v)) for i, v in enumerate(values)]
    elif key == "alias":
        checks = []
        for i, v in enumerate(values):
            # the scan writes the alias value exactly like this (set_value)
            trial = dict(settings)
            trial[("alias", name)] = dict(settings[("alias", name)])
            trial[("alias", name)]["value"] = [str(v)]
            for bn, lp in get_blocks(settings, "lat"):
                for k in _layer_keys(lp):
                    text = last(lp, k)
                    if text is None or "#" not in text:
                        continue
                    checks.append((i, v, bn, k,
                                   substitute_aliases(text, trial)))
    else:
        return
    for i, v, bn, k, text in checks:
        try:
            _layer_count(text, k)
        except ValueError as e:
            raise ValueError(
                f"var : {key}-{name} : scan : {prop}: step {i} "
                f"({key} {name} = {v}) sets lat : {bn} : {k} to "
                f"{text}: {e}") from None


def _scan_count(q):
    """The number of scan STEPS (rows - 1) for a schedule spanning q steps:
    Namics' (int) truncation (num_of_steps in molecule.cpp, lattice.cpp,
    ...), so a scan never runs past end_value, with a 1e-9 relative
    tolerance so that 0.3/0.1 = 2.9999999999999996 still counts 3 (a
    deliberate difference: Namics drops that end row). A negative q (the
    step points away from end_value; Namics refuses) gives -1, i.e. the
    one-row schedule at the start value."""
    q = float(q)
    if not np.isfinite(q) or q < 0:
        return -1
    return int(np.floor(q + 1e-9 * max(1.0, q)))


def _var_plan(settings):
    """The scan schedule, if a `var` scan block is present:
    (key, name, prop, values). Ignores search/target blocks. Validates the
    block first (object, parameter, scale, step) and raises with an
    actionable message: a mistyped scan must not run."""
    scan, _, _ = _var_roles(settings)
    if scan is None:
        return None
    blockname, params = scan
    key, _, name = blockname.partition("-")
    key, name = key.strip(), name.strip()   # Namics writes 'lat- flat'
    prop = last(params, "scan").strip()
    where = f"var : {key}-{name}"
    scale = last(params, "scale", "linear").strip().lower()
    if scale not in ("linear", "exponential"):
        raise ValueError(
            f"{where} : scale : {last(params, 'scale')}: the scale must be "
            "'linear' or 'exponential' (as in Namics)")
    if "end_value" not in params:
        raise ValueError(f"{where} : scan : {prop} needs an 'end_value'")
    end = float(last(params, "end_value"))
    if key == "alias":
        if ("alias", name) not in settings:
            raise ValueError(f"{where}: there is no 'alias : {name}' in "
                             "the input")
        cur = float(last(settings[("alias", name)], "value"))
    elif prop.endswith("-value"):
        if ("alias", prop[:-6]) not in settings:
            raise ValueError(f"{where} : scan : {prop}: there is no "
                             f"'alias : {prop[:-6]}' in the input")
        cur = float(last(settings[("alias", prop[:-6])], "value"))
        key, name, prop = "alias", prop[:-6], "value"
    else:
        prop = _resolve_scan_param(settings, key, name, prop)
        block = settings.get((key, name), {})
        cur = last(block, prop)
        if cur is None and key == "mol" and prop in ("theta", "n"):
            # theta and n are linked: start from the declared OTHER one,
            # converted (Namics PutVarInfo starts from the current amount)
            other = last(block, "n" if prop == "theta" else "theta")
            Q = _mol_volume(settings, name) if other is not None else None
            if other is not None and Q:
                cur = (float(other) * Q if prop == "theta"
                       else float(other) / Q)
            elif other is not None:
                raise ValueError(
                    f"{where} : scan : {prop}: mol '{name}' declares the "
                    f"linked quantity instead; declare '{prop}' explicitly "
                    "(its molecular volume could not be determined)")
        if cur is None:
            # a chi given on the PARTNER's block is this pair's value too
            # (the table is symmetric): start the scan there, not at 0
            cur = next((last(pp, q) for q, pp in _chi_partner_params(
                settings, key, name, prop)), None)
        cur = float(cur if cur is not None else 0)
    if scale == "exponential":
        # Namics exponential scans (e.g. state alphabulk titrations,
        # state.cpp:268-304): 'steps' means steps PER DECADE, and the
        # values interpolate log10 (steps 12 over 6 decades -> 73 rows)
        if cur <= 0 or end <= 0:
            raise ValueError("var : scale : exponential needs positive "
                             "start and end values")
        per_decade = float(last(params, "steps", 1))
        if per_decade <= 0:
            raise ValueError(f"{where} : steps must be > 0 (steps per "
                             "decade of an exponential scan)")
        decades = abs(np.log10(end / cur))
        # Namics truncates the step count, (int)(steps*log10(end/start))
        # (molecule.cpp, segment.cpp, state.cpp), and divides the log
        # interval into that many pieces: round() gave another row count
        # and other intermediate values whenever the fractional part was
        # >= 0.5. A start equal to end_value is one row (Namics divides by
        # zero there); a range shorter than one step keeps its two ends
        # (Namics: 0/0).
        n = _scan_count(per_decade * decades)
        if end == cur:
            n = 0
        else:
            n = max(n, 1)
        values = [cur * 10.0 ** (i * np.log10(end / cur) / n)
                  for i in range(n + 1)] if n else [cur]
    else:
        step = float(last(params, "step", 1))
        if step == 0:
            raise ValueError(f"{where} : step : 0 -- a linear scan needs a "
                             "nonzero step (its sign sets the direction)")
        if (key == "lat" and prop.startswith("n_layers")
                and not float(step).is_integer()):
            # a fractional layer step used to run: the rung was truncated
            # to the smaller box and labelled with it (10 / 9 / 9 rows)
            raise ValueError(
                f"{where} : step : {last(params, 'step')}: an {prop} step "
                "must be a whole number of layers (sub-layer n_layers steps "
                "on refined lattices are a pysfbox-dev extension; this "
                "release steps whole layers)")
        n_steps = _scan_count((end - cur) / step) + 1
        values = [cur + i * step for i in range(max(n_steps, 1))]
        # snap the round-off of the schedule END onto end_value: 0.15 by
        # -0.05 lands on -2.8e-17, which the amount-domain pre-flight
        # (_check_scan_domain) must not refuse (review 27 Oct 2026, #32)
        values = [end if abs(v - end) <= 1e-9 * abs(step) else v
                  for v in values]
    return key, name, prop, values


def _check_alias_compositions(settings, plan):
    """Pre-flight of an ALIAS scan that feeds a molecule composition
    (`composition : (A)#N#`): substitute every planned value and refuse a
    rung that would put a non-integer block length into the composition --
    BEFORE step 0, not at that rung's System build after the earlier rows
    were written (an exponential N scan used to write its N = 10 row, then
    raise 'cannot parse composition (A)31.62...'). Substitute and compare,
    like _check_layer_grid: an alias expression is judged by its result.
    Namics casts an exponential alias value with (int); PySFBox refuses
    instead of truncating, so the row label always is the chain length
    solved."""
    key, name, _prop, values = plan
    if key != "alias":
        return
    comps = [(bn, last(mp, "composition")) for bn, mp in
             get_blocks(settings, "mol")]
    comps = [(bn, c) for bn, c in comps if c is not None and "#" in str(c)]
    if not comps:
        return
    for i, v in enumerate(values):
        vt = int(v) if float(v).is_integer() else v
        trial = dict(settings)
        trial[("alias", name)] = dict(settings[("alias", name)])
        trial[("alias", name)]["value"] = [str(vt)]
        for bn, text in comps:
            try:
                sub = substitute_aliases(str(text), trial)
            except ValueError:
                continue                  # the build raises its own message
            # a count follows ')' (block length) or ',' (@dend/@comb
            # arguments); mon names sit inside the parentheses
            if re.search(r"[),]\s*[-+]?(?:\d*\.\d|\d+[eE]|inf\b|nan\b)",
                         sub) and not re.search(r"\d\.\d", str(text)):
                raise ValueError(
                    f"var : alias-{name} : scan : value: step {i} (value "
                    f"{i + 1} of {len(values)}, {name} = {vt}) sets mol : "
                    f"{bn} : composition to '{sub}', a non-integer block "
                    "length -- an alias used in a composition must take "
                    "whole numbers: use a linear scan with an integer step "
                    "(an exponential scale or a fractional step gives "
                    "non-integer rungs), or list the chain lengths as "
                    "start blocks")


# the domains of the scannable amounts (Namics molecule.cpp:421/506 and
# state.cpp:84 refuse values outside them): (text, test)
_SCAN_DOMAINS = {
    ("mol", "phibulk"): ("[0, 1]", lambda v: 0.0 <= v <= 1.0),
    ("mol", "theta"): (">= 0", lambda v: v >= 0.0),
    ("mol", "n"): (">= 0", lambda v: v >= 0.0),
    ("state", "alphabulk"): ("(0, 1)", lambda v: 0.0 < v < 1.0),
}


def _check_scan_domain(settings, plan):
    """Pre-flight of a scan over an AMOUNT (mol phibulk/theta/n, state
    alphabulk): every planned value must lie in the quantity's domain, else
    the scan raises BEFORE step 0, naming the step and the value (review
    27 Oct 2026, #32/#44). A descending linear ladder whose step does not
    divide the range used to overshoot end_value 0 by one row (the rounded
    count; the count truncates like Namics now, so a linear schedule no
    longer passes end_value) and write a converged-looking row of no
    physical state (a negative free phibulk).
    Molecule / the bulk-ionisation solve refuse the same values at build
    time; this check only moves the refusal ahead of the rows already
    written. (Aliases do not reach these fields in this release, so an
    alias scan cannot move them.)"""
    key, name, prop, values = plan
    if (key, prop) not in _SCAN_DOMAINS:
        return
    dom, ok = _SCAN_DOMAINS[(key, prop)]
    if key == "mol":
        # exactly the values Molecule refuses: a free molecule's phibulk,
        # a restricted one's theta/n (the solvent's and the neutralizer's
        # phibulk are set by the bulk closure)
        fr = str(last(settings.get(("mol", name), {}), "freedom",
                      "")).strip()
        if fr != ("free" if prop == "phibulk" else "restricted"):
            return
    for i, v in enumerate(values):
        val = float(v)
        if ok(val):
            continue
        sched = ", ".join(f"{float(x):g}" for x in values[:8]) + (
            ", ..." if len(values) > 8 else "")
        raise ValueError(
            f"var : {key}-{name} : scan : {prop}: step {i} (value {i + 1} "
            f"of {len(values)}) sets {key} : {name} : {prop} to {val:g}, "
            f"outside its domain {dom} (schedule {sched})")


def _set_search(settings, search, X):
    """Write the current super-iteration trial value X into the settings so
    the next System build picks it up. The search variable is a molecule's
    theta / n / phibulk (Namics Molecule::PutValue). theta and n are linked
    (theta = n*chainlength), so setting one must clear the other."""
    item, obj, prop = search
    if item != "mol":
        raise NotImplementedError(
            f"search variable '{item}-{obj} : {prop}' is not supported; "
            "PySFBox searches a molecule theta/n/phibulk (needs the full "
            "Namics for lat/mon/state/reaction search variables)")
    if prop not in ("theta", "n", "phibulk"):
        raise NotImplementedError(
            f"search : {prop} is not supported (searchable molecule "
            "quantities are theta, n, phibulk)")
    molp = settings.get(("mol", obj))
    if molp is None:
        raise ValueError(f"var search: unknown mol '{obj}'")
    if prop in ("theta", "n"):        # linked: keep only the one we search
        molp.pop("theta", None)
        molp.pop("n", None)
    set_value(settings, "mol", obj, prop, repr(float(X)))


def _search_start(settings, search):
    """The starting value of the search variable (Namics uses the declared
    value, Variate::PutVarInfo Var_start_search_value). Requires the molecule
    to declare that quantity (theta/n/phibulk) explicitly."""
    item, obj, prop = search
    molp = settings.get(("mol", obj), {})
    v = last(molp, prop)
    if v is None and prop == "theta":          # theta implied by n*Q
        n = last(molp, "n")
        if n is not None:
            # the molecular volume Q (the segment count of an unsized
            # chain, the summed seg_size of a sized one, the realized Nn
            # of a polydisperse one), exactly like Molecule's own
            # theta = n*Q default
            Q = _mol_volume(settings, obj)
            if Q:
                return float(n) * Q
    if v is None:
        raise ValueError(
            f"var search: mol '{obj}' must declare an initial '{prop}' "
            "(the search starts from it, as in Namics)")
    return float(v)


def _target_error(system, target):
    """Signed target error for the regula-falsi search, matching the Namics
    sign conventions (System::GetError / Molecule::GetError) so the
    false-position bracketing behaves the same. Returns (error, value)."""
    item, obj, prop, val = target
    if system.free_poly_gated(item, obj, prop):
        # F and a FREE polydisperse molecule's mu/n rest on the GN = 1
        # placeholder (System.free_poly_gated)
        raise NotImplementedError(
            f"var target '{item} : {obj} : {prop}' is not defined with a "
            "FREE polydisperse molecule "
            f"({', '.join(system.free_poly_molecules())}) in the system: its "
            "translational term uses the GN = 1 mixture placeholder, so F "
            "and its mu/n are not exact -- declare the molecule restricted "
            "(exact GN), or search on theta/phibulk/grand_potential")
    if item == "sys":
        if prop == "grand_potential":
            gp = system.grand_potential()
            return -(gp - val), gp
        if prop == "free_energy":
            fe = system.free_energy()
            return fe - val, fe
        if prop == "Laplace_pressure":
            # Drive the inside/outside pressure difference of a (typically
            # delta-constraint-pinned) droplet/membrane to `val` -- the
            # tensionless/pressure-balanced state that removes the DP*V
            # (~R^3) volume term from Omega(R) before a Helfrich fit.
            # LP = P_in - P_out = -(omega_in - omega_out), omega = the
            # grand-potential density (local -pressure); omega_out is the
            # LAST interior layer (bulk side, ~0 in a healthy setup). The
            # kal `Laplace_pressure` column prints this same two-sided
            # value (System.laplace_pressure, since 7 Oct 2026, review
            # finding 58).
            # DELIBERATE deviation from Namics System::GetError case 2,
            # which uses gpd[in] + gpd[out] - val: the SUM equals the
            # pressure DIFFERENCE only when omega_out = 0, and for val != 0
            # its root has the OPPOSITE sign of Namics' own printed
            # Laplace_pressure. PySFBox drives the printed observable to
            # the asked value; identical roots for the sane bulk-terminated
            # val = 0 case.
            if system.lat.gradients != 1:
                raise NotImplementedError(
                    "the Laplace_pressure search target is 1-gradient only")
            lp, _w_last = system.laplace_pressure()
            if not np.isfinite(lp):
                # a frozen core without a bulk plateau past it: the frozen
                # layer's omega = 0 used to stand in, so the search
                # accepted its first probe (28 Oct 2026)
                raise ValueError(
                    "Laplace_pressure undefined: an end layer is frozen (a "
                    "core or wall block) and this probe has no bulk plateau "
                    "past it (a thin shell or film around the core), so "
                    "there is no inner pressure to balance -- grow the "
                    "droplet (larger theta) until its interior is a bulk "
                    "plateau, or search on another target")
            return -(lp - val), lp
        raise NotImplementedError(
            f"var target 'sys : {prop}' is not supported")
    if item == "mol":
        prop_lookup = "Mu" if prop == "mu" else prop
        kind, cur = system.get_value("mol", obj, prop_lookup)
        if cur is None:
            raise ValueError(f"var target: mol '{obj}' has no '{prop}'")
        if prop == "mu" and not np.isfinite(cur):
            # an absent molecule (phibulk 0 or theta 0) has mu = -inf: no
            # finite error to bracket on (review 27 Oct 2026, #66)
            raise ValueError(
                f"var target: mol '{obj}' has mu = {cur} at this probe (the "
                "molecule is absent: phibulk 0 or theta 0) -- start the "
                "search closer to the target, where the molecule is "
                "present, or shrink newton : super_deltamax so the probes "
                "do not reach zero amount")
        err = (cur / val - 1.0) if val != 0 else cur
        if prop == "phibulk":
            err = -err
        return err, cur
    raise NotImplementedError(
        f"var target '{item}-{obj} : {prop}' is not supported")


def _classify_readouts(probes, c, rel=1e-9):
    """Tell a noise-limited target from a JUMP in it, from the falsi's own
    readouts clustered at the (collapsing) bracket point c.

    probes: every (X, error) the search measured. Only the readouts with
    |X - c| <= rel*|c| count: inside that window the target's smooth slope
    moves the error by a negligible amount, so what remains is either the
    inner solves' scatter (noise) or a step between two reproducible values
    (a jump). The window is tight on purpose -- a wider one (1e-6|c|) lets a
    steep slope pass for scatter. Group the readouts by sign:

    - both signs with >= 2 readouts each, and each side reproducible
      (max - min < 0.1 * the smaller of the two side means, in magnitude):
      a JUMP, returns ("jump", None);
    - both signs with >= 2 readouts but not reproducible, or one side with
      >= 2 readouts scattering by >= 0.1 of its own mean: NOISE, returns
      ("noise", floor) with floor = the RMS of the windowed readouts (NOT
      the smallest one, the luckiest draw, which can sit below the floor);
    - otherwise too few readouts to tell: ("unclear", None).

    The start error plays no part: how far the search started from the
    point says nothing about whether the error there is noise or a step (a
    jump reached from a distant start used to be labelled noise, and the
    advice to loosen super_tolerance accepted a state on one side of the
    discontinuity)."""
    near = [f for X, f in probes if abs(X - c) <= rel * abs(c)]
    neg = [f for f in near if f < 0.0]
    pos = [f for f in near if f > 0.0]

    def spread(side):
        return max(side) - min(side)

    def mean_abs(side):
        return abs(sum(side) / len(side))

    if len(neg) >= 2 and len(pos) >= 2:
        if max(spread(neg), spread(pos)) < 0.1 * min(mean_abs(neg),
                                                     mean_abs(pos)):
            return "jump", None
        return "noise", float(np.sqrt(np.mean(np.square(near))))
    for side in (neg, pos):
        if len(side) >= 2 and spread(side) >= 0.1 * mean_abs(side):
            return "noise", float(np.sqrt(np.mean(np.square(near))))
    return "unclear", None


class _ProbeOutOfDomain(Exception):
    """A regula-falsi probe whose search value the System refused at build
    time (AmountDomainError): internal to _regula_falsi."""

    def __init__(self, X, err):
        super().__init__(str(err))
        self.X, self.err = X, err


def _regula_falsi(resid, x_start, tol, deltamax, itlimit, verbose, label):
    """Scalar root find for the super-iteration: drive resid(X) (the signed
    target error) to zero by adjusting the search value X. resid(X) runs a
    full SCF at X. Returns (X_root, super_iterations).

    Namics' SFNewton::iterate_RF is a bare damped secant in multiplicative
    units of the start; it stalls when the root is far from the start or the
    two seed points fall on the same side. PySFBox uses a robust
    bracket-then-Illinois false position instead: it first expands a
    positive-definite bracket geometrically (the search variables -- theta,
    n, phibulk -- are all positive), then Illinois-weighted false position
    inside it. The root is unique, so this lands on the same solution Namics'
    RF would; only the path differs (and the oracle's search examples use
    the Laplace_pressure target, whose search wiring PySFBox still lacks --
    the delta constraint itself landed 21 Jul 2026 -- so there is no
    trajectory to match anyway)."""
    if x_start == 0:
        raise ValueError("var search: the initial search value is 0; the "
                         "search scales by it (declare a nonzero start)")

    probes = []                 # every (X, f) probe: the collapse diagnosis

    def rf(X):
        # a failed inner SCF while marching the search variable can mean two
        # things: the probe stepped too far from the last converged state
        # (the bracket expands by a factor 1 + super_deltamax, and e.g. a
        # delta-pinned FLAT interface tolerates only tiny relative theta
        # moves), or the target really is unreachable/non-monotone -- name
        # both, cheapest first. The FIRST probe (at the start value) took
        # no search step at all: there the cause is the change since the
        # last converged state -- in a scan, the scan step.
        try:
            f = resid(X)
        except AmountDomainError as e:
            # the probe left the search variable's domain (a phibulk
            # above 1): the System refused it at build time, no SCF ran.
            # At the start value that is the user's own input -- raise it;
            # at a search probe, let the bracket logic try the other
            # direction or a shorter step (the upward x*grow probe used to
            # end the whole search although the root lay downhill)
            if not probes:
                raise
            raise _ProbeOutOfDomain(X, e) from e
        except InputAuditError:
            # a refused state (the post-solve input audit) is not an SCF
            # failure: pass its message through
            raise
        except RuntimeError as e:
            if not probes:
                raise RuntimeError(
                    f"{label} search: the inner SCF did not converge at the "
                    f"start value {X:.6g} itself, before any search step "
                    "(so super_deltamax is not the cause): in a scan, the "
                    "scan step -- the change since the previous converged "
                    "state -- is too large, declare a finer scan step; "
                    "otherwise this state does not converge at the start "
                    f"value (underlying: {e})") from e
            raise RuntimeError(
                f"{label} search: the inner SCF did not converge at search "
                f"value {X:.6g} (started from {x_start:.6g}); if that step "
                "is large, try a smaller 'newton : ... : super_deltamax' "
                "(the bracket probes by a factor 1 + super_deltamax); "
                "otherwise the target may be unreachable or non-monotone "
                f"in the search variable (underlying: {e})") from e
        probes.append((X, f))
        return f

    domain_hits = []            # (X, message) of probes outside the domain

    def try_rf(X):
        """rf(X), or None when X is outside the search variable's domain."""
        try:
            return rf(X)
        except _ProbeOutOfDomain as e:
            domain_hits.append((e.X, str(e.err)))
            if verbose:
                print(f"    {label} probe at {e.X:.6g} is outside the "
                      f"domain ({e.err}) -- not used")
            return None

    grow = 1.0 + max(abs(deltamax), 1e-3)
    f0 = rf(x_start)
    it = 1
    if verbose:
        print(f"    {label} super-it 1: search = {x_start:.6g}, "
              f"target error = {f0:.3e}")
    if abs(f0) <= tol:
        return x_start, it

    # probe one step each way, then expand DOWNHILL (toward smaller |error|)
    # -- the search variables are positive, so multiplicative steps keep them
    # positive; committing to the downhill direction avoids marching into the
    # stiff, hard-to-converge large-value region. A probe outside the
    # variable's domain (None) is skipped: the other direction is tried,
    # and an expansion that leaves the domain shortens its step toward the
    # domain edge.
    fu = try_rf(x_start * grow)
    it += 1
    if fu is not None and abs(fu) <= tol:
        return x_start * grow, it
    if fu is not None and fu * f0 < 0.0:
        bracket = (x_start, f0, x_start * grow, fu)
    else:
        fd = try_rf(x_start / grow)
        it += 1
        if fd is not None and abs(fd) <= tol:
            return x_start / grow, it
        if fd is not None and fd * f0 < 0.0:
            bracket = (x_start / grow, fd, x_start, f0)
        elif fu is None and fd is None:
            raise RuntimeError(
                f"{label} search: both bracket probes "
                f"({x_start * grow:.6g} and {x_start / grow:.6g}) are "
                f"outside the search variable's domain "
                f"({domain_hits[-1][1]}); start the search from another "
                "value or shrink 'newton : ... : super_deltamax'")
        else:
            x, f = x_start, f0
            if fu is not None and fd is not None:
                direction = grow if abs(fu) < abs(fd) else 1.0 / grow
                x, f = (x_start * grow, fu) if direction == grow \
                    else (x_start / grow, fd)
            elif fu is None and abs(fd) < abs(f0):
                direction = 1.0 / grow                # downhill is down
                x, f = x_start / grow, fd
            elif fd is None and abs(fu) < abs(f0):
                direction = grow                      # downhill is up
                x, f = x_start * grow, fu
            else:
                # downhill is the out-of-domain side: approach its edge
                # from the start in shorter steps
                direction = (grow if fu is None else 1.0 / grow) ** 0.5
            bracket = None
            while it < itlimit:
                xn = x * direction
                fn = try_rf(xn)
                it += 1
                if fn is None:
                    # shorten the step toward the domain edge; when it has
                    # shrunk to nothing the target lies beyond the edge
                    # (the error keeps its sign up to it)
                    direction = direction ** 0.5
                    if abs(np.log(direction)) < 1e-6:
                        raise RuntimeError(
                            f"{label} search could not bracket the target: "
                            f"the target error keeps its sign ({f:.3e} at "
                            f"{x:.6g}) up to the edge of the search "
                            f"variable's domain ({domain_hits[-1][1]}); the "
                            "target is not reachable with this search "
                            "variable")
                    continue
                if abs(fn) <= tol:
                    return xn, it
                if fn * f < 0.0:
                    bracket = (x, f, xn, fn)
                    break
                x, f = xn, fn
    if bracket is None:
        raise RuntimeError(
            f"{label} search could not bracket the target in {it} "
            "super-iterations (the target may be unreachable, or the target "
            "observable non-monotone in the search variable); check the "
            "target value")

    a, fa, b, fb = bracket
    ra, rb = fa, fb                 # the MEASURED errors at a and b (the
    #                                 Illinois weighting rescales fa only)
    while it < itlimit:
        c = b - fb * (b - a) / (fb - fa)          # false-position step
        fc = rf(c)
        it += 1
        if verbose and (it <= 5 or it % 5 == 0):
            print(f"    {label} super-it {it}: search = {c:.6g}, "
                  f"target error = {fc:.3e}")
        if abs(fc) <= tol:
            return c, it
        if abs(b - a) <= 1e-13 * abs(c):
            # the bracket collapsed to round-off width with the error
            # still above tolerance: there is no root to machine precision
            # here. Accepting c (the pre-review behaviour) wrote a state
            # with an O(1) target error as the search result (review
            # 6 Oct 2026, #41). Two causes: a noise-limited readout (the
            # error HAS shrunk by orders, it just scatters above
            # super_tolerance), or a JUMP in the target across the bracket
            # (a branch switch: spinodal, evaporation, a droplet changing
            # shape) -- never paper over the latter by loosening the
            # tolerance. Which one is told by the readouts clustered at c
            # (_classify_readouts), never by how far the search started.
            lo, hi = (a, ra), (b, rb)
            kind, floor = _classify_readouts(probes, c)
            if kind == "noise":
                hint = ("the error is noise-limited at ~"
                        f"{floor:.1e} (the readouts at this point scatter "
                        "by their own size between converged inner "
                        "solves); if that offset is acceptable set "
                        "'newton : ... : super_tolerance : "
                        f"{3.0 * floor:.0e}'")
            elif kind == "jump":
                hint = ("the target error JUMPS across this point (repeated "
                        "readouts on each side agree, with opposite signs: "
                        "a discontinuity in the target, likely a branch "
                        "switch, e.g. a spinodal, evaporation or a shape "
                        "change of the converged state); the target value "
                        "is not reachable on a continuous branch from this "
                        "start -- change the target, or approach it with a "
                        "scan from the other side. Loosening "
                        "super_tolerance would accept a wrong state")
            else:
                hint = ("too few readouts at this point to tell solver "
                        "noise from a jump in the target (a branch "
                        "switch); rerun with a tighter inner "
                        "'newton : ... : tolerance': noise shrinks with it, "
                        "a jump does not. Do not loosen super_tolerance "
                        "before that check: across a jump it would accept "
                        "a wrong state")
            raise RuntimeError(
                f"{label} search: the bracket collapsed at search value "
                f"{c:.15g} with target error {fc:.3e} > super_tolerance "
                f"{tol:.1e} (errors at the bracket ends: {lo[1]:.3e} at "
                f"{lo[0]:.15g}, {hi[1]:.3e} at {hi[0]:.15g}); {hint}")
        if fc * fb < 0.0:
            a, fa, ra = b, fb, rb
        else:
            fa *= 0.5                              # Illinois down-weight
        b, fb, rb = c, fc, fc
    raise RuntimeError(
        f"{label} search did not converge in {itlimit} super-iterations "
        f"(target error {fb:.2e} > {tol:.1e}); raise super_iterationlimit "
        "or give a better initial value")


def _grid_shape(lat):
    """The padded grid of a lattice as a shape tuple: `LatticeND.pdims`
    (C-order storage, one ghost layer on both ends of every axis), or (M,)
    for the 1-gradient `Lattice1D`. Two lattices with the same M but a
    different shape (an N-D axis swap) do NOT share a grid."""
    pdims = getattr(lat, "pdims", None)
    return tuple(pdims) if pdims else (lat.M,)


def _remap_layers(x_old, shape_old, shape_new):
    """Adapt a converged potential stack to a changed layer count, as an
    initial guess only: keep the lower-wall half from the lower end and the
    upper-wall half from the upper end (so both surface regions survive a
    two-wall compression), pad the middle with u = 0 (bulk) when growing.
    Works in refined (fjc-internal) units since M includes the ghosts.

    `shape_old` / `shape_new` are the padded grids (`_grid_shape`): (M,) on
    a 1-gradient lattice, `pdims` on LatticeND. The two-wall rule is applied
    PER AXIS, so every kept cell stays at its lattice coordinate. Before
    v1.4.4 an N-D block was split as one flat 1-D column, which sheared the
    seed across the box whenever an inner axis changed (an n_layers_y scan
    converged a droplet onto the two-half-droplet branch, 0.68 kT higher,
    with no note). On (M,) the rule is the historical 1-D split, bit for
    bit.

    The iteration vector is a stack of equal-length (M) blocks: one potential
    field per iteration species, plus a trailing psi block when the system is
    CHARGED (system.n_var adds one more M). All blocks are spatial profiles, so
    every block -- u fields AND psi -- is remapped the same way; the number of
    blocks is inferred from the vector length (it would miss the psi block
    for charged/weak systems if taken from the species count). Returns None
    if the length is not an integer number of M-blocks, or the grids differ
    in dimension, so the caller falls back to a cold start rather than
    crashing."""
    shape_old, shape_new = tuple(shape_old), tuple(shape_new)
    M_old = int(np.prod(shape_old))
    if (M_old <= 0 or x_old.size % M_old != 0
            or len(shape_old) != len(shape_new)):
        return None
    n_blocks = x_old.size // M_old
    Xo = x_old.reshape((n_blocks,) + shape_old)
    Xn = np.zeros((n_blocks,) + shape_new)
    src, dst = [np.arange(n_blocks)], [np.arange(n_blocks)]
    for m_old, m_new in zip(shape_old, shape_new):
        k = min(m_old, m_new)
        lo = k // 2
        hi = k - lo
        src.append(np.r_[0:lo, m_old - hi:m_old])
        dst.append(np.r_[0:lo, m_new - hi:m_new])
    Xn[np.ix_(*dst)] = Xo[np.ix_(*src)]
    return Xn.ravel()


def _seed_by_species(x_old, sys_old, sys_new):
    """Warm seed across a CHANGED iteration-species list on the same grid
    (a start that adds a trace cosolvent, a new pinned type, ...): copy
    each species' potential by NAME and zero-seed the new ones, carrying
    the psi / beta blocks when both systems have them -- the Namics Guess
    routine also copies by segment/state name. The plain cold start this
    replaces dropped a symmetry-broken state onto the uniform root (u = 0
    is an exact fixed point of a restricted molecule in a mirror box;
    review 6 Oct 2026, #42). Initial-guess only. Returns None when x_old
    does not have sys_old's layout."""
    M = sys_new.lat.M
    old_names = [sp.name for sp in sys_old.it_species]
    off = len(old_names) * M
    if x_old.size < off:
        return None
    blocks = x_old[:off].reshape(len(old_names), M)
    parts = [blocks[old_names.index(sp.name)] if sp.name in old_names
             else np.zeros(M) for sp in sys_new.it_species]
    for flag in ("charged", "constraintfields"):
        old_part = None
        if getattr(sys_old, flag, False):
            old_part = x_old[off:off + M]
            off += M
        if getattr(sys_new, flag, False):
            parts.append(old_part if old_part is not None else np.zeros(M))
    if off != x_old.size:
        return None
    return np.concatenate(parts)


def _warm_seed(x_prev, sys_old, sys_new, x_before=None):
    """The warm seed for `sys_new` from `x_prev`, the converged solution of
    `sys_old` (the previous scan step or start). Initial-guess only: it
    cannot change what a converged solution satisfies.

      - FJC_choices changed          -> None (cold; different structure)
      - species changed, same grid   -> `_seed_by_species` (copy by name)
      - same species, grid changed   -> `_remap_layers` per axis (n_layers,
                                        n_layers_x/y/z, or an N-D reshape
                                        at the same M)
      - same grid, layout changed    -> `_seed_by_species` (psi / beta
                                        toggled: each block by name; the
                                        old tail append/truncate moved the
                                        beta block into psi when charge
                                        toggled under a delta constraint)
      - same grid and layout         -> x_prev, or the secant prediction
                                        2 x_prev - x_before when the caller
                                        passes the step before (`x_before`)
    Returns (seed, plain, note): `plain` is True only when the seed is
    x_prev's own layout on the same grid (a secant prediction across steps
    is valid only then); `note` explains a COLD seed (seed None) for the
    caller to print."""
    if x_prev is None or sys_old is None:
        return None, False, None
    if sys_new.lat.fjc != sys_old.lat.fjc:
        return None, False, ("FJC_choices changed -- starting COLD (no warm "
                             "seed across a lattice refinement change)")
    nv = sys_new.n_var()
    shape_old, shape_new = _grid_shape(sys_old.lat), _grid_shape(sys_new.lat)
    same_grid = shape_old == shape_new
    seg_old = tuple(s.name for s in sys_old.it_species)
    seg_new = tuple(s.name for s in sys_new.it_species)
    plain, note = False, None
    if seg_new != seg_old:
        # the iteration-species list changed (a species added or removed):
        # warm by NAME on the same grid, else say so
        seed = (_seed_by_species(x_prev, sys_old, sys_new)
                if same_grid else None)
        if seed is None:
            note = ("the iteration species AND the grid changed -- "
                    "starting COLD; a symmetry-broken previous state may "
                    "not survive (change one at a time to keep the warm "
                    "start)" if not same_grid else
                    "the iteration species changed and the previous "
                    "solution's layout could not be matched -- starting "
                    "COLD; check the output for a branch change")
    elif not same_grid:
        seed = _remap_layers(x_prev, shape_old, shape_new)
        if seed is None or seed.size != nv:
            # never cold-start silently (review 6 Oct 2026, #26): say so,
            # a branch change may follow
            seed = None
            note = ("n_layers changed together with the unknowns' layout "
                    "-- starting COLD; check the output for a branch "
                    "change (change one at a time to keep the warm start)")
    elif x_prev.size != nv:
        # same grid and species, but a block appeared or disappeared (psi
        # and beta can each toggle between starts). Load-bearing for the
        # nucleation-barrier workflow: start 1 nucleates a droplet via a
        # pinned mon, start 2 releases it and adds the constraint -- a cold
        # restart there would find the uniform solution instead.
        seed = _seed_by_species(x_prev, sys_old, sys_new)
        if seed is None or seed.size != nv:
            seed = None
            note = ("the unknowns' layout changed in a way the previous "
                    "solution cannot be mapped onto -- starting COLD; "
                    "check the output for a branch change")
    else:
        seed, plain = x_prev, True
        if x_before is not None and x_before.size == x_prev.size:
            seed = 2.0 * x_prev - x_before
    return seed, plain, note


def run_file(path, verbose=True):
    """Run all calculations in a Namics input file; writes .kal/.pro next
    to the input file. Returns the last System (for interactive use)."""
    opened = []
    try:
        return _run_file(path, verbose, opened)
    finally:
        # also when the run ends in an exception: a caller that keeps the
        # traceback alive (notebook, harness) must not hold a .sfbz
        # container without its archive directory
        for outputs in opened:
            outputs.close()


def _run_file(path, verbose, opened):
    _reset_file_notes()
    calculations = read_input(path)
    _check_first_start(calculations[0])
    from . import sfbz          # lazy: `python -m pysfbox.sfbz`
    for settings in calculations:
        sfbz.options(settings)  # a bad output : sfbz flag raises upfront
    base = os.path.splitext(path)[0]
    # file-path keywords ('guess_inputfile') resolve next to the .in file,
    # like the output files, not against the process CWD
    base_dir = os.path.dirname(os.path.abspath(path))
    system = None
    n_starts = len(calculations)

    # typo guard: settings accumulate, so the LAST calculation is the union
    # of every start block -- one validation pass covers the whole file.
    # Advisory only (never raises): SFBox-dialect inputs keep running, but a
    # misspelled parameter is no longer silent.
    if verbose:
        for w in validate_settings(calculations[-1]):
            print(f"  warning: input: {w}")

    # Warm-start continuously through the whole file -- across var steps AND
    # across `start` blocks -- exactly like Namics (multiple starts run
    # warm-started in one process). This is load-bearing for continuation
    # scans (e.g. ramping chi or a co-solvent into a hard regime) and for
    # symmetry-broken states (a freed collapsed layer must inherit the
    # previous profile, not restart from the trivial uniform solution).
    # Two refinements on top of the plain previous-solution seed:
    # - when only n_layers changed (same segments, same fjc), the previous
    #   potentials are remapped onto the new grid instead of cold-starting
    #   (load-bearing for wall-separation scans);
    # - within one var scan, from the third step on, a secant extrapolation
    #   x0 = 2 x_k - x_{k-1} predicts the next step (parameter ramps).
    # Both only shape the initial guess; they cannot change what a converged
    # solution satisfies.
    x_prev = None
    x_scan_prev = None          # solution of the step before x_prev, same scan
    search_carry = {}           # search tuple -> root found in a prior start
    structure_prev = {}         # mol name -> max|phi - phibulk| of last state
    seed_uniform = []           # starts a cold retry after a failed file
    #                             seed left on the uniform root (summary)
    first_guess_kind = None     # sys initial_guess of the first calculation
    late_guess_noted = False    # the 'later-start seed ignored' note, once
    # ONE .kal column list for the whole file, from the final accumulated
    # settings (Namics loads every kal line of the input into one table:
    # oracle-checked 7 Oct 2026, a column declared in start 2 is filled in
    # start 1's row too). Building it per start misaligned the rows: the
    # header is written once, so a kal line added or repeated in a later
    # start shifted that start's values under the wrong labels (review
    # 6 Oct 2026, #44). A start still writes a row only once kal output is
    # declared (as in Namics: no row for starts before the first kal line).
    for st in calculations:           # a write-flag typo raises before
        for kind in _OUTPUT_KINDS:     # the first solve, in any start
            _output_write(st, kind)
    kal_columns = _output_specs(calculations[-1], "kal")
    outputs = _Outputs(base, path,
                       [f"{k}:{n}:{p}" for k, n, p in kal_columns])
    opened.append(outputs)
    for start_i, settings in enumerate(calculations, 1):
        _reset_start_notes()
        kal_specs = kal_columns if _output_specs(settings, "kal") else []
        pro_specs = _output_specs(settings, "pro")
        # `.dist` (PySFBox extension): length-distribution dump for
        # polydisperse molecules, `dist : mol : <name> : f`
        dist_specs = _output_specs(settings, "dist")
        pro_bounds = _pro_write_bounds(settings)
        newton = _newton_options(settings)
        plan = _var_plan(settings)
        has_var = plan is not None
        if has_var:
            _check_layer_grid(settings, plan)
        if has_var:
            _check_scan_domain(settings, plan)
            _check_alias_compositions(settings, plan)
        steps = plan[3] if has_var else [None]
        # `var : ... : extrapolate : false` switches off the secant
        # predictor x0 = 2 x_k - x_{k-1} of this scan; every step then
        # starts from the previous solution as it is (like a ladder of
        # start blocks). Where the profiles respond nonlinearly to the
        # scanned parameter (an interface moving through the lattice, a
        # stiff charged ladder) the extrapolated seed leaves the Newton
        # basin: measured 5.2x more warm JFNK steps per step on a charged
        # spherical theta ladder, ~2.6x more pseudohessian iterations on a
        # growing droplet. The predictor stays the default for benign ramps.
        extrapolate = True
        if has_var:
            scan_block = _var_roles(settings)[0]
            if scan_block is not None:
                extrapolate = parse_bool(last(scan_block[1], "extrapolate"),
                                         "var : extrapolate", True)

        x_scan_prev = None
        _, search, target = _var_roles(settings)
        super_opts = _super_options(settings) if search is not None else None
        if search is not None and search in search_carry:
            # continuation across starts (a theta sweep re-triggering the
            # search each start): begin at the PREVIOUS start's root rather
            # than the file's declared value -- the sweep analogue of the
            # x_prev field warm start. The root is unique, so this changes
            # only the path; a fresh bracket from the declared value costs
            # 3-6 extra full solves per sweep step.
            _set_search(settings, search, search_carry[search])

        for subl, value in enumerate(steps):
            if has_var:
                key, name, prop, _ = plan
                v = int(value) if float(value).is_integer() else value
                _set_scan_value(settings, key, name, prop, v)
                tag = f" [{key}:{name}:{prop} = {v}]"
            else:
                tag = ""

            cold_retry = [False]      # set when _solve_with retries cold

            def _solve_with(built, seed, warm_started):
                """Solve an already-built System from `seed`, retrying once
                from the previous converged solution if a fancy seed fails.
                `warm_started` marks a continuation from a converged solution
                (the seed derives from x_prev): only such a solve runs the
                JFNK primary of `method : jfnk-warm`."""
                nv = built.n_var()
                s = seed if (seed is not None and seed.size == nv) else None
                try:
                    return built.solve(x0=s, warm_start=warm_started,
                                       **newton)
                except (NotImplementedError, InputAuditError):
                    # a gated feature/solver combination, or a refused
                    # state (the post-solve input audit), is not a failed
                    # seed: a retry would raise the same, after a misleading
                    # "seeded solve FAILED" line
                    raise
                except RuntimeError as e:
                    fb = (x_prev if x_prev is not None
                          and x_prev.size == nv else None)
                    if fb is not None and s is not None \
                            and np.array_equal(fb, s):
                        raise                 # the retry would repeat it
                    if s is None and fb is None:
                        raise
                    # NAME the retry: silently swallowing the seeded
                    # attempt's failure can hide a wrong-branch result -- a
                    # seeded solve that failed here and was retried COLD can
                    # "converge in 1 iteration" onto the uniform fixed
                    # point, which reads as success. A restricted system's
                    # uniform state is an exact cold fixed point, so a cold
                    # retry can look perfect while being a different branch.
                    print(f"start {start_i}{tag}: seeded solve FAILED "
                          f"({e}); retrying from "
                          f"{'the previous solution' if fb is not None else 'COLD (x = 0)'}"
                          + (" -- a cold retry of a restricted system can "
                             "land on the UNIFORM branch and still report "
                             "convergence; check the output profiles"
                             if fb is None else ""))
                    # warm_start only for a real previous solution: a cold
                    # retry flagged warm would run the JFNK root finder
                    # cold under method : jfnk-warm
                    cold_retry[0] = cold_retry[0] or fb is None
                    return built.solve(x0=fb, warm_start=fb is not None,
                                       **newton)

            system_prev_step = system     # previous step's/start's System
            system = System(settings, base_dir=base_dir)
            # the warm seed (`_warm_seed`): x_prev reused when nothing
            # structural changed, else remapped / copied by name / cold
            # with a printed note. Within one var scan, from the third step
            # on, a secant extrapolation predicts parameter-ramp steps.
            x_before = (x_scan_prev if (extrapolate and has_var and subl >= 2)
                        else None)
            seed, seed_plain, note = _warm_seed(x_prev, system_prev_step,
                                                system, x_before)
            if note:
                print(f"start {start_i}{tag}: {note}")
            # a warm continuation (seed derived from a previous CONVERGED
            # solution); captured BEFORE the analytic initial_guess seed,
            # which is a cold start
            warm_started = seed is not None
            seed_struct = {}
            guess_kind = _sys_last(system.settings, "initial_guess")
            if start_i == 1 and subl == 0:
                first_guess_kind = guess_kind
            elif (subl == 0 and not late_guess_noted
                  and guess_kind == "file"
                  and guess_kind != first_guess_kind):
                # Namics semantics: initial_guess acts on the first
                # calculation only, so a seed declared in a later start is
                # ignored -- say so instead of silently warm-starting
                print(f"start {start_i}{tag}: note: 'sys : initial_guess : "
                      f"{guess_kind}' declared after the first calculation "
                      "is ignored (initial_guess acts on the first "
                      "calculation only, as in Namics); this start "
                      "warm-starts from the previous one. Seed it in its "
                      "own input instead.")
                late_guess_noted = True
            if seed is None and start_i == 1 and subl == 0:
                # analytic initial guess (sys : initial_guess : ...), applied
                # to the first calculation only, exactly like Namics
                seed = system.initial_guess()
                if seed is not None and guess_kind == "file":
                    seed_struct = _seed_structure(system)

            if search is None:
                try:
                    x, it, err = _solve_with(system, seed, warm_started)
                except RuntimeError as e:
                    print(f"start {start_i}{tag}: {e}")
                    raise
            else:
                # super-iteration: a scalar regula falsi drives the target
                # observable to its value by adjusting the search variable;
                # every residual evaluation is a full SCF solve (Namics
                # SuperIterate). Each solve warm-starts from the previous one.
                cap = {}
                warm = [seed]

                def resid(X):
                    _set_search(settings, search, X)
                    built = System(settings, base_dir=base_dir)
                    # after the first, warm[0] is the previous search iterate
                    # (a continuation)
                    xx, itc, errc = _solve_with(
                        built, warm[0], warm_started or warm[0] is not seed)
                    warm[0] = xx
                    cap["sys"], cap["x"] = built, xx
                    cap["it"], cap["err"] = itc, errc
                    return _target_error(built, target)[0]

                try:
                    x_root, super_it = _regula_falsi(
                        resid, _search_start(settings, search),
                        super_opts["tolerance"], super_opts["deltamax"],
                        super_opts["iterationlimit"], verbose,
                        f"start {start_i}{tag}")
                except RuntimeError as e:
                    print(f"start {start_i}{tag}: {e}")
                    raise
                system, x = cap["sys"], cap["x"]
                it, err = cap["it"], cap["err"]
                _set_search(settings, search, x_root)
                search_carry[search] = x_root
                if verbose:
                    print(f"start {start_i}{tag}: search "
                          f"{search[1]}:{search[2]} -> {x_root:.6g} "
                          f"in {super_it} super-iterations")
            # a secant prediction needs x_{k-1} and x_k on one grid and
            # layout: only a step seeded plainly from x_prev qualifies (an
            # N-D reshape at the same M kept the size and used to pass)
            x_scan_prev = x_prev if (has_var and seed_plain) else None
            x_prev = x
            if verbose:
                phit_dev = np.abs(system.phitot * system.ksam
                                  + (1 - system.ksam) - 1).max()
                print(f"start {start_i}{tag}: converged in {it} iterations, "
                      f"max|g| = {err:.1e}, max|phi_T-1| = {phit_dev:.1e}")
            flat_after_seed = []
            for mname, mm in system.molecules.items():
                mdev = float(np.abs(mm.phi[system.lat.interior]
                                    - mm.phibulk).max())
                if (cold_retry[0] and mdev < 1e-6
                        and seed_struct.get(mname, 0.0) > 1e-3):
                    # a failed FILE seed retried cold onto the uniform root
                    # of the first calculation: structure_prev is still
                    # empty there, so the note below never fires and the
                    # row would read as a clean 1-iteration convergence;
                    # reported once below
                    flat_after_seed.append(
                        f"{mname} {seed_struct[mname]:.2g} -> {mdev:.0e}")
                    structure_prev[mname] = mdev
                    continue
                if (mm.freedom == "restricted" and mdev < 1e-6
                        and structure_prev.get(mname, 0.0) > 1e-3):
                    # the uniform state of a restricted molecule in a box
                    # without walls is an EXACT fixed point, reachable from
                    # a cold or poor seed even where it is unstable
                    # (review 6 Oct 2026, #42)
                    print(f"  note: mol {mname} (restricted) converged to "
                          f"the uniform state (max|phi - phibulk| = "
                          f"{mdev:.1e}) after a structured previous state. "
                          "If a parameter change crossed the binodal that "
                          "is the physical result; otherwise the solver "
                          "landed on the trivial root (u = 0 is exact for "
                          "it) -- keep the run warm-started (change one "
                          "thing per start), or seed it in its own input "
                          "('sys : initial_guess' acts on the first "
                          "calculation only).")
                structure_prev[mname] = mdev
            if flat_after_seed:
                gname = _sys_last(system.settings, "guess_inputfile")
                print(f"start {start_i}{tag}: WARNING the file seed "
                      f"({gname}) was structured, but the state after the "
                      "COLD retry is uniform (phi range in the seed -> "
                      "max|phi - phibulk| now: "
                      + ", ".join(flat_after_seed) + ") -- almost certainly "
                      "the trivial root, not the answer. Try the seed with "
                      "'newton : method : jfnk' (not jfnk-warm, which stays "
                      "inert on a first solve), a smaller deltamax, or a "
                      "seed closer to this system.")
                seed_uniform.append(f"start {start_i}{tag}")
            # delta-constraint naming trap: phi_ratio pins a DIFFERENCE;
            # when the converged mask is not binary the declared value is
            # NOT the local ratio there -- name it (once per start)
            if subl == 0 and system.constraintfields:
                dnote = system.delta_ratio_note()
                if dnote:
                    print(dnote)
            outputs.write(
                settings, system, start_i, subl, kal_specs, pro_specs,
                pro_path(base, n_starts, start_i, subl, has_var), pro_bounds,
                scan=(tag.strip(" []").split(" = ") if tag else None))
            if dist_specs:
                write_dist(dist_path(base, n_starts, start_i, subl, has_var),
                           dist_specs, system)
    if seed_uniform:
        print(f"WARNING {path}: {len(seed_uniform)} calculation(s) landed on "
              "the uniform root after a failed file seed: "
              + ", ".join(seed_uniform) + " (see the warnings above; the "
              "output rows of those calculations are most likely not the "
              "intended state)")
    outputs.close()
    return system


def _seed_structure(system):
    """Per molecule: the largest interior phi range among its segment
    types in a file seed just applied by `System.initial_guess` (states
    summed) -- the 'structured before' reference that the uniform-root
    check needs on the first calculation, where no previous state exists."""
    iv = np.asarray(system.lat.interior, dtype=bool).ravel()
    out = {}
    for mname, mm in system.molecules.items():
        r = 0.0
        for s in {id(s): s for s in mm.seq}.values():
            if s.freedom == "frozen":
                continue
            phi = sum(st.phi for st in s.states) if s.states else s.phi
            phi = np.asarray(phi, dtype=float).ravel()[iv]
            if phi.size:
                r = max(r, float(phi.max() - phi.min()))
        out[mname] = r
    return out
