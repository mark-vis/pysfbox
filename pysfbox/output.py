"""Namics-format output writers (.kal and .pro).

Formats follow Namics output.cpp / LGrad1::PutProfiles:
- .kal: one file per input (basename.kal), tab-separated; header line of
  `key:name:prop` labels written when the file is created; one row per
  calculation / var step; reals as %.16e, ints as %i, strings bare, unknown as NiN.
- .pro: header `x` + `key:name:prop` labels; rows: physical coordinate
  (offset_first_layer + z - 0.5, like Namics) as %e, profile values as
  %.20g; one file per profile dump, numbered basename.pro /
  basename_<j>.pro / basename_<start>_<j>.pro.
"""

import os

import numpy as np


def kal_path(base):
    return base + ".kal"


def pro_path(base, n_starts, start, subl, has_var):
    if n_starts == 1 and not has_var:
        return f"{base}.pro"
    if n_starts == 1 and has_var:
        return f"{base}_{subl}.pro"
    if n_starts > 1 and not has_var:
        return f"{base}_{start}.pro"
    return f"{base}_{start}_{subl}.pro"


def dist_path(base, n_starts, start, subl, has_var):
    """`.dist` files are numbered exactly like `.pro`."""
    return pro_path(base, n_starts, start, subl, has_var)[:-4] + ".dist"


def write_dist(path, specs, system):
    """Length-distribution dump (PySFBox extension): spec lines
    `dist : mol : <name> : f` write, for each requested POLYDISPERSE
    molecule, the whole-chain length distribution as columns
    N, number fraction f(N), weight fraction w(N) = N f(N)/sum(N f) --
    the DECLARED side -- plus (30 Jul 2026) the realized SYSTEM and BULK
    sides f_sys/w_sys/f_bulk/w_bulk from Molecule.dual_distributions
    (restricted declares the system side, free the bulk side; the other
    is the fractionation result). Rows span the distribution's support.
    Non-polydisperse molecules are skipped with a warning (their
    'distribution' is a delta at N)."""
    cols, labels = [], []
    for k, n, p in specs:
        if k != "mol" or p != "f" or n not in system.molecules:
            print(f"  warning: dist property {k}:{n}:{p} unknown; skipped "
                  "(supported: dist : mol : <name> : f)")
            continue
        m = system.molecules[n]
        if not getattr(m, "poly", False):
            print(f"  warning: mol '{n}' is monodisperse (no dispersity); "
                  "dist output skipped")
            continue
        f = np.asarray(m.f, dtype=float)
        f = f / f.sum()
        w = np.arange(len(f)) * f
        w = w / w.sum()
        d = m.dual_distributions()
        full = {}
        for key in ("f_sys", "w_sys", "f_bulk", "w_bulk"):
            arr = np.zeros(len(f))
            arr[d["n"]] = d[key]
            full[key] = arr
        cols.append((f, w, full))
        labels.append(n)
    if not cols:
        return
    lo = min(int(np.nonzero(f > 0)[0][0]) for f, _, _ in cols)
    hi = max(int(np.nonzero(f > 0)[0][-1]) for f, _, _ in cols)
    with open(path, "w") as fp:
        fp.write("N\t" + "\t".join(
            f"mol:{n}:f\tmol:{n}:w\tmol:{n}:f_sys\tmol:{n}:w_sys"
            f"\tmol:{n}:f_bulk\tmol:{n}:w_bulk" for n in labels) + "\n")
        for N in range(lo, hi + 1):
            row = [f"{N:d}"]
            for f, w, full in cols:
                vals = [f[N] if N < len(f) else 0.0,
                        w[N] if N < len(w) else 0.0] + [
                    full[key][N] if N < len(full[key]) else 0.0
                    for key in ("f_sys", "w_sys", "f_bulk", "w_bulk")]
                row.extend(f"{v:.16e}" for v in vals)
            fp.write("\t".join(row) + "\n")


def collect_kal(specs, system):
    """One kal row as data: a list of (kind, value), kind in 'int' / 'real'
    / 'string' / 'nin' (value None). Prints the NiN notes; the text writer
    and the .sfbz container (sfbz.py) both format this one list, so a
    property is evaluated once per row."""
    row = []
    for k, n, p in specs:
        typ, val = system.get_value(k, n, p)
        if typ in ("int", "real", "string"):
            row.append((typ, val))
        elif typ == "unknown":
            # no such property (System.get_value's fall-through)
            row.append(("nin", None))
            print(f"  warning: kal property {k}:{n}:{p} unknown -> NiN")
        else:
            # a RECOGNISED property with no value for this state (a
            # gate; most print their reason first): a neutral line, so
            # a deliberate NiN never reads like a typo and a silent
            # gate still leaves a trace
            row.append(("nin", None))
            print(f"  note: kal property {k}:{n}:{p} has no value for "
                  "this state -> NiN")
    return row


def format_kal_row(row):
    """The Namics text of a collect_kal row: reals %.16e, ints %i, strings
    bare (like Namics' %s), no value NiN."""
    fields = []
    for typ, val in row:
        if typ == "int":
            fields.append(f"{val:d}")
        elif typ == "real":
            fields.append(f"{val:.16e}")
        elif typ == "string":
            fields.append(str(val))
        else:
            fields.append("NiN")
    return "\t".join(fields) + "\n"


def open_kal(path, specs, new_file):
    """Open a .kal for writing rows: a new file (or a missing one) is
    truncated and gets the header line, an existing one is appended to.
    Returns the open file object; the caller writes rows with
    write_kal_row and closes it."""
    if new_file or not os.path.exists(path):
        fp = open(path, "w")
        fp.write("\t".join(f"{k}:{n}:{p}" for k, n, p in specs) + "\n")
        return fp
    return open(path, "a")


def write_kal_row(fp, row):
    """One collect_kal row on an open .kal, flushed at once so the file on
    disk always holds every finished state (live tailing, killed runs)."""
    fp.write(format_kal_row(row))
    fp.flush()


def write_kal(path, specs, system, new_file, row=None):
    """specs: list of (key, name, prop); row: a collect_kal result to
    reuse (else collected here). Opens and closes the file per call; a
    run keeps one handle open instead (runner._Outputs)."""
    if row is None:
        row = collect_kal(specs, system)
    with open_kal(path, specs, new_file) as fp:
        write_kal_row(fp, row)


def collect_pro(specs, system, write_bounds=False):
    """The profile dump as data: (labels, axes, values). 1-gradient: axes
    = [x], the physical coordinate of every written row (interior, or with
    write_bounds the fjc ghost layers too), values of shape (ncols, rows).
    N-D: axes = the per-axis cell-centre coordinates of the interior,
    values of shape (ncols, nx, ny[, nz]). Unknown properties are skipped
    with a warning."""
    lat = system.lat
    nd = getattr(lat, "gradients", 1) > 1
    cols, labels = [], []
    for k, n, p in specs:
        prof = system.get_profile(k, n, p)
        if prof is None:
            print(f"  warning: pro property {k}:{n}:{p} unknown; skipped")
            continue
        if write_bounds and not nd:
            prof = system.fill_profile_bounds(k, n, p, prof)
        cols.append(prof)
        labels.append(f"{k}:{n}:{p}")
    if nd:
        interior = lat.iv                 # fjc-deep ghost bands excluded
        axes = []
        for a in range(lat.gradients):
            _, _, ctr, _ = lat._axis_geom(a)
            axes.append(np.ravel(ctr)[interior[a]].copy())
        shape = tuple(len(ax) for ax in axes)
        values = np.empty((len(cols),) + shape)
        for j, c in enumerate(cols):
            values[j] = np.asarray(c).reshape(lat.pdims)[interior]
        return labels, axes, values
    a = 0 if write_bounds else lat.fjc        # first site written (Namics)
    x = np.arange(a, lat.M - a)               # refined site index
    # physical coordinate incl. the radial domain offset (Namics
    # LGrad1.cpp:243 prints offset + (k-0.5)/fjc; 0 for planar and
    # unset offsets, so this only shows on offset curved lattices
    # -- and matches the N-D writer's offset-inclusive radial axis)
    coord = lat.offset + (x - lat.fjc + 0.5) / lat.fjc
    values = np.empty((len(cols), len(x)))
    for j, c in enumerate(cols):
        values[j] = np.asarray(c)[x]
    return labels, [coord], values


def write_pro(path, specs, system, write_bounds=False, data=None):
    """specs: list of (key, name, prop). Writes the interior layers; with
    write_bounds (Namics `output : pro : write_bounds : true`) also writes the
    fjc ghost layers on each side (Namics LGrad1::PutProfiles: `a = 0` if
    writebounds else `fjc`, rows x = a .. M-a, coord = offset +
    (x-fjc+0.5)/fjc). Ghost
    values are filled per the boundary condition (System.fill_profile_bounds),
    so they match Namics rather than the zeroed stored ghosts. data: a
    collect_pro result to reuse (else collected here)."""
    if data is None:
        data = collect_pro(specs, system, write_bounds)
    with open(path, "w") as fp:
        write_pro_text(fp, *data)


def write_pro_text(fp, labels, axes, values):
    """The Namics .pro text of a collect_pro result. 1-gradient: `x` + one
    row per site. N-D: leading cell-centre coordinate columns (x, y[, z]),
    one row per interior cell in C order; Cartesian/radial coordinates in
    bond lengths, radial ones offset-inclusive (like the 1-gradient offset
    + z-0.5); angular axes (theta, phi) in radians."""
    names = ["x", "y", "z"][:len(axes)]
    fp.write("\t".join(names) + "\t" + "\t".join(labels) + "\n")
    shape = tuple(len(ax) for ax in axes)
    grids = np.meshgrid(*axes, indexing="ij") if len(axes) > 1 else axes
    coord_cols = [np.ravel(g) for g in grids]
    val_cols = [np.ravel(v) for v in values]
    for i in range(int(np.prod(shape))):
        row = [f"{cc[i]:e}" for cc in coord_cols]
        row += [f"{vc[i]:.20g}" for vc in val_cols]
        fp.write("\t".join(row) + "\n")


def read_pro(path):
    """Inverse of write_pro (PySFBox extension, for
    'sys : initial_guess : file'): returns (coord, columns) where coord is
    the x column (1-gradient: the physical coordinate offset + z_phys) or
    the (rows, gradients) coordinate array (N-D), and columns is
    {'key:name:prop': array}. Header columns without a ':' are the
    coordinate columns ('x', or 'x','y'[,'z'])."""
    with open(path) as fp:
        header = fp.readline().rstrip("\n").split("\t")
        rows = [ln.rstrip("\n").split("\t") for ln in fp if ln.strip()]
    n_coord = sum(1 for h in header if ":" not in h)
    labels = header[n_coord:]
    data = np.array(rows, dtype=float)
    # 1-gradient: coord is the x column; N-D: coord is the (rows, gradients)
    # array of cell-centre coordinates, one row per interior cell in C
    # order -- exactly what the N-D writer writes
    coord = data[:, 0] if n_coord == 1 else data[:, :n_coord]
    columns = {lab: data[:, n_coord + j] for j, lab in enumerate(labels)}
    return coord, columns
