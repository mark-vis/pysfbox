#!/usr/bin/env python
"""Branched (tree) molecules on LatticeND -- validation by exact
dimensional reduction: a y-uniform 2D run must reproduce the 1-D result at
the solver floor. Checks:
  1  y-uniform 2D nested-bracket side chains (tests/branched_brackets.in) ==
     1-D kal values (theta-like columns scale by n_layers_y);
  2  y-uniform 2D comb (tests/branched_comb.in) == 1-D;
  3  the genuinely 2D patch-grafted star (tests/branched_2d_patch.in):
     mass balance theta_A/theta = 48/53, theta_G/theta = 4/53.
Run:  python tests/nd_tree_anchors.py     (from the repo root)
"""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pysfbox.runner import run_file    # noqa: E402

NY = 3
failures = []


def check(ok, label, detail):
    print(f"    [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    if not ok:
        failures.append(label)


def to_2d(src, dst):
    """Rewrite a planar 1-D input as a y-uniform 2D one (theta/n x NY)."""
    s = open(src).read()
    s = s.replace("geometry : planar", "geometry : flat")
    s = re.sub(r"lat : (\w+) : gradients : 1", r"lat : \1 : gradients : 2", s)
    s = re.sub(r"lat : (\w+) : n_layers : (\d+)",
               r"lat : \1 : n_layers_x : \2\nlat : \1 : n_layers_y : %d" % NY, s)
    s = re.sub(r"lat : (\w+) : lowerbound : (\w+)",
               r"lat : \1 : lowerbound_x : \2\nlat : \1 : lowerbound_y : mirror\n"
               r"lat : \1 : upperbound_y : mirror", s)
    s = re.sub(r"lat : (\w+) : upperbound : (\w+)", r"lat : \1 : upperbound_x : \2", s)
    if "gradients : 2" not in s:
        s = s.replace("geometry : flat", "gradients : 2\nlat : flat : geometry : flat", 1)
    s = re.sub(r"(mol : \w+ : (?:theta|n) : )([\d.eE+-]+)",
               lambda m: m.group(1) + "%.17g" % (NY * float(m.group(2))), s)
    if re.search(r"lowerbound_x : surface", s):
        s = re.sub(r"frozen_range : 1;1\b", "frozen_range : lowerbound", s)
    else:                        # a frozen first layer in a mirror box
        s = re.sub(r"frozen_range : 1;1\b", "frozen_range : 1,1;1,%d" % NY, s)
    open(dst, "w").write(s)


def kal(path):
    h = open(path).readline().split()
    v = np.loadtxt(path, skiprows=1, ndmin=2)
    return h, v


def compare(name, tmp):
    src = os.path.join(ROOT, "tests", name + ".in")
    d1 = os.path.join(tmp, name + "_1d.in"); d2 = os.path.join(tmp, name + "_2d.in")
    shutil.copy(src, d1); to_2d(src, d2)
    with contextlib.redirect_stdout(io.StringIO()):
        run_file(d1); run_file(d2)
    h, a = kal(d1[:-3] + ".kal"); _, b = kal(d2[:-3] + ".kal")
    scale = np.array([NY if any(k in n for k in ("free_energy",
                                                  "grand_potential", ":GN",
                                                  "theta")) else 1.0
                      for n in h])
    dev = np.abs(a * scale - b) / np.maximum(np.abs(a * scale), 1e-2)
    return dev.max(), h[int(np.argmax(dev.max(axis=0)))]


def main():
    tmp = tempfile.mkdtemp(prefix="nd_tree_")
    print("1. nested brackets, y-uniform 2D vs 1D")
    dev, col = compare("branched_brackets", tmp)
    check(dev < 1e-6, "brackets reduction", f"max rel dev {dev:.2e} ({col})")
    print("2. comb, y-uniform 2D vs 1D")
    dev, col = compare("branched_comb", tmp)
    check(dev < 1e-6, "comb reduction", f"max rel dev {dev:.2e} ({col})")
    print("3. genuinely 2D patch-grafted star: mass balance")
    src = os.path.join(ROOT, "tests", "branched_2d_patch.in")
    d = os.path.join(tmp, "patch.in"); shutil.copy(src, d)
    with contextlib.redirect_stdout(io.StringIO()):
        run_file(d)
    h, v = kal(d[:-3] + ".kal"); r = dict(zip(h, v[0]))
    ok = (abs(r["mol:star:theta"] - 30) < 1e-9
          and abs(r["mon:A:theta"] / 30 - 48 / 53) < 1e-9
          and abs(r["mon:G:theta"] / 30 - 4 / 53) < 1e-9)
    check(ok, "patch star mass balance",
          f"theta {r['mol:star:theta']:.12g}, A/theta {r['mon:A:theta']/30:.12g}, "
          f"G/theta {r['mon:G:theta']/30:.12g}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nRESULT:", "PASS" if not failures else f"FAIL {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
