"""Guards for the input typo guard (inputreader.validate_settings): lines
that nothing will consume are reported as warnings before solving.

Two sides must both hold:

1. CLEAN SWEEP: every input in the repository (tests/*.in, doc/logo/*.in)
   produces ZERO warnings -- the validator must never nag about legitimate
   files (including the deliberately-ignored Namics params: save_memory,
   e_info/i_info/s_info/t_info/deltamin, output DOS, overflow_protection,
   output append).
2. POSITIVE CASES: real typos are caught with did-you-mean suggestions --
   a misspelled newton param, a chi naming an undeclared monomer (which
   would otherwise run as chi = 0), an unknown first-level keyword -- and
   the warnings reach stdout on a run_file run, before the first solve.

Also run by tests/run_tests.py as the 'input_validation' case.

    python tests/input_validation.py

Run after touching validate_settings / _KNOWN_PARAMS / _IGNORED_PARAMS, or
after adding a new input keyword to any consumer (add it to _KNOWN_PARAMS,
or the clean sweep fails).
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pysfbox import runner  # noqa: E402
from pysfbox.inputreader import (_KNOWN_PARAMS, read_input,  # noqa: E402
                                 validate_settings)

failures = 0


def check(label, ok, detail=""):
    global failures
    print(f"  {'ok   ' if ok else 'FAIL '} {label}"
          + (f" ({detail})" if detail else ""))
    if not ok:
        failures += 1


def settings_of(text):
    tmp = tempfile.NamedTemporaryFile("w", suffix=".in", delete=False)
    tmp.write(text)
    tmp.close()
    try:
        return read_input(tmp.name)[-1]
    finally:
        os.unlink(tmp.name)


# ---- 1: clean sweep over every repository input -----------------------------
files = sorted(glob.glob(os.path.join(ROOT, "tests", "*.in"))
               + glob.glob(os.path.join(ROOT, "doc", "logo", "*.in")))
noisy = {}
for f in files:
    ws = validate_settings(read_input(f)[-1])
    if ws:
        noisy[os.path.basename(f)] = ws
check(f"clean sweep: {len(files)} repo inputs, zero warnings", not noisy,
      "; ".join(f"{k}: {v[0]}" for k, v in list(noisy.items())[:3]))

# the table must cover what the var-scan validation and the var targets
# accept (one consumer inventory, two readers)
missing = sorted(f"{k} : {p}" for k, ps in runner._SCAN_PARAMS.items()
                 for p in ps if p not in _KNOWN_PARAMS.get(k, ()))
missing += sorted(f"var : {p}" for p in runner._SYS_TARGETS
                  + runner._MOL_TARGETS if p not in _KNOWN_PARAMS["var"])
check("every scannable parameter and var target is a known parameter",
      not missing, ", ".join(missing))

# ---- 2: positive cases ------------------------------------------------------
BASE = """
lat : flat : n_layers : 20
lat : flat : geometry : planar
mon : S : freedom : frozen
mon : S : frozen_range : lowerbound
mon : A : freedom : free
mon : W : freedom : free
mol : pol : composition : (A)50
mol : pol : freedom : restricted
mol : pol : theta : 2
mol : water : composition : (W)1
mol : water : freedom : solvent
"""

ws = validate_settings(settings_of(BASE + "newton : n : tolerence : 1e-8\n"))
check("misspelled newton param warns with suggestion",
      len(ws) == 1 and "tolerence" in ws[0] and "'tolerance'" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "mon : A : chi_Q : 1.2\n"))
check("chi naming an undeclared partner warns",
      len(ws) == 1 and "'Q'" in ws[0] and "counts as 0" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "mon : A : chi_Water : 0.8\n"))
check("chi partner typo gets a did-you-mean (prefix fallback)",
      len(ws) == 1 and "did you mean 'W'" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "mon : A : chi_water : 0.8\n"))
check("chi naming a MOLECULE gets the targeted message",
      len(ws) == 1 and "MOLECULE" in ws[0] and "composition" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "state : AH : mon : A\n"
                                   + "state : AH : chi_Q : 0.5\n"))
check("chi on a state block is checked too",
      len(ws) == 1 and "state : AH" in ws[0] and "'Q'" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "newtno : n : tolerance : 1e-8\n"))
check("unknown first-level keyword warns with suggestion",
      len(ws) == 1 and "newtno" in ws[0] and "'newton'" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "mol : pol : thetta : 2\n"))
check("misspelled mol param warns with suggestion",
      len(ws) == 1 and "'thetta'" in ws[0] and "'theta'" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(BASE + "output : kal : compress : false\n"))
check("an .sfbz-only flag under another output block warns",
      len(ws) == 1 and "output : sfbz" in ws[0],
      ws[0] if ws else "no warning")

ws = validate_settings(settings_of(
    BASE + "mol : pol : save_memory : true\nnewton : n : i_info : 10\n"
    + "sys : NN : overflow_protection : true\n"
    + "output : kal : append : false\noutput : pro : DOS : false\n"
    + "var : mol-pol : type : real\n"))
check("deliberately-ignored Namics params stay silent", not ws,
      ws[0] if ws else "")

ws = validate_settings(settings_of(BASE + "mon : A : chi_W : 0.5\n"
                                   + "mon : A : chi - S : -1\n"))
check("declared chi partners (incl. 'chi - S' spacing) are silent", not ws,
      ws[0] if ws else "")

ws = validate_settings(settings_of(BASE + "kal : mol : pol : made_up_prop\n"))
check("kal/pro property names stay an open set (NiN handles them)", not ws,
      ws[0] if ws else "")

# ---- 3: functional -- warnings reach stdout on a real run -------------------
tmpd = tempfile.mkdtemp(prefix="pysfbox_inputval_")
try:
    src = os.path.join(ROOT, "tests", "brush_in_good_solvent.in")
    dst = os.path.join(tmpd, "typo.in")
    shutil.copy(src, dst)
    with open(dst, "a") as f:
        f.write("\nnewton : n : tolerence : 1e-8\n")
    p = subprocess.run([sys.executable, "-m", "pysfbox", dst],
                       capture_output=True, text=True, cwd=ROOT)
    out = p.stdout
    check("run_file prints the warning before solving",
          p.returncode == 0 and "warning: input:" in out
          and "start 1" in out
          and out.index("warning: input:") < out.index("start 1"),
          out.splitlines()[1] if out else p.stderr[-200:])
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

if failures:
    print(f"{failures} failure(s)")
    sys.exit(1)
print("all input-validation guards passed")
